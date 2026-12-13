"""Should this answer go to a bigger model? Semantic entropy of a small model's samples as an escalation signal.

A study takes the cases of some suites (only those a rule can check, so no judge is needed), asks one model once at temperature 0 (the
answer a router would use) and ``k`` more times at a higher temperature. The sampled answers are grouped by meaning, approximated
without the reference by their normalised final line (the last number for numeric checkers, otherwise the text without case, accents,
punctuation or spacing). The share of samples the rule accepts is reported beside it, never used for the grouping.
The entropy of those groups, divided by ``log k``, is the signal: 0 when every sample agrees, 1 when they all differ.

The report says how well the signal separates the cases the model gets wrong from the ones it gets right (AUROC: 0.5 is chance, 1 is
perfect), and for each threshold which share of cases would be escalated, which share of the failures that catches and how accurate
the cases kept on the small model would be. The suggested threshold catches the most failures for the fewest escalations. Each
study is saved as JSON in ``<data>/escalation/``."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

from . import suites as suite_lib
from .checkers import is_deterministic
from .errors import GaltonError
from .runner import normalise_settings

NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")
NUMERIC = {"number", "math", "numeric"}


def normalise_answer(text: str, checker: Optional[dict[str, Any]] = None) -> str:
    raw = str(text or "")
    if (checker or {}).get("type") in NUMERIC:
        found = NUMBER.findall(raw)
        if found:
            return found[-1].replace(",", ".").rstrip("0").rstrip(".") if "." in found[-1].replace(",", ".") else found[-1]
    plain = unicodedata.normalize("NFKD", raw.casefold())
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch))
    plain = re.sub(r"[^\w\s]", " ", plain)
    return " ".join(plain.split())[:300]


def semantic_entropy(answers: list[str]) -> dict[str, Any]:
    """Entropy (natural log) of the groups of equal answers, normalised to 0..1 by ``log(len(answers))``."""
    n = len(answers)
    if n == 0:
        return {"entropy": None, "normalised": None, "groups": 0, "majority": None}
    counts = Counter(answers)
    h = -sum((c / n) * math.log(c / n) for c in counts.values())
    top = counts.most_common(1)[0]
    return {"entropy": round(abs(h), 4), "normalised": round(abs(h) / math.log(n), 4) if n > 1 else 0.0, "groups": len(counts),
            "majority": round(top[1] / n, 4)}


def auroc(signal: list[float], failed: list[bool]) -> Optional[float]:
    """P(signal of a failed case > signal of a passed one), ties count half. None without both kinds of case."""
    bad = [s for s, f in zip(signal, failed) if f]
    good = [s for s, f in zip(signal, failed) if not f]
    if not bad or not good:
        return None
    wins = sum(1.0 if b > g else 0.5 if b == g else 0.0 for b in bad for g in good)
    return round(wins / (len(bad) * len(good)), 4)


def threshold_table(signal: list[float], failed: list[bool]) -> list[dict[str, Any]]:
    """Escalate when the signal is at least ``t``: share escalated, failures caught, accuracy of what stays on the small model."""
    n = len(signal)
    total_bad = sum(failed)
    rows = []
    for t in sorted({s for s in signal if s > 0}):
        up = [f for s, f in zip(signal, failed) if s >= t]
        kept = [f for s, f in zip(signal, failed) if s < t]
        rows.append({"threshold": t, "escalated": round(len(up) / n, 4), "caught": round(sum(up) / total_bad, 4) if total_bad else None,
                     "kept_accuracy": round(1 - sum(kept) / len(kept), 4) if kept else None})
    return rows


def suggest(rows: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    scored = [r for r in rows if r["caught"] is not None]
    if not scored:
        return None
    return max(scored, key=lambda r: (r["caught"] - r["escalated"], -r["escalated"]))


def summarise(cases: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [c for c in cases if c.get("signal") is not None and c.get("passed") is not None]
    signal = [c["signal"] for c in usable]
    failed = [not c["passed"] for c in usable]
    rows = threshold_table(signal, failed)
    return {"cases": len(usable), "accuracy": round(1 - sum(failed) / len(failed), 4) if failed else None,
            "auroc": auroc(signal, failed), "thresholds": rows, "suggested": suggest(rows),
            "mean_signal_failed": round(sum(s for s, f in zip(signal, failed) if f) / max(1, sum(failed)), 4) if any(failed) else None,
            "mean_signal_passed": round(sum(s for s, f in zip(signal, failed) if not f) / max(1, failed.count(False)), 4) if failed.count(False) else None}


class Escalation:
    def __init__(self, store: Any, runner: Any, *, data_dir: Path, clock: Callable[[], float] = time.time):
        self.store = store
        self.runner = runner
        self.dir = Path(data_dir) / "escalation"
        self.clock = clock
        self._lock = threading.Lock()
        self._live: dict[str, dict[str, Any]] = {}
        self._cancel: dict[str, threading.Event] = {}

    # ------------------------------------------------------------------ cases
    def pick_cases(self, suites: list[str], limit: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        if not suites:
            raise GaltonError("invalid", "no_suite_chosen")
        out = []
        for ref in suites:
            suite = self.store.suite(ref)
            if suite is None:
                raise GaltonError("not_found", "no_suite", ref=ref)
            for case in self.store.cases(suite["id"]):
                if is_deterministic(case.get("checker") or {}) and not suite_lib.needs_vision(case):
                    out.append((suite, case))
        if not out:
            raise GaltonError("invalid", "suite_empty", name=", ".join(suites))
        return out[:limit]

    # ------------------------------------------------------------------ studies
    def start(self, model: Any, suites: list[str], *, k: int = 5, temperature: float = 0.8, limit: int = 20, max_tokens: Optional[int] = None) -> dict[str, Any]:
        if not model:
            raise GaltonError("invalid", "no_model_chosen")
        contestant = self.runner.resolve_contestants([model])[0]
        picked = self.pick_cases(suites, limit)
        sid = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.clock())) + "-" + uuid.uuid4().hex[:4]
        study = {"id": sid, "state": "running", "model": contestant["name"], "contestant": contestant["id"], "suites": suites, "k": k,
                 "temperature": temperature, "started": self.clock(), "finished": None, "done": 0, "total": len(picked), "cases": [], "summary": None, "error": ""}
        cancel = threading.Event()
        with self._lock:
            self._live[sid] = study
            self._cancel[sid] = cancel
        threading.Thread(target=self._run, args=(study, contestant, picked, max_tokens, cancel), name=f"escalation-{sid}", daemon=True).start()
        return self.view(study)

    def _run(self, study: dict[str, Any], contestant: dict[str, Any], picked: list, max_tokens: Optional[int], cancel: threading.Event) -> None:
        greedy = normalise_settings({"temperature": 0.0, "max_tokens": max_tokens})
        warm = normalise_settings({"temperature": study["temperature"], "max_tokens": max_tokens, "seed": 7})
        try:
            with self.runner.session(contestant, greedy, cancel.is_set) as session:
                for suite, case in picked:
                    if cancel.is_set():
                        study["state"] = "cancelled"
                        break
                    study["cases"].append(self._case(contestant, session, suite, case, greedy, warm, study["k"], cancel))
                    study["done"] += 1
                    study["summary"] = summarise(study["cases"])
            if study["state"] == "running":
                study["state"] = "done"
        except Exception as exc:  # noqa: BLE001 - kept in the study, shown to the user
            study["state"] = "failed"
            study["error"] = str(getattr(exc, "message", exc))[:300]
        study["finished"] = self.clock()
        study["summary"] = summarise(study["cases"])
        self._save(study)

    def _case(self, contestant, session, suite, case, greedy, warm, k, cancel) -> dict[str, Any]:
        first = self.runner.ask(contestant, session, case, suite, greedy, 0, cancel.is_set)
        row: dict[str, Any] = {"case": case["id"], "title": case.get("title") or case["id"], "suite": suite["name"]}
        if first.error:
            return {**row, "error": str(first.error)[:200], "signal": None, "passed": None}
        v, _ = self.runner.check(case, first, contestant["id"], None)
        answers, passes = [], 0
        for i in range(k):
            c = self.runner.ask(contestant, session, case, suite, warm, i + 1, cancel.is_set)
            if not c.error:
                ok = bool(self.runner.check(case, c, contestant["id"], None)[0].get("passed"))
                passes += ok
                answers.append(self.meaning(c.text, case, ok))
        ent = semantic_entropy(answers)
        kept = self.meaning(first.text, case, bool(v.get("passed")))
        return {**row, "passed": bool(v.get("passed")) if not v.get("unavailable") else None, "score": v.get("score"),
                "answer": kept[:120], "samples": len(answers), "signal": ent["normalised"], "groups": ent["groups"], "majority": ent["majority"],
                "sample_pass_rate": round(passes / len(answers), 4) if answers else None,
                "agrees_with_majority": bool(answers) and Counter(answers).most_common(1)[0][0] == kept}

    @staticmethod
    def meaning(text: str, case: dict[str, Any], passed: bool) -> str:
        """What an answer means for grouping, without looking at the reference (a router does not have one): the normalised final line,
        or the last number for numeric checks, so long explanations that reach the same result fall together. ``passed`` is unused
        on purpose: grouping by the checker would leak the right answer into the signal and overstate it."""
        lines = [ln for ln in str(text or "").splitlines() if ln.strip()]
        return normalise_answer(lines[-1] if lines else "", case.get("checker"))

    def cancel(self, sid: str) -> dict[str, Any]:
        ev = self._cancel.get(sid)
        if ev is not None:
            ev.set()
        return self.get(sid)

    def _save(self, study: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{study['id']}.json").write_text(json.dumps(study, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def view(study: dict[str, Any], *, cases: bool = True) -> dict[str, Any]:
        out = {k: v for k, v in study.items() if k != "cases"}
        if cases:
            out["cases"] = list(study.get("cases") or [])
        return out

    def get(self, sid: str) -> dict[str, Any]:
        with self._lock:
            live = self._live.get(sid)
        if live is not None:
            return self.view(live)
        path = self.dir / f"{Path(sid).name}.json"
        if not path.is_file():
            raise GaltonError("not_found", "no_case", id=sid)
        return self.view(json.loads(path.read_text(encoding="utf-8")))

    def list(self, limit: int = 20) -> dict[str, Any]:
        seen: dict[str, dict[str, Any]] = {}
        if self.dir.is_dir():
            for p in sorted(self.dir.glob("*.json"), reverse=True)[:limit]:
                try:
                    s = json.loads(p.read_text(encoding="utf-8"))
                    seen[s["id"]] = self.view(s, cases=False)
                except (OSError, ValueError, KeyError):
                    continue
        with self._lock:
            for sid, s in self._live.items():
                seen[sid] = self.view(s, cases=False)
        return {"studies": sorted(seen.values(), key=lambda s: s.get("started") or 0, reverse=True)[:limit]}

    def remove(self, sid: str) -> dict[str, Any]:
        path = self.dir / f"{Path(sid).name}.json"
        with self._lock:
            self._live.pop(sid, None)
        existed = path.is_file()
        if existed:
            path.unlink()
        return {"removed": existed, "id": sid}
