"""Yes/no predictors measured on the same known answers and kept in the run history (``source`` = ``verdicts``).

The caller brings the answers and the probabilities each system gave; nothing here runs a model. Validation cases choose each system's
calibration and threshold, test cases are measured once, and every system is compared with the baseline on the same resamples.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

from ..errors import GaltonError
from ..util import new_id
from . import metrics as M

SOURCE = "verdicts"
MAX_CASES, MAX_SYSTEMS = 20_000, 24


def clean_cases(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw or len(raw) > MAX_CASES:
        raise GaltonError("invalid", "vb_cases", max=MAX_CASES)
    out, seen = [], set()
    for number, c in enumerate(raw, 1):
        if not isinstance(c, dict) or c.get("y") not in (0, 1, True, False) or not str(c.get("id") or "") or str(c["id"]) in seen:
            raise GaltonError("invalid", "vb_case_shape", n=number)
        seen.add(str(c["id"]))
        out.append({"id": str(c["id"]), "y": int(c["y"]), "group": str(c.get("group") or c["id"]), "label": str(c.get("label") or "")[:80],
                    "part": "valid" if c.get("part") == "valid" else "test", "doubt": bool(c.get("doubt"))})
    return out


def clean_systems(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw or len(raw) > MAX_SYSTEMS:
        raise GaltonError("invalid", "vb_systems", max=MAX_SYSTEMS)
    out, seen = [], set()
    for number, s in enumerate(raw, 1):
        name = str(s.get("name") or "").strip()[:80] if isinstance(s, dict) else ""
        scores = s.get("scores") if isinstance(s, dict) else None
        if not name or name in seen or not isinstance(scores, dict):
            raise GaltonError("invalid", "vb_system_shape", n=number)
        seen.add(name)
        good = {str(k): float(v) for k, v in scores.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1}
        out.append({"name": name, "scores": good})
    return out


class VerdictBench:
    def __init__(self, store: Any, *, clock: Callable[[], float] = time.time, emit: Callable[..., None] = lambda *a, **k: None):
        self.store, self.clock, self.emit = store, clock, emit

    def run(self, cases: Any, systems: Any, *, label: str = "", baseline: str = "", precision: float | None = None, source: str = "ui", caller: str = "") -> dict[str, Any]:
        rows, contestants = clean_cases(cases), clean_systems(systems)
        try:
            report = M.compare(rows, contestants, baseline=baseline, precision=precision)
        except ValueError:
            raise GaltonError("invalid", "vb_test_too_small") from None
        rid, now = new_id("vb"), self.clock()
        name = (label or f"verdicts: {', '.join(s['name'] for s in contestants)}")[:120]
        self.store.create_run(id=rid, label=name, state="running", suites=[], contestants=[s["name"] for s in contestants], source=SOURCE, caller=caller or source,
                              settings={"judge": "verdicts", "cases": len(rows), "baseline": report["baseline"], "precision": precision}, started_ts=now)
        self.store.update_run(rid, state="done", finished_ts=self.clock(), summary={"verdicts": report})
        self.emit("verdicts.done", {"run": rid})
        return {"run": rid, "label": name, **report}

    def _find(self, ref: str) -> dict[str, Any]:
        run = self.store.find_run(ref) if ref else next(iter(self.store.runs(source=SOURCE, limit=1)), None)
        if run is None or run.get("source") != SOURCE:
            raise GaltonError("not_found", "vd_no_run", id=ref or "(latest)")
        return run

    @staticmethod
    def card(run: dict[str, Any]) -> dict[str, Any]:
        report = (run.get("summary") or {}).get("verdicts") or {}
        best = [{"name": s["name"], "auroc": (s.get("values") or {}).get("auroc"), "clear": ((s.get("against") or {}).get("auroc") or {}).get("clear")} for s in report.get("systems", [])]
        return {"id": run["id"], "label": run["label"], "state": run["state"], "created_ts": run["created_ts"], "caller": run["caller"],
                "test": report.get("test"), "baseline": report.get("baseline"), "systems": best}

    def result(self, ref: str = "") -> dict[str, Any]:
        run = self._find(ref)
        return {"run": self.card(run), **((run.get("summary") or {}).get("verdicts") or {})}

    def list(self, limit: int = 30) -> dict[str, Any]:
        rows = [self.card(r) for r in self.store.runs(source=SOURCE, limit=limit)]
        return {"runs": rows, "count": len(rows)}

    def delete(self, ref: str) -> dict[str, Any]:
        run = self._find(ref)
        self.store.delete_run(run["id"])
        return {"deleted": run["id"], "label": run["label"]}
