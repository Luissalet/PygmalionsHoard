"""The chosen system answering about one delivery that nobody has reviewed yet.

The delivery is read from the board exactly as the training deliveries were, so what the system sees when it is used is what it saw when it
was measured. The answer is a note (how likely it is to come back with changes, and why), never a verdict.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ..errors import PygmalionError
from ..hoard_link import atomic
from . import diffs, features, linear, source
from .lab import ANSWERS, ReviewLab, repositories

Ask = Callable[[dict[str, Any], list[dict[str, str]]], tuple[float, str]]          # (served system, the messages of the delivery) -> (probability, reason)


def ask_server(settings: Any, client_factory: Optional[Callable[[], Any]] = None) -> Ask:
    """The trained reviewer behind a chat server (the merged adapter published as a llama.cpp server, or any other that returns
    log-probabilities): one call gives the probability of the letter and, when the letter is the second one, the reason after it."""
    def ask(_part: dict[str, Any], messages: list[dict[str, str]]) -> tuple[float, str]:
        import httpx
        from galton_hoard.logitjudge.scorers import labels_from_top, top_of_reply
        url = str(settings.get("reviews.model_url") or "").strip().rstrip("/")
        if not url:
            raise PygmalionError("unsupported", "reviews_no_model")
        body = {"model": str(settings.get("reviews.model_name") or "") or "revisor", "messages": messages, "max_tokens": 90, "temperature": 0, "logprobs": True,
                "top_logprobs": 20, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        client = client_factory() if client_factory else httpx.Client(timeout=120.0)
        try:
            reply = client.post(f"{url.removesuffix('/v1')}/v1/chat/completions", json=body)
            reply.raise_for_status()
            data = reply.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise PygmalionError("unavailable", "reviews_model_silent", url=url, detail=type(exc).__name__) from exc
        finally:
            client.close()
        found = labels_from_top(top_of_reply(data) or [], list(ANSWERS))
        if all(v is None for v in found.values()):
            raise PygmalionError("unsupported", "reviews_model_no_letters", url=url)
        a, b = (-30.0 if found[k] is None else found[k] for k in ANSWERS)
        text = str((data["choices"][0].get("message") or {}).get("content") or "").strip()
        reason = text[1:].strip() if text.startswith(ANSWERS[1]) else ""
        return 1 / (1 + math.exp(max(-60.0, min(60.0, a - b)))), reason[:300]
    return ask


def odds(p: float, floor: float = 1e-6) -> float:
    q = min(1 - floor, max(floor, p))
    return math.log(q / (1 - q))


def adjusted(p: float, how: dict[str, float]) -> float:
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, how["slope"] * odds(p) + how["intercept"]))))


class ReviewServer:
    def __init__(self, lab: ReviewLab, settings: Any, *, ask_model: Optional[Ask] = None, clock: Callable[[], float] = time.time):
        self.lab, self.settings, self.ask_model, self.clock = lab, settings, ask_model or ask_server(settings), clock
        self.path = lab.root / "serving.json"
        self._lock = threading.Lock()
        self._board: tuple[Any, list[dict[str, Any]]] = (None, [])

    # ------------------------------------------------------------------ which system answers
    def status(self) -> dict[str, Any]:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"enabled": False, "system": ""}
        return {k: v for k, v in state.items() if k != "model"}

    def choose(self, experiment: str, system: str, enabled: bool = True) -> dict[str, Any]:
        """Serve ``system`` with the calibration and the threshold of the last comparison. Turning it off keeps the choice."""
        if not enabled and not system:
            state = self._state()
            state["enabled"] = False
        else:
            name = self.lab.folder(experiment).name
            view = self.lab.view(name)
            row = self.lab.system(name, system)
            measured = next((s for s in (view["report"] or {}).get("systems", []) if s["name"] == row["name"]), None)
            if measured is None:
                raise PygmalionError("invalid", "reviews_not_measured", name=row["name"])
            if row["kind"] not in ("numbers", "blend", "model"):
                raise PygmalionError("invalid", "reviews_not_servable", name=row["name"])
            parts = {row["name"]: row} if row["kind"] != "blend" else {n: self.lab.system(name, n) for n in row["of"]}
            state = {"enabled": enabled, "experiment": name, "system": row["name"], "kind": row["kind"], "chosen": self.clock(), "how": measured["how"],
                     "threshold": measured["threshold"], "measured": {k: measured["values"][k] for k in ("auroc", "precision", "recall", "alerts")}, "share": measured["share"],
                     "chars": view["summary"]["chars"],
                     "model": {"row": {k: row.get(k) for k in ("kind", "of", "model", "artifact")}, "parts": {k: {x: v.get(x) for x in ("kind", "model", "artifact", "columns", "history")} for k, v in parts.items()}}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text_atomic(self.path, json.dumps(state, ensure_ascii=False))
        return self.status()

    def _state(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PygmalionError("not_found", "reviews_none_served") from None

    # ------------------------------------------------------------------ how it is doing
    def _remember(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_name("answers.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def track(self) -> dict[str, Any]:
        """The answers given in use against the verdicts that came afterwards (the first answer about each delivery counts)."""
        said: dict[tuple[int, int], dict[str, Any]] = {}
        try:
            with open(self.path.with_name("answers.jsonl"), encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    said.setdefault((row["task"], row["revision"]), row)
        except (OSError, ValueError):
            pass
        board = self.lab.board()
        if not said or not board.is_file():
            return {"answers": len(said), "reviewed": 0}
        db = source.connect(board)
        try:
            known = {(r["task"], r["revision"]): r["label"] for r in source.deliveries(db)}
        finally:
            db.close()
        pairs = [(row, known[key]) for key, row in said.items() if known.get(key) is not None]
        warned = [y for row, y in pairs if row["changes"]]
        back = sum(y for _row, y in pairs)
        return {"answers": len(said), "reviewed": len(pairs), "came_back": back, "warned": len(warned), "right": sum(warned),
                "precision": round(sum(warned) / len(warned), 4) if warned else None, "recall": round(sum(warned) / back, 4) if back else None}

    # ------------------------------------------------------------------ one answer
    def _delivery(self, task: int, revision: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        board = self.lab.board()
        if not board.is_file():
            raise PygmalionError("not_found", "reviews_no_board", path=str(board))
        db = source.connect(board)
        try:
            if not revision:
                got = db.execute("SELECT submission_revision FROM tasks WHERE id=?", (task,)).fetchone()
                revision = int(got[0] or 0) if got else 0
            rows = source.deliveries(db, waiting=(task, revision))
        finally:
            db.close()
        found = next((r for r in rows if r["task"] == task and r["revision"] == revision), None)
        if found is None:
            raise PygmalionError("not_found", "reviews_no_delivery", task=task, revision=revision)
        return found, rows

    def predict(self, task: int, revision: int = 0) -> dict[str, Any]:
        started = time.monotonic()
        if not self.status().get("enabled"):
            return {"enabled": False, "system": self.status().get("system", "")}
        state = self._state()
        with self._lock:                                        # one reading of the board at a time: several deliveries can arrive together
            r, rows = self._delivery(task, revision)
            folders = self.lab.folders()
            if folders:                                         # asked to git directly: the cache of an experiment is long to read for one delivery
                own = str(r["repo"]).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
                near = sorted(repositories(folders), key=lambda repo: repo.name.lower() != own)
                diffs.attach([r], [], diffs.find(r["commits"], near))
            else:
                diffs.attach([r], [self.lab.root / "diffs.jsonl.gz"])
        names, table = features.table([r], rows)
        row = dict(zip(names, table[0]))
        why: list[dict[str, Any]] = []
        said, reason = {}, ""
        for name, part in state["model"]["parts"].items():
            if part["kind"] == "numbers":
                numbers = [row.get(n, 0.0) for n in part["columns"]]
                said[name] = float(linear.predict(part["model"], [numbers])[0])
                why = features.spoken(row, dict(zip(part["columns"], linear.pushes(part["model"], numbers).tolist())))
            elif part["kind"] == "model":
                from .render import delivery_text
                said[name], reason = self.ask_model(part, self.lab.prompt(delivery_text(r, int(state["chars"])),
                                                                          features.history_line(r, features.rate_tables(rows)) if part.get("history") else ""))
            else:
                raise PygmalionError("unsupported", "reviews_not_servable", name=name)
        if state["kind"] == "blend":
            raw = float(linear.predict(state["model"]["row"]["model"], [[odds(said[n], 1e-4) for n in state["model"]["row"]["of"]]])[0])
        else:
            raw = said[state["system"]]
        p = adjusted(raw, state["how"])
        self._remember({"task": task, "revision": r["revision"], "p": round(p, 4), "changes": p >= state["threshold"], "system": state["system"], "at": self.clock()})
        return {"enabled": True, "task": task, "revision": r["revision"], "probability": round(p, 4), "changes": p >= state["threshold"], "threshold": state["threshold"],
                "usual": state["share"], "why": why, "reason": reason, "system": state["system"], "measured": state["measured"], "read": len(r["changes"]),
                "commits": len(r["commits"]), "seconds": round(time.monotonic() - started, 2)}
