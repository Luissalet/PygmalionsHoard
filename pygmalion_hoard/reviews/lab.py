"""The reviewer's experiments: deliveries cut by date, simple models, trained ones, and one table that says which is worth using.

An experiment is a folder (``<data>/reviews/<name>/``):

* ``records.jsonl``: one line per delivery with its part (``train``, ``valid``, ``test``), its answer, the text a model reads and the numbers;
* ``summary.json``: where it came from, the cuts, the counts and how much the verdicts can be trusted;
* ``scores/<system>.json``: the probability each system gave to every validation and test delivery, before knowing;
* ``report.json``: the last comparison, made by the evaluation module.

Nothing here leaves the data folder: the texts are the private work of the agents.
"""

from __future__ import annotations

import collections
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from ..errors import PygmalionError
from ..hoard_link import atomic
from ..util import slug
from . import diffs, features, linear, reasons, render, source

ANSWERS = ("A", "B")
ROUTINE_WEIGHT = 0.3                       # a formula or a batch says little about the delivery, so it teaches little
HUB_FOLDERS = ("Hoard Hub", "hoard-hub", "HoardHub")          # the hub installed beside this app: its board is used when none is set
VECTOR_TASK = "Given a code delivery written by an agent, find what decides whether its review will ask for changes"
Note = Callable[[str, int, int], None]


def _quiet(_text: str, _step: int, _total: int) -> None:
    return None


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def repositories(paths: Iterable[str]) -> list[Path]:
    """Git repositories among ``paths``: each one itself, or its direct children when it is a folder of repositories."""
    out: dict[str, Path] = {}
    for raw in paths:
        folder = Path(str(raw).strip().strip('"'))
        if not folder.is_dir():
            continue
        found = [folder] if (folder / ".git").exists() else [c for c in sorted(folder.iterdir()) if c.is_dir() and (c / ".git").is_dir()]
        for repo in found:
            out.setdefault(str(repo.resolve()).lower(), repo.resolve())
    return list(out.values())


class ReviewLab:
    def __init__(self, data_dir: Path, settings: Any, *, clock: Callable[[], float] = time.time, near: Optional[Path] = None):
        self.root = Path(data_dir) / "reviews"
        self.settings = settings
        self.near = near
        self.clock = clock
        self._lock = threading.Lock()
        self._served: Optional[tuple[str, float, dict[str, Any]]] = None

    # ------------------------------------------------------------------ folders
    def _beside(self) -> Optional[Path]:
        rows = [self.near / name / "data" / "agora.db" for name in HUB_FOLDERS] if self.near else []
        return next((p for p in rows if p.is_file()), None)

    def board(self, given: str = "") -> Path:
        """The board asked for, the one in the settings, or the one of the hub installed beside this app."""
        raw = str(given or self.settings.get("reviews.board") or "").strip().strip('"')
        return Path(raw) if raw else self._beside() or Path("agora.db")

    def folders(self, given: Iterable[str] = ()) -> list[str]:
        """The folders of repositories; with neither these nor a board set, the folder where the apps of the family live."""
        rows = list(given) or [x.strip() for x in str(self.settings.get("reviews.repos") or "").split(";") if x.strip()]
        return rows or ([str(self.near)] if not self.settings.get("reviews.board") and self._beside() else [])
    def folder(self, name: str, must_exist: bool = True) -> Path:
        key = slug(name, 60) if name else ""
        if not key and must_exist:
            known = self.names()
            if not known:
                raise PygmalionError("not_found", "reviews_none")
            key = known[0]
        path = self.root / key
        if not key or (must_exist and not (path / "summary.json").is_file()):
            raise PygmalionError("not_found", "reviews_unknown", name=name)
        return path

    def names(self) -> list[str]:
        """Newest first."""
        if not self.root.is_dir():
            return []
        found = [(p / "summary.json").stat().st_mtime for p in self.root.iterdir() if (p / "summary.json").is_file()]
        rows = [p.name for p in self.root.iterdir() if (p / "summary.json").is_file()]
        return [n for _t, n in sorted(zip(found, rows), reverse=True)]

    def records(self, name: str, parts: Iterable[str] = ("train", "valid", "test")) -> list[dict[str, Any]]:
        wanted = set(parts)
        with open(self.folder(name) / "records.jsonl", encoding="utf-8") as handle:
            return [r for r in map(json.loads, handle) if r["part"] in wanted]

    # ------------------------------------------------------------------ building
    def build(self, spec: dict[str, Any], note: Note = _quiet) -> dict[str, Any]:
        """Read the board and the repositories and write the experiment. ``spec``: name, board, repos, diffs, valid, test, chars, skip_spaces."""
        board = self.board(spec.get("board") or "")
        if not board.is_file():
            raise PygmalionError("not_found", "reviews_no_board", path=str(board))
        note("read", 0, 4)
        db = source.connect(board)
        try:
            rows = source.deliveries(db, skip_spaces=spec.get("skip_spaces") or ())
        finally:
            db.close()
        if len(rows) < 50:
            raise PygmalionError("invalid", "reviews_too_few", n=len(rows))
        note("changes", 1, 4)
        caches = [Path(p) for p in spec.get("diffs") or []]
        folders = self.folders(spec.get("repos") or ())
        read: dict[str, Any] = {}
        cache = self.root / "diffs.jsonl.gz"
        if folders:
            read = diffs.collect({h for r in rows for h in r["commits"]}, repositories(folders), cache)
        covered = diffs.attach(rows, [*caches, cache])
        note("write", 2, 4)
        parts = source.split_by_time(rows, float(spec.get("valid") or 0.2), float(spec.get("test") or 0.18))
        chars = int(spec.get("chars") or 9000)
        names, _ = features.table(rows[:1], rows)
        folder = self.folder(str(spec.get("name") or "revisiones"), must_exist=False)
        (folder / "scores").mkdir(parents=True, exist_ok=True)
        for old in (folder / "scores").glob("*.json"):
            old.unlink()                                      # they were given to other cases
        (folder / "report.json").unlink(missing_ok=True)
        lines, counts = [], {}
        rates = features.rate_tables(rows)
        for part, items in parts.items():
            _names, numbers = features.table(items, rows)
            for r, row in zip(items, numbers):
                lines.append(json.dumps({
                    "id": r["id"], "part": part, "y": r["label"], "task": r["task"], "revision": r["revision"], "created": r["created"], "repo": r["repo"] or r["space"],
                    "space": r["space"], "title": r["task_title"][:200], "routine": r["routine"], "flags": r["flags"], "commits": len(r["commits"]), "read": len(r["changes"]),
                    "text": render.delivery_text(r, chars), "history": features.history_line(r, rates), "numbers": [round(x, 5) for x in row],
                    "reason": reasons.brief(r["reason"]) if r["label"] else "", "kinds": reasons.kinds(r["reason"]) if r["label"] else []}, ensure_ascii=False))
            n = len(items)
            counts[part] = {"n": n, "changes": sum(r["label"] for r in items), "routine": sum(r["routine"] for r in items), "read": sum(bool(r["changes"]) for r in items),
                            "from": items[0]["created"] if n else None, "to": items[-1]["created"] if n else None, "tasks": len({r["task"] for r in items}),
                            "spaces": collections.Counter(r["space"] for r in items).most_common(6)}
        atomic.write_text_atomic(folder / "records.jsonl", "\n".join(lines) + "\n")
        summary = {"name": folder.name, "made": self.clock(), "board": str(board), "chars": chars, "deliveries": len(rows), "dropped": len(rows) - len(lines), "parts": counts,
                   "with_changes_read": covered, "reading": read, "numbers": names, "flags": dict(collections.Counter(f for r in rows for f in r["flags"])),
                   "skip_spaces": list(spec.get("skip_spaces") or []), "valid": float(spec.get("valid") or 0.2), "test": float(spec.get("test") or 0.18)}
        atomic.write_text_atomic(folder / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
        note("done", 4, 4)
        return summary

    # ------------------------------------------------------------------ what a model is taught and asked
    @staticmethod
    def prompt(text: str, history: str = "") -> list[dict[str, str]]:
        text = f"{history}\n\n{text}" if history else text
        return [{"role": "system", "content": render.SYSTEM}, {"role": "user", "content": f"<<<\n{text}\n>>>\n\n{render.QUESTION}"}]

    @staticmethod
    def prompt_for_number(text: str, history: str = "") -> list[dict[str, str]]:
        """The same delivery for a model that writes its estimate (a large one, that may think first) instead of being read letter by letter."""
        text = f"{history}\n\n{text}" if history else text
        return [{"role": "system", "content": render.SYSTEM}, {"role": "user", "content": f"<<<\n{text}\n>>>\n\n{render.NUMBER_QUESTION}"}]

    def training_records(self, name: str, *, with_reasons: bool = True, everything: bool = False, history: bool = False) -> Iterable[dict[str, Any]]:
        """Chat records: the delivery and its answer (``A`` approved, ``B`` changes, then why). The validation part goes to the evaluation of
        the training, or into the training itself with ``everything`` (the last run, once its settings are chosen). The test part is never given.
        ``history`` puts the record of author, reviewer and repository before the delivery."""
        for r in self.records(name, ("train", "valid")):
            answer = "A" if not r["y"] else "B" + (f"\n{r['reason']}" if with_reasons and r["reason"] else "")
            yield {"messages": [*self.prompt(r["text"], r["history"] if history else ""), {"role": "assistant", "content": answer}], "weight": ROUTINE_WEIGHT if r["routine"] else 1.0,
                   "_meta": {"source": f"reviews {name} {r['id']}", "split": "train" if everything or r["part"] == "train" else "eval"}}

    # ------------------------------------------------------------------ scores
    def save_scores(self, name: str, system: str, scores: dict[str, float], detail: dict[str, Any]) -> dict[str, Any]:
        folder = self.folder(name)
        row = {"name": system, "made": self.clock(), "n": len(scores), **detail, "scores": {k: round(float(v), 6) for k, v in scores.items()}}
        atomic.write_text_atomic(folder / "scores" / f"{slug(system, 60)}.json", json.dumps(row, ensure_ascii=False))
        return {k: v for k, v in row.items() if k not in ("scores", "model", "columns")}

    def systems(self, name: str, with_scores: bool = False) -> list[dict[str, Any]]:
        rows = [_read(p, {}) for p in sorted((self.folder(name) / "scores").glob("*.json"), key=lambda p: p.stat().st_mtime)]
        return [r if with_scores else {k: v for k, v in r.items() if k not in ("scores", "model", "columns")} for r in rows if r.get("name")]

    def system(self, name: str, system: str) -> dict[str, Any]:
        row = _read(self.folder(name) / "scores" / f"{slug(system, 60)}.json", None)
        if not row:
            raise PygmalionError("not_found", "reviews_no_system", name=system)
        return row

    def forget(self, name: str, system: str) -> dict[str, Any]:
        row = self.system(name, system)
        (self.folder(name) / "scores" / f"{slug(system, 60)}.json").unlink()
        return {"deleted": row["name"]}

    def baselines(self, name: str, vectors: Optional[Path] = None, note: Note = _quiet) -> list[dict[str, Any]]:
        """The models anything trained has to beat: always the same answer, the numbers of the delivery (with and without the record of its
        author, its repository and its reviewer) and its text as a vector."""
        import numpy as np
        rows = {part: self.records(name, (part,)) for part in ("train", "valid", "test")}
        y = {k: [r["y"] for r in v] for k, v in rows.items()}
        weights = [ROUTINE_WEIGHT if r["routine"] else 1.0 for r in rows["train"]]
        held = rows["valid"] + rows["test"]
        share = sum(y["train"]) / max(1, len(y["train"]))
        out = [self.save_scores(name, "siempre igual", {r["id"]: share for r in held}, {"kind": "constant", "share": round(share, 4)})]
        note("numbers", 1, 3)
        names = _read(self.folder(name) / "summary.json", {}).get("numbers") or []
        plain = [i for i, n in enumerate(names) if not n.endswith(("_rate", "_seen"))]       # what the delivery is, not who made it nor who reviews it
        columns = {"números": lambda r: r["numbers"], "números sin historial": lambda r: [r["numbers"][i] for i in plain]}
        used = {"números": names, "números sin historial": [names[i] for i in plain]}
        if vectors is not None and Path(vectors).is_file():
            data = np.load(vectors, allow_pickle=False)
            table = dict(zip(data["ids"].tolist(), data["vectors"]))
            columns["vector del texto"] = lambda r: table[r["id"]]
        for step, (label, take) in enumerate(columns.items(), 2):
            X = {k: np.asarray([take(r) for r in v], dtype=float) for k, v in rows.items()}
            grid = (0.3, 1, 3, 10, 30, 100, 300) if X["train"].shape[1] < 200 else (100, 300, 1000, 3000, 10000, 30000)
            model, strength, score = linear.choose(X["train"], y["train"], X["valid"], y["valid"], weights, grid)
            p = np.concatenate([linear.predict(model, X["valid"]), linear.predict(model, X["test"])])
            keep = {"model": model, "columns": used[label]} if label in used else {}
            out.append(self.save_scores(name, label, dict(zip([r["id"] for r in held], p.tolist())),
                                        {"kind": "numbers" if keep else "vectors", "strength": strength, "validation": round(float(score), 4), **keep}))
            note("numbers", step, len(columns) + 1)
        return out

    def blend(self, name: str, systems: list[str], label: str = "") -> dict[str, Any]:
        """Two or more systems as one: a logistic on their log-odds, fitted on the validation part."""
        import numpy as np
        rows = [self.system(name, s) for s in systems]
        if len(rows) < 2:
            raise PygmalionError("invalid", "reviews_blend_two")
        held = [r for r in self.records(name, ("valid", "test")) if all(r["id"] in s["scores"] for s in rows)]

        def odds(r: dict[str, Any]) -> list[float]:
            q = np.clip([s["scores"][r["id"]] for s in rows], 1e-4, 1 - 1e-4)
            return np.log(q / (1 - q)).tolist()

        valid = [r for r in held if r["part"] == "valid"]
        model = linear.fit([odds(r) for r in valid], [r["y"] for r in valid], strength=10.0)
        p = linear.predict(model, [odds(r) for r in held])
        return self.save_scores(name, label or " + ".join(s["name"] for s in rows), dict(zip([r["id"] for r in held], p.tolist())),
                                {"kind": "blend", "of": [s["name"] for s in rows], "model": model})

    # ------------------------------------------------------------------ the table
    def cases(self, name: str) -> list[dict[str, Any]]:
        return [{"id": r["id"], "y": r["y"], "group": f"t{r['task']}", "label": r["repo"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1], "part": r["part"], "doubt": bool(r["routine"])}
                for r in self.records(name, ("valid", "test"))]

    def keep_report(self, name: str, report: dict[str, Any]) -> dict[str, Any]:
        atomic.write_text_atomic(self.folder(name) / "report.json", json.dumps({**report, "made": self.clock()}, ensure_ascii=False))
        return report

    def places(self) -> dict[str, Any]:
        board = self.board()
        return {"board": str(board) if board.is_file() else "", "repos": self.folders()}

    def view(self, name: str = "") -> dict[str, Any]:
        folder = self.folder(name)
        return {"summary": _read(folder / "summary.json", {}), "systems": self.systems(folder.name), "report": _read(folder / "report.json", None), "experiments": self.names()}

    def look(self, name: str, *, system: str = "", part: str = "test", only: str = "", offset: int = 0, limit: int = 30) -> dict[str, Any]:
        """Deliveries with what a system said and what happened, the highest score first."""
        scores = self.system(name, system)["scores"] if system else {}
        rows = [r for r in self.records(name, (part,)) if not system or r["id"] in scores]
        if only in ("changes", "approved"):
            rows = [r for r in rows if r["y"] == (only == "changes")]
        rows.sort(key=lambda r: -scores.get(r["id"], 0.0) if system else -r["created"])
        page = rows[offset:offset + limit]
        return {"total": len(rows), "offset": offset, "cases": [{**{k: r[k] for k in ("id", "task", "revision", "created", "repo", "title", "y", "routine", "flags", "reason", "kinds")},
                                                                "score": scores.get(r["id"])} for r in page]}

    def text(self, name: str, case: str) -> dict[str, Any]:
        for r in self.records(name):
            if r["id"] == case:
                return {**r, "said": {s["name"]: s["scores"].get(case) for s in self.systems(name, with_scores=True) if case in s["scores"]}}
        raise PygmalionError("not_found", "reviews_no_case", id=case)
