"""The model that chooses the assistant's tools: teach it again with what was asked of it, compare, and put the new one in its place.

``<data>/router/<name>/`` is one training: the model in the assistant's format, ``result.json`` (what it learned from and the figures before
and after) and the written requests it used, which the next one starts from. ``<data>/router/before/`` is the model that was in place before
the first change, so that it can always go back.

The weights learn from one person's requests: they stay in this folder and in the assistant's.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from ..errors import PygmalionError
from ..hoard_link import atomic
from ..util import slug
from . import source

HERE = Path(__file__).resolve().parent
GRAPH, START = HERE / "graph.onnx", HERE / "start.json"
BASE = "hotchpotch/bekko-embedding-v1-a8m"          # public, small, Spanish and English; its layers are the ones of graph.onnx
BEFORE = "before"
KEEP = 5                                            # trainings kept besides the one in use


class RouterLab:
    def __init__(self, data_dir: Path, settings: Any, *, clock: Callable[[], float] = time.time, near: Optional[Path] = None):
        self.root = Path(data_dir) / "router"
        self.settings = settings
        self.near = near
        self.clock = clock
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ places
    def place(self) -> Optional[Path]:
        """The assistant's folder: the one in the settings (it, or the data folder it is in), or the one of the assistant beside this app."""
        raw = str(self.settings.get("router.folder") or "").strip().strip('"')
        if not raw:
            return source.beside(self.near)
        folder = Path(raw).expanduser()
        return folder if folder.name == "tool_router" else folder / "tool_router"

    def ready(self) -> Path:
        place = self.place()
        if place is None or not (place / source.TOOLS).is_file():
            raise PygmalionError("not_found", "router_no_assistant", path=str(place or ""))
        return place

    def folder(self, name: str) -> Path:
        path = self.root / slug(name, 60)
        if not name or not source.has_model(path):
            raise PygmalionError("not_found", "router_unknown", name=name)
        return path

    def free_name(self) -> str:
        """One name per training: the day, and a number from the second of that day on. A number is not used twice, even when its training is gone."""
        day = time.strftime("%Y-%m-%d", time.localtime(self.clock()))
        rest = [p.name[len(day):] for p in self.root.glob(f"{day}*")] if self.root.is_dir() else []
        last = max([1 if not r else int(r[1:]) for r in rest if not r or r[1:].isdigit()], default=0)
        return f"{day}-{last + 1}" if last else day

    # ------------------------------------------------------------------ what there is
    def in_use(self, place: Optional[Path] = None) -> dict[str, Any]:
        """The model in the assistant's folder: its id and, when it was made here, the training it is."""
        place = place or self.place()
        if not source.has_model(place):
            return {"id": "", "training": ""}
        model = str(source.read_json(place / "encoder.json", {}).get("id") or "")
        return {"id": model, "training": next((r["name"] for r in self.trainings() if r["id"] == model), "")}

    def trainings(self) -> list[dict[str, Any]]:
        """Newest first."""
        rows = []
        for path in self.root.iterdir() if self.root.is_dir() else ():
            result = source.read_json(path / "result.json", None)
            if result and source.has_model(path):
                rows.append({"name": path.name, **result})
        return sorted(rows, key=lambda r: -float(r.get("made") or 0))

    def view(self) -> dict[str, Any]:
        place = self.place()
        there = place is not None and (place / source.TOOLS).is_file()
        used = self.in_use(place)
        rows = self.trainings()
        return {"folder": str(place) if there else "", "tools": len(source.read_json(place / source.TOOLS, [])) if there else 0, "asked": source.count_asked(place) if there else 0,
                "lessons": there and self.lessons(place) is not None, "in_use": used, "has_model": source.has_model(place), "can_go_back": source.has_model(self.root / BEFORE),
                "base": BASE, "trainings": [{**r, "in_use": bool(used["id"]) and r["id"] == used["id"]} for r in rows]}

    def lessons(self, place: Path) -> Optional[Path]:
        """The written requests of the model in use: the ones that came with it, or those of the newest training."""
        used = self.in_use(place)["training"]
        rows = [place / source.LESSONS, *([self.root / used / source.LESSONS] if used else []), *(self.root / r["name"] / source.LESSONS for r in self.trainings())]
        return next((p for p in rows if p.is_file()), None)

    # ------------------------------------------------------------------ a training
    def material(self, job: Path) -> dict[str, Any]:
        """Copy what the run learns from into the folder of its job. ``without`` lists the tools with no request, written or solved."""
        place = self.ready()
        tools = source.read_json(place / source.TOOLS, [])
        solved = source.asked(place)
        atomic.write_text_atomic(job / source.TOOLS, json.dumps(tools, ensure_ascii=False))
        source.write_rows(job / "asked.jsonl", solved)
        rows = []
        path = self.lessons(place)
        if path is not None:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        known = {x for r in rows for x in r.get("t") or ()} | {x for r in solved for x in r["tools"]}
        return {"place": place, "tools": tools, "asked": len(solved), "lessons": rows, "without": [t for t in tools if t["id"] not in known]}

    def keep(self, name: str, result: dict[str, Any], lessons: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Close a training: its figures and the written requests, and forget the oldest ones."""
        folder = self.root / name
        with gzip.open(folder / source.LESSONS, "wt", encoding="utf-8") as handle:
            for row in lessons:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        row = {"id": str(source.read_json(folder / "encoder.json", {}).get("id") or name), "made": self.clock(), **result}
        atomic.write_text_atomic(folder / "result.json", json.dumps(row, ensure_ascii=False))
        used = self.in_use()["training"]
        for old in [r["name"] for r in self.trainings() if r["name"] not in (used, name)][KEEP - 1:]:
            shutil.rmtree(self.root / old, ignore_errors=True)
        return {"name": name, **row}

    # ------------------------------------------------------------------ putting one in place
    def use(self, name: str) -> dict[str, Any]:
        """Put a training in the assistant's folder, or the model there was before (``before``). The assistant notices within a minute and reads its
        tools again with the new one while it goes on answering with the old way of choosing."""
        place = self.ready()
        folder = self.folder(name)
        with self._lock:
            if source.has_model(place) and folder.name != BEFORE and not self.in_use(place)["training"]:
                self._copy(place, self.root / BEFORE)
            self._copy(folder, place)
        return self.view()

    @staticmethod
    def _copy(origin: Path, target: Path) -> None:
        """All the files beside their place first, then each one over the old; ``router.json``, which the assistant watches, the last."""
        target.mkdir(parents=True, exist_ok=True)
        names = [n for n in (source.LESSONS, *source.MODEL_FILES) if (origin / n).is_file()]
        for name in names:
            shutil.copyfile(origin / name, target / f"{name}.new")
        for name in names:
            atomic.replace_with_retry(target / f"{name}.new", target / name)
        os.utime(target / "router.json")
