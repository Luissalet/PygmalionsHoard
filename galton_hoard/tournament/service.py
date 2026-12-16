"""The tournament of the agent bench: reads the job folders the trial runner left (never writes there), keeps the notes and makes the report files.

Settings: ``tournament.duels`` (one line per duel, in order: ``job prefix = rival | build label``), ``tournament.rival_jobs`` (patterns of the rivals'
job folders, with ``{rival}``), ``tournament.focus`` and ``tournament.wins_needed``. The folders are the ones of the agent bench
(``agentbench.jobs_dir``), named ``<prefix>-<benchmark>-<harness>[-suffix]``.
"""

from __future__ import annotations

import csv
import fnmatch
import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ..agentbench.harbor import read_trial
from ..agentbench.spec import CATALOGUE
from ..briefbench import shot
from ..errors import GaltonError
from ..hoard_link.atomic import read_json, write_bytes_atomic, write_json_atomic
from ..util import new_id
from . import report, table

FORMATS = ("html", "png", "md", "csv", "json")
MEDIA = {"html": "text/html; charset=utf-8", "png": "image/png", "md": "text/markdown; charset=utf-8", "csv": "text/csv; charset=utf-8",
         "json": "application/json; charset=utf-8"}


class Tournament:
    def __init__(self, settings: Any, *, data_dir: Path, jobs_dir: Callable[[], Path], clock: Callable[[], float] = time.time):
        self.settings, self.jobs_dir, self.clock = settings, jobs_dir, clock
        self.root = Path(data_dir) / "tournament"
        self._rows: dict[str, tuple[tuple[int, int], Optional[dict[str, Any]]]] = {}
        self._lock = threading.Lock()

    # -------------------------------------------------------------- reading
    def _trial(self, path: Path, bench: str, job: str) -> Optional[dict[str, Any]]:
        """One finished trial, read once per version of its file."""
        try:
            st = path.stat()
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_size)
        held = self._rows.get(str(path))
        if held and held[0] == sig:
            return held[1]
        row: Optional[dict[str, Any]] = None
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if st.st_size else None
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict) and data.get("finished_at"):
            cfg, info = data.get("config") or {}, data.get("agent_info") or {}
            row = read_trial(data)
            row.update(benchmark=bench, job=job, trial_dir=str(path.parent), checksum=str(data.get("task_checksum") or ""),
                       model=str((info.get("model_info") or {}).get("name") or ""),
                       tokens_in=row["tokens_in"] or None, tokens_out=row["tokens_out"] or None,          # an adapter that counts nothing writes 0
                       time_limit=round(float(cfg.get("timeout_multiplier") or 1) * float(cfg.get("agent_timeout_multiplier") or 1), 3))
        self._rows[str(path)] = (sig, row)
        return row

    def _jobs(self) -> dict[str, str]:
        """Job folder -> benchmark, for the folders whose second part is a benchmark of the catalogue."""
        known = {b.id for b in CATALOGUE}
        try:
            names = [e.name for e in os.scandir(self.jobs_dir()) if e.is_dir()]
        except OSError:
            return {}
        return {n: n.split("-")[1] for n in names if n.count("-") >= 2 and n.split("-")[1] in known}

    def _collect(self, jobs: dict[str, str], patterns: list[str]) -> list[dict[str, Any]]:
        rows = []
        for job in sorted(n for n in jobs if any(fnmatch.fnmatchcase(n, p) for p in patterns)):
            for entry in os.scandir(self.jobs_dir() / job):
                if entry.is_dir():
                    row = self._trial(Path(entry.path) / "result.json", jobs[job], job)
                    if row:
                        rows.append(row)
        return rows

    def config(self) -> dict[str, Any]:
        lines = list(self.settings.get("tournament.duels") or [])
        duels, bad = table.parse_duels(lines)
        return {"lines": lines, "duels": duels, "unreadable_lines": bad, "focus": str(self.settings.get("tournament.focus") or "faustus"),
                "rival_jobs": [p for p in self.settings.get("tournament.rival_jobs") or [] if "{rival}" in p],
                "wins_needed": int(self.settings.get("tournament.wins_needed") or 2), "jobs_dir": str(self.jobs_dir())}

    def _rows_of(self, cfg: dict[str, Any], duel_id: str = "", rival: str = "") -> list[dict[str, Any]]:
        patterns = [f"{duel_id}-*-{cfg['focus']}*"] if duel_id else [p.replace("{rival}", rival) for p in cfg["rival_jobs"]]
        with self._lock:
            return self._collect(self._jobs(), patterns)

    def table(self) -> dict[str, Any]:
        cfg = self.config()
        if not cfg["duels"]:
            raise GaltonError("invalid", "tn_no_duels")
        mine = {d["id"]: self._rows_of(cfg, duel_id=d["id"]) for d in cfg["duels"]}
        rivals = {r: self._rows_of(cfg, rival=r) for r in {d["rival"] for d in cfg["duels"]}}
        out = table.build(cfg["duels"], mine, rivals, focus=cfg["focus"], benches=[{"id": b.id, "title": b.title} for b in CATALOGUE],
                          wins_needed=cfg["wins_needed"], notes=self.notes())
        return {**out, "unreadable_lines": cfg["unreadable_lines"], "read_ts": self.clock()}

    def duel(self, ref: str) -> dict[str, Any]:
        """One duel with every task: who solved it, how long each took and the folders of the two trials."""
        cfg = self.config()
        spec = next((d for d in cfg["duels"] if d["id"] == ref), None)
        if spec is None:
            raise GaltonError("not_found", "tn_no_duel", ref=ref, options=", ".join(d["id"] for d in cfg["duels"]) or "-")
        a, b = table.Side(self._rows_of(cfg, duel_id=ref)), table.Side(self._rows_of(cfg, rival=spec["rival"]))
        keep = ("passed", "reason", "agent_s", "tokens_in", "tokens_out", "trial_dir")
        tasks = [{"benchmark": k[0], "task": k[1], "focus": {x: a.verdicts[k].get(x) for x in keep} if k in a.verdicts else None,
                  "rival": {x: b.verdicts[k].get(x) for x in keep} if k in b.verdicts else None} for k in sorted(set(a.verdicts) | set(b.verdicts))]
        return {"focus": cfg["focus"], "duel": next(d for d in self.table()["duels"] if d["id"] == ref), "tasks": tasks}

    # -------------------------------------------------------------- notes
    @property
    def _notes_path(self) -> Path:
        return self.root / "notes.json"

    def notes(self) -> list[dict[str, Any]]:
        data = read_json(self._notes_path, [])
        return [n for n in data if isinstance(n, dict) and n.get("id")] if isinstance(data, list) else []

    def _save_notes(self, notes: list[dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self._notes_path, notes)

    def note_save(self, *, id: str = "", duel: str = "", text: str = "", text_en: str = "", benchmark: str = "", tasks: Optional[list[str]] = None,
                  exclude: bool = False) -> dict[str, Any]:
        duels = [d["id"] for d in self.config()["duels"]]
        if duel and duel not in duels:
            raise GaltonError("not_found", "tn_no_duel", ref=duel, options=", ".join(duels) or "-")
        notes = self.notes()
        if id and not any(n["id"] == id for n in notes):
            raise GaltonError("not_found", "tn_no_note", id=id)
        if tasks:
            known = {table.short(r["task"]) for r in (self._rows_of(self.config(), duel_id=duel) if duel else [r for d in duels for r in self._rows_of(self.config(), duel_id=d)])}
            unknown = [t for t in tasks if table.short(t) not in known]
            if unknown:
                raise GaltonError("invalid", "tn_no_task", tasks=", ".join(unknown))
        row = {"id": id or new_id("tn"), "duel": duel, "text": text.strip(), "text_en": text_en.strip(), "benchmark": benchmark, "tasks": list(tasks or []),
               "exclude": bool(exclude and tasks), "ts": self.clock()}
        self._save_notes([row if n["id"] == id else n for n in notes] if id else [*notes, row])
        return row

    def note_remove(self, id: str) -> dict[str, Any]:
        notes = self.notes()
        if not any(n["id"] == id for n in notes):
            raise GaltonError("not_found", "tn_no_note", id=id)
        self._save_notes([n for n in notes if n["id"] != id])
        return {"removed": id}

    # -------------------------------------------------------------- report files
    def csv_text(self, data: dict[str, Any]) -> str:
        stream = io.StringIO(newline="")
        out = csv.writer(stream, lineterminator="\r\n")
        out.writerow(["duel", "harness", "build", "benchmark", "solved", "tasks", "agent_seconds_mean", "tokens_in_mean", "tokens_out_mean", "result_for_focus"])
        for d in data["duels"]:
            results = {b["benchmark"]: b["result"] for b in d["benchmarks"]} | {"total": d["total"]["result"]}
            for side, name in (("focus", data["focus"]), ("rival", d["rival"])):
                for bench, c in d["cells"][side].items():
                    if c["n"]:
                        out.writerow([d["id"], name, " ".join(d["builds"][side]), bench, c["passed"], c["n"], c["agent_s_mean"], c["tokens_in_mean"],
                                      c["tokens_out_mean"], results.get(bench, "")])
        return stream.getvalue()

    def content(self, fmt: str, lang: str = "es") -> bytes:
        """The report in one of ``FORMATS``; the picture is the same page, drawn by a headless browser."""
        if fmt not in FORMATS:
            raise GaltonError("invalid", "tn_format", format=fmt, options=", ".join(FORMATS))
        data = self.table()
        if fmt == "json":
            return json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8")
        if fmt == "csv":
            return b"\xef\xbb\xbf" + self.csv_text(data).encode("utf-8")
        if fmt == "md":
            return report.markdown(data, lang).encode("utf-8")
        page = report.html(data, lang).encode("utf-8")
        return page if fmt == "html" else self._picture(page)

    def _picture(self, page: bytes) -> bytes:
        python = shot.browser_python(str(self.settings.get("briefbench.browser_python") or ""), str(self.settings.get("videobench.browser_python") or ""))
        with tempfile.TemporaryDirectory(prefix="galton-tn-") as tmp:
            src = Path(tmp) / "report.html"
            src.write_bytes(page)
            done = shot.render(src, Path(tmp) / "out", python=python, settle_ms=150, motion_ms=0, width=1200, height=900, scale=2, full_page=True)
            if not done.get("ok"):
                raise GaltonError("unavailable", "tn_picture", error=str(done.get("error") or ""))
            return (Path(tmp) / "out" / "shot.png").read_bytes()

    def export(self, fmt: str = "html", *, lang: str = "es", folder: str = "") -> dict[str, Any]:
        """Write the report to ``folder`` (the app's data folder when empty) and say where."""
        target = Path(folder).expanduser() if folder else self.root / "exports"
        if folder and not target.is_absolute():
            raise GaltonError("invalid", "tn_folder", folder=folder)
        data = self.content(fmt, lang)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{'torneo' if lang == 'es' else 'tournament'}-{time.strftime('%Y%m%d-%H%M', time.localtime(self.clock()))}.{fmt}"
        write_bytes_atomic(path, data)
        return {"path": str(path), "format": fmt, "bytes": len(data), "url": f"/evaluation/api/tournament/report.{fmt}?lang={lang}"}
