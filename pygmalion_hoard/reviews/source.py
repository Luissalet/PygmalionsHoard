"""Deliveries and their verdicts, read from the board's database (always read-only).

One record is one delivery (a task and a submission revision) with what was known when it was submitted and, apart, what the review said:

* ``task_*``, ``text``, ``commits``, ``previous``: the input. The task is taken as it was at that moment (its edits are replayed), and
  ``previous`` holds only the verdicts written before the delivery. Nothing dated after the delivery is ever copied into these fields.
* ``label`` (1 = changes were asked for this revision), ``reason``, ``verdicts`` and ``flags``: the outcome. ``flags`` says how much the
  verdict can be trusted (see ``quality``).
"""

from __future__ import annotations

import collections
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional

SUBMITTED = re.compile(r"\n\nSubmission revision: (\d+)\nCommits: ([^\n]*)")
REVIEWED = re.compile(r"Reviewed submission revision: (\d+)\nCommits: [^\n]*\n*")
HASH = re.compile(r"\b[0-9a-f]{7,40}\b")
BURST_S, BURST_N = 300.0, 5         # five verdicts by one reviewer within five minutes are a batch, not five readings
SHORT_CHARS = 160
NOTE_AUTHOR = "revisor"             # who signs the notes of the served system on the board


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _json(raw: Any, default: Any) -> Any:
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return default
    return value if isinstance(value, type(default)) else default


def _edits(db: sqlite3.Connection) -> dict[int, list[tuple[float, dict[str, Any], dict[str, Any]]]]:
    out: dict[int, list[tuple[float, dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
    try:
        rows = db.execute("SELECT task_id, created, before_json, after_json FROM task_edits ORDER BY task_id, revision")
    except sqlite3.OperationalError:
        return out
    for r in rows:
        out[int(r["task_id"])].append((float(r["created"] or 0), _json(r["before_json"], {}), _json(r["after_json"], {})))
    return out


def task_at(task: dict[str, Any], edits: list[tuple[float, dict[str, Any], dict[str, Any]]], when: float) -> dict[str, str]:
    """Title, body and acceptance as they were at ``when``: the last edit before it, or what the first later edit replaced."""
    state = {k: str(task.get(k) or "") for k in ("title", "body", "acceptance")}
    past = [after for created, _b, after in edits if created <= when]
    later = [before or after for created, before, after in edits if created > when]
    known = past[-1] if past else (later[0] if later else {})
    merged: dict[str, Any] = {}
    for after in past:
        merged.update(after)
    for key in state:
        value = merged.get(key, known.get(key))
        if value is not None:
            state[key] = str(value)
    return state


def verdict_text(body: str) -> str:
    return REVIEWED.sub("", body, count=1).strip()


def _shape(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[0-9a-f]{7,40}|\d+", "#", text)).strip()


def deliveries(db: sqlite3.Connection, *, skip_spaces: Iterable[str] = (), waiting: Optional[tuple[int, int]] = None) -> list[dict[str, Any]]:
    """Every delivery that got a verdict, oldest first. ``waiting`` = ``(task, revision)`` adds that one even if nobody has reviewed it yet
    (``label`` is then None): the same reading serves to learn and to answer."""
    skip = set(skip_spaces)
    tasks = {int(r["id"]): dict(r) for r in db.execute("SELECT * FROM tasks")}
    edits = _edits(db)
    threads: dict[int, list[sqlite3.Row]] = collections.defaultdict(list)
    for m in db.execute("SELECT m.id, m.author, m.kind, m.body, m.mentions, m.created, th.task_id FROM messages m JOIN threads th ON th.id=m.thread_id "
                        "WHERE th.task_id IS NOT NULL ORDER BY m.id"):
        threads[int(m["task_id"])].append(m)
    records: list[dict[str, Any]] = []
    given: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)          # reviewer -> (when, delivery id)
    shapes: collections.Counter[str] = collections.Counter()
    for tid, messages in threads.items():
        task = tasks.get(tid)
        if task is None or str(task.get("space_id") or "") in skip:
            continue
        opened: dict[int, dict[str, Any]] = {}
        last_rev: Optional[int] = None
        verdicts: list[dict[str, Any]] = []
        for position, m in enumerate(messages):
            body = str(m["body"] or "")
            if m["kind"] == "proposal":
                found = None
                for found in SUBMITTED.finditer(body):
                    pass
                if not found:
                    continue
                last_rev = int(found[1])
                was = task_at(task, edits.get(tid, []), float(m["created"]))
                opened[last_rev] = {
                    "id": f"{tid}r{last_rev}", "task": tid, "revision": last_rev, "message": int(m["id"]), "created": float(m["created"]),
                    "space": str(task.get("space_id") or ""), "repo": str(task.get("repo") or ""), "kind": str(task.get("kind") or ""),
                    "priority": task.get("priority"), "task_created": float(task.get("created") or 0),
                    "task_title": was["title"], "task_body": was["body"], "task_acceptance": was["acceptance"],
                    "owner": str(m["author"] or ""), "asked": [a for a in _json(m["mentions"], []) if isinstance(a, str)][:3],
                    "text": body[:found.start()].strip(), "blocks": body[found.end():].strip()[:4000],
                    "commits": list(dict.fromkeys(HASH.findall(found[2]))),
                    "messages_before": position,
                    "previous": [{k: v[k] for k in ("revision", "verdict", "text")} for v in verdicts],
                    "verdicts": [],
                }
            elif m["kind"] == "system" and m["author"] == NOTE_AUTHOR and last_rev in opened:
                opened[last_rev]["noted"] = True
            elif m["kind"] in ("approve", "changes"):
                said = REVIEWED.search(body)
                rev = int(said[1]) if said else last_rev
                verdict = {"revision": rev, "verdict": m["kind"], "text": verdict_text(body), "author": str(m["author"] or ""), "created": float(m["created"])}
                verdicts.append(verdict)
                if rev in opened:
                    opened[rev]["verdicts"].append(verdict)
                    given[verdict["author"]].append((verdict["created"], opened[rev]["id"]))
                    if m["kind"] == "approve":
                        shapes[_shape(verdict["text"])[:120]] += 1
        records += [r for r in opened.values() if r["verdicts"] or (tid, r["revision"]) == waiting]
    bursts = _bursts(given)
    for r in records:
        if r["verdicts"]:
            outcome(r, bursts, shapes)
        else:
            r.update(label=None, reason="", reviewer="", decided=float("inf"), latency_s=None, flags=[], routine=False)
    records.sort(key=lambda r: (r["created"], r["message"]))
    return records


def _bursts(given: dict[str, list[tuple[float, str]]]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for author, rows in given.items():
        rows.sort()
        start = 0
        for end in range(len(rows)):
            while rows[end][0] - rows[start][0] > BURST_S:
                start += 1
            if end - start + 1 >= BURST_N:
                out |= {(author, rid) for _when, rid in rows[start:end + 1]}
    return out


def outcome(r: dict[str, Any], bursts: set[tuple[str, str]], shapes: "collections.Counter[str]") -> None:
    """The label and how much to trust it. ``routine`` = a formula, a batch or a couple of words; ``split`` = the reviewers did not agree."""
    asked = [v for v in r["verdicts"] if v["verdict"] == "changes"]
    r["label"] = 1 if asked else 0
    deciding = asked[0] if asked else r["verdicts"][0]
    r["reason"] = deciding["text"]
    r["reviewer"] = deciding["author"]
    r["decided"] = max(v["created"] for v in r["verdicts"])
    r["latency_s"] = round(deciding["created"] - r["created"], 1)
    flags = []
    shape = _shape(deciding["text"])
    if len(shape) < SHORT_CHARS:
        flags.append("short")
    if not asked and shapes[shape[:120]] >= 3:
        flags.append("formula")
    if (deciding["author"], r["id"]) in bursts:
        flags.append("batch")
    if r["latency_s"] < 45:
        flags.append("instant")
    if len({v["verdict"] for v in r["verdicts"]}) > 1:
        flags.append("split")
    if r.get("noted"):
        flags.append("noted")                   # whoever reviewed had read the note: the verdict is not independent of it
    r["flags"] = flags
    r["routine"] = not asked and bool({"short", "formula", "batch"} & set(flags) or ("instant" in flags and len(shape) < 400))


def split_by_time(records: list[dict[str, Any]], valid: float = 0.12, test: float = 0.18) -> dict[str, list[dict[str, Any]]]:
    """Oldest for training, then validation, then test. A later part drops the tasks an earlier part already saw, and the training part drops
    what was still undecided when validation starts (its verdict belongs to the future)."""
    rows = sorted(records, key=lambda r: (r["created"], r["message"]))
    n = len(rows)
    if n < 10:
        return {"train": rows, "valid": [], "test": []}
    cut_test, cut_valid = rows[int(n * (1 - test))]["created"], rows[int(n * (1 - test - valid))]["created"]
    parts: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    for r in rows:
        name = "train" if r["created"] < cut_valid else ("valid" if r["created"] < cut_test else "test")
        limit = {"train": cut_valid, "valid": cut_test}.get(name)
        if limit is not None and r["decided"] >= limit:
            continue
        parts[name].append(r)
    seen = {r["task"] for r in rows if r["created"] < cut_valid}
    parts["valid"] = [r for r in parts["valid"] if r["task"] not in seen]
    seen |= {r["task"] for r in rows if r["created"] < cut_test}
    parts["test"] = [r for r in parts["test"] if r["task"] not in seen]
    return parts
