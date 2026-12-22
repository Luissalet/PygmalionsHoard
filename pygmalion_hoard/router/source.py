"""What the assistant keeps about choosing tools, read where it lives: its ``tool_router`` folder.

* ``model.onnx``, ``tokenizer.json``, ``encoder.json`` and ``router.json``: the model in use;
* ``tools.json``: every tool as that model reads it, rewritten by the assistant when its catalogue changes;
* ``asked.sqlite3``: which tools solved each past request (no texts), and beside the folder ``app.db``, the chats where the texts are;
* ``lessons.jsonl.gz``: the written requests the model in use learned from, when it came with them.

Both databases are opened read-only. The texts are the person's: they go to the folder of the job that learns from them, and that copy is
deleted when it ends.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable, Optional

MODEL_FILES = ("model.onnx", "tokenizer.json", "encoder.json", "router.json")
TOOLS, ASKED, LESSONS = "tools.json", "asked.sqlite3", "lessons.jsonl.gz"
CHATS = "app.db"
BESIDE = ("Faustus", "faustus")                     # the assistant installed beside this app
LONGEST = 1500


def read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)


def beside(near: Optional[Path]) -> Optional[Path]:
    """The folder of an assistant installed beside this app, when it has written its tools there."""
    rows = [near / name / "data" / "tool_router" for name in BESIDE] if near else []
    return next((p for p in rows if (p / TOOLS).is_file()), None)


def has_model(folder: Optional[Path]) -> bool:
    return bool(folder) and all((folder / name).is_file() for name in MODEL_FILES)


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def said(content: Any) -> str:
    """The text of a message: plain, or the text parts of one with pictures or files."""
    text = str(content or "")
    if text[:1] == "[":
        try:
            parts = json.loads(text)
        except ValueError:
            return text.strip()
        if isinstance(parts, list):
            text = " ".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
    return text.strip()


def count_asked(folder: Path) -> int:
    path = folder / ASKED
    if not path.is_file():
        return 0
    try:
        with closing(read_only(path)) as db:
            return int(db.execute("SELECT count(*) FROM asked").fetchone()[0])
    except sqlite3.Error:
        return 0


def asked(folder: Path, limit: int = 20000) -> list[dict[str, Any]]:
    """The person's solved requests, oldest first: ``{at, text, tools}``. A request whose chat was deleted is no longer there."""
    path, chats = folder / ASKED, folder.parent / CHATS
    if not path.is_file() or not chats.is_file():
        return []
    with closing(read_only(path)) as db:
        rows = db.execute("SELECT message_id, at, tools FROM asked ORDER BY at DESC LIMIT ?", (int(limit),)).fetchall()
    out: list[dict[str, Any]] = []
    with closing(read_only(chats)) as db:
        for start in range(0, len(rows), 400):
            part = rows[start:start + 400]
            marks = ",".join("?" * len(part))
            texts = dict(db.execute(f"SELECT id, content FROM chat_messages WHERE id IN ({marks})", [r[0] for r in part]).fetchall())
            for message, at, tools in part:
                text = said(texts.get(message))
                if 2 < len(text) <= LONGEST:
                    out.append({"at": at, "text": text, "tools": json.loads(tools)})
    out.reverse()
    return out


def write_rows(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
