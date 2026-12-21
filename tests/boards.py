"""An invented board database: deliveries, verdicts and edits, with the traps the reader has to avoid."""

from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

DAY = 86400.0
START = 1_790_000_000.0


def make_board(path: Path, n: int = 160, seed: int = 5) -> Path:
    """``n`` tasks with one or two deliveries. Deliveries by ``careless`` come back more often, and more when they carry no commit."""
    rng = random.Random(seed)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE tasks (id INTEGER PRIMARY KEY, title TEXT, body TEXT, acceptance TEXT DEFAULT '', repo TEXT, kind TEXT, priority INTEGER, space_id TEXT, owner TEXT,
                            created REAL, submission_revision INTEGER);
        CREATE TABLE threads (id INTEGER PRIMARY KEY, task_id INTEGER);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id INTEGER, author TEXT, kind TEXT, body TEXT, mentions TEXT, created REAL);
        CREATE TABLE task_edits (task_id INTEGER, revision INTEGER, author TEXT, created REAL, kind TEXT, before_json TEXT, after_json TEXT);
    """)

    def say(tid: int, author: str, kind: str, body: str, when: float, mentions: tuple = ()) -> None:
        db.execute("INSERT INTO messages(thread_id,author,kind,body,mentions,created) VALUES(?,?,?,?,?,?)", (tid, author, kind, body, json.dumps(list(mentions)), when))

    for tid in range(1, n + 1):
        when = START + tid * DAY / 4
        owner = "careless" if rng.random() < 0.4 else "careful"
        risky = rng.random() < (0.75 if owner == "careless" else 0.12)
        commits = "" if risky and rng.random() < 0.5 else f"{tid:07x}abc"
        db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)", (tid, f"Task {tid}", "FINAL BODY written after the review", "", "Shop" if tid % 2 else "Library", "feature", 2,
                                                                      "main", owner, when - 3600, 2 if risky else 1))
        db.execute("INSERT INTO threads VALUES(?,?)", (tid, tid))
        db.execute("INSERT INTO task_edits VALUES(?,?,?,?,?,?,?)", (tid, 0, owner, when - 3600, "create", None, json.dumps({"title": f"Task {tid}", "body": f"Body {tid}", "acceptance": ""})))
        db.execute("INSERT INTO task_edits VALUES(?,?,?,?,?,?,?)", (tid, 1, "boss", when + 7200, "edit", json.dumps({"body": f"Body {tid}"}), json.dumps({"body": "FINAL BODY written after the review"})))
        say(tid, owner, "proposal", f"Done, tests pass.{' Pending: the export.' if risky else ''}\n\nSubmission revision: 1\nCommits: {commits or '(none)'}", when, ("checker",))
        say(tid, owner, "comment", "LATE NOTE after the delivery", when + 60)
        if risky:
            say(tid, "checker", "changes", f"Reviewed submission revision: 1\nCommits: {commits or '(none)'}\n\nThe suite passes. Falta una prueba de la exportación en shop/export.py.", when + 900)
            say(tid, owner, "proposal", "Test added.\n\nSubmission revision: 2\nCommits: " + f"{tid:07x}def", when + 5000, ("checker",))
            say(tid, "checker", "approve", f"Reviewed submission revision: 2\nCommits: {tid:07x}def\n\nThe export has its test now and the whole suite passes on a clean copy of the repository.", when + 5600)
        else:
            say(tid, "checker", "approve", f"Reviewed submission revision: 1\nCommits: {commits or '(none)'}\n\nChecked on a clean copy: task {tid} does what it says and the suite of {rng.randint(20, 900)} tests passes. " + "x" * rng.randint(100, 200), when + 700)
    last = n + 1
    db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)", (last, "Waiting", "Nobody looked yet", "", "Shop", "feature", 2, "main", "careless", START + last * DAY / 4, 1))
    db.execute("INSERT INTO threads VALUES(?,?)", (last, last))
    say(last, "careless", "proposal", "Done. Pending: the export.\n\nSubmission revision: 1\nCommits: (none)", START + last * DAY / 4 + 60, ("checker",))
    db.commit()
    db.close()
    return path
