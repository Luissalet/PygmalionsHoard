"""What can be counted in a delivery without reading it. The simple model the trained one has to beat learns from these numbers.

The rates (how often this author, repository or reviewer ended in changes) are computed in time order and only from verdicts that were
already written when the delivery was made."""

from __future__ import annotations

import bisect
import collections
import math
import re
from typing import Any

from .render import DOC_PATH, TEST_PATH, files_of

WORDS = {
    "says_pending": r"\b(pendiente|falta|faltan|queda por|por ver|sin comprobar|no comprob|no probad|sin probar|todo:|pending|not tested|untested)",
    "says_tested": r"\b(pytest|vitest|pruebas?|tests?|suite|passed|superad|en verde|pass)\b",
    "says_failed": r"\b(fall[oóa]|falla[ns]?|fail(ed|ure|s)?|rojo|error(es)?|regresi[oó]n)\b",
    "says_browser": r"\b(navegador|chrome|chromium|playwright|captura|screenshot|browser|cdp)\b",
    "says_live": r"\b(en vivo|en marcha|instancia|api real|mcp|servidor|extremo a extremo|end to end)\b",
    "says_limit": r"\b(l[ií]mite|solo|no se |no he |fuera de alcance|excepto|salvo|only|except)\b",
}
_WORDS = {k: re.compile(v, re.I) for k, v in WORDS.items()}
UI_PATH = re.compile(r"\.(jsx|tsx|css|html|vue|svelte)$", re.I)
CATEGORIES = ("repo", "space", "kind")


class Rates:
    """Share of changes per key among the verdicts written before a moment, pulled towards the global share when there are few."""

    def __init__(self, records: list[dict[str, Any]], key: str, prior: float = 8.0):
        self.prior = prior
        rows: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
        records = [r for r in records if r["label"] is not None]
        for r in records:
            keys = r["asked"][:1] if key == "asked" else [r[key]]
            if key == "asked":
                keys = [r["reviewer"]]           # learned from who did review, looked up with who was asked
            for k in keys:
                if k:
                    rows[str(k).lower()].append((r["decided"], r["label"]))
        self.rows = {k: self._index(v) for k, v in rows.items()}
        self.all = self._index([(r["decided"], r["label"]) for r in records])

    @staticmethod
    def _index(rows: list[tuple[float, int]]) -> tuple[list[float], list[int]]:
        rows.sort()
        total, sums = 0, [0]
        for _t, y in rows:
            total += y
            sums.append(total)
        return [t for t, _y in rows], sums

    @staticmethod
    def _before(index: tuple[list[float], list[int]], when: float) -> tuple[int, int]:
        n = bisect.bisect_left(index[0], when)
        return n, index[1][n]

    def counts(self, key: str, when: float) -> tuple[int, int]:
        """``(sent back, reviewed)`` before ``when``."""
        n, y = self._before(self.rows.get(str(key or "").lower(), ([], [0])), when)
        return y, n

    def at(self, key: str, when: float) -> tuple[float, int]:
        n_all, y_all = self._before(self.all, when)
        base = (y_all + 5) / (n_all + 20)
        n, y = self._before(self.rows.get(str(key or "").lower(), ([], [0])), when)
        return (y + self.prior * base) / (n + self.prior), n


def numbers(r: dict[str, Any], rates: dict[str, Rates]) -> dict[str, float]:
    changes = r.get("changes") or []
    files = files_of(changes)
    added, removed = sum(f[1] for f in files), sum(f[2] for f in files)
    tests = [f for f in files if TEST_PATH.search(f[0])]
    docs = [f for f in files if DOC_PATH.search(f[0])]
    code = [f for f in files if f not in tests and f not in docs]
    text = r["text"]
    asked = r["asked"][0] if r["asked"] else ""
    out: dict[str, float] = {
        "commits": len(r["commits"]), "no_commit": not r["commits"], "commits_unread": bool(r["commits"]) and not changes,
        "files": math.log1p(len(files)), "added": math.log1p(added), "removed": math.log1p(removed),
        "code_lines": math.log1p(sum(f[1] + f[2] for f in code)), "test_lines": math.log1p(sum(f[1] + f[2] for f in tests)),
        "has_tests": bool(tests), "code_without_tests": bool(code) and not tests and bool(changes), "only_docs": bool(files) and len(docs) == len(files),
        "touches_ui": any(UI_PATH.search(f[0]) for f in files), "biggest_file": math.log1p(max([f[1] + f[2] for f in files] or [0])),
        "merge_commit": any(c["parents"] > 1 for c in changes),
        "revision": min(r["revision"], 10), "first": r["revision"] == 1,
        "previous": len(r["previous"]), "previous_changes": sum(v["verdict"] == "changes" for v in r["previous"]),
        "last_was_changes": bool(r["previous"]) and r["previous"][-1]["verdict"] == "changes",
        "text": math.log1p(len(text)), "text_lines": math.log1p(text.count("\n")), "numbers_in_text": math.log1p(len(re.findall(r"\d+", text))),
        "task": math.log1p(len(r["task_body"])), "acceptance": bool(r["task_acceptance"]), "messages_before": math.log1p(r["messages_before"]),
        "task_age_h": math.log1p(max(0.0, r["created"] - r["task_created"]) / 3600), "priority": float(r["priority"] or 0), "asked_someone": bool(asked),
    }
    for name, pattern in _WORDS.items():
        out[name] = math.log1p(len(pattern.findall(text)))
    for name, key in (("owner", r["owner"]), ("repo", r["repo"]), ("space", r["space"]), ("asked", asked)):
        if name in rates:
            rate, seen = rates[name].at(key, r["created"])
            out[f"{name}_rate"], out[f"{name}_seen"] = rate, math.log1p(seen)
    return {k: float(v) for k, v in out.items()}


#: What can be said out loud of a number, when it holds: ``(column, does it hold?, key)``. The words are in ``messages`` and in the interface.
SAYABLE = (
    ("code_without_tests", lambda v, _r: v > 0, "why_no_tests"),
    ("previous_changes", lambda v, _r: v > 0, "why_sent_back"),
    ("no_commit", lambda v, _r: v > 0, "why_no_commit"),
    ("commits_unread", lambda v, _r: v > 0, "why_unread"),
    ("says_pending", lambda v, _r: v > 0, "why_pending"),
    ("added", lambda v, _r: v > math.log1p(400), "why_big"),
    ("biggest_file", lambda v, _r: v > math.log1p(300), "why_big_file"),
    ("touches_ui", lambda v, _r: v > 0, "why_ui"),
    ("owner_rate", lambda v, r: r["owner_seen"] >= math.log1p(4) and v > 0.3, "why_author"),
    ("asked_rate", lambda v, r: r["asked_seen"] >= math.log1p(4) and v > 0.3, "why_reviewer"),
    ("repo_rate", lambda v, r: r["repo_seen"] >= math.log1p(8) and v > 0.3, "why_repo"),
)


def spoken(row: dict[str, float], pushes: dict[str, float], limit: int = 3) -> list[dict[str, Any]]:
    """The numbers that push this delivery towards changes the most and that mean something to a person: ``[{key, push, value}]``."""
    out = [{"key": key, "push": round(pushes.get(name, 0.0), 3), "value": round(row[name], 4)} for name, holds, key in SAYABLE
           if pushes.get(name, 0.0) > 0.05 and holds(row[name], row)]
    return sorted(out, key=lambda x: -x["push"])[:limit]


def rate_tables(records: list[dict[str, Any]]) -> dict[str, Rates]:
    return {k: Rates(records, k) for k in ("owner", "repo", "space", "asked")}


def history_line(r: dict[str, Any], rates: dict[str, Rates]) -> str:
    """The same record of author, reviewer and repository in words, for a model that reads: only verdicts written before the delivery."""
    parts = []
    for name, key, label in (("owner", r["owner"], "autor"), ("asked", r["asked"][0] if r["asked"] else "", "revisor pedido"), ("repo", r["repo"], "repositorio"), ("space", r["space"], "espacio")):
        if key:
            back, seen = rates[name].counts(key, r["created"])
            parts.append(f"{label} {back} de {seen}" if seen else f"{label} nuevo")
    back, seen = rates["owner"]._before(rates["owner"].all, r["created"])[::-1]
    parts.append(f"todos {back} de {seen}")
    return "HISTORIAL (entregas que volvieron con cambios antes de esta): " + ", ".join(parts)


def table(records: list[dict[str, Any]], known: list[dict[str, Any]]) -> tuple[list[str], list[list[float]]]:
    """One row per record; ``known`` is where the running rates are learned (looked up strictly before each delivery)."""
    rates = rate_tables(known)
    rows = [numbers(r, rates) for r in records]
    names = list(rows[0]) if rows else []
    return names, [[row[n] for n in names] for row in rows]
