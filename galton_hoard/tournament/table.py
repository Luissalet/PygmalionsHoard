"""The duel table of an agent tournament, computed from finished trials. No files, no settings, no wording: ``service`` reads, ``report`` writes.

One harness (the *focus*) meets one rival per duel on the same tasks. A rival runs each task once and that verdict stays; the focus runs the whole
set again in every duel with the build it has then. Rules the numbers follow:

* a trial counts when the task's hidden tests gave a verdict, or when the harness ran out of time or stopped with an error of its own (a fail);
  trials that never reached the harness are left out and were launched again;
* with more than one verdict for a task the last one counts, and every such repetition is listed with what each attempt gave;
* a duel compares only the tasks both sides have a verdict for; the rest are pending;
* a duel is won with more solved tasks in total and no benchmark lost, and a rival is out after ``wins_needed`` won duels in a row;
* nothing is rounded in anyone's favour: ties are ties, lost benchmarks are listed, and the spread of the focus over its passes is shown.
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Iterable, Optional

from ..agentbench.scoring import sign_test, wilson

DUEL_LINE = re.compile(r"^\s*([A-Za-z0-9][\w.]{0,39})\s*=\s*([a-z0-9][a-z0-9_.-]{0,39})\s*(?:\|\s*(.{1,60}?)\s*)?$")
ROUND = re.compile(r"^[A-Za-z]+(\d+)d(\d+)$")
VERDICT = ("pass", "fail")
Key = tuple[str, str]


def parse_duels(lines: Iterable[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """``prefix = rival | build label`` per line, in the order they were fought; ``#`` switches a line off. Also the lines that could not be read."""
    out: list[dict[str, Any]] = []
    bad: list[str] = []
    for raw in lines or []:
        line = str(raw or "").strip()
        if not line or line.startswith("#"):
            continue
        m = DUEL_LINE.match(line)
        if not m or any(d["id"] == m.group(1) for d in out):
            bad.append(line)
            continue
        r = ROUND.match(m.group(1))
        out.append({"id": m.group(1), "rival": m.group(2), "label": m.group(3) or "", "round": int(r.group(1)) if r else None})
    return out, bad


def short(task: str) -> str:
    """``org__repo-123`` -> ``repo-123``: the part a person recognises."""
    return task.split("__", 1)[1] if "__" in task else task


def version_of(text: str) -> str:
    """A short name of the build a trial ran: agents print anything from ``1.2.3`` to a page of text."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in lines:
        m = re.search(r"\bv?(\d+\.\d+(?:\.\d+)+)\b", ln)
        if m:
            return m.group(1)
    first = lines[0].split("+", 1)[0]
    return first if len(first) <= 24 else first[:24] + "…"


class Side:
    """What one harness did in one pass: the verdict that counts per task, the repeated ones and what was left out."""

    def __init__(self, rows: Iterable[dict[str, Any]]):
        self.verdicts: dict[Key, dict[str, Any]] = {}
        self.repeats: dict[Key, list[dict[str, Any]]] = {}
        self.left_out = 0
        self.builds: dict[str, int] = {}
        for row in sorted(rows, key=lambda r: (r.get("finished_at") or "", r.get("trial_name") or "")):
            key = (row["benchmark"], row["task"])
            if row.get("outcome") not in VERDICT:
                self.left_out += 1
                continue
            if key in self.verdicts:
                self.repeats.setdefault(key, [self.verdicts[key]]).append(row)
            self.verdicts[key] = row
        for row in self.verdicts.values():
            name = version_of(row.get("agent_version") or "") or "?"
            self.builds[name] = self.builds.get(name, 0) + 1

    def solved(self, key: Key) -> bool:
        return bool(self.verdicts[key]["passed"])

    def repeat_list(self) -> list[dict[str, Any]]:
        return [{"benchmark": k[0], "task": k[1], "attempts": [{"passed": bool(r["passed"]), "reason": r.get("reason") or "", "job": r.get("job") or "",
                                                              "trial": r.get("trial_name") or ""} for r in rows]}
                for k, rows in sorted(self.repeats.items())]

    @property
    def last(self) -> str:
        return max((r.get("finished_at") or "" for r in self.verdicts.values()), default="")


def _mean(values: Iterable[Any]) -> Optional[float]:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 1) if vals else None


def _median(values: Iterable[Any]) -> Optional[float]:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return round(statistics.median(vals), 1) if vals else None


def _cells(side: Side, benches: list[str], keys: Optional[set[Key]] = None) -> dict[str, Any]:
    """Solved, time and tokens per benchmark and in total, over the tasks of ``keys`` (all of the side's when not given)."""
    out: dict[str, Any] = {}
    for bench in [*benches, ""]:
        rows = [r for k, r in side.verdicts.items() if (not bench or k[0] == bench) and (keys is None or k in keys)]
        n, passed = len(rows), sum(1 for r in rows if r["passed"])
        out[bench or "total"] = {"n": n, "passed": passed, "rate": round(passed / n, 4) if n else None, "ci": list(wilson(passed, n)),
                                 "agent_s_mean": _mean(r.get("agent_s") for r in rows), "agent_s_median": _median(r.get("agent_s") for r in rows),
                                 "tokens_in_mean": _mean(r.get("tokens_in") for r in rows), "tokens_out_mean": _mean(r.get("tokens_out") for r in rows),
                                 "timeouts": sum(1 for r in rows if r.get("error_type") == "AgentTimeoutError")}
    return out


def _versus(a: Side, b: Side, keys: Iterable[Key]) -> dict[str, Any]:
    keys = sorted(keys)
    only_a = [k for k in keys if a.solved(k) and not b.solved(k)]
    only_b = [k for k in keys if b.solved(k) and not a.solved(k)]
    na, nb = sum(a.solved(k) for k in keys), sum(b.solved(k) for k in keys)
    return {"n": len(keys), "focus": na, "rival": nb, "focus_only": [{"benchmark": k[0], "task": k[1]} for k in only_a],
            "rival_only": [{"benchmark": k[0], "task": k[1]} for k in only_b], "neither": sum(1 for k in keys if not a.solved(k) and not b.solved(k)),
            "result": "win" if na > nb else "loss" if na < nb else "tie", "p": sign_test(len(only_a), len(only_b))}


def duel(spec: dict[str, Any], a: Side, b: Side, benches: list[str], notes: list[dict[str, Any]]) -> dict[str, Any]:
    shared = set(a.verdicts) & set(b.verdicts)
    pending_focus = sorted(set(b.verdicts) - set(a.verdicts))
    pending_rival = sorted(set(a.verdicts) - set(b.verdicts))
    total = _versus(a, b, shared)
    by_bench = [{"benchmark": x, **_versus(a, b, [k for k in shared if k[0] == x])} for x in benches]
    lost = [x["benchmark"] for x in by_bench if x["result"] == "loss"]
    complete = bool(shared) and not pending_focus and not pending_rival
    if not shared:
        outcome = "not_started"
    elif not complete:
        outcome = "running"
    elif total["result"] == "win" and not lost:
        outcome = "won"
    elif total["result"] == "loss":
        outcome = "lost"
    else:
        outcome = "not_won"                  # tied, or ahead in total with a benchmark lost
    mine = [n for n in notes if n.get("duel") == spec["id"]]
    noted = {(n.get("benchmark") or "", short(t)) for n in mine if n.get("exclude") for t in n.get("tasks") or []}
    excluded = {k for k in shared if (k[0], short(k[1])) in noted or ("", short(k[1])) in noted}
    fa, fb = _cells(a, benches, shared), _cells(b, benches, shared)
    ta, tb = fa["total"]["agent_s_mean"], fb["total"]["agent_s_mean"]
    sums = {k: (a.verdicts[k].get("checksum") or "", b.verdicts[k].get("checksum") or "") for k in shared}
    both = [r for s in (a, b) for k, r in s.verdicts.items() if k in shared]
    checks = {"same_task_files": sum(1 for x, y in sums.values() if x and x == y), "different_task_files": sorted(k[1] for k, (x, y) in sums.items() if x != y),
              "models": sorted({r.get("model") or "?" for r in both}), "time_limits": sorted({r.get("time_limit") or 1.0 for r in both})}
    return {**spec, "outcome": outcome, "complete": complete, "total": total, "benchmarks": by_bench, "lost_benchmarks": lost,
            "pending": {"focus": len(pending_focus), "rival": len(pending_rival)}, "builds": {"focus": a.builds, "rival": b.builds},
            "cells": {"focus": fa, "rival": fb}, "time_ratio": round(ta / tb, 2) if ta and tb else None,
            "repeats": {"focus": a.repeat_list(), "rival": b.repeat_list()}, "left_out": {"focus": a.left_out, "rival": b.left_out}, "checks": checks,
            "last": max(a.last, b.last), "notes": mine,
            "without_noted": {"excluded": len(excluded), **_versus(a, b, shared - excluded)} if excluded else None}


def standings(duels: list[dict[str, Any]], rivals: list[str], wins_needed: int) -> list[dict[str, Any]]:
    out = []
    for rival in rivals:
        streak, played, out_in = 0, 0, ""
        for d in duels:
            if d["rival"] != rival or not d["complete"]:
                continue
            played += 1
            streak = streak + 1 if d["outcome"] == "won" else 0
            if streak >= wins_needed and not out_in:
                out_in = d["id"]
        out.append({"rival": rival, "streak": streak, "played": played, "wins_needed": wins_needed, "eliminated": bool(out_in), "eliminated_in": out_in})
    return out


def build(duel_specs: list[dict[str, Any]], focus_rows: dict[str, list[dict[str, Any]]], rival_rows: dict[str, list[dict[str, Any]]], *, focus: str,
          benches: list[dict[str, str]], wins_needed: int = 2, notes: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """``focus_rows`` by duel id, ``rival_rows`` by rival name; ``benches`` as ``{id, title}`` in the order they are shown."""
    notes = list(notes or [])
    sides_a = {d["id"]: Side(focus_rows.get(d["id"]) or []) for d in duel_specs}
    rivals = list(dict.fromkeys(d["rival"] for d in duel_specs))
    sides_b = {r: Side(rival_rows.get(r) or []) for r in rivals}
    present = {k[0] for s in [*sides_a.values(), *sides_b.values()] for k in s.verdicts}
    known = [b["id"] for b in benches]
    ids = [b for b in known if b in present] + sorted(present - set(known))
    titles = {b["id"]: b["title"] for b in benches}
    duels = [duel(d, sides_a[d["id"]], sides_b[d["rival"]], ids, notes) for d in duel_specs]
    complete = [d for d in duels if d["complete"]]
    latest = complete[-1]["id"] if complete else (max(duels, key=lambda d: d["total"]["n"])["id"] if duels else "")
    passes = [{"duel": d["id"], "label": d["label"], "builds": d["builds"]["focus"], "passed": sum(1 for r in sides_a[d["id"]].verdicts.values() if r["passed"]),
               "n": len(sides_a[d["id"]].verdicts), "complete": d["complete"]} for d in duels if sides_a[d["id"]].verdicts]
    done = [p["passed"] for p in passes if p["complete"]]
    harnesses = []
    if latest and sides_a[latest].verdicts:
        harnesses.append({"name": focus, "focus": True, "duel": latest, "label": next(d["label"] for d in duels if d["id"] == latest),
                          "builds": sides_a[latest].builds, "cells": _cells(sides_a[latest], ids), "passes": passes, "spread": [min(done), max(done)] if done else None})
    harnesses += [{"name": r, "focus": False, "duel": "", "label": "", "builds": sides_b[r].builds, "cells": _cells(sides_b[r], ids), "passes": [], "spread": None}
                  for r in rivals if sides_b[r].verdicts]
    harnesses.sort(key=lambda h: (-(h["cells"]["total"]["rate"] or 0), h["name"]))
    stand = standings(duels, rivals, wins_needed)
    keys = sorted({k for s in [*sides_a.values(), *sides_b.values()] for k in s.verdicts}, key=lambda k: (ids.index(k[0]), k[1]))
    rows = [{"name": r, "focus": False, "duel": ""} for r in rivals if sides_b[r].verdicts] + [{"name": focus, "focus": True, "duel": p["duel"]} for p in passes]
    grid = []
    for k in keys:
        marks = [(sides_a[r["duel"]] if r["focus"] else sides_b[r["name"]]).verdicts.get(k) for r in rows]
        grid.append({"benchmark": k[0], "task": k[1], "marks": [None if m is None else bool(m["passed"]) for m in marks]})
    return {"focus": focus, "wins_needed": wins_needed, "benchmarks": [{"id": b, "title": titles.get(b, b), "tasks": sum(1 for k in keys if k[0] == b)} for b in ids],
            "tasks": len(keys), "harnesses": harnesses, "duels": duels, "standings": stand, "grid": {"rows": rows, "tasks": grid},
            "state": "empty" if not keys else "finished" if stand and all(s["eliminated"] for s in stand) else "running",
            "tally": {"duels": len(duels), "complete": len(complete), "won": sum(1 for d in complete if d["outcome"] == "won"),
                      "ahead": sum(1 for d in complete if d["total"]["result"] == "win"), "tied": sum(1 for d in complete if d["total"]["result"] == "tie"),
                      "behind": sum(1 for d in complete if d["total"]["result"] == "loss"), "eliminated": sum(1 for s in stand if s["eliminated"]), "rivals": len(stand)},
            "focus_builds": len({b for d in duels for b in d["builds"]["focus"]}), "models": sorted({m for d in duels for m in d["checks"]["models"]}),
            "never_solved": [{"benchmark": g["benchmark"], "task": g["task"]} for g in grid if not any(g["marks"])],
            "last": max((d["last"] for d in duels), default=""), "notes": notes}
