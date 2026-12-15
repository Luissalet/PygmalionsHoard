#!/bin/bash
cat > /app/intervals.py <<'PYEOF'
"""intervals - half-open and closed numeric intervals.

An interval is written like "[1, 3)" (left closed, right open), "(2, 5]", "[0, 0]".
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float
    lo_closed: bool = True
    hi_closed: bool = False

    def is_empty(self) -> bool:
        """True when no number lies in the interval."""
        if self.lo > self.hi:
            return True
        if self.lo == self.hi:
            return not (self.lo_closed and self.hi_closed)
        return False

    def contains(self, x: float) -> bool:
        """True when x lies in the interval, honouring open and closed ends."""
        left = self.lo <= x if self.lo_closed else self.lo < x
        right = x <= self.hi if self.hi_closed else x < self.hi
        return left and right

    def length(self) -> float:
        """hi - lo, or 0 for an empty interval."""
        return 0.0 if self.is_empty() else self.hi - self.lo

    def __str__(self) -> str:
        return f"{'[' if self.lo_closed else '('}{_num(self.lo)}, {_num(self.hi)}{']' if self.hi_closed else ')'}"


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def parse(text: str) -> Interval:
    """Parse "[1, 3)" style text; spaces are optional. Raises ValueError on bad input."""
    t = text.strip()
    if len(t) < 5 or t[0] not in "[(" or t[-1] not in ")]" or "," not in t:
        raise ValueError(f"bad interval: {text!r}")
    lo, hi = t[1:-1].split(",", 1)
    return Interval(float(lo), float(hi), t[0] == "[", t[-1] == "]")


def intersect(a: Interval, b: Interval) -> Interval:
    """The common part of a and b (possibly empty)."""
    if a.lo > b.lo or (a.lo == b.lo and not a.lo_closed):
        lo, lo_closed = a.lo, a.lo_closed
    else:
        lo, lo_closed = b.lo, b.lo_closed
    if a.hi < b.hi or (a.hi == b.hi and not a.hi_closed):
        hi, hi_closed = a.hi, a.hi_closed
    else:
        hi, hi_closed = b.hi, b.hi_closed
    return Interval(lo, hi, lo_closed, hi_closed)


def merge(intervals: list[Interval]) -> list[Interval]:
    """Union of the intervals as a sorted list of disjoint, non-empty intervals.

    Two intervals that touch at a point are merged when that point belongs to at least one of them,
    so [1, 2) and [2, 3) merge into [1, 3), but [1, 2) and (2, 3) stay apart.
    """
    items = sorted((i for i in intervals if not i.is_empty()), key=lambda i: (i.lo, not i.lo_closed))
    out: list[Interval] = []
    for cur in items:
        if out:
            last = out[-1]
            touching = cur.lo < last.hi or (cur.lo == last.hi and (cur.lo_closed or last.hi_closed))
            if touching:
                if cur.hi > last.hi or (cur.hi == last.hi and cur.hi_closed):
                    out[-1] = Interval(last.lo, cur.hi, last.lo_closed, cur.hi_closed)
                continue
        out.append(cur)
    return out


def total_length(intervals: list[Interval]) -> float:
    """Total length covered by the union of the intervals."""
    return sum(i.length() for i in merge(intervals))
PYEOF
