"""Measures of a yes/no predictor against known answers, with intervals.

``y`` is 1 when the thing happened (a review asked for changes) and ``p`` the probability the predictor gave before knowing. Intervals come
from resampling whole groups (all the deliveries of a task go together, because they are not independent), and two predictors are compared
on the same resamples, so what they share cancels out.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

ROUNDS = 2000
MIN_SIDE = 5                 # fewer positives or negatives than this and a ranking figure says nothing
MIN_SLOPE = 0.05


def _arrays(y: Sequence[Any], p: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y, dtype=float), np.asarray(p, dtype=float)


def auroc(y: Sequence[Any], p: Sequence[Any], w: Optional[np.ndarray] = None) -> float:
    """Chance that a case with changes gets a higher score than one without (ties count half)."""
    y, p = _arrays(y, p)
    w = np.ones(len(y)) if w is None else w
    values, where = np.unique(p, return_inverse=True)
    pos = np.bincount(where, weights=w * y, minlength=len(values))
    neg = np.bincount(where, weights=w * (1 - y), minlength=len(values))
    total = pos.sum() * neg.sum()
    if total <= 0:
        return float("nan")
    below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    return float((pos * (below + neg / 2)).sum() / total)


def average_precision(y: Sequence[Any], p: Sequence[Any], w: Optional[np.ndarray] = None) -> float:
    """Mean precision along the ranking; its floor is the share of positives, not 0."""
    y, p = _arrays(y, p)
    w = np.ones(len(y)) if w is None else w
    values, where = np.unique(-p, return_inverse=True)
    pos = np.bincount(where, weights=w * y, minlength=len(values))
    every = np.bincount(where, weights=w, minlength=len(values))
    if pos.sum() <= 0:
        return float("nan")
    hits, seen = np.cumsum(pos), np.cumsum(every)
    return float((pos / pos.sum() * hits / np.maximum(seen, 1e-12)).sum())


def brier(y: Sequence[Any], p: Sequence[Any], w: Optional[np.ndarray] = None) -> float:
    y, p = _arrays(y, p)
    return float(np.average((p - y) ** 2, weights=w))


def confusion(y: Sequence[Any], p: Sequence[Any], threshold: float, w: Optional[np.ndarray] = None) -> dict[str, float]:
    y, p = _arrays(y, p)
    w = np.ones(len(y)) if w is None else w
    said = p >= threshold
    tp, fp = float(w[said & (y == 1)].sum()), float(w[said & (y == 0)].sum())
    fn, tn = float(w[~said & (y == 1)].sum()), float(w[~said & (y == 0)].sum())
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": (tp + tn) / n if n else float("nan"), "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0, "alerts": (tp + fp) / n if n else float("nan")}


def reliability(y: Sequence[Any], p: Sequence[Any], bins: int = 10) -> dict[str, Any]:
    """Cases sorted by score and cut into equal groups: what was announced against what happened. ``ece`` is the mean gap."""
    y, p = _arrays(y, p)
    rows = [chunk for chunk in np.array_split(np.argsort(p, kind="stable"), min(bins, max(1, len(p) // 10))) if len(chunk)]
    out = [{"n": int(len(c)), "said": round(float(p[c].mean()), 4), "happened": round(float(y[c].mean()), 4)} for c in rows]
    ece = sum(r["n"] * abs(r["said"] - r["happened"]) for r in out) / max(1, len(p))
    return {"bins": out, "ece": round(ece, 4)}


def pick_threshold(y: Sequence[Any], p: Sequence[Any], precision: Optional[float] = None) -> float:
    """On validation data only: the lowest score that still reaches ``precision`` with enough warnings to trust the figure (15, or 3 % of the
    cases), the one that comes closest when none does, or the best F1 when no precision is asked."""
    y, p = _arrays(y, p)
    best, value, enough = float("inf"), -1.0, max(15, int(0.03 * len(y)))
    for t in np.unique(p):
        c = confusion(y, p, float(t))
        if precision is not None:
            if c["tp"] + c["fp"] < enough:
                break
            if c["precision"] >= precision:
                return float(t)
            if c["precision"] > value:
                best, value = float(t), c["precision"]
        elif c["f1"] > value:
            best, value = float(t), c["f1"]
    return best if math.isfinite(best) else 1.01


def fit_calibration(y: Sequence[Any], p: Sequence[Any]) -> dict[str, float]:
    """Slope and intercept on the log-odds, learned on validation data (Newton with a light pull towards «leave it as it is»). The slope never
    goes below ``MIN_SLOPE``: a score that ranked badly on validation is flattened, not turned round, so the ranking stays the predictor's."""
    y, p = _arrays(y, p)
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    beta, prior = np.array([1.0, 0.0]), np.diag([1.0, 0.05])

    def cost(b: np.ndarray, pull: bool) -> float:
        z = b[0] * x + b[1]
        d = b - np.array([1.0, 0.0])
        return float(np.sum(np.logaddexp(0.0, z) - y * z)) + (0.5 * float(d @ prior @ d) if pull else 0.0)

    for fixed in (False, True):
        X = np.stack([x * (0.0 if fixed else 1.0), np.ones(len(x))], 1)
        for _ in range(60):
            q = 1 / (1 + np.exp(-np.clip(x * beta[0] + beta[1], -40, 40)))
            grad = X.T @ (q - y) + (0.0 if fixed else prior @ (beta - np.array([1.0, 0.0])))
            step = np.linalg.solve(X.T @ (X * (q * (1 - q))[:, None]) + (np.diag([1.0, 1e-9]) if fixed else prior), grad)
            before = cost(beta, not fixed)
            while cost(beta - step, not fixed) > before and np.abs(step).max() > 1e-10:      # far from the answer a whole step overshoots and never comes back
                step = step / 2
            beta = beta - step
            if np.abs(step).max() < 1e-8:
                break
        if beta[0] >= MIN_SLOPE:
            break
        beta = np.array([MIN_SLOPE, beta[1]])
    return {"slope": float(beta[0]), "intercept": float(beta[1])}


def calibrated(p: Sequence[Any], how: dict[str, float]) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.clip(how["slope"] * np.log(q / (1 - q)) + how["intercept"], -40, 40)))


def _resamples(groups: Sequence[Any], rounds: int, seed: int) -> np.ndarray:
    """``rounds`` weight vectors: how many times each case enters when whole groups are drawn with replacement."""
    names, where = np.unique(np.asarray([str(g) for g in groups]), return_inverse=True)
    rng = np.random.default_rng(seed)
    drawn = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=rounds)
    return drawn[:, where].astype(float)


def _interval(values: list[float], level: float = 0.95) -> Optional[list[float]]:
    good = np.asarray([v for v in values if math.isfinite(v)])
    if len(good) < 50:
        return None
    return [round(float(x), 4) for x in np.quantile(good, [(1 - level) / 2, (1 + level) / 2])]


def _r(value: float) -> Optional[float]:
    return round(value, 4) if math.isfinite(value) else None


def measure(y: Sequence[Any], p: Sequence[Any], threshold: float, groups: Sequence[Any], *, rounds: int = ROUNDS, seed: int = 7) -> dict[str, Any]:
    """Every figure of one predictor with its 95 % interval."""
    y, p = _arrays(y, p)
    weights = _resamples(groups, rounds, seed)
    point = {"auroc": auroc(y, p), "average_precision": average_precision(y, p), "brier": brier(y, p),
             **{k: v for k, v in confusion(y, p, threshold).items() if k in ("accuracy", "precision", "recall", "f1", "alerts")}}
    draws: dict[str, list[float]] = {k: [] for k in point}
    for w in weights:
        c = confusion(y, p, threshold, w)
        for k in draws:
            draws[k].append(auroc(y, p, w) if k == "auroc" else average_precision(y, p, w) if k == "average_precision" else brier(y, p, w) if k == "brier" else c[k])
    counts = confusion(y, p, threshold)
    return {"n": int(len(y)), "positives": int(y.sum()), "share": _r(float(y.mean())) if len(y) else None, "threshold": _r(threshold),
            "values": {k: {"value": _r(v), "interval": _interval(draws[k])} for k, v in point.items()},
            "counts": {k: int(counts[k]) for k in ("tp", "fp", "fn", "tn")}, "calibration": reliability(y, p)}


def difference(y: Sequence[Any], a: Sequence[Any], b: Sequence[Any], groups: Sequence[Any], *, rounds: int = ROUNDS, seed: int = 7) -> dict[str, Any]:
    """``b`` minus ``a`` on the same resamples. ``better`` is the share of resamples in which ``b`` wins; ``clear`` needs the whole interval on one side."""
    y, a = _arrays(y, a)
    b = np.asarray(b, dtype=float)
    weights = _resamples(groups, rounds, seed)
    out: dict[str, Any] = {}
    for name, fn, sign in (("auroc", auroc, 1), ("average_precision", average_precision, 1), ("brier", brier, -1)):
        draws = [fn(y, b, w) - fn(y, a, w) for w in weights]
        interval = _interval(draws)
        good = [d for d in draws if math.isfinite(d)]
        out[name] = {"value": _r(fn(y, b) - fn(y, a)), "interval": interval, "better": _r(sum(1 for d in good if sign * d > 0) / max(1, len(good))),
                     "clear": bool(interval) and (interval[0] > 0 if sign > 0 else interval[1] < 0)}
    return out


def by_group(y: Sequence[Any], p: Sequence[Any], labels: Sequence[Any], groups: Sequence[Any], threshold: float, *, least: int = 20, rounds: int = 600) -> list[dict[str, Any]]:
    """The same figures inside each repository (or any other label); the ranking is left out where there are too few of one kind."""
    y, p = _arrays(y, p)
    names = np.asarray([str(x) for x in labels])
    marks = np.asarray([str(g) for g in groups])
    rows = []
    for name in sorted(set(names.tolist()), key=lambda n: -int((names == n).sum())):
        at = names == name
        if int(at.sum()) < least:
            continue
        got = measure(y[at], p[at], threshold, marks[at], rounds=rounds)
        if min(got["positives"], got["n"] - got["positives"]) < MIN_SIDE:
            got["values"]["auroc"] = got["values"]["average_precision"] = {"value": None, "interval": None}
        rows.append({"label": name, "n": got["n"], "positives": got["positives"], "values": got["values"]})
    return rows


def brief(report: dict[str, Any]) -> dict[str, Any]:
    """The report without the figures per label and the calibration bins: what fits in an assistant's answer however many systems there are."""
    keep = ("name", "n", "positives", "share", "threshold", "values", "firm", "validation", "against")
    return {**report, "systems": [{**{k: s[k] for k in keep if k in s}, "calibration_gap": (s.get("calibration") or {}).get("ece")} for s in report.get("systems") or []]}


def compare(cases: list[dict[str, Any]], systems: list[dict[str, Any]], *, baseline: str = "", precision: Optional[float] = None, rounds: int = ROUNDS) -> dict[str, Any]:
    """The whole report. ``cases``: ``{id, y, group, label?, part, doubt?}`` with ``part`` = ``valid`` (chooses calibration and threshold) or
    ``test`` (measured once). ``systems``: ``{name, scores: {id: p}}``. A case that one system lacks is left out for all of them, and counted.
    When some answers are marked ``doubt``, ``firm`` repeats the ranking figure on the others."""
    usable = [c for c in cases if all(c["id"] in s["scores"] for s in systems)]
    valid, test = ([c for c in usable if c.get("part") == part] for part in ("valid", "test"))
    if len(test) < 10 or len({c["y"] for c in test}) < 2:
        raise ValueError("test_too_small")
    y_valid, y_test = [c["y"] for c in valid], [c["y"] for c in test]
    groups, labels = [c.get("group") or c["id"] for c in test], [c.get("label") or "" for c in test]
    rows, scored = [], {}
    for s in systems:
        raw_valid, raw = [s["scores"][c["id"]] for c in valid], np.asarray([s["scores"][c["id"]] for c in test], dtype=float)
        how, threshold = {"slope": 1.0, "intercept": 0.0}, 0.5
        if len(valid) >= 30 and len(set(y_valid)) == 2 and len(set(raw_valid)) > 1:
            how = fit_calibration(y_valid, raw_valid)
            threshold = pick_threshold(y_valid, calibrated(raw_valid, how), precision)
        p = calibrated(raw, how)
        scored[s["name"]] = p
        rows.append({"name": s["name"], **measure(y_test, p, threshold, groups, rounds=rounds), "how": how, "validation": {
            "auroc": _r(auroc(y_valid, raw_valid)) if valid else None, "average_precision": _r(average_precision(y_valid, raw_valid)) if valid else None},
            "groups": by_group(y_test, p, labels, groups, threshold)})
    firm = [i for i, c in enumerate(test) if not c.get("doubt")]
    if len(firm) < len(test) and min(sum(y_test[i] for i in firm), len(firm) - sum(y_test[i] for i in firm)) >= MIN_SIDE:
        y_firm, weights = np.asarray([y_test[i] for i in firm], dtype=float), _resamples([groups[i] for i in firm], min(rounds, 600), 7)
        for row in rows:
            p = scored[row["name"]][firm]
            row["firm"] = {"n": len(firm), "positives": int(y_firm.sum()), "auroc": {"value": _r(auroc(y_firm, p)), "interval": _interval([auroc(y_firm, p, w) for w in weights])}}
    first = baseline if baseline in scored else systems[0]["name"]
    for row in rows:
        if row["name"] != first:
            row["against"] = {"name": first, **difference(y_test, scored[first], scored[row["name"]], groups, rounds=rounds)}
    return {"cases": len(cases), "dropped": len(cases) - len(usable), "valid": len(valid), "test": len(test), "baseline": first, "systems": rows}
