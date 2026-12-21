"""A logistic regression in a page: enough for the simple models a trained one has to beat, and cheap enough to answer on any CPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

if TYPE_CHECKING:
    import numpy as np


def sigmoid(z: "np.ndarray") -> "np.ndarray":
    import numpy as np              # the app only loads it when a reviewer works
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit(X: Sequence[Sequence[float]], y: Sequence[float], weights: Optional[Sequence[float]] = None, strength: float = 1.0) -> dict[str, Any]:
    """Newton's method on standardised columns with an L2 pull (``strength`` = 1/C). Returns plain lists, so the model is a JSON file."""
    import numpy as np
    A, t = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    mean = np.average(A, axis=0, weights=w)
    scale = np.sqrt(np.average((A - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-9] = 1.0
    Z = np.hstack([(A - mean) / scale, np.ones((len(A), 1))])
    pull = np.full(Z.shape[1], float(strength))
    pull[-1] = 1e-6                                       # the intercept is free
    beta = np.zeros(Z.shape[1])
    for _ in range(80):
        p = sigmoid(Z @ beta)
        grad = Z.T @ (w * (p - t)) + pull * beta
        step = np.linalg.solve(Z.T @ (Z * (w * np.maximum(p * (1 - p), 1e-6))[:, None]) + np.diag(pull), grad)
        largest = float(np.abs(step).max())
        beta -= step * min(1.0, 5.0 / max(largest, 1e-9))
        if largest < 1e-7:
            break
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": beta[:-1].tolist(), "intercept": float(beta[-1])}


def predict(model: dict[str, Any], X: Sequence[Sequence[float]]) -> "np.ndarray":
    import numpy as np
    A = np.asarray(X, dtype=float).reshape(-1, len(model["coef"]))
    return sigmoid((A - np.asarray(model["mean"])) / np.asarray(model["scale"]) @ np.asarray(model["coef"]) + model["intercept"])


def pushes(model: dict[str, Any], row: Sequence[float]) -> "np.ndarray":
    """How much each column moves the log-odds of this case away from the average one."""
    import numpy as np
    return (np.asarray(row, dtype=float) - np.asarray(model["mean"])) / np.asarray(model["scale"]) * np.asarray(model["coef"])


def choose(X: Any, y: Any, X_valid: Any, y_valid: Any, weights: Any = None, strengths: Sequence[float] = (0.3, 1, 3, 10, 30, 100, 300, 1000),
           score: Any = None) -> tuple[dict[str, Any], float, float]:
    """The strength that does best on validation: ``(model, strength, score)``."""
    from galton_hoard.verdicts.metrics import auroc
    measure = score or auroc
    tried = []
    for strength in strengths:
        model = fit(X, y, weights, strength)
        tried.append((measure(y_valid, predict(model, X_valid)), strength, model))
    best = max(tried, key=lambda t: (t[0], t[1]))
    return best[2], best[1], best[0]
