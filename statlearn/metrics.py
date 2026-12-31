from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from .preprocessing import take_rows


def _check_targets(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Return two float vectors of the same shape.

    Without this, comparing shapes (N, 1) and (N,) would silently broadcast to
    an (N, N) matrix and give a wrong score.
    """
    arrays = []
    for y in (y_true, y_pred):
        y = np.asarray(y, dtype=float)
        arrays.append(y.ravel() if y.ndim == 2 and y.shape[1] == 1 else y)
    if arrays[0].shape != arrays[1].shape:
        raise ValueError(
            f"y_true and y_pred have different shapes: {arrays[0].shape} and {arrays[1].shape}."
        )
    return arrays[0], arrays[1]


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    y_true, y_pred = _check_targets(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    y_true, y_pred = _check_targets(y_true, y_pred)
    return float(np.mean(np.absolute(y_true - y_pred)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R2 (0.0 when y_true is constant)."""
    y_true, y_pred = _check_targets(y_true, y_pred)
    scr = np.sum((y_true - y_pred) ** 2)
    sct = np.sum((y_true - np.mean(y_true)) ** 2)

    if sct == 0:
        return 0.0

    return float(1.0 - (scr / sct))


def cross_validate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    scoring: Callable | None = None,
    random_state: int | None = None,
) -> dict[str, float]:
    """Shuffled k-fold cross-validation.

    Returns the mean and the std over the k folds of `scoring(y_true, y_pred)`,
    or of every metric of `model.score` when scoring is None. The model passed
    in is copied for each fold, so it is never modified.
    """
    n_samples = len(X)
    if len(y) != n_samples:
        raise ValueError(f"X and y have different lengths: {n_samples} and {len(y)}.")
    if not 2 <= k <= n_samples:
        raise ValueError(f"k must be between 2 and the number of samples ({n_samples}).")

    indices = np.random.default_rng(random_state).permutation(n_samples)
    folds = np.array_split(indices, k)

    scores: dict[str, list[float]] = {}
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        fold_model = copy.deepcopy(model)
        fold_model.fit(take_rows(X, train_idx), take_rows(y, train_idx))

        X_test, y_test = take_rows(X, test_idx), take_rows(y, test_idx)
        if scoring is None:
            fold_scores = fold_model.score(X_test, y_test)
        else:
            name = getattr(scoring, "__name__", "score")
            fold_scores = {name: scoring(y_test, fold_model.predict(X_test))}

        for name, value in fold_scores.items():
            scores.setdefault(name, []).append(value)

    results = {}
    for name, values in scores.items():
        results[f"mean_{name}"] = float(np.mean(values))
        results[f"std_{name}"] = float(np.std(values))
    return results
