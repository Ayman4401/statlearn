from __future__ import annotations

import numpy as np


class StandardScaler:
    """Center each feature and scale it to unit variance."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X) -> StandardScaler:
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        # A constant feature has a null std: divide it by 1 instead of 0.
        self.std_ = np.where(np.ptp(X, axis=0) == 0, 1.0, np.std(X, axis=0))
        return self

    def transform(self, X) -> np.ndarray:
        self._check_is_fitted()
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z) -> np.ndarray:
        self._check_is_fitted()
        return np.asarray(Z, dtype=float) * self.std_ + self.mean_

    def _check_is_fitted(self) -> None:
        if self.mean_ is None:
            raise RuntimeError("Scaler is not fitted yet. Call fit() first.")


def take_rows(data, idx: np.ndarray):
    """Select rows by position, for both pandas objects and numpy arrays."""
    return data.iloc[idx] if hasattr(data, "iloc") else data[idx]


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle and split the data into (x_train, x_test, y_train, y_test).

    test_size is the proportion of samples in the test set, in ]0, 1[.
    """
    N = len(x)
    if len(y) != N:
        raise ValueError(f"x and y have different lengths: {N} and {len(y)}.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1.")

    test_count = int(N * test_size)
    if test_count == 0:
        raise ValueError(f"test_size={test_size} gives an empty test set for {N} samples.")

    # Local generator: the global numpy seed is left untouched.
    indices = np.random.RandomState(random_state).permutation(N)
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    return (
        take_rows(x, train_idx),
        take_rows(x, test_idx),
        take_rows(y, train_idx),
        take_rows(y, test_idx),
    )
