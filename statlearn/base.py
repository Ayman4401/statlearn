from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseEstimator(ABC):
    """Abstract class that every model inherits from."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseEstimator:
        """Learn the parameters from (X, y) and return self."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the predictions for X."""

    @abstractmethod
    def score(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Return the evaluation metrics of the model on (X, y)."""
