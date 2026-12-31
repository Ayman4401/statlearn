from __future__ import annotations

from collections.abc import Callable

import numpy as np


class GradientDescent:
    """Gradient descent with a constant learning rate.

    Parameters
    ----------
    learning_rate : step size.
    n_iteration : number of full passes over the data (epochs). With
        batch_size=None, one pass is exactly one update.
    batch_size : None = batch GD, 1 = stochastic GD, n = mini-batch GD.
    random_state : seed used to shuffle the samples when batch_size is set.
    """

    def __init__(
        self,
        learning_rate: float,
        n_iteration: int,
        batch_size: int | None = None,
        random_state: int | None = None,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0.")
        if n_iteration < 1:
            raise ValueError("n_iteration must be >= 1.")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be None or >= 1.")

        self.lr = learning_rate
        self.n_iter = n_iteration
        self.batch_size = batch_size
        self.random_state = random_state

    def optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        loss_fn: Callable | None,
        grad_fn: Callable,
        theta_init: np.ndarray,
    ) -> tuple[np.ndarray, list[float]]:
        """Minimise loss_fn and return (theta, history).

        loss_fn and grad_fn are called as f(X, y, theta). grad_fn receives one
        batch at a time, so it must average over the samples it is given.
        history holds the loss on the full data after each epoch.
        """
        theta_t = np.array(theta_init, dtype=float)
        history = []

        # Overflows are expected when diverging: they are reported below.
        with np.errstate(over="ignore", invalid="ignore"):
            for batches in self._epochs(X.shape[0]):
                for idx in batches:
                    theta_t = theta_t - self.lr * grad_fn(X[idx], y[idx], theta_t)

                if not np.all(np.isfinite(theta_t)):
                    raise RuntimeError(
                        "Gradient descent diverged. Use a smaller learning_rate "
                        "or standardize the features with StandardScaler."
                    )
                if loss_fn is not None:
                    history.append(float(loss_fn(X, y, theta_t)))

        return theta_t, history

    def _epochs(self, n_samples: int):
        """Yield, for each epoch, the list of batches (as row selectors)."""
        if self.batch_size is None or self.batch_size >= n_samples:
            for _ in range(self.n_iter):
                yield [slice(None)]
            return

        rng = np.random.default_rng(self.random_state)
        cuts = np.arange(self.batch_size, n_samples, self.batch_size)
        for _ in range(self.n_iter):
            yield np.split(rng.permutation(n_samples), cuts)
