from __future__ import annotations

from typing import Literal

import numpy as np

from .base import BaseEstimator
from .metrics import mae, mse, r_squared
from .optimizers import GradientDescent


class _LinearModel(BaseEstimator):
    """Shared code of the linear models.

    Minimises ||y - X @ theta||^2 + alpha * ||theta||^2, where the intercept
    (theta[0] when fit_intercept is True) is never penalised.
    """

    def __init__(
        self,
        method: Literal["ols", "gd"],
        fit_intercept: bool,
        alpha: float,
        learning_rate: float,
        n_iteration: int,
        batch_size: int | None,
        random_state: int | None,
    ):
        self.method = method
        self.fit_intercept = fit_intercept
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iteration = n_iteration
        self.batch_size = batch_size
        self.random_state = random_state

        self.theta = None  # shape (D,), or (D + 1,) with an intercept
        self.history = None  # loss after each epoch, only with method="gd"
        self._train_stats = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        if self.method not in ("ols", "gd"):
            raise ValueError(f"Unknown method '{self.method}'. Expected 'ols' or 'gd'.")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0.")

        X = self._design_matrix(X)
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.shape != (X.shape[0],):
            raise ValueError(f"y must have shape ({X.shape[0]},), got {y.shape}.")

        # Diagonal of the penalty matrix alpha * I
        penalty = np.full(X.shape[1], float(self.alpha))
        if self.fit_intercept:
            penalty[0] = 0.0  # we don't penalise B0

        if self.method == "ols":
            self.theta = self._solve_normal_equations(X, y, penalty)
            self.history = None
        else:
            self.theta, self.history = self._gradient_descent(X, y, penalty)

        self._train_stats = self._compute_train_stats(X, y)
        return self

    def predict(self, X_next: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        return self._design_matrix(X_next) @ self.theta

    def score(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_pred = self.predict(X)
        return {
            "R2": r_squared(y, y_pred),
            "MAE": mae(y, y_pred),
            "MSE": mse(y, y_pred),
        }

    def summary(self) -> None:
        """Print the coefficients and the quality of the fit on the training data."""
        self._check_is_fitted()
        stats = self._train_stats
        std_err = stats["std_err"]

        print(f"{type(self).__name__} (method={self.method})")
        print(f"n_samples = {stats['n_samples']}, R2 = {stats['R2']:.4f}, MSE = {stats['MSE']:.4g}")
        header = f"{'':<12}{'coef':>12}"
        if std_err is not None:
            header += f"{'std err':>12}{'t':>12}"
        print(header)
        for j, coef in enumerate(self.theta):
            if self.fit_intercept:
                name = "intercept" if j == 0 else f"x{j}"
            else:
                name = f"x{j + 1}"
            line = f"{name:<12}{coef:>12.4f}"
            if std_err is not None:
                t = coef / std_err[j] if std_err[j] > 0 else np.inf
                line += f"{std_err[j]:>12.4f}{t:>12.2f}"
            print(line)

    def _check_is_fitted(self) -> None:
        if self.theta is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")

    def _design_matrix(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional (n_samples, n_features), got {X.ndim}D.")
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return X

    @staticmethod
    def _solve_normal_equations(X, y, penalty) -> np.ndarray:
        # theta = (X.T @ X + diag(penalty))^(-1) @ X.T @ y, without the inverse.
        # The system is singular iff the columns of [X ; sqrt(penalty)] are dependent.
        augmented = np.vstack((X, np.diag(np.sqrt(penalty))))
        if np.linalg.matrix_rank(augmented) < X.shape[1]:
            raise np.linalg.LinAlgError(
                "No unique solution: features are collinear, or there are fewer samples "
                "than parameters. Remove features or use RidgeRegression with alpha > 0."
            )
        return np.linalg.solve(X.T @ X + np.diag(penalty), X.T @ y)

    def _gradient_descent(self, X, y, penalty) -> tuple[np.ndarray, list[float]]:
        # The objective is divided by n_samples: same minimum as "ols", but the
        # learning rate no longer depends on the size of the dataset.
        penalty = penalty / X.shape[0]

        def loss_fn(X, y, theta):
            return np.mean((y - X @ theta) ** 2) + penalty @ theta**2

        def grad_fn(X, y, theta):
            return 2 * X.T @ (X @ theta - y) / X.shape[0] + 2 * penalty * theta

        optimizer = GradientDescent(
            learning_rate=self.learning_rate,
            n_iteration=self.n_iteration,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        return optimizer.optimize(X, y, loss_fn, grad_fn, np.zeros(X.shape[1]))

    def _compute_train_stats(self, X, y) -> dict:
        n_samples, n_params = X.shape
        y_pred = X @ self.theta

        # Usual formula std_err = sqrt(sigma2 * diag((X.T @ X)^(-1))): only valid
        # for the exact, unpenalised solution.
        std_err = None
        if self.method == "ols" and self.alpha == 0 and n_samples > n_params:
            sigma2 = np.sum((y - y_pred) ** 2) / (n_samples - n_params)
            std_err = np.sqrt(sigma2 * np.diag(np.linalg.inv(X.T @ X)))

        return {
            "n_samples": n_samples,
            "R2": r_squared(y, y_pred),
            "MSE": mse(y, y_pred),
            "std_err": std_err,
        }


class LinearRegression(_LinearModel):
    """Least squares linear regression.

    Parameters
    ----------
    method : "ols" (normal equations) or "gd" (gradient descent).
    fit_intercept : add an intercept, stored in theta[0]. False by default.
    learning_rate, n_iteration, batch_size, random_state : see GradientDescent,
        only used when method="gd".
    """

    def __init__(
        self,
        method: Literal["ols", "gd"],
        fit_intercept: bool = False,
        learning_rate: float = 1e-2,
        n_iteration: int = 1000,
        batch_size: int | None = None,
        random_state: int | None = None,
    ):
        super().__init__(
            method, fit_intercept, 0.0, learning_rate, n_iteration, batch_size, random_state
        )


class RidgeRegression(_LinearModel):
    """Linear regression with an L2 penalty: ||y - X theta||^2 + alpha * ||theta||^2.

    Parameters
    ----------
    method : "ols" (closed form) or "gd" (gradient descent).
    fit_intercept : add an intercept, stored in theta[0] and not penalised.
    alpha : strength of the penalty, >= 0 (same convention as scikit-learn).
    learning_rate, n_iteration, batch_size, random_state : see GradientDescent,
        only used when method="gd".
    """

    def __init__(
        self,
        method: Literal["ols", "gd"],
        fit_intercept: bool,
        alpha: float,
        learning_rate: float = 1e-2,
        n_iteration: int = 1000,
        batch_size: int | None = None,
        random_state: int | None = None,
    ):
        super().__init__(
            method, fit_intercept, alpha, learning_rate, n_iteration, batch_size, random_state
        )
