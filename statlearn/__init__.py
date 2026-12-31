"""statlearn: linear models written from scratch with NumPy."""

from .base import BaseEstimator
from .linear import LinearRegression, RidgeRegression
from .metrics import cross_validate, mae, mse, r_squared, rmse
from .optimizers import GradientDescent
from .preprocessing import StandardScaler, train_test_split

__version__ = "0.1.0"

__all__ = [
    "BaseEstimator",
    "GradientDescent",
    "LinearRegression",
    "RidgeRegression",
    "StandardScaler",
    "cross_validate",
    "mae",
    "mse",
    "r_squared",
    "rmse",
    "train_test_split",
]
