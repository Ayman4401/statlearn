import numpy as np
import pytest


@pytest.fixture
def data():
    """300 samples, y = 5 + X @ [1, -2, 3] + noise."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = 5 + X @ np.array([1.0, -2.0, 3.0]) + rng.normal(scale=0.5, size=300)
    return X, y
