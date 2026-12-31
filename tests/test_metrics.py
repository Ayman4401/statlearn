import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from statlearn import LinearRegression, cross_validate, mae, mse, r_squared, rmse


@pytest.mark.parametrize(
    "ours, reference",
    [
        (mse, sk.mean_squared_error),
        (rmse, sk.root_mean_squared_error),
        (mae, sk.mean_absolute_error),
        (r_squared, sk.r2_score),
    ],
)
def test_matches_sklearn(ours, reference):
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.normal(size=(2, 50))
    assert ours(y_true, y_pred) == pytest.approx(reference(y_true, y_pred))
    # (N, 1) against (N,) must not broadcast to (N, N)
    assert ours(y_true.reshape(-1, 1), y_pred) == pytest.approx(reference(y_true, y_pred))


def test_shape_mismatch():
    with pytest.raises(ValueError, match="different shapes"):
        mse(np.zeros(3), np.zeros(1))


def test_r_squared_constant_target():
    assert r_squared(np.ones(3), np.zeros(3)) == 0.0


def test_cross_validate_with_scoring(data):
    X, y = data
    model = LinearRegression("ols", fit_intercept=True)
    result = cross_validate(model, X, y, k=5, scoring=rmse, random_state=0)
    assert set(result) == {"mean_rmse", "std_rmse"}
    assert result["mean_rmse"] == pytest.approx(0.5, abs=0.05)  # std of the noise
    assert result == cross_validate(model, X, y, k=5, scoring=rmse, random_state=0)
    assert model.theta is None  # the original model is untouched


def test_cross_validate_default_scoring_and_pandas(data):
    X, y = data
    model = LinearRegression("ols", fit_intercept=True)
    result = cross_validate(model, X, y, random_state=0)
    assert set(result) == {f"{s}_{m}" for s in ("mean", "std") for m in ("R2", "MAE", "MSE")}
    # Non-default index: rows must be selected by position
    index = np.arange(300) + 1000
    frame = cross_validate(
        model, pd.DataFrame(X, index=index), pd.Series(y, index=index), random_state=0
    )
    assert frame == pytest.approx(result)


def test_cross_validate_uses_every_sample_once_for_testing():
    seen = []

    class Spy:
        def fit(self, X, y):
            self.train = set(X[:, 0])

        def predict(self, X):
            assert not self.train & set(X[:, 0])
            seen.extend(X[:, 0])
            return X[:, 0]

    X = np.arange(11.0).reshape(-1, 1)
    cross_validate(Spy(), X, X[:, 0], k=3, scoring=mse)
    assert sorted(seen) == list(range(11))


@pytest.mark.parametrize("k", [1, 301])
def test_cross_validate_invalid_k(data, k):
    with pytest.raises(ValueError, match="k must be"):
        cross_validate(LinearRegression("ols"), *data, k=k)
