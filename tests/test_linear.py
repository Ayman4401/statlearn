import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from statlearn import BaseEstimator, LinearRegression, RidgeRegression


def sklearn_theta(model, X, y):
    model.fit(X, y)
    return np.r_[model.intercept_, model.coef_] if model.fit_intercept else model.coef_


@pytest.mark.parametrize("method", ["ols", "gd"])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_linear_matches_sklearn(data, method, fit_intercept):
    X, y = data
    expected = sklearn_theta(linear_model.LinearRegression(fit_intercept=fit_intercept), X, y)
    model = LinearRegression(method, fit_intercept=fit_intercept).fit(X, y)
    np.testing.assert_allclose(model.theta, expected, atol=1e-6)


@pytest.mark.parametrize("method", ["ols", "gd"])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 100.0])
def test_ridge_matches_sklearn(data, method, fit_intercept, alpha):
    X, y = data
    expected = sklearn_theta(linear_model.Ridge(alpha=alpha, fit_intercept=fit_intercept), X, y)
    model = RidgeRegression(method, fit_intercept, alpha).fit(X, y)
    np.testing.assert_allclose(model.theta, expected, atol=1e-6)


def test_linear_has_no_intercept_by_default(data):
    X, y = data
    assert LinearRegression("ols").fit(X, y).theta.shape == (3,)


def test_gd_converges_on_large_dataset():
    # Regression: the gradient was summed, not averaged, and diverged.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10_000, 2))
    model = LinearRegression("gd").fit(X, X @ [1.0, 2.0])
    np.testing.assert_allclose(model.theta, [1.0, 2.0], atol=1e-6)


@pytest.mark.parametrize("batch_size, n_iteration", [(1, 50), (32, 500)])
def test_mini_batch(data, batch_size, n_iteration):
    X, y = data

    def fit():
        return LinearRegression(
            "gd",
            fit_intercept=True,
            learning_rate=1e-3,
            n_iteration=n_iteration,
            batch_size=batch_size,
            random_state=0,
        ).fit(X, y)

    model = fit()
    exact = LinearRegression("ols", fit_intercept=True).fit(X, y).theta
    np.testing.assert_allclose(model.theta, exact, atol=0.1)
    np.testing.assert_array_equal(model.theta, fit().theta)


def test_history(data):
    X, y = data
    model = RidgeRegression("gd", True, 1.0, n_iteration=50).fit(X, y)
    assert len(model.history) == 50
    assert np.all(np.diff(model.history) < 0)
    assert RidgeRegression("ols", True, 1.0).fit(X, y).history is None


@pytest.mark.parametrize("method", ["ols", "gd"])
def test_accepts_column_y_and_pandas(data, method):
    X, y = data
    expected = LinearRegression(method).fit(X, y)
    column = LinearRegression(method).fit(X, y.reshape(-1, 1))
    frame = LinearRegression(method).fit(pd.DataFrame(X), pd.Series(y))
    np.testing.assert_allclose(column.theta, expected.theta)
    np.testing.assert_allclose(frame.theta, expected.theta)
    assert column.score(X, y.reshape(-1, 1)) == pytest.approx(expected.score(X, y))


def test_fit_does_not_modify_inputs(data):
    X, y = data
    X_before, y_before = X.copy(), y.copy()
    RidgeRegression("ols", True, 1.0).fit(X, y)
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)


def test_score(data):
    X, y = data
    scores = LinearRegression("ols", fit_intercept=True).fit(X, y).score(X, y)
    assert set(scores) == {"R2", "MAE", "MSE"}
    assert scores["R2"] == pytest.approx(
        linear_model.LinearRegression().fit(X, y).score(X, y)
    )


def test_collinear_features():
    x = np.arange(10.0)
    X = np.column_stack((x, 2 * x))
    with pytest.raises(np.linalg.LinAlgError, match="collinear"):
        LinearRegression("ols").fit(X, x)
    assert np.all(np.isfinite(RidgeRegression("ols", True, 1.0).fit(X, x).theta))


def test_gd_divergence_is_reported(data):
    X, y = data
    with pytest.raises(RuntimeError, match="diverged"):
        LinearRegression("gd").fit(X * 1000, y)


def test_std_err_known_values():
    # x = 1..5, y = [2, 4, 5, 4, 5]: slope 0.6, intercept 2.2, SSR 2.4, Sxx 10.
    # sigma2 = 2.4 / 3 = 0.8, se(slope) = sqrt(0.8 / 10),
    # se(intercept) = sqrt(0.8 * (1/5 + 9/10)).
    X = np.arange(1.0, 6.0).reshape(-1, 1)
    model = LinearRegression("ols", fit_intercept=True).fit(X, np.array([2.0, 4, 5, 4, 5]))
    np.testing.assert_allclose(model.theta, [2.2, 0.6])
    np.testing.assert_allclose(model._train_stats["std_err"], np.sqrt([0.88, 0.08]))


def test_summary(data, capsys):
    X, y = data
    LinearRegression("ols", fit_intercept=True).fit(X, y).summary()
    out = capsys.readouterr().out
    assert "intercept" in out and "x3" in out and "std err" in out

    RidgeRegression("gd", False, 1.0).fit(X, y).summary()
    out = capsys.readouterr().out
    assert "intercept" not in out and "x3" in out and "std err" not in out


@pytest.mark.parametrize("model", [LinearRegression("ols"), RidgeRegression("ols", True, 1.0)])
def test_not_fitted(data, model):
    X, _ = data
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.summary()


def test_invalid_arguments(data):
    X, y = data
    with pytest.raises(ValueError, match="Unknown method"):
        LinearRegression("foo").fit(X, y)
    with pytest.raises(ValueError, match="alpha"):
        RidgeRegression("ols", True, -1.0).fit(X, y)
    with pytest.raises(ValueError, match="2-dimensional"):
        LinearRegression("ols").fit(X[:, 0], y)
    with pytest.raises(ValueError, match="y must have shape"):
        LinearRegression("ols").fit(X, y[:-1])


def test_base_estimator_is_abstract():
    with pytest.raises(TypeError):
        BaseEstimator()
