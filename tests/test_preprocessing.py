import numpy as np
import pandas as pd
import pytest

from statlearn import StandardScaler, train_test_split


def test_scaler(data):
    X = data[0] * 10 + 3
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1)
    np.testing.assert_allclose(scaler.inverse_transform(Z), X)


def test_scaler_constant_feature():
    X = np.column_stack((np.full(7, 0.1), np.arange(7.0)))
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    np.testing.assert_allclose(Z[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_transform(Z), X)


def test_scaler_not_fitted():
    with pytest.raises(RuntimeError, match="not fitted"):
        StandardScaler().transform(np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="not fitted"):
        StandardScaler().inverse_transform(np.ones((2, 2)))


def test_split_sizes_and_alignment():
    x = np.arange(10).reshape(-1, 1)
    y = np.arange(10) * 2
    x_train, x_test, y_train, y_test = train_test_split(x, y, 0.3, random_state=0)
    assert len(x_train) == 7 and len(x_test) == 3
    np.testing.assert_array_equal(x_train[:, 0] * 2, y_train)
    np.testing.assert_array_equal(x_test[:, 0] * 2, y_test)
    assert sorted(np.r_[x_train[:, 0], x_test[:, 0]]) == list(range(10))


def test_split_is_reproducible_and_keeps_global_seed():
    x = np.arange(50)
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    first = train_test_split(x, x, 0.2, random_state=1)
    assert np.random.rand() == expected
    for a, b in zip(first, train_test_split(x, x, 0.2, random_state=1)):
        np.testing.assert_array_equal(a, b)


def test_split_mixes_pandas_and_numpy():
    x = pd.DataFrame({"a": range(10)}, index=range(100, 110))
    x_train, x_test, y_train, y_test = train_test_split(x, np.arange(10), 0.2, random_state=0)
    assert isinstance(x_train, pd.DataFrame)
    np.testing.assert_array_equal(x_train["a"], y_train)
    np.testing.assert_array_equal(x_test["a"], y_test)


@pytest.mark.parametrize("test_size", [0, 1, 1.5, 0.01])
def test_split_invalid_test_size(test_size):
    with pytest.raises(ValueError, match="test_size"):
        train_test_split(np.arange(10), np.arange(10), test_size)


def test_split_length_mismatch():
    with pytest.raises(ValueError, match="different lengths"):
        train_test_split(np.arange(10), np.arange(9), 0.2)
