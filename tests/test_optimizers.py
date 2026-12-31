import numpy as np
import pytest

from statlearn import GradientDescent


def grad_fn(X, y, theta):
    return 2 * X.T @ (X @ theta - y) / len(y)


def test_single_step():
    X, y = np.array([[1.0], [2.0]]), np.array([1.0, 2.0])
    # gradient at 0 = 2 * (-(1 * 1 + 2 * 2)) / 2 = -5
    theta, history = GradientDescent(0.1, 1).optimize(X, y, None, grad_fn, np.zeros(1))
    np.testing.assert_allclose(theta, [0.5])
    assert history == []


def test_theta_init_is_not_modified():
    X, y = np.ones((4, 1)), np.ones(4)
    theta_init = np.zeros(1)
    GradientDescent(0.1, 10).optimize(X, y, None, grad_fn, theta_init)
    assert theta_init[0] == 0


@pytest.mark.parametrize(
    "batch_size, expected",
    [(None, [10]), (3, [3, 3, 3, 1]), (5, [5, 5]), (1, [1] * 10), (99, [10])],
)
def test_each_epoch_covers_all_samples(batch_size, expected):
    batches = []

    def spy(X, y, theta):
        batches.append(X[:, 0])
        return np.zeros_like(theta)

    X = np.arange(10.0).reshape(-1, 1)
    GradientDescent(0.1, 2, batch_size).optimize(X, X[:, 0], None, spy, np.zeros(1))
    assert [len(b) for b in batches] == expected * 2
    epoch = np.concatenate(batches[: len(expected)])
    assert sorted(epoch) == list(range(10))


@pytest.mark.parametrize("args", [(0, 10), (0.1, 0), (0.1, 10, 0)])
def test_invalid_arguments(args):
    with pytest.raises(ValueError):
        GradientDescent(*args)
