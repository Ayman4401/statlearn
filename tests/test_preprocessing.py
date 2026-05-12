import pytest 
import numpy as np 
from statlearn.preprocessing import StandardScaler , train_test_split 

@pytest.fixture
def sample_data():
    """Provides a consistent dataset for multiple tests."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=float)
    y = np.array([0, 1, 0, 1, 0])
    return X, y

def test_scaler_math(sample_data):
    X, _ = sample_data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Check if mean is close to 0 and std is close to 1
    assert np.allclose(X_scaled.mean(axis=0), 0)
    assert np.allclose(X_scaled.std(axis=0), 1)

def test_inverse_transform(sample_data):
    X, _ = sample_data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_restored = scaler.inverse_transform(X_scaled)
    
    assert np.allclose(X, X_restored)

def test_split_proportions(sample_data):
    X, y = sample_data
    # 5 samples, test_size 0.4 should result in 2 test samples
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    
    assert len(x_test) == 2
    assert len(x_train) == 3
    assert len(y_test) == 2
    assert len(y_train) == 3

def test_split_random_state(sample_data):
    X, y = sample_data
    # Running twice with same seed should yield identical results
    res1 = train_test_split(X, y, 0.4, 42)
    res2 = train_test_split(X, y, 0.4, 42)
    
    for i in range(4):
        assert np.array_equal(res1[i], res2[i])