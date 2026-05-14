import pytest 
import numpy as np 
from statlearn.linear import LinearRegression
from statlearn.preprocessing import StandardScaler

@pytest.fixture
def sample_data(): 
    x_vals = np.array([
    194.5, 194.3, 197.9, 198.4, 199.4, 199.9, 200.9, 201.1, 
    201.4, 201.3, 203.6, 204.6, 209.5, 208.6, 210.7, 211.9, 212.2
    ])

    y_vals = np.array([
    131.785, 131.785, 135.025, 135.545, 136.455, 136.829, 137.822, 138.003,
    138.057, 138.039, 140.037, 142.439, 145.469, 144.342, 146.300, 147.538, 147.799
    ])
    return x_vals , y_vals

## solution analytique du probleme initial ## 
@pytest.fixture
def expected(sample_data): 
  
    x_vals , y_vals = sample_data
    xy = np.sum(x_vals*y_vals) 
    x_square = np.sum(x_vals**2 )

    B2 = (xy -np.mean(x_vals)* np.sum(y_vals))/ np.sum((x_vals- np.mean(x_vals))**2)
    B1 = np.mean(y_vals) - B2 * np.mean(x_vals)

    a = np.array([B1 , B2])

    return a


def test_ols_known_solution(expected , sample_data ):
    # sur tes 17 observations, theta doit être [-42.167, 0.896]
    # utilise np.allclose(theta, expected, atol=1e-3)
    model_ols = LinearRegression(method = "ols")


    x_vals , y_vals  = sample_data 
    X = np.column_stack((np.ones(len(x_vals)), x_vals))
    print(type(model_ols.fit(X,y_vals)))
    theta  , history = model_ols.fit(X,y_vals).theta , model_ols.fit(X,y_vals).history

    
    assert expected.shape ==  theta.shape 
    assert np.allclose(theta , expected ,rtol=1e-3)

def test_GD_known_solution(expected , sample_data): 
    # sur tes 17 observations, theta doit être [-42.167, 0.896]
    # bien sur apres rendre a l'echelle initial
    # utilise np.allclose(theta, expected, atol=1e-3)

    # 1. Setup 
    model_GD = LinearRegression(method = "gd")
    x_vals , y_vals  = sample_data 

    scaler = StandardScaler() 
    mean , std  = scaler.fit(x_vals).mean_ , scaler.fit(x_vals).std_
    X_scaled = scaler.fit_transform(x_vals)
    X = np.column_stack((np.ones(len(x_vals)), X_scaled))
    
    theta  , history = model_GD.fit(X,y_vals).theta , model_GD.fit(X,y_vals).history

    # since the first model is y = B0 + B1*x 
    # after scaling x_scaled = (x-mu)/sigma the new model is 
    # y = Bo' + B1'*x  to get the same value we calculate 
    # B0 = B0' - B1'*mu/sigma and B1' = B1'/sigma 

    theta[0] = theta[0] - (theta[1]*mean)/std 
    theta[1] = theta[1]/std 
    
    
    assert expected.shape ==  theta.shape   , "solution does not match shape"
    assert np.allclose(theta , expected ,rtol=1e-3) , "solution didn't converge to the right solution"
    assert is_decreasing(history)

def is_decreasing(array: np.ndarray) -> bool:
    # np.diff calculates [a[1]-a[0], a[2]-a[1], ...]
    # For a decreasing array, all these results must be <= 0
    return np.all(np.diff(array) <= 1e-9)

def test_ols_perfect_fit():
    # génère y = 3 + 2*x exactement (sans bruit)
    # OLS doit retrouver theta = [3.0, 2.0] exactement
    x = np.linspace(-10 ,10 , 30)
    y = 3 + 2*x 
    
    X = np.column_stack((np.ones(len(x)), x))
    model_ols = LinearRegression(method = "ols")
    gd = model_ols.fit(X , y)

    theta = gd.theta

    expected = np.array([3.0 , 2.0])
 
    assert np.allclose(theta ,[3. , 2.]) 

def test_gd_matches_ols_predictions(sample_data):
    # après standardisation complète et convergence
    # np.allclose(MCO.predict(X_test), GD.predict(X_scaled_test), atol=1e-2)
    # 1. Setup 
    model_GD = LinearRegression(method="gd")
    model_ols = LinearRegression(method="ols")
    x_vals, y_vals = sample_data 

    scaler = StandardScaler() 
    # fit once, then grab params
    X_scaled = scaler.fit_transform(x_vals)
    mean, std = scaler.mean_, scaler.std_ 

 
    X_s = np.column_stack((np.ones(len(x_vals)), X_scaled))
    X = np.column_stack((np.ones(len(x_vals)), x_vals))

    MCO = model_ols.fit(X, y_vals)
    GD = model_GD.fit(X_s, y_vals)

    # Predictions
    xn_mco = MCO.predict(np.array([1, 200]))
    xn_gd  = GD.predict(np.array([1, (200 - mean) / std]))

    assert np.abs(xn_gd - xn_mco) < 1e-2


