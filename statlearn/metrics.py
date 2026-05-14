import numpy as np

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    pass

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    pass 


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    pass 


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    pass 

def cross_validate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5
) -> dict :  # retourne mean et std de chaque métrique sur les k folds
    pass 
