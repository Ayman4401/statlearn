
import numpy as np 

""" 
Abstract class 
"""
class BaseEstimator: 
    def fit(self, X: np.ndarray , y : np.ndarray) -> "BaseEstimator": 
        pass 

    def predict(self, X: np.ndarray) -> np.ndarray: 
        pass 

    def score(self, X: np.ndarray, y: np.ndarray) -> dict: 
        pass 