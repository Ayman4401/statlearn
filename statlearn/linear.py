import numpy as np 
from typing import Literal 
from .base import BaseEstimator
from .preprocessing import StandardScaler
from .optimizers import GradientDescent  
from .metrics import * 


class LinearRegression(BaseEstimator): 
    def __init__(self , method: Literal["ols","gd"] ):
        self.method = method 
        
        

    def fit(self , X : np.ndarray , y : np.ndarray) -> "LinearRegression": 
        
        n_samples , n_features = X.shape 

        if self.method == "ols" :
            # X_inv = (X.T @ X)^(-1) , X.shape = (N , D) ; Y.shape = (N,1)  
            A , I = X.T @ X  , np.identity(n_features)
            X_inv = np.linalg.solve(A , I)
            self.theta = X_inv @ X.T @ y   # theta_hat.shape = (D,1)
            self.history = None 
        
        if self.method == "gd" : 

            optimizer = GradientDescent(learning_rate= 1e-2, n_iteration= 1000, batch_size=None)  
            theta_init = np.zeros((n_features ,))

            loss_fn = lambda X , y ,theta : (y - X @ theta).T @ (y - X @ theta)
            grad_fn = lambda X , y, theta :  2*X.T @ (X @ theta - y) 

            self.theta , self.history = optimizer.optimize(X , y  ,loss_fn , grad_fn , theta_init) 

        return self  
    
  
    def predict(self, X_next: np.ndarray) -> np.ndarray: 
        prediction = X_next @ self.theta 
        return prediction 

    # TODO : finish both functions 
    def score(self , X : np.ndarray , y : np.ndarray)-> dict: 
        y_pred = self.predict(X)

        r2 = r_squared(y , y_pred)
        MSE = mse(y , y_pred)
        MAE = mae(y , y_pred)

        return { 
        "R2": r2,
        "MAE": MAE,
        "MSE": MSE
    }
            
    def summary() -> None : 
        pass 

