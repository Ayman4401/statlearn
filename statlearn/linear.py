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

class RidgeRegression(BaseEstimator): 
    def __init__(self ,method: Literal["ols","gd"], fit_intercept: bool , alpha : float ):
        self.method = method  
        self.fit_intercept = fit_intercept
        self.alpha = alpha  

    def fit(self , X_data : np.ndarray , y : np.ndarray) -> RidgeRegression:
        
        X = np.copy(X_data)
        n_samples  = X.shape[0]

        if self.fit_intercept :  
            X = np.column_stack((np.ones(n_samples), X))

        if self.method == "ols" :
            # M_inv = (X.T @ X + alpha*I_p)^(-1) , X.shape = (N , D) ; Y.shape = (N,1)  
            A , I = X.T @ X  , np.identity(X.shape[1])
            if self.fit_intercept : I[0,0] = 0   # we don't penalise B0 

            M_alpha = A + self.alpha *I 
            M_inv = np.linalg.solve(M_alpha , I)
            self.theta = M_inv @ X.T @ y   # theta_hat.shape = (D,1)
            self.history = None 
        
        elif self.method == "gd" : 
            optimizer = GradientDescent(learning_rate= 1e-2, n_iteration= 1_000, batch_size=None)  
            theta_init = np.zeros((X.shape[1] ,))

            if self.fit_intercept:   # making sure not to penalise B0 
                loss_fn = lambda X , y ,theta : (1/n_samples)*(y - X @ theta).T @ (y - X @ theta)+ self.alpha*theta[1:].T @ theta[1:]
                grad_fn = lambda X, y, theta: (2 / n_samples) * (X.T @ (X @ theta - y)) + np.concatenate(([0], 2 * self.alpha * theta[1:]))
            else : 
                loss_fn = lambda X , y ,theta : (1/n_samples)*(y - X @ theta).T @ (y - X @ theta)+ self.alpha*theta.T @ theta  
                grad_fn = lambda X , y, theta :  (2 / n_samples) * (X.T @ (X @ theta - y)) + 2 * self.alpha * theta
            
            self.theta , self.history = optimizer.optimize(X , y  ,loss_fn , grad_fn , theta_init) 
        else:
            raise ValueError(f"Unknown method '{self.method}'. Expected 'ols' or 'gd'.")

        return self  
    
    def predict(self, X_next : np.ndarray):
        
        if self.theta is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        if self.fit_intercept:
            X_next = np.column_stack([np.ones(X_next.shape[0]), X_next])
            
        return X_next @ self.theta
    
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