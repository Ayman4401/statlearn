import numpy as np 

class GradientDescent: 

    # TODO : add fonctionnalite batch_size

    def __init__(
            self , 
            learning_rate : float , 
            n_iteration : int ,
            batch_size : int = None):  # Bone = Batch GD , 1 = stochastique GD , n = mini batch 
        
        self.lr = learning_rate
        self.n_iter = n_iteration
        self.batch_size = batch_size  
    
    def optimize(self , X: np.ndarray , y : np.ndarray , loss_fn : callable , 
                 grad_fn: callable , theta_init : np.ndarray)-> tuple[np.ndarray , list[float]] : 
        
        theta_t = theta_init.copy() 
        history = []

        for i in range(self.n_iter): 
            gradient = grad_fn(X , y , theta_t)
            theta_t = theta_t - self.lr* gradient 

            if loss_fn: 
                current_loss = loss_fn(X , y , theta_t)
                history.append(current_loss)
        
        return theta_t , history 
    


    