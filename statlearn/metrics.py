import numpy as np
from .preprocessing  import train_test_split 

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    diff_squared = (y_true - y_pred)**2 
    MSE = np.mean(diff_squared)
    return MSE 

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    MSE = mse(y_pred , y_pred)
    return np.sqrt(MSE)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float: 
    diff = np.absolute(y_true - y_pred)
    MAE = np.mean(diff)
    return MAE 
     

def r_squared(y_true: np.ndarray, y_pred: np.ndarray ) -> float: 
    scr = np.sum((y_true - y_pred) ** 2)
    sct = np.sum((y_true - np.mean(y_true)) ** 2)

    if sct == 0: return 0.0  
           
    return float(1.0 - (scr / sct))

def cross_validate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5 , 
    scoring: callable = None
) -> dict :  # retourne mean et std de chaque métrique sur les k folds
    
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices) 
    
    bins_indices = np.array_split(indices, k)

    scores = [] 
    for i in range(k): 
        # TEST : Le bin actuel
        test_idx = bins_indices[i]
        
        # TRAIN : Fusion de tous les autres sauf le i-ème
        train_idx = np.concatenate([bins_indices[j] for j in range(k) if j != i])
        
        
        if hasattr(X, 'iloc'):
            x_train, x_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        else:
            x_train, x_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
        
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        # Calcul du score
        score = scoring(y_test, y_pred)
        scores.append(score)

    return { 
        f"mean_{scoring.__name__}": np.mean(scores), 
        f"std_{scoring.__name__}": np.std(scores)
    }
    
    
