
"""
class StandardScaler:
    # attributs que tu vas stocker après fit :
    self.mean_   ← vecteur de moyennes, une par colonne
    self.std_    ← vecteur d'écarts-types, une par colonne

    def fit(self, X):
        # calculer mean_ et std_ avec numpy
        # retourner self

    def transform(self, X):
        # utiliser mean_ et std_ déjà calculés
        # appliquer la formule et retourner X transformé

    def fit_transform(self, X):
        # appeler self.fit(X) puis self.transform(X)

    def inverse_transform(self, X):
        # appliquer la formule inverse

"""
import numpy as np 

class StandardScaler:
     
    def __init__(self):
        self.mean_ = None 
        self.std_ = None 

    def fit(self, X):
        # calculer mean_ et std_ avec numpy
        # retourner self
        self.mean_ = np.mean(X , axis = 0)
        self.std_ = np.std(X , axis = 0)
        return self

    def transform(self, X):
        X_scaled = (X - self.mean_) / self.std_
        return X_scaled

    def fit_transform(self, X):
        # appeler self.fit(X) puis self.transform(X)
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        # appliquer la formule inverse
        return Z * self.std_ + self.mean_

def train_test_split(x : np.ndarray , y : np.ndarray , test_size : float , random_state : int | None) -> tuple[np.ndarray , np.ndarray , np.ndarray , np.ndarray] : 

    N = len(x)
    np.random.seed(random_state)
    indices = np.random.permutation(N)

    test_count = int(N*(test_size))

    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    # use .iloc if its a DataFrame else standard indexing 
    # this makes it compatible with both pandas and numpy 
    if hasattr(x , 'iloc'): 
        x_train , x_test = x.iloc[train_idx] , x.iloc[test_idx]
        y_train , y_test = y.iloc[train_idx] , y.iloc[test_idx]
    else: 
        x_train , x_test = x[train_idx] , x[test_idx]
        y_train , y_test = y[train_idx] , y[test_idx]


    return  x_train , x_test , y_train , y_test


