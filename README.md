# statlearn

Modèles linéaires codés *from scratch* avec NumPy : régression linéaire et Ridge,
par équations normales ou par descente de gradient. Les résultats sont vérifiés
dans les tests en les comparant à ceux de scikit-learn.

## Contenu

| Module | Contenu |
| --- | --- |
| `linear` | `LinearRegression`, `RidgeRegression` |
| `optimizers` | `GradientDescent` (batch, mini-batch, stochastique) |
| `preprocessing` | `StandardScaler`, `train_test_split` |
| `metrics` | `mse`, `rmse`, `mae`, `r_squared`, `cross_validate` |

## Installation

Python 3.10 ou plus récent. Depuis la racine du dépôt :

```bash
pip install -e .
```

## Exemple

```python
import numpy as np
from statlearn import (
    LinearRegression, RidgeRegression, StandardScaler, cross_validate, rmse, train_test_split,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
y = 5 + X @ np.array([1.0, -2.0]) + rng.normal(scale=0.5, size=200)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

model = LinearRegression("ols", fit_intercept=True).fit(X_train, y_train)
model.summary()
print(model.score(X_test, y_test))  # {"R2": ..., "MAE": ..., "MSE": ...}

# Ridge par descente de gradient mini-batch
ridge = RidgeRegression(
    "gd", fit_intercept=True, alpha=1.0, learning_rate=0.01, batch_size=32, random_state=0
).fit(X_train, y_train)
print(ridge.theta, ridge.history[-1])

print(cross_validate(ridge, X_train, y_train, k=5, scoring=rmse, random_state=0))
```

## À savoir

- Les deux modèles minimisent `||y - Xθ||² + α||θ||²` (α = 0 pour `LinearRegression`).
  C'est la même convention que scikit-learn, et l'ordonnée à l'origine n'est pas pénalisée.
- Avec `fit_intercept=True`, l'ordonnée à l'origine est `theta[0]`.
  `LinearRegression` n'en ajoute pas par défaut.
- Avec `method="gd"`, mieux vaut standardiser les variables. Si la descente diverge,
  une erreur explicite est levée.
- `summary()` affiche les erreurs standards et les statistiques t uniquement pour la
  solution exacte sans pénalité.

## Tests

```bash
pip install -e ".[dev]"
```

```bash
pytest
```
