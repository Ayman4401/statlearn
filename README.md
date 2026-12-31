# statlearn

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![tests](https://github.com/Ayman4401/statlearn/actions/workflows/tests.yml/badge.svg)](https://github.com/Ayman4401/statlearn/actions/workflows/tests.yml)

Une petite librairie de machine learning codée *from scratch* avec NumPy, avec une
interface inspirée de scikit-learn (`fit` / `predict` / `score`).

L'objectif est de comprendre ce qui se passe à l'intérieur des modèles linéaires : les
équations, l'optimisation et l'évaluation sont écrites à la main, puis vérifiées en les
comparant à scikit-learn. NumPy est la seule dépendance.

## Fonctionnalités

| Module | Contenu |
| --- | --- |
| `linear` | `LinearRegression` et `RidgeRegression`, par équations normales ou descente de gradient |
| `optimizers` | `GradientDescent` : batch, mini-batch et stochastique |
| `preprocessing` | `StandardScaler`, `train_test_split` |
| `metrics` | `mse`, `rmse`, `mae`, `r_squared`, `cross_validate` (k-fold) |

## Installation

Python 3.10 ou plus récent :

```bash
pip install git+https://github.com/Ayman4401/statlearn.git
```

> `pip install statlearn` installe une autre librairie, sans lien avec ce projet.

## Démarrage rapide

```python
import numpy as np
from statlearn import LinearRegression, StandardScaler, train_test_split

# y = 5 + 1*x1 - 2*x2 + bruit
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
y = 5 + X @ np.array([1.0, -2.0]) + rng.normal(scale=0.5, size=200)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

model = LinearRegression("ols", fit_intercept=True).fit(X_train, y_train)
model.summary()
```

```text
LinearRegression (method=ols)
n_samples = 160, R2 = 0.9454, MSE = 0.2615
                    coef     std err           t
intercept         4.9479      0.0408      121.23
x1                0.9835      0.0409       24.03
x2               -1.9627      0.0409      -47.95
```

```python
y_pred = model.predict(X_test)
model.score(X_test, y_test)  # dictionnaire : R2, MAE, MSE
```

### Ridge par descente de gradient mini-batch

```python
from statlearn import RidgeRegression

ridge = RidgeRegression(
    "gd",
    fit_intercept=True,
    alpha=1.0,
    learning_rate=0.01,
    n_iteration=200,
    batch_size=32,  # None = batch, 1 = stochastique
    random_state=0,
).fit(X_train, y_train)

ridge.theta    # coefficients, l'ordonnée à l'origine en premier
ridge.history  # valeur de la perte après chaque epoch
```

### Validation croisée

```python
from statlearn import cross_validate, rmse

cross_validate(ridge, X_train, y_train, k=5, scoring=rmse, random_state=0)
# {"mean_rmse": ..., "std_rmse": ...}
```

Sans `scoring`, toutes les métriques de `score()` sont calculées.

## Comparaison avec scikit-learn

Jeu de données *diabetes* (442 patients, 10 variables), 20 % des données en test :

| Modèle | R² statlearn | R² scikit-learn | Écart max. sur les coefficients |
| --- | --- | --- | --- |
| Linéaire, équations normales | 0,3297 | 0,3297 | < 1e-10 |
| Linéaire, descente de gradient | 0,3297 | 0,3297 | < 1e-10 |
| Ridge (α = 10), équations normales | 0,3285 | 0,3285 | < 1e-10 |
| Ridge (α = 10), descente de gradient | 0,3285 | 0,3285 | < 1e-10 |

## Comment ça marche

Les deux modèles minimisent la même fonction, avec $\alpha = 0$ pour la régression linéaire :

$$J(\theta) = \lVert y - X\theta \rVert^2 + \alpha \, \theta^\top D \, \theta$$

$D$ est la matrice identité, avec un 0 à la position de l'ordonnée à l'origine s'il y en a
une : celle-ci n'est pas pénalisée.

**Équations normales (`"ols"`).** Annuler le gradient donne un système linéaire à résoudre
directement :

$$(X^\top X + \alpha D)\,\theta = X^\top y$$

**Descente de gradient (`"gd"`).** On part de $\theta = 0$ et on descend le gradient de
$J/n$, avec un pas $\eta$ constant :

$$\theta \leftarrow \theta - \eta \left( \frac{2}{n} X^\top (X\theta - y) + \frac{2\alpha}{n} D\theta \right)$$

En mini-batch, le premier terme est estimé sur un lot de données au lieu du jeu complet.

### Choix de conception

- **Résoudre le système plutôt qu'inverser la matrice** : `np.linalg.solve` demande moins de
  calculs et est plus stable numériquement que le calcul de $(X^\top X)^{-1}$.
- **Moyenner le gradient au lieu de le sommer** : le minimum est le même, mais le choix du
  pas d'apprentissage ne dépend plus de la taille du jeu de données.
- **Échouer clairement** : des variables colinéaires, une descente qui diverge ou des formes
  incompatibles lèvent une erreur explicite au lieu de donner des `nan` ou un score faux.
- **Pas d'effet de bord** : `cross_validate` travaille sur des copies du modèle, et
  `random_state` ne modifie pas la graine globale de NumPy.

## Limites

- `score()` renvoie un dictionnaire et les coefficients sont dans `theta` : les modèles ne
  sont pas prévus pour `Pipeline` ou `GridSearchCV` de scikit-learn.
- Les équations normales sont moins précises qu'une décomposition QR ou SVD lorsque les
  variables sont presque colinéaires.
- Le pas d'apprentissage est constant : mieux vaut standardiser les variables avant
  d'utiliser `method="gd"`.
- `LinearRegression` n'ajoute pas d'ordonnée à l'origine par défaut
  (`fit_intercept=False`).

## Développement

```bash
git clone https://github.com/Ayman4401/statlearn.git
cd statlearn
pip install -e ".[dev]"
```

```bash
pytest        # tests
ruff check .  # style
```

Les tests comparent les modèles et les métriques à scikit-learn, et couvrent les cas
limites. Ils sont lancés à chaque push avec Python 3.10, 3.12 et 3.14.

```text
statlearn/      code de la librairie
tests/          tests pytest
```
