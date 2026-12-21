# Linear models

Linear models are fast to fit, easy to read through their coefficients, and a good baseline for any
regression or classification task. They work best on scaled features; see [Preprocessing](preprocessing.md).

| Use | Estimators |
|---|---|
| Least squares | `LinearRegression` |
| Regularized regression | `Ridge`, `Lasso`, `ElasticNet`, `Lars`, `LassoLars` |
| Regularization chosen by cross-validation | `RidgeCV`, `LassoCV`, `ElasticNetCV`, `LarsCV`, `LassoLarsCV` |
| Regularization chosen by an information criterion | `LassoLarsIC` |
| Classification | `LogisticRegression`, `LogisticRegressionCV`, `RidgeClassifier`, `RidgeClassifierCV`, `SGDClassifier`, `Perceptron` |
| Robust and quantile regression | `HuberRegressor`, `QuantileRegressor` |
| Counts, positive targets and other distributions | `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` |
| Bayesian regression | `BayesianRidge`, `ARDRegression` |
| Monotone fits | `IsotonicRegression` |

## Regression

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((10_000, 8), dtype=np.float32)
y = X @ np.arange(8, dtype=np.float32) + 1.0

ols = mojolearn.LinearRegression().fit(X, y)
print(ols.coef_, ols.intercept_)

ridge = mojolearn.Ridge(alpha=0.5).fit(X, y)
lasso = mojolearn.Lasso(alpha=0.01).fit(X, y)
print(ridge.score(X, y), lasso.score(X, y))
```

To let the data pick the penalty, use a cross-validated estimator:

```python
model = mojolearn.RidgeCV(alphas=(0.01, 0.1, 1.0)).fit(X, y)
print(model.alpha_)
```

`LarsCV` and `LassoLarsCV` choose the alpha of the LARS path by cross-validation, and `LassoLarsIC` by the AIC or
BIC of each step of one path:

```python
lars = mojolearn.LassoLarsCV(cv=5).fit(X, y)
print(lars.alpha_, lars.cv_alphas_.shape, lars.mse_path_.shape)

ic = mojolearn.LassoLarsIC(criterion="bic").fit(X, y)
print(ic.alpha_, ic.criterion_[:3])
```

## Paths and function forms

The functions of scikit-learn's `linear_model`, `isotonic` and `svm` modules run the code of the class they belong
to:

```python
alphas, active, coefs = mojolearn.linear_model.lars_path(X, y, method="lasso")
alphas, coefs, gaps = mojolearn.linear_model.lasso_path(X, y, alphas=50)
coef = mojolearn.linear_model.ridge_regression(X, y, alpha=1.0)

fitted = mojolearn.isotonic.isotonic_regression(np.array([5, 3, 1, 2, 8], dtype=np.float32))
print(mojolearn.isotonic.check_increasing(X[:, 0], y))
```

`lars_path_gram` takes the Gram matrix and X'y instead of X and y, `enet_path` the elastic net's `l1_ratio`, and
`svm.l1_min_c(X, labels)` gives the smallest C for which an L1-penalized classifier is not empty.

`check_increasing` warns, as scikit-learn does, when the 95% confidence interval of Spearman's rho spans zero.
The deprecation warnings that `lasso_path` and `enet_path` give for `n_alphas` and `alphas=None` are
UserWarning here, not FutureWarning.

## Classification

`LogisticRegression` uses the logistic loss for two classes and the multinomial loss for more. `C` is the
inverse regularization strength, as in scikit-learn.

```python
labels = (X[:, 0] + X[:, 1] > 1.0).astype(np.int64)
clf = mojolearn.LogisticRegression(C=10.0).fit(X, labels)
proba = clf.predict_proba(X[:5])
print(clf.classes_, clf.coef_)
```

`RidgeClassifierCV` picks the penalty of `RidgeClassifier` by leave-one-out (`cv=None`) or by the accuracy over
the folds of an integer `cv`:

```python
rclf = mojolearn.RidgeClassifierCV(alphas=(0.1, 1.0, 10.0)).fit(X, labels)
print(rclf.alpha_, rclf.best_score_)
```

## Saving a model

`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` and `LogisticRegression` save to a file and load back:

```python
ridge.save("ridge.npz")
loaded = mojolearn.Ridge.load("ridge.npz")
```

## Devices and numeric modes

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `identical` is the
default. On Apple GPUs you can choose `fast` instead, which is tuned for speed and does not promise
identical bits: call `mojolearn.set_numeric_mode()` with `"fast"`. See [Numeric modes](numeric_modes.md).

## See also

- [Choosing an estimator](choosing_an_estimator.md)
- Kernel methods for non-linear fits: `SVC`, `SVR`, `KernelRidge`
- API reference: [Linear models](../api/linear.rst),
  [Support vector machines and kernel methods](../api/svm_kernels.rst)
