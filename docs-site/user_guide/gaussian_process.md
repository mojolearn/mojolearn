# Gaussian processes

A Gaussian process predicts a value and how sure it is about that value. It suits small and medium data
sets where an uncertainty estimate matters, such as calibration curves, experiment design and smooth
signals. The kernel says which inputs count as similar.

| Use | Estimators |
|---|---|
| Regression with a standard deviation per prediction | `GaussianProcessRegressor` |
| Classification with probabilities | `GaussianProcessClassifier` |
| Kernels for smooth functions | `RBF`, `Matern`, `RationalQuadratic` |
| Kernels for repeating and linear functions | `ExpSineSquared`, `DotProduct` |
| Constants, noise and the kernels of `metrics.pairwise` | `ConstantKernel`, `WhiteKernel`, `PairwiseKernel` |
| Combinations | `Sum`, `Product`, `Exponentiation` |

## Regression

Kernels combine with `+`, `*` and `**`. A `ConstantKernel` times an `RBF` models the signal, and a
`WhiteKernel` models noise. With `optimizer="fmin_l_bfgs_b"`, `fit` tunes the kernel parameters.

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((200, 3), dtype=np.float32)
y = np.sin(X.sum(axis=1)).astype(np.float32)

kernel = (mojolearn.ConstantKernel(1.0) * mojolearn.RBF([1.0, 1.0, 1.0])
          + mojolearn.WhiteKernel(0.01))
gp = mojolearn.GaussianProcessRegressor(kernel, optimizer="fmin_l_bfgs_b").fit(X, y)
mean, std = gp.predict(X[:5], return_std=True)
print(gp.kernel_)
```

`kernel_` holds the fitted kernel, and `log_marginal_likelihood()` scores a set of kernel parameters.

A kernel can be called by itself. `kernel(X)` is the matrix of its values between the rows of `X`, and
`kernel(X, eval_gradient=True)` also returns the gradient in the log of each free parameter:

```python
seasonal = mojolearn.ExpSineSquared(length_scale=1.0, periodicity=0.5) * mojolearn.RBF(2.0)
K, K_gradient = seasonal(X[:5], eval_gradient=True)  # (5, 5) and (5, 5, seasonal.n_dims)
slower = seasonal.clone_with_theta(seasonal.theta + 0.1)
```

Pass `"fixed"` as a parameter's bounds to keep the optimizer from moving it.

`y` may hold several targets, one per column. They share the kernel and its factorization, so the fit costs little more
than one target's; `predict` returns one column per target, and `normalize_y=True` scales each column by itself:

```python
Y = np.stack([y, np.cos(X.sum(axis=1))], axis=1).astype(np.float32)
two = mojolearn.GaussianProcessRegressor(kernel, normalize_y=True).fit(X, Y)
mean, std = two.predict(X[:5], return_std=True)  # each (5, 2)
```

Before `fit`, `predict` and `sample_y` answer the prior that the kernel describes, for `n_targets` targets. Drawing
from it shows what kind of function a kernel expects.

## Classification

```python
labels = (X[:, 0] + X[:, 1] > 1.0).astype(np.int32)
gpc = mojolearn.GaussianProcessClassifier(mojolearn.RBF(0.5)).fit(X, labels)
proba = gpc.predict_proba(X[:5])
```

`fit` tunes the kernel parameters here too; pass `optimizer=None` to keep them as given. With more than two classes
each class is told from the rest with a kernel of its own, and `kernel_.kernels` lists them.

## Saving a model

```python
gp.save("gp.npz")
loaded = mojolearn.GaussianProcessRegressor.load("gp.npz")
```

## Devices and numeric modes

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `identical` is the
default. On Apple GPUs you can choose `fast` instead, which is tuned for speed and does not promise
identical bits: call `mojolearn.set_numeric_mode()` with `"fast"`. See [Numeric modes](numeric_modes.md).

## See also

- [Choosing an estimator](choosing_an_estimator.md)
- `BayesianRidge`, a linear model with uncertainty: [Linear models](linear.md)
- API reference: [Gaussian processes](../api/gaussian_process.rst)
