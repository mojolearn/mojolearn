# Special functions

`mojolearn.special` has the special functions of `scipy.special` under SciPy's names, as ufuncs: each takes
arrays of any rank (or numbers), broadcasts them by NumPy's rules and returns the function of every element.
They are the functions Mojolearn's own algorithms use, so `special.gammaln` is the log-gamma of the count
likelihoods and the Dirichlet bounds, and `special.betainc` the incomplete beta of the t and F tests.

| Use | Names |
|---|---|
| Error function and the normal distribution | `erf`, `erfc`, `ndtr`, `ndtri` |
| Gamma family | `gammaln`, `digamma` (also `psi`), `gammainc`, `gammaincc` |
| Incomplete beta | `betainc`, `betaincinv` |
| Logistic and log-sum functions | `expit`, `logit`, `log_expit`, `softplus` |
| Accurate logarithms and exponentials | `log1p`, `expm1`, `xlogy`, `xlog1py` |
| Entropy terms | `entr`, `rel_entr` |
| Bessel and trigonometric | `i0`, `sinpi`, `cospi` |

```python
import numpy as np
from mojolearn import special

x = np.linspace(-3, 3, 7)
special.erf(x)                                # float64 in, float64 out
special.ndtri([0.025, 0.5, 0.975])            # the normal quantiles
special.gammaln(np.float32([0.5, 1, 10]))     # float32 in, float32 out
special.betainc(2.0, 3.0, np.linspace(0, 1, 5))   # a and b broadcast against x

out = np.empty(7)
special.expit(x, out=out)                     # written into out, which is returned
```

## Dtypes

A float32 array gives a float32 result and a float64 array a float64 result; an integer array is taken as
float64, as SciPy takes it. When the arguments of one call mix float32 and float64, the float32 ones are
widened exactly and the result is float64.

For a float32 array, `erf`, `erfc`, `ndtr`, `ndtri`, `gammaln`, `digamma`, `betainc`, `expit`, `log1p` and `softplus`
use the float32 functions Mojolearn's float32 algorithms use: they agree with SciPy to float32 accuracy (a few
units in the last place; `ndtri` to about seven significant digits, `gammaln` and `digamma` to about 2e-6
absolute below 6, `betainc` to about 1e-6). Every other function computes a float32 call in float64 and rounds the result once, as
SciPy's float32 loops do.

The domains and limits are SciPy's: `gammaln` is +inf at its poles, `digamma` is -inf at +0 and NaN at the
negative integers, `ndtri` is -inf at 0 and +inf at 1, `xlogy(0, 0)` is 0, and so on. NaN gives NaN.

`out=` takes an array of the result's dtype and shape. NumPy's ufunc keywords `where` and `casting` are
accepted by name and refused unless they hold their defaults (`where=True`, `casting='same_kind'`).

`sinpi(x)` and `cospi(x)` are sin(pi x) and cos(pi x) with the argument reduced exactly (IEEE 754's sinPi and
cosPi; SciPy has no ufunc of these names): they are exactly 0 and +-1 at the integers and half-integers.

## Devices and reproducibility

The functions run on the CPU and on every GPU. In `identical` mode Mojolearn returns the same bits on Apple,
NVIDIA and AMD GPUs and on the CPU, for float64 as well as float32 (the float64 functions are written over the
binary64 operations every device rounds the same way, in software on the Apple GPU, which has no float64).
SciPy's results for the same input can differ between platforms in the last bits; Mojolearn's do not.
