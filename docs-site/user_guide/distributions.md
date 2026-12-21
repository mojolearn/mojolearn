# Distribution functions

The tails, quantiles and densities of the common continuous distributions, with SciPy's names and arguments:
the `scipy.special` functions in `mojolearn.special`, and the `scipy.stats` distribution methods in
`mojolearn.stats.norm`, `stats.t`, `stats.chi2`, `stats.f`, `stats.beta` and `stats.gamma`. Both forms run
the same code as the p-values of the statistical tests, so a test's p-value and the tail you compute from
its statistic agree to the last bit. In `identical` mode every function returns the same bits on the CPU and
on every GPU (`device=`).

| Use | Functions |
|---|---|
| Incomplete beta and its inverses | `special.betainc`, `betaincc`, `betaincinv`, `betainccinv` |
| Incomplete gamma and its inverses | `special.gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv` |
| Student t | `special.stdtr`, `stdtrit` |
| Chi-square | `special.chdtr`, `chdtrc`, `chdtri` |
| F | `special.fdtr`, `fdtrc`, `fdtri` |
| Gamma distribution | `special.gdtr`, `gdtrc` |
| Log of the normal CDF | `special.log_ndtr` |
| Distribution methods | `stats.<dist>.cdf`, `sf`, `ppf`, `isf`, `pdf`, `logpdf` for `norm`, `t`, `chi2`, `f`, `beta`, `gamma` |

## Special functions

```python
import numpy as np
from mojolearn import special

special.stdtr(3, 1)                     # 0.8044988905221148
special.betaincc(0.5, 8, [0.9, 0.99])   # the complement, without 1 - betainc's cancellation
special.chdtrc(4, 9.49)                 # the p-value of a chi-square statistic

dfs = np.array([[1.0], [2.0], [3.0]])
t = np.array([2.0, 4.0, 6.0, 8.0])
special.stdtr(dfs, t)                   # broadcast: a (3, 4) array
```

The arguments broadcast as NumPy ufunc arguments do, and `out=` writes into an array you give. Float32
inputs give a float32 result (computed in float64 and rounded once), as SciPy's float32 loops do; any other
input gives float64. A Python number does not widen a float32 array, as in NumPy 2 (`special.stdtr(10, t32)` is
float32, the 10 cast to float32 first); a NumPy zero-dimensional array is taken as a number here. A value outside a
function's domain gives NaN for that element.

Large shape parameters keep their accuracy: the incomplete gamma (and with it the chi-square and gamma tails)
switches to Temme's uniform asymptotic expansion near its mean for shapes above 20, as SciPy does, so
`special.gammaincc(1e10, 1e10)` is 0.49999867019239866; the incomplete beta's continued fraction runs as long as
its shapes need (up to shapes of 1e16 near the mean, past which the element is NaN, as SciPy answers when its
series does not converge).

## Distribution methods

```python
from mojolearn import stats

stats.norm.ppf(0.975)                   # 1.959963984540054
stats.t.isf(0.025, df=10)               # the two-sided 5 % critical value
stats.chi2.sf(3.84, df=1)
stats.gamma.cdf([1.0, 2.0], 2.0, scale=0.5)
stats.beta.logpdf(0.3, 2.0, 5.0)
```

Each method takes the quantiles (or probabilities for `ppf` and `isf`), the shape parameters in SciPy's
order, and `loc=` and `scale=`, all broadcast together; the result is float64. `sf` and `isf` work on the
upper tail directly, so small tail probabilities keep their digits.
