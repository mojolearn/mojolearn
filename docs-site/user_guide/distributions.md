# Distribution functions

The tails, quantiles, densities and masses of the common continuous and discrete distributions, with SciPy's names and arguments:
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
| Distribution methods | `stats.<dist>.cdf`, `sf`, `ppf`, `isf`, `pdf`, `logpdf`, `logcdf`, `logsf` for `norm`, `t`, `chi2`, `f`, `beta`, `gamma` |
| Discrete distributions | `stats.<dist>.pmf`, `logpmf`, `cdf`, `sf`, `ppf`, `mean`, `var`, `std`, `stats` for `binom`, `bernoulli`, `poisson`, `geom`, `nbinom`, `hypergeom`, `randint` |
| Summaries and draws | `stats.<dist>.mean`, `var`, `std`, `median`, `support`, `interval`, `stats`, `moment`, `entropy`, `expect`, `rvs` |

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

## Discrete distributions

```python
stats.binom.pmf(2, 5, 0.5)              # 0.3125
stats.poisson.sf(0, 1.0)                # 0.6321205588285577
stats.hypergeom.cdf(1, 4, 2, 2)         # 0.8333333333333334: k, then M, n, N
stats.binom.ppf(0.6, 5, 0.5)            # 3.0, the smallest k whose cdf reaches 0.6
stats.geom.stats(0.75, moments='mvsk')  # (1.333, 0.444, 2.5, 8.25)
stats.nbinom(2, 0.5).pmf([0, 1, 2])     # a frozen distribution: 0.25, 0.25, 0.1875
```

`binom`, `bernoulli`, `poisson`, `geom`, `nbinom`, `hypergeom` and `randint` take SciPy's parameters in SciPy's
order, then `loc=`. The mass is 0 at a value that is no integer or lies outside the support, `logpmf` keeps its
digits where the mass underflows, and `ppf` treats two tails that differ by less than rounding as equal, so
`ppf(cdf(k))` is `k`. An infinite `n` or `mu` answers as in SciPy: NaN on the support for `binom` and `nbinom`, the
limit for `poisson`.

## Summaries, draws and frozen distributions

```python
stats.gamma.stats(4.0, moments='mvsk')  # (4.0, 4.0, 1.0, 1.5)
stats.t.interval(0.95, df=10)           # the central 95 % interval
stats.norm.expect(lb=0.0)               # 0.3989422804014327, the integral of x pdf(x) from 0

d = stats.norm(loc=1.0, scale=2.0)      # a frozen distribution, as scipy.stats.norm(1.0, 2.0)
d.cdf(1.0)                              # 0.5
d.entropy()                             # 2.112085713764618
d.rvs(size=3, random_state=0)           # three draws, the same on every device
```

`rvs` draws from Mojolearn's counter-based stream, so a seed gives the same draws on the CPU and on every GPU; they
are not NumPy's draws for that seed. `random_state` also takes a `RandomStream`, and None is the fixed seed 0, the
same draws at every call (SciPy draws a new seed). `expect` computes the expected value of x itself between `lb` and `ub`; it does not take a function.
