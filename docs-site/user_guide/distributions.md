# Distribution functions

The tails, quantiles, densities and masses of the common continuous and discrete distributions, with SciPy's names and arguments:
the `scipy.special` functions in `mojolearn.special`, and the `scipy.stats` distribution methods in
`mojolearn.stats.norm`, `stats.t`, `stats.weibull_min` and the other distributions below. Both forms run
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
| Distribution methods | `stats.<dist>.cdf`, `sf`, `ppf`, `isf`, `pdf`, `logpdf`, `logcdf`, `logsf` of every continuous distribution |
| Discrete distributions | `stats.<dist>.pmf`, `logpmf`, `cdf`, `sf`, `ppf`, `mean`, `var`, `std`, `stats` for `binom`, `bernoulli`, `poisson`, `geom`, `nbinom`, `hypergeom`, `randint` |
| Summaries and draws | `stats.<dist>.mean`, `var`, `std`, `median`, `support`, `interval`, `stats`, `moment`, `entropy`, `expect`, `rvs` of every continuous distribution |
| Fitting | `stats.<dist>.fit` of 29 continuous distributions (listed under Fitting below); `stats.<dist>.nnlf` of every one |

The continuous distributions, with their shape parameters in order (every one also takes `loc` and `scale`):

| Shapes | Distributions |
|---|---|
| none | `norm`, `expon`, `uniform`, `cauchy`, `logistic`, `laplace`, `gumbel_r`, `gumbel_l`, `rayleigh`, `halfnorm`, `halfcauchy`, `maxwell` |
| one | `t` (df), `chi2` (df), `gamma` (a), `lognorm` (s), `weibull_min` (c), `weibull_max` (c), `genextreme` (c), `pareto` (b), `genpareto` (c), `invgamma` (a), `invgauss` (mu), `triang` (c), `powerlaw` (a), `loggamma` (c), `fisk` (c), `chi` (df), `exponpow` (b), `gompertz` (c), `loglaplace` (c), `vonmises` (kappa), `skewnorm` (a) |
| two | `f` (dfn, dfd), `beta` (a, b), `truncnorm` (a, b), `exponweib` (a, c), `nct` (df, nc), `ncx2` (df, nc), `johnsonsu` (a, b), `johnsonsb` (a, b) |
| three | `ncf` (dfn, dfd, nc) |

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
stats.weibull_min.sf(6.0, 2.0)          # 2.3195228302435696e-16, exp(-36)
stats.lognorm.isf(0.5, 1.0, scale=3.0)  # 3.0, the median
```

Each method takes the quantiles (or probabilities for `ppf` and `isf`), the shape parameters in SciPy's
order, and `loc=` and `scale=`, all broadcast together; the result is float64. `sf` and `isf` work on the
upper tail directly, so small tail probabilities keep their digits.

Besides the common laws, `stats` has `alpha`, `anglit`, `arcsine`, `argus`, `betaprime`, `bradford`, `burr`, `burr12`,
`cosine`, `crystalball`, `dgamma`, `dweibull`, `erlang`, `exponnorm`, `fatiguelife`, `foldcauchy`, `foldnorm`,
`genexpon`, `gengamma`, `genhalflogistic`, `genlogistic`, `gennorm`, `gibrat`, `halfgennorm`, `halflogistic`,
`hypsecant`, `invweibull`, `jf_skew_t`, `kappa3`, `kappa4`, `kstwobign`, `laplace_asymmetric`, `levy`, `levy_l`,
`loguniform`, `lomax`, `mielke`, `moyal`, `nakagami`, `pearson3`, `powerlognorm`, `powernorm`, `rdist`,
`recipinvgauss`, `rel_breitwigner`, `rice`, `semicircular`, `skewcauchy`, `trapezoid`, `truncexpon`, `truncpareto`,
`truncweibull_min`, `tukeylambda`, `vonmises_line`, `wald` and `wrapcauchy`, each with every method below and as `cdf=`
of `ks_1samp`, `kstest` and `cramervonmises`:

```python
stats.rice.cdf(2.0, 0.0)                # 0.8646647167633873, 1 - exp(-2)
stats.truncpareto.ppf(0.5, 1.0, 2.0)    # 1.3333333333333333
stats.moyal.mean()                      # 1.2703628454614782
```

`irwinhall`, `ksone`, `kstwo`, `landau`, `norminvgauss`, `geninvgauss`, `genhyperbolic`, `gausshyper`,
`dpareto_lognorm`, `studentized_range` and `levy_stable`, whose distribution functions are integrals or finite sums,
have the same methods. `levy_stable` takes Nolan's parameterization as a keyword of each method, `'S1'` (the default,
as SciPy's) or `'S0'`:

```python
stats.studentized_range.sf(3.5, 3.0, 10.0)             # Tukey's test, three groups, ten degrees of freedom
stats.levy_stable.cdf(1.0, 1.0, 0.0)                   # 0.75, the Cauchy law
stats.levy_stable.mean(1.5, 1.0, parameterization="S0")  # 1.0
stats.levy_stable.fit([2.0], f0=1.0, f1=0.0, floc=0.0, scale=1.0)  # (1.0, 0.0, 0.0, 2.0) to three places
```

## Discrete distributions

```python
stats.binom.pmf(2, 5, 0.5)              # 0.3125
stats.poisson.sf(0, 1.0)                # 0.6321205588285577
stats.hypergeom.cdf(1, 4, 2, 2)         # 0.8333333333333334: k, then M, n, N
stats.binom.ppf(0.6, 5, 0.5)            # 3.0, the smallest k whose cdf reaches 0.6
stats.geom.stats(0.75, moments='mvsk')  # (1.333, 0.444, 2.5, 8.25)
stats.nbinom(2, 0.5).pmf([0, 1, 2])     # a frozen distribution: 0.25, 0.25, 0.1875
```

`binom`, `bernoulli`, `poisson`, `geom`, `nbinom`, `hypergeom`, `randint`, `betabinom`, `betanbinom`, `boltzmann`,
`dlaplace`, `logser`, `nhypergeom`, `planck`, `skellam`, `yulesimon`, `zipf` and `zipfian` take SciPy's parameters in
SciPy's order, then `loc=`. The mass is 0 at a value that is no integer or lies outside the support, `logpmf` keeps its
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
same draws at every call (SciPy draws a new seed). `expect` computes the expected value of x itself between `lb` and `ub`, of its
square with `func='square'` or of its logarithm with `func='log'`; `conditional=True` divides by the probability of the interval.
A mean, variance or moment that diverges is `inf`, and one that has no value, as every moment of `cauchy`, is NaN.

## Distributions as objects

```python
X = stats.Normal(mu=1, sigma=2)
X.cdf(1.0)                                          # 0.5
Y = stats.truncate(2 * X + 1, 0, 10)                # moved, scaled, cut to an interval
Y.mean(), Y.sample(5, rng=0)
stats.make_distribution(stats.gamma)(a=2.0).variance()  # 2.0
stats.make_distribution(stats.gamma(2.0, loc=1.0)).mean()  # 3.0: a frozen one, its shift and scale too
stats.make_distribution("gamma", 2.0).variance()    # 2.0: by its name and shapes
```

`rv_histogram(numpy.histogram(data))` is the distribution of a histogram and `rv_discrete(values=(xk, pk))` that of finitely
many values. A density of your own is a program saved with `mojolearn.ops`, never a Python method that is called back:

```python
law = stats.rv_continuous(density=optimize.UserObjective(program="density.prog"), a=0)
law.cdf(1.0), law.ppf(0.5), law.mean()
```

`Covariance.from_diagonal`, `from_precision`, `from_cholesky` and `from_eigendecomposition` give `multivariate_normal` its
covariance by a factor you already have.

## Fitting

```python
stats.norm.fit([1.0, 2.0, 3.0, 6.0])               # (3.0, 1.8708286933869707): loc, scale
stats.gamma.fit([1.0, 2.0, 3.0], f0=2.0, floc=0)   # (2.0, 0.0, 1.0): a, loc, scale
stats.weibull_min.fit([1.0, 4.0], floc=0)          # c 1.7308, loc 0, scale 2.8180
```

`fit` returns the maximum-likelihood estimates, the shape parameters first, then `loc` and `scale`. `floc`, `fscale`
and, for a distribution with shapes, `f0`, `f1` and `f2` hold a parameter at a value.

Every continuous distribution can be fitted. Where the estimate has a formula or is the root of one equation, that is
used; the rest are searched for as SciPy does it, by Nelder and Mead's method on the negative log likelihood from SciPy's
starting estimate, which ends at a local maximum near that start. A guess of your own for a shape (by position), `loc=` or
`scale=` moves the start. With the location free, the likelihood of a distribution that begins at `loc` often has no
maximum: hold it with `floc` when you know it. `method='MM'` matches as many raw moments as there are free parameters
instead, and is refused for a distribution without them, such as `cauchy` or `levy`.

A sample some of whose values are only known to lie above, below or between bounds is a `CensoredData`, which every
`fit` takes:

```python
data = stats.CensoredData([1.0, 3.0], right=[4.0])  # 1 and 3, and one value above 4
stats.expon.fit(data, floc=0)                       # (0.0, 4.0) to three places
```

`nnlf(theta, x)` is the negative log likelihood of a sample, `theta` the shape parameters, `loc` and `scale`, for every
continuous distribution:

```python
stats.norm.nnlf([0.0, 1.0], [0.0])                 # 0.9189385332046727
```
