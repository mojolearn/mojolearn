# Special functions

`mojolearn.special` has the special functions of `scipy.special` under SciPy's names, as ufuncs: each takes
arrays of any rank (or numbers), broadcasts them by NumPy's rules and returns the function of every element.
They are the functions Mojolearn's own algorithms use, so `special.gammaln` is the log-gamma of the count
likelihoods and the Dirichlet bounds, and `special.ndtri` the normal quantile of the rank normalizations.

| Use | Names |
|---|---|
| Error function and the normal distribution | `erf`, `erfc`, `ndtr`, `ndtri` |
| Gamma family | `gammaln`, `digamma` (also `psi`), `polygamma` |
| Zeta functions | `zeta` (Riemann, or Hurwitz with `q`) |
| Logistic and log-sum functions | `expit`, `logit`, `log_expit`, `softplus` |
| Accurate logarithms and exponentials | `log1p`, `expm1`, `xlogy`, `xlog1py` |
| Entropy terms | `entr`, `rel_entr` |
| Bessel | `i0`, `k0`, `k1`, `kv` (any real order), `kve` (`kv` times `exp(z)`) |

```python
import numpy as np
from mojolearn import special

x = np.linspace(-3, 3, 7)
special.erf(x)                                # float64 in, float64 out
special.ndtri([0.025, 0.5, 0.975])            # the normal quantiles
special.gammaln(np.float32([0.5, 1, 10]))     # float32 in, float32 out
special.xlogy(2.0, np.array([1.0, 4.0, 0.5])) # x broadcast against y
special.zeta(2.0)                             # pi^2 / 6, the Riemann zeta
special.zeta(2.0, np.array([0.5, 2.0]))       # the Hurwitz zeta: pi^2 / 2 and pi^2 / 6 - 1
special.polygamma(1, [2.0, 3.0])              # trigamma: pi^2 / 6 - 1, pi^2 / 6 - 5/4

out = np.empty(7)
special.expit(x, out=out)                     # written into out, which is returned
```

These follow the same rules:

| Use | Names |
|---|---|
| Gamma and beta | `gamma`, `loggamma`, `rgamma`, `gammasgn`, `multigammaln`, `beta`, `betaln`, `poch` |
| Counting | `comb`, `perm`, `binom`, `factorial`, `factorial2`, `factorialk` |
| Error functions | `erfinv`, `erfcinv`, `erfcx`, `erfi`, `dawsn`, `wofz`, `voigt_profile`, `fresnel` |
| Divergence and robust losses | `kl_div`, `huber`, `pseudo_huber` |
| Powers, roots, small differences | `cbrt`, `exp2`, `exp10`, `cosm1`, `powm1`, `exprel`, `sinc`, `agm` |
| Angles in degrees | `sindg`, `cosdg`, `tandg`, `cotdg`, `radian` |
| Exponential and trigonometric integrals | `expi`, `exp1`, `expn`, `shichi`, `sici`, `spence` |
| Bessel functions of any real order | `jv` (also `jn`), `yv`, `iv`; scaled `jve`, `yve`, `ive` |
| Bessel functions of a whole order | `j0`, `j1`, `y0`, `y1`, `yn`, `i1`, `kn`; scaled `i0e`, `i1e`, `k0e`, `k1e` |

```python
special.gamma([0.5, 5.0])                     # sqrt(pi) and 4! = 24
special.comb(52, 5)                           # 2598960.0
special.erfcx(30.0)                           # exp(900) erfc(30), about 1 / (30 sqrt(pi))
S, C = special.fresnel(np.linspace(0, 2, 5))  # two arrays, as shichi and sici
special.jv(0.5, [1.0, 2.0])                   # sqrt(2 / (pi z)) sin(z)
special.wofz(1 + 1j)                          # the Faddeeva function, complex64
```

They are computed in float64, and a float32 call rounds that result once. Each function's reference page states its
error bound. Whole-number results of `gamma`, `poch`, `comb`, `perm`, `binom` and the factorials are exact while they
are below 2^53 (`gamma` and `factorial` up to 22!), so `exact=True` is not taken. Arguments are real, except `wofz`'s,
whose result is complex64. The Bessel functions take orders up to 100000 in magnitude; the reference page of `jv` states
which far arguments give NaN.

## Dtypes

The Bessel functions `kv`, `kve`, `k0` and `k1` always return float32. For the others,
a float32 array gives a float32 result and a float64 array a float64 result; an integer array is taken as
float64, as SciPy takes it. The dtypes of one call combine as NumPy 2 combines them: when the array arguments mix
float32 and float64, the float32 ones are widened exactly and the result is float64; a Python number does not widen a
float32 array (`special.xlogy(2.0, np.float32([0.5]))` is float32: the number is cast to float32 first). A NumPy
zero-dimensional array is taken as a number here, where NumPy would let a float64 one widen the result.

For a float32 array, `erf`, `erfc`, `ndtr`, `ndtri`, `gammaln`, `digamma`, `expit`, `log1p` and `softplus` use the
float32 functions Mojolearn's float32 algorithms use: they agree with SciPy to float32 accuracy (a few units in the
last place; `ndtri` to about seven significant digits, `gammaln` and `digamma` to a few millionths absolute below 6).
`zeta` and `polygamma` of float32 arrays use the float32 form of the same summation (the one Mojolearn's float32
gradients of `digamma` use): a few float32 units in the last place for `x > 1`, about 2e-6 relative for the Riemann
zeta below 0. Every other function computes a float32 call in float64 and rounds the result once, as SciPy's float32
loops do.

`zeta` and `polygamma` are computed by Euler-Maclaurin summation with a number of terms fixed by the arguments, so the
cost of an element is bounded for every order: in float64 a few units in the last place for `x > 1`; below 0 the
Riemann zeta goes through the gamma function and its error grows like `|x log|x||` units. `polygamma(n, x)` is
`digamma(x)` at `n = 0` and `(-1)^(n+1) n! zeta(n + 1, x)` otherwise, as in SciPy, so a negative or fractional `n`
gives NaN and `n!` overflows above `n = 170` (34 in float32). `polygamma` takes `n` and `x` only (no `out=`) and
`zeta` takes `x`, `q` and `out=` (no `where` or `casting`), as SciPy's do: neither is a NumPy ufunc there.
`zeta(x, q)` for `q < 0` is defined for a whole-number `x` (NaN otherwise, +inf at `q = 0, -1, ...`). `zeta(inf, q)`
is 0 for every `q > 1`.

`kv`, `kve`, `k0` and `k1` are computed and returned in float32, whatever the input: they are the functions the general
Matern kernel uses. They are within a few float32 units in the last place for small orders, a few more as the order
grows; `kve` stays an ordinary number where `kv` underflows. The argument is real and the order at most 10000 in
magnitude.

The domains and limits are SciPy's: `gammaln` is +inf at its poles, `digamma` is -inf at +0 and NaN at the
negative integers, `ndtri` is -inf at 0 and +inf at 1, `xlogy(0, 0)` is 0, and so on. NaN gives NaN.

`out=` takes an array of the result's dtype and shape. NumPy's ufunc keywords `where` and `casting` are
accepted by name by the ufunc-style functions and refused unless they hold their defaults (`where=True`,
`casting='same_kind'`).

## Devices and reproducibility

The functions run on the CPU and on every GPU (`device=` names where; None is the installed library's device). In `identical` mode Mojolearn returns the same bits on Apple
M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs, for float64 as well as float32 (the float64 functions are
written over the binary64 operations every device rounds the same way, in software on the Apple GPU, which has no
float64). SciPy's results for the same input can differ between platforms in the last bits; Mojolearn's do not.
