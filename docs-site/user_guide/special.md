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
| Bessel | `i0` |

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
| Bessel functions of any real order | `jv` (also `jn`), `yv`, `iv`, `kv`; scaled `jve`, `yve`, `ive`, `kve` |
| Bessel functions of a whole order | `j0`, `j1`, `y0`, `y1`, `yn`, `i1`, `k0`, `k1`, `kn`; scaled `i0e`, `i1e`, `k0e`, `k1e` |
| Derivatives and Hankel functions | `jvp`, `yvp`, `ivp`, `kvp`, `h1vp`, `h2vp`; `hankel1`, `hankel2`, scaled `hankel1e`, `hankel2e` |
| Spherical Bessel functions | `spherical_jn`, `spherical_yn`, `spherical_in`, `spherical_kn` |
| Airy and Struve functions | `airy`, `airye`, `struve`, `modstruve` |
| Kelvin functions | `ber`, `bei`, `ker`, `kei`, `kelvin`; derivatives `berp`, `beip`, `kerp`, `keip` |
| Integrals of Bessel and Struve functions | `itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0`, `itstruve0`, `it2struve0`, `itmodstruve0`, `besselpoly` |
| Other Bessel functions | `lmbda`, `riccati_jn`, `riccati_yn`, `wright_bessel`, `log_wright_bessel`; the integrals `itairy` |
| Fresnel integrals | `fresnel`, modified `modfresnelp`, `modfresnelm` |
| Mathieu functions | `mathieu_a`, `mathieu_b`, `mathieu_cem`, `mathieu_sem`; modified `mathieu_modcem1`, `mathieu_modcem2`, `mathieu_modsem1`, `mathieu_modsem2`; coefficients `mathieu_even_coef`, `mathieu_odd_coef` |
| Spheroidal wave functions | `pro_cv`, `pro_ang1`, `pro_rad1`, `pro_rad2`, `obl_cv`, `obl_ang1`, `obl_rad1`, `obl_rad2`; `pro_cv_seq`, `obl_cv_seq`; with the characteristic value given `pro_ang1_cv`, `pro_rad1_cv`, `pro_rad2_cv`, `obl_ang1_cv`, `obl_rad1_cv`, `obl_rad2_cv` |
| Ellipsoidal harmonics | `ellip_harm`, `ellip_harm_2`, `ellip_normal` |
| Parabolic cylinder functions | `pbdv`, `pbvv`, `pbwa`; in sequence `pbdv_seq`, `pbvv_seq`, `pbdn_seq` |
| Zeros of the Kelvin functions, `erf` and Fresnel integrals | `ber_zeros`, `bei_zeros`, `ker_zeros`, `kei_zeros`, `berp_zeros`, `beip_zeros`, `kerp_zeros`, `keip_zeros`, `kelvin_zeros`; `erf_zeros`, `fresnelc_zeros`, `fresnels_zeros`, `fresnel_zeros` |
| Zeros | `jn_zeros`, `jnp_zeros`, `yn_zeros`, `ynp_zeros`, `jnyn_zeros`, `jnjnp_zeros`, `y0_zeros`, `y1_zeros`, `y1p_zeros`, `ai_zeros`, `bi_zeros` |
| Elliptic integrals and functions | `ellipk`, `ellipkm1`, `ellipkinc`, `ellipe`, `ellipeinc`, `ellipj`; Carlson's `elliprc`, `elliprd`, `elliprf`, `elliprg`, `elliprj` |
| Hypergeometric functions | `hyp0f1`, `hyp1f1`, `hyp2f1`, `hyperu` |
| Orthogonal polynomials | `eval_legendre`, `eval_chebyt`, `eval_chebyu`, `eval_chebyc`, `eval_chebys`, `eval_jacobi`, `eval_gegenbauer`, `eval_laguerre`, `eval_genlaguerre`, `eval_hermite`, `eval_hermitenorm`; shifted `eval_sh_legendre`, `eval_sh_chebyt`, `eval_sh_chebyu`, `eval_sh_jacobi` |
| Polynomials as values | `legendre`, `chebyt`, `chebyu`, `chebyc`, `chebys`, `jacobi`, `gegenbauer`, `laguerre`, `genlaguerre`, `hermite`, `hermitenorm`; shifted `sh_legendre`, `sh_chebyt`, `sh_chebyu`, `sh_jacobi`; `poly1d` |
| Gauss rules | `roots_legendre`, `roots_chebyt`, `roots_chebyu`, `roots_jacobi`, `roots_gegenbauer`, `roots_laguerre`, `roots_genlaguerre`, `roots_hermite`, `roots_hermitenorm`, `roots_chebyc`, `roots_chebys`; shifted `roots_sh_legendre`, `roots_sh_chebyt`, `roots_sh_chebyu`, `roots_sh_jacobi` |
| Legendre functions and spherical harmonics | `lpmv`, `legendre_p`, `assoc_legendre_p`, `sph_legendre_p`, `sph_harm_y`, and every degree and order with `legendre_p_all`, `assoc_legendre_p_all`, `sph_legendre_p_all`, `sph_harm_y_all`; the second kind `lqn`, `lqmn` |
| Noncentral distributions | `chndtr`, `nctdtr`, `ncfdtr`; inverses `chndtrix`, `chndtridf`, `chndtrinc`, `nctdtrit`, `nctdtridf`, `nctdtrinc`, `ncfdtri`, `ncfdtridfn`, `ncfdtridfd`, `ncfdtrinc` |
| Inverses in a parameter | `bdtrik`, `bdtrin`, `btdtria`, `btdtrib`, `chdtriv`, `fdtridfd`, `gdtria`, `gdtrib`, `gdtrix`, `nbdtrik`, `nbdtrin`, `nrdtrimn`, `nrdtrisd`, `pdtrik`, `stdtridf` |
| Other distributions | `log_ndtr`, `ndtri_exp`, `tklmbda` |
| Discrete distributions | `bdtr`, `bdtrc`, `bdtri`, `nbdtr`, `nbdtrc`, `nbdtri`, `pdtr`, `pdtrc`, `pdtri` |
| Kolmogorov, Smirnov, Owen | `kolmogorov`, `kolmogi`, `smirnov`, `smirnovi`, `owens_t` |
| Box-Cox | `boxcox`, `boxcox1p`, `inv_boxcox`, `inv_boxcox1p` |
| Others | `assoc_laguerre`, `diric`, `lambertw`, `wrightomega`, `zetac`, `bernoulli`, `euler`, `stirling2` |

```python
special.ellipk(0.5)                           # 1.8540746773013719
special.hyp2f1(1, 1, 2, 0.5)                  # 2 log(2)
x, w = special.roots_hermite(20)              # nodes and weights of a Gauss rule
special.legendre_p(3, 0.5, diff_n=1)          # P_3 and its derivative along the first axis
special.sph_harm_y(2, 1, 0.3, 1.2)            # complex128
special.lambertw(1.0)                         # 0.5671432904097838+0j
special.gamma([0.5, 5.0])                     # sqrt(pi) and 4! = 24
special.comb(52, 5)                           # 2598960.0
special.comb(62, 31, exact=True)              # 465428353255261088, an int64
special.erfcx(30.0)                           # exp(900) erfc(30), about 1 / (30 sqrt(pi))
S, C = special.fresnel(np.linspace(0, 2, 5))  # two arrays, as shichi and sici
special.jv(0.5, [1.0, 2.0])                   # sqrt(2 / (pi z)) sin(z)
special.wofz(1 + 1j)                          # the Faddeeva function
```

They are computed in float64, and a float32 call rounds that result once. Each function's reference page states its
error bound. Whole-number results of `gamma`, `poch`, `comb`, `perm`, `binom` and the factorials are exact while they
are below 2^53 (`gamma` and `factorial` up to 22!). `exact=True` of `comb`, `perm` and the factorials counts in whole
numbers and returns int64; a count above 2^63 - 1 is refused, where SciPy's Python integers have no bound. Arguments
are real, and complex where SciPy takes a complex one: the gamma and error functions, the integrals, the Bessel, Hankel
and Airy functions, the hypergeometric functions, the orthogonal polynomials and the Legendre functions among them. A
complex64 array gives a complex64 result, another complex argument complex128. On a branch cut the sign of a zero
imaginary part names the side: `loggamma(-0.5 + 0j)` and `loggamma(complex(-0.5, -0.0))` are conjugate. (The Bessel
functions take the upper side of the negative axis for both, as SciPy's do.) The reference page of each function lists
the dtypes it takes. The Bessel functions take any order and any argument, however large; the reference page of `jv`
states the one range of orders (above 2^31) without an answer.

## Polynomials as values

`legendre(n)`, `jacobi(n, alpha, beta)` and the others answer the polynomial itself, as SciPy's do: called with points it
gives the values that `eval_legendre` or `eval_jacobi` gives, right at any degree, and it holds `coef` (the highest power
first), the nodes and weights of its Gauss rule, the `limits` of its interval, its norm `normcoef` and its weight function
`weight_func(x)`. `monic=True` divides it by its leading coefficient. `poly1d` makes a polynomial from any coefficients, or
from its zeros with `r=True`. Both take `+`, `-`, `*`, `/` by a number and `**` (the method `power`), and have `deriv`,
`integ`, `polydiv`, `order` and `r`, the zeros, as NumPy's `poly1d` has them. `coefficient(k)` is the coefficient of `x**k`,
`compose(q)` the polynomial `p(q(x))`, and `equal(q)` says whether two are the same polynomial: `p[k]`, `p(q)` and `p == q`,
as `p / q` is `polydiv(q)`, the quotient and the remainder.

```python
p = special.legendre(3)
p(0.5)                                        # -0.4375
p.coef                                        # [2.5, 0, -1.5, 0]
p.weights[:, 1]                               # the weights of the Gauss rule on p.nodes
p.deriv().r                                   # where p turns
q = special.poly1d([1, 0, -1])                # x^2 - 1
(q * q - 1).r                                 # the zeros of (x^2 - 1)^2 - 1
special.poly1d([1, 2], r=True).coef           # [1, -3, 2]
special.poly1d([1, 2, 3]).compose([2, 1]).coef  # [4, 8, 6]: (2x + 1)^2 + 2(2x + 1) + 3
q[2]                                          # 1, the coefficient of x^2
```

The result of an operation is a polynomial of its coefficients alone: it has no weights, and its values are Horner's. One
thing differs from NumPy: a leading coefficient that a sum makes 0 stays in `coef` (`order` and `equal` do not count it, and
`poly1d(p.coef)` drops it).

In a session the values, the arithmetic, `polydiv`, `compose` and the roots have gradients in the coefficients. The roots'
gradient is refused where two roots meet, since such a root has no derivative. `special.poly1d_multiply` and
`special.poly1d_polydiv` take many polynomials at once in a session, one a row.

`eval_jacobi`, `eval_sh_jacobi`, `eval_gegenbauer` and `eval_genlaguerre` take `derivative='alpha'` (`'beta'`, `'p'`, `'q'`)
for the derivative in that parameter at a whole degree. In a session their gradients reach the parameters as well as `x`.

## Dtypes

A float32 array gives a float32 result and a float64 array a float64 result; an integer array is taken as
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

The domains and limits are SciPy's: `gammaln` is +inf at its poles, `digamma` is -inf at +0 and NaN at the
negative integers, `ndtri` is -inf at 0 and +inf at 1, `xlogy(0, 0)` is 0, and so on. NaN gives NaN.

`out=` takes an array of the result's dtype and shape, and a tuple of them for a function of several results.
`where=` is NumPy's mask: a boolean array, broadcast with the arguments. Where it is False, `out` keeps what it
held and a new result is 0. The result's dtype follows the arguments, so `casting` is only `'same_kind'`.

## Devices and reproducibility

The functions run on the CPU and on every GPU (`device=` names where; None is the installed library's device). In `identical` mode Mojolearn returns the same bits on Apple
M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs, for float64 as well as float32 (the float64 functions are
written over the binary64 operations every device rounds the same way, in software on the Apple GPU, which has no
float64). SciPy's results for the same input can differ between platforms in the last bits; Mojolearn's do not.
