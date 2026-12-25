# SPDX-License-Identifier: Apache-2.0
"""THE FORMS OF THE FUNCTION ROWS for tools/oracle/fill_accuracy_grid.py (lane w832): scipy.special, and the rows of
scipy.interpolate and scipy.signal, each as its definition in mpmath or in exact rationals (the request file's
"mpmath_forms"), and beside it the SciPy call a row of the interpolate / signal grid stands for.

  EACH[function]   one point's value(s) from mp numbers made exactly from the binary64 arguments; the tool works it at
                   rising precision (agrid_core.stable) unless the name is in ONCE (integrals, sums, roots: worked
                   once at each of the two precisions)
  WHOLE[function]  a row whose answer is not pointwise: (arrays, settings) -> {output: nested lists}; arrays arrive
                   as exact rationals
  SCIPY[function]  the SciPy call of a row whose name is this library's and not SciPy's own

A function of the grid that is in none of them is reported by the tool, not answered. Nothing here is run by a lane."""
from fractions import Fraction

from mpmath import mp, mpf, mpc

from agrid_core import NotReached, Piece, auto_quad, solve_up, stable
from agrid_laws import Frozen, I, LEVEL, P, Phi, Q, _held, _kbig, _ks1, erfc as erfc_wide, erfc_far, om

EACH, WHOLE, SCIPY, ONCE = {}, {}, {}, set()
exp, log, sqrt, expm1, log1p = mp.exp, mp.log, mp.sqrt, mp.expm1, mp.log1p


def each(name, once=False):
    def put(fn):
        EACH[name] = fn
        if once:
            ONCE.add(name)
        return fn
    return put


def _root(g, piece=None, tol=None):
    """The root of a monotone g(x) over a piece (the half line from 0 where none is given), either direction."""
    piece = piece or Piece(0, mp.inf)
    f = lambda u: g(piece.at(u)[0])  # noqa: E731
    low, high = mpf(0), mpf(1)
    while f(low) == f(high) and high < 1024:  # both past the mass (a beta of shapes 0.5, 1e6 is 1 at x = 1/2): farther out
        low, high = 2 * low - 1, 2 * high
    rising = f(high) > f(low)
    u = solve_up(f if rising else (lambda u: -f(u)), tol_digits=tol or 26)
    return piece.at(u)[0]


def _ln(v):
    return -mp.inf if v <= 0 else log(v)


def _inv_tail(lower, upper, y, piece=None):
    """x with lower(x) = y, judged on the logarithm of the tail on y's side (upper(x) = 1 - lower(x))."""
    if 2 * y <= 1:
        return _root(lambda x: _ln(lower(x)) - log(y), piece)
    return _root(lambda x: _ln(upper(x)) - log1p(-y), piece)


# ---- incomplete gamma and beta, the laws' tails and their inverses ---------------------------------------------------
EACH["special.gammainc"] = lambda a, x: P(a, x)
EACH["special.gammaincc"] = lambda a, x: Q(a, x)
EACH["special.betainc"] = lambda a, b, x: I(a, b, x)
EACH["special.betaincc"] = lambda a, b, x: I(b, a, 1 - x)
each("special.gammaincinv", True)(lambda a, y: _inv_tail(lambda x: P(a, x), lambda x: Q(a, x), y))
each("special.gammainccinv", True)(lambda a, y: _inv_tail(lambda x: Q(a, x), lambda x: P(a, x), y))
_UNIT = lambda: Piece(0, 1)  # noqa: E731
each("special.betaincinv", True)(
    lambda a, b, y: _inv_tail(lambda x: I(a, b, x), lambda x: I(b, a, 1 - x), y, _UNIT()))
each("special.betainccinv", True)(
    lambda a, b, y: _inv_tail(lambda x: I(b, a, 1 - x), lambda x: I(a, b, x), y, _UNIT()))
EACH["special.stdtr"] = lambda df, t: Frozen("t", {}).law.cdf(t, df=df)
each("special.stdtrit", True)(lambda df, p: _law("t", df=df).quantile(p))
each("special.fdtri", True)(lambda dfn, dfd, p: _law("f", dfn=dfn, dfd=dfd).quantile(p))
each("special.chdtri", True)(lambda v, p: _law("chi2", df=v).quantile(p, upper=True))
each("special.ndtri", True)(lambda y: _law("norm").quantile(y))
each("special.kolmogi", True)(lambda p: _law("kstwobign").quantile(p, upper=True))
EACH["special.kolmogorov"] = lambda y: _kbig(y, 2)
each("special.smirnov", True)(lambda n, d: _ks1(d, n, False))
EACH["special.bdtrc"] = lambda k, n, p: I(mp.floor(k) + 1, n - mp.floor(k), p)
each("special.pdtri", True)(lambda k, y: _inv_tail(lambda m: Q(mp.floor(k) + 1, m), lambda m: P(mp.floor(k) + 1, m), y))
each("special.stdtridf", True)(lambda p, t: _root(lambda df: _ln(Frozen("t", {}).law.cdf(t, df=df)) - log(p)))
each("special.chndtr", True)(lambda x, df, nc: _law("ncx2", df=df, nc=nc).tail("cdf", x))
each("special.ncfdtr", True)(lambda dfn, dfd, nc, f: _law("ncf", dfn=dfn, dfd=dfd, nc=nc).tail("cdf", f))
each("special.nctdtr", True)(lambda df, nc, t: _law("nct", df=df, nc=nc).tail("cdf", t))


def _law(name, **shapes):
    frozen = Frozen(name, {})
    frozen.shapes = shapes
    frozen.lo, frozen.hi = (mpf(v) for v in frozen.law.support(**shapes))
    return frozen


# ---- the error function's family -------------------------------------------------------------------------------------
EACH["special.erf"] = lambda z: mp.erf(z)  # by SciPy's name of the argument, the grid's (lane w869)
EACH["special.erfc"] = lambda x: erfc_wide(x)
EACH["special.erfi"] = lambda z: mp.erfi(z)
# past 2^500 the asymptotic series (agrid_laws.erfc_far: its error is below the first term left out, 2^-1000 there)
EACH["special.erfcx"] = lambda x: erfc_far(x, scaled=True) if (x > 0 and mp.mag(x) > 500) else exp(x * x) * mp.erfc(x)
EACH["special.dawsn"] = lambda x: sqrt(mp.pi) / 2 * exp(-x * x) * mp.erfi(x)
EACH["special.log_ndtr"] = lambda x: log1p(-Phi(-x)) if x > 0 else log(Phi(x))
@each("special.ndtri_exp", True)
def _ndtri_exp(y):
    if y > -10 ** 4:
        return _root(lambda x: (log1p(-Phi(-x)) if x > 0 else log(Phi(x))) - y, Piece(-mp.inf, mp.inf))
    # far below (lane w869: Phi's own limit at an argument past 2^BIG_MAG is 0, whose logarithm no root meets: the row of
    # y = -1e300 was answered +inf): log Phi(-t) = -t^2 / 2 - log t - log(2 pi) / 2 + log(1 - 1 / t^2 + 3 / t^4 - ..), t
    # by its own fixed point, whose factor is 1 / t^2 a step
    t = sqrt(-2 * y)
    for _ in range(60):
        series, term = mpf(1), mpf(1)
        for k in range(1, 40):
            term *= -(2 * k - 1) / (t * t)
            series += term
        t = sqrt(2 * (-y - log(t) - log(2 * mp.pi) / 2 + log(series)))
    return -t


@each("special.erfinv", True)
def _erfinv(y):
    if y < 0:
        return -_erfinv(-y)
    return _inv_tail(mp.erf, mp.erfc, y) if y else mpf(0)


@each("special.erfcinv", True)
def _erfcinv(y):
    if y > 1:
        return -_erfcinv(2 - y)
    return _inv_tail(mp.erfc, mp.erf, y) if y != 1 else mpf(0)


@each("special.voigt_profile")
def _voigt(x, sigma, gamma):
    z = mpc(x, gamma) / (sigma * sqrt(2))
    return mp.re(exp(-z * z) * mp.erfc(-1j * z)) / (sigma * sqrt(2 * mp.pi))


EACH["special.fresnel"] = lambda z: (mp.fresnels(z), mp.fresnelc(z))

# ---- gamma, zeta, exponential integrals ------------------------------------------------------------------------------
EACH["special.gamma"] = lambda z: mp.gamma(z)
EACH["special.gammaln"] = lambda x: mp.loggamma(x) if x > 0 else log(abs(mp.gamma(x)))
EACH["special.rgamma"] = lambda z: mp.rgamma(z)
EACH["special.digamma"] = lambda z: mp.digamma(z)
EACH["special.polygamma"] = lambda n, x: mp.polygamma(int(n), x)
EACH["special.zeta"] = lambda x, q=None: mp.zeta(x) if q is None else mp.zeta(x, q)
EACH["special.zetac"] = lambda x: mp.zeta(x) - 1
EACH["special.beta"] = lambda a, b: mp.beta(a, b)
_lg = lambda x: mp.loggamma(x) if x > 0 else log(abs(mp.gamma(x)))  # noqa: E731
EACH["special.betaln"] = lambda a, b: _lg(a) + _lg(b) - _lg(a + b)
EACH["special.poch"] = lambda z, m: mp.rf(z, m)
EACH["special.binom"] = lambda x, y: mp.binomial(x, y)
EACH["special.expi"] = lambda x: mp.ei(x)
EACH["special.expn"] = lambda n, x: mp.expint(int(n), x)
EACH["special.sici"] = lambda x: (mp.si(x), mp.ci(x))
EACH["special.shichi"] = lambda x: (mp.shi(x), mp.chi(x))
EACH["special.spence"] = lambda z: mp.re(mp.polylog(2, 1 - z))
each("special.owens_t", True)(lambda h, a: auto_quad(
    lambda x: exp(-h * h * (1 + x * x) / 2) / (1 + x * x), 0, mp.inf, stop=a, split=LEVEL["split"]) / (2 * mp.pi))
EACH["special.boxcox"] = lambda x, lmbda: log(x) if lmbda == 0 else expm1(lmbda * log(x)) / lmbda
EACH["special.inv_boxcox"] = lambda y, lmbda: exp(y) if lmbda == 0 else exp(log1p(lmbda * y) / lmbda)
each("special.wrightomega", True)(lambda z: exp(solve_up(lambda u: exp(u) + u - z, tol_digits=30)))
EACH["special.powm1"] = lambda x, y: expm1(y * log(x))
EACH["special.cosm1"] = lambda x: -2 * mp.sin(x / 2) ** 2
EACH["special.exprel"] = lambda x: expm1(x) / x if x else mpf(1)

# ---- hypergeometric and Bessel ----------------------------------------------------------------------------------------
EACH["special.hyp0f1"] = lambda v, z: mp.hyp0f1(v, z)
EACH["special.hyp1f1"] = lambda a, b, x: mp.hyp1f1(a, b, x)
EACH["special.hyp2f1"] = lambda a, b, c, z: mp.hyp2f1(a, b, c, z)
EACH["special.hyperu"] = lambda a, b, x: mp.hyperu(a, b, x)


@each("special.wright_bessel")
def _wright_bessel(a, b, x):
    total, k, power = mpf(0), 0, mpf(1)
    floor_ = mpf(10) ** -(mp.dps + 10)
    while True:
        term = power * mp.rgamma(a * k + b) / mp.factorial(k)
        total += term
        if k > 3 and abs(term) <= floor_ * abs(total):
            return total
        k += 1
        power *= x
        if k > 200000:
            raise NotReached("wright_bessel: the series did not end")


EACH["special.jv"] = lambda v, z: mp.besselj(v, z)
EACH["special.yv"] = lambda v, z: mp.bessely(v, z)
EACH["special.iv"] = lambda v, z: mp.besseli(v, z)
EACH["special.kv"] = lambda v, z: mp.besselk(v, z)


def _ive_sum(v, z):
    """I_v(z) e^-z, z > 0 and v >= 0, by its series sum_k (z/2)^(2k+v) / (k! Gamma(k+v+1)), terms of one sign: the
    largest term (at k (k + v) = z^2 / 4) in logarithms, the others by their ratio out from it both ways until a
    term is below 2^-(prec + 8) of the sum (the ratio falls from there on: what is left out is below that term
    times a geometric sum). Where mpmath's own sum gives up (v = z = 1e6: 2e5 terms before the largest)."""
    if not (z > 0 and v >= 0):
        raise NotReached("ive: the sum is written for a positive argument and an order from 0 on")
    q = z * z / 4
    k0 = int(mp.floor((sqrt(v * v + 4 * q) - v) / 2))
    top = (2 * k0 + v) * log(z / 2) - mp.loggamma(k0 + 1) - mp.loggamma(k0 + v + 1) - z
    floor_ = mpf(2) ** -(mp.prec + 8)
    total = term = mpf(1)
    for k in range(k0 + 1, k0 + 4_000_001):
        term = term * q / (k * (k + v))
        total += term
        if term <= floor_ * total:
            break
    else:
        raise NotReached("ive: more than 4e6 terms count")
    term = mpf(1)
    for k in range(k0, max(0, k0 - 4_000_000), -1):
        term = term * (k * (k + v)) / q
        total += term
        if term <= floor_ * total:
            break
    else:
        if k0 > 4_000_000:
            raise NotReached("ive: more than 4e6 terms count")
    return exp(top) * total


def _kve_integral(v, z):
    """K_v(z) e^z = int_0^inf exp(-z (cosh t - 1)) cosh(v t) dt, z > 0: an integral of one sign with one peak (at
    sinh t = v / z), cosh t - 1 as 2 sinh^2(t / 2). Where mpmath's forms give up or are not tried (an order past
    1e4: its limit of two series at a whole order ran half a minute before it failed)."""
    if not z > 0:
        raise NotReached("kve: the integral is written for a positive argument")
    v = abs(v)

    def h(t):
        if mp.mag(t) > 20:  # cosh t is past e^(2^19): nothing of the integrand is left for a float64 z
            return mpf(0)
        size = v * t - 2 * z * mp.sinh(t / 2) ** 2
        if size < -mpf(2) ** 3000:
            return mpf(0)
        return exp(size) * (1 + exp(-2 * v * t)) / 2

    return auto_quad(h, 0, mp.inf, hints=[mp.asinh(v / z)] if v else [], split=LEVEL["split"])


EACH["special.ive"] = lambda v, z: _held(lambda: mp.besseli(v, z) * exp(-abs(z)), lambda: _ive_sum(v, z))
EACH["special.kve"] = lambda v, z: _kve_integral(v, z) if abs(v) > 10 ** 4 else _held(
    lambda: mp.besselk(v, z) * exp(z), lambda: _kve_integral(v, z))
EACH["special.airy"] = lambda z: (mp.airyai(z), mp.airyai(z, derivative=1), mp.airybi(z), mp.airybi(z, derivative=1))


@each("special.airye")
def _airye(z):
    zeta = mpf(2) / 3 * mp.power(z, mpf(3) / 2)
    up, down = exp(zeta), exp(-abs(mp.re(zeta)))
    return (mp.re(mp.airyai(z) * up), mp.re(mp.airyai(z, derivative=1) * up), mp.airybi(z) * down,
            mp.airybi(z, derivative=1) * down)


EACH["special.spherical_jn"] = lambda n, z: sqrt(mp.pi / (2 * z)) * mp.besselj(n + mpf(1) / 2, z)
EACH["special.spherical_yn"] = lambda n, z: sqrt(mp.pi / (2 * z)) * mp.bessely(n + mpf(1) / 2, z)
EACH["special.struve"] = lambda v, x: mp.struveh(v, x)
EACH["special.modstruve"] = lambda v, x: mp.struvel(v, x)
EACH["special.ber"] = lambda x: mp.ber(0, x)
EACH["special.kei"] = lambda x: mp.kei(0, x)


def _pieces(a, b, length):
    count = int(mp.ceil((b - a) / length)) * LEVEL["split"] + 1
    return [a + (b - a) * mpf(i) / count for i in range(count + 1)]


def _j0y0_sums(x, over_t):
    """The integrals of J_0 and Y_0 by their power series integrated term by term, x > 0, s = x / 2,
    L = log s + gamma, H_k the harmonic numbers, t_k = (-1)^k s^(2k) / k!^2 (J_0 = sum t_k, and
    Y_0 = (2/pi) (L J_0 - sum_(k>=1) t_k H_k)):
      int_0^x J_0 = 2 s sum_k t_k / (2k+1),    int_0^x Y_0 = (4 s / pi) sum_k t_k (L - 1/(2k+1) - H_k) / (2k+1);
    with over_t:
      int_0^x (1 - J_0) / t = -sum_(k>=1) t_k / (2k),
      int_x^inf Y_0 / t = pi/6 - (2/pi) (L^2 / 2 + sum_(k>=1) t_k (L / (2k) - 1 / (4k^2) - H_k / (2k))),
    the constant pi/6 from Y_0's Mellin transform -2^(s-1) Gamma(s/2)^2 cos(pi s / 2) / pi at s -> 0 (the integral
    plus L^2 / pi tends to pi/6 as x -> 0). The terms rise to about e^x before they fall, so the working is
    0.4343 x digits wider (x = 1e4: 4343 digits and 1.4e4 terms); the sums are ended past k = s at a term below
    2^-(the caller's precision + 16), from where they alternate and fall: the error is below that term. (A
    quadrature over 3000 half periods, and quadosc of Y_0 / t, were the units over the time limit: lane w832b.)"""
    if not 0 < x <= 200000:
        raise NotReached("the integrals of J_0 and Y_0 are written as series for 0 < x <= 2e5")
    floor_ = mpf(2) ** -(mp.prec + 16)
    with mp.workdps(mp.dps + 20 + int(x * mpf("0.4343"))):
        s = x / 2
        L = log(s) + mp.euler
        term, harmonic, k = mpf(1), mpf(0), 0
        first = second = mpf(0)
        while True:
            if over_t:
                if k:
                    first -= term / (2 * k)
                    second += term * (L / (2 * k) - mpf(1) / (4 * k * k) - harmonic / (2 * k))
            else:
                first += term / (2 * k + 1)
                second += term * (L - mpf(1) / (2 * k + 1) - harmonic) / (2 * k + 1)
            if k > s and abs(term) * (abs(L) + harmonic + 1) <= floor_:
                break
            k += 1
            term = -term * s * s / (k * k)
            harmonic += mpf(1) / k
        if over_t:
            return +first, +(mp.pi / 6 - 2 / mp.pi * (L * L / 2 + second))
        return +(2 * s * first), +(4 * s / mp.pi * second)


each("special.itj0y0", True)(lambda x: _j0y0_sums(x, False))
each("special.iti0k0", True)(lambda x: (
    auto_quad(lambda t: mp.besseli(0, t), 0, mp.inf, stop=x, split=LEVEL["split"]),
    auto_quad(lambda t: mp.besselk(0, t), 0, mp.inf, stop=x, split=LEVEL["split"])))
each("special.it2j0y0", True)(lambda x: _j0y0_sums(x, True))
each("special.besselpoly", True)(lambda a, lmb, nu: mp.quad(
    lambda x: x ** lmb * mp.besselj(nu, 2 * a * x), _pieces(mpf(0), mpf(1), 3 / (2 * a + 1))))

# ---- elliptic ---------------------------------------------------------------------------------------------------------
EACH["special.ellipkm1"] = lambda p: mp.pi / (2 * mp.agm(1, sqrt(p)))  # K(1 - p) by the mean, p never taken from 1
EACH["special.ellipk"] = lambda m: mp.pi / (2 * mp.agm(1, sqrt(1 - m)))
EACH["special.ellipe"] = lambda m: mp.ellipe(m)
EACH["special.ellipkinc"] = lambda phi, m: mp.ellipf(phi, m)
EACH["special.ellipeinc"] = lambda phi, m: mp.ellipe(phi, m)


@each("special.ellipj")
def _ellipj(u, m):
    sn, cn, dn = (mp.ellipfun(kind, u, m=m) for kind in ("sn", "cn", "dn"))
    base = mp.atan2(sn, cn)
    turns = mp.nint((u * mp.pi / (2 * mp.ellipk(m)) - base) / (2 * mp.pi))
    return sn, cn, dn, base + 2 * mp.pi * turns


EACH["special.elliprf"] = lambda x, y, z: mp.re(mp.elliprf(x, y, z))
EACH["special.elliprd"] = lambda x, y, z: mp.re(mp.elliprd(x, y, z))
EACH["special.elliprj"] = lambda x, y, z, p: mp.re(mp.elliprj(x, y, z, p))
EACH["special.elliprg"] = lambda x, y, z: mp.re(mp.elliprg(x, y, z))
EACH["special.elliprc"] = lambda x, y: mp.re(mp.elliprc(x, y))

# ---- orthogonal polynomials, Legendre functions ----------------------------------------------------------------------------
def _legendre_up(n, x):
    """P_n(x) for a whole n and |x| <= 1 by (k + 1) P_(k+1) = (2k + 1) x P_k - k P_(k-1) upward from P_0 = 1,
    P_1 = x. On [-1, 1] the recurrence's two solutions are of one size, so a rounding grows by a factor of the order
    of n at most: the working is twice log10(n) digits wider, and the tool's workings at rising precision must
    agree. (mpmath sums a hypergeometric series of n alternating terms: at n = 1e6 it gives up.)"""
    with mp.workdps(mp.dps + 10 + 2 * len(str(n))):
        before, now = mpf(1), +x
        for k in range(1, n):
            before, now = now, ((2 * k + 1) * x * now - k * before) / (k + 1)
        return +now


def _lpmv(m, v, x):
    """SciPy's lpmv(m, v, x): Ferrers' function with the Condon and Shortley phase. Where mpmath's sum does not
    converge and m is a whole number from 0 on, DLMF 14.3.1 with 14.9.3:
    P_v^m(x) = (-1)^m (v - m + 1)_(2m) ((1 - x) / (1 + x))^(m/2) 2F1(v + 1, -v; m + 1; (1 - x) / 2) / m!,
    a series in (1 - x) / 2, which is the small number beside x = 1."""
    def ferrers():
        if not (m == int(m) and m >= 0 and -1 < x < 1):
            raise NotReached("lpmv: mpmath's sum did not converge and the order is not a whole number from 0 on")
        order = int(m)
        lead = (-1) ** order * mp.rf(v - order + 1, 2 * order) / mp.factorial(order)
        return lead * ((1 - x) / (1 + x)) ** (mpf(order) / 2) * mp.hyp2f1(v + 1, -v, order + 1, (1 - x) / 2)

    return _held(lambda: mp.legenp(v, m, x, type=2), ferrers)


EACH["special.eval_legendre"] = lambda n, x: _legendre_up(int(n), x) if (
    n == int(n) and n > 5000 and abs(x) <= 1) else mp.legendre(n, x)
EACH["special.eval_chebyt"] = lambda n, x: mp.chebyt(n, x)
EACH["special.eval_jacobi"] = lambda n, alpha, beta, x: mp.jacobi(n, alpha, beta, x)
EACH["special.eval_genlaguerre"] = lambda n, alpha, x: mp.laguerre(n, alpha, x)
EACH["special.eval_hermite"] = lambda n, x: mp.hermite(n, x)
EACH["special.eval_gegenbauer"] = lambda n, alpha, x: mp.gegenbauer(n, alpha, x)
EACH["special.lpmv"] = _lpmv


# ---- characteristic values: the eigenvalues of the coefficients' recurrence (DLMF 28.4, 30.8) ---------------------------
def _eig(diag, off, index, size):
    """The index-th least eigenvalue of the symmetric tridiagonal matrix, the size doubled until it stays."""
    last = None
    while True:
        A = mp.matrix(size, size)
        for i in range(size):
            A[i, i] = diag(i)
            if i + 1 < size:
                A[i, i + 1] = A[i + 1, i] = off(i)
        values = sorted(mp.eigsy(A, eigvals_only=True))
        now = values[index]
        if last is not None and abs(now - last) <= mpf(10) ** -(mp.dps - 8) * max(1, abs(now)):
            return now
        last, size = now, 2 * size
        if size > 1200:
            raise NotReached("a characteristic value did not stay as the matrix grew")


@each("special.mathieu_a", True)
def _mathieu_a(m, q):
    m = int(m)
    size = m // 2 + 24 + int(3 * sqrt(abs(q)))
    if m % 2 == 0:
        return _eig(lambda i: mpf(4 * i * i), lambda i: q * (sqrt(2) if i == 0 else 1), m // 2, size)
    return _eig(lambda i: (2 * i + 1) ** 2 + (q if i == 0 else 0), lambda i: q, m // 2, size)


@each("special.mathieu_b", True)
def _mathieu_b(m, q):
    m = int(m)
    size = m // 2 + 24 + int(3 * sqrt(abs(q)))
    if m % 2 == 0:
        return _eig(lambda i: mpf((2 * i + 2) ** 2), lambda i: q, m // 2 - 1, size)
    return _eig(lambda i: (2 * i + 1) ** 2 - (q if i == 0 else 0), lambda i: q, m // 2, size)


def _spheroidal(m, n, c2):
    """Flammer's recurrence in the coefficients of P^m_(m+r), r of n - m's parity; c2 = c^2 (prolate), -c^2 (oblate)."""
    m, n = int(m), int(n)
    first = (n - m) % 2
    r_of = lambda i: first + 2 * i  # noqa: E731

    def diag(i):
        r = r_of(i)
        s = (m + r) * (m + r + 1)
        return s + (2 * s - 2 * m * m - 1) * c2 / mpf((2 * m + 2 * r - 1) * (2 * m + 2 * r + 3))

    def off(i):
        r = r_of(i)
        alpha = (2 * m + r + 2) * (2 * m + r + 1) * c2 / mpf((2 * m + 2 * r + 3) * (2 * m + 2 * r + 5))
        gamma = (r + 2) * (r + 1) * c2 / mpf((2 * m + 2 * r + 1) * (2 * m + 2 * r + 3))
        return sqrt(alpha * gamma)

    return _eig(diag, off, (n - m) // 2, (n - m) // 2 + 24 + int(2 * sqrt(abs(c2))))


each("special.pro_cv", True)(lambda m, n, c: _spheroidal(m, n, c * c))
each("special.obl_cv", True)(lambda m, n, c: _spheroidal(m, n, -c * c))
EACH["special.pbdv"] = lambda v, x: (mp.pcfd(v, x), mp.diff(lambda t: mp.pcfd(v, t), x))
# SciPy's V_v(x) is V(a, x) of A&S 19.3 at a = -v - 1/2 (its pbvv is Zhang and Jin's; V_0(0) = 0), and mp.pcfv takes a (lane w869)
EACH["special.pbvv"] = lambda v, x: (mp.pcfv(-v - mpf(1) / 2, x), mp.diff(lambda t: mp.pcfv(-v - mpf(1) / 2, t), x))
EACH["special.pbwa"] = lambda a, x: mp.pcfw(a, x)


# ---- signal's waveforms -----------------------------------------------------------------------------------------------
@each("signal.chirp")
def _chirp(t, f0, t1, f1, method="linear", phi=0, vertex_zero=True):
    if method == "linear":
        phase = f0 * t + (f1 - f0) / t1 * t * t / 2
    elif method == "quadratic":
        beta = (f1 - f0) / t1 ** 2
        phase = f0 * t + beta * t ** 3 / 3 if vertex_zero else f1 * t + beta * ((t1 - t) ** 3 - t1 ** 3) / 3
    elif method == "logarithmic":
        phase = f0 * t if f0 == f1 else t1 / log(f1 / f0) * f0 * expm1(t / t1 * log(f1 / f0))
    elif method == "hyperbolic":
        sing = -f1 * t1 / (f0 - f1) if f0 != f1 else None
        phase = f0 * t if sing is None else -sing * f0 * log(abs(1 - t / sing))
    else:
        raise NotReached("chirp: the method %s" % method)
    return mp.cos(2 * mp.pi * phase + phi * mp.pi / 180)


@each("signal.gausspulse")
def _gausspulse(t, fc=1000, bw=0.5, bwr=-6):
    a = -(mp.pi * fc * bw) ** 2 / (4 * log(mpf(10) ** (mpf(bwr) / 20)))
    return exp(-a * t * t) * mp.cos(2 * mp.pi * fc * t)


# ---- exact rationals ---------------------------------------------------------------------------------------------------
def _solve(A, b):
    """A x = b in exact rationals (b a vector or a list of right-hand columns' rows)."""
    n = len(A)
    M = [list(row) + (list(rhs) if isinstance(rhs, list) else [rhs]) for row, rhs in zip(A, b)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if M[r][col] != 0), None)
        if pivot is None:
            raise NotReached("a singular system")
        M[col], M[pivot] = M[pivot], M[col]
        lead = M[col][col]
        M[col] = [v / lead for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [v - factor * w for v, w in zip(M[r], M[col])]
    out = [row[n:] for row in M]
    return out if isinstance(b[0], list) else [row[0] for row in out]


def _pmul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, c in enumerate(q):
            out[i + j] += a * c
    return out


def _peval(p, x):
    """A polynomial of ascending coefficients at x."""
    total = Fraction(0) if not isinstance(x, mpf) else mpf(0)
    for coefficient in reversed(p):
        total = total * x + coefficient
    return total


def _pder(p, order=1):
    for _ in range(order):
        p = [k * c for k, c in enumerate(p)][1:] or [Fraction(0)]
    return p


def _interpolant(xi, yi):
    """The polynomial through the points, ascending coefficients, by Newton's divided differences."""
    n = len(xi)
    table = list(yi)
    poly, basis = [Fraction(0)], [Fraction(1)]
    for level in range(n):
        poly = [a + table[level] * c for a, c in zip(poly + [Fraction(0)] * (len(basis) - len(poly)), basis)]
        basis = _pmul(basis, [-xi[level], Fraction(1)])
        for i in range(n - 1, level, -1):
            table[i] = (table[i] - table[i - 1]) / (xi[i] - xi[i - level - 1])
    return poly


def _barycentric(arrays, settings):
    poly = _pder(_interpolant(arrays["xi"], arrays["yi"]), int(settings.get("der", 0)))
    return {"y": [_peval(poly, x) for x in arrays["x"]]}


WHOLE["interpolate.barycentric_interpolate"] = _barycentric
WHOLE["interpolate.krogh_interpolate"] = _barycentric
WHOLE["interpolate.barycentric_derivatives"] = lambda arrays, settings: {"y": [
    [_peval(_pder(_interpolant(arrays["xi"], arrays["yi"]), order), x) for x in arrays["x"]]
    for order in range(int(settings["der"]))]}


def _pchip(arrays, settings):
    """Fritsch and Butland's slopes as scipy.interpolate._cubic.PchipInterpolator states them, then Hermite's cubic."""
    x, y = arrays["xi"], arrays["yi"]
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    m = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    sign = lambda v: (v > 0) - (v < 0)  # noqa: E731
    d = [Fraction(0)] * n
    for i in range(1, n - 1):
        if sign(m[i - 1]) == sign(m[i]) and m[i] != 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / m[i - 1] + w2 / m[i])

    def edge(h0, h1, m0, m1):
        slope = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if sign(slope) != sign(m0):
            return Fraction(0)
        if sign(m0) != sign(m1) and abs(slope) > 3 * abs(m0):
            return 3 * m0
        return slope

    d[0] = edge(h[0], h[1], m[0], m[1])
    d[-1] = edge(h[-1], h[-2], m[-1], m[-2])
    out = []
    for point in arrays["x"]:
        i = max(0, min(n - 2, max(j for j in range(n) if x[j] <= point) if point >= x[0] else 0))
        t = point - x[i]
        c0 = (d[i] + d[i + 1] - 2 * m[i]) / h[i] ** 2
        c1 = (3 * m[i] - 2 * d[i] - d[i + 1]) / h[i]
        out.append(((c0 * t + c1) * t + d[i]) * t + y[i])
    return {"y": out}


WHOLE["interpolate.pchip_interpolate"] = _pchip


def _logsumexp(arrays, settings):
    values = [mpf(v.numerator) / v.denominator for v in arrays["a"]]
    top = max(values)
    return {"res": stable(lambda: top + log(mp.fsum(exp(v - top) for v in values)))}


WHOLE["special.logsumexp"] = _logsumexp


def _fh_weights(arrays, settings):
    x, d = arrays["points"], int(settings["d"])
    n = len(x) - 1
    out = []
    for k in range(n + 1):
        total = Fraction(0)
        for i in range(max(k - d, 0), min(k, n - d) + 1):
            term = Fraction(1)
            for j in range(i, i + d + 1):
                if j != k:
                    term /= abs(x[k] - x[j])
            total += term
        out.append((-1) ** (k - d) * total)
    return {"wi": out}


WHOLE["interpolate.floater_hormann_weights"] = _fh_weights


def _pade(arrays, settings):
    an, m = arrays["an"], int(settings["m"])
    n = len(an) - 1 - m
    a = lambda k: an[k] if 0 <= k < len(an) else Fraction(0)  # noqa: E731
    q = [Fraction(1)] + _solve([[a(k - j) for j in range(1, m + 1)] for k in range(n + 1, n + m + 1)],
                               [-a(k) for k in range(n + 1, n + m + 1)])
    p = [sum(q[j] * a(k - j) for j in range(min(k, m) + 1)) for k in range(n + 1)]
    return {"p": p[::-1], "q": q[::-1]}


WHOLE["interpolate.pade"] = _pade
WHOLE["interpolate.aaa_evaluate"] = lambda arrays, settings: {"r": [
    sum(w * f / (z - s) for w, f, s in zip(arrays["weights"], arrays["support_values"], arrays["support_points"]))
    / sum(w / (z - s) for w, s in zip(arrays["weights"], arrays["support_points"])) for z in arrays["z"]]}


def _cubic_spline(arrays, settings):
    """The spline's pieces in exact rationals from the binary64 places and values.

    Lane w871 (box round r41): the row 'natural, knots 1e-6 apart' was filled, under the name of this form, with
    c[0][0] = -571438950486.4812 and c[1][0] = 1.164e-4. Those are binary64 arithmetic's: with a natural end the bend at
    the first place is 0 EXACTLY, so c[1][0] = 0 and c[0][0] = c[1][1] / (3 h0), which from the same row's own
    c[1][1] = -1714316.8518611002 is -571438950620.37 (the product's answer). The slopes s0, s1 are 1e6 + 0.57 and
    1e6 - 1.14 and c[0][0] = (s0 + s1 - 2 m0) / h0^2 is a difference of the size 0.57 of numbers of the size 2e6: rounded
    to binary64 they leave it 2^-33 / 0.57 = 2e-10 of itself. Nothing in the steps below rounds, so every operand is made
    a Fraction HERE, whatever arrives, and the answer is refused if it is not one: a float among the operands would turn
    the whole solve into binary64 without a word."""
    x = [Fraction(v) for v in arrays["x"]]
    y = [Fraction(v) for v in arrays["y"]]
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    m = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    kind = settings.get("bc_type", "not-a-knot")
    A = [[Fraction(0)] * n for _ in range(n)]
    b = [Fraction(0)] * n
    for i in range(1, n - 1):
        A[i][i - 1], A[i][i], A[i][i + 1] = 1 / h[i - 1], 2 / h[i - 1] + 2 / h[i], 1 / h[i]
        b[i] = 3 * (m[i - 1] / h[i - 1] + m[i] / h[i])
    for row, i in ((0, 0), (n - 1, n - 2)):
        if kind == "natural":  # the second derivative 0 at the end
            # the 2 and the 1 are Fractions: as Python ints the solve divided int by int and went to binary64 (the
            # float that entered the row "natural, knots 1e-6 apart"; found at the refill after lane w871)
            one, two = Fraction(1), Fraction(2)
            A[row][i], A[row][i + 1], b[row] = (two, one, 3 * m[i]) if row == 0 else (one, two, 3 * m[i])
        elif kind == "clamped":
            A[row][row] = Fraction(1)
        elif kind == "not-a-knot":  # the third derivative of the end's two pieces the same
            j = 0 if row == 0 else n - 3
            for k, weight in ((j, 1 / h[j] ** 2), (j + 1, -1 / h[j + 1] ** 2)):
                A[row][k] += weight
                A[row][k + 1] += weight
                b[row] += 2 * weight * m[k]
        else:
            raise NotReached("cubic_spline: the end condition %s" % kind)
    s = _solve(A, b)
    c = [[(s[i] + s[i + 1] - 2 * m[i]) / h[i] ** 2 for i in range(n - 1)],
         [(3 * m[i] - 2 * s[i] - s[i + 1]) / h[i] for i in range(n - 1)],
         [s[i] for i in range(n - 1)], [y[i] for i in range(n - 1)]]
    if not all(isinstance(v, Fraction) for row in c for v in row):
        raise NotReached("cubic_spline: an operand was not an exact rational (the answer would be binary64's)")
    # the pieces join with one bend at every inner place, exactly: 3 c0[i] h[i] + c1[i] = c1[i + 1]
    if any(3 * c[0][i] * h[i] + c[1][i] != c[1][i + 1] for i in range(n - 2)):
        raise NotReached("cubic_spline: the pieces' bends do not join exactly")
    if kind == "natural" and (c[1][0] != 0 or 3 * c[0][n - 2] * h[n - 2] + c[1][n - 2] != 0):
        raise NotReached("cubic_spline: a natural end's bend is not 0 exactly")
    return {"c": c}


WHOLE["interpolate.cubic_spline"] = _cubic_spline


def _bspline(t, k, i, x):
    """Cox and de Boor's B-spline i of degree k on the knots t at x (the last knot belongs to the last span)."""
    if k == 0:
        last = max(j for j in range(len(t) - 1) if t[j] < t[j + 1])
        return Fraction(1) if (t[i] <= x < t[i + 1] or (x == t[-1] and i == last)) else Fraction(0)
    total = Fraction(0)
    if t[i + k] != t[i]:
        total += (x - t[i]) / (t[i + k] - t[i]) * _bspline(t, k - 1, i, x)
    if t[i + k + 1] != t[i + 1]:
        total += (t[i + k + 1] - x) / (t[i + k + 1] - t[i + 1]) * _bspline(t, k - 1, i + 1, x)
    return total


def _design(t, k, sites):
    return [[_bspline(t, k, i, x) for i in range(len(t) - k - 1)] for x in sites]


def _least_squares(B, y):
    """The least squares solution by the normal equations in exact rationals (no digits are lost to their square)."""
    cols = len(B[0])
    normal = [[sum(row[i] * row[j] for row in B) for j in range(cols)] for i in range(cols)]
    return _solve(normal, [sum(row[i] * v for row, v in zip(B, y)) for i in range(cols)])


def _one_piece(x, k):
    return [x[0]] * (k + 1) + [x[-1]] * (k + 1)


def _interp_spline(arrays, settings):
    x, y, k = arrays["x"], arrays["y"], int(settings.get("k", 3))
    if k % 2 == 0:
        raise NotReached("make_interp_spline: an even degree's knots")
    t = [x[0]] * (k + 1) + x[(k + 1) // 2: len(x) - (k + 1) // 2] + [x[-1]] * (k + 1)
    return {"c": _solve(_design(t, k, x), list(y))}


def _poly_fit(sites, y, k=3):
    """With s above the least squares polynomial's residual the smoothing spline is that polynomial: one piece."""
    B = _design(_one_piece(sites, k), k, sites)
    c = _least_squares(B, y)
    residual = sum((sum(b * v for b, v in zip(row, c)) - value) ** 2 for row, value in zip(B, y))
    return c, residual


def _residual_within_s(residual, settings):
    """(This check was named _held: it took the place of agrid_laws' _held, which special.ive, kve and lpmv call
    with two forms, and those answered "'function' object is not subscriptable" wherever mpmath's own form gave up:
    lane w832c.)"""
    if residual > Fraction(settings["s"]):
        raise NotReached("the one piece's residual is above s: the spline has interior knots (FITPACK's own rule)")


def _splrep(arrays, settings):
    c, residual = _poly_fit(arrays["x"], arrays["y"])
    _residual_within_s(residual, settings)
    return {"c": c, "residual": residual}


WHOLE["interpolate.make_interp_spline"] = _interp_spline
WHOLE["interpolate.make_splrep"] = lambda arrays, settings: {"c": _splrep(arrays, settings)["c"]}
WHOLE["interpolate.univariate_spline_fit"] = lambda arrays, settings: {"residual": _splrep(arrays, settings)["residual"]}


def _splprep(arrays, settings):
    """s above the one piece's residual: each coordinate's least squares cubic over the parameter. s = 0 (lane
    w832d: the row over an interval ub .. ue wider than the parameter's own): the interpolating cubic spline on
    FITPACK's knots for it, the end knots ub and ue four times and the parameters u_2 .. u_(m-3) between them
    (its fpcurf's rule for an odd degree: the data sites but the first two and the last two), each coordinate's
    coefficients the solution of the collocation at the parameters, in exact rationals."""
    u = arrays["u"]
    if Fraction(settings["s"]) == 0:
        ends = [Fraction(settings.get(name, float(default))) for name, default in (("ub", u[0]), ("ue", u[-1]))]
        t = [ends[0]] * 4 + u[2:len(u) - 2] + [ends[1]] * 4
        design = _design(t, 3, u)
        return {"t": t, "c": [_solve(design, list(coordinate)) for coordinate in arrays["x"]]}
    if "ub" in settings or "ue" in settings:
        raise NotReached("splprep: ub and ue are written for s = 0")
    fits = [_poly_fit(u, coordinate) for coordinate in arrays["x"]]
    _residual_within_s(sum(residual for _, residual in fits), settings)
    return {"c": [c for c, _ in fits]}


WHOLE["interpolate.splprep"] = _splprep


def _surface(xs, ys, z, kx, ky, tx, ty, settings):
    bx, by = _design(tx, kx, xs), _design(ty, ky, ys)
    B = [[a * b for a in rx for b in ry] for rx, ry in zip(bx, by)]
    c = _least_squares(B, z)
    residual = sum((sum(b * v for b, v in zip(row, c)) - value) ** 2 for row, value in zip(B, z))
    _residual_within_s(residual, settings)
    return {"c": c, "fp": residual}


def _rect_fit(arrays, settings):
    x, y, z = arrays["x"], arrays["y"], arrays["z"]
    points = [(a, b, z[i][j]) for i, a in enumerate(x) for j, b in enumerate(y)]
    out = _surface([p[0] for p in points], [p[1] for p in points], [p[2] for p in points], 3, 3,
                   _one_piece(x, 3), _one_piece(y, 3), settings)
    return {"c": out["c"]}


WHOLE["interpolate.rect_bivariate_spline_fit"] = _rect_fit
WHOLE["interpolate.bisplrep"] = lambda arrays, settings: _surface(
    arrays["x"], arrays["y"], arrays["z"], int(settings.get("kx", 3)), int(settings.get("ky", 3)),
    _one_piece(sorted(arrays["x"]), int(settings.get("kx", 3))),
    _one_piece(sorted(arrays["y"]), int(settings.get("ky", 3))), settings)


def _ppoly_integrate(arrays, settings):
    c, x = arrays["c"], arrays["x"]
    a, b = Fraction(settings["a"]), Fraction(settings["b"])
    order = len(c)
    total = Fraction(0)
    for i in range(len(x) - 1):
        lo, hi = max(a, x[i]), min(b, x[i + 1])
        if lo >= hi:
            continue
        for k in range(order):
            power = order - 1 - k
            total += c[k][i] * ((hi - x[i]) ** (power + 1) - (lo - x[i]) ** (power + 1)) / (power + 1)
    return {"integral": total}


WHOLE["interpolate.ppoly_integrate"] = _ppoly_integrate


def _griddata_linear(arrays, settings):
    """Linear interpolation on Delaunay's triangles: a triangle whose circle holds no other point inside, the first
    that holds the place; the plane through its three values."""
    if settings.get("method", "linear") != "linear":
        raise NotReached("griddata: only the linear method has a definition free of an iteration")
    pts, values = arrays["points"], arrays["values"]

    def circle_holds(a, b, c, d):
        rows = [[p[0] - d[0], p[1] - d[1], (p[0] - d[0]) ** 2 + (p[1] - d[1]) ** 2] for p in (a, b, c)]
        det = (rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
               - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
               + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]))
        turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return det * turn > 0

    n = len(pts)
    triangles = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = pts[i], pts[j], pts[k]
                if (b[0] - a[0]) * (c[1] - a[1]) == (b[1] - a[1]) * (c[0] - a[0]):
                    continue
                if not any(circle_holds(a, b, c, pts[m]) for m in range(n) if m not in (i, j, k)):
                    triangles.append((i, j, k))
    out = []
    for place in arrays["xi"]:
        for i, j, k in triangles:
            a, b, c = pts[i], pts[j], pts[k]
            l1, l2 = _solve([[a[0] - c[0], b[0] - c[0]], [a[1] - c[1], b[1] - c[1]]],
                            [place[0] - c[0], place[1] - c[1]])
            if l1 >= 0 and l2 >= 0 and l1 + l2 <= 1:
                out.append(l1 * values[i] + l2 * values[j] + (1 - l1 - l2) * values[k])
                break
        else:
            raise NotReached("griddata: a place outside the hull")
    return {"y": out}


WHOLE["interpolate.griddata"] = _griddata_linear


# ---- filters ---------------------------------------------------------------------------------------------------------
def _mp_rows(fn):
    """A whole-row form worked in mp numbers at rising precision; its values are lists (or lists of lists) of them."""
    def run(arrays, settings):
        def flat(v):
            return [w for item in v for w in flat(item)] if isinstance(v, list) else [v]

        shape = {}

        def once():
            out = fn(arrays, settings)
            shape.update(out)
            return mp.matrix([w for key in sorted(out) for w in flat(out[key])])

        extra, last = 20, None
        while True:
            with mp.workdps(mp.dps + extra):
                now = once()
                kept = dict(shape)
            if last is not None and len(last) == len(now) and all(
                    abs(a - b) <= mpf(10) ** -(mp.dps - 2) * max(abs(a), abs(b)) for a, b in zip(last, now)):
                return kept
            last, extra = now, 2 * extra + 30
            if extra > 3000:
                raise NotReached("a filter's form did not settle")
    return run


def _mpq(v):
    return mpf(v.numerator) / v.denominator if isinstance(v, Fraction) else mpf(v)


def _poly_from_roots(roots):
    poly = [mpc(1)]
    for r in roots:
        poly = [(poly[i] if i < len(poly) else 0) - r * (poly[i - 1] if i else 0) for i in range(len(poly) + 1)]
    return poly  # highest power first


def _butter_sos(arrays, settings):
    """The digital low pass of an even order as second order sections. With w = 4 tan(pi Wn / 2) the analog poles
    are -w e^(+-i theta), theta = pi m / (2N), m = 1, 3, .., N - 1, and the bilinear map sends a pair to
        z = (4 + p) / (4 - p):   |z|^2 = (16 - 8 w cos(theta) + w^2) / D,  Re z = (16 - w^2) / D,
        D = 16 + 8 w cos(theta) + w^2,
    each section's denominator 1 - 2 Re(z) / z + |z|^2 / z^2 from its own pair (no product of N roots). Every zero
    is at -1: the numerators are 1 + 2/z + 1/z^2. SciPy's zpk2sos puts the pair nearest the unit circle last, which
    is m rising (|z| rises with theta), and the gain, w^N over the product of the N/2 values of D, on the first.
    (The row asked "sos" and the form answered b and a: 'the form gives no such answer', lane w832c.)"""
    N, wn = int(settings["N"]), _mpq(Fraction(settings["Wn"]))
    if N % 2 or N < 2 or set(settings) - {"N", "Wn", "output"}:
        raise NotReached("no form in this tool: butter's sections are written for the low pass of an even order "
                         "(an odd order's lone real pole and the other bands take zpk2sos' own pairing)")
    warped = 4 * mp.tan(mp.pi * wn / 2)
    rows, gain = [], warped ** N
    for m in range(1, N, 2):
        cosine = mp.cos(mp.pi * m / (2 * N))
        below = 16 + 8 * warped * cosine + warped ** 2
        gain /= below
        rows.append([mpf(1), mpf(2), mpf(1), mpf(1), -2 * (16 - warped ** 2) / below,
                     (16 - 8 * warped * cosine + warped ** 2) / below])
    rows[0][:3] = [gain, 2 * gain, gain]
    return {"sos": rows}


def _butter_ba(arrays, settings):
    if settings.get("output") == "sos":
        return _butter_sos(arrays, settings)
    N, wn = int(settings["N"]), _mpq(Fraction(settings["Wn"]))
    warped = 4 * mp.tan(mp.pi * wn / 2)  # fs = 2: 2 fs tan(pi Wn / fs)
    poles = [-exp(1j * mp.pi * m / (2 * N)) * warped for m in range(-N + 1, N, 2)]
    gain = warped ** N * mp.re(1 / mp.fprod(4 - p for p in poles))
    a = [mp.re(v) for v in _poly_from_roots([(4 + p) / (4 - p) for p in poles])]
    return {"b": [gain * mp.binomial(N, j) for j in range(N + 1)], "a": a}


def _cheb1ap(arrays, settings):
    N, rp = int(settings["N"]), _mpq(Fraction(settings["rp"]))
    eps = sqrt(expm1(rp * log(10) / 10))
    mu = mp.asinh(1 / eps) / N
    poles = [-mp.sinh(mpc(mu, mp.pi * m / (2 * N))) for m in range(-N + 1, N, 2)]
    k = mp.re(mp.fprod(-p for p in poles))
    return {"k": k / sqrt(1 + eps * eps) if N % 2 == 0 else k}


def _besselap(arrays, settings):
    """norm 'mag': the reverse Bessel polynomial's filter a_0 / theta_N(s / w), w its -3 dB frequency: k = a_0 / w^N."""
    N = int(settings["N"])
    if settings.get("norm", "phase") != "mag":
        raise NotReached("besselap: only norm = 'mag' is written here")
    a = [mp.factorial(2 * N - j) / (mpf(2) ** (N - j) * mp.factorial(j) * mp.factorial(N - j)) for j in range(N + 1)]
    theta = lambda w: abs(mp.polyval(a[::-1], mpc(0, w))) ** 2  # noqa: E731
    w = exp(solve_up(lambda u: theta(exp(u)) - 2 * a[0] ** 2, tol_digits=mp.dps - 5))
    return {"k": a[0] / w ** N}


def _ellipap(arrays, settings):
    """The degree equation by nomes (q = q1^(1/N)), then SciPy's own steps in Jacobi's functions."""
    N, rp, rs = int(settings["N"]), _mpq(Fraction(settings["rp"])), _mpq(Fraction(settings["rs"]))
    eps2 = expm1(rp * log(10) / 10)
    eps = sqrt(eps2)
    ck1 = eps2 / expm1(rs * log(10) / 10)  # k1^2
    K1, K1p = mp.ellipk(ck1), mp.ellipk(1 - ck1)
    q = exp(-mp.pi * K1p / (K1 * N))  # the nome of the wanted modulus: K'/K = K1'/(N K1)
    m = (mp.jtheta(2, 0, q) / mp.jtheta(3, 0, q)) ** 4
    m1 = (mp.jtheta(4, 0, q) / mp.jtheta(3, 0, q)) ** 4  # 1 - m, never taken from 1
    capk = mp.pi / 2 * mp.jtheta(3, 0, q) ** 2
    js = range(1 - N % 2, N, 2)
    s = [mp.ellipfun("sn", j * capk / N, m=m) for j in js]
    c = [mp.ellipfun("cn", j * capk / N, m=m) for j in js]
    d = [mp.ellipfun("dn", j * capk / N, m=m) for j in js]
    zeros = [1j / (sqrt(m) * v) for v in s if abs(v) > mpf(10) ** -30]
    zeros = zeros + [mp.conj(z) for z in zeros]
    v0 = capk * mp.ellipf(mp.atan(1 / eps), 1 - ck1) / (N * K1)
    sv, cv, dv = (mp.ellipfun(kind, v0, m=m1) for kind in ("sn", "cn", "dn"))
    poles = [-(ci * di * sv * cv + 1j * si * dv) / (1 - (di * sv) ** 2) for si, ci, di in zip(s, c, d)]
    if N % 2 == 0:
        poles = poles + [mp.conj(p) for p in poles]
    else:
        poles = poles + [mp.conj(p) for p in poles if abs(mp.im(p)) > mpf(10) ** -30 * abs(p)]
    k = mp.re(mp.fprod(-p for p in poles) / mp.fprod(-z for z in zeros))
    return {"k": k / sqrt(1 + eps2) if N % 2 == 0 else k}


def _buttord(arrays, settings):
    wp, ws = [_mpq(Fraction(v)) for v in settings["wp"]], [_mpq(Fraction(v)) for v in settings["ws"]]
    gpass, gstop = _mpq(Fraction(settings["gpass"])), _mpq(Fraction(settings["gstop"]))
    passb, stopb = [mp.tan(mp.pi * v / 2) for v in wp], [mp.tan(mp.pi * v / 2) for v in ws]
    if not (ws[0] < wp[0] and wp[1] < ws[1]):
        raise NotReached("buttord: only a band pass is written here")
    nat = min(abs((v * v - passb[0] * passb[1]) / (v * (passb[0] - passb[1]))) for v in stopb)
    big_pass, big_stop = expm1(gpass * log(10) / 10), expm1(gstop * log(10) / 10)
    order = mp.ceil(log(big_stop / big_pass) / (2 * log(nat)))
    w0 = big_pass ** (-1 / (2 * order))
    width = passb[1] - passb[0]
    root = sqrt(w0 * w0 / 4 * width ** 2 + passb[0] * passb[1])
    return {"wn": [2 / mp.pi * mp.atan(-w0 * width / 2 + root), 2 / mp.pi * mp.atan(w0 * width / 2 + root)]}


for _name, _fn in (("signal.butter", _butter_ba), ("signal.cheb1ap", _cheb1ap), ("signal.besselap", _besselap),
                   ("signal.ellipap", _ellipap), ("signal.buttord", _buttord)):
    WHOLE[_name] = _mp_rows(_fn)


def _charpoly(A):
    """Faddeev and LeVerrier: the characteristic polynomial, highest power first, in exact rationals."""
    n = len(A)
    M = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    out = [Fraction(1)]
    for k in range(1, n + 1):
        AM = [[sum(A[i][l] * M[l][j] for l in range(n)) for j in range(n)] for i in range(n)]
        coefficient = -sum(AM[i][i] for i in range(n)) / k
        out.append(coefficient)
        M = [[AM[i][j] + (coefficient if i == j else 0) for j in range(n)] for i in range(n)]
    return out


def _ss2tf(arrays, settings):
    A, B, C, D = arrays["A"], arrays["B"], arrays["C"], arrays["D"]
    n = len(A)
    den = _charpoly(A)
    shifted = _charpoly([[A[i][j] - B[i][0] * C[0][j] for j in range(n)] for i in range(n)])
    return {"num": [[p + (D[0][0] - 1) * q for p, q in zip(shifted, den)]], "den": den}


WHOLE["signal.ss2tf"] = _ss2tf


def _invres(arrays, settings):
    r, p = arrays["r"], arrays["p"]
    if arrays.get("k"):
        raise NotReached("invres: a direct term")
    a = [Fraction(1)]
    for pole in p:
        a = _pmul(a, [-pole, Fraction(1)])
    b = [Fraction(0)] * len(a)
    seen = {}
    for residue, pole in zip(r, p):
        seen[pole] = power = seen.get(pole, 0) + 1
        rest = [Fraction(1)]
        left = power
        for other in p:
            if other == pole and left:
                left -= 1
                continue
            rest = _pmul(rest, [-other, Fraction(1)])
        for i, v in enumerate(rest):
            b[i] += residue * v
    high = list(reversed(b))
    while len(high) > 1 and high[0] == 0:
        high = high[1:]
    return {"b": high, "a": list(reversed(a))}


WHOLE["signal.invres"] = _invres


def _c2d(arrays, settings):
    zeros, poles = [_mpq(v) for v in arrays["s0"]], [_mpq(v) for v in arrays["s1"]]
    k, dt = _mpq(arrays["s2"][0]), _mpq(Fraction(settings["dt"]))
    method = settings.get("method", "zoh")
    if method == "bilinear":
        return {"gain": [k * mp.fprod(2 / dt - z for z in zeros) / mp.fprod(2 / dt - p for p in poles)]}
    if method != "zoh" or zeros or len(set(poles)) != len(poles) or 0 in poles:
        raise NotReached("cont2discrete: written for the bilinear rule, and for a held input of distinct poles "
                         "and no zeros")
    # G(z) = (1 - 1/z) Z{H(s) / s}: the leading numerator coefficient is sum r_i (e^(p_i dt) - 1), r_i the residue
    # of H(s) / s at p_i
    return {"gain": [mp.fsum(k / (p * mp.fprod(p - o for o in poles if o != p)) * expm1(p * dt) for p in poles)]}


WHOLE["signal.cont2discrete"] = _mp_rows(_c2d)


def _iirpeak(arrays, settings):
    w0, quality = _mpq(Fraction(settings["w0"])), _mpq(Fraction(settings["Q"]))
    beta = mp.tan(w0 / quality * mp.pi / 2)  # the gain at the band's edge is 1 / sqrt 2: both ratios are 1
    gain = 1 / (1 + beta)
    share = beta / (1 + beta)
    return {"b": [share, mpf(0), -share], "a": [mpf(1), -2 * gain * mp.cos(w0 * mp.pi), 2 * gain - 1]}


WHOLE["signal.iirpeak"] = _mp_rows(_iirpeak)


# ---- lane w832d: the function rows that had no form (each was filled by hand from SciPy) ----------------------------
def _det(M):
    """The determinant of a square matrix of exact rationals (elimination with the first nonzero pivot)."""
    M = [list(row) for row in M]
    n, sign, out = len(M), 1, Fraction(1)
    for col in range(n):
        pivot = next((r for r in range(col, n) if M[r][col] != 0), None)
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            sign = -sign
        out *= M[col][col]
        for r in range(col + 1, n):
            if M[r][col] != 0:
                factor = M[r][col] / M[col][col]
                M[r] = [v - factor * w for v, w in zip(M[r], M[col])]
    return sign * out


def _linear_nd(arrays, settings):
    """Linear interpolation on Delaunay's simplices in any dimension d, in exact rationals: a simplex of d + 1 of
    the points is Delaunay's when no other point is strictly inside its sphere, which is the sign of the
    determinant of the rows (p - e, |p - e|^2) over its corners p; the side that is 'inside' is read from the
    simplex's own centroid (inside every such sphere), so no convention of orientation is taken. A place is
    answered by the simplex that holds it, the values' combination by its barycentric coordinates; where two
    Delaunay simplices hold the place and give two values (points on one sphere: the triangulation is not unique
    there) nothing is answered. A linear function of the place is reproduced whatever the simplices (the tool
    test's closed value)."""
    from itertools import combinations
    pts, values = arrays["points"], arrays["values"]
    dim = len(pts[0])

    def lifted(corners, e):
        return _det([[c[i] - e[i] for i in range(dim)] + [sum((c[i] - e[i]) ** 2 for i in range(dim))]
                     for c in corners])

    simplices = []
    for chosen in combinations(range(len(pts)), dim + 1):
        corners = [pts[i] for i in chosen]
        if _det([[c[i] - corners[0][i] for i in range(dim)] for c in corners[1:]]) == 0:
            continue
        centre = [sum(c[i] for c in corners) / (dim + 1) for i in range(dim)]
        inside = lifted(corners, centre)
        if not any(lifted(corners, pts[m]) * inside > 0 for m in range(len(pts)) if m not in chosen):
            simplices.append(chosen)
    out = []
    for place in arrays["xi"]:
        found = []
        for chosen in simplices:
            corners = [pts[i] for i in chosen]
            last = corners[-1]
            weights = _solve([[corners[j][i] - last[i] for j in range(dim)] for i in range(dim)],
                             [place[i] - last[i] for i in range(dim)])
            weights = weights + [1 - sum(weights)]
            if all(w >= 0 for w in weights):
                found.append(sum(w * values[i] for w, i in zip(weights, chosen)))
        if not found:
            raise NotReached("linear_nd_interpolator: a place outside the hull")
        if any(value != found[0] for value in found):
            raise NotReached("linear_nd_interpolator: two Delaunay simplices hold the place and differ (points on "
                             "one sphere)")
        out.append(found[0])
    return {"y": out}


WHOLE["interpolate.linear_nd_interpolator"] = _linear_nd


def _rbf_distance(u, v, norm):
    """scipy.spatial.distance's metric between two points: euclidean; cosine 1 - u.v / (|u| |v|); correlation the
    same of the points less their own means; jensenshannon sqrt((KL(p, m) + KL(q, m)) / 2) of the points over
    their sums, m their mean, natural logarithms."""
    if norm == "euclidean":
        return sqrt(mp.fsum((a - b) ** 2 for a, b in zip(u, v)))
    if norm == "correlation":
        mu, mv = mp.fsum(u) / len(u), mp.fsum(v) / len(v)
        u, v, norm = [a - mu for a in u], [b - mv for b in v], "cosine"
    if norm == "cosine":
        return 1 - mp.fsum(a * b for a, b in zip(u, v)) / sqrt(mp.fsum(a * a for a in u) * mp.fsum(b * b for b in v))
    if norm == "jensenshannon":
        su, sv = mp.fsum(u), mp.fsum(v)
        p, q = [a / su for a in u], [b / sv for b in v]
        part = lambda x, m: x * log(x / m) if x > 0 else mpf(0)  # noqa: E731
        return sqrt(mp.fsum(part(a, (a + b) / 2) + part(b, (a + b) / 2) for a, b in zip(p, q)) / 2)
    raise NotReached("rbf: the norm %s" % norm)


def _rbf(arrays, settings):
    """scipy.interpolate.Rbf(*args, function='linear', norm=..)(*xi): the last of `args` is the values d, the
    others the nodes' coordinates; with r(x, y) the norm's distance, the weights solve [r(x_i, x_j)] w = d and the
    value at a place is sum_j w_j r(place, x_j) (the linear function is r itself; no smoothing). In mp numbers at
    rising precision (`_mp_rows`): two near nodes leave the matrix a difference from singular. Two nodes at the
    distance 1 with values 2 and 3 have the weights 3 and 2 (the tool test's closed value)."""
    if settings.get("function", "multiquadric") != "linear" or settings.get("smooth", 0):
        raise NotReached("rbf: written for function = 'linear' without smoothing")
    norm = settings.get("norm", "euclidean")
    *coords, d = [[_mpq(v) for v in row] for row in arrays["args"]]
    nodes = list(zip(*coords))
    places = list(zip(*[[_mpq(v) for v in row] for row in arrays["xi"]]))
    matrix = mp.matrix([[_rbf_distance(a, b, norm) if i != j else mpf(0) for j, b in enumerate(nodes)]
                        for i, a in enumerate(nodes)])
    weights = mp.lu_solve(matrix, mp.matrix(d))
    return {"f": [mp.fsum(weights[j] * _rbf_distance(place, node, norm) for j, node in enumerate(nodes))
                  for place in places]}


WHOLE["interpolate.rbf"] = _mp_rows(_rbf)


def _bspline_integral(t, k, i, a, b):
    """int_a^b of the B-spline i of degree k on the knots t, exactly: on each knot span inside (a, b) the spline is
    one polynomial of degree k, taken through k + 1 points strictly inside the span and integrated."""
    total = Fraction(0)
    for m in range(len(t) - 1):
        lo, hi = max(a, t[m]), min(b, t[m + 1])
        if not lo < hi or not (i <= m <= i + k):
            continue
        sites = [lo + (hi - lo) * Fraction(j + 1, k + 2) for j in range(k + 1)]
        poly = _interpolant(sites, [_bspline(t, k, i, x) for x in sites])
        total += sum(c * (hi ** (p + 1) - lo ** (p + 1)) / (p + 1) for p, c in enumerate(poly))
    return total


def _bivariate_integral(arrays, settings):
    """int_xa^xb int_ya^yb of the tensor spline sum_ij c_ij B_i(x) B_j(y) (c in rows of x): the sum of c_ij times
    the two B-splines' own integrals, in exact rationals; limits the other way round change the sign."""
    tx, ty, c = arrays["tx"], arrays["ty"], arrays["c"]
    kx, ky = int(settings["kx"]), int(settings["ky"])
    xa, xb, ya, yb = (Fraction(settings[name]) for name in ("xa", "xb", "ya", "yb"))
    sign = 1
    if xa > xb:
        xa, xb, sign = xb, xa, -sign
    if ya > yb:
        ya, yb, sign = yb, ya, -sign
    nx, ny = len(tx) - kx - 1, len(ty) - ky - 1
    along_x = [_bspline_integral(tx, kx, i, xa, xb) for i in range(nx)]
    along_y = [_bspline_integral(ty, ky, j, ya, yb) for j in range(ny)]
    return {"integral": sign * sum(c[i * ny + j] * along_x[i] * along_y[j] for i in range(nx) for j in range(ny))}


WHOLE["interpolate.bivariate_spline_integral"] = _bivariate_integral


def _make_splprep(arrays, settings):
    """make_splprep at degree 0: the parameter is the chord length to each point over the whole (in mp numbers: a
    chord is a square root), the knots those parameters and the last one again, the coefficients the points."""
    if int(settings.get("k", 3)) != 0 or settings.get("s", 0):
        raise NotReached("make_splprep: written for degree 0 without smoothing")
    rows = [[_mpq(v) for v in row] for row in arrays["x"]]
    points = list(zip(*rows))
    steps = [sqrt(mp.fsum((a - b) ** 2 for a, b in zip(p, q))) for p, q in zip(points, points[1:])]
    whole = mp.fsum(steps)
    u = [mp.fsum(steps[:i]) / whole for i in range(len(points))]
    return {"t": u + [u[-1]], "c": rows}


WHOLE["interpolate.make_splprep"] = _mp_rows(_make_splprep)


def _response(arrays, settings):
    """The frequency response C (i w I - A)^-1 B + D of a system given by its states (s0 .. s3 = A, B, C, D), one
    w at a time, in mp numbers; a bode row's magnitude 20 log10 |H| and its phase in degrees as SciPy states it:
    atan2(Im H, Re H) of each w, then numpy's unwrap along the row's own list of w (a step of more than pi between
    neighbours is brought back by a multiple of 2 pi; it is the principal value at the first w). H = 1 / (s + 1)
    at w = 1 is -10 log10 2 dB and -45 degrees (the tool test's closed value)."""
    A, B, C, D = ([[_mpq(v) for v in row] for row in arrays[key]] for key in ("s0", "s1", "s2", "s3"))
    n = len(A)
    out = []
    for w in settings["w"]:
        s = mpc(0, _mpq(Fraction(w)))
        system = mp.matrix([[(s if i == j else 0) - A[i][j] for j in range(n)] for i in range(n)])
        x = mp.lu_solve(system, mp.matrix([row[0] for row in B]))
        out.append(mp.fsum(C[0][j] * x[j] for j in range(n)) + D[0][0])
    return out


def _bode(arrays, settings):
    """THE PHASE'S CONVENTION. SciPy documents bode's phase in degrees and forms it as numpy's unwrap of
    atan2(Im H, Re H) along the row's w: each angle is the principal one, and a step of more than 180 degrees
    between neighbours is brought back by 360. Where H is real and negative (w = 0 of a system whose steady gain is
    negative) the principal angle is +180 or -180 by the sign of a zero, which SciPy leaves to the rounding of its
    poles and zeros. The row's convention is the one that is continuous: the side the phase leaves that w on as w
    rises, the sign of Im H just above it (-180 where the imaginary part goes negative, which is what SciPy's row
    has; lane w832d: the first version took atan2(0, negative) = +180 and every angle of the row stood 360 above
    SciPy's). 1 / (s + 1) - 2 begins at -180 and -1 / (s + 1) at +180 (the tool test's closed values)."""
    values = _response(arrays, settings)
    angles = [mp.atan2(mp.im(h), mp.re(h)) for h in values]
    positive = [Fraction(w) for w in settings["w"] if w > 0]
    nudge = (min(positive) if positive else Fraction(1)) / 2 ** 40
    for i, h in enumerate(values):
        if mp.im(h) == 0 and mp.re(h) < 0:
            above = _response(arrays, {"w": [Fraction(settings["w"][i]) + nudge]})[0]
            if mp.im(above) < 0:
                angles[i] = -mp.pi
    phase, shift = [], mpf(0)
    for i, angle in enumerate(angles):
        if i:
            step = angle - angles[i - 1]
            wrapped = step + mp.pi - 2 * mp.pi * mp.floor((step + mp.pi) / (2 * mp.pi)) - mp.pi
            if wrapped == -mp.pi and step > 0:
                wrapped = +mp.pi
            if abs(step) >= mp.pi:
                shift += wrapped - step
        phase.append((angle + shift) * 180 / mp.pi)
    return {"mag": [20 * mp.log10(abs(h)) for h in values], "phase": phase}


WHOLE["signal.bode"] = _mp_rows(_bode)


def _system_to_tf(arrays, settings):
    """ss2tf with the numerator as one row, its leading zeros dropped."""
    out = _ss2tf(arrays, settings)
    num = list(out["num"][0])
    while len(num) > 1 and num[0] == 0:
        num = num[1:]
    return {"num": num, "den": out["den"]}


WHOLE["signal.system_to_tf"] = _system_to_tf


def _stft_dual(arrays, settings):
    """scipy.signal.closest_STFT_dual_window(win, hop) for a real window, the desired dual the rectangle and
    `scaled` as SciPy's defaults have them, step by step as its source states them, in exact rationals: with
    S(v)[n] the sum of v over the places n + j hop inside the window,
        w_d = win / S(win^2)   (the canonical dual),   q = w_d S(win),   alpha = (q . w_d) / (q . q),
        dual_win = w_d + alpha (1 - q).
    A window of four ones at hop 2 has the dual 1/2 and alpha 1/2 (the tool test's closed value)."""
    if set(settings) - {"hop"}:
        raise NotReached("closest_STFT_dual_window: written for SciPy's defaults (a rectangular desired dual, scaled)")
    win, hop = arrays["win"], int(settings["hop"])
    m = len(win)

    def overlap(v):
        return [sum(v[j] for j in range(n % hop, m, hop)) for n in range(m)]

    below = overlap([x * x for x in win])
    canonical = [x / s for x, s in zip(win, below)]
    q = [w * s for w, s in zip(canonical, overlap(win))]
    alpha = sum(a * b for a, b in zip(q, canonical)) / sum(a * a for a in q)
    return {"dual_win": [w + alpha * (1 - v) for w, v in zip(canonical, q)], "alpha": alpha}


WHOLE["signal.closest_STFT_dual_window"] = _stft_dual


def _cheby2_sos(arrays, settings):
    """scipy.signal.cheby2(N, rs, [w1, w2], 'bandpass', output='sos') as SciPy's source builds it, each step in mp
    numbers:
      cheb2ap    eps = 1 / sqrt(10^(rs/10) - 1), mu = asinh(1 / eps) / N; zeros i / sin(m pi / (2N)), m odd in
                 (-N, N) but 0; poles 1 / (sinh(mu) Re p + i cosh(mu) Im p), p = -exp(i pi m / (2N)), m = -N+1, ..,
                 N-1 by twos; gain Re(prod(-p) / prod(-z))
      lp2bp_zpk  with the warped edges 4 tan(pi w / 2) (fs = 2), bw their difference and wo^2 their product: each
                 root r goes to r bw/2 +- sqrt((r bw/2)^2 - wo^2), a zero at 0 for each pole more than zeros, the
                 gain times bw to that count
      bilinear_zpk   z = (4 + s) / (4 - s), a zero at -1 for each pole more than zeros, the gain times
                 Re(prod(4 - zeros) / prod(4 - poles))
      zpk2sos    ('nearest', digital) the pole nearest the unit circle takes the zero nearest to it, with that
                 zero's conjugate, or, if that zero is real, the real zero nearest to it besides; the section so
                 made is the LAST, the next pole's the one before it; the gain on the first.
                 Two real poles make a section together (a real pole takes the real pole next nearest the
                 circle); zpk2sos' two special cases (a last lone real pole; one real pole and one real zero left
                 with a complex pole in hand) are followed as its source has them.
    Written for an even count of poles and as many zeros (every band pass of this family). THE CHECK
    of the tool test: at either edge of the stop band the product of the sections has the modulus 10^(-rs/20)."""
    if settings.get("btype") != "bandpass" or settings.get("output") != "sos" or set(settings) - {
            "N", "rs", "Wn", "btype", "output"}:
        raise NotReached("cheby2: written for the band pass in second order sections")
    N, rs = int(settings["N"]), _mpq(Fraction(settings["rs"]))
    eps = 1 / sqrt(mpf(10) ** (rs / 10) - 1)
    mu = mp.asinh(1 / eps) / N
    zeros = [1j / mp.sin(m * mp.pi / (2 * N)) for m in range(-N + 1, N, 2) if m != 0]
    poles = []
    for m in range(-N + 1, N, 2):
        p = -mp.expjpi(mpf(m) / (2 * N))
        poles.append(1 / mpc(mp.sinh(mu) * mp.re(p), mp.cosh(mu) * mp.im(p)))
    gain = mp.re(mp.fprod(-p for p in poles) / mp.fprod(-z for z in zeros))
    low, high = (4 * mp.tan(mp.pi * _mpq(Fraction(w)) / 2) for w in settings["Wn"])
    bw, wo2 = high - low, low * high
    degree = len(poles) - len(zeros)

    def band(roots):
        half = [r * bw / 2 for r in roots]
        return [r + sqrt(r * r - wo2) for r in half] + [r - sqrt(r * r - wo2) for r in half]

    zeros, poles, gain = band(zeros) + [mpc(0)] * degree, band(poles), gain * bw ** degree
    degree = len(poles) - len(zeros)
    gain *= mp.re(mp.fprod(4 - z for z in zeros) / mp.fprod(4 - p for p in poles))
    zeros = [(4 + z) / (4 - z) for z in zeros] + [mpc(-1)] * degree
    poles = [(4 + p) / (4 - p) for p in poles]
    tiny = mpf(10) ** -(mp.dps - 10)
    real = lambda v: abs(mp.im(v)) <= tiny * max(abs(v), 1)  # noqa: E731
    if len(poles) % 2 or len(poles) != len(zeros):
        raise NotReached("cheby2: the sections are written for an even count of poles and as many zeros")
    # zpk2sos' own lists: one of each conjugate pair, and the real roots (a wide band's middle pole of an odd order
    # goes to TWO REAL poles: at 1e-4 .. 0.9 of Nyquist the first version stopped at them, run 6)
    poles = [p for p in poles if not real(p) and mp.im(p) > 0] + [mpc(mp.re(p), 0) for p in poles if real(p)]
    zeros = [z for z in zeros if not real(z) and mp.im(z) > 0] + [mpc(mp.re(z), 0) for z in zeros if real(z)]
    worst = lambda p: abs(1 - abs(p))  # noqa: E731
    sections = []

    def take(pool, pole, kind):
        """zpk2sos' _nearest_real_complex_idx: the root of the pool nearest the pole, of the kind asked."""
        fit = [z for z in pool if kind == "any" or real(z) == (kind == "real")]
        if not fit:
            raise NotReached("cheby2: no %s zero is left for a pole" % kind)
        chosen = min(fit, key=lambda z: abs(z - pole))
        pool.remove(chosen)
        return chosen

    def pair(first, second=None):
        """[1, -(sum), product] of a conjugate pair (second None) or of two real roots."""
        if second is None:
            return [mpf(1), -2 * mp.re(first), abs(first) ** 2]
        return [mpf(1), -(mp.re(first) + mp.re(second)), mp.re(first) * mp.re(second)]

    while poles:
        pole = min(poles, key=worst)
        poles.remove(pole)
        real_poles = [p for p in poles if real(p)]
        if real(pole) and not real_poles:  # zpk2sos' case 1: the last real pole, with a real zero and a root at 0
            top, below = pair(take(zeros, pole, "real"), mpc(0)), pair(pole, mpc(0))
        elif (len(poles) + 1 == len(zeros) and not real(pole) and len(real_poles) == 1
              and sum(1 for z in zeros if real(z)) == 1):  # its case 2: a complex zero must go to this pole
            top, below = pair(take(zeros, pole, "complex")), pair(pole)
        else:
            if real(pole):  # two real poles make a section: the next nearest the unit circle
                other = min(real_poles, key=worst)
                poles.remove(other)
                below = pair(pole, other)
            else:
                below = pair(pole)
            first = take(zeros, pole, "any")
            top = pair(first, take(zeros, pole, "real")) if real(first) else pair(first)
        sections.append(top + below)
    if zeros:
        raise NotReached("cheby2: zeros left without a pole")
    sections.reverse()
    sections[0][:3] = [gain * v for v in sections[0][:3]]
    return {"sos": sections}


WHOLE["signal.cheby2"] = _mp_rows(_cheby2_sos)


# ---- the SciPy calls of the interpolate / signal rows whose names are this library's --------------------------------------
def _scipy_calls():
    import numpy as np
    from scipy import interpolate as si, signal as ss

    def spline_c(x, y, **kw):
        return {"c": si.CubicSpline(x, y, bc_type=kw.get("bc_type", "not-a-knot")).c}

    def c2d(s0, s1, s2, dt, method="zoh"):
        out = ss.cont2discrete((np.asarray(s0, float), np.asarray(s1, float), float(np.ravel(s2)[0])), dt, method=method)
        return {"gain": [out[2]]}

    def ellip_k(fn):
        return lambda **kw: {"k": fn(**kw)[2]}

    def bary_der(xi, yi, x, der):
        return {"y": si.BarycentricInterpolator(xi, yi).derivatives(x, der=der)}

    def splprep(x, u, s, **ends):  # ub, ue: SciPy's own names (the first version took neither and gave c alone)
        knots, coefficients, _ = si.splprep(list(x), u=u, s=s, **ends)[0]
        return {"t": knots, "c": coefficients}

    def make_splprep(x, **kw):
        spline, _ = si.make_splprep(list(x), **kw)
        return {"t": spline.t, "c": np.asarray(spline.c).T}

    def bode(s0, s1, s2, s3, w):  # the row gives the system by its states: SciPy's bode takes them as one tuple
        _, mag, phase = ss.bode((s0, s1, s2, s3), w=w)
        return {"mag": mag, "phase": phase}

    def system_to_tf(A, B, C, D):
        num, den = ss.ss2tf(A, B, C, D)
        return {"num": np.trim_zeros(num[0], "f"), "den": den}

    def rect(x, y, z, s):
        return {"c": si.RectBivariateSpline(x, y, z, s=s).get_coeffs()}

    def bispl(x, y, z, **kw):
        kw.pop("full_output", None)  # (the row asks for it itself, for fp)
        tck, fp, _, _ = si.bisplrep(x, y, z, full_output=1, **kw)
        return {"c": tck[2], "fp": fp}

    def butter(**kw):
        out = ss.butter(**kw)
        return {"sos": out} if kw.get("output") == "sos" else {"b": out[0], "a": out[1]}

    return {
        "interpolate.barycentric_derivatives": bary_der,
        "interpolate.floater_hormann_weights": lambda points, d: {
            "wi": si.FloaterHormannInterpolator(points, np.zeros(len(points)), d=d).weights},
        "interpolate.pade": lambda an, m: dict(zip(("p", "q"), (poly.coeffs for poly in si.pade(an, m)))),
        "interpolate.cubic_spline": spline_c,
        "interpolate.akima1d_interpolator": lambda x, y: {"c": si.Akima1DInterpolator(x, y).c},
        "interpolate.make_interp_spline": lambda x, y, **kw: {"c": si.make_interp_spline(x, y, **kw).c},
        "interpolate.make_splrep": lambda x, y, **kw: {"c": si.make_splrep(x, y, **kw).c},
        "interpolate.splprep": splprep,
        "interpolate.make_splprep": make_splprep,
        "interpolate.linear_nd_interpolator": lambda points, values, xi: {
            "y": si.LinearNDInterpolator(points, values)(xi)},
        "interpolate.rbf": lambda args, xi, **kw: {"f": si.Rbf(*args, **kw)(*xi)},
        "interpolate.bivariate_spline_integral": lambda tx, ty, c, xa, xb, ya, yb, kx, ky: {
            "integral": si.dblint(xa, xb, ya, yb, (tx, ty, c, kx, ky))},
        "signal.bode": bode, "signal.system_to_tf": system_to_tf,
        "interpolate.univariate_spline_fit": lambda x, y, s: {"residual": si.UnivariateSpline(x, y, s=s).get_residual()},
        "interpolate.ppoly_integrate": lambda c, x, a, b: {"integral": si.PPoly(c, x).integrate(a, b)},
        "interpolate.rect_bivariate_spline_fit": rect,
        "interpolate.bisplrep": bispl,
        "interpolate.griddata": lambda points, values, xi, method: {"y": si.griddata(points, values, xi, method=method)},
        "signal.ellipap": ellip_k(ss.ellipap), "signal.besselap": ellip_k(ss.besselap),
        "signal.cheb1ap": ellip_k(ss.cheb1ap), "signal.butter": butter,
        "signal.cheby2": lambda **kw: {"sos": ss.cheby2(**kw)},
        "signal.buttord": lambda **kw: {"wn": ss.buttord(**kw)[1]},
        "signal.ss2tf": lambda A, B, C, D: dict(zip(("num", "den"), ss.ss2tf(A, B, C, D))),
        "signal.cont2discrete": c2d,
        "signal.invres": lambda r, p, k, **kw: dict(zip(("b", "a"), ss.invres(r, p, k, **kw))),
        "signal.closest_STFT_dual_window": lambda win, hop: dict(
            zip(("dual_win", "alpha"), ss.closest_STFT_dual_window(np.asarray(win, float), hop))),
    }


#: rows with no definition written here: SciPy's value is shown in the report and the answer is left unfilled
NO_SCIPY = {"interpolate.aaa_evaluate": "this library's evaluation of given weights: SciPy has no call of it"}
#: why a function has no form here (none is left: lane w832d wrote cheby2's sections and the dual window's steps)
NO_FORM = {}
