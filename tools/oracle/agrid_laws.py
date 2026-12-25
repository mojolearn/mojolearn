# SPDX-License-Identifier: Apache-2.0
"""THE TABLE OF THE CONTINUOUS LAWS for tools/oracle/fill_accuracy_grid.py (lane w832): each law of the accuracy grid
as scipy.stats' docstring states it, written in mpmath, so that a reader can hold every row against SciPy's
documentation. A row is

    law(name, doc=<the docstring's line>, support=.., pdf=.., cdf=.., sf=.., tails=.., corners=.., ...)

  pdf      the standardized density f(x; shapes), from the docstring's formula
  cdf, sf  each tail by ITS OWN closed form (erfc, gammainc, betainc, expm1, atan2, ..), never 1 less the other
           except where the row's note says the complement is the law's only closed form; a row without them is
           integrated: the density over that tail's own side (agrid_core.auto_quad)
  tails    (b_down, b_up): the order from which the moments of that tail diverge (inf: every moment exists)
  corners  points where the density is not analytic (the integrals are cut there)
  pdf_end  the density at the distance d from a finite end of the support, for a law whose mass sits closer to an
           end than a difference from it can tell (beta's (1 - x)^(b - 1) at b = 0.001)
  tail_end the tails at the distance d from a finite end of the support, (which, side, d, shapes) -> the value or None
           (None: this end has no form of its own). A quantile is the root of a tail in the logarithm of that
           distance; x = end -+ d has lost d long before a tail of 1e-300 is reached (genpareto at c = -1000: d is
           1e-300003), and a form in x then raises a negative rounding to a fractional power (lane w832b)
  sym      the standardized law is symmetric about 0 (its median, mean and skewness are 0 exactly)
  open     SciPy masks the support's ends (its _open_support_mask): density 0 at an end
  direct   the forms are sums or integrals of one sign and are worked once, not at rising precision
  q_own    the law's own quantile at parameters where the root of a tail in the piece's variable is not the way
           (a gamma law of shape 1e10: the root is taken in the law's standard deviations from its mean)
  stats    the closed (mean, variance, skewness, excess kurtosis) of a law whose raw moments would cancel
  raw      the closed raw moments E X^n, n = 1 .. 4 (RAW below); entropy: the closed differential entropy (ENTROPY)
  moderate the shape values at which `raw` and `entropy` are held against an integral (by default each shape's size
           brought into [1/2, 6])
  (lane w832d: the rows whose units were over the time limit)
  spread   (centre, width) of the law where its closed moments do not say them: the cut points of an integral and
           the start of a quantile's root are then centre -+ width (1, 4, 12, 40), not six rough quantiles
  pdf_m    the density as ONE sum for the integrals of the moments and the entropy, where the row's own density is
           itself an integral (shapes -> a function of x, or None where the sum is not for these shapes)
  entropy_own   the law's own rule for its entropy (a piecewise polynomial law: Gauss and Legendre's rule piece by
           piece), worked at both of the tool's levels; None: the integral of -f log f
  moments_own   (want, shapes) -> the moments by the law's own forms (exact finite sums, a product of two
           independent factors' moments, the words of a law without them), or None

`Frozen` turns a row and its shape values into the methods the grid reads. Every closed tail is checked against the
density (its numerical derivative) before it is used; a tail that fails the check is integrated instead and the
row's note says so. Nothing here is run by a lane."""
from fractions import Fraction

from mpmath import mp, mpf, mpc
from mpmath.libmp import NoConvergence

from agrid_core import (F, LEVEL, NotReached, Piece, agree, auto_quad, level_digits, panel_sum, solve_up, stable,
                        to_fraction)
from agrid_forms import (beta_big, ks2_matrix, lbk, lbk_const, nct_density, norm_start, stable_sym_density,
                         temme_tail)

LAWS = {}
_ALL = (mp.inf, mp.inf)


def _moderate(**shapes):
    """The shape values with each size brought into [1/2, 6]: where a closed moment is held against its integral."""
    out = {}
    for key, value in shapes.items():
        size = abs(value)
        if size > 6:
            value = 6 * mp.sign(value)
        elif 0 < size < mpf(1) / 2:
            value = mp.sign(value) / 2
        out[key] = value
    return out


class Law:
    def __init__(self, doc, pdf, support=None, cdf=None, sf=None, tails=None, corners=None, pdf_end=None, sym=None,
                 open=False, direct=False, hints=None, scan=True, raw=None, note="", tail_end=None,
                 entropy=None, moderate=None, q_own=None, stats=None, spread=None, pdf_m=None, entropy_own=None,
                 moments_own=None, fourth_inf=False):
        self.doc, self.pdf, self.cdf, self.sf, self.pdf_end = doc, pdf, cdf, sf, pdf_end
        #: the excess kurtosis where the fourth moment diverges beside a variance that exists is +inf, its own value, and
        #: not the rows' word for a moment without one (Student's law: lane w866; the product and SciPy answer inf there)
        self.fourth_inf = fourth_inf
        self.spread, self.pdf_m, self.entropy_own, self.moments_own = spread, pdf_m, entropy_own, moments_own
        #: q_own(q, upper, **shapes): the law's own quantile where it has one (None: the root of its tail in the
        #: piece's variable); stats(**shapes): its closed (mean, variance, skewness, excess kurtosis)
        self.q_own, self.stats = q_own, stats
        self.support = support or (lambda **s: (mpf(0), mp.inf))
        self.tails = tails or (lambda **s: _ALL)
        self.corners = corners or (lambda **s: [])
        self.hints = hints or (lambda **s: [])
        self.sym = sym or (lambda **s: False)
        self.open, self.direct, self.scan, self.raw, self.note = open, direct, scan, raw, note
        self.tail_end, self.entropy, self.moderate = tail_end, entropy, moderate or _moderate


def law(name, **row):
    LAWS[name] = Law(**row)


# ---- the few functions the rows are written in ----------------------------------------------------------------------
log, sqrt, log1p = mp.log, mp.sqrt, mp.log1p
gamma, loggamma, beta_fn = mp.gamma, mp.loggamma, mp.beta
YES = lambda **s: True  # noqa: E731
LINE = lambda **s: (-mp.inf, mp.inf)  # noqa: E731
UNIT = lambda **s: (mpf(0), mpf(1))  # noqa: E731
#: A real argument past 2^BIG_MAG gets its function's limit at once. mpmath's exp of an argument of m bits works in
#: m more bits (it needs that much of log 2): exp(-e^(2^43)) never returns. Every value past this is beyond float64's
#: range in itself and in its logarithm (2^3000 against 2^1024), so the word it becomes is the same.
BIG_MAG = 3000


def _big(t):
    return isinstance(t, mpf) and t != 0 and mp.isfinite(t) and mp.mag(t) > BIG_MAG


def exp(t):
    if _big(t):
        return mp.inf if t > 0 else mpf(0)
    return mp.exp(t)


def expm1(t):
    if _big(t):
        return mp.inf if t > 0 else mpf(-1)
    return mp.expm1(t)


def erfc_far(t, scaled=False):
    """erfc(t) at t >= 2^500, or with `scaled` erfc(t) e^(t^2): (1 - 1/(2 t^2) + 3/(4 t^4) - ..) / (t sqrt(pi)), the
    asymptotic series, whose error is below the first term left out. At such a t the second term is below 2^-1000
    and the sum is ended at a term below 2^-(prec + 8). (mpmath's own erfc forms int(t)^2 * 1.44 as a float there:
    OverflowError from t = 2^512 on; lane w832b.)"""
    total = term = mpf(1)
    floor_ = mpf(2) ** -(mp.prec + 8)
    k = 1
    while abs(term) > floor_ and k < 64:
        term = -term * (2 * k - 1) / (2 * t * t)
        total += term
        k += 1
    lead = total / (t * sqrt(mp.pi))
    return lead if scaled else exp(-t * t) * lead


def erfc(t):
    if _big(t):
        return mpf(0) if t > 0 else mpf(2)
    if isinstance(t, mpf) and t > 0 and mp.mag(t) > 500:
        return erfc_far(t)
    return mp.erfc(t)


def erf(t):
    if _big(t):
        return mpf(1) if t > 0 else mpf(-1)
    return mp.erf(t)


def bessel_i(v, z):
    return mp.inf if _big(z) else mp.besseli(v, z)


def om(x):
    """1 - e^-x"""
    return -expm1(-x)


def phi(z):
    return exp(-z * z / 2) / sqrt(2 * mp.pi)


def Phi(z):
    return erfc(-z / sqrt(2)) / 2


def nmass(lo, hi):
    """P(lo < Z < hi) of a standard normal Z, by the tails on the side both lie on."""
    if lo >= 0:
        return Phi(-lo) - Phi(-hi)
    if hi <= 0:
        return Phi(hi) - Phi(lo)
    return (erf(hi / sqrt(2)) + erf(-lo / sqrt(2))) / 2


def log_upper(z):
    """log(1 - Phi(z)), each side by the tail that is small there: at z = 40 the form log1p(-Phi(z)) has an argument
    that is -1 to any working precision, and two workings of it agree on a wrong number."""
    return log(Phi(-z)) if z > 0 else log1p(-Phi(z))


# ---- the incomplete gamma and beta functions ------------------------------------------------------------------------
#: A shape past this is not given to mpmath's hypergeometric series (some thousands of terms at most; at a = 1e6 it
#: answers NoConvergence, at a huge argument it multiplies integers of millions of bits and does not come back):
#: the tail is then the integral of the law's own density over its own side, which is the tail's definition.
BIG_SHAPE = mpf(10) ** 4


def _held(form, other):
    """`form()`, or `other()` where mpmath's series gives up."""
    try:
        return form()
    except (NoConvergence, ValueError):
        return other()


def _own_tail(dens, lo, hi, x, upper, hints=(), h_end=None):
    return auto_quad(dens, lo, hi, hints=hints, split=LEVEL["split"], h_end=h_end,
                     start=x if upper else None, stop=None if upper else x)


def _gamma_tail(a, x, upper):
    """P(a, x), or Q(a, x) with `upper`, as the integral of t^(a-1) e^-t / Gamma(a) over that tail's own side. The
    exponent's terms are of the size a log a, so the working is that many digits wider."""
    with mp.workdps(mp.dps + 12 + int(max(mp.mag(a), 0) * mpf("0.30103"))):
        const = loggamma(a)
        return +_own_tail(lambda t: exp((a - 1) * log(t) - t - const), 0, mp.inf, x, upper,
                          hints=[a - 1] if a > 1 else [])


def _gamma_far(a, x):
    """Q(a, x) at x > 1e4 >= a: x^(a-1) e^-x / Gamma(a) (1 + (a-1)/x + (a-1)(a-2)/x^2 + ..). While k < a the terms
    are positive and each is below a/x of the one before; past k > a they alternate and fall while k < a + x. The sum
    is ended at a term below 2^-(prec + 8) of it (at a whole a it ends by itself); what is left out is below that
    term times x / (x - a) (the stated bound). No series in x is summed up to x terms."""
    total = term = mpf(1)
    floor_ = mpf(2) ** -(mp.prec + 8)
    for k in range(1, 200001):
        term = term * (a - k) / x
        if term == 0:
            break
        total += term
        if abs(term) <= floor_ * abs(total):
            break
    else:
        raise NotReached("the upper incomplete gamma function's descending sum did not end")
    return exp((a - 1) * log(x) - x - loggamma(a)) * total


def _gamma_big(a, x, upper):
    """P(a, x), or Q(a, x) with `upper`, at a shape past BIG_SHAPE: Temme's uniform expansion (agrid_forms.temme_tail:
    each tail in a form of its own, some milliseconds a value, its error bound there) inside its reach of
    |eta| <= 0.3, which is 30 standard deviations at a = 1e4 and more above; beyond it the integral of the density
    over the tail's own side. (Before lane w832c every value here was that integral, a second or more: a quantile's
    root asked for a hundred of them and did not come back.)"""
    if x <= 0:
        return mpf(1 if upper else 0)
    value = temme_tail(a, x, upper, erfc)
    return _gamma_tail(a, x, upper) if value is None else value


def _gamma_quantile(a, p, upper):
    """(y, t) with P(a, y) = p, or Q(a, y) = p with `upper`, at a shape past BIG_SHAPE, y = a + sqrt(a) t. The root
    is taken in t, the law's standard deviations from its mean (at a = 1e10 the logarithm of the distance to the
    support's end moves by 1e-5 across the whole law), judged on the logarithm of the tail on p's side: a bracket
    out from the normal law's quantile in steps from 1/16, then Illinois' rule, no derivative and no integral a
    step. t is returned beside y: pearson3's variable is t itself, and y - a must not be formed by a difference."""
    small = 2 * p <= 1
    use_upper = upper if small else not upper
    level = log(p) if small else log1p(-p)
    root_a = sqrt(a)
    digits = level_digits()
    start = norm_start(p if small else 1 - p)

    def g(t):
        y = a + root_a * t
        value = _gamma_big(a, y, use_upper)
        gap = (-mp.inf if value <= 0 else log(value)) - level
        return -gap if use_upper else gap

    # The root is asked to the working's digits and two more, so it is taken 15 digits above them: at the working's
    # own precision that width is below one place of t and the bracket could never close (lane w832c's first
    # version: 'a root's bracket did not close in 300 steps'). The expansion answers to 12 digits past the working's.
    with mp.workdps(mp.dps + 15):
        t = solve_up(g, tol_digits=digits + 2, start=start if use_upper else -start, step=mpf(1) / 16,
                     atol=mpf(10) ** -(digits + 2), steps=300, strict=True)
        y = a + root_a * t
    # The root was found on the expansion alone; it is held ONCE against the tail's definition, the integral of the
    # density over that side (not an integral a step: one a quantile).
    held = _gamma_tail(a, y, use_upper)
    if not agree(held, p if small else 1 - p, 1e-14):
        raise NotReached("the gamma law's quantile by Temme's expansion misses the integral of the density: %s "
                         "against %s" % (mp.nstr(held, 20), mp.nstr(p if small else 1 - p, 20)))
    return y, t


def P(a, x):
    """The regularized lower incomplete gamma function. Below x = a + 1 mpmath's series in x (it converges from
    its first term there); from there on 1 less Q, which is at most about 1/2. (mpmath's own lower function at a
    large x sums a series in x up to x terms.)"""
    if _big(x) or x == mp.inf:
        return mpf(1)
    if a > BIG_SHAPE:
        return _gamma_big(a, x, False)
    if x >= a + 1:
        return 1 - Q(a, x)
    return _held(lambda: mp.gammainc(a, 0, x, regularized=True), lambda: _gamma_tail(a, x, False))


def Q(a, x):
    """The regularized upper incomplete gamma function. From x = a + 1 on mpmath's own (past x = 1e4 the descending
    sum); below it 1 less P: Q is not small there (at least about a / 5), and mpmath's upper function at a tiny x
    works in as many more bits as x has below 1 (at x = 1e-300000 it does not come back)."""
    if _big(x) or x == mp.inf:
        return mpf(0)
    if a > BIG_SHAPE:
        return _gamma_big(a, x, True)
    if x < a + 1:
        return 1 - P(a, x)
    if x > BIG_SHAPE:
        return _gamma_far(a, x)
    return _held(lambda: mp.gammainc(a, x, mp.inf, regularized=True), lambda: _gamma_tail(a, x, True))


def _beta_tail(a, b, x):
    """I_x(a, b) as the integral of t^(a-1) (1-t)^(b-1) / B(a, b) over (0, x), the density written in the distance
    to the nearer end."""
    if x <= 0:
        return mpf(0)
    if x >= 1:
        return mpf(1)
    with mp.workdps(mp.dps + 12 + int(max(mp.mag(a), mp.mag(b), 0) * mpf("0.30103"))):
        const = loggamma(a) + loggamma(b) - loggamma(a + b)

        def h_end(piece, side, d):
            if side == 0:
                return exp((a - 1) * log(d) + (b - 1) * log1p(-d) - const)
            return exp((a - 1) * log1p(-d) + (b - 1) * log(d) - const)

        return +_own_tail(lambda t: mpf(0), 0, 1, x, False, h_end=h_end,
                          hints=[(a - 1) / (a + b - 2)] if (a > 1 and b > 1) else [])


def I(a, b, x):  # noqa: E743
    """I_x(a, b). A shape past BIG_SHAPE: the continued fraction on x's side of the law's mean (agrid_forms.beta_big:
    before lane w832c the integral of the density, a second or more a value; a tail of e^-700 beside 1 was then
    worked at 700 digits and a quantile's root did not come back)."""
    if max(a, b) > BIG_SHAPE:
        return beta_big(a, b, x, 1 - x)
    return _held(lambda: mp.betainc(a, b, 0, x, regularized=True), lambda: _beta_tail(a, b, x))


def I2(a, b, z, zc):
    """I_z(a, b) for a caller that has z and zc = 1 - z each in a form of its own (neither made from the other by a
    difference): the incomplete beta function is taken on the side whose argument is below 1/2, the other side is 1
    less it (at a shape past BIG_SHAPE: on the side of the law's mean z is on, by the continued fraction). With one
    argument only, a z that is 1 to the working precision (beta's 1 - x at x = 1e-300, F's
    d2 / (d1 x + d2) at x = 1e-600) answers 1 at every precision the tool tries and two workings agree on it."""
    if max(a, b) > BIG_SHAPE:
        return beta_big(a, b, z, zc)
    if z <= zc:
        return I(a, b, z)
    return 1 - I(b, a, zc)


def acot(x):
    """atan(1 / x) on (0, pi): the Cauchy law's upper tail times pi."""
    return mp.atan2(1, x)


# ---- the laws with one line each ------------------------------------------------------------------------------------
law("norm", doc="f(x) = exp(-x^2/2) / sqrt(2 pi)", support=LINE, sym=YES, pdf=phi, cdf=Phi, sf=lambda x: Phi(-x))
law("expon", doc="f(x) = exp(-x), x >= 0", pdf=lambda x: exp(-x), cdf=om, sf=lambda x: exp(-x))
law("uniform", doc="f(x) = 1 for 0 <= x <= 1", support=UNIT, pdf=lambda x: mpf(1), cdf=lambda x: x,
    sf=lambda x: 1 - x)
law("lognorm", doc="f(x, s) = exp(-log^2(x) / (2 s^2)) / (s x sqrt(2 pi))", open=True,
    pdf=lambda x, s: phi(log(x) / s) / (s * x), cdf=lambda x, s: Phi(log(x) / s), sf=lambda x, s: Phi(-log(x) / s))
law("gibrat", doc="f(x) = exp(-log(x)^2 / 2) / (x sqrt(2 pi))", open=True,
    pdf=lambda x: phi(log(x)) / x, cdf=lambda x: Phi(log(x)), sf=lambda x: Phi(-log(x)))
law("weibull_min", doc="f(x, c) = c x^(c-1) exp(-x^c), x > 0",
    pdf=lambda x, c: c * x ** (c - 1) * exp(-x ** c), cdf=lambda x, c: om(x ** c), sf=lambda x, c: exp(-x ** c))
law("weibull_max", doc="f(x, c) = c (-x)^(c-1) exp(-(-x)^c), x < 0", support=lambda **s: (-mp.inf, mpf(0)),
    pdf=lambda x, c: c * (-x) ** (c - 1) * exp(-(-x) ** c), cdf=lambda x, c: exp(-(-x) ** c),
    sf=lambda x, c: om((-x) ** c))
law("cauchy", doc="f(x) = 1 / (pi (1 + x^2))", support=LINE, sym=YES, tails=lambda **s: (1, 1),
    pdf=lambda x: 1 / (mp.pi * (1 + x * x)), cdf=lambda x: acot(-x) / mp.pi, sf=lambda x: acot(x) / mp.pi)
law("logistic", doc="f(x) = exp(-x) / (1 + exp(-x))^2", support=LINE, sym=YES,
    pdf=lambda x: exp(-abs(x)) / (1 + exp(-abs(x))) ** 2, cdf=lambda x: 1 / (1 + exp(-x)),
    sf=lambda x: 1 / (1 + exp(x)))
law("laplace", doc="f(x) = exp(-|x|) / 2", support=LINE, sym=YES, corners=lambda **s: [0],
    pdf=lambda x: exp(-abs(x)) / 2, cdf=lambda x: exp(x) / 2 if x < 0 else (1 + om(x)) / 2,
    sf=lambda x: exp(-x) / 2 if x > 0 else (1 + om(-x)) / 2)
law("gumbel_r", doc="f(x) = exp(-(x + e^-x))", support=LINE, pdf=lambda x: exp(-(x + exp(-x))),
    cdf=lambda x: exp(-exp(-x)), sf=lambda x: om(exp(-x)))
law("gumbel_l", doc="f(x) = exp(x - e^x)", support=LINE, pdf=lambda x: exp(x - exp(x)),
    cdf=lambda x: om(exp(x)), sf=lambda x: exp(-exp(x)))


def _gev_t(x, c):
    return exp(-x) if c == 0 else (1 - c * x) ** (1 / c)


def _gev_end(which, side, d, c):
    """genextreme at the distance d from its finite end 1 / c, where 1 - c x = |c| d: pdf, cdf or sf."""
    if c == 0 or (side == 1) != (c > 0):
        return None
    t = (abs(c) * d) ** (1 / c)
    if which == "pdf":
        return exp(-t) * (abs(c) * d) ** (1 / c - 1)
    return exp(-t) if which == "cdf" else om(t)


def _gev_raw(n, c):
    """X = (1 - T^c) / c with T a standard exponential: E X^n = c^-n sum_k C(n, k) (-1)^k Gamma(1 + k c)."""
    if c == 0:
        raise NotReached("genextreme at c = 0: the moments are the Gumbel law's, integrated")
    return mp.fsum(mp.binomial(n, k) * (-1) ** k * gamma(1 + k * c) for k in range(n + 1)) / c ** n


law("genextreme", doc="f(x, c) = exp(-(1 - c x)^(1/c)) (1 - c x)^(1/c - 1); c = 0: exp(-exp(-x)) exp(-x); "
    "x <= 1/c if c > 0, x >= 1/c if c < 0",
    support=lambda c: LINE() if c == 0 else ((-mp.inf, 1 / c) if c > 0 else (1 / c, mp.inf)),
    tails=lambda c: (mp.inf, -1 / c if c < 0 else mp.inf),
    pdf=lambda x, c: exp(-x - exp(-x)) if c == 0 else exp(-_gev_t(x, c)) * (1 - c * x) ** (1 / c - 1),
    pdf_end=lambda side, d, c: _gev_end("pdf", side, d, c), tail_end=_gev_end, raw=_gev_raw,
    moderate=lambda c: {"c": max(c, mpf(-1) / 5) if c < 0 else min(c, mpf(2))},
    cdf=lambda x, c: exp(-_gev_t(x, c)), sf=lambda x, c: om(_gev_t(x, c)))
law("pareto", doc="f(x, b) = b / x^(b+1), x >= 1", support=lambda **s: (mpf(1), mp.inf),
    tails=lambda b: (mp.inf, b), pdf=lambda x, b: b * x ** (-b - 1), cdf=lambda x, b: om(b * log(x)),
    sf=lambda x, b: x ** -b)
law("genpareto", doc="f(x, c) = (1 + c x)^(-1 - 1/c); c = 0: exp(-x); x >= 0 if c >= 0, 0 <= x <= -1/c if c < 0",
    support=lambda c: (mpf(0), mp.inf if c >= 0 else -1 / c), tails=lambda c: (mp.inf, 1 / c if c > 0 else mp.inf),
    pdf=lambda x, c: exp(-x) if c == 0 else (1 + c * x) ** (-1 - 1 / c),
    pdf_end=lambda side, d, c: None if side == 0 else (-c * d) ** (-1 - 1 / c),
    tail_end=lambda which, side, d, c: None if (side == 0 or not c < 0) else (
        om(log(-c * d) / c) if which == "cdf" else (-c * d) ** (-1 / c)),
    cdf=lambda x, c: om(x) if c == 0 else om(log1p(c * x) / c),
    sf=lambda x, c: exp(-x) if c == 0 else (1 + c * x) ** (-1 / c))
law("rayleigh", doc="f(x) = x exp(-x^2/2), x >= 0", open=True, pdf=lambda x: x * exp(-x * x / 2),
    cdf=lambda x: om(x * x / 2), sf=lambda x: exp(-x * x / 2))
law("invgamma", doc="f(x, a) = x^(-a-1) exp(-1/x) / Gamma(a)", open=True, tails=lambda a: (mp.inf, a),
    pdf=lambda x, a: exp((-a - 1) * log(x) - 1 / x - loggamma(a)), cdf=lambda x, a: Q(a, 1 / x),
    sf=lambda x, a: P(a, 1 / x))


def _ig_cdf(x, mu):
    return Phi((x / mu - 1) / sqrt(x)) + exp(2 / mu) * Phi(-(x / mu + 1) / sqrt(x))


def _ig_sf(x, mu):
    return Phi(-(x / mu - 1) / sqrt(x)) - exp(2 / mu) * Phi(-(x / mu + 1) / sqrt(x))


_IG = "f(x; mu) = exp(-(x - mu)^2 / (2 mu^2 x)) / sqrt(2 pi x^3)"
law("invgauss", doc=_IG, open=True, pdf=lambda x, mu: exp(-(x - mu) ** 2 / (2 * mu * mu * x)) / sqrt(2 * mp.pi * x ** 3),
    cdf=_ig_cdf, sf=_ig_sf, note="sf: Shuster's two terms, a difference, worked at rising precision")
law("wald", doc="f(x) = exp(-(x - 1)^2 / (2 x)) / sqrt(2 pi x^3)", open=True,
    pdf=lambda x: exp(-(x - 1) ** 2 / (2 * x)) / sqrt(2 * mp.pi * x ** 3), cdf=lambda x: _ig_cdf(x, mpf(1)),
    sf=lambda x: _ig_sf(x, mpf(1)))
law("recipinvgauss", doc="f(x, mu) = exp(-(1 - mu x)^2 / (2 mu^2 x)) / sqrt(2 pi x)",
    pdf=lambda x, mu: exp(-(1 - mu * x) ** 2 / (2 * mu * mu * x)) / sqrt(2 * mp.pi * x),
    cdf=lambda x, mu: _ig_sf(1 / x, mu), sf=lambda x, mu: _ig_cdf(1 / x, mu),
    note="1 / X is invgauss(mu): each tail is the other tail of that law at 1 / x")
law("halfnorm", doc="f(x) = sqrt(2/pi) exp(-x^2/2), x >= 0", pdf=lambda x: sqrt(2 / mp.pi) * exp(-x * x / 2),
    cdf=lambda x: erf(x / sqrt(2)), sf=lambda x: erfc(x / sqrt(2)))
law("halfcauchy", doc="f(x) = 2 / (pi (1 + x^2)), x >= 0", tails=lambda **s: (mp.inf, 1),
    pdf=lambda x: 2 / (mp.pi * (1 + x * x)), cdf=lambda x: 2 * mp.atan(x) / mp.pi, sf=lambda x: 2 * acot(x) / mp.pi)
law("truncnorm", doc="the normal law cut to a <= x <= b: f(x) = phi(x) / (Phi(b) - Phi(a))",
    support=lambda a, b: (a, b), pdf=lambda x, a, b: phi(x) / nmass(a, b),
    cdf=lambda x, a, b: nmass(a, x) / nmass(a, b), sf=lambda x, a, b: nmass(x, b) / nmass(a, b))
law("triang", doc="up from 0 to the mode c, down from c to 1 (the docstring's words): f = 2x/c, 2(1-x)/(1-c)",
    support=UNIT, corners=lambda c: [c],
    pdf=lambda x, c: 2 * x / c if x < c else (2 * x if c == 1 else 2 * (1 - x) / (1 - c)),
    cdf=lambda x, c: x * x / c if x < c else (x * x if c == 1 else 1 - (1 - x) ** 2 / (1 - c)),
    sf=lambda x, c: (c - x * x) / c if x < c else (1 - x * x if c == 1 else (1 - x) ** 2 / (1 - c)))
law("powerlaw", doc="f(x, a) = a x^(a-1), 0 <= x <= 1", support=UNIT, pdf=lambda x, a: a * x ** (a - 1),
    cdf=lambda x, a: x ** a, sf=lambda x, a: om(-a * log(x)))
law("loggamma", doc="f(x, c) = exp(c x - exp(x)) / Gamma(c)", support=LINE,
    pdf=lambda x, c: exp(c * x - exp(x) - loggamma(c)), cdf=lambda x, c: P(c, exp(x)), sf=lambda x, c: Q(c, exp(x)))
law("fisk", doc="f(x, c) = c x^(c-1) / (1 + x^c)^2", tails=lambda c: (mp.inf, c),
    pdf=lambda x, c: c * x ** (c - 1) / (1 + x ** c) ** 2, cdf=lambda x, c: 1 / (1 + x ** -c),
    sf=lambda x, c: 1 / (1 + x ** c))
law("maxwell", doc="f(x) = sqrt(2/pi) x^2 exp(-x^2/2)", pdf=lambda x: sqrt(2 / mp.pi) * x * x * exp(-x * x / 2),
    cdf=lambda x: P(mpf(3) / 2, x * x / 2), sf=lambda x: Q(mpf(3) / 2, x * x / 2))
law("chi", doc="f(x, k) = x^(k-1) exp(-x^2/2) / (2^(k/2-1) Gamma(k/2))",
    pdf=lambda x, df: exp((df - 1) * log(x) - x * x / 2 - (df / 2 - 1) * log(2) - loggamma(df / 2)),
    cdf=lambda x, df: P(df / 2, x * x / 2), sf=lambda x, df: Q(df / 2, x * x / 2))
law("chi2", doc="f(x, k) = x^(k/2-1) exp(-x/2) / (2^(k/2) Gamma(k/2))",
    pdf=lambda x, df: exp((df / 2 - 1) * log(x) - x / 2 - (df / 2) * log(2) - loggamma(df / 2)),
    cdf=lambda x, df: P(df / 2, x / 2), sf=lambda x, df: Q(df / 2, x / 2))
law("gamma", doc="f(x, a) = x^(a-1) e^-x / Gamma(a)", pdf=lambda x, a: exp((a - 1) * log(x) - x - loggamma(a)),
    cdf=lambda x, a: P(a, x), sf=lambda x, a: Q(a, x),
    q_own=lambda q, upper, a: _gamma_quantile(a, q, upper)[0] if a > BIG_SHAPE else None)
law("exponweib", doc="f(x, a, c) = a c [1 - exp(-x^c)]^(a-1) exp(-x^c) x^(c-1); F = [1 - exp(-x^c)]^a",
    pdf=lambda x, a, c: a * c * om(x ** c) ** (a - 1) * exp(-x ** c) * x ** (c - 1),
    cdf=lambda x, a, c: om(x ** c) ** a, sf=lambda x, a, c: om(-a * log(om(x ** c))))
law("exponpow", doc="f(x, b) = b x^(b-1) exp(1 + x^b - exp(x^b))",
    pdf=lambda x, b: b * x ** (b - 1) * exp(x ** b - expm1(x ** b)), cdf=lambda x, b: om(expm1(x ** b)),
    sf=lambda x, b: exp(-expm1(x ** b)))
law("gompertz", doc="f(x, c) = c exp(x) exp(-c (e^x - 1))", pdf=lambda x, c: c * exp(x - c * expm1(x)),
    cdf=lambda x, c: om(c * expm1(x)), sf=lambda x, c: exp(-c * expm1(x)))
law("loglaplace", doc="f(x, c) = c/2 x^(c-1) for 0 < x < 1, c/2 x^(-c-1) for x >= 1", corners=lambda c: [1],
    tails=lambda c: (mp.inf, c), pdf=lambda x, c: c / 2 * (x ** (c - 1) if x < 1 else x ** (-c - 1)),
    cdf=lambda x, c: x ** c / 2 if x < 1 else (1 + om(c * log(x))) / 2,
    sf=lambda x, c: x ** -c / 2 if x >= 1 else (1 + om(-c * log(x))) / 2)


def _vm_hints(kappa):
    w = min(mpf(1), 1 / sqrt(kappa))
    return [0] + [s * j * w for j in (1, 4, 12, 40) for s in (1, -1)]


_VM = dict(doc="f(x, kappa) = exp(kappa cos(x)) / (2 pi I_0(kappa)), -pi <= x <= pi",
           support=lambda **s: (-mp.pi, +mp.pi), sym=YES, hints=_vm_hints,
           pdf=lambda x, kappa: exp(kappa * (mp.cos(x) - 1)) / (2 * mp.pi * mp.besseli(0, kappa) * exp(-kappa)))
law("vonmises", **_VM)
law("vonmises_line", **_VM)
law("t", doc="f(x, nu) = Gamma((nu+1)/2) / (sqrt(pi nu) Gamma(nu/2)) (1 + x^2/nu)^(-(nu+1)/2)", support=LINE, sym=YES,
    tails=lambda df: (df, df), fourth_inf=True,
    pdf=lambda x, df: exp(loggamma((df + 1) / 2) - loggamma(df / 2) - log(mp.pi * df) / 2
                          - (df + 1) / 2 * log1p(x * x / df)),
    cdf=lambda x, df: I(df / 2, mpf(1) / 2, df / (df + x * x)) / 2 if x < 0
    else 1 - I(df / 2, mpf(1) / 2, df / (df + x * x)) / 2,
    sf=lambda x, df: I(df / 2, mpf(1) / 2, df / (df + x * x)) / 2 if x > 0
    else 1 - I(df / 2, mpf(1) / 2, df / (df + x * x)) / 2,
    note="the tail on the far side of 0 is half the incomplete beta; the near side is 1 less a number below 1/2")
law("beta", doc="f(x, a, b) = Gamma(a+b) x^(a-1) (1-x)^(b-1) / (Gamma(a) Gamma(b))", support=UNIT,
    pdf=lambda x, a, b: x ** (a - 1) * (1 - x) ** (b - 1) / beta_fn(a, b),
    pdf_end=lambda side, d, a, b: (d ** (a - 1) * (1 - d) ** (b - 1) if side == 0
                                   else (1 - d) ** (a - 1) * d ** (b - 1)) / beta_fn(a, b),
    tail_end=lambda which, side, d, a, b: None if side == 0 else (
        I2(a, b, 1 - d, d) if which == "cdf" else I2(b, a, d, 1 - d)),
    cdf=lambda x, a, b: I2(a, b, x, 1 - x), sf=lambda x, a, b: I2(b, a, 1 - x, x),
    note="each tail is the incomplete beta function on the side whose argument is below 1/2 (I2)")
law("betaprime", doc="f(x, a, b) = x^(a-1) (1+x)^(-a-b) / beta(a, b)", open=True, tails=lambda a, b: (mp.inf, b),
    pdf=lambda x, a, b: x ** (a - 1) * (1 + x) ** (-a - b) / beta_fn(a, b),
    cdf=lambda x, a, b: I2(a, b, x / (1 + x), 1 / (1 + x)), sf=lambda x, a, b: I2(b, a, 1 / (1 + x), x / (1 + x)))
law("f", doc="f(x, d1, d2) = d2^(d2/2) d1^(d1/2) x^(d1/2-1) / ((d2 + d1 x)^((d1+d2)/2) B(d1/2, d2/2))",
    tails=lambda dfn, dfd: (mp.inf, dfd / 2),
    pdf=lambda x, dfn, dfd: exp(dfd / 2 * log(dfd) + dfn / 2 * log(dfn) + (dfn / 2 - 1) * log(x)
                                - (dfn + dfd) / 2 * log(dfd + dfn * x) - mp.log(beta_fn(dfn / 2, dfd / 2))),
    cdf=lambda x, dfn, dfd: I2(dfn / 2, dfd / 2, dfn * x / (dfn * x + dfd), dfd / (dfn * x + dfd)),
    sf=lambda x, dfn, dfd: I2(dfd / 2, dfn / 2, dfd / (dfn * x + dfd), dfn * x / (dfn * x + dfd)))
law("alpha", doc="f(x, a) = exp(-(a - 1/x)^2 / 2) / (x^2 Phi(a) sqrt(2 pi))", open=True, tails=lambda a: (mp.inf, 1),
    pdf=lambda x, a: phi(a - 1 / x) / (x * x * Phi(a)), cdf=lambda x, a: Phi(a - 1 / x) / Phi(a),
    sf=lambda x, a: nmass(a - 1 / x, a) / Phi(a))
law("anglit", doc="f(x) = cos(2x), -pi/4 <= x <= pi/4", support=lambda **s: (-mp.pi / 4, mp.pi / 4), sym=YES,
    pdf=lambda x: mp.cos(2 * x), cdf=lambda x: mp.sin(x + mp.pi / 4) ** 2, sf=lambda x: mp.sin(mp.pi / 4 - x) ** 2,
    pdf_end=lambda side, d: mp.sin(2 * d),
    tail_end=lambda which, side, d: mp.sin(d) ** 2 if (which == "cdf") == (side == 0) else mp.cos(d) ** 2,
    note="at the distance d from an end the density is sin(2d) and the tail on that side sin(d)^2")
law("arcsine", doc="f(x) = 1 / (pi sqrt(x (1-x))), 0 < x < 1", support=UNIT,
    pdf=lambda x: 1 / (mp.pi * sqrt(x * (1 - x))), cdf=lambda x: 2 * mp.asin(sqrt(x)) / mp.pi,
    sf=lambda x: 2 * mp.asin(sqrt(1 - x)) / mp.pi)


def _psi(chi):
    """argus' Psi(chi) = Phi(chi) - chi phi(chi) - 1/2, which is half the chi-square law of 3 degrees' cdf at chi^2."""
    return P(mpf(3) / 2, chi * chi / 2) / 2


law("argus", doc="f(x, chi) = chi^3 / (sqrt(2 pi) Psi(chi)) x sqrt(1-x^2) exp(-chi^2 (1-x^2)/2), "
    "Psi(chi) = Phi(chi) - chi phi(chi) - 1/2", support=UNIT,
    pdf=lambda x, chi: chi ** 3 / (sqrt(2 * mp.pi) * _psi(chi)) * x * sqrt(1 - x * x) * exp(-chi * chi * (1 - x * x) / 2),
    cdf=lambda x, chi: mp.gammainc(mpf(3) / 2, chi * chi * (1 - x * x) / 2, chi * chi / 2) / mp.gammainc(
        mpf(3) / 2, 0, chi * chi / 2),
    sf=lambda x, chi: _psi(chi * sqrt(1 - x * x)) / _psi(chi))
law("bradford", doc="f(x, c) = c / (log(1+c) (1+cx)), 0 <= x <= 1", support=UNIT,
    pdf=lambda x, c: c / (log1p(c) * (1 + c * x)), cdf=lambda x, c: log1p(c * x) / log1p(c),
    sf=lambda x, c: log1p(c * (1 - x) / (1 + c * x)) / log1p(c))
law("burr", doc="f(x; c, d) = c d x^(-c-1) / (1 + x^-c)^(d+1)", tails=lambda c, d: (mp.inf, c),
    pdf=lambda x, c, d: c * d * x ** (-c - 1) / (1 + x ** -c) ** (d + 1), cdf=lambda x, c, d: (1 + x ** -c) ** -d,
    sf=lambda x, c, d: om(d * log1p(x ** -c)))
law("burr12", doc="f(x; c, d) = c d x^(c-1) / (1 + x^c)^(d+1)", tails=lambda c, d: (mp.inf, c * d),
    pdf=lambda x, c, d: c * d * x ** (c - 1) / (1 + x ** c) ** (d + 1), cdf=lambda x, c, d: om(d * log1p(x ** c)),
    sf=lambda x, c, d: (1 + x ** c) ** -d)
law("cosine", doc="f(x) = (1 + cos(x)) / (2 pi), -pi <= x <= pi", support=lambda **s: (-mp.pi, +mp.pi), sym=YES,
    pdf=lambda x: (1 + mp.cos(x)) / (2 * mp.pi), cdf=lambda x: (mp.pi + x + mp.sin(x)) / (2 * mp.pi),
    sf=lambda x: (mp.pi - x - mp.sin(x)) / (2 * mp.pi),
    pdf_end=lambda side, d: mp.sin(d / 2) ** 2 / mp.pi,
    tail_end=lambda which, side, d: (d - mp.sin(d)) / (2 * mp.pi) if (which == "cdf") == (side == 0)
    else (2 * mp.pi - d + mp.sin(d)) / (2 * mp.pi),
    note="at the distance d from an end the density is sin(d/2)^2 / pi and the tail on that side (d - sin d) / (2 pi)")


def _cb(beta, m):
    """crystalball's (N, A, B, C): C the power piece's mass over N, sqrt(2 pi) Phi(beta) the normal piece's."""
    A = (m / beta) ** m * exp(-beta * beta / 2)
    B = m / beta - beta
    C = m / beta / (m - 1) * exp(-beta * beta / 2)
    return 1 / (C + sqrt(2 * mp.pi) * Phi(beta)), A, B, C


def _cb_cdf(x, beta, m):
    N, A, B, C = _cb(beta, m)
    if x <= -beta:
        return N * A * (B - x) ** (1 - m) / (m - 1)
    return N * (C + sqrt(2 * mp.pi) * nmass(-beta, x))


def _cb_sf(x, beta, m):
    N, A, B, C = _cb(beta, m)
    if x > -beta:
        return N * sqrt(2 * mp.pi) * Phi(-x)
    return N * (A / (m - 1) * ((B + beta) ** (1 - m) - (B - x) ** (1 - m)) + sqrt(2 * mp.pi) * Phi(beta))


law("crystalball", doc="f = N exp(-x^2/2) for x > -beta, N A (B - x)^-m for x <= -beta, A = (m/|beta|)^m "
    "exp(-beta^2/2), B = m/|beta| - |beta|", support=LINE, corners=lambda beta, m: [-beta],
    tails=lambda beta, m: (m - 1, mp.inf),
    pdf=lambda x, beta, m: _cb(beta, m)[0] * (exp(-x * x / 2) if x > -beta else _cb(beta, m)[1] * (
        _cb(beta, m)[2] - x) ** -m),
    cdf=_cb_cdf, sf=_cb_sf)


def _dgamma_quantile(q, upper, a):
    """|X| is a gamma variable and each side carries half: below the median the quantile is -y, above it +y, with
    Q(a, y) = 2 min(q, 1 - q) (both formed exactly from a binary64 q); the upper quantile is the mirror."""
    if not a > BIG_SHAPE:
        return None
    low = 2 * q <= 1
    y = _gamma_quantile(a, 2 * q if low else 2 * (1 - q), True)[0]
    return -y if low != upper else y


law("dgamma", doc="f(x, a) = |x|^(a-1) exp(-|x|) / (2 Gamma(a))", support=LINE, sym=YES, corners=lambda a: [0],
    pdf=lambda x, a: abs(x) ** (a - 1) * exp(-abs(x)) / (2 * gamma(a)) if a < 1e5
    else exp((a - 1) * log(abs(x)) - abs(x) - loggamma(a)) / 2 if x != 0 else mpf(0),
    cdf=lambda x, a: Q(a, -x) / 2 if x < 0 else (1 + P(a, x)) / 2,
    sf=lambda x, a: Q(a, x) / 2 if x > 0 else (1 + P(a, -x)) / 2, q_own=_dgamma_quantile)
law("dweibull", doc="f(x, c) = c/2 |x|^(c-1) exp(-|x|^c)", support=LINE, sym=YES, corners=lambda c: [0],
    pdf=lambda x, c: c / 2 * abs(x) ** (c - 1) * exp(-abs(x) ** c),
    cdf=lambda x, c: exp(-(-x) ** c) / 2 if x < 0 else (1 + om(x ** c)) / 2,
    sf=lambda x, c: exp(-x ** c) / 2 if x > 0 else (1 + om((-x) ** c)) / 2)


def _en(x, K):
    return exp(1 / (2 * K * K) - x / K) * Phi(x - 1 / K)


law("exponnorm", doc="f(x, K) = exp(1/(2K^2) - x/K) erfc(-(x - 1/K)/sqrt(2)) / (2K)", support=LINE,
    pdf=lambda x, K: _en(x, K) / K, cdf=lambda x, K: Phi(x) - _en(x, K), sf=lambda x, K: Phi(-x) + _en(x, K),
    note="cdf: the normal's less the exponential's share, a difference, worked at rising precision")
law("fatiguelife", doc="f(x, c) = (x+1) / (2c sqrt(2 pi x^3)) exp(-(x-1)^2 / (2 x c^2))", open=True,
    pdf=lambda x, c: (x + 1) / (2 * c * sqrt(2 * mp.pi * x ** 3)) * exp(-(x - 1) ** 2 / (2 * x * c * c)),
    cdf=lambda x, c: Phi((sqrt(x) - 1 / sqrt(x)) / c), sf=lambda x, c: Phi(-(sqrt(x) - 1 / sqrt(x)) / c))
law("foldcauchy", doc="f(x, c) = 1/(pi (1+(x-c)^2)) + 1/(pi (1+(x+c)^2)), x >= 0", tails=lambda c: (mp.inf, 1),
    pdf=lambda x, c: (1 / (1 + (x - c) ** 2) + 1 / (1 + (x + c) ** 2)) / mp.pi,
    cdf=lambda x, c: (mp.atan(x - c) + mp.atan(x + c)) / mp.pi, sf=lambda x, c: (acot(x - c) + acot(x + c)) / mp.pi)
law("foldnorm", doc="f(x, c) = sqrt(2/pi) cosh(c x) exp(-(x^2+c^2)/2), x >= 0",
    pdf=lambda x, c: phi(x - c) + phi(x + c), cdf=lambda x, c: nmass(-x - c, x - c),
    sf=lambda x, c: Phi(c - x) + Phi(-x - c),
    note="sqrt(2/pi) cosh(c x) exp(-(x^2+c^2)/2) is phi(x - c) + phi(x + c)")
law("genexpon", doc="f(x, a, b, c) = (a + b (1 - exp(-c x))) exp(-a x - b x + b/c (1 - exp(-c x)))",
    pdf=lambda x, a, b, c: (a + b * om(c * x)) * exp(-a * x - b * x + b / c * om(c * x)),
    cdf=lambda x, a, b, c: om(a * x + b * x - b / c * om(c * x)),
    sf=lambda x, a, b, c: exp(-a * x - b * x + b / c * om(c * x)))
law("gengamma", doc="f(x, a, c) = |c| x^(c a - 1) exp(-x^c) / Gamma(a)",
    tails=lambda a, c: (mp.inf, -a * c if c < 0 else mp.inf),
    pdf=lambda x, a, c: abs(c) * exp((c * a - 1) * log(x) - x ** c - loggamma(a)),
    cdf=lambda x, a, c: P(a, x ** c) if c > 0 else Q(a, x ** c),
    sf=lambda x, a, c: Q(a, x ** c) if c > 0 else P(a, x ** c))


def _ghl_pdf(u, c):
    """genhalflogistic's density at 1 - c x = u."""
    t = u ** (1 / c)
    return 2 * u ** (1 / c - 1) / (1 + t) ** 2


law("genhalflogistic", doc="f(x, c) = 2 (1 - c x)^(1/c - 1) / [1 + (1 - c x)^(1/c)]^2, 0 <= x <= 1/c "
    "(the exponent as _pdf's own comment has it: the docstring prints 1/(c-1), which is no density)",
    support=lambda c: (mpf(0), 1 / c), pdf=lambda x, c: _ghl_pdf(1 - c * x, c),
    pdf_end=lambda side, d, c: _ghl_pdf(1 - c * d if side == 0 else c * d, c),
    tail_end=lambda which, side, d, c: None if side == 0 else (
        (1 - (c * d) ** (1 / c)) / (1 + (c * d) ** (1 / c)) if which == "cdf"
        else 2 * (c * d) ** (1 / c) / (1 + (c * d) ** (1 / c))),
    cdf=lambda x, c: (1 - (1 - c * x) ** (1 / c)) / (1 + (1 - c * x) ** (1 / c)),
    sf=lambda x, c: 2 * (1 - c * x) ** (1 / c) / (1 + (1 - c * x) ** (1 / c)))
law("genlogistic", doc="f(x, c) = c exp(-x) / (1 + exp(-x))^(c+1)", support=LINE,
    pdf=lambda x, c: c * exp(-x - (c + 1) * log1p(exp(-x))), cdf=lambda x, c: exp(-c * log1p(exp(-x))),
    sf=lambda x, c: om(c * log1p(exp(-x))))
law("gennorm", doc="f(x, beta) = beta / (2 Gamma(1/beta)) exp(-|x|^beta)", support=LINE, sym=YES,
    corners=lambda beta: [0], pdf=lambda x, beta: beta / (2 * gamma(1 / beta)) * exp(-abs(x) ** beta),
    cdf=lambda x, beta: Q(1 / beta, (-x) ** beta) / 2 if x < 0 else (1 + P(1 / beta, x ** beta)) / 2,
    sf=lambda x, beta: Q(1 / beta, x ** beta) / 2 if x > 0 else (1 + P(1 / beta, (-x) ** beta)) / 2)
law("halfgennorm", doc="f(x, beta) = beta / Gamma(1/beta) exp(-|x|^beta), x > 0",
    pdf=lambda x, beta: beta / gamma(1 / beta) * exp(-x ** beta), cdf=lambda x, beta: P(1 / beta, x ** beta),
    sf=lambda x, beta: Q(1 / beta, x ** beta))
law("halflogistic", doc="f(x) = 2 e^-x / (1 + e^-x)^2 = sech(x/2)^2 / 2, x >= 0",
    pdf=lambda x: 2 * exp(-x) / (1 + exp(-x)) ** 2, cdf=lambda x: om(x) / (1 + exp(-x)), sf=lambda x: 2 / (1 + exp(x)))
law("hypsecant", doc="f(x) = sech(x) / pi", support=LINE, sym=YES,
    pdf=lambda x: 2 * exp(-abs(x)) / (1 + exp(-2 * abs(x))) / mp.pi,
    cdf=lambda x: 2 * mp.atan(exp(x)) / mp.pi, sf=lambda x: 2 * mp.atan(exp(-x)) / mp.pi)
law("invweibull", doc="f(x, c) = c x^(-c-1) exp(-x^-c)", open=True, tails=lambda c: (mp.inf, c),
    pdf=lambda x, c: c * x ** (-c - 1) * exp(-x ** -c), cdf=lambda x, c: exp(-x ** -c), sf=lambda x, c: om(x ** -c))


def _jf(x, a, b):
    """jf_skew_t's ((1 + x/r) / 2, (1 - x/r) / 2), r = sqrt(a + b + x^2), the small one without a difference."""
    r = sqrt(a + b + x * x)
    small = (a + b) / (2 * r * (r + abs(x)))
    return (1 - small, small) if x >= 0 else (small, 1 - small)


law("jf_skew_t", doc="f(x; a, b) = (1 + x/r)^(a+1/2) (1 - x/r)^(b+1/2) / C, r = sqrt(a+b+x^2), "
    "C = 2^(a+b-1) B(a, b) sqrt(a+b)", support=LINE, sym=lambda a, b: a == b, tails=lambda a, b: (2 * a, 2 * b),
    pdf=lambda x, a, b: (2 * _jf(x, a, b)[0]) ** (a + mpf(1) / 2) * (2 * _jf(x, a, b)[1]) ** (b + mpf(1) / 2) / (
        2 ** (a + b - 1) * beta_fn(a, b) * sqrt(a + b)),
    cdf=lambda x, a, b: I2(a, b, *_jf(x, a, b)), sf=lambda x, a, b: I2(b, a, *reversed(_jf(x, a, b))),
    note="each tail is the incomplete beta function on the side whose argument is below 1/2 (I2: at a = b = 0.001 "
    "and x = -1e300 the upper tail's argument is 1 to 600 digits and the tail is 0.875; with the one argument it "
    "came out 1, and the lower tail at 1e160 likewise: lane w832d)")
law("johnsonsb", doc="f(x, a, b) = b / (x (1-x)) phi(a + b log(x / (1-x))), 0 < x < 1", support=UNIT, open=True,
    pdf=lambda x, a, b: b / (x * (1 - x)) * phi(a + b * log(x / (1 - x))),
    pdf_end=lambda side, d, a, b: b / (d * (1 - d)) * phi(a + (b if side == 0 else -b) * log(d / (1 - d))),
    tail_end=lambda which, side, d, a, b: None if side == 0 else (
        Phi(a + b * log((1 - d) / d)) if which == "cdf" else Phi(-a - b * log((1 - d) / d))),
    cdf=lambda x, a, b: Phi(a + b * log(x / (1 - x))), sf=lambda x, a, b: Phi(-a - b * log(x / (1 - x))))
law("johnsonsu", doc="f(x, a, b) = b / sqrt(x^2+1) phi(a + b log(x + sqrt(x^2+1)))", support=LINE,
    pdf=lambda x, a, b: b / sqrt(x * x + 1) * phi(a + b * mp.asinh(x)), cdf=lambda x, a, b: Phi(a + b * mp.asinh(x)),
    sf=lambda x, a, b: Phi(-a - b * mp.asinh(x)))


def _k4_support(h, k):
    lo = (1 - h ** -k) / k if (h > 0 and k != 0) else (log(h) if h > 0 else (1 / k if k < 0 else -mp.inf))
    return lo, (1 / k if k > 0 else mp.inf)


def _k4_t(x, k):
    return exp(-x) if k == 0 else (1 - k * x) ** (1 / k)


def _k4_logcdf(x, h, k):
    t = _k4_t(x, k)
    return -t if h == 0 else log1p(-h * t) / h


def _k4_pdf(x, h, k):
    t = _k4_t(x, k)
    lead = t if k == 0 else (1 - k * x) ** (1 / k - 1)
    return lead * (exp(-t) if h == 0 else (1 - h * t) ** (1 / h - 1))


def _k4_end(which, side, d, h, k):
    """kappa4 at the distance d from a finite end of its support, 1 - k x and 1 - h t written in d: pdf, cdf or sf.
    The upper end 1/k (k > 0): 1 - k x = k d. The lower end (1 - h^-k)/k (h > 0, k != 0): 1 - k x = h^-k - k d and
    1 - h t = 1 - (1 - k d h^k)^(1/k); at k = 0 the end is log h and 1 - h t = 1 - e^-d. The lower end 1/k (h <= 0,
    k < 0): 1 - k x = -k d."""
    if side == 1:
        if not k > 0:
            return None
        base = k * d
        t = base ** (1 / k)
        lead = base ** (1 / k - 1)
        log_w = -t if h == 0 else log1p(-h * t)  # log(1 - h t); at h = 0 the factor is exp(-t)
    elif h > 0 and k != 0:
        lead = (h ** -k - k * d) ** (1 / k - 1)
        log_w = log(-expm1(log1p(-k * d * h ** k) / k))
    elif h > 0:
        lead = exp(-d) / h
        log_w = log(om(d))
    elif k < 0:
        base = -k * d
        t = base ** (1 / k)
        lead = base ** (1 / k - 1)
        log_w = -t if h == 0 else log1p(-h * t)
    else:
        return None
    if which == "pdf":
        return lead * (exp(log_w) if h == 0 else exp((1 / h - 1) * log_w))
    log_cdf = log_w if h == 0 else log_w / h
    return exp(log_cdf) if which == "cdf" else -expm1(log_cdf)


law("kappa4", doc="f(x, h, k) = (1 - k x)^(1/k - 1) (1 - h (1 - k x)^(1/k))^(1/h - 1), with the docstring's forms "
    "at h = 0 and at k = 0", support=_k4_support,
    tails=lambda h, k: (-1 / (h * k) if (h < 0 < k) else mp.inf, -1 / k if k < 0 else mp.inf),
    pdf_end=lambda side, d, h, k: _k4_end("pdf", side, d, h, k), tail_end=_k4_end,
    pdf=_k4_pdf, cdf=lambda x, h, k: exp(_k4_logcdf(x, h, k)), sf=lambda x, h, k: -expm1(_k4_logcdf(x, h, k)))
law("kappa3", doc="f(x, a) = a (a + x^a)^(-(a+1)/a), x > 0", tails=lambda a: (mp.inf, a),
    pdf=lambda x, a: a * (a + x ** a) ** (-(a + 1) / a), cdf=lambda x, a: exp(-log1p(a * x ** -a) / a),
    sf=lambda x, a: om(log1p(a * x ** -a) / a))
law("laplace_asymmetric", doc="f(x, kappa) = exp(-x kappa) / (kappa + 1/kappa) for x >= 0, exp(x / kappa) / (..) "
    "for x < 0", support=LINE, corners=lambda kappa: [0],
    pdf=lambda x, kappa: exp(-x * kappa if x >= 0 else x / kappa) / (kappa + 1 / kappa),
    cdf=lambda x, kappa: kappa ** 2 / (1 + kappa ** 2) * exp(x / kappa) if x < 0
    else (kappa ** 2 + om(kappa * x)) / (1 + kappa ** 2),
    sf=lambda x, kappa: exp(-kappa * x) / (1 + kappa ** 2) if x >= 0
    else (1 + kappa ** 2 * om(-x / kappa)) / (1 + kappa ** 2))
law("levy", doc="f(x) = exp(-1/(2x)) / sqrt(2 pi x^3), x > 0", open=True, tails=lambda **s: (mp.inf, mpf(1) / 2),
    pdf=lambda x: exp(-1 / (2 * x)) / sqrt(2 * mp.pi * x ** 3), cdf=lambda x: erfc(sqrt(1 / (2 * x))),
    sf=lambda x: erf(sqrt(1 / (2 * x))))
law("levy_l", doc="f(x) = exp(-1/(2|x|)) / (|x| sqrt(2 pi |x|)), x < 0", open=True,
    support=lambda **s: (-mp.inf, mpf(0)), tails=lambda **s: (mpf(1) / 2, mp.inf),
    pdf=lambda x: exp(1 / (2 * x)) / sqrt(2 * mp.pi * (-x) ** 3), cdf=lambda x: erf(sqrt(-1 / (2 * x))),
    sf=lambda x: erfc(sqrt(-1 / (2 * x))))
law("loguniform", doc="f(x, a, b) = 1 / (x log(b/a)), a <= x <= b", support=lambda a, b: (a, b),
    pdf=lambda x, a, b: 1 / (x * log(b / a)), cdf=lambda x, a, b: log(x / a) / log(b / a),
    sf=lambda x, a, b: log(b / x) / log(b / a))
law("lomax", doc="f(x, c) = c / (1+x)^(c+1), x >= 0", tails=lambda c: (mp.inf, c),
    pdf=lambda x, c: c * exp(-(c + 1) * log1p(x)), cdf=lambda x, c: om(c * log1p(x)),
    sf=lambda x, c: exp(-c * log1p(x)))
law("mielke", doc="f(x, k, s) = k x^(k-1) / (1 + x^s)^(1 + k/s)", tails=lambda k, s: (mp.inf, s),
    pdf=lambda x, k, s: k * x ** (k - 1) / (1 + x ** s) ** (1 + k / s),
    cdf=lambda x, k, s: exp(-k / s * log1p(x ** -s)), sf=lambda x, k, s: om(k / s * log1p(x ** -s)))
law("moyal", doc="f(x) = exp(-(x + exp(-x))/2) / sqrt(2 pi)", support=LINE,
    pdf=lambda x: exp(-(x + exp(-x)) / 2) / sqrt(2 * mp.pi), cdf=lambda x: erfc(exp(-x / 2) / sqrt(2)),
    sf=lambda x: erf(exp(-x / 2) / sqrt(2)))
law("nakagami", doc="f(x, nu) = 2 nu^nu / Gamma(nu) x^(2 nu - 1) exp(-nu x^2)",
    pdf=lambda x, nu: 2 * exp(nu * log(nu) - loggamma(nu) + (2 * nu - 1) * log(x) - nu * x * x),
    cdf=lambda x, nu: P(nu, nu * x * x), sf=lambda x, nu: Q(nu, nu * x * x))


def _p3(x, skew):
    """pearson3's (alpha, y = beta (x - zeta)): beta = 2 / skew, alpha = beta^2, zeta = -alpha / beta."""
    b = 2 / skew
    return b * b, b * (x + b)


def _p3_end(which, side, d, skew):
    """pearson3 at the distance d from its finite end -2 / kappa, where beta (x - zeta) = |beta| d."""
    if (side == 0) != (skew > 0):
        return None
    b = 2 / skew
    alpha, y = b * b, abs(b) * d
    if which == "pdf":
        return abs(b) * exp((alpha - 1) * log(y) - y - loggamma(alpha))
    return (P if (which == "cdf") == (skew > 0) else Q)(alpha, y)


def _p3_entropy(skew):
    """X = G / beta - beta, G a gamma variable of shape alpha: the gamma law's entropy less log |beta|."""
    b = 2 / skew
    alpha = b * b
    return alpha + loggamma(alpha) + (1 - alpha) * mp.digamma(alpha) - log(abs(b))


def _p3_quantile(q, upper, skew):
    """The law is a gamma law of shape alpha = 4 / kappa^2, shifted and scaled: beta (x - zeta) = alpha + |beta| x
    for kappa > 0 and alpha - |beta| x for kappa < 0, and sqrt(alpha) = |beta|, so x is the gamma law's quantile in
    its own standard deviations from its mean, t (with the sign of kappa; for kappa < 0 the tails change places).
    Taken from `_gamma_quantile`'s t: no difference of y and alpha is formed (at kappa = 1.5e-5 they share ten
    digits)."""
    b = 2 / skew
    alpha = b * b
    if not alpha > BIG_SHAPE:
        return None
    t = _gamma_quantile(alpha, q, upper if skew > 0 else not upper)[1]
    return t if skew > 0 else -t


law("pearson3", doc="f(x, kappa) = |beta| / Gamma(alpha) (beta (x - zeta))^(alpha-1) exp(-beta (x - zeta)), "
    "beta = 2/kappa, alpha = beta^2, zeta = -alpha/beta", sym=lambda skew: skew == 0, q_own=_p3_quantile,
    pdf_end=lambda side, d, skew: _p3_end("pdf", side, d, skew), tail_end=_p3_end, entropy=_p3_entropy,
    raw=lambda n, skew: (mpf(0), mpf(1), skew, 3 + mpf(3) / 2 * skew * skew)[n - 1],
    support=lambda skew: (-2 / skew, mp.inf) if skew > 0 else (-mp.inf, -2 / skew),
    pdf=lambda x, skew: abs(2 / skew) * exp((_p3(x, skew)[0] - 1) * log(_p3(x, skew)[1]) - _p3(x, skew)[1]
                                           - loggamma(_p3(x, skew)[0])),
    cdf=lambda x, skew: (P if skew > 0 else Q)(*_p3(x, skew)), sf=lambda x, skew: (Q if skew > 0 else P)(*_p3(x, skew)))
law("powerlognorm", doc="f(x, c, s) = c / (x s) phi(log(x)/s) (Phi(-log(x)/s))^(c-1)", open=True,
    pdf=lambda x, c, s: c / (x * s) * phi(log(x) / s) * exp((c - 1) * log_upper(log(x) / s)),
    cdf=lambda x, c, s: om(-c * log_upper(log(x) / s)), sf=lambda x, c, s: exp(c * log_upper(log(x) / s)),
    note="Phi(-z)^c through log(1 - Phi(z)) taken on z's own side (log_upper): at c = 0.001 the median is at z = 37")
law("powernorm", doc="f(x, c) = c phi(x) (Phi(-x))^(c-1)", support=LINE,
    pdf=lambda x, c: c * phi(x) * exp((c - 1) * log_upper(x)), cdf=lambda x, c: om(-c * log_upper(x)),
    sf=lambda x, c: exp(c * log_upper(x)))
law("rdist", doc="f(x, c) = (1 - x^2)^(c/2 - 1) / B(1/2, c/2), -1 <= x <= 1", support=lambda **s: (mpf(-1), mpf(1)),
    sym=YES, pdf=lambda x, c: (1 - x * x) ** (c / 2 - 1) / beta_fn(mpf(1) / 2, c / 2),
    pdf_end=lambda side, d, c: (d * (2 - d)) ** (c / 2 - 1) / beta_fn(mpf(1) / 2, c / 2),
    cdf=lambda x, c: I(c / 2, c / 2, (1 + x) / 2), sf=lambda x, c: I(c / 2, c / 2, (1 - x) / 2))
law("semicircular", doc="f(x) = 2/pi sqrt(1 - x^2), -1 <= x <= 1", support=lambda **s: (mpf(-1), mpf(1)), sym=YES,
    pdf=lambda x: 2 / mp.pi * sqrt(1 - x * x), cdf=lambda x: (mp.acos(-x) + x * sqrt(1 - x * x)) / mp.pi,
    sf=lambda x: (mp.acos(x) - x * sqrt(1 - x * x)) / mp.pi)
law("skewcauchy", doc="f(x) = 1 / (pi (x^2 / (a sign(x) + 1)^2 + 1))", support=LINE, corners=lambda a: [0],
    tails=lambda a: (1, 1), sym=lambda a: a == 0,
    pdf=lambda x, a: 1 / (mp.pi * (x * x / (1 + (a if x >= 0 else -a)) ** 2 + 1)),
    cdf=lambda x, a: (1 - a) * acot(-x / (1 - a)) / mp.pi if x <= 0
    else (1 - a) / 2 + (1 + a) * mp.atan(x / (1 + a)) / mp.pi,
    sf=lambda x, a: (1 + a) * acot(x / (1 + a)) / mp.pi if x > 0
    else (1 + a) / 2 + (1 - a) * mp.atan(-x / (1 - a)) / mp.pi)


def _trap(x, c, d, which):
    u = 2 / (d - c + 1)
    if x < c:
        return (u * x / c, u * x * x / (2 * c), u * ((d - c + 1) - x * x / c) / 2)[which]
    if x <= d:
        return (u, u * (2 * x - c) / 2, u * (1 + d - 2 * x) / 2)[which]
    tail = u * (1 - x) ** 2 / (2 * (1 - d))
    return (u * (1 - x) / (1 - d), 1 - tail, tail)[which]


law("trapezoid", doc="up from 0 to c, flat to d, down to 1 (the docstring's words)", support=UNIT,
    corners=lambda c, d: [c, d], pdf=lambda x, c, d: _trap(x, c, d, 0), cdf=lambda x, c, d: _trap(x, c, d, 1),
    sf=lambda x, c, d: _trap(x, c, d, 2))
law("truncexpon", doc="f(x, b) = exp(-x) / (1 - exp(-b)), 0 <= x <= b", support=lambda b: (mpf(0), b),
    pdf=lambda x, b: exp(-x) / om(b), cdf=lambda x, b: om(x) / om(b), sf=lambda x, b: exp(-x) * om(b - x) / om(b))
law("truncpareto", doc="f(x, b, c) = b / (1 - c^-b) / x^(b+1), 1 <= x <= c", support=lambda b, c: (mpf(1), c),
    pdf=lambda x, b, c: -b * x ** (-b - 1) / expm1(-b * log(c)),
    cdf=lambda x, b, c: expm1(-b * log(x)) / expm1(-b * log(c)),
    sf=lambda x, b, c: -c ** -b * expm1(b * log(c / x)) / expm1(-b * log(c)))
law("truncweibull_min", doc="f(x, a, b, c) = c x^(c-1) exp(-x^c) / (exp(-a^c) - exp(-b^c)), a < x <= b",
    support=lambda c, a, b: (a, b),
    pdf=lambda x, c, a, b: c * x ** (c - 1) * exp(a ** c - x ** c) / om(b ** c - a ** c),
    cdf=lambda x, c, a, b: om(x ** c - a ** c) / om(b ** c - a ** c),
    sf=lambda x, c, a, b: exp(a ** c - x ** c) * om(b ** c - x ** c) / om(b ** c - a ** c))


def _wc_half(x, c):
    """The law's mass below x, 0 <= x <= 2 pi: the angle of ((1 - c) cos(x/2), (1 + c) sin(x/2)) over pi. (As
    atan((1 + c) / (1 - c) tan(x/2)) it has a pole at x = pi: a quantile's root starts at the middle of the support,
    where a rounding of pi above pi made the tangent negative and the tail -1/2; lane w832c.)"""
    return mp.atan2((1 + c) * mp.sin(x / 2), (1 - c) * mp.cos(x / 2)) / mp.pi


law("wrapcauchy", doc="f(x, c) = (1 - c^2) / (2 pi (1 + c^2 - 2c cos(x))), 0 <= x <= 2 pi",
    support=lambda **s: (mpf(0), 2 * mp.pi),
    pdf=lambda x, c: (1 - c) * (1 + c) / (2 * mp.pi * ((1 - c) ** 2 + 4 * c * mp.sin(x / 2) ** 2)),
    cdf=lambda x, c: _wc_half(x, c) if x < mp.pi else 1 - _wc_half(2 * mp.pi - x, c),
    sf=lambda x, c: _wc_half(2 * mp.pi - x, c) if x > mp.pi else 1 - _wc_half(x, c),
    pdf_end=lambda side, d, c: (1 - c) * (1 + c) / (2 * mp.pi * ((1 - c) ** 2 + 4 * c * mp.sin(d / 2) ** 2)),
    tail_end=lambda which, side, d, c: (_wc_half(d, c) if (which == "cdf") == (side == 0)
                                        else 1 - _wc_half(d, c)),
    note="1 + c^2 - 2c cos x is (1 - c)^2 + 4c sin^2(x/2)")


# ---- laws whose tails are integrals of the density -------------------------------------------------------------------
def _ncx2_stats(df, nc):
    """The cumulants of a noncentral chi-square are kappa_n = 2^(n-1) (n-1)! (k + n lambda): mean k + lambda,
    variance 2 (k + 2 lambda), skewness kappa_3 / kappa_2^(3/2), excess kurtosis kappa_4 / kappa_2^2 (each is held
    against an integral of the density by the tool test, at k = 3 and lambda = 5). At k = 1000 and lambda = 1e6
    the four integrals and their six rough quantiles were the unit over the time limit (lane w832d)."""
    spread = 2 * (df + 2 * nc)
    return df + nc, spread, 8 * (df + 3 * nc) / spread ** (mpf(3) / 2), 48 * (df + 4 * nc) / spread ** 2


law("ncx2", doc="f(x, k, lambda) = exp(-(lambda+x)/2) (x/lambda)^((k-2)/4) I_((k-2)/2)(sqrt(lambda x)) / 2",
    stats=_ncx2_stats,
    pdf=lambda x, df, nc: exp(-(nc + x) / 2 + (df - 2) / 4 * log(x / nc)) * bessel_i((df - 2) / 2, sqrt(nc * x)) / 2)


def _ncf_pdf(x, dfn, dfd, nc):
    y = dfn * x / (dfn * x + dfd)
    central = exp(dfd / 2 * log(dfd) + dfn / 2 * log(dfn) + (dfn / 2 - 1) * log(x) - (dfn + dfd) / 2 * log(
        dfd + dfn * x) - log(beta_fn(dfn / 2, dfd / 2)))
    return central * exp(-nc / 2) * mp.hyp1f1((dfn + dfd) / 2, dfn / 2, nc * y / 2)


def _ncf_raw(n, dfn, dfd, nc):
    """X = (U / n1) / (V / n2), U a noncentral chi-square of n1 degrees and V a chi-square of n2, independent:
    E X^n = (n2 / n1)^n E U^n E V^-n, E V^-n = 1 / ((n2 - 2) (n2 - 4) .. (n2 - 2n)), and E U^n from U's cumulants
    kappa_j = 2^(j-1) (j-1)! (n1 + j lambda) (m_2 = kappa_2 + kappa_1^2, m_3 = kappa_3 + 3 kappa_2 kappa_1 +
    kappa_1^3, m_4 = kappa_4 + 4 kappa_3 kappa_1 + 3 kappa_2^2 + 6 kappa_2 kappa_1^2 + kappa_1^4). Held against the
    integral at moderate shapes like every closed raw moment (`_closed_held`); at n1 = n2 = 1e6 the central moments
    lose 44 digits to the raw ones' difference and `stable` raises the working until they are back (lane w832d: the
    integrals of the four moments there were the unit over the time limit)."""
    k1, k2, k3, k4 = dfn + nc, 2 * (dfn + 2 * nc), 8 * (dfn + 3 * nc), 48 * (dfn + 4 * nc)
    top = (k1, k2 + k1 ** 2, k3 + 3 * k2 * k1 + k1 ** 3,
           k4 + 4 * k3 * k1 + 3 * k2 ** 2 + 6 * k2 * k1 ** 2 + k1 ** 4)[n - 1]
    return (dfd / dfn) ** n * top / mp.fprod(dfd - 2 * i for i in range(1, n + 1))


law("ncf", doc="the ratio of a noncentral chi-square over n1 to a chi-square over n2 (the docstring's Laguerre form "
    "prints exp(+lambda/2), which does not integrate to 1): the Poisson mixture of F densities summed, "
    "f_F(x) exp(-lambda/2) 1F1((n1+n2)/2; n1/2; lambda n1 x / (2 (n1 x + n2)))",
    tails=lambda dfn, dfd, nc: (mp.inf, dfd / 2), pdf=_ncf_pdf, raw=lambda n, dfn, dfd, nc: _ncf_raw(n, dfn, dfd, nc))


def _nct_int(x, df, nc, kind):
    """E over s = sqrt(V / df) of s phi(x s - nc) (pdf), Phi(x s - nc) (cdf), Phi(nc - x s) (sf)."""
    logc = log(2) + df / 2 * log(df / 2) - loggamma(df / 2)

    def h(s):
        base = exp(logc + (df - 1) * log(s) - df * s * s / 2)
        if kind == "pdf":
            return base * s * phi(x * s - nc)
        return base * (Phi(x * s - nc) if kind == "cdf" else Phi(nc - x * s))

    return auto_quad(h, 0, mp.inf, split=LEVEL["split"])


def _nct_raw(order, df, nc):
    normal = (nc, nc ** 2 + 1, nc ** 3 + 3 * nc, nc ** 4 + 6 * nc ** 2 + 3)[order - 1]
    return normal * exp(mpf(order) / 2 * log(df / 2) + loggamma((df - order) / 2) - loggamma(df / 2))


law("nct", doc="X = (Y + c) / sqrt(V / k), Y standard normal, V chi-square of k degrees, independent",
    support=LINE, direct=True, tails=lambda df, nc: (df, df), raw=_nct_raw,
    # the entropy's integral takes the density as one sum (agrid_forms.nct_density), its cut points from the normal
    # variable's place and the chi variable's width: as an integral of the row's own integral it was the unit over
    # the time limit at every row of this law (lane w832d)
    pdf_m=lambda df, nc: (lambda x: nct_density(x, df, nc)),
    spread=lambda df, nc: (nc, sqrt(1 + nc * nc / (2 * df))),
    pdf=lambda x, df, nc: _nct_int(x, df, nc, "pdf"), cdf=lambda x, df, nc: _nct_int(x, df, nc, "cdf"),
    sf=lambda x, df, nc: _nct_int(x, df, nc, "sf"),
    note="each tail is the normal tail's mean over the chi law of sqrt(V / k); the moments are E (Y + c)^n E s^-n")
law("skewnorm", doc="skewnorm.pdf(x, a) = 2 * norm.pdf(x) * norm.cdf(a*x)", support=LINE,
    hints=lambda a: [0] + [s * j / max(abs(a), 1) for j in (2, 8, 40) for s in (1, -1)],
    pdf=lambda x, a: 2 * phi(x) * Phi(a * x))
law("rice", doc="f(x, b) = x exp(-(x^2 + b^2)/2) I_0(x b)",
    pdf=lambda x, b: x * exp(-(x - b) ** 2 / 2) * (bessel_i(0, x * b) * exp(-x * b)))
law("rel_breitwigner", doc="f(x, rho) = k / ((x^2 - rho^2)^2 + rho^2), k = 2 sqrt(2) rho^2 sqrt(rho^2+1) / "
    "(pi sqrt(rho^2 + rho sqrt(rho^2+1)))", tails=lambda rho: (mp.inf, 3),
    hints=lambda rho: [rho + s * j for j in (mpf(1) / 2, 4, 64) for s in (1, -1)],
    pdf=lambda x, rho: 2 * sqrt(2) * rho ** 2 * sqrt(rho ** 2 + 1) / (mp.pi * sqrt(rho ** 2 + rho * sqrt(
        rho ** 2 + 1))) / (((x - rho) * (x + rho)) ** 2 + rho ** 2))
# The three laws below have a Bessel function K in their density and no closed tail: each tail is the integral of
# the density over a window found from its peak (agrid_core.auto_quad), some ten thousand values of the density. The
# density is therefore formed in logarithms from agrid_forms.lbk: the law's constant once (lbk_const: K_p(b) at
# p = -1e6 and b = 1e6 by the uniform expansion, held against its integral; before lane w832c mpmath's K was asked for
# it at every value and gave up or took a minute), and K_0, K_1 at a point by their own series (mpmath's K at a
# whole order is a limit in the order: the units of these laws were over the time limit on it).
law("geninvgauss", doc="f(x, p, b) = x^(p-1) exp(-b (x + 1/x)/2) / (2 K_p(b))",
    pdf=lambda x, p, b: exp((p - 1) * log(x) - b * (x + 1 / x) / 2 - log(2) - lbk_const(p, b)))


def _tilt(a, b, x, r):
    """b x - a r, r = sqrt(1 + x^2), |b| <= a: the exponent these laws' e^(b x) K(a r) is left with once K's own
    e^(-a r) is taken out (lbk's `scaled`). On the side where b x > 0 the two are near each other (at b = a and
    x = 1e70 they share 140 digits) and the difference is formed as -(a^2 + (a^2 - b^2) x^2) / (a r + b x)."""
    if b * x > 0:
        return -(a * a + (a - b) * (a + b) * x * x) / (a * r + b * x)
    return b * x - a * r


def _nig_pdf(x, a, b):
    r = sqrt(1 + x * x)
    return exp(log(a / mp.pi) - log(r) + lbk(1, a * r, True) + _tilt(a, b, x, r) + sqrt((a - b) * (a + b)))


def _gh_stats(p, a, b):
    """The law is a normal mixture, X = b W + sqrt(W) Z, W a generalized inverse Gaussian variable with
    E W^r = K_(p+r)(g) / (K_p(g) g^r), g = sqrt(a^2 - b^2) (Barndorff-Nielsen). With m_r = E W^r and c_3, c_4 the
    central moments of W:
        mean = b m_1,   variance = m_1 + b^2 (m_2 - m_1^2),
        mu_3 = b^3 c_3 + 3 b (m_2 - m_1^2),   mu_4 = b^4 c_4 + 6 b^2 (m_3 - 2 m_1 m_2 + m_1^3) + 3 m_2.
    The ratios of K through agrid_forms.lbk (the working's digits and 12 more at an order past 500; at p = 1e6 the
    central moments of W lose 12 of them to the raw ones' difference). None at |b| = a (g = 0: the power tail's
    moments are the integrals'). At p = -1/2 the four are the normal inverse Gaussian law's b / g, a^2 / g^3,
    3 b / (a sqrt(g)), 3 (1 + 4 b^2 / a^2) / g (the tool test's closed values). Lane w832d: at p = 1e6 and at
    p = -1000 the integrals of the four moments were the units over the time limit."""
    g2 = (a - b) * (a + b)
    if not g2 > 0:
        return None
    with mp.workdps(mp.dps + 30):  # one working: an expansion's digits do not follow a precision raised further
        g = sqrt(g2)
        base = lbk(p, g)
        m1, m2, m3, m4 = (exp(lbk(p + r, g) - base - r * log(g)) for r in (1, 2, 3, 4))
        c2 = m2 - m1 * m1
        c3 = m3 - 3 * m1 * m2 + 2 * m1 ** 3
        c4 = m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1 ** 4
        var = m1 + b * b * c2
        mu3 = b ** 3 * c3 + 3 * b * c2
        mu4 = b ** 4 * c4 + 6 * b * b * (m3 - 2 * m1 * m2 + m1 ** 3) + 3 * m2
        return +(b * m1), +var, +(mu3 / var ** (mpf(3) / 2)), +(mu4 / var ** 2 - 3)


law("norminvgauss", doc="f(x, a, b) = a K_1(a sqrt(1+x^2)) / (pi sqrt(1+x^2)) exp(sqrt(a^2-b^2) + b x)",
    support=LINE, open=True, sym=lambda a, b: b == 0, pdf=_nig_pdf,
    # where a quantile's root starts and an integral is cut: the law's mean b / g and deviation a / g^(3/2)
    spread=lambda a, b: (b / sqrt((a - b) * (a + b)), a / ((a - b) * (a + b)) ** (mpf(3) / 4)) if abs(b) < a else None)


def _gh_pdf(x, p, a, b):
    g2 = (a - b) * (a + b)
    r = sqrt(1 + x * x)
    order = p - mpf(1) / 2
    if g2 == 0:  # |b| = a, p < 0: g^p / K_p(g) -> 1 / (Gamma(-p) 2^(-p-1))
        lead = -loggamma(-p) + (p + 1) * log(2)
    else:
        lead = p / 2 * log(g2) - lbk_const(p, sqrt(g2))
    return exp(lead - log(2 * mp.pi) / 2 - order * log(a) + _tilt(a, b, x, r) + lbk(order, a * r, True)
               + order * log(r))


law("genhyperbolic", doc="f(x, p, a, b) = (a^2-b^2)^(p/2) / (sqrt(2 pi) a^(p-1/2) K_p(sqrt(a^2-b^2))) e^(bx) "
    "K_(p-1/2)(a sqrt(1+x^2)) / (sqrt(1+x^2))^(1/2-p); |b| <= a if p < 0 (at |b| = a the limit of the first factor)",
    support=LINE, pdf=_gh_pdf, sym=lambda p, a, b: b == 0, stats=_gh_stats,
    tails=lambda p, a, b: (-p if b == -a else mp.inf, -p if b == a else mp.inf))


def _gauss_c(a, b, c, z):
    return 1 / (beta_fn(a, b) * mp.hyp2f1(c, a, a + b, -z))


law("gausshyper", doc="f(x, a, b, c, z) = C x^(a-1) (1-x)^(b-1) (1+zx)^-c, C = 1 / (B(a, b) 2F1(c, a; a+b; -z))",
    support=UNIT, pdf=lambda x, a, b, c, z: _gauss_c(a, b, c, z) * x ** (a - 1) * (1 - x) ** (b - 1) * (1 + z * x) ** -c,
    pdf_end=lambda side, d, a, b, c, z: _gauss_c(a, b, c, z) * (
        d ** (a - 1) * (1 - d) ** (b - 1) * (1 + z * d) ** -c if side == 0
        else (1 - d) ** (a - 1) * d ** (b - 1) * (1 + z * (1 - d)) ** -c))


def _dpl(x, u, s, a, b, which):
    w = (log(x) - u) / s
    y1, y2 = a * s - w, b * s + w
    r1 = exp((y1 * y1 - w * w) / 2) * Phi(-y1)  # phi(w) R(y1), R = (1 - Phi) / phi
    r2 = exp((y2 * y2 - w * w) / 2) * Phi(-y2)
    if which == 0:
        return a * b / ((a + b) * x) * (r1 + r2)
    part = (b * r1 - a * r2) / (a + b)
    return Phi(w) - part if which == 1 else Phi(-w) + part


law("dpareto_lognorm", doc="f = alpha beta / ((alpha+beta) x) phi(w) (R(y1) + R(y2)), w = (log x - mu)/sigma, "
    "R(t) = (1 - Phi(t)) / phi(t), y1 = alpha sigma - w, y2 = beta sigma + w",
    tails=lambda u, s, a, b: (mp.inf, a), pdf=lambda x, u, s, a, b: _dpl(x, u, s, a, b, 0),
    hints=lambda u, s, a, b: [exp(u)] + [exp(u + sign * j * s) for j in (1, 4, 12, 40) for sign in (1, -1)],
    cdf=lambda x, u, s, a, b: _dpl(x, u, s, a, b, 1), sf=lambda x, u, s, a, b: _dpl(x, u, s, a, b, 2),
    note="tails: Reed and Jorgensen's Phi(w) -+ phi(w) (beta R(y1) - alpha R(y2)) / (alpha + beta), checked against "
    "the density")


# ---- tukeylambda: the law of Q(p) = (p^lam - (1-p)^lam) / lam -----------------------------------------------------------
def _tl_q(v, lam):
    """Q at p = 1 / (1 + e^-v), and (p, 1 - p)."""
    p, q = 1 / (1 + exp(-v)), 1 / (1 + exp(v))
    return (v if lam == 0 else (p ** lam - q ** lam) / lam), p, q


def _tl_v(x, lam):
    with mp.workdps(mp.dps + 25):
        return solve_up(lambda v: _tl_q(v, lam)[0] - x, tol_digits=mp.dps - 2)


def _tl(x, lam, which):
    v = _tl_v(x, lam)
    _, p, q = _tl_q(v, lam)
    return (1 / (p ** (lam - 1) + q ** (lam - 1)), p, q)[which]


def _tl_pdf(x, lam):
    """The density 1 / Q'(p); at an end of a positive lam's support (p = 0 or 1) its limit from inside,
    1 / (0^(lam - 1) + 1): 0 below lam = 1, 1/2 at 1 (the uniform law on [-1, 1]), 1 above. SciPy's _pdf masks the ends
    to 0 (`abs(x) < 1 / lam`) where its own uniform law answers 1/2 on the closed support: not followed (lane w871).
    A place within 2^(8 - prec) of the end is the end: no binary64 x inside the support is that near."""
    if lam > 0 and abs(x) * lam >= 1 - mpf(2) ** (8 - mp.prec):
        return mpf(0) if lam < 1 else (mpf(1) / 2 if lam == 1 else mpf(1))
    return _tl(x, lam, 0)


law("tukeylambda", doc="the law whose quantile function is Q(p) = (p^lam - (1-p)^lam) / lam (log(p / (1-p)) at "
    "lam = 0): scipy's _ppf; the density is 1 / Q'(p), at an end of the support its limit from inside", sym=YES,
    direct=True,
    support=lambda lam: (-1 / lam, 1 / lam) if lam > 0 else LINE(),
    tails=lambda lam: (-1 / lam, -1 / lam) if lam < 0 else _ALL,
    pdf=_tl_pdf, cdf=lambda x, lam: _tl(x, lam, 1), sf=lambda x, lam: _tl(x, lam, 2))


# ---- kstwobign ------------------------------------------------------------------------------------------------------
def _kbig(x, which):
    """Kolmogorov's limit law: x >= 1 by 2 sum (-1)^(k-1) exp(-2 k^2 x^2) (the upper tail), x < 1 by Jacobi's other
    series sqrt(2 pi) / x sum exp(-(2k-1)^2 pi^2 / (8 x^2)) (the lower tail, terms of one sign)."""
    floor_ = mpf(10) ** -(mp.dps + 12)
    total = mpf(0)
    k = 1
    if x >= 1:
        while True:
            e = exp(-2 * k * k * x * x)
            term = (-1) ** (k - 1) * (8 * x * k * k * e if which == 0 else 2 * e)
            total += term
            if abs(term) <= floor_ * abs(total):
                break
            k += 1
        return total if which != 1 else 1 - total
    while True:
        a = (2 * k - 1) ** 2 * mp.pi ** 2 / 8
        e = exp(-a / (x * x))
        term = sqrt(2 * mp.pi) * (e * (2 * a / x ** 4 - 1 / x ** 2) if which == 0 else e / x)
        total += term
        if abs(term) <= floor_ * abs(total) or e == 0:
            break
        k += 1
    return total if which != 2 else 1 - total


law("kstwobign", doc="the limit of sqrt(n) D_n: F(x) = 1 - 2 sum_(k>=1) (-1)^(k-1) exp(-2 k^2 x^2)",
    pdf=lambda x: _kbig(x, 0), cdf=lambda x: _kbig(x, 1), sf=lambda x: _kbig(x, 2),
    note="each tail by the theta series that converges on its side; the tail next to 1 is 1 less the other")


# ---- ksone, kstwo -----------------------------------------------------------------------------------------------------
#: Birnbaum and Tingey's sum in the context's precision up to this n (`_ks1_loop`); above it `_ks1_long`
KS_LOOP = 20000
#: the exact sums of ksone's moments are of n^2 / 2 terms: up to this n
KS1_MOMENTS = 5000
#: kstwo's moments are the matrix at six points of each of its 2n pieces, n^4 products: up to this n
KS2_MOMENTS = 120
_KS1_KEPT = {}


def _ks1(x, n, deriv):
    """Birnbaum and Tingey's upper tail of the one-sided statistic, or its derivative in x."""
    return _ks1_long(x, n)[1 if deriv else 0] if int(n) > KS_LOOP else _ks1_loop(x, n, deriv)


def _ks1_terms(x, n, deriv=True):
    """(the sum, its slope in x) by ONE loop over j, in the context's precision: with a = x + j/n and
    b = 1 - x - j/n the term is t_j = x C(n, j) a^(j-1) b^(n-j) (the powers through two logarithms, the binomial by
    its recurrence) and its slope is t_j (1/x + (j-1)/a - (n-j)/b); the term j = 0 is (1 - x)^n. a and
    b are formed as (n x + j) / n and (n (1 - x) - j) / n. A term whose b is 0 ends at x itself and is left out, as
    `_ks1_loop` leaves it. The terms are all positive: the sum loses no digits; the slope's terms cancel to about
    1 / (n x) of their size."""
    n = int(n)
    top = int(mp.floor(n * (1 - x)))
    inv, up, down, over = mpf(1) / n, n * x, n * (1 - x), 1 / x
    value, slope = (1 - x) ** n, -n * (1 - x) ** (n - 1)
    choose = mpf(1)
    for j in range(1, top + 1):
        choose = choose * (n - j + 1) / j
        a, b = (up + j) * inv, (down - j) * inv
        if not b > 0:
            continue
        term = x * choose * mp.exp((j - 1) * log(a) + (n - j) * log(b))
        value += term
        if deriv:
            slope += term * (over + (j - 1) / a - (n - j) / b)
    return value, slope


def _ks1_long(x, n):
    """(the upper tail, its slope) past n = KS_LOOP: every term of the sum, by `_ks1_terms`, at 34 digits in the
    tool's first working and at 44 in its second. THE BOUND: a million positive terms, each rounded at 2^-113,
    leave the sum right to 1e-27 of itself (1e-37 in the second working) and the slope, whose terms cancel to
    1 / (n x) of their size, to 1e-22 at n x = 3; the two workings are two precisions of one sum and the tool asks
    them to agree to 1e-16. (Lane w832c closed the sum by Euler and Maclaurin's formula with the end derivatives
    from a difference table at 48 times the working precision: every point at n = 1000001 was over the time limit
    in it, and at x = 0.0037 its corrections would not have fallen by the 24th. This loop is 1e6 terms of two
    logarithms and an exponential: lane w832d.)"""
    key = (x, int(n), LEVEL["split"])
    if key not in _KS1_KEPT:
        if len(_KS1_KEPT) > 32:
            _KS1_KEPT.clear()
        with mp.workdps(34 if LEVEL["split"] == 1 else 44):
            _KS1_KEPT[key] = _ks1_terms(x, n)
    return _KS1_KEPT[key]


def _ks1_tail(x, n, which):
    """ksone's density (0), lower tail (1) and upper tail (2). Up to n = KS_LOOP the sum is the upper tail and the
    lower one and the density are worked at rising precision. Above it the one loop of `_ks1_long`: the lower tail
    is 1 less the upper one, which is not answered where that leaves fewer than 19 digits of it (a lower tail below
    1e-8)."""
    if int(n) <= KS_LOOP:
        if which == 2:
            return _ks1_loop(x, n, False)
        return stable(lambda: -_ks1_loop(x, n, True)) if which == 0 else stable(lambda: 1 - _ks1_loop(x, n, False))
    upper, slope = _ks1_long(x, n)
    if which == 0:
        return -slope
    if which == 2:
        return upper
    lower = 1 - upper
    if not lower > mpf(10) ** -8:
        raise NotReached("ksone at n = %d: a lower tail below 1e-8 is not formed as 1 less the upper one" % int(n))
    return lower


def _binom_lower(count, p, most):
    """P(B <= most) of a binomial B of `count` trials at p, 0 < p < 1: the mass at `most` through the gamma
    function's logarithm, then the masses below it by their ratio t / (count - t + 1) (1 - p) / p, ended at one
    below 2^-(prec + 8) of the sum (all of one sign)."""
    if most >= count:
        return mpf(1)
    term = mp.exp(loggamma(count + 1) - loggamma(most + 1) - loggamma(count - most + 1) + most * log(p)
                  + (count - most) * log1p(-p))
    total, ratio, floor_ = term, (1 - p) / p, mpf(2) ** -(mp.prec + 8)
    for t in range(most, 0, -1):
        term = term * t / (count - t + 1) * ratio
        total += term
        if term <= floor_ * total:
            break
    return total


def _ks1_raw(n):
    """E (D_n^+)^k, k = 1 .. 4, as finite sums. E D^k = k int_0^1 x^(k-1) P(D >= x) dx, and Birnbaum and Tingey's
    term j, C(n, j) x (x + a)^(j-1) (1 - a - x)^(n-j) on 0 <= x <= 1 - a with a = j / n, integrates in t = x + a,
    x^k = (t - a)^k opened by the binomial theorem, to incomplete beta functions of whole shapes, which are binomial
    tails:
        E D^k = k! n! / (n + k)!
                + k sum_(j=1..n-1) sum_(i=0..k) C(k, i) (-a)^(k-i) c(i, j) P(Bin(n + i, a) <= j + i - 1),
        c(0, j) = 1 / j,   c(i, j) = (j+1) .. (j+i-1) / ((n+1) .. (n+i)).
    n^2 / 2 masses of binomial laws a moment's order; the sum over i cancels to about (2 sqrt(n))^-k of its terms
    and the working is 40 digits wider. The mean is also n! / (2 n^(n+1)) sum_(k<n) n^k / k!, and at n = 1 the
    moments are 1 / (k + 1) (the tool test's closed values; it also holds the four against the integral of the
    density). Lane w832d: as integrals of the density over 48 corners these were the unit over the time limit."""
    n = int(n)
    with mp.workdps(mp.dps + 40):
        sums = [mpf(0)] * 4
        for j in range(1, n):
            a = mpf(j) / n
            lower = [_binom_lower(n + i, a, j + i - 1) for i in range(5)]
            weights = [mpf(1) / j]
            for i in range(1, 5):
                weights.append((weights[-1] * (j + i - 1) if i > 1 else mpf(1)) / (n + i))
            for k in range(1, 5):
                sums[k - 1] += mp.fsum(mp.binomial(k, i) * (-a) ** (k - i) * weights[i] * lower[i]
                                       for i in range(k + 1))
        return [+(mp.factorial(k) * mp.exp(loggamma(n + 1) - loggamma(n + k + 1)) + k * sums[k - 1])
                for k in range(1, 5)]


def _ks1_breaks(n):
    """(the unit pieces' break points, the wide panels' break points) of ksone's density: it is a polynomial
    between successive m / n, and across m / n its term (m/n - x)^m leaves a jump in the m-th derivative only. The
    first 48 pieces one by one; past them panels of six pieces (the jumps inside them are of the 49th order and
    beyond, below 1e-28 of the panel's rule) out to x^2 = 104 / (2n), where the upper tail is below e^-104 = 7e-46
    by Dvoretzky, Kiefer, Wolfowitz and Massart's bound: what is left out of the entropy is below 1e-42."""
    last = min(mpf(1), sqrt(mpf(104) / (2 * n)))
    pieces = min(n, 48, int(mp.ceil(last * n)))
    units = [mpf(m) / n for m in range(pieces + 1)]
    wide = [units[-1]]
    while wide[-1] < last:
        wide.append(min(mpf(1), wide[-1] + mpf(6) / n))
    return units, wide


def _ks1_entropy(n, more=False):
    """-int f log f of ksone by Gauss and Legendre's rule on `_ks1_breaks`' panels: 12 points a unit piece and 12 a
    wide panel in the tool's first working, 14 and 16 in its second (two rules, which must agree to 1e-16). On a
    piece the density is one polynomial; f log f is analytic about the piece out to the nearest zero of that
    polynomial's continuation, which lies where the neighbouring piece's own term (m/n - x)^m has grown to the
    density's size: 1.8 pieces away at m = 3 and farther at every other m, so the rule's error falls like 9^(-2N)
    at worst (1e-23 at 12 points). The density's sum is worked at 30 digits in the first working and at 38 in the
    second (some thousand terms of one sign in the tail, cancelling to 1 / (n x) in the slope: 24 digits are
    left). `more`: also the integrals of f, x f, .., x^4 f by the same rule (the tool test holds `_ks1_raw` against
    them)."""
    n = int(n)
    first = LEVEL["split"] == 1
    units, wide = _ks1_breaks(n)

    def values(x):
        with mp.workdps(30 if first else 38):
            f = -_ks1_terms(x, n)[1]
            lead = -f * log(f) if f > 0 else mpf(0)
            return (lead, f, x * f, x * x * f, x ** 3 * f, x ** 4 * f) if more else (lead,)

    sums = panel_sum(values, units, 12 if first else 14)
    if len(wide) > 1:
        sums = [a + b for a, b in zip(sums, panel_sum(values, wide, 12 if first else 16))]
    return sums if more else sums[0]


def _from_raw(raws):
    """(mean, variance, skewness, excess kurtosis) from the raw moments E X .. E X^4 (the caller's working is wide
    enough for the differences)."""
    r1, r2, r3, r4 = raws
    var = r2 - r1 * r1
    third = r3 - 3 * r1 * r2 + 2 * r1 ** 3
    fourth = r4 - 4 * r1 * r3 + 6 * r1 * r1 * r2 - 3 * r1 ** 4
    return r1, var, third / var ** (mpf(3) / 2), fourth / var ** 2 - 3


def _stated(want, stats, entropy):
    """A law's own moments as `Frozen.moments` returns them: the four of `stats` and the entropy by its rule."""
    out = {"_scale": mpf(1)}
    if any(m in want for m in ("mean", "var", "sk")):
        with mp.workdps(mp.dps + 40):
            mean, var, skew, kurt = (+v for v in stats())
        out.update({"_scale": sqrt(var), "mean": mean, "var": var, "sk": [skew, kurt]})
    if "entropy" in want:
        out["entropy"] = entropy()
    return {key: value for key, value in out.items() if key == "_scale" or key in want}


def _ks1_moments(want, n):
    if int(n) > KS1_MOMENTS:
        return None
    return _stated(want, lambda: _from_raw(_ks1_raw(n)), lambda: _ks1_entropy(n))


def _ks1_loop(x, n, deriv):
    """Birnbaum and Tingey: P(D_n^+ >= x) = x sum_(j <= n (1-x)) C(n, j) (x + j/n)^(j-1) (1 - x - j/n)^(n-j), or its
    derivative in x term by term."""
    n = int(n)
    top = int(mp.floor(n * (1 - x)))
    total, binom = mpf(0), mpf(1)
    for j in range(top + 1):
        a, b = x + mpf(j) / n, 1 - x - mpf(j) / n
        if deriv and j == 0:
            term = -n * b ** (n - 1)  # the term (1 - x)^n
        elif deriv and b == 0:
            term = mpf(0)  # x is this term's end: the slope from the right is the next piece's
        elif deriv:
            term = a ** (j - 1) * b ** (n - j) + x * (j - 1) * a ** (j - 2) * b ** (n - j)
            if n - j >= 1:
                term -= x * (n - j) * a ** (j - 1) * b ** (n - j - 1)
        elif j == 0:
            term = b ** n
        else:
            term = x * a ** (j - 1) * b ** (n - j)
        total += binom * term
        binom = binom * (n - j) / (j + 1)
    return total


_KS1 = "D_n^+ = sup_x (F_n(x) - F(x)), the one-sided statistic of n points"
law("ksone", doc=_KS1, support=UNIT, scan=False, direct=True,
    corners=lambda n: [mpf(m) / int(n) for m in range(1, min(int(n), 49))],
    pdf=lambda x, n: _ks1_tail(x, n, 0), sf=lambda x, n: _ks1_tail(x, n, 2), cdf=lambda x, n: _ks1_tail(x, n, 1),
    moments_own=_ks1_moments,
    note="Birnbaum and Tingey's finite sum is the upper tail; the lower one is 1 less it at rising precision (the "
    "law has no sum of one sign on that side); the density's jumps at m / n are corners of the integrals; past "
    "n = 20000 the sum's every term in one loop at 34 and at 44 digits; the moments are exact sums of binomial "
    "tails and the entropy Gauss and Legendre's rule piece by piece (up to n = 5000)")


_KS2 = {}


def _ks2_all(x, n, want):
    """kstwo below 1/2: (density or None, lower tail, upper tail) from ONE working of the matrix
    (agrid_forms.ks2_matrix; the density's vector only with `want`), kept for the point. The upper tail is 1 less
    the lower one, so the working is wider by the bits that difference loses: the upper tail is at least the
    one-sided statistic's, whose rate is at most 2 x atanh(x) a point (the divergence of (1 + x) / 2 from (1 - x) / 2),
    so n 2 x atanh(x) / log 2 bits, 2 log2(n) for the power of n before the rate, and 48 over. An upper tail that
    comes out below that guard is not answered. (Before lane w832c the upper tail was the matrix at rising
    precision, three workings of it in mp numbers: 300 s at n = 1000, x = 0.2.)"""
    n = int(n)
    key = (x, n, mp.prec, bool(want))
    if key not in _KS2 and want is False and (x, n, mp.prec, True) in _KS2:
        key = (x, n, mp.prec, True)
    if key not in _KS2:
        guard = int(n * 2 * x * mp.atanh(x) / log(2)) + 2 * n.bit_length() + 48
        with mp.workprec(mp.prec + guard):
            value, slope = ks2_matrix(x, n, want)
            upper = 1 - value
            if not upper > mpf(2) ** -(guard - 40):
                raise NotReached("kstwo at n = %d: the upper tail is below the bits 1 less the matrix's value keeps"
                                 % n)
            out = (+slope if want else None, +value, +upper)
        if len(_KS2) > 64:
            _KS2.clear()
        _KS2[key] = out
    return _KS2[key]


def _ks2_form(x, n, which):
    if 2 * x >= 1:  # both one-sided events cannot happen together: exactly twice the one-sided tail
        if which == 0:
            return stable(lambda: -2 * _ks1(x, n, True))
        return 2 * _ks1(x, n, False) if which == 2 else stable(lambda: 1 - 2 * _ks1(x, n, False))
    return _ks2_all(x, n, which == 0)[which]


def _ks2_moments(want, n):
    """kstwo's mean, variance, skewness, excess kurtosis and entropy. The law is a polynomial of degree n on each of
    the 2n - 1 pieces between successive p / (2n), so each piece is integrated by Gauss and Legendre's rule: 12 points
    a piece in the tool's first working, 14 in its second (two rules, which must agree to 1e-16), of f, x f, ..,
    x^4 f and -f log f, the density below 1/2 by the matrix's own slope. THE CHECK: the rule's sum of f must be 1 to
    1e-20, or nothing is answered. THE COST is n^4 products (the matrix of 2 n d rows, n products of it, at 12 points
    of 2n pieces): a minute at n = 80 and over the tool's limit past n = 120, where no answer is attempted (lane w832d:
    the grid's moments of this law are asked at n = 80 for that reason; at n = 1 the law is uniform on (1/2, 1):
    mean 3/4, variance 1/48, entropy -log 2, the tool test's closed values)."""
    n = int(n)
    if n > KS2_MOMENTS:
        raise NotReached("kstwo's moments at n = %d: the rule is n^4 products of the matrix, over the time limit "
                         "past n = %d" % (n, KS2_MOMENTS))
    breaks = [mpf(p) / (2 * n) for p in range(1, 2 * n + 1)]

    def values(x):
        f = _ks2_form(x, mpf(n), 0)
        return (f, x * f, x * x * f, x ** 3 * f, x ** 4 * f, -f * log(f) if f > 0 else mpf(0))

    with mp.workdps(mp.dps + 10):
        sums = panel_sum(values, breaks, 12 if LEVEL["split"] == 1 else 14)
        if abs(sums[0] - 1) > mpf(10) ** -20:
            raise NotReached("kstwo's moments: the rule's mass is %s, not 1" % mp.nstr(sums[0], 30))
        return _stated(want, lambda: _from_raw(sums[1:5]), lambda: +sums[5])


law("kstwo", doc="D_n = sup_x |F_n(x) - F(x)|, the two-sided statistic of n points", direct=True, scan=False,
    support=lambda n: (1 / (2 * mpf(int(n))), mpf(1)),
    pdf=lambda x, n: _ks2_form(x, n, 0), cdf=lambda x, n: _ks2_form(x, n, 1), sf=lambda x, n: _ks2_form(x, n, 2),
    moments_own=_ks2_moments,
    note="below 1/2 Durbin's matrix (the lower tail; the upper is 1 less it, the working as much wider as that "
    "difference loses); from 1/2 twice the one-sided law's sum; the moments by a rule on each of the law's 2n "
    "pieces, up to n = 120")


# ---- irwinhall ----------------------------------------------------------------------------------------------------------
def _ih_exact(x, n, which):
    """The sum of n uniforms by the spline's alternating sum, in exact rationals."""
    n = int(n)
    if which == 2:
        x, which = n - x, 1
    xq = to_fraction(x)
    total, binom = Fraction(0), 1
    power = n - 1 if which == 0 else n
    for k in range(int(mp.floor(x)) + 1):
        total += (-1) ** k * binom * (xq - k) ** power
        binom = binom * (n - k) // (k + 1)
    total /= int(mp.factorial(power))
    return mpf(total.numerator) / total.denominator


def _ih_line(x, n, which):
    """Above 300 terms: the inversion integral of the moment generating function ((e^z - 1) / z)^n on the line through
    its saddle, where the integrand does not cancel; the tail's own side decides the sign of the line's real part."""
    n = int(n)
    if which == 1 and 2 * x > n:
        return 1 - _ih_line(x, n, 2)
    if which == 2 and 2 * x < n:
        return 1 - _ih_line(x, n, 1)
    with mp.workdps(mp.dps + 30):
        if 2 * x == n:
            sigma = mpf(0)
        else:
            sigma = solve_up(lambda s: 1 / om(s) - 1 / s - x / n, tol_digits=mp.dps - 20, start=12 * (x / n - mpf(1) / 2))
        floor_ = sqrt(mpf(3) / n)
        if which == 1:
            sigma = min(sigma, -floor_)
        elif which == 2:
            sigma = max(sigma, floor_)

        def h(t):
            z = mpc(sigma, t)
            w = expm1(z) / z if z != 0 else mpf(1)
            v = exp(n * log(w) - z * x)
            return mp.re(v if which == 0 else (-v / z if which == 1 else v / z))

        return auto_quad(h, 0, mp.inf, split=LEVEL["split"]) / mp.pi


def _ih(x, n, which):
    return _ih_exact(x, n, which) if n <= 300 else _ih_line(x, n, which)


def _ih_quantile(q, upper, n):
    """Past 300 terms each tail is an inversion integral, a second or more a value, and the law is n / 2 wide in
    the piece's variable but sqrt(n / 12) wide in itself: the root is taken in v = (x - n/2) / sqrt(n/12), out from
    the normal law's quantile (at n = 1e6 the two differ by a hundredth of a standard deviation at 37 of them) in
    steps from 1/50, judged on the logarithm of the tail on q's side; some ten values of the tail, and a bracket
    that has not closed in sixty is not answered."""
    if n <= 300:
        return None
    small = 2 * q <= 1
    which = (2 if upper else 1) if small else (1 if upper else 2)  # the tail that is small at the root
    level = log(q) if small else log1p(-q)
    spread = sqrt(n / 12)
    start = norm_start(q if small else 1 - q)

    def g(v):
        x = n / 2 + spread * v
        if x <= 0 or x >= n:
            value = mpf(1 if (x <= 0) == (which == 2) else 0)
        else:
            value = _ih_line(x, n, which)
        gap = (-mp.inf if value <= 0 else log(value)) - level
        return gap if which == 1 else -gap

    v = solve_up(g, tol_digits=22, start=-start if which == 1 else start, step=mpf(1) / 50,
                 atol=mpf(10) ** -22, steps=60, strict=True)
    return n / 2 + spread * v


def _ih_density(x, n):
    """The spline's density 1 / (n-1)! sum_(k <= x) (-1)^k C(n, k) (x - k)^(n-1) in mp numbers, on the half of the
    support x is mirrored to (the law is symmetric about n / 2). The terms are at most 2^n (n/2)^(n-1) / (n-1)!,
    about e^n 2^n: the working is 2.5 n + 40 bits wider, so the sum keeps the context's digits (`_ih_exact` forms
    the same sum in exact rationals, a hundred times dearer a value: the tool test holds one against the other)."""
    n = int(n)
    if 2 * x > n:
        x = n - x
    with mp.workprec(mp.prec + int(2.5 * n) + 40):
        total, binom = mpf(0), 1
        for k in range(int(mp.floor(x)) + 1):
            total += (-1) ** k * binom * (x - k) ** (n - 1)
            binom = binom * (n - k) // (k + 1)
        return +(total / mp.factorial(n - 1))


def _ih_entropy(n, count=None):
    """The entropy of the sum of n uniforms. The two end pieces in closed form: on (0, 1) the density is
    x^(n-1) / (n-1)!, and -int_0^1 f log f = ((n-1) / n + log (n-1)!) / n!. Each piece (m, m+1) between them, where
    the density is one positive polynomial, by Gauss and Legendre's rule: 10 points in the tool's first working, 12
    in its second (two rules, which must agree to 1e-16), or `count` of them. THE REGIME: 16 <= n <= 300. A piece's
    polynomial continued off its piece has its nearest zero where the neighbouring piece's term
    C(n, k) (x - k)^(n-1) / (n-1)! has grown to the density's size, ten pieces away about the centre at n = 64 (and
    half a piece away only on the pieces whose density is below 1e-60), so the rule's error there is below 1e-30;
    at a small n the zeros are beside the piece (n = 3: the middle piece 3/4 - t^2 has them 0.37 from its ends and
    ten points leave 1e-10), and below n = 16 None is answered (the integral of -f log f is taken, cheap there).
    At n = 1 it is 0, at n = 2 the two end pieces, 1/2; at n = 3 the middle piece has an elementary integral, which
    the tool test holds the rule against at 40 points. Lane w832d: as the integral of the exact rationals' density
    over n pieces of mpmath's adaptive rule this was the unit over the time limit at n = 64 and 65. None past
    n = 300 (the law's forms are inversion integrals there)."""
    n = int(n)
    if n == 1:
        return mpf(0)
    ends = 2 * ((mpf(n - 1) / n + loggamma(n)) / mp.factorial(n))
    if n == 2:
        return ends
    if count is None and not 16 <= n <= 300:
        return None

    def values(x):
        f = _ih_density(x, n)
        return (-f * log(f) if f > 0 else mpf(0),)

    return ends + panel_sum(values, [mpf(m) for m in range(1, n)], count or (10 if LEVEL["split"] == 1 else 12))[0]


law("irwinhall", doc="the sum of n independent standard uniforms (the n-fold convolution: the cardinal B-spline)",
    support=lambda n: (mpf(0), n), direct=True, scan=False, q_own=_ih_quantile,
    entropy_own=lambda n: _ih_entropy(n),
    stats=lambda n: (n / 2, n / 12, mpf(0), -mpf(6) / (5 * n)),
    corners=lambda n: [mpf(m) for m in range(1, int(n))] if n <= 300 else [],
    pdf=lambda x, n: _ih(x, n, 0), cdf=lambda x, n: _ih(x, n, 1), sf=lambda x, n: _ih(x, n, 2))


# ---- landau ---------------------------------------------------------------------------------------------------------
# WHICH LAW (lane w832d). scipy.stats.landau's docstring prints Landau's own integral,
#     phi(lam) = (1 / pi) int_0^inf exp(-t log t - lam t) sin(pi t) dt,
# and its code is Boost's landau at location 0 and scale 1: the stable law S1(alpha = 1, beta = 1), characteristic
# function exp(-|t| (1 + (2 i / pi) sign(t) log |t|)) (its _rvs is Chambers, Mallows and Stuck's formula for that
# law; its note gives loc = mu + 2 c / pi log c and scale = c for the parameters (mu, c) of the law whose member
# (0, pi / 2) is Landau's integral). The two are one family and not one member: with X SciPy's variable,
#     lam = (pi / 2) X + log(pi / 2)
# has the docstring's density. This table's first row was the docstring's integral in x itself, and every answer of
# the row disagreed with SciPy (the medians 1.3558 and 0.5756, the far tail 1 / x and 2 / (pi x)): the row is
# SciPy's code and the accuracy grid's own words ("SciPy's law: levy_stable at (1, 1)"); the docstring's formula is
# the member SciPy does not compute. So: f(x) = (pi / 2) phi(lam), F(x) = Phi_L(lam).
#
# THE FORM. Landau's Bromwich integral (1 / (2 pi i)) int exp(s log s + lam s) ds along the path through its saddle
# on which the exponent is real, s = rho e^(i theta) with log rho = -lam - theta cot(theta), is Zolotarev's real form
#     phi(lam) = (1 / pi) int_0^pi V e^-V d theta,   V = exp(b(theta) - lam),
#     b(theta) = log(theta / sin(theta)) - theta cot(theta)    (from -1 at 0 to +inf at pi),
# and its integral in lam,  Phi_L(lam) = (1 / pi) int_0^pi e^-V d theta,  1 - Phi_L = (1 / pi) int_0^pi (1 - e^-V):
# three integrands of one sign for every lam, each tail by its own (the row before had the tail next to 1 as 1 less
# the other and an oscillating integrand on one side). Near theta = pi, at the distance d, b is
# log((pi - d) / sin d) + (pi - d) cot d: no difference of near numbers at either end.
def _landau_b(side, d):
    if side == 0:
        return log(d / mp.sin(d)) - d * mp.cos(d) / mp.sin(d)
    return log((mp.pi - d) / mp.sin(d)) + (mp.pi - d) * mp.cos(d) / mp.sin(d)


def _landau(x, which):
    """SciPy's landau at x: its density (0), lower tail (1) or upper tail (2), by the note above."""
    lam = mp.pi / 2 * x + log(mp.pi / 2)

    def h_end(piece, side, d):
        y = _landau_b(side, d) - lam
        if y > 2000:  # V = e^y past e^2000: e^-V is below every float64 and so is its logarithm
            return mpf(1) if which == 2 else mpf(0)
        v = mp.exp(y)
        if which == 0:
            return mp.exp(y - v)
        return mp.exp(-v) if which == 1 else -mp.expm1(-v)

    value = auto_quad(lambda t: mpf(0), 0, mp.pi, h_end=h_end, split=LEVEL["split"]) / mp.pi
    return value * mp.pi / 2 if which == 0 else value


def _landau_moments(want, **shapes):
    """The upper tail is 2 / (pi x): the mean's integral diverges on that side alone and the variance with it, so
    by the rule of every law here (the `tails`) the mean and the variance are +inf and the skewness and kurtosis
    have no value. (SciPy's _stats returns nan for all four.) Nothing is integrated. The entropy is not given: it
    is an integral of these integrals (some 3000 of them, a quarter of a second each) and no form of one layer is
    known for it; the grid takes SciPy's constant for it, which SciPy's source says was computed with mpmath."""
    out = {"_scale": mpf(1), "mean": mp.inf, "var": mp.inf, "sk": [mp.nan, mp.nan]}
    return {key: value for key, value in out.items() if key == "_scale" or key in want}


law("landau", doc="SciPy's code (Boost's landau(0, 1)): the stable law S1(1, 1); with lam = (pi/2) x + log(pi/2), "
    "f(x) = (pi/2) phi(lam), phi(lam) = (1/pi) int_0^inf exp(-t log t - lam t) sin(pi t) dt the docstring's integral",
    support=LINE, direct=True, tails=lambda **s: (mp.inf, 1), pdf=lambda x: _landau(x, 0),
    cdf=lambda x: _landau(x, 1), sf=lambda x: _landau(x, 2), moments_own=_landau_moments,
    note="each of the density and the two tails is Zolotarev's integral of one sign over (0, pi)")


# ---- levy_stable (alpha != 1), SciPy's default parameterization S1 ---------------------------------------------------------
def _ls_int(x, alpha, beta, kind):
    """Zolotarev's integrals in Nolan's form for x > 0 (S1: the law is cut at 0): over theta in (-theta0, pi/2) of
    g e^-g (pdf), e^-g or 1 - e^-g (the tails), g = x^(alpha/(alpha-1)) V(theta)."""
    theta0 = mp.atan(beta * mp.tan(mp.pi * alpha / 2)) / alpha
    width = mp.pi / 2 + theta0
    if width <= mpf(10) ** -(mp.dps - 5):
        return mpf(0)
    power = x ** (alpha / (alpha - 1))
    lead = mp.cos(alpha * theta0) ** (1 / (alpha - 1))
    # A law skewed to its end (alpha > 1, beta tan(pi alpha / 2) at its largest): alpha times the range's width is
    # pi exactly, and at the distance d1 from the upper end sin(alpha d0) = sin(alpha d1) and
    # cos((alpha - 1) d0 + theta0) = sin((alpha - 1) d1). Formed from d0 = width - d1 they were a rounding below 0
    # at a d1 of 1e-50 and a negative number was raised to a power (levy_stable(1.999, -1) at x = 5: lane w832c).
    at_pi = abs(alpha * width - mp.pi) <= mpf(10) ** -(mp.dps - 8)

    def h_end(piece, side, d):
        d0, d1 = (d, width - d) if side == 0 else (width - d, d)
        if side == 1 and at_pi:
            low, turn = mp.sin(alpha * d1), mp.sin((alpha - 1) * d1)
        else:
            low, turn = mp.sin(alpha * d0), mp.cos((alpha - 1) * d0 + theta0)
        g = power * lead * (mp.sin(d1) / low) ** (alpha / (alpha - 1)) * turn / mp.sin(d1)
        return g * exp(-g) if kind == "pdf" else (exp(-g) if kind == "exp" else om(g))

    return auto_quad(lambda t: mpf(0), -theta0, mp.pi / 2, h_end=h_end, split=LEVEL["split"])


def _ls(x, alpha, beta, which):
    if alpha == 1:
        raise NotReached("levy_stable at alpha = 1 is not in this table (landau is)")
    if x < 0:
        return _ls(-x, alpha, -beta, (0, 2, 1)[which])
    theta0 = mp.atan(beta * mp.tan(mp.pi * alpha / 2)) / alpha
    below = (mp.pi / 2 - theta0) / mp.pi  # F(0)
    if x == 0:
        return (gamma(1 + 1 / alpha) * mp.cos(theta0) * mp.cos(alpha * theta0) ** (1 / alpha) / mp.pi, below,
                1 - below)[which]
    if which == 0:
        return alpha / (mp.pi * abs(alpha - 1) * x) * _ls_int(x, alpha, beta, "pdf")
    if which == 1:
        return below + _ls_int(x, alpha, beta, "exp" if alpha < 1 else "one") / mp.pi
    return _ls_int(x, alpha, beta, "one" if alpha < 1 else "exp") / mp.pi


law("levy_stable", doc="characteristic function exp(-|t|^alpha (1 - i beta sign(t) tan(pi alpha / 2))) (S1, "
    "alpha != 1); f(x) = (1 / (2 pi)) int phi(t) e^(-ixt) dt", support=LINE, direct=True,
    sym=lambda alpha, beta: beta == 0, tails=lambda alpha, beta: (alpha, alpha),
    # the entropy's integral of a symmetric law past alpha = 1 takes the density as its series
    # (agrid_forms.stable_sym_density) and its cut points from the law's own scale, 1: as an integral of Zolotarev's
    # integral it was the unit over the time limit (lane w832d)
    pdf_m=lambda alpha, beta: (lambda x: stable_sym_density(x, alpha)) if (beta == 0 and 1 < alpha <= 2) else None,
    spread=lambda alpha, beta: (mpf(0), mpf(1)) if (beta == 0 and 1 < alpha <= 2) else None,
    pdf=lambda x, alpha, beta: _ls(x, alpha, beta, 0), cdf=lambda x, alpha, beta: _ls(x, alpha, beta, 1),
    sf=lambda x, alpha, beta: _ls(x, alpha, beta, 2),
    note="the inversion integral is worked in Zolotarev's real form (Nolan 1997, theorem 1, moved to S1): integrands "
    "of one sign for the density and for each tail")


# ---- studentized_range -----------------------------------------------------------------------------------------------
# The law is a double integral with no closed inner one beyond k = 2: with s = sqrt(chi2_nu / nu) and W_k the law of
# the range of k standard normal variables,
#     cdf(x) = E_s W_k(s x),   W_k(w) = k int phi(z) [Phi(z + w) - Phi(z)]^(k-1) dz,
#     pdf(x) = E_s s W_k'(s x), W_k'(w) = k (k-1) int phi(z) phi(z + w) [Phi(z + w) - Phi(z)]^(k-2) dz,
# and the upper tail E_s (1 - W_k(s x)). Before lane w832c both integrals were adaptive, one inside the other (some
# 1e7 normal tails a value: every point was over the time limit). Now each is the TRAPEZOID RULE on a window known
# beforehand, which for an integrand analytic about the line converges like exp(-2 pi d / h), d the half width of the
# strip the integrand is analytic and bounded in:
#   inner, in z: the integrand is log-concave, about a Gaussian of deviation sigma = (1 + (k-1) c)^(-1/2) (density:
#       (2 + (k-2) c)^(-1/2)), c = w phi(w/2) / (2 Phi(w/2) - 1) the curvature of log(Phi(z + w) - Phi(z)) at its
#       centre -w/2, the least it has anywhere; its edges where Phi(z) is about 1/k have the scale
#       (1 + 2 log k)^(-1/2). The step is 2/5 of the lesser of the two (a Gaussian of that deviation: an error of
#       exp(-2 pi^2 / 0.16) = 1e-53), the window 12.9 sigma each side of the centre (the integrand below e^-83 of its
#       peak: 1e-36).
#   outer, in u = log s: the weight is exp(nu (u - (e^(2u) - 1) / 2)), a Gaussian of deviation (2 nu)^(-1/2) at a
#       large nu and analytic in |Im u| < pi/4 at any; the step is the lesser of 1/16 (exp(-2 pi 0.7 16) = 3e-31) and
#       2/5 of that deviation, the window where the weight is above e^-138 of its peak, and of its points those where
#       the integrand is above e^-83 of its own largest (found on every eighth point, one such stride kept each side).
# THE BOUND: 1e-30 of each integral. The upper tail's inner factor is 1 - W_k, a difference: the upper tail is right to
# 1e-30 absolutely and is not answered below 1e-18. The second working halves both steps (LEVEL["split"]) and must
# agree with the first to 1e-16: a k for which the stated scales are too wide is reported, not answered.
SR_SPAN, SR_DROP, SR_KEEP = mpf("12.9"), 138, 83
_SR = {}


def _sr_inner(w, k, kind):
    """int phi(z) [Phi(z+w) - Phi(z)]^(k-1) dz ("cdf"), or int phi(z) phi(z+w) [Phi(z+w) - Phi(z)]^(k-2) dz ("pdf")."""
    c = w * phi(w / 2) / erf(w / (2 * sqrt(2)))
    if kind == "cdf":
        power, curve = k - 1, (k - 1) * c + 1
        centre = -(w / 2) * (k - 1) * c / curve
    else:
        power, curve = k - 2, (k - 2) * c + 2
        centre = -w / 2
    sigma = 1 / sqrt(curve)
    # Past k = 16 the step is 1/5 of the scale, not 2/5: the edge is exp(-k Phi(z)), which off the line grows like
    # exp(k |Phi(z)| e^(y^2/2)) where cos(z y) < 0 (from |y| = pi / (2 |z|) on), so the strip the rule's bound takes
    # is narrower than a Gaussian's. At k = 1000 the two workings of the lower tail differed by 3e-16 at 2/5 (the
    # error of the wider step, exp(-2 pi 0.7 / 0.104) times that growth); at 1/5 the same bound is 1e-34 (lane w832d).
    share = mpf(2) / 5 if k <= 16 else mpf(1) / 5
    step = share * min(sigma, 1 / sqrt(1 + 2 * log(k))) / LEVEL["split"]
    count = int(mp.ceil(SR_SPAN * sigma / step))
    power = int(power) if power == int(power) else power
    total = mpf(0)
    for j in range(-count, count + 1):
        z = centre + j * step
        body = nmass(z, z + w)
        if not body > 0:
            continue
        value = phi(z) * body ** power
        if kind == "pdf":
            value *= phi(z + w)
        total += value
    return total * step


def _sr_rule(x, k, df, kind):
    """"cdf": (lower tail, upper tail); "pdf": the density. The rule of the note above, kept for the point."""
    split = LEVEL["split"]
    key = (kind, x, k, df, mp.prec, split)
    if key in _SR:
        return _SR[key]
    with mp.workdps(mp.dps + 15):
        def weight(u):
            return df * (u - expm1(2 * u) / 2)

        ends = []
        for sign in (-1, 1):
            far, near = mpf(sign), mpf(0)
            while weight(far) > -SR_DROP:
                far *= 2
            for _ in range(60):
                mid = (near + far) / 2
                if weight(mid) > -SR_DROP:
                    near = mid
                else:
                    far = mid
            ends.append(far)
        lo, hi = ends
        step = min(mpf(1) / 16, mpf(2) / 5 / sqrt(2 * df)) / split
        count = int(mp.ceil((hi - lo) / step))
        stride = 8 * split
        values = {}

        def at(j):
            if j not in values:
                u = lo + j * step
                inner = _sr_inner(x * exp(u), k, kind)
                size = exp(weight(u))
                if kind == "cdf":
                    values[j] = (size * k * inner, size * max(1 - k * inner, mpf(0)))
                else:
                    values[j] = (size * exp(u) * inner,)
            return values[j]

        coarse = list(range(0, count + 1, stride))
        parts = 2 if kind == "cdf" else 1
        first, last = count, 0
        for part in range(parts):
            top = max(at(j)[part] for j in coarse)
            if not top > 0:
                continue
            alive = [j for j in coarse if at(j)[part] >= top * exp(-SR_KEEP)]
            first, last = min(first, alive[0] - stride), max(last, alive[-1] + stride)
        first, last = max(first, 0), min(last, count)
        sums = [mp.fsum(at(j)[part] for j in range(first, last + 1)) for part in range(parts)]
        lead = exp(log(2) + df / 2 * log(df / 2) - loggamma(df / 2) - df / 2) * step
        if kind == "cdf":
            out = (+(lead * sums[0]), +(lead * sums[1]))
        else:
            out = +(lead * k * (k - 1) * sums[0])
    if len(_SR) > 64:
        _SR.clear()
    _SR[key] = out
    return out


def _sr_upper(x, k, df):
    value = _sr_rule(x, k, df, "cdf")[1]
    if not value > mpf(10) ** -18:
        raise NotReached("the studentized range's upper tail below 1e-18 is not formed by this rule (its inner factor "
                         "is 1 less the range's law)")
    return value


_SR_ROOT = {}


def _sr_quantile(q, upper, k, df):
    """The studentized range's quantile: the root of log(tail) = log(q) on q's side, by Newton's steps in v = log x
    (the slope of the tail's logarithm is the density times x over the tail: one more working of the rule a step),
    kept inside the bracket the steps have found and, before there is one, within a factor e of the last point,
    then e^2, e^4 (each rule is seconds at k = 1000: before lane w832d a quantile was not attempted, forty tails of a
    bracketed root being minutes). It starts at x = 1 + 2 sqrt(2 log k), about the range's centre; the tool's
    second working starts at the first's root, where one step ends it. It is ended at a step below 1e-22 of v:
    the rule's own bound is 1e-30 of each tail."""
    small = 2 * q <= 1
    lower_side = small != upper
    level = log(q) if small else log1p(-q)
    key = (q, upper, k, df)

    def tail(x):
        return _sr_rule(x, k, df, "cdf")[0] if lower_side else _sr_upper(x, k, df)

    v = _SR_ROOT.get(key, log(1 + 2 * sqrt(2 * log(k))))
    low = high = None
    cap = mpf(1)
    for _ in range(80):
        x = mp.exp(v)
        value = tail(x)
        gap = (log(value) if value > 0 else -mp.inf) - level
        g = gap if lower_side else -gap  # increasing in v
        if g < 0:
            low = v
        else:
            high = v
        slope = _sr_rule(x, k, df, "pdf") * x
        move = -g * value / slope if (slope > 0 and mp.isfinite(g)) else (cap if g < 0 else -cap) * 2
        if low is not None and high is not None:
            new = v + move
            if not low < new < high:
                new = (low + high) / 2
        else:
            if abs(move) > cap:
                move = cap if g < 0 else -cap
            new = v + move
            cap *= 2
        if abs(new - v) <= mpf(10) ** -22 * max(abs(new), mpf(1)):
            if len(_SR_ROOT) > 64:
                _SR_ROOT.clear()
            _SR_ROOT[key] = new
            return mp.exp(new)
        v = new
    raise NotReached("the studentized range's quantile did not settle in 80 steps")


def _sr_range_moments(k):
    """(E R, E R^2) of the range R of k standard normal variables: E R^n = n int_0^inf w^(n-1) (1 - W_k(w)) dw, in
    v = log w the trapezoid rule of w (1 - W_k) and of 2 w^2 (1 - W_k) from v = -80, step 1/16 (the tool's second
    working 1/32), on ONE pass of the inner rule. Below w = e^-40 the factor 1 - W_k is taken as 1 (W_k is below
    k w there: what that leaves out of either sum is below e^-80). The pass goes up until 1 - W_k has been below
    1e-33 twice running (the inner rule's own floor: its window leaves e^-83 of its peak out), which is past
    w = 17; what lies beyond is below 1e-31 of either moment. THE BOUND of the rule: the integrand is analytic in
    |Im v| < pi/2 and of the size of its real values in |Im v| <= 1/2, so the error is of the order
    exp(-2 pi (1/2) 16) = 1e-22, and the two workings must agree to 1e-16. At k = 2 the range is sqrt(2) |Z|:
    E R = 2 / sqrt(pi) and E R^2 = 2 (the tool test's closed values)."""
    step = mpf(1) / (16 * LEVEL["split"])
    first, second, quiet, j = mpf(0), mpf(0), 0, 0
    with mp.workdps(mp.dps + 15):
        while True:
            v = -80 + j * step
            w = mp.exp(v)
            above = 1 - k * _sr_inner(w, k, "cdf") if v > -40 else mpf(1)
            if above < mpf(10) ** -33:
                quiet += 1
                if quiet >= 2 and w > 1:
                    break
            else:
                quiet = 0
                first += w * above
                second += 2 * w * w * above
            j += 1
            if v > 12:
                raise NotReached("the range's upper tail did not fall below 1e-33 by w = e^12")
        return +(first * step), +(second * step)


def _sr_moments(want, k, df):
    """The studentized range is R / s, the range of k normal variables over an independent s = sqrt(chi2_nu / nu):
    E Q^n = E R^n E s^-n, E s^-n = (nu/2)^(n/2) Gamma((nu - n)/2) / Gamma(nu/2) (nu > n). The mean and the variance
    (the grid asks no more of this law; before lane w832d they were a third integral over the double sum and not
    attempted). At k = 2 the law is sqrt(2) |t_nu|: the mean 2 / sqrt(pi) E s^-1 and E Q^2 = 2 nu / (nu - 2)."""
    if not set(want) <= {"mean", "var"}:
        raise NotReached("the studentized range's moments are written for the mean and the variance")
    first, second = _sr_range_moments(k)
    inverse = lambda n: mp.exp(mpf(n) / 2 * log(df / 2) + loggamma((df - n) / 2) - loggamma(df / 2))  # noqa: E731
    mean = first * inverse(1) if df > 1 else mp.inf
    var = second * inverse(2) - mean * mean if df > 2 else mp.inf
    out = {"_scale": sqrt(var) if mp.isfinite(var) else mpf(1), "mean": mean, "var": var}
    return {key: value for key, value in out.items() if key == "_scale" or key in want}


law("studentized_range", doc="f(x; k, nu) = k (k-1) nu^(nu/2) / (Gamma(nu/2) 2^(nu/2-1)) int_0^inf int s^nu "
    "exp(-nu s^2/2) phi(z) phi(sx+z) [Phi(sx+z) - Phi(z)]^(k-2) dz ds", direct=True,
    pdf=lambda x, k, df: _sr_rule(x, k, df, "pdf"), cdf=lambda x, k, df: _sr_rule(x, k, df, "cdf")[0],
    sf=lambda x, k, df: _sr_upper(x, k, df), q_own=_sr_quantile, moments_own=_sr_moments,
    note="both integrals by the trapezoid rule on windows known beforehand (the note above the form: the bound "
    "1e-30, the upper tail not answered below 1e-18); a quantile by Newton's steps on the rule, the moments as the "
    "range's times the chi variable's")


# ---- closed raw moments E X^n, n = 1 .. 4, of the standardized law (each is held against an integral before use) ----
def _even(form):
    """A symmetric law's raw moments: 0 at an odd order."""
    return lambda n, **s: mpf(0) if n % 2 else form(n, **s)


def _gr(top, bottom):
    return exp(loggamma(top) - loggamma(bottom))


_HALF = mpf(1) / 2
RAW = {
    "expon": lambda n: mp.factorial(n),
    "uniform": lambda n: mpf(1) / (n + 1),
    "norm": _even(lambda n: mpf((1, 3)[n // 2 - 1])),
    "laplace": _even(lambda n: mp.factorial(n)),
    "logistic": _even(lambda n: (mp.pi ** 2 / 3, 7 * mp.pi ** 4 / 15)[n // 2 - 1]),
    "hypsecant": _even(lambda n: (mp.pi ** 2 / 4, 5 * mp.pi ** 4 / 16)[n // 2 - 1]),
    "lognorm": lambda n, s: exp(n * n * s * s / 2),
    "gibrat": lambda n: exp(mpf(n * n) / 2),
    "weibull_min": lambda n, c: gamma(1 + n / c),
    "weibull_max": lambda n, c: (-1) ** n * gamma(1 + n / c),
    "gamma": lambda n, a: _gr(a + n, a),
    "chi2": lambda n, df: mpf(2) ** n * _gr(df / 2 + n, df / 2),
    "chi": lambda n, df: mpf(2) ** (_HALF * n) * _gr((df + n) / 2, df / 2),
    "rayleigh": lambda n: mpf(2) ** (_HALF * n) * gamma(1 + _HALF * n),
    "maxwell": lambda n: mpf(2) ** (_HALF * n) * _gr((3 + mpf(n)) / 2, mpf(3) / 2),
    "halfnorm": lambda n: mpf(2) ** (_HALF * n) * _gr((1 + mpf(n)) / 2, _HALF),
    "pareto": lambda n, b: b / (b - n),
    "lomax": lambda n, c: mp.factorial(n) * _gr(c - n, c),
    "powerlaw": lambda n, a: a / (a + n),
    "beta": lambda n, a, b: beta_fn(a + n, b) / beta_fn(a, b),
    "arcsine": lambda n: beta_fn(n + _HALF, _HALF) / mp.pi,
    "betaprime": lambda n, a, b: beta_fn(a + n, b - n) / beta_fn(a, b),
    "f": lambda n, dfn, dfd: exp(n * log(dfd / dfn) + loggamma(dfn / 2 + n) + loggamma(dfd / 2 - n)
                                 - loggamma(dfn / 2) - loggamma(dfd / 2)),
    "invgamma": lambda n, a: _gr(a - n, a),
    "fisk": lambda n, c: (n * mp.pi / c) / mp.sin(n * mp.pi / c),
    "burr12": lambda n, c, d: d * beta_fn(d - n / c, 1 + n / c),
    "burr": lambda n, c, d: d * beta_fn(d + n / c, 1 - n / c),
    "mielke": lambda n, k, s: k / s * beta_fn((k + n) / s, 1 - n / s),
    "invweibull": lambda n, c: gamma(1 - n / c),
    "gengamma": lambda n, a, c: _gr(a + n / c, a),
    "nakagami": lambda n, nu: exp(loggamma(nu + _HALF * n) - loggamma(nu) - _HALF * n * log(nu)),
    "loglaplace": lambda n, c: c * c / (c * c - n * n),
    "halfgennorm": lambda n, beta: _gr((n + 1) / beta, 1 / beta),
    "loguniform": lambda n, a, b: a ** n * expm1(n * log(b / a)) / (n * log(b / a)),
    "t": _even(lambda n, df: exp(_HALF * n * log(df) + loggamma((mpf(n) + 1) / 2) + loggamma((df - n) / 2)
                                 - loggamma(df / 2)) / sqrt(mp.pi)),
    "dgamma": _even(lambda n, a: _gr(a + n, a)),
    "dweibull": _even(lambda n, c: gamma(1 + n / c)),
    "gennorm": _even(lambda n, beta: _gr((n + 1) / beta, 1 / beta)),
    "rdist": _even(lambda n, c: beta_fn((mpf(n) + 1) / 2, c / 2) / beta_fn(_HALF, c / 2)),
}
for _name, _form in RAW.items():
    LAWS[_name].raw = _form


# ---- closed differential entropies of the standardized law (each is held against an integral before use) -----------
digamma = mp.digamma


def lbeta(a, b):
    return loggamma(a) + loggamma(b) - loggamma(a + b)


def _gamma_entropy(a):
    return a + loggamma(a) + (1 - a) * digamma(a)


def _weibull_entropy(c):
    return mp.euler * (1 - 1 / c) - log(c) + 1


def _chi_entropy(df):
    """X = sqrt(2 G), G a gamma variable of shape df / 2."""
    return loggamma(df / 2) + (df - log(2) - (df - 1) * digamma(df / 2)) / 2


def _beta_entropy(a, b):
    return lbeta(a, b) - (a - 1) * digamma(a) - (b - 1) * digamma(b) + (a + b - 2) * digamma(a + b)


def _betaprime_entropy(a, b):
    """X = G1 / G2: E log X = psi(a) - psi(b), E log(1 + X) = psi(a + b) - psi(b)."""
    return lbeta(a, b) - (a - 1) * digamma(a) - (b + 1) * digamma(b) + (a + b) * digamma(a + b)


def _halfgennorm_entropy(beta):
    return 1 / beta + loggamma(1 / beta) - log(beta)


def _gausshyper_entropy(a, b, c, z):
    """With N(a, b, c) = B(a, b) 2F1(c, a; a + b; -z) = int_0^1 x^(a-1) (1-x)^(b-1) (1 + z x)^-c dx (the density is
    the integrand over N): E log X = d log N / da, E log(1 - X) = d log N / db, E log(1 + z X) = -d log N / dc, so
        h = log N - (a - 1) d log N / da - (b - 1) d log N / db - c d log N / dc,
    the three slopes by mpmath's differences at a raised precision, the whole at rising precision like every closed
    form (and held against the integral at moderate shapes before it is used). At c = 0 it is the beta law's
    entropy (the tool test's closed value). Lane w832d: at a = b = 0.001 the integral of -f log f has its mass
    1e-300000 from the two ends and its two workings agreed to 1e-15 only."""
    norm = lambda a_, b_, c_: lbeta(a_, b_) + log(mp.hyp2f1(c_, a_, a_ + b_, -z))  # noqa: E731
    return (norm(a, b, c) - (a - 1) * mp.diff(lambda t: norm(t, b, c), a)
            - (b - 1) * mp.diff(lambda t: norm(a, t, c), b) - c * mp.diff(lambda t: norm(a, b, t), c))


ENTROPY = {
    "gausshyper": _gausshyper_entropy,
    "norm": lambda: log(2 * mp.pi * mp.e) / 2,
    "expon": lambda: mpf(1),
    "uniform": lambda: mpf(0),
    "laplace": lambda: 1 + log(2),
    "logistic": lambda: mpf(2),
    "cauchy": lambda: log(4 * mp.pi),
    "halfcauchy": lambda: log(2 * mp.pi),
    "gumbel_r": lambda: 1 + mp.euler,
    "gumbel_l": lambda: 1 + mp.euler,
    "genextreme": lambda c: 1 + mp.euler * (1 - c),
    "lognorm": lambda s: (1 + log(2 * mp.pi)) / 2 + log(s),
    "gibrat": lambda: (1 + log(2 * mp.pi)) / 2,
    "gamma": _gamma_entropy,
    "dgamma": lambda a: _gamma_entropy(a) + log(2),
    "chi2": lambda df: _gamma_entropy(df / 2) + log(2),
    "chi": _chi_entropy,
    "rayleigh": lambda: _chi_entropy(mpf(2)),
    "maxwell": lambda: _chi_entropy(mpf(3)),
    "halfnorm": lambda: _chi_entropy(mpf(1)),
    "weibull_min": _weibull_entropy,
    "weibull_max": _weibull_entropy,
    "dweibull": lambda c: _weibull_entropy(c) + log(2),
    "gengamma": lambda a, c: a + loggamma(a) - log(abs(c)) + (1 / c - a) * digamma(a),
    "halfgennorm": _halfgennorm_entropy,
    "gennorm": lambda beta: _halfgennorm_entropy(beta) + log(2),
    "loggamma": lambda c: c + loggamma(c) - c * digamma(c),
    "nakagami": lambda nu: nu + loggamma(nu) + (_HALF - nu) * digamma(nu) - log(2) - log(nu) / 2,
    "invgamma": lambda a: a + loggamma(a) - (1 + a) * digamma(a),
    "beta": _beta_entropy,
    "rdist": lambda c: _beta_entropy(c / 2, c / 2) + log(2),
    "betaprime": _betaprime_entropy,
    "f": lambda dfn, dfd: _betaprime_entropy(dfn / 2, dfd / 2) + log(dfd / dfn),
    "t": lambda df: (df + 1) / 2 * (digamma((df + 1) / 2) - digamma(df / 2)) + log(df) / 2 + lbeta(df / 2, _HALF),
    "pareto": lambda b: 1 + 1 / b - log(b),
    "lomax": lambda c: 1 + 1 / c - log(c),
    "powerlaw": lambda a: 1 - 1 / a - log(a),
}
for _name, _form in ENTROPY.items():
    LAWS[_name].entropy = _form


# ---- a row with its shape values ------------------------------------------------------------------------------------
QUANTILE_CUTS = (1e-12, 1e-3, 0.5)
#: a closed moment and its integral at the moderate shapes agree to this (a wrong formula misses by far more)
HELD_TOL = 1e-14
_HELD = {}


class Frozen:
    """One law at its shape values, standardized (loc 0, scale 1): what the grid's methods are read from."""

    def __init__(self, name, shapes):
        if name not in LAWS:
            raise NotReached("the law %s is not in the table" % name)
        self.name, self.law = name, LAWS[name]
        self.shapes = {key: F(value) for key, value in shapes.items()}
        self.lo, self.hi = (mpf(v) for v in self.law.support(**self.shapes))
        self.notes = []
        self._closed = {"cdf": self.law.cdf is not None, "sf": self.law.sf is not None}
        self._cut_points = None
        self._for_integrals = None

    # -- the density and the tails at one point inside the support
    def _pdf_raw(self, x):
        return self.law.pdf(x, **self.shapes)

    def _pdf_end(self, piece, side, d):
        if self.law.pdf_end is not None and ((side == 0 and piece.lo == self.lo) or (side == 1 and piece.hi == self.hi)):
            value = self.law.pdf_end(side, d, **self.shapes)
            if value is not None:
                return value
        return self._pdf_raw(piece.lo + d if side == 0 else piece.hi - d)

    def pdf(self, x):
        try:
            return self._pdf_raw(x) if self.law.direct else stable(lambda: self._pdf_raw(x))
        except ZeroDivisionError:
            return mp.inf

    def _integral(self, h, h_end=None, hints=(), scan=None, **span):
        return auto_quad(h, self.lo, self.hi, corners=self.law.corners(**self.shapes),
                         hints=list(self.law.hints(**self.shapes)) + list(hints), split=LEVEL["split"],
                         scan=self.law.scan if scan is None else scan, h_end=h_end, **span)

    def tail(self, which, x):
        """cdf or sf at x, strictly inside the support."""
        if self._closed[which]:
            form = getattr(self.law, which)
            if self.law.direct:
                return form(x, **self.shapes)
            return stable(lambda: form(x, **self.shapes))
        span = {"stop": x} if which == "cdf" else {"start": x}
        with mp.workdps(mp.dps + 8):
            return +self._integral(self._pdf_raw, h_end=self._pdf_end if self.law.pdf_end else None, **span)

    def _tail_u(self, which, piece, u):
        """cdf or sf at the piece's point u: by the law's `tail_end` (a form in the distance to the support's end)
        where it has one for the end u is nearer, else at x."""
        x, _, side, d = piece.at(u)
        end = self.law.tail_end
        if end is not None and side is not None and self._closed[which]:
            form = lambda: end(which, side, d, **self.shapes)  # noqa: E731
            if form() is not None:
                return form() if self.law.direct else stable(form)
        return self.tail(which, x)

    def _check_closed(self, x, pdf):
        """A closed tail must have the density as its slope: a five-point difference of the smaller tail, each of
        its values worked as the tail itself is (at rising precision: at a fixed 40 digits more, a tail of 1e-300
        beside 1 came out 0, the check failed a correct form and the tail was integrated in one working and not in
        the other, lane w832b). The step stays a thousandth of the way to the nearest corner or end; a slope too
        flat to be told (below 1e-25 of the tail over the step) is not judged. Both workings make the check."""
        if self.law.direct or not (self._closed["cdf"] or self._closed["sf"]) or not pdf or mp.isinf(pdf):
            return
        near = [abs(x - c) for c in list(self.law.corners(**self.shapes)) + [self.lo, self.hi] if mp.isfinite(c)]
        if any(gap == 0 for gap in near):
            return
        for which in ("cdf", "sf"):
            if not self._closed[which]:
                continue
            value = self.tail(which, x)
            if not value or value > mpf(3) / 4:
                continue
            step = min([value / pdf / 1000] + [gap / 1000 for gap in near] + ([abs(x) / 10 ** 6] if x else []))
            if pdf * step < value * mpf(10) ** -25:
                continue
            form = getattr(self.law, which)
            with mp.workdps(mp.dps + 10):
                f = lambda t: stable(lambda: form(t, **self.shapes))  # noqa: E731
                slope = (f(x - 2 * step) - 8 * f(x - step) + 8 * f(x + step) - f(x + 2 * step)) / (12 * step)
            slope = slope if which == "cdf" else -slope
            if abs(slope - pdf) > mpf(10) ** -7 * abs(pdf):
                self._closed[which] = False
                self.notes.append("the closed %s does not have the density as its slope at %s (%s against %s): "
                                  "integrated instead" % (which, mp.nstr(x, 8), mp.nstr(slope, 12), mp.nstr(pdf, 12)))

    def xpoint(self, x):
        """{pdf, logpdf, cdf, logcdf, sf, logsf} at x (mp numbers; -inf for the logarithm of 0)."""
        x = mpf(x)
        zero, one = mpf(0), mpf(1)
        if x < self.lo or x > self.hi:
            pdf, cdf, sf = zero, (zero if x < self.lo else one), (one if x < self.lo else zero)
        else:
            at_end = x == self.lo or x == self.hi
            pdf = zero if (at_end and self.law.open) else self.pdf(x)
            if at_end:
                cdf, sf = (zero, one) if x == self.lo else (one, zero)
            else:
                self._check_closed(x, pdf)
                cdf, sf = self.tail("cdf", x), self.tail("sf", x)
        lg = lambda v: -mp.inf if v == 0 else log(v)  # noqa: E731
        # the logarithm of a tail above 1/2 is log1p of minus the other tail: it keeps the digits 1 - tiny has lost
        logcdf = log1p(-sf) if 2 * cdf > 1 else lg(cdf)
        logsf = log1p(-cdf) if 2 * sf > 1 else lg(sf)
        return {"pdf": pdf, "logpdf": lg(pdf), "cdf": cdf, "logcdf": logcdf, "sf": sf, "logsf": logsf}

    # -- quantiles: the root of the logarithm of the tail on q's side
    def quantile(self, q, upper=False, rough=False):
        """ppf(q), or isf(q) with upper. `rough`: to eight digits in 25, not verified (a cut point of an integral)."""
        q = mpf(q)
        if self.law.sym(**self.shapes) and 2 * q == 1:
            return mpf(0)
        if q <= 0 or q >= 1:
            return (self.lo if (q <= 0) != upper else self.hi)
        if self.law.q_own is not None:
            own = self.law.q_own(q, upper, **self.shapes)
            if own is not None:
                return own
        small = 2 * q <= 1
        which = "cdf" if small != upper else "sf"
        level = log(q) if small else log1p(-q)
        piece = Piece(self.lo, self.hi)
        if not self._closed[which] and not list(self.law.corners(**self.shapes)):
            # a tail that is an integral of the density: the root by Newton's steps on the mass (`_quantile_by_mass`)
            if rough:
                with mp.workdps(25):
                    return +piece.at(self._quantile_by_mass(which, level, piece, 8))[0]
            return piece.at(self._quantile_by_mass(which, level, piece, 26))[0]

        def g(u):
            value = self._tail_u(which, piece, u)
            gap = (-mp.inf if value <= 0 else log(value)) - level
            return gap if which == "cdf" else -gap

        if rough:
            with mp.workdps(25):
                return +piece.at(solve_up(g, tol_digits=8))[0]
        u = solve_up(g, tol_digits=26)
        nudge = mpf(10) ** -18 * max(abs(u), mpf(10) ** -30)
        # A root past the bracket's reach of 2^26 is answered by that far point, which is no root and is not put
        # back: its image is the support's end to every binary64 digit (pearson3 at a skew of 1000: the quantile
        # of 1e-300 is 1e-75000000 above the end; the test was |u| < 2^69 and failed it: lane w832c).
        if abs(u) < mpf(2) ** 26 and not (g(u - nudge) <= 0 <= g(u + nudge)):
            raise NotReached("the quantile of %s did not verify when put back into its tail" % mp.nstr(q, 12))
        return piece.at(u)[0]

    # -- a law whose tails are integrals of its density (lane w832d)
    def _spread(self):
        """(centre, width) where the row states them: its closed mean and deviation (`stats`), or its `spread`."""
        if self.law.stats is not None:
            closed = self.law.stats(**self.shapes)
            if closed is not None and mp.isfinite(closed[0]) and mp.isfinite(closed[1]) and closed[1] > 0:
                return closed[0], sqrt(closed[1])
        if self.law.spread is not None:
            return self.law.spread(**self.shapes)
        return None

    def _dens_u(self, piece, u):
        """The density times dx/du at the point u of the support's one piece."""
        x, jac, side, d = piece.at(u)
        try:
            value = self._pdf_end(piece, side, d) if (self.law.pdf_end is not None and side is not None) \
                else self._pdf_raw(x)
        except ZeroDivisionError:
            return mpf(0)
        return value * jac if (value and mp.isfinite(value)) else mpf(0)

    def _mass(self, ulo, uhi, scan=True):
        """The law's mass between two points of the piece's variable (either may be an infinity)."""
        return auto_quad(self._pdf_raw, self.lo, self.hi, hints=list(self.law.hints(**self.shapes)),
                         split=LEVEL["split"], scan=scan and self.law.scan,
                         h_end=self._pdf_end if self.law.pdf_end else None, u_span=(ulo, uhi))

    def _quantile_by_mass(self, which, level, piece, digits):
        """The u at which the logarithm of the tail `which` is `level`, for a law whose tails are integrals of its
        density. Before lane w832d this was a bracket and Illinois' rule on the tail, every value of it the whole
        integral of the density over that side: forty to a hundred integrals a quantile, and every quantile of
        ncx2, ncf, norminvgauss, genhyperbolic and gausshyper at the grid's far parameters was over the time limit.
        Now ONE integral gives the tail at the start, and Newton's steps on g(u) = +-(log tail - level) follow,
        whose slope is the density over the tail (no integral), the tail at the next point being the tail here
        less the mass between the two points: an integral over the step alone, a short one once the steps are
        short (within 1/1000 of the level it is mpmath's rule over the span as it stands, no window looked for).
          the start   the row's centre and width where it has them (`_spread`), at the normal law's quantile of
                      the level; else u = 0
          the guard   the steps stay inside the bracket they have found (a step out of it is the bracket's middle);
                      before there is a bracket a step is at most 1/4, then 1/2, 1, .. in u
          far tails   a tail that has fallen to 1/65536 of the last one is integrated anew over its own side: it is
                      not left as a difference of near numbers
          the end     a step below 10^-digits of u; a root past 2^26 in u is that far point (the support's end to
                      every binary64 digit, as `solve_up` answers it)
        The two workings of the tool differ in every integral's pieces and must agree to 1e-16."""
        tol = mpf(10) ** -digits
        upper_side = which == "sf"
        with mp.workdps(mp.dps + 8):
            u = mpf(0)
            spread = self._spread()
            if spread is not None:
                x0 = spread[0] + (1 if upper_side else -1) * spread[1] * norm_start(mp.exp(level))
                if self.lo < x0 < self.hi:
                    u = piece.u_of(x0)

            def whole(at):
                return self._mass(at, mp.inf) if upper_side else self._mass(-mp.inf, at)

            tail = whole(u)
            low = high = None
            cap = mpf(1) / 4
            for _ in range(200):
                gap = (log(tail) if tail > 0 else -mp.inf) - level
                g = -gap if upper_side else gap  # increasing in u
                if g == 0:
                    return +u
                if g < 0:
                    low = u
                else:
                    high = u
                dens = self._dens_u(piece, u)
                move = -g * tail / dens if (dens > 0 and tail > 0 and mp.isfinite(g)) else None
                if low is not None and high is not None:
                    new = u + move if move is not None else None
                    if new is None or not low < new < high:
                        new = (low + high) / 2
                else:
                    if move is None or abs(move) > cap:
                        move = cap if g < 0 else -cap
                    new = u + move
                    cap *= 2
                    if abs(new) > mpf(2) ** 26:
                        return +new
                if abs(new - u) <= tol * max(abs(new), mpf(10) ** -30):
                    return +new
                near = mp.isfinite(g) and abs(g) <= mpf(1) / 1000
                part = self._mass(min(u, new), max(u, new), scan=not near)
                moved = tail - part if (new > u) == upper_side else tail + part
                if not moved > tail / 65536:
                    moved = whole(new)
                u, tail = new, moved
        raise NotReached("a quantile's root on the law's mass did not settle in 200 steps")

    def _cuts(self):
        """The cut points of the moments' integrals, found once: the row's centre -+ (1, 4, 12, 40) widths where it
        states them (`_spread`: no tail is asked for them), else rough quantiles (1e-12, 1e-3 and 1/2 from each
        end)."""
        if self._cut_points is None:
            spread = self._spread()
            if spread is not None:
                self._set_cuts(*spread)
                return self._cut_points
            cuts = []
            for q in QUANTILE_CUTS:
                for upper in (False, True):
                    try:
                        cuts.append(self.quantile(q, upper, rough=True))
                    except Exception:  # a cut point is a convenience: the integral is judged by its two workings
                        pass
            self._cut_points = [c for c in cuts if mp.isfinite(c)]
        return self._cut_points

    def _set_cuts(self, centre, width):
        cuts = [centre] + [centre + sign * j * width for j in (1, 4, 12, 40) for sign in (1, -1)]
        self._cut_points = [c for c in cuts if self.lo < c < self.hi]

    def _width(self):
        cuts = self._cuts()
        return max(cuts) - min(cuts) if len(cuts) > 1 and max(cuts) > min(cuts) else mpf(1)

    def _pdf_sum(self, x):
        """The density inside an integral of a moment or of the entropy: the row's `pdf_m` (one sum) where it has
        one for these shapes, else the density itself."""
        if self._for_integrals is None:
            fast = self.law.pdf_m(**self.shapes) if self.law.pdf_m is not None else None
            self._for_integrals = fast or self._pdf_raw
        return self._for_integrals(x)

    def _mean_of(self, fun, hints=()):
        """The integral of fun(x) f(x) over the support."""
        h_end = None
        if self.law.pdf_end is not None:
            h_end = lambda piece, side, d: fun(piece.lo + d if side == 0 else piece.hi - d) * self._pdf_end(  # noqa: E731
                piece, side, d)
        return self._integral(lambda x: fun(x) * self._pdf_sum(x), h_end=h_end, hints=self._cuts() + list(hints))

    def _entropy(self):
        """The entropy where no closed form of it is used: the law's own rule, else the integral of -f log f."""
        if self.law.entropy_own is not None:
            value = self.law.entropy_own(**self.shapes)
            if value is not None:
                return value
        return self._entropy_integral()

    def _entropy_integral(self):
        def ent(x):
            f = self._pdf_sum(x)
            return -f * log(f) if f > 0 else mpf(0)

        h_end = None
        if self.law.pdf_end is not None:
            def h_end(piece, side, d):
                f = self._pdf_end(piece, side, d)
                return -f * log(f) if f else mpf(0)
        return self._integral(ent, h_end=h_end, hints=self._cuts())

    def _closed_held(self):
        """(the closed raw moments may be used, the closed entropy may be used). Each closed form of the row is held
        against ONE integral at 30 digits, taken at the row's shape values brought into a moderate range
        (`Law.moderate`): the form is one expression in the shapes, so what is held there is the formula, and the
        integral there is of a tame density. At the row's own values (a = 1e6, beta = 1000, c = 0.001) no
        quadrature of a moment is attempted: those were the units that ran for hours (lane w832b). A closed form
        that misses its integral, or whose integral cannot be formed, is not used; the note says so and the moments
        are integrated. A `direct` law (its density is itself an integral) uses its raw moments as they stand."""
        law = self.law
        if law.raw is None and law.entropy is None:
            return False, False
        if law.direct:
            return law.raw is not None, False
        with mp.workdps(30):
            shapes = law.moderate(**self.shapes)
            key = (self.name, tuple(sorted((name, mp.nstr(value, 25)) for name, value in shapes.items())))
            if key not in _HELD:
                raw_ok, ent_ok, notes = law.raw is not None, law.entropy is not None, []
                mod = Frozen(self.name, shapes)
                try:
                    down, up = (mpf(b) for b in law.tails(**shapes))
                    for order in range(1, 5):
                        if not raw_ok or order >= down or order >= up:
                            break
                        by_quad = mod._mean_of(lambda x, order=order: x ** order)
                        closed = law.raw(order, **shapes)
                        if not agree(by_quad, closed, HELD_TOL, scale=mod._width() ** order):
                            raw_ok = False
                            notes.append("the closed raw moment of order %d (%s) misses its integral (%s) at %s: "
                                         "the moments are integrated" % (order, mp.nstr(closed, 15),
                                                                         mp.nstr(by_quad, 15), key[1]))
                except Exception as problem:
                    raw_ok = False
                    notes.append("the closed raw moments could not be held against an integral at %s (%s: %s): the "
                                 "moments are integrated" % (key[1], type(problem).__name__, str(problem)[:120]))
                try:
                    if ent_ok:
                        by_quad, closed = mod._entropy_integral(), law.entropy(**shapes)
                        if not agree(by_quad, closed, HELD_TOL, scale=1):
                            ent_ok = False
                            notes.append("the closed entropy (%s) misses its integral (%s) at %s: the entropy is "
                                         "integrated" % (mp.nstr(closed, 15), mp.nstr(by_quad, 15), key[1]))
                except Exception as problem:
                    ent_ok = False
                    notes.append("the closed entropy could not be held against an integral at %s (%s: %s): the "
                                 "entropy is integrated" % (key[1], type(problem).__name__, str(problem)[:120]))
                _HELD[key] = (raw_ok, ent_ok, notes)
        raw_ok, ent_ok, notes = _HELD[key]
        self.notes += [note for note in notes if note not in self.notes]
        return raw_ok, ent_ok

    # -- moments and entropy
    def moments(self, want):
        """{mean, var, sk: [skewness, excess kurtosis], entropy} of `want`, each an mp number or the request file's
        word for a moment that does not exist; "_scale": the width a value beside 0 is held against."""
        if self.law.moments_own is not None:  # the law's own forms (exact sums, a product's factors, the words)
            own = self.law.moments_own(want, **self.shapes)
            if own is not None:
                return own
        closed = self.law.stats(**self.shapes) if self.law.stats is not None else None
        if closed is not None:  # the law states its four: no raw moments to difference, no integral
            mean, var, skew, kurt = closed
            out = {"_scale": sqrt(var)}
            if "mean" in want:
                out["mean"] = mean
            if "var" in want:
                out["var"] = var
            if "sk" in want:
                out["sk"] = [skew, kurt]
            if "entropy" in want:
                use_entropy = self.law.entropy is not None and self._closed_held()[1]
                out["entropy"] = stable(lambda: self.law.entropy(**self.shapes)) if use_entropy else self._entropy()
            return out
        down, up = (mpf(b) for b in self.law.tails(**self.shapes))
        gone = lambda n: (n >= down, n >= up)  # noqa: E731
        out = {}
        mean_of = self._mean_of
        sym = self.law.sym(**self.shapes)
        # A law with closed raw moments (RAW above) takes its moments from them, and one with a closed entropy
        # (ENTROPY) its entropy: no integral at 50 and 80 digits. `_closed_held` says whether each may be used.
        use_raw, use_entropy = self._closed_held()

        def from_raw(order):
            raws = [mpf(1)] + [self.law.raw(j, **self.shapes) for j in range(1, order + 1)]
            return mp.fsum(mp.binomial(order, j) * raws[j] * (-raws[1]) ** (order - j) for j in range(order + 1))

        # the width a mean beside 0 is held against: the standard deviation where the closed moments give one, else
        # the distance between the 1e-12 quantiles (found only when an integral or this width needs them)
        integrated = (not use_raw and any(m in want for m in ("mean", "var", "sk"))) or (
            "entropy" in want and not use_entropy)
        if use_raw and not any(gone(2)):
            spread = stable(lambda: from_raw(2))
            scale = sqrt(spread) if spread > 0 else mpf(1)
            if self.law.cdf is None and self._cut_points is None and spread > 0:
                # a law whose tails are integrals: the entropy's cut points from its closed mean and deviation, not
                # from six rough quantiles, each a root on those integrals (ncf at 1e6 degrees: lane w832d)
                self._set_cuts(self.law.raw(1, **self.shapes), scale)
        elif integrated or "mean" in want:
            scale = self._width()
        else:
            scale = mpf(1)
        out["_scale"] = scale
        first = gone(1)
        if any(first):
            mean = mp.nan if all(first) else (mp.inf if first[1] else -mp.inf)
        elif sym:
            mean = mpf(0)
        elif use_raw:
            mean = self.law.raw(1, **self.shapes)
        else:
            mean = mean_of(lambda x: x)
        if "mean" in want:
            out["mean"] = mean

        def central(order):
            if use_raw:
                return stable(lambda: from_raw(order))
            return mean_of(lambda x: (x - mean) ** order, hints=[mean])

        need_var = "var" in want or "sk" in want
        var = None
        if need_var:
            var = (mp.nan if mp.isnan(mean) else mp.inf) if any(gone(2)) else central(2)
            if "var" in want:
                out["var"] = var
        if "sk" in want:
            if any(gone(3)) or not mp.isfinite(var):
                skew = mp.nan
            else:
                skew = mpf(0) if sym else central(3) / var ** (mpf(3) / 2)
            if any(gone(4)) or not mp.isfinite(var):
                kurt = mp.inf if (self.law.fourth_inf and mp.isfinite(var)) else mp.nan
            else:
                kurt = central(4) / var ** 2 - 3
            out["sk"] = [skew, kurt]
        if "entropy" in want:
            if use_entropy:
                out["entropy"] = stable(lambda: self.law.entropy(**self.shapes))
            else:
                out["entropy"] = self._entropy()
        return out
