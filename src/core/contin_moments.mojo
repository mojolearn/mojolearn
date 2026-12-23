# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MOMENTS AND ENTROPIES OF THE FURTHER CONTINUOUS DISTRIBUTIONS (lane w745, 2026-12-23): the rows of
core/contin_d64.mojo's laws that scipy.stats' mean, var, std, stats, moment and entropy read
(core/stats_dist_eval.mojo `dist_element`): `cont_stat` (mean, variance, skewness, excess kurtosis of the standardized
law), `cont_raw_moment` (E (loc + scale z)^n) and `cont_entropy`.

CLOSED FORMS where the law has one that keeps its digits: SciPy's `_stats` and `_entropy`, rearranged where theirs cancels
(lognorm's kurtosis in e^(s^2) - 1; loglaplace's variance, third and fourth central moments as one fraction each, worked by
hand from c^2 / (c^2 - k^2): c^2 (2 c^2 + 1) / ((c^2 - 4) (c^2 - 1)^2) and, with q = c^2,
q (30 q^2 + 14 q + 4) / ((q - 9) (q - 4) (q - 1)^3) and
q (24 q^4 + 636 q^3 + 285 q^2 + 99 q + 36) / ((q - 16) (q - 9) (q - 4) (q - 1)^4)); recurrences in the order for the raw
moments (chi, invgauss, ncx2 by Laguerre's, ncf over it, nct over the normal's, skewnorm's over the half-line's).
QUADRATURE elsewhere (SciPy integrates numerically too): the mean of a function of x under the law over the variable the
law is a map of, so the integrand is analytic there and a trapezoid rule converges at double-exponential speed:
  `_hazard_mean`    E = e^w exponential: weibull, gumbel, genextreme (c >= -0.05), gompertz, exponpow, exponweib
  `_normal_mean`    Z normal: johnsonsu, johnsonsb
  `_logistic_mean`  L logistic: fisk (c >= 8)
  `_gamma_mean`     g = a e^(2 v) of the gamma law: loggamma, chi (df >= 20)
  `_truncnorm_mean` the interval cut to where the density has not fallen by e^-(45 + 4 n), by the tanh-sinh rule
  `_vonmises_mean`  x in [0, pi] by the logit of x / pi
A central moment is the mean of (x - mu)^k, so none is a difference of large raw moments. The entropies of nct, ncx2, ncf
and skewnorm are integrals of the density's logarithm (`_density_entropy`, `_skewnorm_entropy`).

WHERE A MOMENT DOES NOT EXIST: a positive one that diverges is +inf (the mean and variance of invgamma, pareto, genpareto,
fisk, halfcauchy, loglaplace, ncf, genextreme with c < 0, as SciPy's invgamma and pareto answer; its genpareto and fisk
formulas answer NaN for the same divergence), and NaN one that has no value (the Cauchy's, nct's odd moments of order df
or more, a skewness or kurtosis whose own moment is not finite).

No state, no allocation, no launch.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dto_int, dmax, dmin,
)
from core.d64_math import dasinh, dcosh, dsinpi
from core.special_elem_d64 import sx_expn
from core.special_d64 import (
    sd_digamma, sd_expm1, sd_gammaln, sd_log1p, sd_polygamma, sd_softplus, sd_zeta_riemann,
)
from core.tails_d64 import _d_stirling_tail, _q, d_log_gamma_ratio, d_log_ndtr, d_norm_logpdf
from core.contin_d64 import (
    CONT_EXPON, CONT_LOGNORM, CONT_UNIFORM, CONT_WEIBULL_MIN, CONT_WEIBULL_MAX, CONT_CAUCHY, CONT_LOGISTIC, CONT_LAPLACE,
    CONT_GUMBEL_R, CONT_GUMBEL_L, CONT_GENEXTREME, CONT_PARETO, CONT_GENPARETO, CONT_RAYLEIGH, CONT_INVGAMMA,
    CONT_INVGAUSS, CONT_HALFNORM, CONT_HALFCAUCHY, CONT_TRUNCNORM, CONT_TRIANG, CONT_POWERLAW, CONT_LOGGAMMA, CONT_FISK,
    CONT_MAXWELL, CONT_CHI, CONT_EXPONWEIB, CONT_EXPONPOW, CONT_GOMPERTZ, CONT_LOGLAPLACE, CONT_VONMISES, CONT_NCT,
    CONT_NCX2, CONT_NCF, CONT_SKEWNORM, CONT_JOHNSONSU, CONT_JOHNSONSB, CONT_STOP, CONT_NODES, base_inverse,
    chi_exponent, cont_log_shape, cont_logpdf_at, exponweib_log_y, hazard_inverse, vm_integral, vm_whole,
)

#: `cont_stat`'s answers
comptime CONT_MEAN = 1
comptime CONT_VAR = 2
comptime CONT_SKEW = 3
comptime CONT_KURT = 4

comptime _PI = UInt64(0x400921FB54442D18)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
comptime _GUMBEL_SKEW = bitcast[DType.uint64](Float64(1.1395470994046486))  # 12 sqrt(6) zeta(3) / pi^3
comptime _TEN = UInt64(0x4024000000000000)
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _SIXTEENTH = bitcast[DType.uint64](Float64(0.0625))
comptime _TWO_M10 = bitcast[DType.uint64](Float64(0.0009765625))
comptime _FORTY_FIVE = bitcast[DType.uint64](Float64(45.0))
#: the largest |z| of a normal rule (phi underflows past 38.6) and |w| of a rule in a logarithm
comptime _Z_END = bitcast[DType.uint64](Float64(39.0))
comptime _W_END = bitcast[DType.uint64](Float64(700.0))
comptime _GEV_CLOSED = bitcast[DType.uint64](Float64(-0.05))
comptime _FISK_QUAD = bitcast[DType.uint64](Float64(8.0))
comptime _CHI_QUAD = bitcast[DType.uint64](Float64(20.0))
comptime _E1_FAR = bitcast[DType.uint64](Float64(600.0))
#: `_truncnorm_mean`'s nodes t = j / 32, |j| <= 128 (at |t| = 4 the weight is below 1e-34)
comptime _TS_HALF_NODES = 128
comptime _THIRTY_SECOND = bitcast[DType.uint64](Float64(0.03125))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))

#: what a quadrature takes the mean of: (c0 + c1 x)^n, or the law's own function in its entropy
comptime _POWER = 0
comptime _ENTROPY = 1


# ================================================================ shared pieces


def d_entropy_g(x: D64) -> D64:
    """g(x) = log Gamma(x) - (x - 1) psi(x) + x for x > 0. From 10 up, with log Gamma's Stirling form and psi's series:
    log(x) / 2 + log(2 pi) / 2 + 1/2 - 1 / (2 x) + delta(x) + (x - 1) rho(x), rho(x) = log x - 1 / (2 x) - psi(x) =
    1/(12 x^2) - 1/(120 x^4) + 1/(252 x^6) - 1/(240 x^8) + 1/(132 x^10) - 691/(32760 x^12) + 1/(12 x^14)."""
    if dlt(x, _TEN):
        return dadd(dsub(sd_gammaln(x), dmul(dsub(x, D64_ONE), sd_digamma(x))), x)
    var r = ddiv(D64_ONE, x)
    var r2 = dmul(r, r)
    var rho = _q(1, 12)
    rho = dsub(dmul(rho, r2), _q(691, 32760))
    rho = dadd(dmul(rho, r2), _q(1, 132))
    rho = dsub(dmul(rho, r2), _q(1, 240))
    rho = dadd(dmul(rho, r2), _q(1, 252))
    rho = dsub(dmul(rho, r2), _q(1, 120))
    rho = dadd(dmul(rho, r2), _q(1, 12))
    # (x - 1) rho(x) = (1 - 1/x) (rho / x^2's own factor) / x, formed without x^2
    var tail = dmul(dmul(dsub(D64_ONE, r), rho), r)
    var head = dadd(dadd(dmul(D64_HALF, dlog(x)), _LOG_SQRT_2PI), D64_HALF)
    return dadd(head, dadd(dsub(_d_stirling_tail(x), dmul(D64_HALF, r)), tail))


@always_inline
def _ipow(x: D64, n: Int) -> D64:
    """x^n, n >= 0, by squarings (x^0 = 1)."""
    var r = D64_ONE
    var b = x
    var k = n
    while k > 0:  # small-loop(the bits of the order)
        if k % 2 == 1:
            r = dmul(r, b)
        k = k // 2
        if k > 0:
            b = dmul(b, b)
    return r


@always_inline
def _over_three_halves(top: D64, square: D64) -> D64:
    """top / square^(3/2): a skewness from the third central moment and the variance."""
    return ddiv(top, dmul(square, dsqrt(square)))


@always_inline
def _excess(fourth: D64, square: D64) -> D64:
    """The excess kurtosis from the fourth central moment and the variance."""
    return dsub(ddiv(fourth, dmul(square, square)), _THREE)


struct _Rule(ImplicitlyCopyable, Movable):
    """A trapezoid rule's running sum on one side: it is done after two falling terms in a row below CONT_STOP of the sum of
    magnitudes (one alone may be a sign change of the integrand)."""
    var total: D64
    var size: D64
    var prev: D64
    var quiet: Int

    @always_inline
    def __init__(out self):
        self.total = D64_ZERO
        self.size = D64_ZERO
        self.prev = D64_ZERO
        self.quiet = 0

    @always_inline
    def side(mut self):
        self.prev = D64_ZERO
        self.quiet = 0

    @always_inline
    def add(mut self, term: D64) -> Bool:
        """The term added; True when this side is done."""
        var mag = dabs(term)
        self.total = dadd(self.total, term)
        self.size = dadd(self.size, mag)
        if dle(mag, self.prev) and dle(mag, dmul(CONT_STOP, self.size)):
            self.quiet += 1
        else:
            self.quiet = 0
        self.prev = mag
        return self.quiet >= 2


struct _Powers(ImplicitlyCopyable, Movable):
    """A rule's sums of f^n and, for PAIR, of f^2 beside it: the two central moments of a skewness or a kurtosis come from one
    pass over the nodes (audit w760: they were two passes, each forming every node's weight and x)."""
    var power: _Rule
    var square: _Rule

    @always_inline
    def __init__(out self):
        self.power = _Rule()
        self.square = _Rule()

    @always_inline
    def side(mut self):
        self.power.side()
        self.square.side()

    @always_inline
    def add[PAIR: Bool](mut self, f: D64, n: Int, weight: D64) -> Bool:
        """Node f's terms added; True when this side is done. PAIR: n >= 2."""
        comptime if PAIR:
            var f2 = dmul(f, f)
            var one = self.power.add(dmul(dmul(f2, _ipow(f, n - 2)), weight))
            var two = self.square.add(dmul(f2, weight))
            return one and two
        else:
            return self.power.add(dmul(_ipow(f, n), weight))


# ================================================================ the quadratures
# Each answers (the mean of f^n, and for PAIR the mean of f^2, else 0).


def _hazard_mean[DIST: Int, WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, s1: D64,
                                                   s2: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n over the exponential variable E = e^w x is a map of: the integral of f(e^w) e^(w - e^w) dw,
    analytic for |Im w| < pi / 2, at step 1/16. _ENTROPY: the part of -log density E's own mean does not give (exponpow
    y + (b - 1) / b log y, exponweib y - (c - 1) / c log y, y = x^b and x^c)."""
    var sum_ = _Powers()
    var tilt = D64_ZERO  # (c - 1) / c or (b - 1) / b
    comptime if WHAT == _ENTROPY:
        var power = s2 if DIST == CONT_EXPONWEIB else s1
        tilt = ddiv(dsub(power, D64_ONE), power)
    for side in range(2):  # small-loop(up from w = 0, then down)
        sum_.side()
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var w = dmul(_SIXTEENTH, dfrom_int(j if side == 0 else -j))
            if dgt(dabs(w), _W_END):
                break
            var e = dexp(w)
            var weight = dexp(dsub(w, e))
            if not dgt(weight, D64_ZERO):
                break
            var done: Bool
            comptime if WHAT == _ENTROPY:
                var value: D64
                comptime if DIST == CONT_EXPONWEIB:
                    var ly = exponweib_log_y(e, s1)
                    value = dsub(dexp(ly), dmul(tilt, ly))
                else:
                    var y = sd_log1p(e)
                    value = dadd(y, dmul(tilt, dlog(y)))
                done = sum_.power.add(dmul(value, weight))
            else:
                done = sum_.add[PAIR](dadd(c0, dmul(c1, hazard_inverse[DIST](w, e, s1, s2))), n, weight)
            if done:
                break
    return SIMD[DType.uint64, 2](dmul(_SIXTEENTH, sum_.power.total), dmul(_SIXTEENTH, sum_.square.total))


def _normal_mean[DIST: Int, WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, a: D64,
                                                   b: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n over the normal z x is a map of; the maps have poles at Im z = pi b (johnsonsb) and pi b / 2
    (johnsonsu's logarithm), so the step is min(1/8, b / 4), at least 2^-10. _ENTROPY: of -log(x (1 - x)) for johnsonsb and of
    log(1 + x^2) / 2 for johnsonsu, both formed from y = (z - a) / b."""
    var step = dmax(_TWO_M10, dmin(_EIGHTH, dmul(_QUARTER, b)))
    var sum_ = _Powers()
    for side in range(2):  # small-loop(up from z = 0, then down)
        sum_.side()
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var z = dmul(step, dfrom_int(j if side == 0 else -j))
            if dgt(dabs(z), _Z_END):
                break
            var weight = dexp(d_norm_logpdf(z))
            var done: Bool
            comptime if WHAT == _ENTROPY:
                var y = ddiv(dsub(z, a), b)
                var value: D64
                comptime if DIST == CONT_JOHNSONSB:
                    value = dadd(sd_softplus(y), sd_softplus(dneg(y)))
                else:
                    var ay = dabs(y)
                    value = dsub(dadd(ay, sd_log1p(dexp(dmul(dneg(D64_TWO), ay)))), _LN2)
                done = sum_.power.add(dmul(value, weight))
            else:
                done = sum_.add[PAIR](dadd(c0, dmul(c1, base_inverse[DIST](z, a, b))), n, weight)
            if done:
                break
    return SIMD[DType.uint64, 2](dmul(step, sum_.power.total), dmul(step, sum_.square.total))


def _logistic_mean[PAIR: Bool](n: Int, c0: D64, c1: D64, c: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n, x = e^(z / c), over the logistic z, density e^-|z| / (1 + e^-|z|)^2 (poles at Im z = pi):
    step 1/4."""
    var sum_ = _Powers()
    for side in range(2):  # small-loop(up from z = 0, then down)
        sum_.side()
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var z = dmul(_QUARTER, dfrom_int(j if side == 0 else -j))
            var e = dexp(dneg(dabs(z)))
            if not dgt(e, D64_ZERO):
                break
            var d = dadd(D64_ONE, e)
            if sum_.add[PAIR](dadd(c0, dmul(c1, dexp(ddiv(z, c)))), n, ddiv(e, dmul(d, d))):
                break
    return SIMD[DType.uint64, 2](dmul(_QUARTER, sum_.power.total), dmul(_QUARTER, sum_.square.total))


def _gamma_mean[EXP: Bool, PAIR: Bool](n: Int, c0: D64, c1: D64, a: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 f(v))^n over v, g = a e^(2 v) of the gamma law a, f = 2 v or (EXP) expm1(v): the weights
    e^`chi_exponent`, peak width 1 / (2 sqrt a), their sum the normalizer; step a quarter of the width, at most 1/16."""
    var step = dmin(_SIXTEENTH, ddiv(_EIGHTH, dsqrt(a)))
    var sum_ = _Powers()
    var mass = _Rule()
    for side in range(2):  # small-loop(up from v = 0, then down)
        sum_.side()
        mass.side()
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var v = dmul(step, dfrom_int(j if side == 0 else -j))
            var weight = dexp(chi_exponent(a, v))
            if not dgt(weight, D64_ZERO):
                break
            var f = sd_expm1(v) if EXP else dmul(D64_TWO, v)
            var one = sum_.add[PAIR](dadd(c0, dmul(c1, f)), n, weight)
            var two = mass.add(weight)
            if one and two:
                break
    return SIMD[DType.uint64, 2](ddiv(sum_.power.total, mass.total),
                                 ddiv(sum_.square.total, mass.total) if PAIR else D64_ZERO)


def _truncnorm_mean[WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, a: D64, b: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 u)^n, u = x - m, m the density's largest point (0 held to [a, b]), over the part of [a, b] where
    the density is above e^-(45 + 4 n) of its largest, by the tanh-sinh rule at step 1/32; the sum of its weights is the
    normalizer. _ENTROPY: the entropy, log of that integral plus the mean of (x^2 - m^2) / 2 = u (2 m + u) / 2. The nodes t
    and -t share their exponentials and are taken together (audit w760)."""
    var m = dmin(b, dmax(a, D64_ZERO))
    var am = dabs(m)
    var drop = dmin(_W_END, dadd(_FORTY_FIVE, dfrom_int(4 * n)))
    var far = dadd(drop, drop)
    var reach = ddiv(far, dadd(am, dsqrt(dadd(dmul(m, m), far))))
    var lo = dmax(dsub(a, m), dneg(reach))
    var hi = dmin(dsub(b, m), reach)
    var width = dsub(hi, lo)
    var twice = dmul(D64_TWO, m)
    var total = D64_ZERO
    var square = D64_ZERO
    var mass = D64_ZERO
    for j in range(_TS_HALF_NODES + 1):  # small-loop(the rule's fixed nodes t >= 0)
        var e = dexp(dmul(_THIRTY_SECOND, dfrom_int(j)))
        var back = ddiv(D64_ONE, e)
        var fall = dexp(dneg(dmul(_HALF_PI, dsub(e, back))))
        var near = ddiv(D64_ONE, dadd(D64_ONE, fall))
        var rest = dmul(fall, near)
        var share = dmul(dadd(e, back), dmul(near, rest))
        var inset = dmul(width, rest)
        for side in range(1 if j == 0 else 2):  # small-loop(t, then -t)
            # u from the end the node is near, so its distance keeps its digits
            var u = dsub(hi, inset) if side == 0 else dadd(lo, inset)
            var q = dmul(dmul(D64_HALF, u), dadd(twice, u))
            var weight = dmul(share, dexp(dneg(q)))
            mass = dadd(mass, weight)
            comptime if WHAT == _ENTROPY:
                total = dadd(total, dmul(q, weight))
            else:
                var f = dadd(c0, dmul(c1, u))
                comptime if PAIR:
                    var f2 = dmul(f, f)
                    square = dadd(square, dmul(f2, weight))
                    total = dadd(total, dmul(dmul(f2, _ipow(f, n - 2)), weight))
                else:
                    total = dadd(total, dmul(_ipow(f, n), weight))
    var mean = ddiv(total, mass)
    comptime if WHAT == _ENTROPY:
        # the rule's weights: step 1/32, dt's factor pi cosh(t) = pi (e + 1 / e) / 2, the interval's width
        return SIMD[DType.uint64, 2](dadd(mean, dlog(dmul(dmul(mass, dmul(_THIRTY_SECOND, _HALF_PI)), width))), D64_ZERO)
    else:
        return SIMD[DType.uint64, 2](mean, ddiv(square, mass) if PAIR else D64_ZERO)


def _vonmises_mean[PAIR: Bool](n: Int, c0: D64, c1: D64, kappa: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n over [-pi, pi]: half the sum of both signs over x = pi / (1 + e^-w), the weights
    e^(-2 kappa sin^2(x / 2)) dx, analytic for |Im w| < pi / 4 at least: step 1/8, from the density's width."""
    var k2 = dmul(D64_TWO, kappa)
    var width = D64_HALF
    if dgt(kappa, D64_ONE):
        width = ddiv(D64_HALF, dsqrt(kappa))
    var w0 = dlog(ddiv(width, dsub(D64_ONE, width)))
    var sum_ = _Powers()
    var mass = _Rule()
    for side in range(2):  # small-loop(up from the start, then down)
        sum_.side()
        mass.side()
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var w = dadd(w0, dmul(_EIGHTH, dfrom_int(j if side == 0 else -j)))
            var e = dexp(dneg(dabs(w)))
            var near = ddiv(D64_ONE, dadd(D64_ONE, e))
            var rest = dmul(e, near)
            var p = near if dgt(w, D64_ZERO) else rest
            var s = dsinpi(dmul(D64_HALF, p))
            var weight = dmul(dmul(near, rest), dexp(dneg(dmul(k2, dmul(s, s)))))
            var x = dmul(c1, dmul(_PI, p))
            var up = dadd(c0, x)
            var down = dsub(c0, x)
            var one: Bool
            comptime if PAIR:
                var up2 = dmul(up, up)
                var down2 = dmul(down, down)
                var value = dadd(dmul(up2, _ipow(up, n - 2)), dmul(down2, _ipow(down, n - 2)))
                var a = sum_.power.add(dmul(value, weight))
                var b = sum_.square.add(dmul(dadd(up2, down2), weight))
                one = a and b
            else:
                one = sum_.power.add(dmul(dadd(_ipow(up, n), _ipow(down, n)), weight))
            var two = mass.add(weight)
            if one and two:
                break
    return SIMD[DType.uint64, 2](ddiv(dmul(D64_HALF, sum_.power.total), mass.total),
                                 ddiv(dmul(D64_HALF, sum_.square.total), mass.total) if PAIR else D64_ZERO)


# ================================================================ the raw moments


def cont_moment_direct(dist: Int) -> Bool:
    """(compile time) The laws whose raw moment is one quadrature of (loc + scale x)^n; the others go by
    `cont_moment_step`."""
    return (dist == CONT_GUMBEL_R or dist == CONT_GUMBEL_L or dist == CONT_GENEXTREME or dist == CONT_GOMPERTZ
            or dist == CONT_EXPONPOW or dist == CONT_EXPONWEIB or dist == CONT_LOGGAMMA or dist == CONT_TRUNCNORM
            or dist == CONT_VONMISES or dist == CONT_JOHNSONSU or dist == CONT_JOHNSONSB)


def _johnsonsu_power(k: Int, a: D64, b: D64) -> D64:
    """E sinh^k((Z - a) / b) = 2^-k sum_i C(k, i) (-1)^i e^(-t a / b + t^2 / (2 b^2)), t = k - 2 i (the terms fall fast for
    b < 1, where this is taken: no cancellation)."""
    var total = D64_ZERO
    var binom = D64_ONE
    for i in range(k + 1):  # small-loop(the binomial's terms)
        var t = dfrom_int(k - 2 * i)
        var r = ddiv(t, b)
        var term = dmul(binom, dexp(dsub(dmul(D64_HALF, dmul(r, r)), dmul(r, a))))
        total = dsub(total, term) if i % 2 == 1 else dadd(total, term)
        binom = ddiv(dmul(binom, dfrom_int(k - i)), dfrom_int(i + 1))
    return dmul(total, _ipow(D64_HALF, k))


def _direct_power[DIST: Int](n: Int, c0: D64, c1: D64, s1: D64, s2: D64) -> D64:
    """E (c0 + c1 x)^n of a `cont_moment_direct` law, n >= 1."""
    comptime if DIST == CONT_GENEXTREME:
        if not dgt(dadd(D64_ONE, dmul(s1, dfrom_int(n))), D64_ZERO):
            return D64_INF if n % 2 == 0 or dgt(c1, D64_ZERO) else D64_NEG_INF
        if dlt(s1, _GEV_CLOSED):
            # (c0 + c1 (1 - Y) / c)^n over Y = E^c, E Y^i = Gamma(1 + i c)
            var slope = dneg(ddiv(c1, s1))
            var base = dsub(c0, slope)
            var total = D64_ZERO  # by Horner in the base
            var weight = D64_ONE  # C(n, i) slope^i
            for i in range(n + 1):  # small-loop(the binomial's terms: n < 20 here)
                var g = dexp(sd_gammaln(dadd(D64_ONE, dmul(s1, dfrom_int(i)))))
                total = dadd(dmul(total, base), dmul(weight, g))
                weight = ddiv(dmul(dmul(weight, slope), dfrom_int(n - i)), dfrom_int(i + 1))
            return total
        return _hazard_mean[DIST, _POWER, False](n, c0, c1, s1, s2)[0]
    elif (DIST == CONT_GUMBEL_R or DIST == CONT_GUMBEL_L or DIST == CONT_GOMPERTZ or DIST == CONT_EXPONPOW
          or DIST == CONT_EXPONWEIB):
        return _hazard_mean[DIST, _POWER, False](n, c0, c1, s1, s2)[0]
    elif DIST == CONT_LOGGAMMA:
        return _gamma_mean[False, False](n, dadd(c0, dmul(c1, dlog(s1))), c1, s1)[0]
    elif DIST == CONT_TRUNCNORM:
        var m = dmin(s2, dmax(s1, D64_ZERO))
        return _truncnorm_mean[_POWER, False](n, dadd(c0, dmul(c1, m)), c1, s1, s2)[0]
    elif DIST == CONT_VONMISES:
        return _vonmises_mean[False](n, c0, c1, s1)[0]
    elif DIST == CONT_JOHNSONSU:
        if dlt(s2, D64_ONE):
            if deq(c0, D64_ZERO):  # the highest power alone (loc 0): no lower one is formed
                return dmul(_ipow(c1, n), _johnsonsu_power(n, s1, s2))
            var total = D64_ZERO  # by Horner in c0
            var weight = D64_ONE  # C(n, k) c1^k
            for k in range(n + 1):  # small-loop(the binomial's terms)
                total = dadd(dmul(total, c0), dmul(weight, _johnsonsu_power(k, s1, s2)))
                weight = ddiv(dmul(dmul(weight, c1), dfrom_int(n - k)), dfrom_int(k + 1))
            return total
        return _normal_mean[DIST, _POWER, False](n, c0, c1, s1, s2)[0]
    else:
        return _normal_mean[DIST, _POWER, False](n, c0, c1, s1, s2)[0]


@always_inline
def cont_moment_step[DIST: Int](k: Int, m1: D64, m2: D64, mut aux0: D64, mut aux1: D64, s1: D64, s2: D64,
                                s3: D64) -> D64:
    """E z^k of the standardized law from m1 = E z^(k-1) and m2 = E z^(k-2), k >= 1 and in order from 1; aux0 and aux1 are
    this recurrence's own words (no value before k = 1)."""
    var kk = dfrom_int(k)
    comptime if DIST == CONT_EXPON:
        return dmul(m1, kk)
    elif DIST == CONT_LOGNORM:
        var t = dmul(kk, s1)
        return dexp(dmul(D64_HALF, dmul(t, t)))
    elif DIST == CONT_UNIFORM:
        return ddiv(D64_ONE, dadd(kk, D64_ONE))
    elif DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX:
        var g = dexp(sd_gammaln(dadd(D64_ONE, ddiv(kk, s1))))
        return dneg(g) if DIST == CONT_WEIBULL_MAX and k % 2 == 1 else g
    elif DIST == CONT_CAUCHY:
        return D64_NAN
    elif DIST == CONT_HALFCAUCHY:
        return D64_INF
    elif DIST == CONT_LAPLACE:
        return D64_ZERO if k % 2 == 1 else dmul(m2, dmul(kk, dsub(kk, D64_ONE)))
    elif DIST == CONT_LOGISTIC:
        # 2 k! (1 - 2^(1 - k)) zeta(k) for an even k
        aux0 = D64_ONE if k == 1 else dmul(aux0, kk)
        if k % 2 == 1:
            return D64_ZERO
        var eta = dmul(dneg(sd_expm1(dmul(dsub(D64_ONE, kk), _LN2))), sd_zeta_riemann(kk))
        return dmul(dmul(D64_TWO, aux0), eta)
    elif DIST == CONT_PARETO:
        return ddiv(s1, dsub(s1, kk)) if dgt(s1, kk) else D64_INF
    elif DIST == CONT_GENPARETO:
        var left = dsub(D64_ONE, dmul(kk, s1))
        return dmul(m1, ddiv(kk, left)) if dgt(left, D64_ZERO) else D64_INF
    elif DIST == CONT_RAYLEIGH or DIST == CONT_HALFNORM or DIST == CONT_MAXWELL or DIST == CONT_CHI:
        var df = _chi_df[DIST](s1)
        if k == 1:
            return _chi_mean(df)
        return dmul(m2, dadd(df, dsub(kk, D64_TWO)))
    elif DIST == CONT_INVGAMMA:
        return ddiv(m1, dsub(s1, kk)) if dgt(s1, kk) else D64_INF
    elif DIST == CONT_INVGAUSS:
        if k == 1:
            return s1
        var mu2 = dmul(s1, s1)
        return dmul(mu2, dadd(dmul(dfrom_int(2 * k - 3), m1), m2))
    elif DIST == CONT_TRIANG:
        # 2 (1 + c + .. + c^k) / ((k + 1) (k + 2))
        aux1 = s1 if k == 1 else dmul(aux1, s1)
        aux0 = dadd(D64_ONE, s1) if k == 1 else dadd(aux0, aux1)
        return ddiv(dmul(D64_TWO, aux0), dmul(dadd(kk, D64_ONE), dadd(kk, D64_TWO)))
    elif DIST == CONT_POWERLAW:
        return ddiv(s1, dadd(s1, kk))
    elif DIST == CONT_FISK:
        # t / sin(t), t = k pi / c
        if not dgt(s1, kk):
            return D64_INF
        var t = ddiv(kk, s1)
        return ddiv(dmul(_PI, t), dsinpi(t))
    elif DIST == CONT_LOGLAPLACE:
        if not dgt(s1, kk):
            return D64_INF
        return ddiv(dmul(ddiv(s1, dsub(s1, kk)), s1), dadd(s1, kk))
    elif DIST == CONT_NCT:
        # g_k E (Z + nc)^k, g_k = (df / 2)^(k/2) Gamma((df - k) / 2) / Gamma(df / 2); aux0 = g_(k-1), aux1 = g_(k-2)
        var g: D64
        if deq(s1, D64_INF):
            g = D64_ONE
            aux0 = D64_ONE
            aux1 = D64_ONE
        else:
            if not dgt(s1, kk):
                return D64_INF if k % 2 == 0 else D64_NAN
            if k == 1:
                aux0 = D64_ONE
                aux1 = D64_ONE
                var h = dmul(D64_HALF, s1)
                g = dmul(dsqrt(h), dexp(dneg(d_log_gamma_ratio(dsub(h, D64_HALF), D64_HALF))))
            else:
                g = ddiv(dmul(aux1, s1), dsub(s1, kk))
        var a1 = ddiv(m1, aux0)
        var a2 = ddiv(m2, aux1)
        aux1 = aux0
        aux0 = g
        return dmul(g, dadd(dmul(s2, a1), dmul(dsub(kk, D64_ONE), a2)))
    elif DIST == CONT_NCX2:
        # Laguerre's recurrence of 2^k k! L_k^(df / 2 - 1)(-nc / 2)
        var head = dmul(dadd(dfrom_int(4 * (k - 1)), dadd(s1, s2)), m1)
        return dsub(head, dmul(dmul(dfrom_int(2 * (k - 1)), dadd(s1, dfrom_int(2 * k - 4))), m2))
    elif DIST == CONT_NCF:
        # (dfd / dfn)^k times ncx2's moment over (dfd - 2) .. (dfd - 2 k); aux0 the last factor
        var left = dsub(s2, dfrom_int(2 * k))
        if not dgt(left, D64_ZERO):
            return D64_INF
        var r = ddiv(s2, dmul(s1, left))
        var head = dmul(dadd(dfrom_int(4 * (k - 1)), dadd(s1, s3)), m1)
        var m = dmul(r, head)
        if k > 1:
            var back = dmul(dmul(dfrom_int(2 * (k - 1)), dadd(s1, dfrom_int(2 * k - 4))), dmul(aux0, m2))
            m = dsub(m, dmul(r, back))
        aux0 = r
        return m
    else:
        # skewnorm: (k - 1) m_(k-2), and for an odd k plus 2 a (k - 2)!! / (sqrt(2 pi) (1 + a^2)^(k/2)) = aux0
        var head = dmul(dsub(kk, D64_ONE), m2)
        if k % 2 == 0:
            return head
        if k == 1:
            aux0 = _skew_mean(s1)
            return aux0
        if k == 3:
            aux1 = _one_over_square(s1)  # every later odd order's factor
        aux0 = dmul(aux0, dmul(dsub(kk, D64_TWO), aux1))
        return dadd(head, aux0)


@always_inline
def _chi_df[DIST: Int](s1: D64) -> D64:
    """The degrees of freedom of a chi law: halfnorm 1, rayleigh 2, maxwell 3."""
    comptime if DIST == CONT_HALFNORM:
        return D64_ONE
    elif DIST == CONT_RAYLEIGH:
        return D64_TWO
    elif DIST == CONT_MAXWELL:
        return _THREE
    else:
        return s1


@always_inline
def _chi_mean(df: D64) -> D64:
    """sqrt(2) Gamma((df + 1) / 2) / Gamma(df / 2)."""
    return dmul(dsqrt(D64_TWO), dexp(d_log_gamma_ratio(dmul(D64_HALF, df), D64_HALF)))


@always_inline
def _one_over_square(a: D64) -> D64:
    """1 / (1 + a^2)."""
    return ddiv(D64_ONE, dadd(D64_ONE, dmul(a, a)))


@always_inline
def _skew_mean(a: D64) -> D64:
    """sqrt(2 / pi) a / sqrt(1 + a^2), the quotient without overflow."""
    var unit: D64
    if dgt(dabs(a), D64_ONE):
        var r = ddiv(D64_ONE, a)
        unit = ddiv(D64_ONE, dsqrt(dadd(D64_ONE, dmul(r, r))))
        unit = dneg(unit) if dlt(a, D64_ZERO) else unit
    else:
        unit = ddiv(a, dsqrt(dadd(D64_ONE, dmul(a, a))))
    return dmul(dsqrt(ddiv(D64_TWO, _PI)), unit)


def cont_raw_moment[DIST: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64) -> D64:
    """E x^n, x = loc + scale z: one quadrature for a `cont_moment_direct` law, else sum_k C(n, k) loc^(n-k) scale^k E z^k
    by Horner in loc; scale^n E z^n at loc = 0 (so an infinite lower moment never meets a zero)."""
    var n = dto_int(order)
    if n == 0:
        return D64_ONE
    comptime if cont_moment_direct(DIST):
        return _direct_power[DIST](n, loc, scale, s1, s2)
    else:
        var centered = deq(loc, D64_ZERO)
        var total = D64_ONE
        var weight = D64_ONE  # C(n, k) scale^k (scale^k at loc = 0)
        var m1 = D64_ONE
        var m2 = D64_ZERO
        var aux0 = D64_ZERO
        var aux1 = D64_ZERO
        for k in range(1, n + 1):  # small-loop(the moment's order, admitted at most DIST_ORDER_MAX)
            var m = cont_moment_step[DIST](k, m1, m2, aux0, aux1, s1, s2, s3)
            m2 = m1
            m1 = m
            weight = dmul(weight, scale)
            if centered:
                continue
            weight = ddiv(dmul(weight, dfrom_int(n - k + 1)), dfrom_int(k))
            total = dadd(dmul(total, loc), dmul(weight, m))
        if deq(m1, D64_INF):
            return D64_INF  # the highest power decides (at a loc below 0 the sum would meet inf - inf)
        return dmul(weight, m1) if centered else total


# ================================================================ mean, variance, skewness, kurtosis


def _from_raw[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """`cont_stat` from the raw moments of `cont_moment_step` (nct, ncf's kurtosis, fisk below c = 8)."""
    var aux0 = D64_ZERO
    var aux1 = D64_ZERO
    var m1 = cont_moment_step[DIST](1, D64_ONE, D64_ZERO, aux0, aux1, s1, s2, s3)
    var m2 = cont_moment_step[DIST](2, m1, D64_ONE, aux0, aux1, s1, s2, s3)
    comptime if WHICH == CONT_VAR:
        if deq(m2, D64_INF):
            return D64_NAN if disnan(m1) else D64_INF
        return dsub(m2, dmul(m1, m1))
    else:
        if deq(m2, D64_INF):
            return D64_NAN
        var square = dsub(m2, dmul(m1, m1))
        var m3 = cont_moment_step[DIST](3, m2, m1, aux0, aux1, s1, s2, s3)
        comptime if WHICH == CONT_SKEW:
            if disnan(m3) or deq(m3, D64_INF):
                return D64_NAN
            var third = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, dmul(m1, m1))))
            return _over_three_halves(third, square)
        else:
            if disnan(m3) or deq(m3, D64_INF):
                return D64_NAN
            var m4 = cont_moment_step[DIST](4, m3, m2, aux0, aux1, s1, s2, s3)
            if deq(m4, D64_INF):
                return D64_NAN
            var sq1 = dmul(m1, m1)
            var fourth = dsub(m4, dmul(dmul(_FOUR, m1), m3))
            fourth = dadd(fourth, dmul(dmul(_SIX, sq1), m2))
            fourth = dsub(fourth, dmul(_THREE, dmul(sq1, sq1)))
            return _excess(fourth, square)


def _central[DIST: Int, PAIR: Bool](k: Int, mean: D64, s1: D64, s2: D64) -> SIMD[DType.uint64, 2]:
    """E (x - mean)^k by the law's quadrature, and for PAIR E (x - mean)^2 from the same nodes."""
    comptime if (DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX or DIST == CONT_GENEXTREME
                 or DIST == CONT_GOMPERTZ or DIST == CONT_EXPONPOW or DIST == CONT_EXPONWEIB):
        return _hazard_mean[DIST, _POWER, PAIR](k, dneg(mean), D64_ONE, s1, s2)
    elif DIST == CONT_FISK:
        return _logistic_mean[PAIR](k, dneg(mean), D64_ONE, s1)
    elif DIST == CONT_CHI:
        # x = sqrt(df) (1 + expm1(v)): `mean` is that of expm1(v), the unit sqrt(df)
        return _gamma_mean[True, PAIR](k, dneg(mean), D64_ONE, dmul(D64_HALF, s1))
    elif DIST == CONT_TRUNCNORM:
        return _truncnorm_mean[_POWER, PAIR](k, dneg(mean), D64_ONE, s1, s2)  # `mean` is that of x - m
    elif DIST == CONT_VONMISES:
        return _vonmises_mean[PAIR](k, D64_ZERO, D64_ONE, s1)
    else:
        return _normal_mean[DIST, _POWER, PAIR](k, dneg(mean), D64_ONE, s1, s2)


@always_inline
def _by_central[DIST: Int, WHICH: Int](mean: D64, s1: D64, s2: D64) -> D64:
    """The variance (in the quadrature's unit), skewness or excess kurtosis from the central moments."""
    comptime if WHICH == CONT_VAR:
        return _central[DIST, False](2, mean, s1, s2)[0]
    elif WHICH == CONT_SKEW:
        var both = _central[DIST, True](3, mean, s1, s2)
        return _over_three_halves(both[0], both[1])
    else:
        var both = _central[DIST, True](4, mean, s1, s2)
        return _excess(both[0], both[1])


def _gev_closed[WHICH: Int](c: D64) -> D64:
    """genextreme for c < -0.05: x = (1 - Y) / c, Y = E^c, E Y^k = Gamma(1 + k c) while k c > -1."""
    var g1 = dexp(sd_gammaln(dadd(D64_ONE, c)))
    comptime if WHICH == CONT_MEAN:
        return ddiv(dsub(D64_ONE, g1), c) if dgt(c, dneg(D64_ONE)) else D64_INF
    else:
        if not dgt(c, dneg(D64_HALF)):
            return D64_INF if WHICH == CONT_VAR else D64_NAN
        var g2 = dexp(sd_gammaln(dadd(D64_ONE, dmul(D64_TWO, c))))
        var sq = dmul(g1, g1)
        var square = dsub(g2, sq)
        comptime if WHICH == CONT_VAR:
            return ddiv(ddiv(square, c), c)
        else:
            if not dgt(dadd(D64_ONE, dmul(dfrom_int(WHICH), c)), D64_ZERO):
                return D64_NAN
            var g3 = dexp(sd_gammaln(dadd(D64_ONE, dmul(_THREE, c))))
            comptime if WHICH == CONT_SKEW:
                var third = dadd(dsub(g3, dmul(dmul(_THREE, g1), g2)), dmul(D64_TWO, dmul(g1, sq)))
                return _over_three_halves(third, square)  # x rises with Y: -1 / c > 0
            else:
                var g4 = dexp(sd_gammaln(dadd(D64_ONE, dmul(_FOUR, c))))
                var fourth = dsub(g4, dmul(dmul(_FOUR, g1), g3))
                fourth = dadd(fourth, dmul(dmul(_SIX, sq), g2))
                fourth = dsub(fourth, dmul(_THREE, dmul(sq, sq)))
                return _excess(fourth, square)


def _loglaplace_stat[WHICH: Int](c: D64) -> D64:
    """The module note's fractions in q = c^2."""
    var q = dmul(c, c)
    var q1 = dsub(q, D64_ONE)
    if not dgt(c, dfrom_int(min(WHICH, 2))):
        return D64_INF if WHICH <= CONT_VAR else D64_NAN
    var q4 = dsub(q, _FOUR)
    var square = ddiv(dmul(q, dadd(dmul(D64_TWO, q), D64_ONE)), dmul(q4, dmul(q1, q1)))
    comptime if WHICH == CONT_VAR:
        return square
    else:
        if not dgt(c, dfrom_int(WHICH)):
            return D64_NAN
        var q9 = dsub(q, dfrom_int(9))
        var cube = dmul(q1, dmul(q1, q1))
        comptime if WHICH == CONT_SKEW:
            var top = dadd(dmul(dadd(dmul(dfrom_int(30), q), dfrom_int(14)), q), _FOUR)
            return _over_three_halves(ddiv(dmul(q, top), dmul(dmul(q9, q4), cube)), square)
        else:
            var top = dadd(dmul(dfrom_int(24), q), dfrom_int(636))
            top = dadd(dmul(top, q), dfrom_int(285))
            top = dadd(dmul(top, q), dfrom_int(99))
            top = dadd(dmul(top, q), dfrom_int(36))
            var bottom = dmul(dmul(dsub(q, dfrom_int(16)), q9), dmul(q4, dmul(cube, q1)))
            return _excess(ddiv(dmul(q, top), bottom), square)


def _johnsonsu_stat[WHICH: Int](a: D64, b: D64) -> D64:
    """johnsonsu: SciPy's closed mean; its closed variance, skewness and kurtosis for b < 1, and for b >= 1, where they
    cancel, the quadrature of the central moments."""
    var r = ddiv(a, b)
    var w = dexp(ddiv(ddiv(D64_ONE, b), b))
    var mean = dneg(dmul(dsqrt(w), _sinh_exact(r)))
    comptime if WHICH == CONT_MEAN:
        return mean
    else:
        if dge(b, D64_ONE):
            return _by_central[CONT_JOHNSONSU, WHICH](mean, a, b)
        var e1 = sd_expm1(ddiv(ddiv(D64_ONE, b), b))
        var cosh2 = dcosh(dmul(D64_TWO, r))
        var d = dadd(D64_ONE, dmul(w, cosh2))
        comptime if WHICH == CONT_VAR:
            return dmul(dmul(D64_HALF, e1), d)
        elif WHICH == CONT_SKEW:
            var t = dadd(dmul(_THREE, _sinh_exact(r)), dmul(dmul(w, dadd(w, D64_TWO)), _sinh_exact(dmul(_THREE, r))))
            return dneg(ddiv(dmul(dsqrt(dmul(w, e1)), t), dmul(dsqrt(D64_TWO), dmul(d, dsqrt(d)))))
        else:
            var w2 = dmul(w, w)
            var t = dadd(_THREE, dmul(_SIX, w))
            t = dadd(t, dmul(dmul(dmul(_FOUR, w2), dadd(w, D64_TWO)), cosh2))
            var quart = dadd(dadd(dmul(_THREE, w2), dmul(dmul(D64_TWO, w2), w)), dsub(dmul(w2, w2), _THREE))
            t = dadd(t, dmul(dmul(w2, dcosh(dmul(_FOUR, r))), quart))
            return dsub(ddiv(t, dmul(D64_TWO, dmul(d, d))), _THREE)


@always_inline
def _sinh_exact(x: D64) -> D64:
    """sinh(x) (johnsonsu's own map at a = 0, b = 1)."""
    return base_inverse[CONT_JOHNSONSU](x, D64_ZERO, D64_ONE)


def _scaled_e1(c: D64) -> D64:
    """e^c E_1(c), c > 0: gompertz' mean at c. E_1 is scipy.special.exp1's body; above 600, where e^-c nears the end of the
    float64 range, its asymptotic series 1 / c (1 - 1! / c + 2! / c^2 - ..), whose ninth term is below 1e-19."""
    if dlt(c, _E1_FAR):
        return dmul(dexp(c), sx_expn(D64_ONE, c))
    var term = D64_ONE
    var total = D64_ONE
    for k in range(1, 9):  # small-loop(the series' terms of one scalar)
        term = dneg(ddiv(dmul(term, dfrom_int(k)), c))
        total = dadd(total, term)
    return ddiv(total, c)


def cont_stat[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The standardized law's mean, variance, skewness or excess kurtosis (WHICH), parameters in their domain."""
    comptime MEAN = WHICH == CONT_MEAN
    comptime VAR = WHICH == CONT_VAR
    comptime SKEW = WHICH == CONT_SKEW
    comptime if DIST == CONT_EXPON:
        return D64_ONE if WHICH <= CONT_VAR else (D64_TWO if SKEW else _SIX)
    elif DIST == CONT_LOGNORM:
        var s = dmul(s1, s1)
        comptime if MEAN:
            return dexp(dmul(D64_HALF, s))
        else:
            var e = sd_expm1(s)
            comptime if VAR:
                return dmul(dexp(s), e)
            elif SKEW:
                return dmul(dsqrt(e), dadd(_THREE, e))
            else:
                # p^4 + 2 p^3 + 3 p^2 - 6 at p = 1 + e
                return dmul(e, dadd(dfrom_int(16), dmul(e, dadd(dfrom_int(15), dmul(e, dadd(_SIX, e))))))
    elif DIST == CONT_UNIFORM:
        comptime if MEAN:
            return D64_HALF
        elif VAR:
            return _q(1, 12)
        elif SKEW:
            return D64_ZERO
        else:
            return _q(-6, 5)
    elif DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX:
        var mean = dexp(sd_gammaln(dadd(D64_ONE, ddiv(D64_ONE, s1))))
        mean = dneg(mean) if DIST == CONT_WEIBULL_MAX else mean
        comptime if MEAN:
            return mean
        else:
            return _by_central[DIST, WHICH](mean, s1, s2)
    elif DIST == CONT_CAUCHY:
        return D64_NAN
    elif DIST == CONT_HALFCAUCHY:
        return D64_INF if WHICH <= CONT_VAR else D64_NAN
    elif DIST == CONT_LOGISTIC:
        comptime if VAR:
            return ddiv(dmul(_PI, _PI), _THREE)
        else:
            return _q(6, 5) if WHICH == CONT_KURT else D64_ZERO
    elif DIST == CONT_LAPLACE:
        comptime if VAR:
            return D64_TWO
        else:
            return _THREE if WHICH == CONT_KURT else D64_ZERO
    elif DIST == CONT_GUMBEL_R or DIST == CONT_GUMBEL_L:
        comptime if VAR:
            return ddiv(dmul(_PI, _PI), _SIX)
        elif WHICH == CONT_KURT:
            return _q(12, 5)
        else:
            var v = _EULER if MEAN else _GUMBEL_SKEW
            return dneg(v) if DIST == CONT_GUMBEL_L else v
    elif DIST == CONT_GENEXTREME:
        if dlt(s1, _GEV_CLOSED):
            return _gev_closed[WHICH](s1)
        var mean = _EULER
        if not deq(s1, D64_ZERO):
            mean = dneg(ddiv(sd_expm1(sd_gammaln(dadd(D64_ONE, s1))), s1))
        comptime if MEAN:
            return mean
        else:
            return _by_central[DIST, WHICH](mean, s1, s2)
    elif DIST == CONT_PARETO:
        if not dgt(s1, dfrom_int(WHICH)):
            return D64_INF if WHICH <= CONT_VAR else D64_NAN
        var b1 = dsub(s1, D64_ONE)
        comptime if MEAN:
            return ddiv(s1, b1)
        elif VAR:
            return ddiv(ddiv(ddiv(s1, b1), b1), dsub(s1, D64_TWO))
        elif SKEW:
            var root = dsqrt(ddiv(dsub(s1, D64_TWO), s1))
            return dmul(ddiv(dmul(D64_TWO, dadd(s1, D64_ONE)), dsub(s1, _THREE)), root)
        else:
            var top = dsub(dmul(dsub(dmul(dadd(s1, D64_ONE), s1), _SIX), s1), D64_TWO)
            return ddiv(dmul(_SIX, top), dmul(s1, dmul(dsub(s1, _THREE), dsub(s1, _FOUR))))
    elif DIST == CONT_GENPARETO:
        if not dlt(dmul(s1, dfrom_int(WHICH)), D64_ONE):
            return D64_INF if WHICH <= CONT_VAR else D64_NAN
        var l1 = dsub(D64_ONE, s1)
        var l2 = dsub(D64_ONE, dmul(D64_TWO, s1))
        comptime if MEAN:
            return ddiv(D64_ONE, l1)
        elif VAR:
            return ddiv(D64_ONE, dmul(dmul(l1, l1), l2))
        else:
            var l3 = dsub(D64_ONE, dmul(_THREE, s1))
            comptime if SKEW:
                return ddiv(dmul(dmul(D64_TWO, dadd(D64_ONE, s1)), dsqrt(l2)), l3)
            else:
                var l4 = dsub(D64_ONE, dmul(_FOUR, s1))
                var top = dadd(dmul(dadd(dmul(D64_TWO, s1), D64_ONE), s1), _THREE)
                return dsub(ddiv(dmul(dmul(_THREE, l2), top), dmul(l3, l4)), _THREE)
    elif DIST == CONT_RAYLEIGH:
        var val = dsub(_FOUR, _PI)
        comptime if MEAN:
            return dsqrt(dmul(D64_HALF, _PI))
        elif VAR:
            return dmul(D64_HALF, val)
        elif SKEW:
            return _over_three_halves(dmul(dmul(D64_TWO, dsub(_PI, _THREE)), dsqrt(_PI)), val)
        else:
            return dsub(ddiv(dmul(_SIX, _PI), val), ddiv(dfrom_int(16), dmul(val, val)))
    elif DIST == CONT_INVGAMMA:
        if not dgt(s1, dfrom_int(WHICH)):
            return D64_INF if WHICH <= CONT_VAR else D64_NAN
        var a1 = dsub(s1, D64_ONE)
        var a2 = dsub(s1, D64_TWO)
        var a3 = dsub(s1, _THREE)
        comptime if MEAN:
            return ddiv(D64_ONE, a1)
        elif VAR:
            return ddiv(ddiv(ddiv(D64_ONE, a1), a1), a2)
        elif SKEW:
            return ddiv(dmul(_FOUR, dsqrt(a2)), a3)
        else:
            var top = dmul(_SIX, dsub(dmul(dfrom_int(5), s1), dfrom_int(11)))
            return ddiv(ddiv(top, a3), dsub(s1, _FOUR))
    elif DIST == CONT_INVGAUSS:
        comptime if MEAN:
            return s1
        elif VAR:
            return dmul(s1, dmul(s1, s1))
        elif SKEW:
            return dmul(_THREE, dsqrt(s1))
        else:
            return dmul(dfrom_int(15), s1)
    elif DIST == CONT_HALFNORM:
        comptime if MEAN:
            return dsqrt(ddiv(D64_TWO, _PI))
        elif VAR:
            return dsub(D64_ONE, ddiv(D64_TWO, _PI))
        else:
            var p2 = dsub(_PI, D64_TWO)
            comptime if SKEW:
                return _over_three_halves(dmul(dsqrt(D64_TWO), dsub(_FOUR, _PI)), p2)
            else:
                return ddiv(dmul(dfrom_int(8), dsub(_PI, _THREE)), dmul(p2, p2))
    elif DIST == CONT_MAXWELL:
        var val = dsub(dmul(_THREE, _PI), dfrom_int(8))
        comptime if MEAN:
            return dmul(D64_TWO, dsqrt(ddiv(D64_TWO, _PI)))
        elif VAR:
            return ddiv(val, _PI)
        elif SKEW:
            return _over_three_halves(dmul(dsqrt(D64_TWO), dsub(dfrom_int(32), dmul(_TEN, _PI))), val)
        else:
            var top = dmul(_PI, dsub(dfrom_int(160), dmul(dfrom_int(12), _PI)))
            return ddiv(dsub(top, dfrom_int(384)), dmul(val, val))
    elif DIST == CONT_CHI:
        comptime if MEAN:
            return _chi_mean(s1)
        else:
            if dge(s1, _CHI_QUAD):
                var m = _gamma_mean[True, False](1, D64_ZERO, D64_ONE, dmul(D64_HALF, s1))[0]
                var r = _by_central[DIST, WHICH](m, s1, s2)
                return dmul(s1, r) if VAR else r
            var mu = _chi_mean(s1)
            var sq = dmul(mu, mu)
            var square = dsub(s1, sq)
            comptime if VAR:
                return square
            elif SKEW:
                var third = dmul(mu, dadd(dmul(D64_TWO, sq), dsub(D64_ONE, dmul(D64_TWO, s1))))
                return _over_three_halves(third, square)
            else:
                var top = dmul(dmul(D64_TWO, s1), dsub(D64_ONE, s1))
                top = dsub(top, dmul(_SIX, dmul(sq, sq)))
                top = dadd(top, dmul(dmul(_FOUR, sq), dsub(dmul(D64_TWO, s1), D64_ONE)))
                return ddiv(top, dmul(square, square))
    elif DIST == CONT_TRUNCNORM:
        var m = dmin(s2, dmax(s1, D64_ZERO))
        var off = _truncnorm_mean[_POWER, False](1, D64_ZERO, D64_ONE, s1, s2)[0]
        comptime if MEAN:
            return dadd(m, off)
        else:
            return _by_central[DIST, WHICH](off, s1, s2)
    elif DIST == CONT_TRIANG:
        var square = dadd(dsub(D64_ONE, s1), dmul(s1, s1))
        comptime if MEAN:
            return ddiv(dadd(s1, D64_ONE), _THREE)
        elif VAR:
            return ddiv(square, dfrom_int(18))
        elif SKEW:
            var top = dmul(dmul(dsub(dmul(D64_TWO, s1), D64_ONE), dadd(s1, D64_ONE)), dsub(s1, D64_TWO))
            return ddiv(_over_three_halves(dmul(dsqrt(D64_TWO), top), square), dfrom_int(5))
        else:
            return _q(-3, 5)
    elif DIST == CONT_POWERLAW:
        var a1 = dadd(s1, D64_ONE)
        var a2 = dadd(s1, D64_TWO)
        var a3 = dadd(s1, _THREE)
        comptime if MEAN:
            return ddiv(s1, a1)
        elif VAR:
            return ddiv(ddiv(ddiv(s1, a2), a1), a1)
        elif SKEW:
            return dmul(dmul(D64_TWO, ddiv(dsub(D64_ONE, s1), a3)), dsqrt(ddiv(a2, s1)))
        else:
            var top = dadd(dmul(dsub(dmul(dsub(s1, D64_ONE), s1), _SIX), s1), D64_TWO)
            return ddiv(dmul(_SIX, top), dmul(s1, dmul(a3, dadd(s1, _FOUR))))
    elif DIST == CONT_LOGGAMMA:
        comptime if MEAN:
            return sd_digamma(s1)
        else:
            var square = sd_polygamma(D64_ONE, s1)
            comptime if VAR:
                return square
            elif SKEW:
                return _over_three_halves(sd_polygamma(D64_TWO, s1), square)
            else:
                return ddiv(sd_polygamma(_THREE, s1), dmul(square, square))
    elif DIST == CONT_FISK:
        if not dgt(s1, dfrom_int(WHICH)):
            return D64_INF if WHICH <= CONT_VAR else D64_NAN
        comptime if MEAN:
            var t = ddiv(D64_ONE, s1)
            return ddiv(dmul(_PI, t), dsinpi(t))
        else:
            if dge(s1, _FISK_QUAD):
                var t = ddiv(D64_ONE, s1)
                return _by_central[DIST, WHICH](ddiv(dmul(_PI, t), dsinpi(t)), s1, s2)
            return _from_raw[DIST, WHICH](s1, s2, s3)
    elif DIST == CONT_EXPONWEIB or DIST == CONT_EXPONPOW or DIST == CONT_GOMPERTZ:
        var mean = (_scaled_e1(s1) if DIST == CONT_GOMPERTZ
                    else _hazard_mean[DIST, _POWER, False](1, D64_ZERO, D64_ONE, s1, s2)[0])
        comptime if MEAN:
            return mean
        else:
            return _by_central[DIST, WHICH](mean, s1, s2)
    elif DIST == CONT_LOGLAPLACE:
        comptime if MEAN:
            if not dgt(s1, D64_ONE):
                return D64_INF
            return ddiv(dmul(ddiv(s1, dsub(s1, D64_ONE)), s1), dadd(s1, D64_ONE))
        else:
            return _loglaplace_stat[WHICH](s1)
    elif DIST == CONT_VONMISES:
        comptime if MEAN or SKEW:
            return D64_ZERO
        else:
            return _by_central[DIST, WHICH](D64_ZERO, s1, s2)
    elif DIST == CONT_NCT:
        comptime if MEAN:
            var aux0 = D64_ZERO
            var aux1 = D64_ZERO
            return cont_moment_step[DIST](1, D64_ONE, D64_ZERO, aux0, aux1, s1, s2, s3)
        else:
            return _from_raw[DIST, WHICH](s1, s2, s3)
    elif DIST == CONT_NCX2:
        comptime if MEAN:
            return dadd(s1, s2)
        else:
            var c2 = dadd(s1, dmul(D64_TWO, s2))
            comptime if VAR:
                return dmul(D64_TWO, c2)
            elif SKEW:
                return _over_three_halves(dmul(dsqrt(dfrom_int(8)), dadd(s1, dmul(_THREE, s2))), c2)
            else:
                return ddiv(dmul(dfrom_int(12), dadd(s1, dmul(_FOUR, s2))), dmul(c2, c2))
    elif DIST == CONT_NCF:
        var d2 = dsub(s2, D64_TWO)
        if not dgt(s2, dfrom_int(2 * WHICH)):
            return D64_INF if WHICH <= CONT_VAR else D64_NAN
        comptime if MEAN:
            return ddiv(dmul(s2, dadd(s1, s3)), dmul(s1, d2))
        elif WHICH == CONT_KURT:
            return _from_raw[DIST, WHICH](s1, s2, s3)
        else:
            # B = dfn (dfn + dfd - 2) + 2 (dfn + dfd - 2) nc + nc^2
            var t = dadd(s1, d2)
            var bottom = dadd(dmul(t, dadd(s1, dmul(D64_TWO, s3))), dmul(s3, s3))
            comptime if VAR:
                var r = ddiv(s2, dmul(s1, d2))
                return dmul(dmul(D64_TWO, dmul(r, r)), ddiv(bottom, dsub(s2, _FOUR)))
            else:
                var side = dadd(s1, t)  # 2 dfn + dfd - 2
                var top = dmul(dmul(t, side), dadd(s1, dmul(_THREE, s3)))
                var sq = dmul(s3, s3)
                top = dadd(top, dadd(dmul(dmul(_SIX, t), sq), dmul(D64_TWO, dmul(sq, s3))))
                var root = dsqrt(dmul(dfrom_int(8), dsub(s2, _FOUR)))
                return ddiv(dmul(root, _over_three_halves(top, bottom)), dsub(s2, _SIX))
    elif DIST == CONT_SKEWNORM:
        var mean = _skew_mean(s1)
        comptime if MEAN:
            return mean
        else:
            var sq = dmul(mean, mean)
            var square = dsub(D64_ONE, sq)
            comptime if VAR:
                return square
            elif SKEW:
                return _over_three_halves(dmul(dmul(D64_HALF, dsub(_FOUR, _PI)), dmul(mean, sq)), square)
            else:
                return ddiv(dmul(dmul(D64_TWO, dsub(_PI, _THREE)), dmul(sq, sq)), dmul(square, square))
    elif DIST == CONT_JOHNSONSU:
        return _johnsonsu_stat[WHICH](s1, s2)
    else:
        var mean = _normal_mean[DIST, _POWER, False](1, D64_ZERO, D64_ONE, s1, s2)[0]
        comptime if MEAN:
            return mean
        else:
            return _by_central[DIST, WHICH](mean, s1, s2)


# ================================================================ the entropy


def _density_entropy[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """-integral f log f of nct, ncx2 and ncf by the trapezoid rule on `cont_logpdf`: over w = log x for the laws on x > 0,
    from the centre (df + nc or (dfn + nc) / dfn); over x = sqrt(df) sinh(w) for nct (x = w for an infinite df: the normal's
    entropy is answered by the caller), from nc. The step is a sixth of the law's relative width, at most 1/8."""
    var w0: D64
    var width: D64
    var root = D64_ONE  # nct's sqrt(df)
    comptime if DIST == CONT_NCT:
        root = dsqrt(s1)
        w0 = dasinh(ddiv(s2, root))  # (where the rule starts: its last place moves nothing)
        var spread = dsqrt(dadd(D64_ONE, ddiv(dmul(s2, s2), dmul(D64_TWO, s1))))
        width = ddiv(spread, dsqrt(dadd(s1, dmul(s2, s2))))
    elif DIST == CONT_NCX2:
        var centre = dadd(s1, s2)
        w0 = dlog(centre)
        width = ddiv(dsqrt(dmul(D64_TWO, dadd(s1, dmul(D64_TWO, s2)))), centre)
    else:
        var centre = dadd(s1, s3)
        w0 = dlog(ddiv(centre, s1))
        var part = ddiv(dmul(D64_TWO, dadd(s1, dmul(D64_TWO, s3))), dmul(centre, centre))
        width = dsqrt(dadd(part, ddiv(D64_TWO, s2)))
    var step = dmin(_EIGHTH, ddiv(width, _SIX))
    var shape = cont_log_shape[DIST](s1, s2)
    var sum_ = _Rule()
    var mass = _Rule()
    for side in range(2):  # small-loop(up from the centre, then down)
        sum_.side()
        mass.side()
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var w = dadd(w0, dmul(step, dfrom_int(j if side == 0 else -j)))
            if dgt(dabs(w), _W_END):
                break
            var x: D64
            var jacobian: D64
            comptime if DIST == CONT_NCT:
                x = dmul(root, _sinh_exact(w))
                jacobian = dmul(root, dcosh(w))
            else:
                x = dexp(w)
                jacobian = x
            var lp = cont_logpdf_at[DIST](x, s1, s2, s3, shape)
            var p = dmul(dexp(lp), jacobian)
            var value = dneg(dmul(p, lp)) if dgt(p, D64_ZERO) else D64_ZERO
            var one = sum_.add(value)
            var two = mass.add(p)
            if one and two:
                break
    return ddiv(sum_.total, mass.total)


def _skewnorm_entropy(a: D64) -> D64:
    """log(2 pi) / 2 + 1/2 - log 2 - E, E = integral 2 phi(z) Phi(a z) log Phi(a z) dz = integral phi(z) h(a z) dz,
    h(y) = Phi(y) log Phi(y) + Phi(-y) log Phi(-y), even and within e^(-y^2 / 2) of 0 for large y: the trapezoid rule at step
    1/4 of the narrower of z and a z (Phi has no zero with |Im y| < 2.8), twice the positive side."""
    var aa = dabs(a)
    var unit = ddiv(D64_ONE, dmax(D64_ONE, aa))
    var total = D64_ZERO
    for j in range(61):  # small-loop(the rule's fixed nodes: at 15 both factors have underflowed 1e-18)
        var z = dmul(dmul(_QUARTER, dfrom_int(j)), unit)
        var y = dmul(aa, z)
        var up = d_log_ndtr(y)
        var low = d_log_ndtr(dneg(y))
        var h = dadd(dmul(dexp(up), up), dmul(dexp(low), low))
        var term = dmul(dexp(d_norm_logpdf(z)), h)
        total = dadd(total, dmul(D64_HALF, term) if j == 0 else term)
    var e = dmul(dmul(D64_HALF, unit), total)  # twice the positive side at step unit / 4
    return dsub(dsub(dadd(_LOG_SQRT_2PI, D64_HALF), _LN2), e)


def cont_entropy[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The standardized differential entropy (nats), parameters in their domain."""
    comptime if DIST == CONT_EXPON:
        return D64_ONE
    elif DIST == CONT_UNIFORM:
        return D64_ZERO
    elif DIST == CONT_LOGNORM:
        return dadd(dadd(_LOG_SQRT_2PI, D64_HALF), dlog(s1))
    elif DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX:
        return dadd(dsub(dmul(_EULER, dsub(D64_ONE, ddiv(D64_ONE, s1))), dlog(s1)), D64_ONE)
    elif DIST == CONT_CAUCHY:
        return dlog(dmul(_FOUR, _PI))
    elif DIST == CONT_HALFCAUCHY:
        return dlog(dmul(D64_TWO, _PI))
    elif DIST == CONT_LOGISTIC:
        return D64_TWO
    elif DIST == CONT_FISK:
        return dsub(D64_TWO, dlog(s1))
    elif DIST == CONT_LAPLACE:
        return dadd(D64_ONE, _LN2)
    elif DIST == CONT_LOGLAPLACE:
        return dsub(dadd(D64_ONE, _LN2), dlog(s1))
    elif DIST == CONT_GUMBEL_R or DIST == CONT_GUMBEL_L:
        return dadd(D64_ONE, _EULER)
    elif DIST == CONT_GENEXTREME:
        return dadd(dmul(_EULER, dsub(D64_ONE, s1)), D64_ONE)
    elif DIST == CONT_PARETO:
        return dsub(dadd(D64_ONE, ddiv(D64_ONE, s1)), dlog(s1))
    elif DIST == CONT_GENPARETO:
        return dadd(D64_ONE, s1)
    elif DIST == CONT_RAYLEIGH:
        return dsub(dadd(D64_ONE, dmul(D64_HALF, _EULER)), dmul(D64_HALF, _LN2))
    elif DIST == CONT_POWERLAW:
        return dsub(dsub(D64_ONE, ddiv(D64_ONE, s1)), dlog(s1))
    elif DIST == CONT_TRIANG:
        return dsub(D64_HALF, _LN2)
    elif DIST == CONT_HALFNORM:
        return dsub(dadd(_LOG_SQRT_2PI, D64_HALF), _LN2)
    elif DIST == CONT_MAXWELL:
        return dsub(dadd(_EULER, _LOG_SQRT_2PI), D64_HALF)
    elif DIST == CONT_CHI:
        var h = dmul(D64_HALF, s1)
        return dsub(d_entropy_g(h), dmul(D64_HALF, dadd(sd_digamma(h), _LN2)))
    elif DIST == CONT_LOGGAMMA:
        return dsub(d_entropy_g(s1), sd_digamma(s1))
    elif DIST == CONT_INVGAMMA:
        return dsub(d_entropy_g(s1), dmul(D64_TWO, sd_digamma(s1)))
    elif DIST == CONT_GOMPERTZ:
        # -log density = E - log c - x and E's mean is 1
        return dsub(dsub(D64_ONE, dlog(s1)), _scaled_e1(s1))
    elif DIST == CONT_INVGAUSS:
        # (1 + log(2 pi) + 3 log mu) / 2 - 3/2 e^(2 / mu) E_1(2 / mu)
        var part = _scaled_e1(ddiv(D64_TWO, s1))
        return dadd(dadd(_LOG_SQRT_2PI, D64_HALF), dmul(_THREE_HALVES, dsub(dlog(s1), part)))
    elif DIST == CONT_EXPONPOW:
        return dsub(dsub(D64_ONE, dlog(s1)), _hazard_mean[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2)[0])
    elif DIST == CONT_EXPONWEIB:
        var head = dsub(ddiv(dsub(s1, D64_ONE), s1), dadd(dlog(s1), dlog(s2)))
        return dadd(head, _hazard_mean[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2)[0])
    elif DIST == CONT_TRUNCNORM:
        return _truncnorm_mean[_ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2)[0]
    elif DIST == CONT_VONMISES:
        # log(2 pi I0 e^-kappa) + kappa (1 - I1 / I0), 1 - cos x = 2 v
        var whole = vm_whole(s1)
        var part = ddiv(vm_integral[True](s1, D64_ZERO, D64_ONE), whole)
        return dadd(dlog(dmul(D64_TWO, whole)), dmul(dmul(D64_TWO, s1), part))
    elif DIST == CONT_SKEWNORM:
        return _skewnorm_entropy(s1)
    elif DIST == CONT_JOHNSONSU:
        # -log density = z^2 / 2 + log(2 pi) / 2 - log b + log(1 + x^2) / 2
        var part = _normal_mean[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2)[0]
        return dadd(dsub(dadd(_LOG_SQRT_2PI, D64_HALF), dlog(s2)), part)
    elif DIST == CONT_JOHNSONSB:
        # -log density = z^2 / 2 + log(2 pi) / 2 - log b + log(x (1 - x)): the rule's value is the last term's negative
        var part = _normal_mean[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2)[0]
        return dsub(dsub(dadd(_LOG_SQRT_2PI, D64_HALF), dlog(s2)), part)
    else:
        comptime if DIST == CONT_NCT:
            if deq(s1, D64_INF):
                return dadd(_LOG_SQRT_2PI, D64_HALF)
        return _density_entropy[DIST](s1, s2, s3)
