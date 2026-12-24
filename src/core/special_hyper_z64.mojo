# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HYPERGEOMETRIC FUNCTIONS 0F1, 1F1 AND 2F1 AND THE ORTHOGONAL POLYNOMIALS OF A COMPLEX ARGUMENT, real parameters, over
pairs of binary64 words (lane w792, 2026-12-23), one body each for the host loop and every kernel. The equations and the
transformations are core/special_hyper_d64.mojo's (DLMF 13, 15).

  0F1(; v; z)      the power series for |z| <= max(1, |v|), else Gamma(v) w^(1 - v) I_(v - 1)(2 w), w = sqrt z (10.39.9)
  1F1(a; b; z)     Re z < 0: Kummer's exp(z) 1F1(b - a; b; -z). A whole a <= 0: the recurrence in the degree. The power series
                   in double words to |z| = 30 (nearer for a large a); from |z| = 40 with (|a| + |b - a| + 1)^2 <= 2 |z| on the
                   asymptotic series with both its exponentials (13.7.2); between them Taylor steps of the differential equation
                   along the ray, each at most half way to the singular point 0
  2F1(a, b; c; z)  a whole a, b, c - a or c - b <= 0: a polynomial, by the recurrence in its degree where the parameters allow
                   it (`_polynomial`), else the series. |z| <= 1/2: the series in double words. Re z < 1/2: Pfaff's
                   transformation into the unit disc. Else Taylor steps of the equation from a point on the imaginary axis
                   straight to z, a line no nearer to 0 or 1 than its ends. The cut z > 1 counts as its upper side
  polynomials      the hypergeometric form of each (18.5.7 to 18.5.12), a whole degree by the recurrence, a fractional one by 2F1
                   or 1F1

THE ACCURACY: about 1e-14 of |value| for parameters of moderate size; a large |a b| costs its Taylor steps' roundings. THE CAPS:
the series 20000 terms, the Taylor steps 10^5 of 4000 terms (1F1 past |z| of some 4 10^5 where the asymptotic series does not
serve), the degree 10^6: NaN past them. No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, disnan, dle, dlt,
    dmax, dmin, dmul, dneg, dsqrt, dsub, dto_int,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul, dd_mul_d, dd_neg, dd_of, dd_scale, dd_two_sum
from core.special_bessel_z64 import z_bessel, ZB_I, ZB_SCALED
from core.special_d64 import sd_gammaln_pub, _sd_is_inf, _sd_is_integer
from core.special_elem_z64 import z_conj, z_grown, z_is_real, z_isinf, z_isnan, z_nan, z_turn
from core.special_gamma_d64 import sx_binom, sx_gamma, sx_gammasgn, sx_poch, sx_rgamma
from core.special_hyper_d64 import sx_hyp0f1, sx_hyp1f1, sx_hyp2f1, z_gauss_step
from core.special_poly_d64 import px_is_degree
from core.z64_words import (
    Z64, z_add, z_div, z_exp, z_log, z_mul, z_neg, z_of, z_size, z_spread, z_sqrt, z_sub, z_times,
)

comptime Eight = SIMD[DType.uint64, 8]
comptime ZThree = SIMD[DType.uint64, 4]

comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _30 = bitcast[DType.uint64](Float64(30.0))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _70 = bitcast[DType.uint64](Float64(70.0))
comptime _100 = bitcast[DType.uint64](Float64(100.0))
comptime _196 = bitcast[DType.uint64](Float64(196.0))
comptime _LOG_SCALE = bitcast[DType.uint64](Float64(354.89135644669199842))
comptime _PAST = UInt64(0x6570000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)
comptime _DD_STOP = UInt64(0x3C10000000000000)
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _TAYLOR_MAX = 4000
comptime _STEPS_MAX = 100000

#: the polynomials of `z_orthogonal`
comptime ZP_LEGENDRE = 0
comptime ZP_CHEBYT = 1
comptime ZP_CHEBYU = 2
comptime ZP_GEGENBAUER = 3
comptime ZP_JACOBI = 4
comptime ZP_SH_JACOBI = 5
comptime ZP_GENLAGUERRE = 6
comptime ZP_LAGUERRE = 7
#: the hypergeometric functions themselves, of the same two kernels
comptime ZP_HYP2F1 = 8
comptime ZP_HYP1F1 = 9


@always_inline
def _is_pole(x: D64) -> Bool:
    """x = 0, -1, -2, .."""
    return dle(x, D64_ZERO) and _sd_is_integer(x)


@always_inline
def _word(z: Z64, e: D64) -> ZThree:
    """The complex word z and the exponent e it is to be multiplied by exp of."""
    return ZThree(z[0], z[1], e, D64_ZERO)


@always_inline
def _series[TOP: Int](a: D64, b: D64, c: D64, z: Z64) -> Eight:
    """sum_k t_k and sum_k k t_k, t_k = (a)_k (b)_k z^k / ((c)_k k!) with TOP of the two upper parameters, in double words: (real,
    imaginary, slope's real, imaginary, exponent, ..). It ends at a term that is 0 or, past the last change of sign, no longer
    adds anything. NaN at the cap."""
    var settled = dneg(c)
    comptime if TOP >= 1:
        settled = dmax(settled, dneg(a))
    comptime if TOP >= 2:
        settled = dmax(settled, dneg(b))
    var tr = dd_of(D64_ONE)
    var ti = dd_of(D64_ZERO)
    var sr = tr
    var si = ti
    var dr = ti
    var di = ti
    var taken = 0
    for k in range(20000):  # small-loop(the terms of one scalar: some hundreds)
        var at = dfrom_int(k)
        var next = dfrom_int(k + 1)
        var before = dadd(dabs(tr[0]), dabs(ti[0]))
        var by = dd_of(D64_ONE)
        comptime if TOP >= 1:
            by = dd_two_sum(a, at)
        comptime if TOP >= 2:
            by = dd_mul(by, dd_two_sum(b, at))
        by = dd_div(by, dd_mul_d(dd_two_sum(c, at), next))
        var re = dd_add(dd_mul_d(tr, z[0]), dd_neg(dd_mul_d(ti, z[1])))
        ti = dd_mul(dd_add(dd_mul_d(tr, z[1]), dd_mul_d(ti, z[0])), by)
        tr = dd_mul(re, by)
        var size = dadd(dabs(tr[0]), dabs(ti[0]))
        sr = dd_add(sr, tr)
        si = dd_add(si, ti)
        dr = dd_add(dr, dd_mul_d(tr, next))
        di = dd_add(di, dd_mul_d(ti, next))
        var least = dmul(dadd(dabs(sr[0]), dabs(si[0])), _DD_STOP)
        if deq(size, D64_ZERO) or (dle(size, least) and dlt(size, before) and dgt(at, settled)):
            return Eight(sr[0], si[0], dr[0], di[0], dmul(dfrom_int(taken), _LOG_SCALE), D64_ZERO, D64_ZERO, D64_ZERO)
        if dgt(dmax(size, dadd(dabs(sr[0]), dabs(si[0]))), _PAST):
            tr = dd_scale(tr, _DOWN)
            ti = dd_scale(ti, _DOWN)
            sr = dd_scale(sr, _DOWN)
            si = dd_scale(si, _DOWN)
            dr = dd_scale(dr, _DOWN)
            di = dd_scale(di, _DOWN)
            taken += 1
    return Eight(D64_NAN)


# ---------------------------------------------------------------- 0F1


def z_hyp0f1(v: D64, z: Z64) -> Z64:
    """0F1(; v; z): NaN at a whole v <= 0, for an infinite argument and for NaN."""
    if disnan(v) or z_isnan(z) or _is_pole(v) or _sd_is_inf(v):
        return z_nan()
    if z_is_real(z):
        return Z64(sx_hyp0f1(v, z[0]), z[1])
    if z_isinf(z):
        return z_nan()
    if dle(z_size(z), dmax(D64_ONE, dabs(v))):
        var s = _series[0](D64_ZERO, D64_ZERO, v, z)
        return z_grown(Z64(s[0], s[1]), s[4])
    var w = z_sqrt(z)
    var order = dsub(v, D64_ONE)
    var level = z_times(z_log(w), dneg(order))
    var bessel = z_bessel(ZB_I + ZB_SCALED, order, z_times(w, D64_TWO))
    var turned = z_mul(z_times(bessel, sx_gammasgn(v)), z_exp(Z64(D64_ZERO, level[1])))
    return z_grown(turned, dadd(dadd(level[0], sd_gammaln_pub(v)), dmul(D64_TWO, w[0])))


# ---------------------------------------------------------------- 1F1


def _laguerre(n: Int, b: D64, z: Z64) -> ZThree:
    """1F1(-n; b; z): (b + k) M_k+1 = (2 k + b - z) M_k - k M_k-1, in differences."""
    var here = z_of(D64_ONE)
    var d = z_of(D64_ZERO)
    var taken = 0
    for k in range(n):  # small-loop(the degree of one scalar: at most 10^6)
        d = z_times(z_sub(z_times(d, dfrom_int(k)), z_mul(z, here)), ddiv(D64_ONE, dadd(b, dfrom_int(k))))
        here = z_add(here, d)
        if dgt(z_spread(here), _PAST):
            here = z_times(here, _DOWN)
            d = z_times(d, _DOWN)
            taken += 1
    return _word(here, dmul(dfrom_int(taken), _LOG_SCALE))


def _far_sum(a: D64, b: D64, w: Z64) -> Z64:
    """sum_k (a)_k (b)_k w^k / k!, to its smallest term."""
    var term = z_of(D64_ONE)
    var total = term
    for k in range(200):  # small-loop(the series' terms of one scalar: under eighty at |z| = 40)
        var at = dfrom_int(k)
        var next = z_times(z_mul(term, w), ddiv(dmul(dadd(a, at), dadd(b, at)), dfrom_int(k + 1)))
        if k > 0 and dgt(z_spread(next), z_spread(term)) and dlt(z_spread(term), D64_ONE):
            break
        term = next
        total = z_add(total, term)
        if dle(z_spread(term), dmul(z_spread(total), _TERM_STOP)):
            break
    return total


@always_inline
def _gamma_quotient(b: D64, a: D64) -> ZThree:
    """Gamma(b) / Gamma(a) as (word, 0, exponent); 0 at a pole of the lower one."""
    if _is_pole(a):
        return ZThree(D64_ZERO)
    if dle(dmax(dabs(a), dabs(b)), _70):
        return ZThree(dmul(sx_gamma(b), sx_rgamma(a)), D64_ZERO, D64_ZERO, D64_ZERO)
    return ZThree(dmul(sx_gammasgn(b), sx_gammasgn(a)), D64_ZERO, dsub(sd_gammaln_pub(b), sd_gammaln_pub(a)), D64_ZERO)


def _kummer_far(a: D64, b: D64, z: Z64) -> ZThree:
    """DLMF 13.7.2, Re z >= 0: exp(z) z^(a - b) Gamma(b) / Gamma(a) and exp(+-i pi a) z^-a Gamma(b) / Gamma(b - a) times their
    series."""
    var inverse = z_div(z_of(D64_ONE), z)
    var level = z_log(z)
    var one = _gamma_quotient(b, a)
    var two = _gamma_quotient(b, dsub(b, a))
    var up = z_add(z, z_times(level, dsub(a, b)))
    var down = z_times(level, dneg(a))
    var e = dadd(up[0], one[2])
    var f = dadd(down[0], two[2])
    var top = dmax(e, f) if not deq(one[0], D64_ZERO) and not deq(two[0], D64_ZERO) else (
        f if deq(one[0], D64_ZERO) else e)
    var total = z_of(D64_ZERO)
    if not deq(one[0], D64_ZERO):
        var sum = z_times(_far_sum(dsub(D64_ONE, a), dsub(b, a), inverse), one[0])
        total = z_mul(sum, z_exp(Z64(dsub(e, top), up[1])))
    if not deq(two[0], D64_ZERO):
        var sum = z_times(_far_sum(a, dadd(dsub(a, b), D64_ONE), z_neg(inverse)), two[0])
        var turn = z_turn(dneg(a) if dlt(z[1], D64_ZERO) else a)
        total = z_add(total, z_mul(z_mul(sum, turn), z_exp(Z64(dsub(f, top), down[1]))))
    return _word(total, top)


def _kummer_walk(a: D64, b: D64, z: Z64, first: D64) -> ZThree:
    """1F1(a; b; z) from its series at |z0| = `first` by Taylor steps of z w'' + (b - z) w' - a w = 0 along the ray."""
    var size = z_size(z)
    var ray = z_times(z, ddiv(D64_ONE, size))
    var reach = first
    var at = z_times(ray, reach)
    var s = _series[1](a, D64_ZERO, b, at)
    if disnan(s[0]):
        return ZThree(D64_NAN)
    var f = Z64(s[0], s[1])
    var g = z_div(Z64(s[2], s[3]), at)
    var e = s[4]
    for _ in range(_STEPS_MAX):  # small-loop(the steps of one scalar: |z| / 4 of them, more for a large a)
        var h = dmin(dmul(D64_HALF, reach), ddiv(_FOUR, dadd(D64_ONE, dsqrt(ddiv(dadd(dabs(a), dabs(b)), reach)))))
        var last = dge(dadd(reach, h), size)
        if last:
            h = dsub(size, reach)
        var step = z_times(ray, h)
        var unit = z_div(step, at)  # h / z0
        var drift = z_sub(z_of(b), at)
        var low = f
        var high = z_mul(g, step)
        var total = z_add(low, high)
        var steep = high
        var done = False
        for n in range(_TAYLOR_MAX):  # small-loop(the series' terms: some sixty)
            var under = ddiv(D64_ONE, dfrom_int((n + 1) * (n + 2)))
            var push = z_times(z_mul(low, step), dadd(a, dfrom_int(n)))
            var drag = z_times(z_mul(high, Z64(dadd(drift[0], dfrom_int(n)), drift[1])), dfrom_int(n + 1))
            var next = z_times(z_mul(z_sub(push, drag), unit), under)
            low = high
            high = next
            total = z_add(total, next)
            steep = z_add(steep, z_times(next, dfrom_int(n + 2)))
            var least = dmul(z_spread(total), _TERM_STOP)
            if n > 3 and dle(dmul(dfrom_int(n + 2), z_spread(high)), least) and dle(dmul(dfrom_int(n + 1), z_spread(low)), least):
                done = True
                break
        if not done:
            break
        f = total
        g = z_div(steep, step) if dgt(h, D64_ZERO) else g
        if last:
            return _word(f, e)
        reach = dadd(reach, h)
        at = z_times(ray, reach)
        if dgt(z_spread(f), _PAST):
            f = z_times(f, _DOWN)
            g = z_times(g, _DOWN)
            e = dadd(e, _LOG_SCALE)
    return ZThree(D64_NAN)


def _kummer_right(a: D64, b: D64, z: Z64) -> ZThree:
    """1F1(a; b; z), Re z >= 0 or a a whole number <= 0; b no pole the function meets."""
    if _is_pole(a):
        if not px_is_degree(a):
            return ZThree(D64_NAN)
        return _laguerre(dto_int(dneg(a)), b, z)
    var size = z_size(z)
    var spread = dadd(dadd(dabs(a), dabs(dsub(b, a))), D64_ONE)
    if dge(size, _FORTY) and dle(dmul(spread, ddiv(spread, size)), D64_TWO):
        return _kummer_far(a, b, z)
    # the series' terms rise to exp(2 sqrt(|a z|)) and exp(|z|) at the most
    var first = dmin(_30, ddiv(_196, dadd(dabs(a), D64_ONE)))
    if dle(size, first):
        var s = _series[1](a, D64_ZERO, b, z)
        return ZThree(s[0], s[1], s[4], D64_ZERO)
    return _kummer_walk(a, b, z, first)


def z_hyp1f1(a: D64, b: D64, z: Z64) -> Z64:
    """Kummer's 1F1(a; b; z). At a whole b <= 0 the polynomial of a whole a with b <= a <= 0, else +inf."""
    if disnan(a) or disnan(b) or z_isnan(z) or _sd_is_inf(a) or _sd_is_inf(b):
        return z_nan()
    if z_is_real(z):
        return Z64(sx_hyp1f1(a, b, z[0]), z[1])
    if z_isinf(z):
        return z_nan()
    var polynomial = _is_pole(a)
    if _is_pole(b) and not (polynomial and dge(a, b)):
        return Z64(D64_INF, D64_ZERO)
    var other = dsub(b, a)
    if not polynomial and (dlt(z[0], D64_ZERO) or _is_pole(other)):
        var turned = _kummer_right(other, b, z_neg(z))
        return z_grown(z_mul(Z64(turned[0], turned[1]), z_exp(Z64(D64_ZERO, z[1]))), dadd(turned[2], z[0]))
    var plain = _kummer_right(a, b, z)
    return z_grown(Z64(plain[0], plain[1]), plain[2])


# ---------------------------------------------------------------- 2F1


def _polynomial(degree: D64, b: D64, c: D64, z: Z64) -> Z64:
    """2F1(-n, b; c; z), n = `degree` whole: R_k = 2F1(-k, k + s; c; z), s = b - n, by -z R_k = A_k (R_k+1 - R_k) - C_k (R_k -
    R_k-1) (DLMF 18.9 for the Jacobi polynomials over their values at 1), stable for c > 0 and s > -1; else the series."""
    if not px_is_degree(degree):
        return z_nan()
    var n = dto_int(degree)
    var s = dsub(b, degree)
    if n == 0:
        return z_of(D64_ONE)
    if not dgt(c, D64_ZERO) or not dgt(s, dneg(D64_ONE)):
        var sum = _series[2](dneg(degree), b, c, z)
        return z_grown(Z64(sum[0], sum[1]), sum[4])
    var beta = dsub(s, c)
    var here = z_of(D64_ONE)
    var d = z_of(D64_ZERO)
    for k in range(n):  # small-loop(the degree of one scalar: at most 10^6)
        var at = dfrom_int(k)
        var twice = dadd(dfrom_int(2 * k), s)
        var rise: D64
        var keep = D64_ZERO
        if k == 0:  # A_0 = c / (s + 1), C_0 = 0
            rise = ddiv(c, dadd(s, D64_ONE))
        else:
            rise = ddiv(dmul(dadd(at, s), dadd(at, c)), dmul(twice, dadd(twice, D64_ONE)))
            keep = ddiv(dmul(at, dadd(at, beta)), dmul(dsub(twice, D64_ONE), twice))
        d = z_times(z_sub(z_times(d, keep), z_mul(z, here)), ddiv(D64_ONE, rise))
        here = z_add(here, d)
    return here


def _gauss_inside(a: D64, b: D64, c: D64, z_in: Z64) -> Z64:
    """2F1(a, b; c; z), none of a, b, c a whole number <= 0, z finite and not 1 (module note)."""
    var below = dlt(z_in[1], D64_ZERO)
    var z = Z64(z_in[0], dabs(z_in[1]))
    var ab = dadd(dabs(dmul(a, b)), D64_ONE)
    var first = dmin(D64_HALF, ddiv(dmul(_100, dadd(dabs(c), D64_ONE)), ab))
    if dle(z_size(z), first):
        var whole = _series[2](a, b, c, z)
        var value = z_grown(Z64(whole[0], whole[1]), whole[4])
        return z_conj(value) if below else value
    var at = Z64(D64_ZERO, first)
    var start = _series[2](a, b, c, at)
    if disnan(start[0]):
        return z_nan()
    var f = Z64(start[0], start[1])
    var g = z_div(Z64(start[2], start[3]), at)
    var s = dadd(dadd(a, b), D64_ONE)
    for _ in range(_STEPS_MAX):  # small-loop(the steps of one scalar: |z - 1| or |z| by a factor each, more for large a b)
        var beside = Z64(dsub(D64_ONE, at[0]), dneg(at[1]))
        var rest = z_sub(z, at)
        var left = z_size(rest)
        var q = dmul(z_size(at), z_size(beside))
        var h = dmul(D64_HALF, dmin(z_size(at), z_size(beside)))
        h = dmin(h, dmul(_FOUR, dsqrt(ddiv(q, ab))))
        h = dmin(h, ddiv(dmul(_FOUR, q), dadd(z_size(z_sub(z_of(c), z_times(at, s))), D64_ONE)))
        var last = dge(h, left)
        var step = rest if last else z_times(rest, ddiv(h, left))
        if not deq(left, D64_ZERO):
            var next = z_gauss_step(a, b, c, s, at, beside, step, f, g)
            f = Z64(next[0], next[1])
            g = Z64(next[2], next[3])
        if disnan(f[0]) or disnan(f[1]):
            return z_nan()
        if last:
            var value = z_grown(f, start[4])
            return z_conj(value) if below else value
        at = z_add(at, step)
    return z_nan()


def z_hyp2f1(a_in: D64, b_in: D64, c: D64, z: Z64) -> Z64:
    """Gauss's 2F1(a, b; c; z), its cut [1, inf). +inf at a whole c <= 0 the series meets."""
    if disnan(a_in) or disnan(b_in) or disnan(c) or z_isnan(z) or _sd_is_inf(a_in) or _sd_is_inf(b_in) or _sd_is_inf(c):
        return z_nan()
    if z_is_real(z) and dle(z[0], D64_ONE):
        return Z64(sx_hyp2f1(a_in, b_in, c, z[0]), z[1])
    if z_isinf(z):
        return z_nan()
    var a = dmin(a_in, b_in)
    var b = dmax(a_in, b_in)
    if _is_pole(a) or _is_pole(b):
        var top = b if _is_pole(b) else a  # the polynomial of the lower degree
        if _is_pole(c) and dlt(top, c):
            return Z64(D64_INF, D64_ZERO)
        return _polynomial(dneg(top), a if _is_pole(b) else b, c, z)
    if _is_pole(c):
        return Z64(D64_INF, D64_ZERO)
    var ca = dsub(c, a)
    var cb = dsub(c, b)
    # log(1 - z), of the lower side for a z on the cut or above it
    var beside = Z64(dsub(D64_ONE, z[0]), dneg(z[1]))
    var level = z_log(beside)
    if _is_pole(cb) or _is_pole(ca):  # Euler's transformation
        var value = _polynomial(dneg(ca if _is_pole(ca) else cb), cb if _is_pole(ca) else ca, c, z)
        return z_mul(value, z_exp(z_times(level, dsub(ca, b))))
    if dlt(z[0], D64_HALF) and dgt(z_size(z), D64_HALF):  # Pfaff's: z / (z - 1)
        var value = _gauss_inside(a, cb, c, z_neg(z_div(z, beside)))
        return z_mul(value, z_exp(z_times(level, dneg(a))))
    return _gauss_inside(a, b, c, z)


# ---------------------------------------------------------------- the orthogonal polynomials


@always_inline
def _scaled_quotient(factor: D64, value: Z64) -> Z64:
    """factor times value, and 0 where the factor is (a value may be infinite there)."""
    return z_of(D64_ZERO) if deq(factor, D64_ZERO) else z_times(value, factor)


def z_orthogonal(kind: Int, n: D64, a: D64, b: D64, z: Z64) -> Z64:
    """Polynomial or function `kind` (ZP_*) of degree n at z. Legendre: a not 0 shifted. Chebyshev: a the form of
    core/special_orth_d64.mojo `sx_eval_chebyt`. Gegenbauer: a its parameter; Jacobi: a, b its two; shifted Jacobi: p, q.
    Laguerre: a its order. The two hypergeometric functions: n, a, b their parameters."""
    if kind == ZP_HYP2F1:
        return z_hyp2f1(n, a, b, z)
    if kind == ZP_HYP1F1:
        return z_hyp1f1(n, a, z)
    if disnan(n) or disnan(a) or disnan(b) or z_isnan(z) or _sd_is_inf(n) or _sd_is_inf(a) or _sd_is_inf(b):
        return z_nan()
    var whole = _sd_is_integer(n)
    if kind == ZP_GENLAGUERRE or kind == ZP_LAGUERRE:
        if not dgt(a, dneg(D64_ONE)):
            return z_nan()
        if whole and dlt(n, D64_ZERO):
            return z_of(D64_ZERO)
        return _scaled_quotient(sx_binom(dadd(n, a), n), z_hyp1f1(dneg(n), dadd(a, D64_ONE), z))
    # t = (1 - y) / 2 with y = z, z / 2 or 2 z - 1
    var t = Z64(dmul(D64_HALF, dsub(D64_ONE, z[0])), dmul(dneg(D64_HALF), z[1]))
    if kind == ZP_SH_JACOBI or (kind == ZP_LEGENDRE and not deq(a, D64_ZERO)) or (
            (kind == ZP_CHEBYT or kind == ZP_CHEBYU) and deq(a, D64_TWO)):
        t = Z64(dsub(D64_ONE, z[0]), dneg(z[1]))
    elif (kind == ZP_CHEBYT or kind == ZP_CHEBYU) and deq(a, D64_ONE):
        t = Z64(dmul(D64_HALF, dsub(D64_ONE, dmul(D64_HALF, z[0]))), dmul(dneg(dmul(D64_HALF, D64_HALF)), z[1]))
    if kind == ZP_LEGENDRE:
        var degree = dsub(dneg(n), D64_ONE) if whole and dlt(n, D64_ZERO) else n
        return z_hyp2f1(dneg(degree), dadd(degree, D64_ONE), D64_ONE, t)
    if kind == ZP_CHEBYT:
        var value = z_hyp2f1(dneg(dabs(n)), dabs(n), D64_HALF, t)
        return z_times(value, D64_TWO) if deq(a, D64_ONE) else value
    if kind == ZP_CHEBYU:
        var next = dadd(n, D64_ONE)
        if deq(next, D64_ZERO):
            return z_of(D64_ZERO)
        var turned = whole and dlt(next, D64_ZERO)  # U_-n = -U_n-2
        var degree = dsub(dneg(next), D64_ONE) if turned else n
        return z_times(z_hyp2f1(dneg(degree), dadd(degree, D64_TWO), dadd(D64_ONE, D64_HALF), t), next)
    if whole and dlt(n, D64_ZERO):
        return z_of(D64_ZERO)
    if kind == ZP_GEGENBAUER:
        var twice = dmul(D64_TWO, a)
        var factor = dmul(sx_poch(twice, n), sx_rgamma(dadd(n, D64_ONE)))
        return _scaled_quotient(factor, z_hyp2f1(dneg(n), dadd(n, twice), dadd(a, D64_HALF), t))
    var alpha = a
    var beta = b
    if kind == ZP_SH_JACOBI:
        alpha = dsub(a, b)
        beta = dsub(b, D64_ONE)
    var top = dadd(dadd(dadd(n, alpha), beta), D64_ONE)
    var value = _scaled_quotient(sx_binom(dadd(n, alpha), n), z_hyp2f1(dneg(n), top, dadd(alpha, D64_ONE), t))
    if kind == ZP_SH_JACOBI:
        return z_times(value, ddiv(D64_ONE, sx_binom(dsub(dadd(dmul(D64_TWO, n), a), D64_ONE), n)))
    return value
