# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FLOAT64 SPECIAL FUNCTIONS OF THE PRODUCT, ONE BODY EACH (lane w530-t1, 2026-12-20; task T1 of the expose list:
AGENTS.md "What we compute and is useful, we expose", "One body per operation").

Every function is written ONCE over core/d64_words.mojo's binary64 words, so the same statements compile into the
host loop and into a kernel on every vendor: the double unit on the host, NVIDIA and AMD, soft_f64's correctly rounded
integer arithmetic on Apple (no float64 value exists in a kernel: every constant below is the word of its float64
literal, converted at compile time). Products are `dmul` (never fused into a neighbouring add), exp / log / pow the
portable seams (`dexp`, `dlog`, `dpow`), sqrt and quotients IEEE. So the host column and every GPU write the same words.
The public functions of the `special` namespace (core/special_fn_entry.mojo, core/schema/functions/special.json) and
every algorithm that needs one of these functions call THESE bodies:

  sd_erf, sd_erfc         fdlibm's s_erf.c (the erfc of core/normal_dist_helpers_run.mojo `erfc64`, moved here
                          statement for statement; erf from the same file's erf branch)
  sd_ndtr, sd_ndtri       0.5 erfc(-x / sqrt 2); Wichura's AS 241 PPND16 (normal_dist_helpers_run's
                          `normal_cdf64` / `normal_inv_cdf64`, moved here), with SciPy's edges
  sd_gammaln              log|Gamma(x)|: core/d64_math.mojo `dlgamma` for x > 0 (the shift to 15 and Stirling's
                          series), the reflection formula below 0, +inf at the poles (SciPy's `gammaln`)
  sd_digamma              psi(x): the recurrence to x >= 10 and the asymptotic series to x^-14, the reflection
                          formula below 0; -inf at +0, NaN at the negative integers (SciPy's `psi`)
  sd_gammainc, sd_gammaincc
                          the regularized incomplete gamma P and Q: Numerical Recipes 6.2's series below a + 1 and
                          the modified Lentz continued fraction above (core/tails64.mojo `upper_gamma_q`,
                          survx/dmath.mojo `d_upper_gamma_q`), each side computing its own tail directly
  sd_betainc, sd_betaincinv
                          the regularized incomplete beta (NR 6.4 `betacf`, core/tails64.mojo `betainc`,
                          pharmadev/be_tails.mojo `be_betainc`) and its inverse (NR 3rd ed. 6.4 `invbetai`: the
                          starting value, then Halley steps)
  sd_log1p, sd_expm1      Goldberg's log(1 + x) and Kahan's exp(x) - 1 (core/tails64.mojo `log1p64` / `expm1_64`);
                          `sd_log1p_core` the formula with no edge test, for per-element callers whose argument is
                          inside the domain (lane w530-t1a)
  sd_expit, sd_logit, sd_log_expit, sd_softplus, sd_xlogy, sd_xlog1py, sd_entr, sd_rel_entr
                          SciPy's definitions, each over the bodies above (`sd_softplus_core`: softplus with no edge
                          test, for the per-element callers)
  i0                      core/d64_math.mojo `dbessel_i0` (already one body)

The float32 helpers at the end (`sd_betainc_f32`, `sd_gammainc_f32`, `sd_gammaincc_f32`) are the same bodies for a
float32 caller: the arguments widened exactly, the result rounded once to the nearest float32 and flushed. A NaN
result is the canonical quiet word on every column (`dcanon`).

WHICH ARE PUBLIC HERE (lane w530-t1a, 2026-12-20). The `special` functions of core/schema/functions/special.json are
erf, erfc, ndtr, ndtri, gammaln, digamma / psi, expit, logit, log_expit, log1p, expm1, xlogy, xlog1py, entr, rel_entr,
softplus and i0. The incomplete gamma and beta functions and the inverse beta below (`sd_gamma*`, `sd_betainc*`,
`sd_betaincinv*` and their float32 helpers) are this lane's internal bodies of its folded callers only: the public
`special.gammainc`, `gammaincc`, `betainc`, `betaincinv` are lane w530-t2's (core/tails_d64.mojo, the more accurate
body: the large-parameter prefix in log1p form, the complement inverses), and at the integration every caller below
moves to that body and these are deleted (the integrator's list is in this lane's report).

THE DOMAINS are SciPy's (scipy.special 1.16): a NaN argument gives NaN; an argument outside the domain gives NaN; the
documented limits at 0, 1 and the infinities are values, never computed.

No module state. Nothing here allocates, launches or reads Python. The loops are over the series terms of one scalar
(bounded), never over data.
"""
from std.memory import bitcast
from checks.numerics import ftz
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp,
    dlog, dpow, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dfloor, dfrom_int, dfrom_f32, dto_f32, dcanon,
)
from core.d64_math import D64_PI, dlgamma, dsinpi, dcospi, dbessel_i0

# ---- constants: the words of their float64 literals, converted at compile time (a kernel holds no Float64)
comptime _ERX = bitcast[DType.uint64](Float64(8.45062911510467529297e-01))
comptime _EFX = bitcast[DType.uint64](Float64(1.28379167095512586316e-01))
comptime _EFX8 = bitcast[DType.uint64](Float64(1.02703333676410069053e+00))
comptime _EIGHT = bitcast[DType.uint64](Float64(8.0))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _C0P5625 = bitcast[DType.uint64](Float64(0.5625))
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
# erf / erfc on |x| < 0.84375 (fdlibm pp0 .. pp4, qq1 .. qq5)
comptime _PP0 = bitcast[DType.uint64](Float64(1.28379167095512558561e-01))
comptime _PP1 = bitcast[DType.uint64](Float64(-3.25042107247001499370e-01))
comptime _PP2 = bitcast[DType.uint64](Float64(-2.84817495755985104766e-02))
comptime _PP3 = bitcast[DType.uint64](Float64(-5.77027029648944159157e-03))
comptime _PP4 = bitcast[DType.uint64](Float64(-2.37630166566501626084e-05))
comptime _QQ1 = bitcast[DType.uint64](Float64(3.97917223959155352819e-01))
comptime _QQ2 = bitcast[DType.uint64](Float64(6.50222499887672944485e-02))
comptime _QQ3 = bitcast[DType.uint64](Float64(5.08130628187576562776e-03))
comptime _QQ4 = bitcast[DType.uint64](Float64(1.32494738004321644526e-04))
comptime _QQ5 = bitcast[DType.uint64](Float64(-3.96022827877536812320e-06))
# 0.84375 <= |x| < 1.25 (pa0 .. pa6, qa1 .. qa6)
comptime _PA0 = bitcast[DType.uint64](Float64(-2.36211856075265944077e-03))
comptime _PA1 = bitcast[DType.uint64](Float64(4.14856118683748331666e-01))
comptime _PA2 = bitcast[DType.uint64](Float64(-3.72207876035701323847e-01))
comptime _PA3 = bitcast[DType.uint64](Float64(3.18346619901161753674e-01))
comptime _PA4 = bitcast[DType.uint64](Float64(-1.10894694282396677476e-01))
comptime _PA5 = bitcast[DType.uint64](Float64(3.54783043256182359371e-02))
comptime _PA6 = bitcast[DType.uint64](Float64(-2.16637559486879084300e-03))
comptime _QA1 = bitcast[DType.uint64](Float64(1.06420880400844228286e-01))
comptime _QA2 = bitcast[DType.uint64](Float64(5.40397917702171048937e-01))
comptime _QA3 = bitcast[DType.uint64](Float64(7.18286544141962662868e-02))
comptime _QA4 = bitcast[DType.uint64](Float64(1.26171219808761642112e-01))
comptime _QA5 = bitcast[DType.uint64](Float64(1.36370839120290507362e-02))
comptime _QA6 = bitcast[DType.uint64](Float64(1.19844998467991074170e-02))
# 1.25 <= |x| < 1 / 0.35 (ra0 .. ra7, sa1 .. sa8)
comptime _RA0 = bitcast[DType.uint64](Float64(-9.86494403484714822705e-03))
comptime _RA1 = bitcast[DType.uint64](Float64(-6.93858572707181764372e-01))
comptime _RA2 = bitcast[DType.uint64](Float64(-1.05586262253232909814e+01))
comptime _RA3 = bitcast[DType.uint64](Float64(-6.23753324503260060396e+01))
comptime _RA4 = bitcast[DType.uint64](Float64(-1.62396669462573470355e+02))
comptime _RA5 = bitcast[DType.uint64](Float64(-1.84605092906711035994e+02))
comptime _RA6 = bitcast[DType.uint64](Float64(-8.12874355063065934246e+01))
comptime _RA7 = bitcast[DType.uint64](Float64(-9.81432934416914548592e+00))
comptime _SA1 = bitcast[DType.uint64](Float64(1.96512716674392571292e+01))
comptime _SA2 = bitcast[DType.uint64](Float64(1.37657754143519042600e+02))
comptime _SA3 = bitcast[DType.uint64](Float64(4.34565877475229228821e+02))
comptime _SA4 = bitcast[DType.uint64](Float64(6.45387271733267880336e+02))
comptime _SA5 = bitcast[DType.uint64](Float64(4.29008140027567833386e+02))
comptime _SA6 = bitcast[DType.uint64](Float64(1.08635005541779435134e+02))
comptime _SA7 = bitcast[DType.uint64](Float64(6.57024977031928170135e+00))
comptime _SA8 = bitcast[DType.uint64](Float64(-6.04244152148580987438e-02))
# |x| >= 1 / 0.35 (rb0 .. rb6, sb1 .. sb7)
comptime _RB0 = bitcast[DType.uint64](Float64(-9.86494292470009928597e-03))
comptime _RB1 = bitcast[DType.uint64](Float64(-7.99283237680523006574e-01))
comptime _RB2 = bitcast[DType.uint64](Float64(-1.77579549177547519889e+01))
comptime _RB3 = bitcast[DType.uint64](Float64(-1.60636384855821916062e+02))
comptime _RB4 = bitcast[DType.uint64](Float64(-6.37566443368389627722e+02))
comptime _RB5 = bitcast[DType.uint64](Float64(-1.02509513161107724954e+03))
comptime _RB6 = bitcast[DType.uint64](Float64(-4.83519191608651397019e+02))
comptime _SB1 = bitcast[DType.uint64](Float64(3.03380607434824582924e+01))
comptime _SB2 = bitcast[DType.uint64](Float64(3.25792512996573918826e+02))
comptime _SB3 = bitcast[DType.uint64](Float64(1.53672958608443695994e+03))
comptime _SB4 = bitcast[DType.uint64](Float64(3.19985821950859553908e+03))
comptime _SB5 = bitcast[DType.uint64](Float64(2.55305040643316442583e+03))
comptime _SB6 = bitcast[DType.uint64](Float64(4.74528541206955367215e+02))
comptime _SB7 = bitcast[DType.uint64](Float64(-2.24409524465858183362e+01))
# AS 241 PPND16: the central region (a, b), then r <= 5 (c, d), then r > 5 (e, f)
comptime _P425 = bitcast[DType.uint64](Float64(0.425))
comptime _P180625 = bitcast[DType.uint64](Float64(0.180625))
comptime _P1_6 = bitcast[DType.uint64](Float64(1.6))
comptime _FIVE = bitcast[DType.uint64](Float64(5.0))
comptime _A0 = bitcast[DType.uint64](Float64(3.3871328727963666080e+0))
comptime _A1 = bitcast[DType.uint64](Float64(1.3314166789178437745e+2))
comptime _A2 = bitcast[DType.uint64](Float64(1.9715909503065514427e+3))
comptime _A3 = bitcast[DType.uint64](Float64(1.3731693765509461125e+4))
comptime _A4 = bitcast[DType.uint64](Float64(4.5921953931549871457e+4))
comptime _A5 = bitcast[DType.uint64](Float64(6.7265770927008700853e+4))
comptime _A6 = bitcast[DType.uint64](Float64(3.3430575583588128105e+4))
comptime _A7 = bitcast[DType.uint64](Float64(2.5090809287301226727e+3))
comptime _B1 = bitcast[DType.uint64](Float64(4.2313330701600911252e+1))
comptime _B2 = bitcast[DType.uint64](Float64(6.8718700749205790830e+2))
comptime _B3 = bitcast[DType.uint64](Float64(5.3941960214247511077e+3))
comptime _B4 = bitcast[DType.uint64](Float64(2.1213794301586595867e+4))
comptime _B5 = bitcast[DType.uint64](Float64(3.9307895800092710610e+4))
comptime _B6 = bitcast[DType.uint64](Float64(2.8729085735721942674e+4))
comptime _B7 = bitcast[DType.uint64](Float64(5.2264952788528545610e+3))
comptime _C0 = bitcast[DType.uint64](Float64(1.42343711074968357734e+0))
comptime _C1 = bitcast[DType.uint64](Float64(4.63033784615654529590e+0))
comptime _C2 = bitcast[DType.uint64](Float64(5.76949722146069140550e+0))
comptime _C3 = bitcast[DType.uint64](Float64(3.64784832476320460504e+0))
comptime _C4 = bitcast[DType.uint64](Float64(1.27045825245236838258e+0))
comptime _C5 = bitcast[DType.uint64](Float64(2.41780725177450611770e-1))
comptime _C6 = bitcast[DType.uint64](Float64(2.27238449892691845833e-2))
comptime _C7 = bitcast[DType.uint64](Float64(7.74545014278341407640e-4))
comptime _D1 = bitcast[DType.uint64](Float64(2.05319162663775882187e+0))
comptime _D2 = bitcast[DType.uint64](Float64(1.67638483018380384940e+0))
comptime _D3 = bitcast[DType.uint64](Float64(6.89767334985100004550e-1))
comptime _D4 = bitcast[DType.uint64](Float64(1.48103976427480074590e-1))
comptime _D5 = bitcast[DType.uint64](Float64(1.51986665636164571966e-2))
comptime _D6 = bitcast[DType.uint64](Float64(5.47593808499534494600e-4))
comptime _D7 = bitcast[DType.uint64](Float64(1.05075007164441684324e-9))
comptime _E0 = bitcast[DType.uint64](Float64(6.65790464350110377720e+0))
comptime _E1 = bitcast[DType.uint64](Float64(5.46378491116411436990e+0))
comptime _E2 = bitcast[DType.uint64](Float64(1.78482653991729133580e+0))
comptime _E3 = bitcast[DType.uint64](Float64(2.96560571828504891230e-1))
comptime _E4 = bitcast[DType.uint64](Float64(2.65321895265761230930e-2))
comptime _E5 = bitcast[DType.uint64](Float64(1.24266094738807843860e-3))
comptime _E6 = bitcast[DType.uint64](Float64(2.71155556874348757815e-5))
comptime _E7 = bitcast[DType.uint64](Float64(2.01033439929228813265e-7))
comptime _F1 = bitcast[DType.uint64](Float64(5.99832206555887937690e-1))
comptime _F2 = bitcast[DType.uint64](Float64(1.36929880922735805310e-1))
comptime _F3 = bitcast[DType.uint64](Float64(1.48753612908506148525e-2))
comptime _F4 = bitcast[DType.uint64](Float64(7.86869131145613259100e-4))
comptime _F5 = bitcast[DType.uint64](Float64(1.84631831751005468180e-5))
comptime _F6 = bitcast[DType.uint64](Float64(1.42151175831644588870e-7))
comptime _F7 = bitcast[DType.uint64](Float64(2.04426310338993978564e-15))
# log Gamma and psi
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _PSI_B2 = bitcast[DType.uint64](Float64(0.08333333333333333))       # 1 / 12
comptime _PSI_B4 = bitcast[DType.uint64](Float64(0.008333333333333333))      # 1 / 120
comptime _PSI_B6 = bitcast[DType.uint64](Float64(0.003968253968253968))      # 1 / 252
comptime _PSI_B8 = bitcast[DType.uint64](Float64(0.004166666666666667))      # 1 / 240
comptime _PSI_B10 = bitcast[DType.uint64](Float64(0.007575757575757576))     # 1 / 132
comptime _PSI_B12 = bitcast[DType.uint64](Float64(0.021092796092796094))     # 691 / 32760
comptime _PSI_B14 = bitcast[DType.uint64](Float64(0.08333333333333333))      # 1 / 12
# the continued fractions and series
comptime _EPS = bitcast[DType.uint64](Float64(1.0e-16))
comptime _TINY = bitcast[DType.uint64](Float64(1.0e-300))
comptime _INV_EPS = bitcast[DType.uint64](Float64(1.0e-14))
#: the series and continued-fraction term bound of P / Q (NR's needs O(sqrt(a)) terms; this covers a = 1e8)
comptime _GAMMA_TERMS = 20000
#: NR's beta continued fraction needs O(sqrt(max(a, b))) terms; this bound covers a = 1e7 (2e7 degrees of freedom)
comptime _BETA_TERMS = 20000
#: the Halley steps of the inverse incomplete beta
comptime _INV_STEPS = 12
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _FIVE_SIXTHS = bitcast[DType.uint64](Float64(5.0 / 6.0))
comptime _NEG_TWO = bitcast[DType.uint64](Float64(-2.0))
comptime _INV_C0 = bitcast[DType.uint64](Float64(2.30753))
comptime _INV_C1 = bitcast[DType.uint64](Float64(0.27061))
comptime _INV_C2 = bitcast[DType.uint64](Float64(0.99229))
comptime _INV_C3 = bitcast[DType.uint64](Float64(0.04481))
# logit's central region (xsf logit: log1p of 2 (p - 1/2) and its negative between 0.3 and 0.65)
comptime _LOGIT_LO = bitcast[DType.uint64](Float64(0.3))
comptime _LOGIT_HI = bitcast[DType.uint64](Float64(0.65))
comptime _LOG2 = bitcast[DType.uint64](Float64(0.6931471805599453))


# ---------------------------------------------------------------- small pieces


@always_inline
def _sd_hi(w: D64) -> Int:
    """The high 32 bits of the word (fdlibm's `__HI`), an integer: no arithmetic on a double."""
    return Int((w >> 32) & UInt64(0xFFFFFFFF))


@always_inline
def _sd_horner(r: D64, z: D64, c: D64) -> D64:
    """c + z r: one Horner step, the product pinned."""
    return dadd(c, dmul(z, r))


@always_inline
def _sd_is_integer(x: D64) -> Bool:
    """A finite word that is a whole number (dfloor is exact)."""
    return deq(dfloor(x), x)


@always_inline
def _sd_is_inf(x: D64) -> Bool:
    return dabs(x) == D64_INF


@always_inline
def _erf_pq_small(z: D64) -> D64:
    """y = pp(z) / qq(z) of fdlibm's |x| < 0.84375 branch."""
    var r = _PP4
    r = _sd_horner(r, z, _PP3)
    r = _sd_horner(r, z, _PP2)
    r = _sd_horner(r, z, _PP1)
    r = _sd_horner(r, z, _PP0)
    var s = _QQ5
    s = _sd_horner(s, z, _QQ4)
    s = _sd_horner(s, z, _QQ3)
    s = _sd_horner(s, z, _QQ2)
    s = _sd_horner(s, z, _QQ1)
    s = _sd_horner(s, z, D64_ONE)
    return ddiv(r, s)


@always_inline
def _erf_p_mid(s: D64) -> D64:
    var p = _PA6
    p = _sd_horner(p, s, _PA5)
    p = _sd_horner(p, s, _PA4)
    p = _sd_horner(p, s, _PA3)
    p = _sd_horner(p, s, _PA2)
    p = _sd_horner(p, s, _PA1)
    return _sd_horner(p, s, _PA0)


@always_inline
def _erf_q_mid(s: D64) -> D64:
    var q = _QA6
    q = _sd_horner(q, s, _QA5)
    q = _sd_horner(q, s, _QA4)
    q = _sd_horner(q, s, _QA3)
    q = _sd_horner(q, s, _QA2)
    q = _sd_horner(q, s, _QA1)
    return _sd_horner(q, s, D64_ONE)


@always_inline
def _erf_tail_exp(ax: D64, ix: Int, split: Int) -> D64:
    """exp(-x^2 - 0.5625) exp((z - x)(z + x) + R / S) for |x| >= 1.25 (z = x with its low word cleared): fdlibm's
    tail, R / S the (ra, sa) pair below `split`, else the (rb, sb) pair. Not divided by x."""
    var s = ddiv(D64_ONE, dmul(ax, ax))
    var r: D64
    var q: D64
    if ix < split:
        r = _RA7
        r = _sd_horner(r, s, _RA6)
        r = _sd_horner(r, s, _RA5)
        r = _sd_horner(r, s, _RA4)
        r = _sd_horner(r, s, _RA3)
        r = _sd_horner(r, s, _RA2)
        r = _sd_horner(r, s, _RA1)
        r = _sd_horner(r, s, _RA0)
        q = _SA8
        q = _sd_horner(q, s, _SA7)
        q = _sd_horner(q, s, _SA6)
        q = _sd_horner(q, s, _SA5)
        q = _sd_horner(q, s, _SA4)
        q = _sd_horner(q, s, _SA3)
        q = _sd_horner(q, s, _SA2)
        q = _sd_horner(q, s, _SA1)
        q = _sd_horner(q, s, D64_ONE)
    else:
        r = _RB6
        r = _sd_horner(r, s, _RB5)
        r = _sd_horner(r, s, _RB4)
        r = _sd_horner(r, s, _RB3)
        r = _sd_horner(r, s, _RB2)
        r = _sd_horner(r, s, _RB1)
        r = _sd_horner(r, s, _RB0)
        q = _SB7
        q = _sd_horner(q, s, _SB6)
        q = _sd_horner(q, s, _SB5)
        q = _sd_horner(q, s, _SB4)
        q = _sd_horner(q, s, _SB3)
        q = _sd_horner(q, s, _SB2)
        q = _sd_horner(q, s, _SB1)
        q = _sd_horner(q, s, D64_ONE)
    var z = ax & UInt64(0xFFFFFFFF00000000)
    return dmul(dexp(dsub(dmul(dneg(z), z), _C0P5625)), dexp(dadd(dmul(dsub(z, ax), dadd(z, ax)), ddiv(r, q))))


# ---------------------------------------------------------------- the error function and the normal distribution


@always_inline
def sd_erf(x: D64) -> D64:
    """erf(x) (fdlibm s_erf.c `erf`): +-1 at +-inf, NaN for NaN."""
    if disnan(x):
        return D64_NAN
    var hx = _sd_hi(x)
    var negative = (hx >> 31) != 0
    var ix = hx & 0x7FFFFFFF
    if ix >= 0x7FF00000:
        return dneg(D64_ONE) if negative else D64_ONE
    if ix < 0x3FEB0000:
        if ix < 0x3E300000:
            if ix < 0x00800000:
                # keeps the digits of a subnormal-scale x: 0.125 (8 x + efx8 x)
                return dmul(_EIGHTH, dadd(dmul(_EIGHT, x), dmul(_EFX8, x)))
            return dadd(x, dmul(_EFX, x))
        var y = _erf_pq_small(dmul(x, x))
        return dadd(x, dmul(x, y))
    if ix < 0x3FF40000:
        var s = dsub(dabs(x), D64_ONE)
        var pq = ddiv(_erf_p_mid(s), _erf_q_mid(s))
        if not negative:
            return dadd(_ERX, pq)
        return dsub(dneg(_ERX), pq)
    if ix >= 0x40180000:
        return dneg(D64_ONE) if negative else D64_ONE
    var ax = dabs(x)
    var t = ddiv(_erf_tail_exp(ax, ix, 0x4006DB6E), ax)
    if not negative:
        return dsub(D64_ONE, t)
    return dsub(t, D64_ONE)


@always_inline
def sd_erfc(x: D64) -> D64:
    """erfc(x) = 1 - erf(x) without the cancellation (fdlibm s_erf.c `erfc`; core/normal_dist_helpers_run.mojo
    `erfc64`, statement for statement): 0 at +inf, 2 at -inf, NaN for NaN."""
    if disnan(x):
        return D64_NAN
    var hx = _sd_hi(x)
    var negative = (hx >> 31) != 0
    var ix = hx & 0x7FFFFFFF
    if ix >= 0x7FF00000:
        return D64_TWO if negative else D64_ZERO
    if ix < 0x3FEB0000:
        if ix < 0x3C700000:
            return dsub(D64_ONE, x)
        var y = _erf_pq_small(dmul(x, x))
        if negative or ix < 0x3FD00000:
            return dsub(D64_ONE, dadd(x, dmul(x, y)))
        var r = dmul(x, y)
        r = dadd(r, dsub(x, D64_HALF))
        return dsub(D64_HALF, r)
    if ix < 0x3FF40000:
        var s = dsub(dabs(x), D64_ONE)
        var pq = ddiv(_erf_p_mid(s), _erf_q_mid(s))
        if not negative:
            return dsub(dsub(D64_ONE, _ERX), pq)
        return dadd(D64_ONE, dadd(_ERX, pq))
    if ix >= 0x403C0000:
        return D64_TWO if negative else D64_ZERO
    if negative and ix >= 0x40180000:
        return D64_TWO
    var ax = dabs(x)
    var t = ddiv(_erf_tail_exp(ax, ix, 0x4006DB6D), ax)
    return dsub(D64_TWO, t) if negative else t


@always_inline
def sd_ndtr(x: D64) -> D64:
    """The standard normal CDF, 0.5 erfc((0 - x) / sqrt 2) (normal_dist_helpers_run `normal_cdf64`): 0 at -inf,
    1 at +inf, the lower tail with its own digits."""
    return dmul(D64_HALF, sd_erfc(ddiv(dsub(D64_ZERO, x), _SQRT2)))


@always_inline
def _sd_h8(c0: D64, c1: D64, c2: D64, c3: D64, c4: D64, c5: D64, c6: D64, c7: D64, z: D64) -> D64:
    """c0 + z (c1 + z (... + z c7)), innermost first."""
    var r = c7
    r = _sd_horner(r, z, c6)
    r = _sd_horner(r, z, c5)
    r = _sd_horner(r, z, c4)
    r = _sd_horner(r, z, c3)
    r = _sd_horner(r, z, c2)
    r = _sd_horner(r, z, c1)
    return _sd_horner(r, z, c0)


@always_inline
def sd_ndtri(p: D64) -> D64:
    """The standard normal quantile (AS 241 PPND16, normal_dist_helpers_run `normal_inv_cdf64`): -inf at 0, +inf at
    1, NaN for NaN and p outside [0, 1] (SciPy's `ndtri`)."""
    if disnan(p) or dlt(p, D64_ZERO) or dgt(p, D64_ONE):
        return D64_NAN
    if deq(p, D64_ZERO):
        return D64_NEG_INF
    if deq(p, D64_ONE):
        return D64_INF
    var q = dsub(p, D64_HALF)
    if dle(dabs(q), _P425):
        var r = dsub(_P180625, dmul(q, q))
        var num = dmul(_sd_h8(_A0, _A1, _A2, _A3, _A4, _A5, _A6, _A7, r), q)
        var den = _sd_h8(D64_ONE, _B1, _B2, _B3, _B4, _B5, _B6, _B7, r)
        return dadd(D64_ZERO, ddiv(num, den))
    var r = p if dle(q, D64_ZERO) else dsub(D64_ONE, p)
    r = dsqrt(dneg(dlog(r)))
    var num: D64
    var den: D64
    if dle(r, _FIVE):
        r = dsub(r, _P1_6)
        num = _sd_h8(_C0, _C1, _C2, _C3, _C4, _C5, _C6, _C7, r)
        den = _sd_h8(D64_ONE, _D1, _D2, _D3, _D4, _D5, _D6, _D7, r)
    else:
        r = dsub(r, _FIVE)
        num = _sd_h8(_E0, _E1, _E2, _E3, _E4, _E5, _E6, _E7, r)
        den = _sd_h8(D64_ONE, _F1, _F2, _F3, _F4, _F5, _F6, _F7, r)
    var x = ddiv(num, den)
    if dlt(q, D64_ZERO):
        x = dneg(x)
    return dadd(D64_ZERO, x)


# ---------------------------------------------------------------- log Gamma and psi


@always_inline
def sd_gammaln(x: D64) -> D64:
    """log|Gamma(x)| (SciPy's `gammaln`): `dlgamma` for x > 0; below 0 the reflection
    log(pi) - log|sin(pi x)| - log Gamma(1 - x); +inf at 0, the negative integers and +-inf; NaN for NaN."""
    if disnan(x):
        return D64_NAN
    if _sd_is_inf(x):
        return D64_INF
    if dgt(x, D64_ZERO):
        return dlgamma(x)
    if _sd_is_integer(x):
        return D64_INF
    var s = dabs(dsinpi(x))
    return dsub(dsub(_LOG_PI, dlog(s)), dlgamma(dsub(D64_ONE, x)))


@always_inline
def _psi_pos(x_in: D64) -> D64:
    """psi(x) for a finite x > 0: the recurrence psi(x) = psi(x + 1) - 1/x up to x >= 10, then
    log x - 1/(2x) - sum_k B_2k / (2k x^2k) through x^-14 (the next term is below 4.5e-17 at x = 10)."""
    var x = x_in
    var acc = D64_ZERO
    while dlt(x, _TEN):  # small-loop(at most ten steps of one scalar)
        acc = dsub(acc, ddiv(D64_ONE, x))
        x = dadd(x, D64_ONE)
    var inv = ddiv(D64_ONE, x)
    var inv2 = dmul(inv, inv)
    # 1/12 x^-2 - 1/120 x^-4 + 1/252 x^-6 - 1/240 x^-8 + 1/132 x^-10 - 691/32760 x^-12 + 1/12 x^-14, Horner in x^-2
    var t = _PSI_B14
    t = dsub(_PSI_B12, dmul(inv2, t))
    t = dsub(_PSI_B10, dmul(inv2, t))
    t = dsub(_PSI_B8, dmul(inv2, t))
    t = dsub(_PSI_B6, dmul(inv2, t))
    t = dsub(_PSI_B4, dmul(inv2, t))
    t = dsub(_PSI_B2, dmul(inv2, t))
    t = dmul(inv2, t)
    var r = dsub(dsub(dlog(x), dmul(D64_HALF, inv)), t)
    return dadd(acc, r)


@always_inline
def sd_digamma(x: D64) -> D64:
    """psi(x) (SciPy's `psi` / `digamma`): -inf at +0 and +inf at -0, NaN at the negative integers, at -inf and for
    NaN, +inf at +inf; below 0 the reflection psi(1 - x) - pi cos(pi x) / sin(pi x)."""
    if disnan(x):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_INF if (x >> 63) != 0 else D64_NEG_INF
    if _sd_is_inf(x):
        return D64_NAN if dlt(x, D64_ZERO) else D64_INF
    if dgt(x, D64_ZERO):
        return _psi_pos(x)
    if _sd_is_integer(x):
        return D64_NAN
    var cot = ddiv(dcospi(x), dsinpi(x))
    return dsub(_psi_pos(dsub(D64_ONE, x)), dmul(D64_PI, cot))


# ---------------------------------------------------------------- the regularized incomplete gamma


@always_inline
def _gamma_front(a: D64, x: D64) -> D64:
    """a log x - x - log Gamma(a), a > 0, x > 0."""
    return dsub(dsub(dmul(a, dlog(x)), x), dlgamma(a))


@always_inline
def _gamma_series(a: D64, x: D64) -> D64:
    """sum_n x^n / (a (a + 1) ... (a + n)), the series of P(a, x) e^x x^-a Gamma(a) (NR 6.2 `gser`)."""
    var term = ddiv(D64_ONE, a)
    var total = term
    var ap = a
    for _ in range(_GAMMA_TERMS):  # small-loop(series terms of one scalar)
        ap = dadd(ap, D64_ONE)
        term = dmul(term, ddiv(x, ap))
        total = dadd(total, term)
        if dlt(dabs(term), dmul(dabs(total), _EPS)):
            break
    return total


@always_inline
def _gamma_fraction(a: D64, x: D64) -> D64:
    """The continued fraction of Q(a, x) e^x x^-a Gamma(a) (NR 6.2 `gcf`, modified Lentz)."""
    var b = dsub(dadd(x, D64_ONE), a)
    var c = ddiv(D64_ONE, _TINY)
    var d = ddiv(D64_ONE, b)
    var h = d
    for i in range(1, _GAMMA_TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fi = dfrom_int(i)
        var an = dneg(dmul(fi, dsub(fi, a)))
        b = dadd(b, D64_TWO)
        d = dadd(dmul(an, d), b)
        if dlt(dabs(d), _TINY):
            d = _TINY
        c = dadd(b, ddiv(an, c))
        if dlt(dabs(c), _TINY):
            c = _TINY
        d = ddiv(D64_ONE, d)
        var delta = dmul(d, c)
        h = dmul(h, delta)
        if dlt(dabs(dsub(delta, D64_ONE)), _EPS):
            break
    return h


@always_inline
def sd_gamma_q_core(a: D64, x: D64) -> D64:
    """Q(a, x) = Gamma(a, x) / Gamma(a) for a > 0, x >= 0 (core/tails64.mojo `upper_gamma_q`): 1 for x that is not
    positive; P by its series below a + 1 (then Q = 1 - P, clipped at 0), Q by its continued fraction above."""
    if not dgt(x, D64_ZERO):
        return D64_ONE
    var front = _gamma_front(a, x)
    if dlt(x, dadd(a, D64_ONE)):
        var p = dmul(_gamma_series(a, x), dexp(front))
        return dsub(D64_ONE, p) if dlt(p, D64_ONE) else D64_ZERO
    return dmul(dexp(front), _gamma_fraction(a, x))


@always_inline
def sd_gamma_p_core(a: D64, x: D64) -> D64:
    """P(a, x) = gamma(a, x) / Gamma(a) for a > 0, x >= 0: 0 for x that is not positive; P by its series below a + 1
    (clipped at 1), 1 - Q by the continued fraction above (clipped at 0): each side its own tail directly."""
    if not dgt(x, D64_ZERO):
        return D64_ZERO
    var front = _gamma_front(a, x)
    if dlt(x, dadd(a, D64_ONE)):
        var p = dmul(_gamma_series(a, x), dexp(front))
        return p if dlt(p, D64_ONE) else D64_ONE
    var q = dmul(dexp(front), _gamma_fraction(a, x))
    return dsub(D64_ONE, q) if dlt(q, D64_ONE) else D64_ZERO


@always_inline
def sd_gammainc(a: D64, x: D64) -> D64:
    """The regularized lower incomplete gamma P(a, x) (SciPy's `gammainc`): NaN for NaN, a < 0 or x < 0; at a = 0,
    1 for x > 0 and NaN at x = 0; 1 at x = +inf (NaN when a is +inf too); 0 at a = +inf."""
    if disnan(a) or disnan(x) or dlt(a, D64_ZERO) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(a, D64_ZERO):
        return D64_ONE if dgt(x, D64_ZERO) else D64_NAN
    if _sd_is_inf(x):
        return D64_NAN if _sd_is_inf(a) else D64_ONE
    if _sd_is_inf(a):
        return D64_ZERO
    return sd_gamma_p_core(a, x)


@always_inline
def sd_gammaincc(a: D64, x: D64) -> D64:
    """The regularized upper incomplete gamma Q(a, x) = 1 - P(a, x) (SciPy's `gammaincc`): NaN for NaN, a < 0 or
    x < 0; at a = 0, 0 for x > 0 and NaN at x = 0; 0 at x = +inf (NaN when a is +inf too); 1 at a = +inf."""
    if disnan(a) or disnan(x) or dlt(a, D64_ZERO) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(a, D64_ZERO):
        return D64_ZERO if dgt(x, D64_ZERO) else D64_NAN
    if _sd_is_inf(x):
        return D64_NAN if _sd_is_inf(a) else D64_ZERO
    if _sd_is_inf(a):
        return D64_ONE
    return sd_gamma_q_core(a, x)


# ---------------------------------------------------------------- the regularized incomplete beta


@always_inline
def _clamp_tiny(d: D64) -> D64:
    return _TINY if dlt(dabs(d), _TINY) else d


@always_inline
def _betacf(a: D64, b: D64, x: D64) -> D64:
    """NR 6.4 `betacf`: the continued fraction of I_x(a, b) (modified Lentz)."""
    var qab = dadd(a, b)
    var qap = dadd(a, D64_ONE)
    var qam = dsub(a, D64_ONE)
    var c = D64_ONE
    var d = _clamp_tiny(dsub(D64_ONE, ddiv(dmul(qab, x), qap)))
    d = ddiv(D64_ONE, d)
    var h = d
    for m in range(1, _BETA_TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fm = dfrom_int(m)
        var m2 = dmul(D64_TWO, fm)
        var aa = ddiv(dmul(dmul(fm, dsub(b, fm)), x), dmul(dadd(qam, m2), dadd(a, m2)))
        d = _clamp_tiny(dadd(D64_ONE, dmul(aa, d)))
        c = _clamp_tiny(dadd(D64_ONE, ddiv(aa, c)))
        d = ddiv(D64_ONE, d)
        h = dmul(h, dmul(d, c))
        aa = ddiv(dneg(dmul(dmul(dadd(a, fm), dadd(qab, fm)), x)), dmul(dadd(a, m2), dadd(qap, m2)))
        d = _clamp_tiny(dadd(D64_ONE, dmul(aa, d)))
        c = _clamp_tiny(dadd(D64_ONE, ddiv(aa, c)))
        d = ddiv(D64_ONE, d)
        var delta = dmul(d, c)
        h = dmul(h, delta)
        if dlt(dabs(dsub(delta, D64_ONE)), _EPS):
            break
    return h


@always_inline
def _beta_log_norm(a: D64, b: D64) -> D64:
    """log Gamma(a + b) - log Gamma(a) - log Gamma(b), a, b > 0."""
    return dsub(dsub(dlgamma(dadd(a, b)), dlgamma(a)), dlgamma(b))


@always_inline
def sd_betainc_core(a: D64, b: D64, x: D64, y: D64) -> D64:
    """I_x(a, b) for a, b > 0, 0 <= x <= 1, with y = 1 - x given exactly by the caller (so a tail near x = 1 keeps
    its digits): 0 for x that is not positive, 1 for y that is not positive, else the continued fraction on the side
    of the mean that converges and the symmetry I_x(a, b) = 1 - I_y(b, a) on the other (core/tails64.mojo
    `betainc`, pharmadev/be_tails.mojo `be_betainc`)."""
    if not dgt(x, D64_ZERO):
        return D64_ZERO
    if not dgt(y, D64_ZERO):
        return D64_ONE
    var bt = dexp(dadd(_beta_log_norm(a, b), dadd(dmul(a, dlog(x)), dmul(b, dlog(y)))))
    if dlt(x, ddiv(dadd(a, D64_ONE), dadd(dadd(a, b), D64_TWO))):
        return ddiv(dmul(bt, _betacf(a, b, x)), a)
    return dsub(D64_ONE, ddiv(dmul(bt, _betacf(b, a, y)), b))


@always_inline
def sd_betainc(a: D64, b: D64, x: D64) -> D64:
    """The regularized incomplete beta I_x(a, b) (SciPy's `betainc`): NaN for NaN, a < 0, b < 0, a = b = 0, an
    infinite a or b, or x outside [0, 1]; 1 for a = 0, 0 for b = 0 (the limits); 0 at x = 0 and 1 at x = 1."""
    if (disnan(a) or disnan(b) or disnan(x) or dlt(a, D64_ZERO) or dlt(b, D64_ZERO) or dlt(x, D64_ZERO)
            or dgt(x, D64_ONE) or _sd_is_inf(a) or _sd_is_inf(b)):
        return D64_NAN
    if deq(a, D64_ZERO):
        return D64_NAN if deq(b, D64_ZERO) else D64_ONE
    if deq(b, D64_ZERO):
        return D64_ZERO
    return sd_betainc_core(a, b, x, dsub(D64_ONE, x))


@always_inline
def sd_betaincinv_core(p: D64, a: D64, b: D64) -> D64:
    """x with I_x(a, b) = p for a, b > 0 (NR 3rd ed. 6.4 `invbetai`; core/tails64.mojo `_inv_betainc`,
    pharmadev/be_tails.mojo `_inv_betainc`): 0 for p that is not positive, 1 for p that is not below 1; the starting
    value, then at most `_INV_STEPS` Halley steps on `sd_betainc_core`, stopped when a step is below 1e-14 x (lane
    w530-t1: was 1e-8 x, ten steps: the public `betaincinv` keeps every digit Halley's cubic convergence gives)."""
    if not dgt(p, D64_ZERO):
        return D64_ZERO
    if not dlt(p, D64_ONE):
        return D64_ONE
    var a1 = dsub(a, D64_ONE)
    var b1 = dsub(b, D64_ONE)
    var x: D64
    if dge(a, D64_ONE) and dge(b, D64_ONE):
        var pp = p if dlt(p, D64_HALF) else dsub(D64_ONE, p)
        var t = dsqrt(dmul(_NEG_TWO, dlog(pp)))
        x = dsub(ddiv(dadd(_INV_C0, dmul(t, _INV_C1)), dadd(D64_ONE, dmul(t, dadd(_INV_C2, dmul(t, _INV_C3))))), t)
        if dlt(p, D64_HALF):
            x = dneg(x)
        var al = ddiv(dsub(dmul(x, x), _THREE), _SIX)
        var ia = ddiv(D64_ONE, dsub(dmul(D64_TWO, a), D64_ONE))
        var ib = ddiv(D64_ONE, dsub(dmul(D64_TWO, b), D64_ONE))
        var h = ddiv(D64_TWO, dadd(ia, ib))
        var w = dsub(ddiv(dmul(x, dsqrt(dadd(al, h))), h),
                     dmul(dsub(ib, ia), dsub(dadd(al, _FIVE_SIXTHS), ddiv(D64_TWO, dmul(_THREE, h)))))
        x = ddiv(a, dadd(a, dmul(b, dexp(dmul(D64_TWO, w)))))
    else:
        var lna = dlog(ddiv(a, dadd(a, b)))
        var lnb = dlog(ddiv(b, dadd(a, b)))
        var t = ddiv(dexp(dmul(a, lna)), a)
        var u = ddiv(dexp(dmul(b, lnb)), b)
        var w = dadd(t, u)
        if dlt(p, ddiv(t, w)):
            x = dpow(dmul(dmul(a, w), p), ddiv(D64_ONE, a))
        else:
            x = dsub(D64_ONE, dpow(dmul(dmul(b, w), dsub(D64_ONE, p)), ddiv(D64_ONE, b)))
    var afac = _beta_log_norm(a, b)
    for j in range(_INV_STEPS):  # small-loop(Halley steps of one scalar)
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return x
        var err = dsub(sd_betainc_core(a, b, x, dsub(D64_ONE, x)), p)
        var t = dexp(dadd(dadd(dmul(a1, dlog(x)), dmul(b1, dlog(dsub(D64_ONE, x)))), afac))
        var u = ddiv(err, t)
        var corr = dmul(u, dsub(ddiv(a1, x), ddiv(b1, dsub(D64_ONE, x))))
        var step = ddiv(u, dsub(D64_ONE, dmul(D64_HALF, corr if dlt(corr, D64_ONE) else D64_ONE)))
        x = dsub(x, step)
        if dle(x, D64_ZERO):
            x = dmul(D64_HALF, dadd(x, step))
        if dge(x, D64_ONE):
            x = dmul(D64_HALF, dadd(dadd(x, step), D64_ONE))
        if dlt(dabs(step), dmul(_INV_EPS, x)) and j > 0:
            break
    return x


@always_inline
def sd_betaincinv(a: D64, b: D64, y: D64) -> D64:
    """x with betainc(a, b, x) = y (SciPy's `betaincinv`): NaN for NaN, a < 0, b < 0, a = b = 0, an infinite a or
    b, or y outside [0, 1]; 0 at y = 0, 1 at y = 1; 0 for a = 0 and 1 for b = 0 (the degenerate limits)."""
    if (disnan(a) or disnan(b) or disnan(y) or dlt(a, D64_ZERO) or dlt(b, D64_ZERO) or dlt(y, D64_ZERO)
            or dgt(y, D64_ONE) or _sd_is_inf(a) or _sd_is_inf(b)):
        return D64_NAN
    if deq(a, D64_ZERO):
        return D64_NAN if deq(b, D64_ZERO) else D64_ZERO
    if deq(b, D64_ZERO):
        return D64_ONE
    return sd_betaincinv_core(y, a, b)


# ---------------------------------------------------------------- logarithms, exponentials and entropies


@always_inline
def sd_log1p_core(x: D64) -> D64:
    """Goldberg's log(1 + x) = log(u) x / (u - 1), u = 1 + x rounded, x itself where u == 1, with no edge tests: exact
    words for every finite x > -1 (the domain of the per-element callers: survx's log survival, softplus's
    log1p(exp(-|x|)) in [0, 1]); +inf, x <= -1 and NaN are `sd_log1p`'s, which a caller whose argument can be one
    calls instead (lane w530-t1a: so the per-element callers pay no test they did not pay before)."""
    var u = dadd(D64_ONE, x)
    if deq(u, D64_ONE):
        return x
    return dmul(dlog(u), ddiv(x, dsub(u, D64_ONE)))


@always_inline
def sd_log1p(x: D64) -> D64:
    """log(1 + x) (Goldberg: log(u) x / (u - 1), u = 1 + x rounded, x itself where u == 1; core/tails64.mojo
    `log1p64`, survx/dmath.mojo `d_log1p`): -inf at -1, NaN below -1 and for NaN, +inf at +inf. The edges, then
    `sd_log1p_core` (the one formula)."""
    if disnan(x):
        return D64_NAN
    if x == D64_INF:
        return D64_INF
    return dcanon(sd_log1p_core(x))


@always_inline
def sd_expm1(x: D64) -> D64:
    """exp(x) - 1 (Kahan: (u - 1) x / log(u), u = exp(x), x itself where u == 1; core/tails64.mojo `expm1_64`): -1 at
    -inf, +inf where exp overflows, NaN for NaN."""
    if disnan(x):
        return D64_NAN
    var u = dexp(x)
    if deq(u, D64_ONE):
        return x
    if u == D64_INF:
        return D64_INF
    var um = dsub(u, D64_ONE)
    if deq(um, dneg(D64_ONE)):
        return dneg(D64_ONE)
    return dmul(um, ddiv(x, dlog(u)))


@always_inline
def sd_expit(x: D64) -> D64:
    """The logistic sigmoid 1 / (1 + exp(-x)) (SciPy's `expit`): 0 at -inf, 1 at +inf."""
    if disnan(x):
        return D64_NAN
    return ddiv(D64_ONE, dadd(D64_ONE, dexp(dneg(x))))


@always_inline
def sd_logit(p: D64) -> D64:
    """log(p / (1 - p)) (SciPy's `logit`, xsf's form: log1p(2 (p - 1/2)) - log1p(-2 (p - 1/2)) between 0.3 and 0.65,
    where the quotient would cancel): -inf at 0, +inf at 1, NaN outside [0, 1] and for NaN."""
    if disnan(p) or dlt(p, D64_ZERO) or dgt(p, D64_ONE):
        return D64_NAN
    if dlt(p, _LOGIT_LO) or dgt(p, _LOGIT_HI):
        return dlog(ddiv(p, dsub(D64_ONE, p)))
    var s = dmul(D64_TWO, dsub(p, D64_HALF))
    return dsub(sd_log1p(s), sd_log1p(dneg(s)))


@always_inline
def sd_log_expit(x: D64) -> D64:
    """log(expit(x)) without overflow or cancellation (SciPy's `log_expit`): x - log1p(exp(x)) for x < 0, else
    -log1p(exp(-x)); -inf at -inf, 0 at +inf."""
    if disnan(x):
        return D64_NAN
    if dlt(x, D64_ZERO):
        if x == D64_NEG_INF:
            return D64_NEG_INF
        return dsub(x, sd_log1p(dexp(x)))
    return dneg(sd_log1p(dexp(dneg(x))))


@always_inline
def sd_softplus_core(x: D64) -> D64:
    """log(1 + exp(x)): x + log1p(exp(-x)) for x > 0, else log1p(exp(x)), through `sd_log1p_core` (its argument is
    exp(-|x|), in [0, 1]); no edge test: +inf gives +inf (inf + log1p(0)) and -inf gives 0 by the formula itself, a
    NaN gives a NaN of unspecified payload. The per-element callers (survx's log-logistic AFT terms and hazards, the
    xtrees Platt scaling on the host and the GPU) call this: what they paid before (lane w530-t1a: survx/dmath.mojo
    `d_softplus` and xtrees' `_log1pexp` were this formula with no test)."""
    if dgt(x, D64_ZERO):
        return dadd(x, sd_log1p_core(dexp(dneg(x))))
    return sd_log1p_core(dexp(x))


@always_inline
def sd_softplus(x: D64) -> D64:
    """log(1 + exp(x)) = logaddexp(0, x) (SciPy's `softplus`): `sd_softplus_core` with the canonical NaN for NaN;
    +inf at +inf, 0 at -inf."""
    if disnan(x):
        return D64_NAN
    return sd_softplus_core(x)


@always_inline
def sd_xlogy(x: D64, y: D64) -> D64:
    """x log(y), 0 when x = 0 and y is not NaN (SciPy's `xlogy`)."""
    if disnan(x) or disnan(y):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_ZERO
    return dcanon(dmul(x, dlog(y)))


@always_inline
def sd_xlog1py(x: D64, y: D64) -> D64:
    """x log1p(y), 0 when x = 0 and y is not NaN (SciPy's `xlog1py`)."""
    if disnan(x) or disnan(y):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_ZERO
    return dcanon(dmul(x, sd_log1p(y)))


@always_inline
def sd_entr(x: D64) -> D64:
    """-x log(x) for x > 0, 0 at 0, -inf for x < 0, NaN for NaN (SciPy's `entr`); -inf at +inf."""
    if disnan(x):
        return D64_NAN
    if dgt(x, D64_ZERO):
        return dneg(dmul(x, dlog(x)))
    if deq(x, D64_ZERO):
        return D64_ZERO
    return D64_NEG_INF


@always_inline
def sd_rel_entr(x: D64, y: D64) -> D64:
    """x log(x / y) for x > 0 and y > 0, 0 for x = 0 and y >= 0, +inf otherwise, NaN for NaN (SciPy's
    `rel_entr`)."""
    if disnan(x) or disnan(y):
        return D64_NAN
    if dgt(x, D64_ZERO) and dgt(y, D64_ZERO):
        return dcanon(dmul(x, dlog(ddiv(x, y))))
    if deq(x, D64_ZERO) and dge(y, D64_ZERO):
        return D64_ZERO
    return D64_INF


# ---------------------------------------------------------------- Bessel I0, sin(pi x), cos(pi x)


@always_inline
def sd_i0(x: D64) -> D64:
    """The modified Bessel function of order 0 (SciPy's `i0`): core/d64_math.mojo `dbessel_i0` (its power series),
    even; +inf at +-inf, NaN for NaN."""
    if disnan(x):
        return D64_NAN
    if _sd_is_inf(x):
        return D64_INF
    return dbessel_i0(dabs(x))


# TOMBSTONE-NOTE (lane w530-t1a, 2026-12-20): `sd_sinpi` / `sd_cospi`, the edge wrappers of the public `special.sinpi`
# / `special.cospi`, are deleted with those two names: no reference AGENTS.md names has them public (SciPy's `_sinpi` /
# `_cospi` are private; NumPy and PyTorch have none). core/d64_math.mojo `dsinpi` / `dcospi` stay the internal bodies
# (the signal designs, the reflections above). Code recoverable at b430bd5652.


# ---------------------------------------------------------------- float32 callers of the float64 bodies


@always_inline
def sd_round_f32(w: D64) -> Float32:
    """A float64 body's word as the float32 a float32 caller publishes: rounded once to the nearest float32, then
    flushed as the caller's own float32 arithmetic flushes (the same word on every column)."""
    return ftz(dto_f32(dcanon(w)))


@always_inline
def sd_betainc_f32(a: Float32, b: Float32, x: Float32) -> Float32:
    """I_x(a, b) of float32 arguments (x_prep/stats.mojo's F tail, pmx/words.mojo's Student tail): `sd_betainc` on
    the exactly widened arguments, rounded once."""
    return sd_round_f32(sd_betainc(dfrom_f32(a), dfrom_f32(b), dfrom_f32(x)))


@always_inline
def sd_gammainc_f32(a: Float32, x: Float32) -> Float32:
    """P(a, x) of float32 arguments (pmx/words.mojo's chi-square CDF): `sd_gammainc`, rounded once."""
    return sd_round_f32(sd_gammainc(dfrom_f32(a), dfrom_f32(x)))


@always_inline
def sd_gammaincc_f32(a: Float32, x: Float32) -> Float32:
    """Q(a, x) of float32 arguments (x_prep/stats.mojo's chi-square tail, the scorecard's Wald and likelihood-ratio
    tails): `sd_gammaincc`, rounded once."""
    return sd_round_f32(sd_gammaincc(dfrom_f32(a), dfrom_f32(x)))
