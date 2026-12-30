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
  sd_zeta, sd_zeta_riemann, sd_polygamma
                          the Hurwitz zeta zeta(x, q), the Riemann zeta zeta(x) and polygamma psi^(n)(x) = (-1)^(n+1)
                          n! zeta(n + 1, x) (SciPy's `zeta` and `polygamma`; lane w530-t19): one Euler-Maclaurin
                          body, `_zd_hurwitz_pos` (its own section below)
  (the regularized incomplete gamma and beta, their complements and inverses: core/tails_d64.mojo, the distribution
   tails' one body, lane w530-t2; it reads `dlgamma`, `sd_gammaln`, `sd_log1p_core` and `sd_ndtr` from here)
  sd_log1p, sd_expm1      Goldberg's log(1 + x) and Kahan's exp(x) - 1 (core/tails64.mojo `log1p64` / `expm1_64`);
                          `sd_log1p_core` the formula with no edge test, for per-element callers whose argument is
                          inside the domain (lane w530-t1a)
  sd_expit, sd_logit, sd_log_expit, sd_softplus, sd_xlogy, sd_xlog1py, sd_entr, sd_rel_entr
                          SciPy's definitions, each over the bodies above (`sd_softplus_core`: softplus with no edge
                          test, for the per-element callers)
  i0                      core/d64_math.mojo `dbessel_i0` (already one body)

The float32 helper at the end (`sd_round_f32`) rounds a float64 body's word once to the nearest float32 and flushes,
for a float32 caller (core/tails_d64.mojo's `d_*_f32` use it). A NaN result is the canonical quiet word on every column
(`dcanon`).

WHICH ARE PUBLIC HERE (lane w530-t1a, 2026-12-20). The `special` functions of core/schema/functions/special.json are
erf, erfc, ndtr, ndtri, gammaln, digamma / psi, expit, logit, log_expit, log1p, expm1, xlogy, xlog1py, entr, rel_entr,
softplus, i0, zeta and polygamma. The incomplete gamma and beta functions and their inverses (`special.gammainc`, `gammaincc`,
`betainc`, `betaincinv` and the distribution tails) are core/tails_d64.mojo's one body (core/schema/functions/
special_tails.json); no copy of them is kept here.

THE DOMAINS are SciPy's (scipy.special 1.16): a NaN argument gives NaN; an argument outside the domain gives NaN; the
documented limits at 0, 1 and the infinities are values, never computed.

No module state. Nothing here allocates, launches or reads Python. The loops are over the series terms of one scalar
(bounded), never over data.
"""
from std.memory import bitcast
from checks.numerics import ftz
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dfma, dsqrt, dexp,
    dlog, dpow, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmax, dmin, dfloor, dfrom_int, dto_int, dfrom_f32, dto_f32,
    dcanon,
)
from std.sys.info import is_apple_gpu
from core.d64_math import D64_PI, d_horner, dlgamma, drgamma1p_parts, dsinpi, dcospi, dbessel_i0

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
comptime _NDTR_FAR = UInt64(0xC01E800000000000)  # -7.625 (`sd_ndtr_held`)
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _PSI_B2 = bitcast[DType.uint64](Float64(0.08333333333333333))       # 1 / 12
comptime _PSI_B4 = bitcast[DType.uint64](Float64(0.008333333333333333))      # 1 / 120
comptime _PSI_B6 = bitcast[DType.uint64](Float64(0.003968253968253968))      # 1 / 252
comptime _PSI_B8 = bitcast[DType.uint64](Float64(0.004166666666666667))      # 1 / 240
comptime _PSI_B10 = bitcast[DType.uint64](Float64(0.007575757575757576))     # 1 / 132
comptime _PSI_B12 = bitcast[DType.uint64](Float64(0.021092796092796094))     # 691 / 32760
comptime _PSI_B14 = bitcast[DType.uint64](Float64(0.08333333333333333))      # 1 / 12
# the zeros of psi: the float64 beside each, and psi there (the zeros are 1.46163214496836234126 and
# -0.50408300826445540926; psi' there is 0.9677 and 8.94; the values are SciPy's xsf digamma.h constants)
comptime _PSI_ZERO = bitcast[DType.uint64](Float64(1.4616321449683623))
comptime _PSI_AT_ZERO = bitcast[DType.uint64](Float64(-9.2412655217294275e-17))
comptime _PSI_ZERO_NEG = bitcast[DType.uint64](Float64(-0.504083008264455409))
comptime _PSI_AT_ZERO_NEG = bitcast[DType.uint64](Float64(7.2897639029768949e-17))
comptime _TENTH = bitcast[DType.uint64](Float64(0.1))
comptime _3_2 = bitcast[DType.uint64](Float64(1.5))
comptime _5_2 = bitcast[DType.uint64](Float64(2.5))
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


# fdlibm's four rational functions of erf and erfc (lane w953a). The coefficients are written once, in `_erf_quotient`. Everywhere
# but in an Apple kernel a region forms its own quotient, in the branch that reads it, by the steps `_sd_horner` took one by
# one. In an Apple kernel, where the Mojo compiler's Metal path inlines every call, the eight chains stood in every copy of
# erf and erfc: there `_erf_once` forms the one quotient of the argument's region ahead of the branches, its coefficients put
# into a row and its two chains run in two loops whose lengths are the region's, and the branches read that word (`_erf_small`,
# `_erf_mid`, `_erf_far`). The same operations on the same operands: the same words.
comptime _ERF_ROW = 9  # the longest chain
comptime _ERF_WORDS = 2 * _ERF_ROW


@always_inline
def _erf_row[N: Int](s: D64, mut row: Array[UInt64, _ERF_WORDS], at: Int, c0: D64, c1: D64, c2: D64, c3: D64, c4: D64,
                     c5: D64 = D64_ZERO, c6: D64 = D64_ZERO, c7: D64 = D64_ZERO, c8: D64 = D64_ZERO) -> D64:
    """The chain of N coefficients, the leading one first, at s; in an Apple kernel they are put into `row` from `at` on and
    `_erf_quotient` takes the steps."""
    comptime if is_apple_gpu():
        row[at] = c0
        row[at + 1] = c1
        row[at + 2] = c2
        row[at + 3] = c3
        row[at + 4] = c4
        row[at + 5] = c5
        row[at + 6] = c6
        row[at + 7] = c7
        row[at + 8] = c8
        return D64_ZERO
    else:
        return d_horner[N, True](s, c0, c1, c2, c3, c4, c5, c6, c7, c8)


@always_inline
def _erf_quotient(which: Int, s: D64) -> D64:
    """The quotient of region `which` at s: 0 pp / qq of |x| < 0.84375 (s = x^2), 1 pa / qa of |x| < 1.25 (s = |x| - 1), 2 ra / sa
    and 3 rb / sb of the tail (s = 1 / x^2). `which` is a compile-time number at every call but an Apple kernel's."""
    # (`row` is written and read in an Apple kernel only: elsewhere nothing reads it and the compiler drops it)
    var row = Array[UInt64, _ERF_WORDS](fill=D64_ZERO)
    var r: D64
    var q: D64
    var terms_r: Int
    var terms_q: Int
    if which == 0:
        r = _erf_row[5](s, row, 0, _PP4, _PP3, _PP2, _PP1, _PP0)
        q = _erf_row[6](s, row, _ERF_ROW, _QQ5, _QQ4, _QQ3, _QQ2, _QQ1, D64_ONE)
        terms_r = 5
        terms_q = 6
    elif which == 1:
        r = _erf_row[7](s, row, 0, _PA6, _PA5, _PA4, _PA3, _PA2, _PA1, _PA0)
        q = _erf_row[7](s, row, _ERF_ROW, _QA6, _QA5, _QA4, _QA3, _QA2, _QA1, D64_ONE)
        terms_r = 7
        terms_q = 7
    elif which == 2:
        r = _erf_row[8](s, row, 0, _RA7, _RA6, _RA5, _RA4, _RA3, _RA2, _RA1, _RA0)
        q = _erf_row[9](s, row, _ERF_ROW, _SA8, _SA7, _SA6, _SA5, _SA4, _SA3, _SA2, _SA1, D64_ONE)
        terms_r = 8
        terms_q = 9
    else:
        r = _erf_row[7](s, row, 0, _RB6, _RB5, _RB4, _RB3, _RB2, _RB1, _RB0)
        q = _erf_row[8](s, row, _ERF_ROW, _SB7, _SB6, _SB5, _SB4, _SB3, _SB2, _SB1, D64_ONE)
        terms_r = 7
        terms_q = 8
    comptime if is_apple_gpu():
        r = row[0]
        for i in range(1, terms_r):  # small-loop(the numerator's steps of one scalar: at most seven)
            r = _sd_horner(r, s, row[i])
        q = row[_ERF_ROW]
        for i in range(1, terms_q):  # small-loop(the denominator's: at most eight)
            q = _sd_horner(q, s, row[_ERF_ROW + i])
    return ddiv(r, q)


@always_inline
def _erf_once(x: D64, ix: Int, split: Int) -> D64:
    """In an Apple kernel the quotient of the region a finite x is in, `split` between the tail's two; elsewhere 0, which nothing
    reads."""
    comptime if is_apple_gpu():
        var ax = dabs(x)
        var which = 0
        var s: D64
        if ix >= 0x3FEB0000 and ix < 0x3FF40000:
            which = 1
            s = dsub(ax, D64_ONE)
        else:
            s = dmul(ax, ax)
            if ix >= 0x3FF40000:
                which = 2 if ix < split else 3
                s = ddiv(D64_ONE, s)
        return _erf_quotient(which, s)
    else:
        return D64_ZERO


@always_inline
def _erf_small(x: D64, once: D64) -> D64:
    """y = pp(x^2) / qq(x^2) of fdlibm's |x| < 0.84375 branch, `once` the word of `_erf_once`."""
    comptime if is_apple_gpu():
        return once
    else:
        return _erf_quotient(0, dmul(x, x))


@always_inline
def _erf_mid(x: D64, once: D64) -> D64:
    """pa / qa at |x| - 1 of the branch up to 1.25."""
    comptime if is_apple_gpu():
        return once
    else:
        return _erf_quotient(1, dsub(dabs(x), D64_ONE))


@always_inline
def sd_erf_tail_ratio(ax: D64, ix: Int, split: Int) -> D64:
    """R / S of fdlibm's erfc tail for |x| >= 1.25, where erfc(x) = exp(-x^2 - 0.5625 + R / S) / x: the (ra, sa) pair
    below `split`, else the (rb, sb) pair, whose limit at +inf is the asymptote's (so erfcx uses it at every larger x:
    core/special_erf_d64.mojo)."""
    var s = ddiv(D64_ONE, dmul(ax, ax))
    comptime if is_apple_gpu():
        return _erf_quotient(2 if ix < split else 3, s)
    else:
        if ix < split:
            return _erf_quotient(2, s)
        return _erf_quotient(3, s)


@always_inline
def _erf_tail_exp(ax: D64, ix: Int, split: Int, once: D64) -> D64:
    """exp(-x^2 - 0.5625) exp((z - x)(z + x) + R / S) for |x| >= 1.25 (z = x with its low word cleared): fdlibm's
    tail (`sd_erf_tail_ratio`, or in an Apple kernel `once`, the same word). Not divided by x."""
    var ratio: D64
    comptime if is_apple_gpu():
        ratio = once
    else:
        ratio = sd_erf_tail_ratio(ax, ix, split)
    var z = ax & UInt64(0xFFFFFFFF00000000)
    return dmul(dexp(dsub(dmul(dneg(z), z), _C0P5625)), dexp(dadd(dmul(dsub(z, ax), dadd(z, ax)), ratio)))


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
    var once = _erf_once(x, ix, 0x4006DB6E)
    if ix < 0x3FEB0000:
        if ix < 0x3E300000:
            if ix < 0x00800000:
                # keeps the digits of a subnormal-scale x: 0.125 (8 x + efx8 x)
                return dmul(_EIGHTH, dadd(dmul(_EIGHT, x), dmul(_EFX8, x)))
            return dadd(x, dmul(_EFX, x))
        var y = _erf_small(x, once)
        return dadd(x, dmul(x, y))
    if ix < 0x3FF40000:
        var pq = _erf_mid(x, once)
        if not negative:
            return dadd(_ERX, pq)
        return dsub(dneg(_ERX), pq)
    if ix >= 0x40180000:
        return dneg(D64_ONE) if negative else D64_ONE
    var ax = dabs(x)
    var t = ddiv(_erf_tail_exp(ax, ix, 0x4006DB6E, once), ax)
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
    var once = _erf_once(x, ix, 0x4006DB6D)
    if ix < 0x3FEB0000:
        if ix < 0x3C700000:
            return dsub(D64_ONE, x)
        var y = _erf_small(x, once)
        if negative or ix < 0x3FD00000:
            return dsub(D64_ONE, dadd(x, dmul(x, y)))
        var r = dmul(x, y)
        r = dadd(r, dsub(x, D64_HALF))
        return dsub(D64_HALF, r)
    if ix < 0x3FF40000:
        var pq = _erf_mid(x, once)
        if not negative:
            return dsub(dsub(D64_ONE, _ERX), pq)
        return dadd(D64_ONE, dadd(_ERX, pq))
    if ix >= 0x403C0000:
        return D64_TWO if negative else D64_ZERO
    if negative and ix >= 0x40180000:
        return D64_TWO
    var ax = dabs(x)
    var t = ddiv(_erf_tail_exp(ax, ix, 0x4006DB6D, once), ax)
    return dsub(D64_TWO, t) if negative else t


@always_inline
def sd_ndtr(x: D64) -> D64:
    """The standard normal CDF, 0.5 erfc((0 - x) / sqrt 2) (normal_dist_helpers_run `normal_cdf64`): 0 at -inf,
    1 at +inf, the lower tail with its own digits."""
    return dmul(D64_HALF, sd_erfc(ddiv(dsub(D64_ZERO, x), _SQRT2)))


@always_inline
def sd_ndtr_lacks(w: D64) -> D64:
    """What the exponent of `sd_ndtr(-w)`, w > 0 finite, lacks: c^2 - w^2 / 2, c = w / sqrt 2 the rounded word its erfc is taken at,
    both squares whole. The tail times 1 plus this is Phi(-w) to erfc's own last places (the next term is its square, 1e-26). One
    body for `sd_ndtr_held` and core/tails_d64.mojo's `d_normal_beyond` and `d_normal_sf2`."""
    var c = ddiv(w, _SQRT2)
    var h = dmul(D64_HALF, w)
    var cc = dmul(c, c)
    var hw = dmul(h, w)
    return dadd(dsub(cc, hw), dsub(dfma(c, c, dneg(cc)), dfma(h, w, dneg(hw))))


@always_inline
def sd_ndtr_held(x: D64) -> D64:
    """`sd_ndtr` with a far lower tail's last places, for the public normal CDF and tail (stats.norm, special.ndtr, pearson3 at a
    skew of 0). c = -x / sqrt 2 is rounded, so `sd_ndtr` holds x^2 2^-53 of the tail: 7e-15 at -8, 1.5e-13 at -37. Below -7.625, where
    the tail is under 1.3e-14, what the exponent lacks is given back; above it, one compare. (A caller whose argument is itself a
    rounded difference or quotient takes `sd_ndtr`: the rounding of its argument moves the tail as much.)"""
    var v = sd_ndtr(x)
    if dlt(x, _NDTR_FAR):
        if dgt(v, D64_ZERO):  # (0 from -38.6 down, and at -inf, where the squares are no numbers)
            return dadd(v, dmul(v, sd_ndtr_lacks(dneg(x))))
    return v


@always_inline
def _sd_h8(c0: D64, c1: D64, c2: D64, c3: D64, c4: D64, c5: D64, c6: D64, c7: D64, z: D64) -> D64:
    """c0 + z (c1 + z (... + z c7)), innermost first."""
    return d_horner[8, True](z, c7, c6, c5, c4, c3, c2, c1, c0)


@always_inline
def sd_ndtri_central(q: D64) -> D64:
    """AS 241's central region: the normal quantile of 1/2 + q for |q| <= 0.425 (odd in q)."""
    var r = dsub(_P180625, dmul(q, q))
    var num = dmul(_sd_h8(_A0, _A1, _A2, _A3, _A4, _A5, _A6, _A7, r), q)
    var den = _sd_h8(D64_ONE, _B1, _B2, _B3, _B4, _B5, _B6, _B7, r)
    return dadd(D64_ZERO, ddiv(num, den))


@always_inline
def sd_ndtri_tail(tail: D64, negative: Bool) -> D64:
    """AS 241's tails: the quantile whose tail probability is `tail` (0 < tail < 0.075), the upper one, or the lower one
    (`negative`)."""
    var r = dsqrt(dneg(dlog(tail)))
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
    if negative:
        x = dneg(x)
    return dadd(D64_ZERO, x)


@always_inline
def sd_ndtri_is_central(q: D64) -> Bool:
    """Which of the two regions above holds the quantile of 1/2 + q."""
    return dle(dabs(q), _P425)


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
    if sd_ndtri_is_central(q):
        return sd_ndtri_central(q)
    return sd_ndtri_tail(p if dle(q, D64_ZERO) else dsub(D64_ONE, p), dlt(q, D64_ZERO))


# ---------------------------------------------------------------- log Gamma and psi


@always_inline
def sd_gammaln(x: D64) -> D64:
    """log|Gamma(x)| (SciPy's `gammaln`): `dlgamma` for x > 0; below 0 the reflection
    log(pi) - log|sin(pi x)| - log Gamma(1 - x); +inf at 0, the negative integers and +-inf; NaN for NaN."""
    if disnan(x):
        return D64_NAN
    if _sd_is_inf(x):
        return D64_INF
    comptime if is_apple_gpu():
        # (lane w953: the one site of `_sd_gammaln_arm`, its side a run-time word; the same compares in the same order)
        var positive = dgt(x, D64_ZERO)
        if not positive and _sd_is_integer(x):
            return D64_INF
        return _sd_gammaln_arm(x, not positive)
    else:
        if dgt(x, D64_ZERO):
            return _sd_gammaln_arm(x, False)
        if _sd_is_integer(x):
            return D64_INF
        return _sd_gammaln_arm(x, True)


@always_inline
def _sd_gammaln_arm(x: D64, reflect: Bool) -> D64:
    """`sd_gammaln`'s value past its edges, ONE BODY for both sides of 0 (lane w953, 2026-12-27): log Gamma of the positive
    argument, x itself or for `reflect` 1 - x, and for `reflect` the reflection log(pi) - log|sin(pi x)| less it. Called
    with `reflect` a compile-time word it is the statement each side had (`dlgamma(x)`; the reflection's three terms): the
    same operations on the same operands. In an Apple kernel, where the Mojo compiler's Metal path inlines every call, it
    is called once with a run-time `reflect`, so `dlgamma` stands once a `sd_gammaln` and not twice."""
    var lg = dlgamma(dsub(D64_ONE, x) if reflect else x)
    if not reflect:
        return lg
    var s = dabs(dsinpi(x))
    return dsub(dsub(_LOG_PI, dlog(s)), lg)


@always_inline
def sd_gammaln_diff(hi: D64, lo: D64) -> D64:
    """log|Gamma(hi)| - log|Gamma(lo)|: two values of `sd_gammaln` and their difference (lane w953: the statement
    `dsub(sd_gammaln(hi), sd_gammaln(lo))` of core/tails_d64.mojo). In an Apple kernel the two values are taken at one site,
    in a loop of two (the same two evaluations, the first one first); elsewhere the statement as it was."""
    comptime if is_apple_gpu():
        var g = Array[UInt64, 2](fill=hi)
        g[1] = lo
        for i in range(2):  # small-loop(two values)
            g[i] = sd_gammaln(g[i])
        return dsub(g[0], g[1])
    else:
        return dsub(sd_gammaln(hi), sd_gammaln(lo))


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


# ---------------------------------------------------------------- the Hurwitz and Riemann zeta functions, polygamma
# THE ONE FLOAT64 ZETA OF THE PRODUCT (lane w530-t19, 2026-12-22; task T19 of the expose list). The public
# `special.zeta(x, q=None)` and `special.polygamma(n, x)` of a float64 call compute here; polygamma of order 0 is
# `sd_digamma` above (SciPy's own definition, `where(n == 0, psi(x), ...)`), every other order is
# (-1)^(n+1) n! zeta(n + 1, x), SciPy's formula. Its float32 twin, the same algorithm in float32 arithmetic, is
# core/special_scalar.mojo `special_hurwitz_pos` (the tape's trigamma, the float32 calls): WHY TWO BODIES. A float32
# caller runs in float32 because a binary64 operation costs it soft arithmetic on the Apple GPU and the slow double
# unit of the measurement GPUs, and float32's precision needs fewer terms (the float32 digamma and log-gamma are
# separate bodies for the same reason); a float64 call needs float64's sixteen digits, which float32 terms cannot
# give. The two are the same statements with the precision's constants (W0, L, M below).
#
# THE ALGORITHM (`_zd_hurwitz_pos`, q > 0): Euler-Maclaurin summation (DLMF 25.11.5, the form of Cephes' zeta.c that
# SciPy runs), with the number of terms fixed by the arguments, never by a convergence test, and one summation order:
#   zeta(s, q) = sum_{k < K} (q + k)^-s + w^(1-s) [ 1/(s-1) + 1/(2w) + sum_{j=1..M} c_j / w^(2j) ],  w = q + K,
#   c_j = (s)_(2j-1) / A_j,  A_j = (2j)! / B_2j  (12, -720, 30240, ...: Cephes' A[]),  (s)_m the rising factorial.
# The direct terms are added in increasing k (z += 1 each step); the bracket is Horner in 1/w^2 from the last term.
# K: the shift while z < W, where
#   * 2 s <= W0 (W0 = 10 here, 6 in float32): W = W0 and the tail follows, M = 12 terms;
#   * otherwise W = 2 s, so w / s >= 2 keeps the asymptotic tail convergent to M terms, unless the terms beyond
#     W_n = q e^(L / s) are already below the last bit (L = 40 here, 20 in float32): then K stops at max(W_n, q + 1)
#     and no tail is added. K <= 2 L + 1 in this regime (the loop also stops at _ZETA_KCAP), so the cost of one
#     element is bounded for every s.
# THE TRUNCATION BOUND (worked by hand, audit w530-t19a). The tail's first omitted term is c_(M+1) / w^(2M+2) w^(1-s);
# its ratio to the tail grows with s and shrinks with w, so the worst admitted argument is the regime boundary s = 5,
# w = 10 (q >= 10, where the tail is the whole result): (5)_25 B_26 / 26! 10^-30 = 3.68e29 * 3.53e-21 * 1e-30 =
# 1.3e-21 against zeta(5, 10) = 3.04e-5, a relative 4.3e-17 < 2^-54 (half an ulp); at w = 2 s > 10 the ratio tends
# to 2 / (4 pi)^26 = 5e-29. In float32 (M = 4) the worst is s = 3, w = 6: (3)_9 B_10 / 10! 6^-12 = 1.9e-10 against
# zeta(3, 6) = 0.0164, a relative 1.2e-8 < 2^-25. Without a tail the remainder over the first term is at most
# (q / K)^s (1 + K / (s - 1)) <= e^-L (1 + (2 s + 2) / (s - 1)): e^-40 * 4 = 1.7e-17 (s > 5) and, in float32,
# e^-20 * 5 = 1.0e-8 (s > 3), both below half an ulp.
# The direct term z^-s is 1 / z^s by binary powers with pinned products when s is a whole number up to 64 (the
# polygamma orders: no exp or log), else `dpow`. 1/(s-1) and w^(1-s) use `sm1` = s - 1 given by the caller, so the
# Riemann zeta near s = 1 (1/(s-1) ~ 1e10) keeps every digit of its pole.
# THE NEGATIVE AXIS. zeta(s, q) for q < 0 is defined for a whole-number s (SciPy: NaN otherwise, +inf at q = 0, -1,
# ...): with r = q - floor(q) in (0, 1), N = -floor(q), the terms k < N are the reflected sum
#   sum_{m=1..N} (r - m)^-s = (-1)^s [ zeta(s, 1 - r) - zeta(s, 1 - q) ],
# where 1 - r is taken as (floor(q) + 1) - q, which is exact for every non-integer q (Sterbenz), and r = q - floor(q)
# is exact for q <= -1/2 (for -1/2 < q < 0 it is q + 1 rounded once, in (1/2, 1), far from the pole at 0). Computing
# 1 - r as 1 - fl(q + 1) would lose the term (-q)^-s of a tiny q (zeta(2, -1e-20) is 1e40, not +inf; audit w530-t19a).
# so zeta(s, q) = zeta(s, r) + (-1)^s [zeta(s, 1 - r) - zeta(s, 1 - q)]: three positive-argument sums of the same body,
# whatever |q| (Cephes adds the N terms one by one). The Riemann zeta below 0 is the functional equation
#   zeta(x) = 2 sin(pi x / 2) (2 pi)^(x-1) Gamma(1 - x) zeta(1 - x),
# with (2 pi)^(x-1) Gamma(1 - x) = exp(lgamma(1 - x) - (1 - x) log(2 pi)) (`dlgamma`), the exponential split in two
# above 709 so no factor overflows early, and 0 at the negative even integers.
# ACCURACY (float64, by construction): x > 1 and q > 0, a few units in the last place (the tail's remainder is below
# 1e-16 of the result); 0 < x < 1 (Riemann), about 2e-15 relative (the direct terms and the tail of opposite sign
# cancel by up to a factor 20 near 0); x < 0 (Riemann), the exponential of a log-gamma: a relative error of about
# |x log |x|| units in the last place; q < 0, the conditioning of the three-sum identity (absolute error a few units
# of the largest of the three). A result below the smallest normal float64 may come out 0 (1 / z^s overflows first).
# polygamma: n! is the product 2 * 3 * ... * n in that order (exact to 22!, whose odd part is below 2^53; above it at
# most n - 22 roundings, a relative error below (n - 22) 2^-53, 1.6e-14 at 170!; +inf above 170!, where SciPy's
# `gamma(n + 1)` overflows too: +-inf, or NaN where zeta underflows to 0, as SciPy gives).
# SciPy differs in one limit: its zeta(+inf, q) for 1 < q <= 1e8 runs Cephes' summation on 0 / 0 and returns NaN, while
# for q > 1e8 its asymptotic branch returns 0; this body returns the true limit 0 for every q > 1.

#: the threshold of the small-order regime (2 s <= W0: the shift to 10, as `_psi_pos`)
comptime _ZETA_W0 = _TEN
#: L of the large-order regime: e^-40 * 4 = 1.7e-17 is below 2^-54 (module note, THE TRUNCATION BOUND)
comptime _ZETA_L = bitcast[DType.uint64](Float64(40.0))
#: the bound of the large-order regime's loop: 2 L + W0 + 2 terms (the bound of the module note is 2 L + 1)
comptime _ZETA_KCAP = 92
#: the largest whole-number order whose direct terms are binary powers (7 squarings at most)
comptime _ZETA_PMAX = bitcast[DType.uint64](Float64(64.0))
#: A_j = (2j)! / B_2j, j = 1 .. 12 (Cephes zeta.c A[]): 12, -720, 30240, -1209600, 47900160, then rounded once
comptime _ZETA_A1 = bitcast[DType.uint64](Float64(12.0))
comptime _ZETA_A2 = bitcast[DType.uint64](Float64(-720.0))
comptime _ZETA_A3 = bitcast[DType.uint64](Float64(30240.0))
comptime _ZETA_A4 = bitcast[DType.uint64](Float64(-1209600.0))
comptime _ZETA_A5 = bitcast[DType.uint64](Float64(47900160.0))
comptime _ZETA_A6 = bitcast[DType.uint64](Float64(-1.8924375803183791606e9))
comptime _ZETA_A7 = bitcast[DType.uint64](Float64(7.47242496e10))
comptime _ZETA_A8 = bitcast[DType.uint64](Float64(-2.950130727918164224e12))
comptime _ZETA_A9 = bitcast[DType.uint64](Float64(1.1646782814350067249e14))
comptime _ZETA_A10 = bitcast[DType.uint64](Float64(-4.5979787224074726105e15))
comptime _ZETA_A11 = bitcast[DType.uint64](Float64(1.8152105401943546773e17))
comptime _ZETA_A12 = bitcast[DType.uint64](Float64(-7.1661652561756670113e18))
#: log(2 pi) = 1.83787706640934548356..., given to 32 digits so the literal rounds once to the nearest double: the
#: word 0x3FFD67F1C864BEB5 (mantissa 3773462844063412.65 * 2^-52 rounded up; worked by hand, audit w530-t19a), twice
#: core/d64_math.mojo `_HALF_LOG_2PI` (0x3FED67F1C864BEB5) exactly; written as the word, as that constant is
comptime _LOG_2PI = UInt64(0x3FFD67F1C864BEB5)  # 1.8378770664093454835606594728112
#: the exponent above which exp(L) is taken as exp(L / 2)^2 (log of the largest float64 is 709.78)
comptime _ZETA_EXP_SPLIT = bitcast[DType.uint64](Float64(709.0))
#: |x| below 2^-55: zeta(x) = -1/2 - x log(2 pi) / 2 + ... rounds to -1/2 (0.919 |x| < 2^-55, half an ulp of the values
#: just above -1/2; at 2^-54, the lane's bound, x < 0 would round to -1/2 + 2^-54: audit w530-t19a)
comptime _ZETA_TINY = bitcast[DType.uint64](Float64(2.7755575615628914e-17))
#: the largest n whose n! is finite in float64
comptime _N170 = bitcast[DType.uint64](Float64(170.0))


@always_inline
def _zd_ipow(z: D64, e: Int) -> D64:
    """z^e for a whole number e >= 1: the right-to-left binary powers, each product pinned (the float32 body's
    `_zf_ipow` is the same statements). The first set bit takes the power itself (no product by 1)."""
    var result = D64_ONE
    var have = False
    var base = z
    var k = e
    while k > 0:  # small-loop(the exponent's bits: at most 7 for e <= 64)
        if (k & 1) != 0:
            if have:
                result = dmul(result, base)
            else:
                result = base
                have = True
        k = k >> 1
        if k > 0:
            base = dmul(base, base)
    return result


@always_inline
def _zd_power(z: D64, e: D64, n: Int) -> D64:
    """z^-e for z > 0: 1 / z^n for a whole-number order n (1 .. 64), else `dpow` (n = 0). A term of the sum at (s, si); at
    (s - 1, si - 1 from si = 2 on, else 0) it is `_zd_tail`'s w^(1-s), for a kernel that holds the power at one site."""
    if n > 0:
        return ddiv(D64_ONE, _zd_ipow(z, n))
    return dpow(z, dneg(e))


@always_inline
def _zd_tail(w: D64, s: D64, sm1: D64, si: Int) -> D64:
    """The Euler-Maclaurin tail at w (module note): w^(1-s) [1/(s-1) + 1/(2w) + sum_j c_j / w^(2j)], 0 where w^(1-s)
    is 0 (so a huge order's coefficients never meet a zero power)."""
    var w1s: D64
    if si >= 2:
        w1s = ddiv(D64_ONE, _zd_ipow(w, si - 1))
    else:
        w1s = dpow(w, dneg(sm1))
    return _zd_tail_of(w1s, w, s, sm1)


@always_inline
def _zd_tail_of(w1s: D64, w: D64, s: D64, sm1: D64) -> D64:
    """`_zd_tail` from w1s = w^(1-s)."""
    if deq(w1s, D64_ZERO):
        return D64_ZERO
    var inv = ddiv(D64_ONE, w)
    var inv2 = dmul(inv, inv)
    # the rising factorials (s)_(2j-1), m = s + 2j - 1 by unit steps (exact for a whole-number s)
    var m = s
    var r1 = s
    m = dadd(m, D64_ONE)
    var r2 = dmul(r1, m)
    m = dadd(m, D64_ONE)
    r2 = dmul(r2, m)
    m = dadd(m, D64_ONE)
    var r3 = dmul(r2, m)
    m = dadd(m, D64_ONE)
    r3 = dmul(r3, m)
    m = dadd(m, D64_ONE)
    var r4 = dmul(r3, m)
    m = dadd(m, D64_ONE)
    r4 = dmul(r4, m)
    m = dadd(m, D64_ONE)
    var r5 = dmul(r4, m)
    m = dadd(m, D64_ONE)
    r5 = dmul(r5, m)
    m = dadd(m, D64_ONE)
    var r6 = dmul(r5, m)
    m = dadd(m, D64_ONE)
    r6 = dmul(r6, m)
    m = dadd(m, D64_ONE)
    var r7 = dmul(r6, m)
    m = dadd(m, D64_ONE)
    r7 = dmul(r7, m)
    m = dadd(m, D64_ONE)
    var r8 = dmul(r7, m)
    m = dadd(m, D64_ONE)
    r8 = dmul(r8, m)
    m = dadd(m, D64_ONE)
    var r9 = dmul(r8, m)
    m = dadd(m, D64_ONE)
    r9 = dmul(r9, m)
    m = dadd(m, D64_ONE)
    var r10 = dmul(r9, m)
    m = dadd(m, D64_ONE)
    r10 = dmul(r10, m)
    m = dadd(m, D64_ONE)
    var r11 = dmul(r10, m)
    m = dadd(m, D64_ONE)
    r11 = dmul(r11, m)
    m = dadd(m, D64_ONE)
    var r12 = dmul(r11, m)
    m = dadd(m, D64_ONE)
    r12 = dmul(r12, m)
    # sum_j c_j / w^(2j-2), Horner from j = 12
    var t = ddiv(r12, _ZETA_A12)
    t = dadd(ddiv(r11, _ZETA_A11), dmul(inv2, t))
    t = dadd(ddiv(r10, _ZETA_A10), dmul(inv2, t))
    t = dadd(ddiv(r9, _ZETA_A9), dmul(inv2, t))
    t = dadd(ddiv(r8, _ZETA_A8), dmul(inv2, t))
    t = dadd(ddiv(r7, _ZETA_A7), dmul(inv2, t))
    t = dadd(ddiv(r6, _ZETA_A6), dmul(inv2, t))
    t = dadd(ddiv(r5, _ZETA_A5), dmul(inv2, t))
    t = dadd(ddiv(r4, _ZETA_A4), dmul(inv2, t))
    t = dadd(ddiv(r3, _ZETA_A3), dmul(inv2, t))
    t = dadd(ddiv(r2, _ZETA_A2), dmul(inv2, t))
    t = dadd(ddiv(r1, _ZETA_A1), dmul(inv2, t))
    # w^(1-s) (1/(s-1) + inv (1/2 + inv t))
    t = dmul(inv, t)
    t = dadd(D64_HALF, t)
    t = dmul(inv, t)
    t = dadd(ddiv(D64_ONE, sm1), t)
    return dmul(w1s, t)


@always_inline
def _zd_hurwitz_pos(s: D64, sm1: D64, q: D64) -> D64:
    """zeta(s, q) for q > 0 (finite or +inf) and s > 0, s != 1, sm1 = s - 1 given exactly by the caller: THE ONE
    float64 Euler-Maclaurin body (module note: the shift rule, the tail, the bounds)."""
    comptime if is_apple_gpu():
        return _zd_hurwitz_form[True](s, sm1, q)
    else:
        return _zd_hurwitz_form[False](s, sm1, q)


@always_inline
def _zd_hurwitz_form[ONE_SITE: Bool](s: D64, sm1: D64, q: D64) -> D64:
    """`_zd_hurwitz_pos`' body, `_zd_shifted`, called as an Apple kernel calls it (ONE_SITE: once, the shift rule a run-time word)
    or as every other column does (once a rule with the word written out, so each call folds to its rule's statements). The
    two are the same words: checks/native_tests/one_site_forms.mojo runs both on the host and compares them."""
    var si = 0
    if dle(s, _ZETA_PMAX) and _sd_is_integer(s) and deq(sm1, dsub(s, D64_ONE)):
        si = dto_int(s)
    var small = dle(dmul(D64_TWO, s), _ZETA_W0)
    comptime if ONE_SITE:
        return _zd_shifted[True](s, sm1, q, si, small)
    else:
        if small:
            return _zd_shifted[False](s, sm1, q, si, True)
        return _zd_shifted[False](s, sm1, q, si, False)


@always_inline
def _zd_shifted[ONE_SITE: Bool](s: D64, sm1: D64, q: D64, si: Int, small: Bool) -> D64:
    """The Euler-Maclaurin sum from q under its shift rule (module note; `small`: 2 s <= 10, the shift to 10; else to 2 s, or to
    the point where the terms are below the last place and no tail is added). ONE TEXT OF THE RULE (lane w961; lane w953 had
    written it a second time for the Apple kernel). `small` is a compile-time word everywhere but in an Apple kernel.
    TWO TEXTS OF THE LOOP REMAIN, three statements each, and this is why: a term is `_zd_power` at (s, si) and the tail's
    w^(1-s) is `_zd_power` at (s - 1, si - 1). In an Apple kernel, where the Mojo compiler's Metal path inlines every call
    (core/tails_d64.mojo's note at its imports), the two are ONE site, the tail's power the loop's last turn with the
    operands chosen a turn (the statements named the power four times and the tail's sum twice: some 590,000 instructions
    a zeta, and a law of zeta at two places was a kernel of 1.3 million); on the other columns that choice would be a
    select a term which they do not have, so there the power stands at two sites, as it did. The same terms in the same
    order on the same operands: the same bits."""
    var acc = D64_ZERO
    var z = q
    var tail = True
    var bound = _ZETA_W0
    if not small:
        var w2 = dmul(D64_TWO, s)
        var wn = dmul(q, dexp(ddiv(_ZETA_L, s)))
        bound = w2
        if dlt(wn, w2):
            tail = False
            bound = dmax(wn, dadd(q, D64_ONE))
    var k = 0
    comptime if ONE_SITE:
        for _ in range(_ZETA_KCAP + 16):  # small-loop(the rule's terms, then the tail's power: every path answers inside)
            var more = dlt(z, bound) and (small or k < _ZETA_KCAP)
            if not more and not tail:
                break
            var power = _zd_power(z, s if more else sm1, si if more else (si - 1 if si >= 2 else 0))
            if not more:
                return dadd(acc, _zd_tail_of(power, z, s, sm1))
            acc = dadd(acc, power)
            z = dadd(z, D64_ONE)
            k += 1
        return acc
    else:
        # (the shift to 10: at most ten terms; the other rule: at most 2 L + 1, counted, module note)
        while dlt(z, bound) and (small or k < _ZETA_KCAP):  # small-loop(the rule's terms of one scalar)
            acc = dadd(acc, _zd_power(z, s, si))
            z = dadd(z, D64_ONE)
            k += 1
        if not tail:
            return acc
        return dadd(acc, _zd_tail(z, s, sm1, si))


@always_inline
def _zd_sum(s: D64, sm1: D64, q: D64) -> D64:
    """zeta(s, q) for q > 0, or for a non-integer q < 0 with a whole-number s >= 2 (module note: the three sums of the
    reflected identity). The body is inlined ONCE: one, or three, passes of one loop (a kernel holds one copy)."""
    var negative = dlt(q, D64_ZERO)
    var qa = q
    var qb = q
    var qc = q
    var r = D64_ZERO
    var count = 1
    if negative:
        var fl = dfloor(q)
        r = dsub(q, fl)
        qa = r
        # 1 - r as (floor(q) + 1) - q: exact (module note), where 1 - fl(q + 1) loses a tiny q
        qb = dsub(dadd(fl, D64_ONE), q)
        qc = dsub(D64_ONE, q)
        count = 3
    var a = D64_ZERO
    var b = D64_ZERO
    var c = D64_ZERO
    for i in range(count):  # small-loop(one sum, or the reflected identity's three)
        var qi = qa if i == 0 else (qb if i == 1 else qc)
        var v = _zd_hurwitz_pos(s, sm1, qi)
        if i == 0:
            a = v
        elif i == 1:
            b = v
        else:
            c = v
    if not negative:
        return a
    if _sd_is_integer(dmul(D64_HALF, s)):
        return dsub(dadd(a, b), c)
    # odd s: the pair r^-s and (1 - r)^-s cancel; both overflowing, the smaller base wins (equal: they cancel). The
    # bases compared are the two the sums started from (qa = r, qb = 1 - r exact).
    if _sd_is_inf(a) and _sd_is_inf(b):
        if deq(r, qb):
            return c
        return D64_INF if dlt(r, qb) else D64_NEG_INF
    return dadd(dsub(a, b), c)


@always_inline
def sd_zeta(x: D64, q: D64) -> D64:
    """The Hurwitz zeta function zeta(x, q) = sum_k (k + q)^-x (SciPy's `zeta(x, q)`, Cephes' domain): +inf at x = 1,
    NaN for x < 1; for q <= 0, +inf at q = 0, -1, -2, ... and -inf, NaN for a non-integer x, else the reflected
    identity; x = +inf gives 0 for q > 1, 1 at q = 1, +inf below; NaN for NaN."""
    if disnan(x) or disnan(q):
        return D64_NAN
    if deq(x, D64_ONE):
        return D64_INF
    if dlt(x, D64_ONE):
        return D64_NAN
    if dle(q, D64_ZERO) and (_sd_is_inf(q) or _sd_is_integer(q)):
        return D64_INF
    if x == D64_INF:
        if dgt(q, D64_ONE):
            return D64_ZERO
        if deq(q, D64_ONE):
            return D64_ONE
        return D64_INF
    if dlt(q, D64_ZERO) and not _sd_is_integer(x):
        return D64_NAN
    return dcanon(_zd_sum(x, dsub(x, D64_ONE), q))


@always_inline
def sd_zeta_riemann(x: D64) -> D64:
    """The Riemann zeta function zeta(x) (SciPy's `zeta(x)`, q absent): +inf at 1, -1/2 at 0, 1 at +inf, 0 at the
    negative even integers, NaN at -inf and for NaN; x < 0 the functional equation (module note). One body call."""
    if disnan(x) or x == D64_NEG_INF:
        return D64_NAN
    if x == D64_INF:
        return D64_ONE
    if deq(x, D64_ONE):
        return D64_INF
    if dlt(dabs(x), _ZETA_TINY):
        return dneg(D64_HALF)
    var h = dmul(D64_HALF, x)
    var negative = dlt(x, D64_ZERO)
    if negative and _sd_is_integer(h):
        return D64_ZERO
    # the body's order: x itself, or 1 - x for the functional equation (sm1 = -x exactly)
    var s = x
    var sm1 = dsub(x, D64_ONE)
    if negative:
        s = dsub(D64_ONE, x)
        sm1 = dneg(x)
    var z = _zd_hurwitz_pos(s, sm1, D64_ONE)
    if not negative:
        return dcanon(z)
    var lg = dsub(dlgamma(s), dmul(s, _LOG_2PI))
    var f = dmul(dmul(D64_TWO, dsinpi(h)), z)
    if dgt(lg, _ZETA_EXP_SPLIT):
        var e = dexp(dmul(D64_HALF, lg))
        return dcanon(dmul(dmul(f, e), e))
    return dcanon(dmul(f, dexp(lg)))


@always_inline
def sd_polygamma(n: D64, x: D64) -> D64:
    """psi^(n)(x), the n-th derivative of the digamma function (SciPy's `polygamma(n, x)`): `sd_digamma_pub` at n = 0,
    (-1)^(n+1) n! zeta(n + 1, x) for a whole number n >= 1 (module note: n! in order, +inf above 170); NaN for a
    negative or non-integer n and for NaN; n = +inf gives +inf zeta(+inf, x), SciPy's (-1)^inf = 1."""
    if disnan(n) or disnan(x):
        return D64_NAN
    if deq(n, D64_ZERO):
        return sd_digamma_pub(x)
    if dlt(n, D64_ZERO) or not _sd_is_integer(n):
        return D64_NAN
    var z = sd_zeta(dadd(n, D64_ONE), x)
    var fact = D64_INF
    if dle(n, _N170):
        fact = D64_ONE
        for i in range(2, dto_int(n) + 1):  # small-loop(n! in order: at most 169 products of one scalar)
            fact = dmul(fact, dfrom_int(i))
    var r = dmul(fact, z)
    if not _sd_is_inf(n) and _sd_is_integer(dmul(D64_HALF, n)):
        r = dneg(r)
    return dcanon(r)


# ---------------------------------------------------------------- log Gamma and psi beside their zeros (lane w744a)
# The public gammaln, loggamma, digamma and psi. `sd_gammaln` and `sd_digamma` above are right to about 1e-15 ABSOLUTE,
# which is what the families that add their values need; at Gamma's 1 at x = 1 and 2, and at psi's zeros, the value itself
# is small and SciPy's keeps its digits: so do these.


@always_inline
def sd_lgamma1p(mu: D64) -> D64:
    """log Gamma(1 + mu), |mu| <= 1/2, with its digits down to mu = 0: minus log1p of 1 / Gamma(1 + mu) - 1."""
    var parts = drgamma1p_parts(dmul(mu, mu))
    return dsub(D64_ZERO, sd_log1p_core(dmul(mu, dadd(parts[1], dmul(mu, parts[0])))))


@always_inline
def sd_gammaln_pub(x: D64) -> D64:
    """log|Gamma(x)| (SciPy's `gammaln`): `sd_lgamma1p` between 1/2 and 5/2 (from 3/2 on with log(x - 1) added),
    `sd_gammaln` elsewhere and at every edge."""
    if dge(x, D64_HALF) and dle(x, _5_2):
        # (one site of `sd_lgamma1p`: an Apple kernel holds a function once for every site of it)
        var low = dle(x, _3_2)
        var mu = dsub(x, D64_ONE if low else D64_TWO)
        var own = sd_lgamma1p(mu)
        return own if low else dadd(sd_log1p_core(mu), own)
    return sd_gammaln(x)


def sd_digamma_pub(x: D64) -> D64:
    """psi(x) (SciPy's `psi`): within 1/10 of its zeros 1.4616 and -0.5041 the Taylor series there, psi(r) +
    sum_{n >= 1} (-1)^(n+1) zeta(n + 1, r) (x - r)^n, r the float64 beside the zero; `sd_digamma` elsewhere."""
    var positive = dgt(x, D64_ZERO)
    var root = _PSI_ZERO if positive else _PSI_ZERO_NEG
    var h = dsub(x, root)
    if not dlt(dabs(h), _TENTH):
        return sd_digamma(x)
    var total = _PSI_AT_ZERO if positive else _PSI_AT_ZERO_NEG
    var power = h
    for n in range(2, 42):  # small-loop(the series' terms of one scalar: under thirty)
        var term = dmul(power, sd_zeta(dfrom_int(n), root))
        total = dadd(total, term)
        if dle(dabs(term), dmul(dabs(total), _EPS)):
            break
        power = dneg(dmul(power, h))
    return total


# ---------------------------------------------------------------- the regularized incomplete gamma and beta
# Lane w530-t2 (2026-12-20): P, Q, I_x and its inverse (this file's `sd_gammainc`, `sd_gammaincc`, `sd_betainc`,
# `sd_betaincinv` and their cores) are the distribution tails' ONE body, core/tails_d64.mojo (`d_gammainc`,
# `d_gammaincc`, `d_betainc_pub`, `d_betaincinv`, with the complements, the other inverses and the Stirling-form
# prefixes for large shapes), which the public `special` rows and every family call; that file reads this one's
# log-gamma, log1p and normal CDF. The copies here are deleted, so the two never drift.


# ---------------------------------------------------------------- logarithms, exponentials and entropies


@always_inline
def sd_log_choose(n: D64, k: D64) -> D64:
    """log C(n, k) from three log-gammas, -inf where k is a whole number above n (lane w886: the noncentral hypergeometric laws
    and the multivariate ones held one each, the same statement)."""
    return dsub(sd_gammaln(dadd(n, D64_ONE)), dadd(sd_gammaln(dadd(k, D64_ONE)), sd_gammaln(dadd(dsub(n, k), D64_ONE))))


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
def sd_expm1_core(x: D64) -> D64:
    """Kahan's exp(x) - 1 = (u - 1) x / log(u), u = exp(x), x itself where u == 1, with no edge test: the words of `sd_expm1` for
    every finite x whose exponential is finite, and -1 at -inf. For the per-element callers (lane w886a: the p-value
    adjustments and the periodogram's levels paid no test before and pay none now)."""
    var u = dexp(x)
    if deq(u, D64_ONE):
        return x
    return _expm1_of(u, x)


@always_inline
def _expm1_of(u: D64, x: D64) -> D64:
    """Kahan's quotient from u = exp(x), which is not 1."""
    var um = dsub(u, D64_ONE)
    if deq(um, dneg(D64_ONE)):
        return dneg(D64_ONE)
    return dmul(um, ddiv(x, dlog(u)))


@always_inline
def sd_expm1(x: D64) -> D64:
    """exp(x) - 1 (Kahan: (u - 1) x / log(u), u = exp(x), x itself where u == 1; core/tails64.mojo `expm1_64`): -1 at
    -inf, +inf where exp overflows, NaN for NaN. The edges, then `sd_expm1_core`'s formula."""
    if disnan(x):
        return D64_NAN
    var u = dexp(x)
    if deq(u, D64_ONE):
        return x
    if u == D64_INF:
        return D64_INF
    return _expm1_of(u, x)


@always_inline
def sd_log1mexp(t: D64) -> D64:
    """log(1 - e^-t) for t >= 0: log(-expm1(-t)) up to log 2, log1p(-e^-t) above, so that neither end loses its digits; -inf at
    0 and below, NaN for NaN. The one body (lane w886; it was core/contin_d64.mojo's, and eight callers wrote its first half
    for every t, which is 0 where the value is -e^-t beyond t = 37). Two compares and one exponential; one logarithm above
    log 2, two up to it. The inner bodies are the ones without edge tests: their arguments are in [-log 2, 0) and (-1/2, 0]."""
    if not dgt(t, D64_ZERO):
        return D64_NAN if disnan(t) else D64_NEG_INF
    if dle(t, _LOG2):
        return dlog(dneg(sd_expm1_core(dneg(t))))
    return sd_log1p_core(dneg(dexp(dneg(t))))


@always_inline
def sd_logaddexp(a: D64, b: D64) -> D64:
    """log(e^a + e^b), the larger plus log1p(e^(smaller - larger)): -inf is the identity, +inf wins, NaN for a NaN. The float64
    form of core/lse_line.mojo's `lse_pair` with its edges; the one body (lane w886; three stood in the distributions and the
    quadrature of logarithms)."""
    if disnan(a) or disnan(b):
        return D64_NAN
    var high = dmax(a, b)
    var low = dmin(a, b)
    if low == D64_NEG_INF or high == D64_INF:
        return high
    return dadd(high, sd_log1p_core(dexp(dsub(low, high))))  # (its argument is in [0, 1]: no edge test)


@always_inline
def sd_expit_core(x: D64) -> D64:
    """1 / (1 + exp(-x)) with no edge test, for the per-element callers (lane w886a: the GLM's host probabilities and the
    log-logistic AFT terms, which paid no NaN test before): a NaN gives a NaN of unspecified payload."""
    return ddiv(D64_ONE, dadd(D64_ONE, dexp(dneg(x))))


@always_inline
def sd_expit(x: D64) -> D64:
    """The logistic sigmoid 1 / (1 + exp(-x)) (SciPy's `expit`): 0 at -inf, 1 at +inf."""
    if disnan(x):
        return D64_NAN
    return sd_expit_core(x)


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


