# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS, ONE ELEMENT (lane w530-t2, 2026-12-20; task T2 of the expose list): the operation codes
of the table `mojolearn.special.tails.v1`, the formula of each (`tails_eval[OP]` and `_dist_eval[DIST, METHOD]`, a
compile-time choice), and the element steps (`tails_element[OP]`, `dist_method_element[DIST, METHOD]`) that the host loop
(core/special_tails_host.mojo) and the device kernel (core/special_tails_device.mojo) both call, so the two columns run
the same operations on the same words. The math is core/tails_d64.mojo's, the one body.

THE OPERATIONS.
   0 .. 17  scipy.special: betainc, betaincc, betaincinv, betainccinv, gammainc, gammaincc, gammaincinv,
            gammainccinv, stdtr, stdtrit, chdtr, chdtrc, chdtri, fdtr, fdtrc, fdtri, gdtr, gdtrc; operands in
            SciPy's order in slots 0, 1, 2
  32 + 8 d + m  scipy.stats.<d>.<m>: d 0 norm, 1 t, 2 chi2, 3 f, 4 beta, 5 gamma; m 0 cdf, 1 sf, 2 ppf, 3 isf, 4 pdf,
            5 logpdf; operands x (or q) in slot 0, the shape parameters in slots 1, 2, loc in slot 3, scale in slot 4;
            (lane w731) the discrete ones, d 6 binom, 7 bernoulli, 8 poisson, 9 geom, 10 nbinom, 11 hypergeom,
            12 randint, m 0 cdf, 1 sf, 2 ppf, 4 pmf, 5 logpmf (core/discrete_d64.mojo, its codes DISC_* the same
            numbers); slot 4 is hypergeom's third shape parameter N;
            (lanes w745, w803) the further continuous ones, d 13 .. 104 (13 + core/contin_laws.mojo's row: expon,
            lognorm, .., johnsonsb, alpha, .., wrapcauchy), m as the first six's; slot 5 is the third shape parameter of
            ncf, genexpon and truncweibull_min;
            (lane w803) the further discrete ones, d 105 .. 115 (105 + core/discrete_d64.mojo's row less DISC_FIRST: betabinom ..)
            (lane w808) d 116 .. 126 the continuous irwinhall, ksone, kstwo, landau, norminvgauss, geninvgauss, genhyperbolic,
            gausshyper, dpareto_lognorm, studentized_range, levy_stable (core/contin_laws.mojo's rows from LAW_INTEGRAL_FIRST;
            slot 5 is levy_stable's parameterization too); d 127 .. 129 the discrete poisson_binom, nchypergeom_fisher,
            nchypergeom_wallenius (core/discrete_further_d64.mojo). A fourth shape parameter (gausshyper's z,
            dpareto_lognorm's b, the last two's odds) and poisson_binom's list of probabilities stand after the plan's words

THE METHOD FAMILIES (audit w745a, 2026-12-23). A distribution's eight methods are three loops and three kernels, not eight:
the tail (cdf, sf, logcdf, logsf), the quantile (ppf, isf, and core/stats_dist_entry.mojo's median, support, interval and
rvs, which are quantiles of another q) and the density (pdf, logpdf). The distribution is the kernel's compile-time row;
the method is one word of the call, compared once per thread (once per host task) outside the element loop
(`family_method`), so each element runs the one compile-time formula it ran before.

  The continuous stats functions follow scipy.stats.rv_continuous: x' = (x - loc) / scale; NaN for a NaN argument, a scale that
  is not positive or a shape outside its domain; cdf / sf of x' outside the support 0 / 1 (1 / 0); ppf and isf of q
  outside [0, 1] NaN, at 0 and 1 the ends of the support moved by loc and scale; pdf = exp(logpdf), logpdf less
  log(scale).

THE PLAN (TAILS_PLAN_WORDS 64-bit words, made once per call by core/special_tails_entry.mojo): 0 the element count n,
1 the result's rank, 2 .. 9 its extents, 10 the result is float32 (1) or float64 (0), then per operand k (0 .. 6; 6 is
the upper bound of the summary table's expect) at 11 + 12 k: its mode (0 absent: its default word, 1 one element, 2 the
result's shape in row-major order, 3 broadcast: element strides per result axis), its dtype (1 float64, 2 float32), its
default word (a binary64 word), its element count, then eight strides (0 on a broadcast axis); then the summary table's own
words: 95 and 96 the quantile's c0 and c1 (q = c0 + c1 v, v operand 0), 97 expect's conditional, 98 rvs' seed. The element
step reads each operand at its offset (an integer unravel of the element index for mode 3 only), widens a float32 exactly,
evaluates, canonicalizes a NaN (`dcanon`: one NaN word on every column) and writes the binary64 word or its float32
rounding (round to nearest even, integer narrowing: the same word on every column).

No state, no allocation, no launch: a body that inlines into the host loop and every kernel.
"""
from std.memory import bitcast
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul
from core.d64_words import ddiv, dexp, dlog
from core.d64_words import disnan, dlt, dgt, deq, dneg, dcanon, dfloor, dfrom_int
from core.cast_in import f64_to_f32_bits, f32_to_f64_bits
from core.philox import philox4x32_10
from core.tails_d64 import (
    d_betainc_pub, d_betaincc_pub, d_betaincinv, d_betainccinv, d_gammainc, d_gammaincc, d_gammaincinv,
    d_gammainccinv, d_stdtr, d_stdtrit, d_chdtr, d_chdtrc, d_chdtri, d_fdtr, d_fdtrc, d_fdtri, d_fdtri_c, d_gdtr,
    d_gdtrc, d_log_ndtr, d_norm_logpdf, d_t_logpdf, d_chi2_logpdf, d_f_logpdf, d_beta_logpdf,
    d_gamma_logpdf,
)
# lane w953 round 3: the laws' one-site arms (`_std_tail_ask`) and the three asks of the incomplete beta's site
from std.sys.info import is_apple_gpu
from core.tails_d64 import (
    D_BETA_FAR, D_BETA_FRONT, D_BETA_VALUE, d_beta_law_ask, d_f_ask, d_gamma_side, d_log_gamma_tail_of, d_student_ask,
    d_student_side_ask,
)
from core.special_d64 import sd_ndtr, sd_ndtri  # lane w530-t1's normal CDF and quantile (stats.norm)
from core.special_d64 import sd_log1p  # audit w656a: the special functions' one log1p (logcdf / logsf)
from core.discrete_d64 import (  # lane w731: the discrete distributions' one body
    disc_eval, DISC_COUNT, DISC_FIRST, DISC_BINOM, DISC_BERNOULLI, DISC_POISSON, DISC_GEOM, DISC_NBINOM, DISC_HYPERGEOM,
    DISC_RANDINT,
)
from core.contin_d64 import CONT_VONMISES
from core.contin_laws import (  # lanes w745, w803: the further continuous distributions by their row number
    LAW_COUNT, LAW_INTEGRAL_FIRST, LAW_LEVY_STABLE, LAW_STUDENTIZED_RANGE, law_fourth, law_ok, law_lower, law_upper, law_tail,
    law_log_tail, law_logpdf, law_quantile, law_third, range_log_tail, range_logpdf, range_quantile, range_tail,
)
from core.contin_laws_integral import LineTeam
from core.discrete_further_d64 import nch_eval, pbinom_eval  # lane w808

comptime ST_BETAINC = 0
comptime ST_BETAINCC = 1
comptime ST_BETAINCINV = 2
comptime ST_BETAINCCINV = 3
comptime ST_GAMMAINC = 4
comptime ST_GAMMAINCC = 5
comptime ST_GAMMAINCINV = 6
comptime ST_GAMMAINCCINV = 7
comptime ST_STDTR = 8
comptime ST_STDTRIT = 9
comptime ST_CHDTR = 10
comptime ST_CHDTRC = 11
comptime ST_CHDTRI = 12
comptime ST_FDTR = 13
comptime ST_FDTRC = 14
comptime ST_FDTRI = 15
comptime ST_GDTR = 16
comptime ST_GDTRC = 17
#: the special functions are codes 0 .. ST_SPECIAL_COUNT - 1 (log_ndtr, once 18, is the elementwise table's since lane w792: it takes
#: a complex argument there)
comptime ST_SPECIAL_COUNT = 18
#: the distribution functions are ST_DIST_BASE + 8 d + m
comptime ST_DIST_BASE = 32
comptime ST_NORM = 0
comptime ST_T = 1
comptime ST_CHI2 = 2
comptime ST_F = 3
comptime ST_BETA = 4
comptime ST_GAMMA = 5
#: the first continuous distributions are codes 0 .. ST_CONTINUOUS - 1 (the further ones ST_MORE ..)
comptime ST_CONTINUOUS = 6
#: lane w731: the discrete distributions, ST_CONTINUOUS + core/discrete_d64.mojo's row (their body)
comptime ST_BINOM = ST_CONTINUOUS + DISC_BINOM
comptime ST_BERNOULLI = ST_CONTINUOUS + DISC_BERNOULLI
comptime ST_POISSON = ST_CONTINUOUS + DISC_POISSON
comptime ST_GEOM = ST_CONTINUOUS + DISC_GEOM
comptime ST_NBINOM = ST_CONTINUOUS + DISC_NBINOM
comptime ST_HYPERGEOM = ST_CONTINUOUS + DISC_HYPERGEOM
comptime ST_RANDINT = ST_CONTINUOUS + DISC_RANDINT
#: lanes w745, w803: the further continuous distributions, ST_MORE + core/contin_laws.mojo's row (its rows below CONT_COUNT are
#: core/contin_d64.mojo's)
comptime ST_MORE = ST_CONTINUOUS + DISC_FIRST
#: lane w803: the further discrete distributions, ST_DISC_MORE + core/discrete_d64.mojo's row less DISC_FIRST
comptime ST_DISC_MORE = ST_MORE + LAW_INTEGRAL_FIRST
#: lane w808: core/contin_laws.mojo's rows from LAW_INTEGRAL_FIRST on (irwinhall .. levy_stable), after them poisson_binom (its
#: parameter is a list) and the two noncentral hypergeometric laws (four shape parameters: M, n, N, odds)
comptime ST_LAWS_LAST = ST_DISC_MORE + DISC_COUNT - DISC_FIRST
comptime ST_LEVY_STABLE = ST_LAWS_LAST + LAW_LEVY_STABLE - LAW_INTEGRAL_FIRST
comptime ST_STUDENTIZED_RANGE = ST_LAWS_LAST + LAW_STUDENTIZED_RANGE - LAW_INTEGRAL_FIRST
comptime ST_DISC_LAST = ST_LAWS_LAST + LAW_COUNT - LAW_INTEGRAL_FIRST
comptime ST_POISSON_BINOM = ST_DISC_LAST
comptime ST_NCH_FISHER = ST_DISC_LAST + 1
comptime ST_NCH_WALLENIUS = ST_DISC_LAST + 2
comptime ST_DIST_COUNT = ST_DISC_LAST + 3
comptime ST_CDF = 0
comptime ST_SF = 1
comptime ST_PPF = 2
comptime ST_ISF = 3
comptime ST_PDF = 4
comptime ST_LOGPDF = 5
#: audit w656a (SCIPY_NUMPY_ALIGNMENT T9: the methods of SciPy's frozen object whose function form is one of this
#: body's): scipy.stats' logcdf and logsf, the free slots 6 and 7 of each distribution's eight codes
comptime ST_LOGCDF = 6
comptime ST_LOGSF = 7
comptime ST_METHOD_COUNT = 8
#: the quantile family's two further methods, no operations of this table (core/stats_dist_entry.mojo's median, support and
#: interval at q = c0 + c1 v, and its rvs)
comptime ST_AFFINE = 8
comptime ST_RVS = 9
#: the method families (the module note)
comptime TF_TAIL = 0
comptime TF_QUANTILE = 1
comptime TF_DENSITY = 2
comptime TF_COUNT = 3
#: the most methods a family has
comptime TF_METHODS = 4
#: one past the last code. Not a dense operation table (the special functions are 0 .. ST_SPECIAL_COUNT - 1, the
#: distributions ST_DIST_BASE + 8 d + m), so it is a limit, not an operation count (tools/ops/check_hand_numbers.py).
comptime ST_CODE_LIMIT = ST_DIST_BASE + 8 * (ST_DIST_COUNT - 1) + ST_METHOD_COUNT

comptime TAILS_OPERANDS = 7
comptime TAILS_RANK_MAX = 8
comptime TP_N = 0
comptime TP_RANK = 1
comptime TP_EXT = 2
comptime TP_OUT_F32 = 10
comptime TP_OPS = 11
comptime TP_OP_WORDS = 12
comptime TP_MODE = 0
comptime TP_DTYPE = 1
comptime TP_DEFAULT = 2
comptime TP_COUNT = 3
comptime TP_STRIDES = 4
comptime TP_C0 = TP_OPS + TAILS_OPERANDS * TP_OP_WORDS
comptime TP_C1 = TP_C0 + 1
comptime TP_FLAG = TP_C0 + 2
comptime TP_SEED = TP_C0 + 3
#: (lane w808) the plan words of a fourth shape parameter, and how many words stand after the plan: that parameter's elements,
#: widened to float64 words by the entry, or poisson_binom's probabilities, list after list (the first words then those of the
#: batch of lists: `plan_list`). They travel in the plan's own array, so no kernel and no
#: other distribution's call has one more argument.
comptime TP_FOURTH = TP_C0 + 4
comptime TP_BEYOND = TP_FOURTH + TP_OP_WORDS
comptime TAILS_PLAN_WORDS = TP_BEYOND + 1
comptime TM_ABSENT = 0
comptime TM_ONE = 1
comptime TM_SAME = 2
comptime TM_BROADCAST = 3
comptime TD_F64 = 1
comptime TD_F32 = 2

from core.words_up import TailsP  # moved to that leaf whole (lane w930); imported back for this module's importers

comptime _PI = UInt64(0x400921FB54442D18)
comptime _TWO_M53 = UInt64(0x3CA0000000000000)       # 2^-53


def method_family(method: Int) -> Int:
    """The family of a method (once per call)."""
    if method == ST_PDF or method == ST_LOGPDF:
        return TF_DENSITY
    if method == ST_PPF or method == ST_ISF or method == ST_AFFINE or method == ST_RVS:
        return TF_QUANTILE
    return TF_TAIL


def family_method(dist: Int, family: Int, k: Int) -> Int:
    """(compile time) Method k < TF_METHODS of a family of distribution `dist`, -1 for none. The discrete distributions have
    the methods `disc_method` names and no draws here."""
    var m = -1
    if family == TF_TAIL:
        m = ST_CDF if k == 0 else (ST_SF if k == 1 else (ST_LOGCDF if k == 2 else ST_LOGSF))
    elif family == TF_QUANTILE:
        m = ST_PPF if k == 0 else (ST_ISF if k == 1 else (ST_AFFINE if k == 2 else ST_RVS))
    elif k < 2:
        m = ST_PDF if k == 0 else ST_LOGPDF
    if dist_discrete(dist) and not disc_method(m):
        return -1
    return m


# ================================================================ the distributions, standardized


@always_inline
def dist_discrete(dist: Int) -> Bool:
    """Distribution code `dist` is a discrete one (compile time, or once per call)."""
    return ((dist >= ST_CONTINUOUS and dist < ST_MORE) or (dist >= ST_DISC_MORE and dist < ST_LAWS_LAST)
            or dist >= ST_DISC_LAST)


def disc_row(dist: Int) -> Int:
    """(compile time, or once per call) core/discrete_d64.mojo's row of a discrete distribution's code below ST_LAWS_LAST."""
    return dist - ST_CONTINUOUS if dist < ST_MORE else dist - ST_DISC_MORE + DISC_FIRST


def law_row(dist: Int) -> Int:
    """(compile time, or once per call) core/contin_laws.mojo's row of a further continuous distribution's code."""
    return dist - ST_MORE if dist < ST_DISC_MORE else dist - ST_LAWS_LAST + LAW_INTEGRAL_FIRST


def is_further_law(dist: Int) -> Bool:
    """(compile time, or once per call) A continuous distribution of core/contin_laws.mojo's numbering (`law_row`)."""
    return dist >= ST_MORE and not dist_discrete(dist)


def dist_third(dist: Int) -> Bool:
    """(compile time, or once per call) Slot 5 holds a shape parameter: the third of a continuous distribution (slot 4 is its
    scale)."""
    return is_further_law(dist) and law_third(law_row(dist))


def dist_fourth(dist: Int) -> Bool:
    """(compile time, or once per call) The distribution has a fourth shape parameter, lent beside the plan (`plan_fourth`)."""
    if dist_discrete(dist):
        return dist == ST_NCH_FISHER or dist == ST_NCH_WALLENIUS
    return is_further_law(dist) and law_fourth(law_row(dist))


@always_inline
def _dist_ok[DIST: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> Bool:
    """The shape parameters are in their domain (false for NaN: a word comparison); s3 is read where `dist_third` says."""
    comptime if DIST >= ST_MORE:
        return law_ok[law_row(DIST)](s1, s2, s3, s4)
    elif DIST == ST_NORM:
        return True
    elif DIST == ST_T:
        return dgt(s1, D64_ZERO)
    elif DIST == ST_CHI2 or DIST == ST_GAMMA:
        return dgt(s1, D64_ZERO) and not deq(s1, D64_INF)
    else:
        return dgt(s1, D64_ZERO) and dgt(s2, D64_ZERO) and not deq(s1, D64_INF) and not deq(s2, D64_INF)


@always_inline
def _dist_lower[DIST: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The lower end of the standardized support."""
    comptime if DIST >= ST_MORE:
        return law_lower[law_row(DIST)](s1, s2, s3)
    elif DIST == ST_NORM or DIST == ST_T:
        return D64_NEG_INF
    else:
        return D64_ZERO


@always_inline
def _dist_upper[DIST: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The upper end of the standardized support."""
    comptime if DIST >= ST_MORE:
        return law_upper[law_row(DIST)](s1, s2, s3)
    elif DIST == ST_BETA:
        return D64_ONE
    else:
        return D64_INF


def _std_cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The standardized CDF (0 below a support that starts at 0, 1 at and past the beta's 1)."""
    comptime if DIST >= ST_MORE:
        return law_tail[law_row(DIST), False](z, s1, s2, s3, s4)
    else:
        return _std_tail_ask[DIST](z, s1, s2, False, D_BETA_VALUE)


def _std_sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The standardized survival function, formed directly (never 1 - cdf)."""
    comptime if DIST >= ST_MORE:
        return law_tail[law_row(DIST), True](z, s1, s2, s3, s4)
    else:
        return _std_tail_ask[DIST](z, s1, s2, True, D_BETA_VALUE)


@always_inline
def _std_tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
    """THE SIX STANDARD LAWS (DIST below ST_MORE), ONE ARM for what a kernel reads of a law at a point (lane w953 round 3;
    core/tails_d64.mojo's note at its imports):
      D_BETA_VALUE  the standardized CDF (0 below a support that starts at 0, 1 at and past the beta's 1), or for `upper`
                    the survival function, formed directly;
      D_BETA_FAR    the logarithm of that tail where it is below 1e-300 (lane w834: -inf from 1e-324 on before); -inf at and
                    past the support's end; never asked of the normal law;
      D_BETA_FRONT  the standardized log density (`_std_logpdf`'s value; `upper` is not read).
    Everywhere but in an Apple kernel `upper` and `ask` are compile-time words (`_std_cdf`, `_std_sf`, `_far_log_tail`) and
    each is the call it was. In an Apple kernel, where the Mojo compiler's Metal path inlines every call, a caller that
    reads several of them an element calls this ONCE with run-time words: Student's, F's and the beta's incomplete beta
    then stands once (`d_student_side_ask`, `d_f_ask`, `d_beta_law_ask`)."""
    comptime if DIST == ST_NORM:
        if ask == D_BETA_FRONT:
            return d_norm_logpdf(z)
        return sd_ndtr(dneg(z) if upper else z)
    elif DIST == ST_T:
        if ask == D_BETA_FRONT:
            return d_t_logpdf(s1, z)
        var far = ask == D_BETA_FAR
        if far and deq(z, D64_INF if upper else D64_NEG_INF):
            return D64_NEG_INF
        comptime if is_apple_gpu():
            return d_student_side_ask(s1, dneg(z) if upper else z, far)
        else:
            if far:
                return d_student_ask(s1, z, True)  # (at |z|: the tail asked for is the small one)
            return d_stdtr(s1, dneg(z) if upper else z)
    else:
        if ask != D_BETA_FRONT:
            if ask == D_BETA_FAR and deq(z, D64_INF if upper else D64_NEG_INF):
                return D64_NEG_INF
            if not dgt(z, D64_ZERO):
                if ask == D_BETA_FAR:
                    return D64_NEG_INF
                return D64_ONE if upper else D64_ZERO
        comptime if DIST == ST_CHI2:
            if ask == D_BETA_FRONT:
                return d_chi2_logpdf(s1, z)
            if ask == D_BETA_FAR:
                return d_log_gamma_tail_of(dmul(D64_HALF, s1), dmul(D64_HALF, z), upper)
            comptime if is_apple_gpu():
                return d_gamma_side(dmul(D64_HALF, s1), dmul(D64_HALF, z), upper)
            else:
                return d_chdtrc(s1, z) if upper else d_chdtr(s1, z)
        elif DIST == ST_F:
            # (finite degrees of freedom here, `_dist_ok`: `d_fdtr` / `d_fdtrc` without their infinite ones)
            return d_f_ask(s1, s2, z, upper and ask != D_BETA_FRONT, ask)
        elif DIST == ST_BETA:
            if ask == D_BETA_FAR:
                if not dgt(dsub(D64_ONE, z), D64_ZERO):
                    return D64_NEG_INF
            elif ask == D_BETA_VALUE:
                if not dlt(z, D64_ONE):
                    return D64_ZERO if upper else D64_ONE
            return d_beta_law_ask(s1, s2, z, upper and ask != D_BETA_FRONT, ask)
        else:
            if ask == D_BETA_FRONT:
                return d_gamma_logpdf(s1, z)
            if ask == D_BETA_FAR:
                return d_log_gamma_tail_of(s1, z, upper)
            comptime if is_apple_gpu():
                return d_gamma_side(s1, z, upper)
            else:
                return d_gammaincc(s1, z) if upper else d_gammainc(s1, z)


def _std_ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """0 < q < 1."""
    comptime if DIST >= ST_MORE:
        return law_quantile[law_row(DIST), False](q, s1, s2, s3, s4)
    elif DIST == ST_NORM:
        return sd_ndtri(q)
    elif DIST == ST_T:
        return d_stdtrit(s1, q)
    elif DIST == ST_CHI2:
        return dmul(D64_TWO, d_gammaincinv(dmul(D64_HALF, s1), q))
    elif DIST == ST_F:
        return d_fdtri(s1, s2, q)
    elif DIST == ST_BETA:
        return d_betaincinv(s1, s2, q)
    else:
        return d_gammaincinv(s1, q)


def _std_isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """0 < q < 1: the ppf of 1 - q, the complement never formed."""
    comptime if DIST >= ST_MORE:
        return law_quantile[law_row(DIST), True](q, s1, s2, s3, s4)
    elif DIST == ST_NORM:
        return dneg(sd_ndtri(q))
    elif DIST == ST_T:
        return dneg(d_stdtrit(s1, q))
    elif DIST == ST_CHI2:
        return d_chdtri(s1, q)
    elif DIST == ST_F:
        return d_fdtri_c(s1, s2, q)
    elif DIST == ST_BETA:
        return d_betainccinv(s1, s2, q)
    else:
        return d_gammainccinv(s1, q)


def _std_logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    comptime if DIST >= ST_MORE:
        return law_logpdf[law_row(DIST)](z, s1, s2, s3, s4)
    elif DIST == ST_NORM:
        return d_norm_logpdf(z)
    elif DIST == ST_T:
        return d_t_logpdf(s1, z)
    elif DIST == ST_CHI2:
        return d_chi2_logpdf(s1, z)
    elif DIST == ST_F:
        return d_f_logpdf(s1, s2, z)
    elif DIST == ST_BETA:
        return d_beta_logpdf(s1, s2, z)
    else:
        return d_gamma_logpdf(s1, z)


#: a tail below this is read from its own logarithm (`_far_log_tail`)
comptime _FAR_LEAST = bitcast[DType.uint64](Float64(1.0e-300))
#: Student's: its one-sided tail is half the incomplete beta, which is a word with all its digits down to 1e-300, and at many degrees
#: of freedom one with more digits than the far logarithm's continued fraction has (that fraction's first denominator is t^2 / df
#: formed as 1 less a number next to 1: 1e-4 of it is lost at df = 1e15; `_d_bgrat` forms the word). (Audit w953b)
comptime _FAR_LEAST_T = bitcast[DType.uint64](Float64(5.0e-301))


@always_inline
def _std_far_least[DIST: Int]() -> D64:
    """The tail below which a standard law's logarithm is its far logarithm (a compile-time word)."""
    comptime if DIST == ST_T:
        return _FAR_LEAST_T
    else:
        return _FAR_LEAST


def _far_log_tail[DIST: Int, UPPER: Bool](z: D64, s1: D64, s2: D64) -> D64:
    """The logarithm of the lower or UPPER tail of t, chi2, f, beta or gamma at z where the tail is below `_std_far_least` (lane w834:
    -inf from 1e-324 on before); -inf at and past the support's end."""
    # (lane w953 round 3: the statements stand in `_std_tail_ask`, the laws' one arm. For t, f and beta the far logarithm is
    # `d_log_beta_far`, with no incomplete beta formed first: `d_log_beta_lower`'s last branch, which that function took wherever
    # its own value was at most 1e-300. BITS CHANGE only where it did not: f at dfn x past 1e300 or below 1e-300, whose value at
    # the octaves' x is larger, and a tail of exactly 1e-300; there the prefix and the fraction hold the logarithm to 1e-16 too.)
    return _std_tail_ask[DIST](z, s1, s2, UPPER, D_BETA_FAR)


@always_inline
def _std_far_done(far_log: D64, other: Bool) -> D64:
    """A tail's logarithm from the far logarithm of the tail that was read: itself, or for `other` (the tail read was the
    complement, below 1e-300) log1p of minus it, to the last denormal; where that complement is 0 outside the support,
    0: SciPy's wrapper places 0.0 there (log1p(-0.0) would be -0.0; lane w866)."""
    if not other:
        return far_log
    var w = dexp(far_log)
    if deq(w, D64_ZERO):
        return D64_ZERO
    return sd_log1p(dneg(w))


def _std_log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The standardized log CDF (LOWER) or log survival function: the normal's is scipy.special.log_ndtr of z (of -z for the
    survival function: _continuous_distns.py `_norm_logcdf` / `_norm_logsf`). Every other standard law's keeps the digits
    of the tail that is small: the tail asked for is read first; at most a half, its logarithm (`_far_log_tail`'s where it
    is below 1e-300); above a half, log1p of minus the other tail (through that tail's far logarithm where it is below
    1e-300). Outside the support the tails are 0 or 1: -inf and 0 come out as SciPy's wrapper places them. The further
    distributions form it from their own map (core/contin_laws.mojo `law_log_tail`).
    BITS CHANGE (lane w953 round 3, every column and the host together): SciPy's rv_continuous._logcdf / _logsf choose the
    tail by the law's median, `_ppf(0.5)`, and so did this function until now: a solved inverse (tens of incomplete betas or
    gammas) for every value, to decide which of two formulas that agree to rounding is taken. The tail read first decides it
    now; the answer differs, in its last place, only for a z within the inverse's error of the median."""
    comptime if DIST >= ST_MORE:
        return law_log_tail[law_row(DIST), not LOWER](z, s1, s2, s3, s4)
    elif DIST == ST_NORM:
        comptime if LOWER:
            return d_log_ndtr(z)
        else:
            return d_log_ndtr(dneg(z))
    else:
        comptime if is_apple_gpu():
            # the tail, the other one and a far logarithm are turns at the one site of `_std_tail_ask`
            var upper = not LOWER
            var other = False
            var ask = D_BETA_VALUE
            var v = D64_ZERO
            for _ in range(3):  # small-loop(at most three reads of one scalar)
                v = _std_tail_ask[DIST](z, s1, s2, upper, ask)
                if ask == D_BETA_FAR:
                    break
                if not other and dgt(v, D64_HALF):
                    other = True
                    upper = not upper
                    continue
                if not dlt(v, _std_far_least[DIST]()):
                    break
                ask = D_BETA_FAR
            if ask == D_BETA_FAR:
                return _std_far_done(v, other)
            return sd_log1p(dneg(v)) if other else dlog(v)
        else:
            var v = _std_tail_ask[DIST](z, s1, s2, not LOWER, D_BETA_VALUE)
            if not dgt(v, D64_HALF):
                return _std_log_of_tail[DIST](v, False, z, s1, s2, not LOWER)
            return _std_log_of_tail[DIST](_std_tail_ask[DIST](z, s1, s2, LOWER, D_BETA_VALUE), True, z, s1, s2, LOWER)


@always_inline
def _std_log_of_tail[DIST: Int](v: D64, other: Bool, z: D64, s1: D64, s2: D64, upper: Bool) -> D64:
    """`_std_log_tail`'s answer from v, the tail of side `upper` at z: its own logarithm, or for `other` (v is the complement
    of the tail asked for) log1p of minus it; below 1e-300 through the far logarithm of v's side."""
    if dlt(v, _std_far_least[DIST]()):
        return _std_far_done(_std_tail_ask[DIST](z, s1, s2, upper, D_BETA_FAR), other)
    return sd_log1p(dneg(v)) if other else dlog(v)


@always_inline
def dist_loc[DIST: Int](loc: D64, scale: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The location the standardized law is moved by: loc, but for levy_stable at alpha = 1 in Nolan's S1 parameterization, where a
    scaled law is moved by 2 beta scale log(scale) / pi too (scipy.stats.levy_stable)."""
    comptime if DIST == ST_LEVY_STABLE:
        if deq(s1, D64_ONE) and deq(s3, D64_ZERO):
            return dadd(loc, ddiv(dmul(dmul(D64_TWO, s2), dmul(scale, dlog(scale))), _PI))
        return loc
    else:
        return loc


def _dist_eval[DIST: Int, METHOD: Int](x: D64, s1: D64, s2: D64, loc_in: D64, scale: D64, s3: D64 = D64_ZERO,
                                       s4: D64 = D64_ZERO) -> D64:
    """scipy.stats.<DIST>.<METHOD>(x, shapes, loc, scale) (the module note); s3 is read where `dist_third` says, s4 where
    `dist_fourth` does."""
    if disnan(x) or disnan(loc_in) or disnan(scale) or not dgt(scale, D64_ZERO) or not _dist_ok[DIST](s1, s2, s3, s4):
        return D64_NAN
    var loc = dist_loc[DIST](loc_in, scale, s1, s2, s3)
    comptime if METHOD == ST_PPF or METHOD == ST_ISF:
        if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
            return D64_NAN
        var v: D64
        comptime if METHOD == ST_PPF:
            if deq(x, D64_ZERO):
                v = _dist_lower[DIST](s1, s2, s3)
            elif deq(x, D64_ONE):
                v = _dist_upper[DIST](s1, s2, s3)
            else:
                v = _std_ppf[DIST](x, s1, s2, s3, s4)
        else:
            if deq(x, D64_ONE):
                v = _dist_lower[DIST](s1, s2, s3)
            elif deq(x, D64_ZERO):
                v = _dist_upper[DIST](s1, s2, s3)
            else:
                v = _std_isf[DIST](x, s1, s2, s3, s4)
        return dadd(loc, dmul(scale, v))
    else:
        var z = ddiv(dsub(x, loc), scale)
        comptime if DIST >= ST_MORE:
            if disnan(z):
                return D64_NAN  # (an infinite x beside an infinite loc or scale)
        comptime if METHOD == ST_CDF:
            return _std_cdf[DIST](z, s1, s2, s3, s4)
        elif METHOD == ST_SF:
            return _std_sf[DIST](z, s1, s2, s3, s4)
        elif METHOD == ST_LOGCDF or METHOD == ST_LOGSF:
            return _std_log_tail[DIST, METHOD == ST_LOGCDF](z, s1, s2, s3, s4)
        else:
            var lp = dsub(_std_logpdf[DIST](z, s1, s2, s3, s4), dlog(scale))
            comptime if METHOD == ST_LOGPDF:
                return lp
            else:
                if deq(lp, D64_NEG_INF):
                    return D64_ZERO
                if deq(lp, D64_INF):
                    return D64_INF
                return dexp(lp)


def range_element[METHOD: Int, Team: LineTeam](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                                               mut team: Team) -> D64:
    """Element i of method METHOD of studentized_range, its integrals' nodes formed by `team` (lane w810): what
    `dist_method_element` answers for this law, the same words (`_dist_eval`'s cases, in its order)."""
    var k = _operand(plan, 1, i, o1)
    var df = _operand(plan, 2, i, o2)
    var loc = _operand(plan, 3, i, o3)
    var scale = _operand(plan, 4, i, o4)
    comptime if METHOD == ST_RVS:
        return dadd(loc, dmul(scale, range_quantile[False](_uniform_midpoint(plan[TP_SEED], i), k, df, team)))
    else:
        var x = _operand(plan, 0, i, o0)
        comptime if METHOD == ST_AFFINE:
            x = dadd(plan[TP_C0], dmul(plan[TP_C1], x))
        if (disnan(x) or disnan(loc) or disnan(scale) or not dgt(scale, D64_ZERO)
                or not _dist_ok[ST_STUDENTIZED_RANGE](k, df)):
            return D64_NAN
        comptime if METHOD == ST_PPF or METHOD == ST_ISF or METHOD == ST_AFFINE:
            comptime UPPER = METHOD == ST_ISF
            if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
                return D64_NAN
            var v: D64
            if deq(x, D64_ONE if UPPER else D64_ZERO):
                v = D64_ZERO
            elif deq(x, D64_ZERO if UPPER else D64_ONE):
                v = D64_INF
            else:
                v = range_quantile[UPPER](x, k, df, team)
            return dadd(loc, dmul(scale, v))
        else:
            var z = ddiv(dsub(x, loc), scale)
            if disnan(z):
                return D64_NAN
            comptime if METHOD == ST_CDF or METHOD == ST_SF:
                return range_tail[METHOD == ST_SF](z, k, df, team)
            elif METHOD == ST_LOGCDF or METHOD == ST_LOGSF:
                return range_log_tail[METHOD == ST_LOGSF](z, k, df, team)
            else:
                var lp = D64_NEG_INF
                if not dlt(z, D64_ZERO) and not deq(z, D64_INF):
                    lp = range_logpdf(z, k, df, team)
                lp = dsub(lp, dlog(scale))
                comptime if METHOD == ST_LOGPDF:
                    return lp
                else:
                    if deq(lp, D64_NEG_INF):
                        return D64_ZERO
                    return D64_INF if deq(lp, D64_INF) else dexp(lp)


# ================================================================ one operation, one element


@always_inline
def tails_eval[OP: Int](v0: D64, v1: D64, v2: D64) -> D64:
    """The special function OP (the module note) on its operands; the unused slots are ignored."""
    comptime if OP == ST_BETAINC:
        return d_betainc_pub(v0, v1, v2)
    elif OP == ST_BETAINCC:
        return d_betaincc_pub(v0, v1, v2)
    elif OP == ST_BETAINCINV:
        return d_betaincinv(v0, v1, v2)
    elif OP == ST_BETAINCCINV:
        return d_betainccinv(v0, v1, v2)
    elif OP == ST_GAMMAINC:
        return d_gammainc(v0, v1)
    elif OP == ST_GAMMAINCC:
        return d_gammaincc(v0, v1)
    elif OP == ST_GAMMAINCINV:
        return d_gammaincinv(v0, v1)
    elif OP == ST_GAMMAINCCINV:
        return d_gammainccinv(v0, v1)
    elif OP == ST_STDTR:
        return d_stdtr(v0, v1)
    elif OP == ST_STDTRIT:
        return d_stdtrit(v0, v1)
    elif OP == ST_CHDTR:
        return d_chdtr(v0, v1)
    elif OP == ST_CHDTRC:
        return d_chdtrc(v0, v1)
    elif OP == ST_CHDTRI:
        return d_chdtri(v0, v1)
    elif OP == ST_FDTR:
        return d_fdtr(v0, v1, v2)
    elif OP == ST_FDTRC:
        return d_fdtrc(v0, v1, v2)
    elif OP == ST_FDTRI:
        return d_fdtri(v0, v1, v2)
    elif OP == ST_GDTR:
        return d_gdtr(v0, v1, v2)
    elif OP == ST_GDTRC:
        return d_gdtrc(v0, v1, v2)
    else:
        return D64_NAN


def disc_method(method: Int) -> Bool:
    """A method the discrete distributions serve (host side, once per call): cdf, sf, ppf, pmf, logpmf."""
    return method == ST_CDF or method == ST_SF or method == ST_PPF or method == ST_PDF or method == ST_LOGPDF


def tails_op_known(op: Int) -> Bool:
    """An operation code of the table (host side, once per call)."""
    if op >= 0 and op < ST_SPECIAL_COUNT:
        return True
    if op >= ST_DIST_BASE and dist_discrete((op - ST_DIST_BASE) // 8):
        return disc_method((op - ST_DIST_BASE) % 8)
    return op >= ST_DIST_BASE and op < ST_CODE_LIMIT and (op - ST_DIST_BASE) % 8 < ST_METHOD_COUNT


@always_inline
def _operand(plan: TailsP, k: Int, i: Int, src: TailsP) -> D64:
    """Operand k's word for element i (the plan's mode, dtype and strides)."""
    return _operand_at(plan, TP_OPS + k * TP_OP_WORDS, i, src)


@always_inline
def plan_fourth(plan: TailsP, i: Int) -> D64:
    """The fourth shape parameter of element i (`dist_fourth`): its plan words from TP_FOURTH, its elements after the plan."""
    return _operand_at(plan, TP_FOURTH, i, plan + TAILS_PLAN_WORDS)


@always_inline
def plan_list(plan: TailsP, i: Int) -> SIMD[DType.int64, 2]:
    """poisson_binom's list of probabilities for element i: its place after the plan, and its length (the trials). The lists stand one after
    another, one a member of the batch whose plan words are at TP_FOURTH (lane w810)."""
    var trials = Int(plan[TP_BEYOND]) // Int(plan[TP_FOURTH + TP_COUNT])
    var which = _operand_offset(plan, TP_FOURTH, Int(plan[TP_FOURTH + TP_MODE]), i)
    return SIMD[DType.int64, 2](Int64(which * trials), Int64(trials))


@always_inline
def _operand_at(plan: TailsP, base: Int, i: Int, src: TailsP) -> D64:
    """The word for element i of the operand whose plan words start at `base`."""
    var mode = Int(plan[base + TP_MODE])
    if mode == TM_ABSENT:
        return plan[base + TP_DEFAULT]
    var off = _operand_offset(plan, base, mode, i)
    if Int(plan[base + TP_DTYPE]) == TD_F32:
        return f32_to_f64_bits(UInt64(src.bitcast[UInt32]()[off]))
    return src[off]


@always_inline
def _operand_offset(plan: TailsP, base: Int, mode: Int, i: Int) -> Int:
    """The place in its own array of element i of the operand whose plan words start at `base` (its mode not TM_ABSENT)."""
    var off = 0
    if mode == TM_SAME:
        off = i
    elif mode == TM_BROADCAST:
        var rem = i
        var rank = Int(plan[TP_RANK])
        for back in range(rank):  # small-loop(the result's axes, at most eight, last first)
            var d = rank - 1 - back
            var e = Int(plan[TP_EXT + d])
            off += (rem % e) * Int(plan[base + TP_STRIDES + d])
            rem = rem // e
    return off


@always_inline
def put_word(plan: TailsP, i: Int, value: D64, dst: TailsP):
    """Element i's canonical word (or its float32 rounding)."""
    var r = dcanon(value)
    if Int(plan[TP_OUT_F32]) != 0:
        dst.bitcast[UInt32]()[i] = f64_to_f32_bits(r)
    else:
        dst[i] = r


@always_inline
def tails_element[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, dst: TailsP):
    """Element i of the special function OP: read the operands, evaluate, write."""
    put_word(plan, i, tails_eval[OP](_operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2)), dst)


@always_inline
def _uniform_midpoint(seed: UInt64, i: Int) -> D64:
    """Element i's uniform: 52 bits k of Philox block i (key: the seed; stream 0: randstreams/stream.mojo's layout),
    (2 k + 1) / 2^53, exact."""
    var block = SIMD[DType.uint32, 4](UInt32(UInt64(i) & 0xFFFFFFFF), UInt32(UInt64(i) >> 32), UInt32(0), UInt32(0))
    var w = philox4x32_10(block, SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32(seed >> 32)))
    var k = (UInt64(w[0]) << 20) | (UInt64(w[1]) >> 12)
    return dmul(dfrom_int(Int(2 * k + 1)), _TWO_M53)


@always_inline
def dist_method_element[DIST: Int, METHOD: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP,
                                                o4: TailsP, o5: TailsP, dst: TailsP):
    """Element i of method METHOD of distribution DIST: read the operands, evaluate, write. Slot 5 is read by the
    distributions with three shape parameters and loc and scale (`dist_third`), slot 0 by every method but the draw:
    compile-time choices."""
    var s1 = _operand(plan, 1, i, o1)
    var s2 = _operand(plan, 2, i, o2)
    var loc = _operand(plan, 3, i, o3)
    var scale = _operand(plan, 4, i, o4)
    var s3 = D64_ZERO
    comptime if dist_third(DIST):
        s3 = _operand(plan, 5, i, o5)
    var s4 = D64_ZERO
    comptime if dist_fourth(DIST):
        s4 = plan_fourth(plan, i)
    var r: D64
    comptime if DIST == ST_POISSON_BINOM:
        # (lane w808) its one parameter, a list of probabilities, stands after the plan
        var list_ = plan_list(plan, i)
        r = pbinom_eval[METHOD](_operand(plan, 0, i, o0), plan + TAILS_PLAN_WORDS + Int(list_[0]), Int(list_[1]), loc)
    elif DIST == ST_NCH_FISHER or DIST == ST_NCH_WALLENIUS:
        r = nch_eval[DIST == ST_NCH_WALLENIUS, METHOD](_operand(plan, 0, i, o0), s1, s2, scale, s4, loc,
                                                              plan + TAILS_PLAN_WORDS)
    elif dist_discrete(DIST):
        # (lane w731) slot 4 is a discrete distribution's third shape parameter (hypergeom's N; it has no scale)
        r = disc_eval[disc_row(DIST), METHOD](_operand(plan, 0, i, o0), s1, s2, scale, loc)
    elif METHOD == ST_RVS:
        # the parameters are admitted by the entry (a scale of 0 draws loc, as SciPy's)
        var from_ = loc
        comptime if DIST == ST_LEVY_STABLE:
            if dgt(scale, D64_ZERO):
                from_ = dist_loc[DIST](loc, scale, s1, s2, s3)
        r = dadd(from_, dmul(scale, _std_ppf[DIST](_uniform_midpoint(plan[TP_SEED], i), s1, s2, s3, s4)))
        comptime if DIST == ST_MORE + CONT_VONMISES:
            # an angle, held to [-pi, pi) as SciPy's vonmises.rvs holds it: less its whole turns
            var turn = dadd(_PI, _PI)
            r = dsub(r, dmul(turn, dfloor(ddiv(dadd(r, _PI), turn))))
    elif METHOD == ST_AFFINE:
        var q = dadd(plan[TP_C0], dmul(plan[TP_C1], _operand(plan, 0, i, o0)))
        r = _dist_eval[DIST, ST_PPF](q, s1, s2, loc, scale, s3, s4)
    else:
        r = _dist_eval[DIST, METHOD](_operand(plan, 0, i, o0), s1, s2, loc, scale, s3, s4)
    put_word(plan, i, r, dst)
