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
The codes, and the questions asked of a code, are core/law_codes.mojo's; the laws' bodies stand in the files of their groups
(core/law_all.mojo). THIS FILE COMPILES EVERY LAW: a file that wants a code, a plan word (core/tails_plan.mojo) or a uniform
(core/uniform_midpoint.mojo) takes it from its leaf (lane w969, 2026-12-27).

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
from core.contin_laws_integral import LineTeam
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dexp, dfloor, dgt, disnan, dlog, dlt, dmul, dsub,
)
from core.discrete_d64 import disc_eval  # lane w731: the discrete distributions' one body
from core.discrete_further_d64 import nch_eval, pbinom_eval  # lane w808
from core.law_all import AllLaws
from core.law_codes import (  # the codes, for this file's importers too
    LAW_VONMISES, ST_BERNOULLI, ST_BETA, ST_BINOM, ST_CDF, ST_CHI2, ST_CONTINUOUS, ST_DISC_LAST, ST_DISC_MORE, ST_DIST_COUNT, ST_F,
    ST_GAMMA, ST_GEOM, ST_HYPERGEOM, ST_ISF, ST_LAWS_LAST, ST_LEVY_STABLE, ST_LOGCDF, ST_LOGPDF, ST_LOGSF, ST_METHOD_COUNT, ST_MORE,
    ST_NBINOM, ST_NCH_FISHER, ST_NCH_WALLENIUS, ST_NORM, ST_PDF, ST_POISSON, ST_POISSON_BINOM, ST_PPF, ST_RANDINT, ST_SF,
    ST_STUDENTIZED_RANGE, ST_T, disc_row, dist_discrete, dist_fourth, dist_third, is_further_law, law_row,
)
from core.law_last import range_log_tail, range_logpdf, range_quantile, range_tail
from core.law_table import dist_eval_of, dist_loc
from core.tails_d64 import (
    d_betainc_pub, d_betaincc_pub, d_betaincinv, d_betainccinv, d_gammainc, d_gammaincc, d_gammaincinv,
    d_gammainccinv, d_stdtr, d_stdtrit, d_chdtr, d_chdtrc, d_chdtri, d_fdtr, d_fdtrc, d_fdtri, d_gdtr, d_gdtrc,
)
from core.tails_plan import (  # moved to that leaf whole (lane w962); imported back for this module's importers
    TAILS_OPERANDS, TAILS_PLAN_WORDS, TAILS_RANK_MAX, TD_F32, TD_F64, TM_ABSENT, TM_BROADCAST, TM_ONE, TM_SAME, TP_BEYOND, TP_C0,
    TP_C1, TP_COUNT, TP_DEFAULT, TP_DTYPE, TP_EXT, TP_FLAG, TP_FOURTH, TP_MODE, TP_N, TP_OPS, TP_OP_WORDS, TP_OUT_F32, TP_RANK,
    TP_SEED, TP_STRIDES, _operand, _operand_at, _operand_offset, put_word,
)
from core.uniform_midpoint import _uniform_midpoint  # moved to that leaf whole (lane w969)
from core.words_up import TailsP  # moved to that leaf whole (lane w930); imported back for this module's importers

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

comptime _PI = UInt64(0x400921FB54442D18)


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
def _dist_ok[DIST: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> Bool:
    """The shape parameters are in their domain (false for NaN: a word comparison); s3 is read where `dist_third` says."""
    return AllLaws.ok[DIST](s1, s2, s3, s4)


@always_inline
def _dist_lower[DIST: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The lower end of the standardized support."""
    return AllLaws.lower[DIST](s1, s2, s3)


@always_inline
def _dist_upper[DIST: Int](s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The upper end of the standardized support."""
    return AllLaws.upper[DIST](s1, s2, s3)


@always_inline
def _std_cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The standardized CDF (0 below a support that starts at 0, 1 at and past the beta's 1)."""
    return AllLaws.cdf[DIST](z, s1, s2, s3, s4)


@always_inline
def _std_sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """The standardized survival function, formed directly (never 1 - cdf)."""
    return AllLaws.sf[DIST](z, s1, s2, s3, s4)


@always_inline
def _std_ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """0 < q < 1."""
    return AllLaws.ppf[DIST](q, s1, s2, s3, s4)


@always_inline
def _std_isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO, s4: D64 = D64_ZERO) -> D64:
    """0 < q < 1: the ppf of 1 - q, the complement never formed."""
    return AllLaws.isf[DIST](q, s1, s2, s3, s4)


@always_inline
def _dist_eval[DIST: Int, METHOD: Int](x: D64, s1: D64, s2: D64, loc: D64, scale: D64, s3: D64 = D64_ZERO,
                                       s4: D64 = D64_ZERO) -> D64:
    """scipy.stats.<DIST>.<METHOD>(x, shapes, loc, scale) (the module note; core/law_table.mojo `dist_eval_of`); s3 is read where
    `dist_third` says, s4 where `dist_fourth` does."""
    return dist_eval_of[AllLaws, DIST, METHOD](x, s1, s2, loc, scale, s3, s4)


def range_element[METHOD: Int, Team: LineTeam](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                                               mut team: Team) -> D64:
    """Element i of method METHOD of studentized_range, its integrals' nodes formed by `team` (lane w810): what
    `dist_method_element` answers for this law, the same words (`_dist_eval`'s cases, in its order)."""
    var k = _operand(plan, 1, i, o1)
    var df = _operand(plan, 2, i, o2)
    var loc = _operand(plan, 3, i, o3)
    var scale = _operand(plan, 4, i, o4)
    comptime if METHOD == ST_RVS:
        return dadd(loc, dmul(scale, range_quantile[False](_uniform_midpoint(plan[unsafe_offset=TP_SEED], i), k, df, team)))
    else:
        var x = _operand(plan, 0, i, o0)
        comptime if METHOD == ST_AFFINE:
            x = dadd(plan[unsafe_offset=TP_C0], dmul(plan[unsafe_offset=TP_C1], x))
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
def plan_fourth(plan: TailsP, i: Int) -> D64:
    """The fourth shape parameter of element i (`dist_fourth`): its plan words from TP_FOURTH, its elements after the plan."""
    return _operand_at(plan, TP_FOURTH, i, plan.unsafe_offset(TAILS_PLAN_WORDS))


@always_inline
def plan_list(plan: TailsP, i: Int) -> SIMD[DType.int64, 2]:
    """poisson_binom's list of probabilities for element i: its place after the plan, and its length (the trials). The lists stand one after
    another, one a member of the batch whose plan words are at TP_FOURTH (lane w810)."""
    var trials = Int(plan[unsafe_offset=TP_BEYOND]) // Int(plan[unsafe_offset=TP_FOURTH + TP_COUNT])
    var which = _operand_offset(plan, TP_FOURTH, Int(plan[unsafe_offset=TP_FOURTH + TP_MODE]), i)
    return SIMD[DType.int64, 2](Int64(which * trials), Int64(trials))


@always_inline
def tails_element[OP: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, dst: TailsP):
    """Element i of the special function OP: read the operands, evaluate, write."""
    put_word(plan, i, tails_eval[OP](_operand(plan, 0, i, o0), _operand(plan, 1, i, o1), _operand(plan, 2, i, o2)), dst)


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
        r = pbinom_eval[METHOD](_operand(plan, 0, i, o0), plan.unsafe_offset(TAILS_PLAN_WORDS).unsafe_offset(Int(list_[0])), Int(list_[1]), loc)
    elif DIST == ST_NCH_FISHER or DIST == ST_NCH_WALLENIUS:
        r = nch_eval[DIST == ST_NCH_WALLENIUS, METHOD](_operand(plan, 0, i, o0), s1, s2, scale, s4, loc,
                                                              plan.unsafe_offset(TAILS_PLAN_WORDS))
    elif dist_discrete(DIST):
        # (lane w731) slot 4 is a discrete distribution's third shape parameter (hypergeom's N; it has no scale)
        r = disc_eval[disc_row(DIST), METHOD](_operand(plan, 0, i, o0), s1, s2, scale, loc)
    elif METHOD == ST_RVS:
        # the parameters are admitted by the entry (a scale of 0 draws loc, as SciPy's)
        var from_ = loc
        comptime if DIST == ST_LEVY_STABLE:
            if dgt(scale, D64_ZERO):
                from_ = dist_loc[DIST](loc, scale, s1, s2, s3)
        r = dadd(from_, dmul(scale, _std_ppf[DIST](_uniform_midpoint(plan[unsafe_offset=TP_SEED], i), s1, s2, s3, s4)))
        comptime if DIST == ST_MORE + LAW_VONMISES:
            # an angle, held to [-pi, pi) as SciPy's vonmises.rvs holds it: less its whole turns
            var turn = dadd(_PI, _PI)
            r = dsub(r, dmul(turn, dfloor(ddiv(dadd(r, _PI), turn))))
    elif METHOD == ST_AFFINE:
        var q = dadd(plan[unsafe_offset=TP_C0], dmul(plan[unsafe_offset=TP_C1], _operand(plan, 0, i, o0)))
        r = _dist_eval[DIST, ST_PPF](q, s1, s2, loc, scale, s3, s4)
    else:
        r = _dist_eval[DIST, METHOD](_operand(plan, 0, i, o0), s1, s2, loc, scale, s3, s4)
    put_word(plan, i, r, dst)
