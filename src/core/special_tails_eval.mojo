# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS, ONE ELEMENT (lane w530-t2, 2026-12-20; task T2 of the expose list): the operation codes
of the table `mojolearn.special.tails.v1`, the formula of each (`tails_eval[OP]` and core/law_table.mojo `dist_eval_of`, a
compile-time choice), and the element steps (`tails_element[OP]`, `dist_method_element[T, DIST, METHOD]`) that the host loop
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
The laws' codes are core/law_codes.mojo's, the questions asked of one core/law_kinds.mojo's, and this table's own codes and families
core/tails_ops.mojo's. THIS FILE COMPILES NO LAW (lane w1434, 2027-01-01; it compiled every one): an element takes the table its law
is read through as a compile-time word (core/law_table.mojo), which the unit of a range of the laws names. Every law's reads by
its code alone are core/law_reads.mojo's; studentized_range by a block's threads is core/special_tails_range.mojo.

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
from core.d64_words import (
    D64, D64_NAN, D64_ZERO, dadd, ddiv, dfloor, dgt, dmul, dsub,
)
from core.discrete_d64 import disc_eval  # lane w731: the discrete distributions' one body
from core.discrete_further_d64 import nch_eval, pbinom_eval  # lane w808
from core.law_codes import (
    LAW_VONMISES, ST_LEVY_STABLE, ST_MORE, ST_NCH_FISHER, ST_NCH_WALLENIUS, ST_POISSON_BINOM, ST_PPF,
)
from core.law_kinds import disc_row, dist_discrete, dist_fourth, dist_third
from core.law_table import LawTable, dist_eval_of, dist_loc
from core.tails_ops import (
    ST_AFFINE, ST_BETAINC, ST_BETAINCC, ST_BETAINCCINV, ST_BETAINCINV, ST_CHDTR, ST_CHDTRC, ST_CHDTRI, ST_FDTR, ST_FDTRC, ST_FDTRI,
    ST_GAMMAINC, ST_GAMMAINCC, ST_GAMMAINCCINV, ST_GAMMAINCINV, ST_GDTR, ST_GDTRC, ST_RVS, ST_STDTR, ST_STDTRIT,
)
from core.tails_d64 import (
    d_betainc_pub, d_betaincc_pub, d_betaincinv, d_betainccinv, d_gammainc, d_gammaincc, d_gammaincinv,
    d_gammainccinv, d_stdtr, d_stdtrit, d_chdtr, d_chdtrc, d_chdtri, d_fdtr, d_fdtrc, d_fdtri, d_gdtr, d_gdtrc,
)
from core.tails_plan import (
    TAILS_PLAN_WORDS, TP_BEYOND, TP_C0, TP_C1, TP_COUNT, TP_FOURTH, TP_MODE, TP_SEED, _operand, _operand_at, _operand_offset,
    put_word,
)
from core.uniform_midpoint import _uniform_midpoint
from core.words_up import TailsP

comptime _PI = UInt64(0x400921FB54442D18)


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
def dist_method_element[T: LawTable, DIST: Int, METHOD: Int](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP,
                                                             o4: TailsP, o5: TailsP, dst: TailsP):
    """Element i of method METHOD of distribution DIST, a law of the table T (core/law_table.mojo `dist_eval_of`; a law on whole
    numbers reads none of it): read the operands, evaluate, write. Slot 5 is read by the distributions with three shape parameters and loc and scale (`dist_third`), slot 0 by every method but the draw:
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
        r = dadd(from_, dmul(scale, T.ppf[DIST](_uniform_midpoint(plan[unsafe_offset=TP_SEED], i), s1, s2, s3, s4)))
        comptime if DIST == ST_MORE + LAW_VONMISES:
            # an angle, held to [-pi, pi) as SciPy's vonmises.rvs holds it: less its whole turns
            var turn = dadd(_PI, _PI)
            r = dsub(r, dmul(turn, dfloor(ddiv(dadd(r, _PI), turn))))
    elif METHOD == ST_AFFINE:
        var q = dadd(plan[unsafe_offset=TP_C0], dmul(plan[unsafe_offset=TP_C1], _operand(plan, 0, i, o0)))
        r = dist_eval_of[T, DIST, ST_PPF](q, s1, s2, loc, scale, s3, s4)
    else:
        r = dist_eval_of[T, DIST, METHOD](_operand(plan, 0, i, o0), s1, s2, loc, scale, s3, s4)
    put_word(plan, i, r, dst)
