# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT IS KNOWN OF A LAW BY ITS CODE ALONE: the compile-time questions asked of a number of core/law_codes.mojo (out of that file,
lane w1434, 2027-01-01, which holds words and nothing else: its module note says why). A leaf over the codes: no law's body, so a
file that asks one is not rebuilt by an edit of a body. An edit HERE rebuilds every library that asks any of them: a question only
one group's file asks belongs in that file."""
from core.law_codes import (
    COUNT_FIRST, LAW_ALPHA, LAW_ANGLIT, LAW_ARCSINE, LAW_ARGUS, LAW_BETAPRIME, LAW_BURR, LAW_BURR12, LAW_COSINE, LAW_CRYSTALBALL,
    LAW_DGAMMA, LAW_DPARETO_LOGNORM, LAW_DWEIBULL, LAW_ERLANG, LAW_EXPONNORM, LAW_FATIGUELIFE, LAW_FOLDNORM, LAW_FURTHER_COUNT,
    LAW_GAUSSHYPER, LAW_GENEXPON, LAW_GENGAMMA, LAW_GENHALFLOGISTIC, LAW_GENHYPERBOLIC, LAW_GENINVGAUSS, LAW_GENLOGISTIC,
    LAW_GENNORM, LAW_GIBRAT, LAW_HALFGENNORM, LAW_HALFLOGISTIC, LAW_HYPSECANT, LAW_INTEGRAL_FIRST, LAW_INVWEIBULL, LAW_IRWINHALL,
    LAW_JF_SKEW_T, LAW_KAPPA3, LAW_KAPPA4, LAW_KSONE, LAW_KSTWO, LAW_KSTWOBIGN, LAW_LANDAU, LAW_LAPLACE_ASYMMETRIC, LAW_LATER,
    LAW_LEVY, LAW_LEVY_L, LAW_LEVY_STABLE, LAW_LOGUNIFORM, LAW_LOMAX, LAW_MIELKE, LAW_MOYAL, LAW_NAKAGAMI, LAW_NCF, LAW_NCT, LAW_NCX2,
    LAW_NORMINVGAUSS, LAW_PEARSON3, LAW_POWERLOGNORM, LAW_POWERNORM, LAW_RDIST, LAW_RECIPINVGAUSS, LAW_REL_BREITWIGNER, LAW_RICE,
    LAW_SEMICIRCULAR, LAW_SKEWCAUCHY, LAW_STUDENTIZED_RANGE, LAW_TRAPEZOID, LAW_TRUNCEXPON, LAW_TRUNCNORM, LAW_TRUNCPARETO,
    LAW_TRUNCWEIBULL_MIN, LAW_TUKEYLAMBDA, LAW_VONMISES, LAW_VONMISES_LINE, LAW_WALD, LAW_WRAPCAUCHY, ST_CONTINUOUS, ST_DISC_LAST,
    ST_DISC_MORE, ST_LATER, ST_LAWS_LAST, ST_MORE, ST_NCH_FISHER, ST_NCH_WALLENIUS,
)

# ================================================================ a distribution's code


@always_inline
def dist_discrete(dist: Int) -> Bool:
    """Distribution code `dist` is a discrete one (compile time, or once per call)."""
    return ((dist >= ST_CONTINUOUS and dist < ST_MORE) or (dist >= ST_DISC_MORE and dist < ST_LAWS_LAST)
            or (dist >= ST_DISC_LAST and dist < ST_LATER))


def disc_row(dist: Int) -> Int:
    """(compile time, or once per call) core/discrete_d64.mojo's row of a discrete distribution's code below ST_LAWS_LAST."""
    return dist - ST_CONTINUOUS if dist < ST_MORE else dist - ST_DISC_MORE + COUNT_FIRST


def law_row(dist: Int) -> Int:
    """(compile time, or once per call) The row number of a further continuous distribution's code."""
    if dist >= ST_LATER:
        return dist - ST_LATER + LAW_LATER
    return dist - ST_MORE if dist < ST_DISC_MORE else dist - ST_LAWS_LAST + LAW_INTEGRAL_FIRST


def law_code(row: Int) -> Int:
    """(compile time, or once per call) The distribution code of a row number: `law_row` turned round."""
    if row >= LAW_LATER:
        return row - LAW_LATER + ST_LATER
    return row + ST_MORE if row < LAW_INTEGRAL_FIRST else row - LAW_INTEGRAL_FIRST + ST_LAWS_LAST


def is_further_law(dist: Int) -> Bool:
    """(compile time, or once per call) A continuous distribution of the rows' numbering (`law_row`)."""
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


# ================================================================ a law's row number


@always_inline
def _is_plain_law(dist: Int) -> Bool:
    """(compile time, or once per call) A row from LAW_ALPHA on with no shape parameter."""
    return (dist == LAW_ANGLIT or dist == LAW_ARCSINE or dist == LAW_COSINE or dist == LAW_GIBRAT
            or dist == LAW_HALFLOGISTIC or dist == LAW_HYPSECANT or dist == LAW_KSTWOBIGN or dist == LAW_LEVY
            or dist == LAW_LEVY_L or dist == LAW_MOYAL or dist == LAW_SEMICIRCULAR or dist == LAW_WALD
            or dist == LAW_LANDAU)


def law_shape_count(dist: Int) -> Int:
    """The shape parameters of row `dist`, from LAW_ALPHA on (once per call)."""
    if _is_plain_law(dist):
        return 0
    if law_fourth(dist):
        return 4
    if dist == LAW_GENEXPON or dist == LAW_TRUNCWEIBULL_MIN or dist == LAW_GENHYPERBOLIC:
        return 3
    if (dist == LAW_NORMINVGAUSS or dist == LAW_GENINVGAUSS or dist == LAW_STUDENTIZED_RANGE
            or dist == LAW_LEVY_STABLE):
        return 2
    if (dist == LAW_BETAPRIME or dist == LAW_BURR or dist == LAW_BURR12 or dist == LAW_CRYSTALBALL or dist == LAW_GENGAMMA
            or dist == LAW_JF_SKEW_T or dist == LAW_KAPPA4 or dist == LAW_LOGUNIFORM or dist == LAW_MIELKE
            or dist == LAW_POWERLOGNORM or dist == LAW_TRAPEZOID or dist == LAW_TRUNCPARETO):
        return 2
    return 1


@always_inline
def law_third(dist: Int) -> Bool:
    """(compile time, or once per call) The row reads a third word: ncf's nc, genexpon's c, truncweibull_min's b, genhyperbolic's b, the
    third of a law with four, levy_stable's parameterization."""
    return (dist == LAW_NCF or dist == LAW_GENEXPON or dist == LAW_TRUNCWEIBULL_MIN or dist == LAW_GENHYPERBOLIC
            or dist == LAW_LEVY_STABLE or law_fourth(dist))


@always_inline
def law_fourth(dist: Int) -> Bool:
    """(compile time, or once per call) The row has a fourth shape parameter: gausshyper's z, dpareto_lognorm's b."""
    return dist == LAW_GAUSSHYPER or dist == LAW_DPARETO_LOGNORM


def _side(dist: Int) -> Int:
    """(compile time) 1: the upper tail is e^-E; -1: the lower tail is; 0: no law of this family."""
    if (dist == LAW_BURR12 or dist == LAW_LOMAX or dist == LAW_HALFLOGISTIC or dist == LAW_GENHALFLOGISTIC
            or dist == LAW_POWERNORM or dist == LAW_POWERLOGNORM or dist == LAW_GENEXPON):
        return 1
    if (dist == LAW_BURR or dist == LAW_MIELKE or dist == LAW_GENLOGISTIC or dist == LAW_INVWEIBULL or dist == LAW_KAPPA3
            or dist == LAW_KAPPA4):
        return -1
    return 0


def _is_cut(dist: Int) -> Bool:
    return dist == LAW_TRUNCEXPON or dist == LAW_TRUNCPARETO or dist == LAW_TRUNCWEIBULL_MIN


def _is_gamma_map(dist: Int) -> Bool:
    return (dist == LAW_ERLANG or dist == LAW_GENGAMMA or dist == LAW_NAKAGAMI or dist == LAW_HALFGENNORM
            or dist == LAW_PEARSON3)


def _is_gamma_power(dist: Int) -> Bool:
    """(compile time) The gamma law's value is a power of |x|: with the small shape 1 / beta or a, much of the law's mass lies where
    that power has left the float64 range while x has not (lane w831: halfgennorm(1000).cdf(0.4) was 0 for 0.4)."""
    return dist == LAW_GENGAMMA or dist == LAW_NAKAGAMI or dist == LAW_HALFGENNORM or dist == LAW_GENNORM


def _is_round(dist: Int) -> Bool:
    """(compile time) The laws with a density (1 - x^2)^(a - 1) on [-1, 1]: rdist, a = c / 2, and semicircular, a = 3/2."""
    return dist == LAW_RDIST or dist == LAW_SEMICIRCULAR


def _is_two_sided(dist: Int) -> Bool:
    return dist == LAW_DGAMMA or dist == LAW_DWEIBULL or dist == LAW_GENNORM


def _is_by_sides(dist: Int) -> Bool:
    """(compile time) The laws whose quantile is formed at a lower and at an upper tail of at most a half (`by_lower`,
    `by_upper` of the halves of the maps)."""
    return (dist == LAW_ALPHA or dist == LAW_CRYSTALBALL or dist == LAW_COSINE or dist == LAW_HYPSECANT
            or dist == LAW_LAPLACE_ASYMMETRIC or dist == LAW_SKEWCAUCHY or dist == LAW_TUKEYLAMBDA
            or dist == LAW_WRAPCAUCHY)


def _is_solved(dist: Int) -> Bool:
    """(compile time) The maps whose quantile is solved from their own tail (core/law_maps.mojo `_law_solve`)."""
    return dist == LAW_EXPONNORM or dist == LAW_FOLDNORM or dist == LAW_KSTWOBIGN or dist == LAW_REL_BREITWIGNER


def _tail_is_a_logarithm(dist: Int) -> Bool:
    """(compile time) The integral's own form is the logarithm of the tail (`_integral_log_tail`)."""
    return (dist == LAW_NORMINVGAUSS or dist == LAW_GENINVGAUSS or dist == LAW_GENHYPERBOLIC or dist == LAW_GAUSSHYPER
            or dist == LAW_DPARETO_LOGNORM or dist == LAW_STUDENTIZED_RANGE)


def _one_site(dist: Int) -> Bool:
    """(compile time) The laws whose tail an Apple kernel holds once with the side a run-time word (core/contin_d64.mojo's module
    note, ONE SITE): the integrals; rice, whose tail is ncx2's; and (lane w953 round 5) the two-sided laws (dgamma, dweibull,
    gennorm: `_two_sided_side`) and argus (`_argus_side`)."""
    return dist >= LAW_INTEGRAL_FIRST or dist == LAW_RICE or _is_two_sided(dist) or dist == LAW_ARGUS


def law_tail_is_log(dist: Int) -> Bool:
    """(compile time) The laws whose tail is formed as its logarithm: a caller in an Apple kernel that reads tails and their
    logarithms holds the integral once (`law_tail_or_log`; x_prep/stats_censored.mojo, audit w953c)."""
    return _tail_is_a_logarithm(dist)


def law_far_is_tail(dist: Int) -> Bool:
    """(compile time) The laws of `law_log_is_of_tail` whose far logarithm reads the parts its tail is made of: a caller in an Apple
    kernel that reads both holds them once (`law_tail_far`). pearson3 too (lane w961: the gamma law and its expansion,
    `_gamma_tail_far`)."""
    return dist == LAW_KSTWO or dist == LAW_PEARSON3


def law_log_is_of_tail(dist: Int) -> Bool:
    """(compile time) The laws whose logarithm is read from the tail's value (`law_log_of_tail`): a caller in an Apple kernel that
    reads both holds the tail once (x_prep/stats_censored.mojo; the laws read by asks are `law_has_asks`')."""
    return (dist == LAW_NCX2 or dist == LAW_PEARSON3 or (_one_site(dist) and not _tail_is_a_logarithm(dist))
            or _log_is_of_own(dist))


def _log_is_of_own(dist: Int) -> Bool:
    """(compile time) The rows that `law_log_tail`'s last branch answers, dweibull's apart: the tail's own logarithm up to one half,
    log1p of the other tail above, `_far_log_tail` below 1e-300 (audit w953b)."""
    if dist < LAW_FURTHER_COUNT or dist >= LAW_INTEGRAL_FIRST or _side(dist) != 0 or _is_gamma_map(dist) or _is_cut(dist):
        return False
    if law_has_asks(dist) or dist == LAW_RICE or dist == LAW_DWEIBULL:
        return False
    if dist == LAW_GIBRAT or dist == LAW_WALD or dist == LAW_RECIPINVGAUSS or dist == LAW_FATIGUELIFE:
        return False
    return not (dist == LAW_EXPONNORM or dist == LAW_LEVY or dist == LAW_LEVY_L or dist == LAW_MOYAL)


def _log_by_row(dist: Int, upper: Bool) -> Bool:
    """(compile time) The maps that form the logarithm of that tail by a statement of their own (`log_inside` of the halves of the
    maps), in place of the logarithm of the tail's value: the odds and the powers of 1 - x^2 (one incomplete beta), the laws
    that are one of the first 36 at another point, the cut hazards, fatiguelife, and one side each of exponnorm, levy, levy_l
    and moyal."""
    if dist == LAW_EXPONNORM or dist == LAW_LEVY or dist == LAW_MOYAL:
        return not upper
    if dist == LAW_LEVY_L:
        return upper
    return (dist == LAW_BETAPRIME or dist == LAW_JF_SKEW_T or _is_round(dist) or _is_cut(dist) or dist == LAW_GIBRAT
            or dist == LAW_WALD or dist == LAW_RECIPINVGAUSS or dist == LAW_FATIGUELIFE or dist == LAW_VONMISES_LINE)


def _far_is_even(dist: Int) -> Bool:
    """(compile time) The laws whose `_far_log_tail` is one statement for both sides (the tail beyond |x|): a caller with the side a
    run-time word names it once (lane w953 round 5: dgamma's and gennorm's censored kernels held the gamma law's logarithm twice)."""
    return (dist == LAW_HYPSECANT or dist == LAW_VONMISES_LINE or dist == LAW_DGAMMA or dist == LAW_GENNORM
            or dist == LAW_TUKEYLAMBDA)


def law_has_asks(dist: Int) -> Bool:
    """(compile time) The further laws whose reads in an Apple kernel are the asks D_BETA_VALUE, D_BETA_FAR (and D_BETA_FRONT, the density,
    of ncf and the stable laws) at one site (`LawTable.beta_ask`): those that hold the incomplete beta, ncf (core/contin_d64.mojo
    `cont_has_asks`), betaprime, jf_skew_t, rdist and semicircular (audit w953b); nct, whose tails are one integral; and (lane
    w1002) levy_stable and landau, whose tail, far logarithm and density share one integral (`law_has_beta` until then)."""
    return (dist == LAW_NCT or dist == LAW_NCF or dist == LAW_BETAPRIME or dist == LAW_JF_SKEW_T or _is_round(dist)
            or law_is_stable(dist))


def law_is_stable(dist: Int) -> Bool:
    """(compile time) levy_stable, and landau, its law at alpha = beta = 1."""
    return dist == LAW_LEVY_STABLE or dist == LAW_LANDAU


def law_has_site(dist: Int) -> Bool:
    """(compile time) The laws whose reads in an Apple kernel are the asks of `law_site_ask` (lane w953 round 5): von Mises (the
    wrapped law and the one on [-pi, pi]), truncnorm and exponnorm. Each read of such a law named a large routine again (I_0, some
    438,000 instructions a site; the normal mass, 182,000; exponnorm's lower tail, 362,000)."""
    return dist == LAW_VONMISES or dist == LAW_VONMISES_LINE or dist == LAW_TRUNCNORM or dist == LAW_EXPONNORM


def law_has_word(dist: Int) -> Bool:
    """(compile time) Those of them whose tails read a word of the shapes alone that the log density's constant is made of too
    (`law_word`): a caller forms it once for both."""
    return dist == LAW_VONMISES or dist == LAW_VONMISES_LINE or dist == LAW_TRUNCNORM


def _by_log(dist: Int) -> Bool:
    """(compile time) `_tail_by` and `_logpdf_by` read log x for x, and the density of log X (lane w867): at a small b most of
    dpareto_lognorm lies where x has left the float64 range, and its lower quantiles there were the least float64 above 0."""
    return dist == LAW_DPARETO_LOGNORM


#: the variable w of `integral_place` (core/law_last.mojo), by the support
comptime _PLACE_SINH = 0  # the real line: sinh w
comptime _PLACE_EXP = 1   # above 0: e^w
comptime _PLACE_ODDS = 2  # between two ends: lower + (upper - lower) / (1 + e^-w)


def _place_of(dist: Int) -> Int:
    """(compile time) The variable of a row from LAW_INTEGRAL_FIRST on."""
    if dist == LAW_IRWINHALL or dist == LAW_KSONE or dist == LAW_KSTWO or dist == LAW_GAUSSHYPER:
        return _PLACE_ODDS
    if dist == LAW_GENINVGAUSS or dist == LAW_DPARETO_LOGNORM or dist == LAW_STUDENTIZED_RANGE:
        return _PLACE_EXP
    return _PLACE_SINH


def is_power_law(dist: Int) -> Bool:
    """(compile time) The law is a power of a base law (`law_log_quantile`): at a large power x stands next to 1."""
    return (dist == LAW_BURR or dist == LAW_MIELKE or dist == LAW_BURR12 or dist == LAW_INVWEIBULL or dist == LAW_KAPPA3
            or dist == LAW_GENGAMMA or dist == LAW_NAKAGAMI)
