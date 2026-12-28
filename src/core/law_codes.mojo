# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAWS' CODES, AND WHAT IS KNOWN OF A LAW BY ITS CODE ALONE (out of core/contin_laws.mojo and core/special_tails_eval.mojo, lane
w969, 2026-12-27, which import them back): the row numbers LAW_*, the distribution codes ST_* and the methods', and the
compile-time questions asked of a number. A leaf: words and predicates, no law's body and no import, so a file that names a law
is not rebuilt by an edit of one.

THE GROUPS (core/prep_stage_words.mojo LAW_CODE_* states the same cuts for the stages' op words). A law's bodies stand in the file
of its group, and the stages and kernels of a group's rows compile that file and no other group's (x_prep/launch_laws.mojo):
    0 ..  12  norm .. gamma and the seven first laws on whole numbers     core/law_six.mojo
   13 ..  48  core/contin_d64.mojo's 36                                   core/law_further.mojo
   49 ..  76  LAW_ALPHA .. LAW_JF_SKEW_T, 28 maps                         core/law_maps_first.mojo
   77 .. 104  LAW_KAPPA3 .. LAW_WRAPCAUCHY, 28 maps                       core/law_maps_more.mojo
  105 .. 129  the further laws on whole numbers, LAW_IRWINHALL .. LAW_LEVY_STABLE, poisson_binom and the two noncentral
              hypergeometric laws                                         core/law_last.mojo
The numbers core/contin_d64.mojo and core/discrete_d64.mojo give their own rows are written here a second time, so that this file
imports neither; core/law_further.mojo, core/law_six.mojo and core/law_last.mojo hold them equal at compile time."""

#: core/contin_d64.mojo's CONT_COUNT, and those of its rows a predicate below names
comptime LAW_FURTHER_COUNT = 36
comptime LAW_TRUNCNORM = 18
comptime LAW_VONMISES = 29
comptime LAW_NCT = 30
comptime LAW_NCX2 = 31
comptime LAW_NCF = 32

#: the rows after core/contin_d64.mojo's (scipy.stats' name, its shape parameters in SciPy's order)
comptime LAW_ALPHA = LAW_FURTHER_COUNT          # a
comptime LAW_ANGLIT = LAW_FURTHER_COUNT + 1
comptime LAW_ARCSINE = LAW_FURTHER_COUNT + 2
comptime LAW_ARGUS = LAW_FURTHER_COUNT + 3      # chi
comptime LAW_BETAPRIME = LAW_FURTHER_COUNT + 4  # a, b
comptime LAW_BRADFORD = LAW_FURTHER_COUNT + 5   # c
comptime LAW_BURR = LAW_FURTHER_COUNT + 6       # c, d
comptime LAW_BURR12 = LAW_FURTHER_COUNT + 7     # c, d
comptime LAW_COSINE = LAW_FURTHER_COUNT + 8
comptime LAW_CRYSTALBALL = LAW_FURTHER_COUNT + 9        # beta, m
comptime LAW_DGAMMA = LAW_FURTHER_COUNT + 10    # a
comptime LAW_DWEIBULL = LAW_FURTHER_COUNT + 11  # c
comptime LAW_ERLANG = LAW_FURTHER_COUNT + 12    # a
comptime LAW_EXPONNORM = LAW_FURTHER_COUNT + 13         # K
comptime LAW_FATIGUELIFE = LAW_FURTHER_COUNT + 14       # c
comptime LAW_FOLDCAUCHY = LAW_FURTHER_COUNT + 15        # c
comptime LAW_FOLDNORM = LAW_FURTHER_COUNT + 16  # c
comptime LAW_GENEXPON = LAW_FURTHER_COUNT + 17  # a, b, c
comptime LAW_GENGAMMA = LAW_FURTHER_COUNT + 18  # a, c
comptime LAW_GENHALFLOGISTIC = LAW_FURTHER_COUNT + 19   # c
comptime LAW_GENLOGISTIC = LAW_FURTHER_COUNT + 20       # c
comptime LAW_GENNORM = LAW_FURTHER_COUNT + 21   # beta
comptime LAW_GIBRAT = LAW_FURTHER_COUNT + 22
comptime LAW_HALFGENNORM = LAW_FURTHER_COUNT + 23       # beta
comptime LAW_HALFLOGISTIC = LAW_FURTHER_COUNT + 24
comptime LAW_HYPSECANT = LAW_FURTHER_COUNT + 25
comptime LAW_INVWEIBULL = LAW_FURTHER_COUNT + 26        # c
comptime LAW_JF_SKEW_T = LAW_FURTHER_COUNT + 27         # a, b
comptime LAW_KAPPA3 = LAW_FURTHER_COUNT + 28    # a
comptime LAW_KAPPA4 = LAW_FURTHER_COUNT + 29    # h, k
comptime LAW_KSTWOBIGN = LAW_FURTHER_COUNT + 30
comptime LAW_LAPLACE_ASYMMETRIC = LAW_FURTHER_COUNT + 31        # kappa
comptime LAW_LEVY = LAW_FURTHER_COUNT + 32
comptime LAW_LEVY_L = LAW_FURTHER_COUNT + 33
comptime LAW_LOGUNIFORM = LAW_FURTHER_COUNT + 34        # a, b
comptime LAW_LOMAX = LAW_FURTHER_COUNT + 35     # c
comptime LAW_MIELKE = LAW_FURTHER_COUNT + 36    # k, s
comptime LAW_MOYAL = LAW_FURTHER_COUNT + 37
comptime LAW_NAKAGAMI = LAW_FURTHER_COUNT + 38  # nu
comptime LAW_PEARSON3 = LAW_FURTHER_COUNT + 39  # skew
comptime LAW_POWERLOGNORM = LAW_FURTHER_COUNT + 40      # c, s
comptime LAW_POWERNORM = LAW_FURTHER_COUNT + 41         # c
comptime LAW_RDIST = LAW_FURTHER_COUNT + 42     # c
comptime LAW_RECIPINVGAUSS = LAW_FURTHER_COUNT + 43     # mu
comptime LAW_REL_BREITWIGNER = LAW_FURTHER_COUNT + 44   # rho
comptime LAW_RICE = LAW_FURTHER_COUNT + 45      # b
comptime LAW_SEMICIRCULAR = LAW_FURTHER_COUNT + 46
comptime LAW_SKEWCAUCHY = LAW_FURTHER_COUNT + 47        # a
comptime LAW_TRAPEZOID = LAW_FURTHER_COUNT + 48         # c, d
comptime LAW_TRUNCEXPON = LAW_FURTHER_COUNT + 49        # b
comptime LAW_TRUNCPARETO = LAW_FURTHER_COUNT + 50       # b, c
comptime LAW_TRUNCWEIBULL_MIN = LAW_FURTHER_COUNT + 51  # c, a, b
comptime LAW_TUKEYLAMBDA = LAW_FURTHER_COUNT + 52       # lam
comptime LAW_VONMISES_LINE = LAW_FURTHER_COUNT + 53     # kappa
comptime LAW_WALD = LAW_FURTHER_COUNT + 54
comptime LAW_WRAPCAUCHY = LAW_FURTHER_COUNT + 55        # c
#: (lane w808) the rows whose tails are an integral or a finite sum, their bodies core/contin_laws_integral.mojo's. They stand
#: after the discrete laws in the tables' codes (`law_row`), so no earlier law's code moved.
comptime LAW_INTEGRAL_FIRST = LAW_FURTHER_COUNT + 56
comptime LAW_IRWINHALL = LAW_INTEGRAL_FIRST          # n
comptime LAW_KSONE = LAW_INTEGRAL_FIRST + 1          # n
comptime LAW_KSTWO = LAW_INTEGRAL_FIRST + 2          # n
comptime LAW_LANDAU = LAW_INTEGRAL_FIRST + 3
comptime LAW_NORMINVGAUSS = LAW_INTEGRAL_FIRST + 4   # a, b
comptime LAW_GENINVGAUSS = LAW_INTEGRAL_FIRST + 5    # p, b
comptime LAW_GENHYPERBOLIC = LAW_INTEGRAL_FIRST + 6  # p, a, b
comptime LAW_GAUSSHYPER = LAW_INTEGRAL_FIRST + 7     # a, b, c, z
comptime LAW_DPARETO_LOGNORM = LAW_INTEGRAL_FIRST + 8        # u, s, a, b
comptime LAW_STUDENTIZED_RANGE = LAW_INTEGRAL_FIRST + 9      # k, df
comptime LAW_LEVY_STABLE = LAW_INTEGRAL_FIRST + 10   # alpha, beta; its third word: 0 Nolan's S1 parameterization, 1 S0
comptime LAW_COUNT = LAW_INTEGRAL_FIRST + 11

#: core/discrete_d64.mojo's DISC_FIRST and DISC_COUNT: its rows below the first are the seven that stand among the first codes
comptime COUNT_FIRST = 7
comptime COUNT_ROWS = 18

#: THE DISTRIBUTIONS' CODES, by which every table and stage names a law
comptime ST_NORM = 0
comptime ST_T = 1
comptime ST_CHI2 = 2
comptime ST_F = 3
comptime ST_BETA = 4
comptime ST_GAMMA = 5
#: the first continuous distributions are codes 0 .. ST_CONTINUOUS - 1 (the further ones ST_MORE ..)
comptime ST_CONTINUOUS = 6
#: lane w731: the discrete distributions, ST_CONTINUOUS + core/discrete_d64.mojo's row (their body)
comptime ST_BINOM = ST_CONTINUOUS
comptime ST_BERNOULLI = ST_CONTINUOUS + 1
comptime ST_POISSON = ST_CONTINUOUS + 2
comptime ST_GEOM = ST_CONTINUOUS + 3
comptime ST_NBINOM = ST_CONTINUOUS + 4
comptime ST_HYPERGEOM = ST_CONTINUOUS + 5
comptime ST_RANDINT = ST_CONTINUOUS + 6
#: lanes w745, w803: the further continuous distributions, ST_MORE + the row (the rows below LAW_FURTHER_COUNT are
#: core/contin_d64.mojo's)
comptime ST_MORE = ST_CONTINUOUS + COUNT_FIRST
#: lane w803: the further discrete distributions, ST_DISC_MORE + core/discrete_d64.mojo's row less its DISC_FIRST
comptime ST_DISC_MORE = ST_MORE + LAW_INTEGRAL_FIRST
#: lane w808: the rows from LAW_INTEGRAL_FIRST on (irwinhall .. levy_stable), after them poisson_binom (its
#: parameter is a list) and the two noncentral hypergeometric laws (four shape parameters: M, n, N, odds)
comptime ST_LAWS_LAST = ST_DISC_MORE + COUNT_ROWS - COUNT_FIRST
comptime ST_LEVY_STABLE = ST_LAWS_LAST + LAW_LEVY_STABLE - LAW_INTEGRAL_FIRST
comptime ST_STUDENTIZED_RANGE = ST_LAWS_LAST + LAW_STUDENTIZED_RANGE - LAW_INTEGRAL_FIRST
comptime ST_DISC_LAST = ST_LAWS_LAST + LAW_COUNT - LAW_INTEGRAL_FIRST
comptime ST_POISSON_BINOM = ST_DISC_LAST
comptime ST_NCH_FISHER = ST_DISC_LAST + 1
comptime ST_NCH_WALLENIUS = ST_DISC_LAST + 2
comptime ST_DIST_COUNT = ST_DISC_LAST + 3
#: the first codes of the two halves of the maps
comptime ST_MAPS = ST_MORE + LAW_FURTHER_COUNT
comptime ST_MAPS_MORE = ST_MORE + LAW_KAPPA3

#: THE METHODS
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


# ================================================================ a distribution's code


@always_inline
def dist_discrete(dist: Int) -> Bool:
    """Distribution code `dist` is a discrete one (compile time, or once per call)."""
    return ((dist >= ST_CONTINUOUS and dist < ST_MORE) or (dist >= ST_DISC_MORE and dist < ST_LAWS_LAST)
            or dist >= ST_DISC_LAST)


def disc_row(dist: Int) -> Int:
    """(compile time, or once per call) core/discrete_d64.mojo's row of a discrete distribution's code below ST_LAWS_LAST."""
    return dist - ST_CONTINUOUS if dist < ST_MORE else dist - ST_DISC_MORE + COUNT_FIRST


def law_row(dist: Int) -> Int:
    """(compile time, or once per call) The row number of a further continuous distribution's code."""
    return dist - ST_MORE if dist < ST_DISC_MORE else dist - ST_LAWS_LAST + LAW_INTEGRAL_FIRST


def law_code(row: Int) -> Int:
    """(compile time, or once per call) The distribution code of a row number: `law_row` turned round."""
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
