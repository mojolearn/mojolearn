# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""EVERY FURTHER CONTINUOUS LAW BY ONE ROW NUMBER (lane w803, 2026-12-23): rows 0 .. CONT_COUNT - 1 are core/contin_d64.mojo's,
rows LAW_ALPHA .. LAW_WRAPCAUCHY 56 laws of scipy.stats that are maps of another, rows LAW_INTEGRAL_FIRST on the laws whose tails
are an integral. The `law_*` functions (support, tails, density, quantile) are what the moments, the summaries and the checks call;
for each row the function of the group that holds the law, chosen at compile time.

WHERE THE BODIES STAND (lane w969, 2026-12-27; until then they were all here). The numbers: core/law_codes.mojo; the
questions asked of one: core/law_kinds.mojo. A group's laws: core/law_further.mojo (over core/contin_d64.mojo), core/law_maps.mojo with core/law_gamma.mojo and
its two halves core/law_maps_first.mojo and core/law_maps_more.mojo, core/law_last.mojo (over core/contin_laws_integral.mojo); each
the table of its group (core/law_table.mojo `LawTable`), and all of them core/law_all.mojo `AllLaws`. THIS FILE COMPILES EVERY
GROUP: a stage of a law's row takes the table of its group and never imports it, so an edit of a law rebuilds the units of its
group's rows and no other's.

THE LAWS ARE MAPS of a law whose tails the library has, one row in the map and one in its inverse:
  the hazard E   upper tail e^-E (`_side` 1): burr12 d log(1 + x^c), lomax c log(1 + x), halflogistic log((1 + e^x) / 2),
                 genhalflogistic the same at -log(1 - c x) / c, powernorm -c log Phi(-x), powerlognorm the same at log(x) / s,
                 genexpon (a + b) x + b expm1(-c x) / c;
                 lower tail e^-E (-1): burr d log(1 + x^-c), mielke burr's at c = s, d = k / s, genlogistic c log(1 + e^-x),
                 invweibull x^-c, kappa3 log(1 + a x^-a) / a, kappa4 -log(1 - h t) / h, t = (1 - k x)^(1 / k)
  a hazard cut   truncexpon, truncpareto, truncweibull_min: e runs over [0, T] and the tails are expm1(-e) / expm1(-T) and
  to [0, T]      e^-e expm1(-(T - e)) / expm1(-T), T - e formed from the upper end
  uniform        loguniform log(x / a) / log(b / a), bradford log(1 + c x) / log(1 + c)
  normal         fatiguelife 2 sinh(log(x) / 2) / c, levy and levy_l 1 / sqrt x, moyal e^(-x / 2) (both tails of |Z|)
  gamma          erlang x, gengamma x^c, nakagami nu x^2, halfgennorm x^beta, pearson3 4 / skew^2 + 2 x / skew, argus
                 chi^2 (1 - x^2) / 2 of the gamma law cut at chi^2 / 2; dgamma, gennorm (|x|^beta) and dweibull two-sided
  beta           arcsine (closed by the sine), semicircular and rdist 1 - x^2 (half the tail at c / 2, 1 / 2), betaprime
                 x / (1 + x), jf_skew_t betaprime's at e^(2 asinh(x / sqrt(a + b)))
  one of the     gibrat (lognorm at s = 1), wald (invgauss at mu = 1), vonmises_line (vonmises on [-pi, pi]), recipinvgauss
  first 36       (invgauss at 1 / x), rice (ncx2 at x^2, two degrees of freedom)
  their own      alpha (a normal law cut at a, of a - 1 / x), anglit, cosine, crystalball, exponnorm, foldcauchy, foldnorm,
                 hypsecant, kstwobign, laplace_asymmetric, rel_breitwigner, skewcauchy, trapezoid, tukeylambda, wrapcauchy
Each tail is formed on its own side, so a small one keeps its digits (exponnorm's lower tail, a difference in every closed
form, as an integral of a positive function where the difference would lose digits). A quantile is the map's inverse; exponnorm, foldnorm, kstwobign and rel_breitwigner solve their own
tail (`_law_solve`), cosine, genexpon and tukeylambda one equation by a monotone Newton iteration.

THE METHODS follow scipy.stats.rv_continuous 1.18. Where SciPy's formula and the mathematics part, the mathematics is
answered (each at its row): an infinite density at an end of the support is +inf.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel.
"""
from core.d64_words import D64, D64_ZERO
from core.law_all import AllLaws
from core.law_codes import (  # the numbers, for this file's importers
    LAW_ALPHA, LAW_ANGLIT, LAW_ARCSINE, LAW_ARGUS, LAW_BETAPRIME, LAW_BRADFORD, LAW_BURR, LAW_BURR12, LAW_COSINE, LAW_COUNT,
    LAW_CRYSTALBALL, LAW_DGAMMA, LAW_DPARETO_LOGNORM, LAW_DWEIBULL, LAW_ERLANG, LAW_EXPONNORM, LAW_FATIGUELIFE, LAW_FOLDCAUCHY,
    LAW_FOLDNORM, LAW_GAUSSHYPER, LAW_GENEXPON, LAW_GENGAMMA, LAW_GENHALFLOGISTIC, LAW_GENHYPERBOLIC, LAW_GENINVGAUSS,
    LAW_GENLOGISTIC, LAW_GENNORM, LAW_GIBRAT, LAW_HALFGENNORM, LAW_HALFLOGISTIC, LAW_HYPSECANT, LAW_INTEGRAL_FIRST, LAW_INVWEIBULL,
    LAW_IRWINHALL, LAW_JF_SKEW_T, LAW_KAPPA3, LAW_KAPPA4, LAW_KSONE, LAW_KSTWO, LAW_KSTWOBIGN, LAW_LANDAU, LAW_LAPLACE_ASYMMETRIC,
    LAW_LEVY, LAW_LEVY_L, LAW_LEVY_STABLE, LAW_LOGUNIFORM, LAW_LOMAX, LAW_MIELKE, LAW_MOYAL, LAW_NAKAGAMI, LAW_NORMINVGAUSS,
    LAW_PEARSON3, LAW_POWERLOGNORM, LAW_POWERNORM, LAW_RDIST, LAW_RECIPINVGAUSS, LAW_REL_BREITWIGNER, LAW_RICE, LAW_SEMICIRCULAR,
    LAW_SKEWCAUCHY, LAW_STUDENTIZED_RANGE, LAW_TRAPEZOID, LAW_TRUNCEXPON, LAW_TRUNCPARETO, LAW_TRUNCWEIBULL_MIN, LAW_TUKEYLAMBDA,
    LAW_VONMISES_LINE, LAW_WALD, LAW_WRAPCAUCHY,
)
from core.law_kinds import is_power_law, law_code, law_has_word
# the pieces of single laws that the moments (core/contin_laws_moments.mojo) read
from core.law_last import integral_place
from core.law_maps import law_log_quantile
from core.law_maps_first import _crystal_tail_mass, _crystal_whole, _exponnorm_part
from core.law_maps_more import _trapezoid_height, breit_entropy, breit_mean, breit_var
from core.law_words import _PEARSON_NORMAL, _burr_shapes


@always_inline
def law_lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The lower end of the standardized support."""
    return AllLaws.lower[law_code(DIST)](s1, s2, s3)


@always_inline
def law_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The upper end of the standardized support."""
    return AllLaws.upper[law_code(DIST)](s1, s2, s3)


@always_inline
def law_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """log P(X <= x) or log P(X > x): the map's own logarithm where it has one, else the logarithm of the tail up to one half
    and log1p of the other tail above."""
    return AllLaws.log_tail[law_code(DIST), not UPPER](x, s1, s2, s3, s4)


@always_inline
def law_log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """What the shape parameters alone put into the log density (`cont_log_shape`), 0 for a law that has no such word."""
    return AllLaws.log_shape[law_code(DIST)](s1, s2, s3, s4)


@always_inline
def law_logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64 = D64_ZERO) -> D64:
    """The log density of the standardized law, with `law_log_shape` of the parameters given; -inf outside the support and at an
    infinite x."""
    return AllLaws.logpdf_at[law_code(DIST)](x, s1, s2, s3, shape, s4)


@always_inline
def law_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """x whose lower tail (or, for UPPER, whose upper tail) is q, 0 < q < 1: the complement 1 - q is formed only where it is
    exact (q >= 1/2) or through log1p."""
    comptime if UPPER:
        return AllLaws.isf[law_code(DIST)](q, s1, s2, s3, s4)
    else:
        return AllLaws.ppf[law_code(DIST)](q, s1, s2, s3, s4)


@always_inline
def law_word[DIST: Int](s1: D64, s2: D64) -> D64:
    """The word of a law of `law_has_word`: von Mises' integral over half a turn (pi I_0(kappa) e^-kappa), truncnorm's mass over the
    density at the point nearest 0. `law_log_shape`'s own first statement."""
    return AllLaws.word[law_code(DIST)](s1, s2)


@always_inline
def law_shape_of_word[DIST: Int](word: D64) -> D64:
    """`law_log_shape` of a law of `law_has_word` from its `law_word`: the rest of `cont_log_shape`'s statement."""
    return AllLaws.shape_of_word[law_code(DIST)](word)
