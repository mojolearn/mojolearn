# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SHAPE PARAMETERS' NAMES OF A CONTINUOUS LAW, SciPy's (out of x_prep/stats_fit_entry.mojo unchanged, lane w1434, 2027-01-01): what
the distributions' fits and stats.fit name in their results and refusals. Text by a law's number: compiles no law. No state."""
from core.contin_d64 import (
    CONT_CAUCHY, CONT_CHI, CONT_COUNT, CONT_EXPON, CONT_EXPONPOW, CONT_EXPONWEIB, CONT_GUMBEL_L, CONT_GUMBEL_R, CONT_HALFCAUCHY,
    CONT_HALFNORM, CONT_INVGAMMA, CONT_INVGAUSS, CONT_JOHNSONSB, CONT_JOHNSONSU, CONT_LAPLACE, CONT_LOGISTIC, CONT_LOGNORM,
    CONT_MAXWELL, CONT_NCF, CONT_NCT, CONT_NCX2, CONT_PARETO, CONT_POWERLAW, CONT_RAYLEIGH, CONT_SKEWNORM, CONT_TRUNCNORM,
    CONT_UNIFORM, CONT_VONMISES,
)
from core.law_codes import (
    LAW_ALPHA, LAW_ARGUS, LAW_BETAPRIME, LAW_BURR, LAW_BURR12, LAW_CRYSTALBALL, LAW_DGAMMA, LAW_DPARETO_LOGNORM, LAW_ERLANG,
    LAW_EXPONNORM, LAW_GAUSSHYPER, LAW_GENEXPON, LAW_GENGAMMA, LAW_GENHYPERBOLIC, LAW_GENINVGAUSS, LAW_GENNORM, LAW_HALFGENNORM,
    LAW_IRWINHALL, LAW_JF_SKEW_T, LAW_KAPPA3, LAW_KAPPA4, LAW_KSONE, LAW_KSTWO, LAW_LAPLACE_ASYMMETRIC, LAW_LEVY_STABLE,
    LAW_LOGUNIFORM, LAW_MIELKE, LAW_NAKAGAMI, LAW_NORMINVGAUSS, LAW_PEARSON3, LAW_POWERLOGNORM, LAW_RECIPINVGAUSS,
    LAW_REL_BREITWIGNER, LAW_RICE, LAW_SKEWCAUCHY, LAW_STUDENTIZED_RANGE, LAW_TRAPEZOID, LAW_TRUNCEXPON, LAW_TRUNCPARETO,
    LAW_TRUNCWEIBULL_MIN, LAW_TUKEYLAMBDA, LAW_VONMISES_LINE, ST_BETA, ST_CHI2, ST_F, ST_GAMMA, ST_MORE, ST_NORM, ST_T,
)
from core.law_kinds import law_row
from core.special_tails_entry import cont_shape_count


def _is_plain(r: Int) -> Bool:
    """Row r of core/contin_d64.mojo has no shape parameter and has moments."""
    return (r == CONT_EXPON or r == CONT_UNIFORM or r == CONT_HALFNORM or r == CONT_LAPLACE or r == CONT_LOGISTIC
            or r == CONT_GUMBEL_R or r == CONT_GUMBEL_L or r == CONT_RAYLEIGH or r == CONT_MAXWELL)


def _law_shapes(r: Int) -> String:
    """The shape parameters' names of a row of core/contin_laws.mojo that has some, SciPy's, in its order."""
    if r == LAW_BETAPRIME or r == LAW_JF_SKEW_T or r == LAW_LOGUNIFORM:
        return "a b"
    if r == LAW_BURR or r == LAW_BURR12 or r == LAW_TRAPEZOID:
        return "c d"
    if r == LAW_ALPHA or r == LAW_DGAMMA or r == LAW_ERLANG or r == LAW_KAPPA3 or r == LAW_SKEWCAUCHY:
        return "a"
    if r == LAW_GENNORM or r == LAW_HALFGENNORM:
        return "beta"
    if r == LAW_RICE or r == LAW_TRUNCEXPON:
        return "b"
    if r == LAW_LAPLACE_ASYMMETRIC or r == LAW_VONMISES_LINE:
        return "kappa"
    if r == LAW_ARGUS:
        return "chi"
    if r == LAW_CRYSTALBALL:
        return "beta m"
    if r == LAW_EXPONNORM:
        return "K"
    if r == LAW_GENEXPON:
        return "a b c"
    if r == LAW_GENGAMMA:
        return "a c"
    if r == LAW_KAPPA4:
        return "h k"
    if r == LAW_MIELKE:
        return "k s"
    if r == LAW_NAKAGAMI:
        return "nu"
    if r == LAW_PEARSON3:
        return "skew"
    if r == LAW_POWERLOGNORM:
        return "c s"
    if r == LAW_RECIPINVGAUSS:
        return "mu"
    if r == LAW_REL_BREITWIGNER:
        return "rho"
    if r == LAW_TRUNCPARETO:
        return "b c"
    if r == LAW_TRUNCWEIBULL_MIN:
        return "c a b"
    if r == LAW_TUKEYLAMBDA:
        return "lam"
    if r == LAW_IRWINHALL or r == LAW_KSONE or r == LAW_KSTWO:
        return "n"
    if r == LAW_NORMINVGAUSS:
        return "a b"
    if r == LAW_GENINVGAUSS:
        return "p b"
    if r == LAW_GENHYPERBOLIC:
        return "p a b"
    if r == LAW_GAUSSHYPER:
        return "a b c z"
    if r == LAW_DPARETO_LOGNORM:
        return "u s a b"
    if r == LAW_STUDENTIZED_RANGE:
        return "k df"
    if r == LAW_LEVY_STABLE:
        return "alpha beta"
    return "c"


def _shape_names(d: Int) -> List[String]:
    """The shape parameters' names of a fitted distribution, SciPy's."""
    var r = d - ST_MORE
    var names = List[String]()
    if r >= CONT_COUNT:
        if cont_shape_count(d) == 0:
            return names^
        var words = String(_law_shapes(law_row(d)))
        for part in words.split(" "):  # small-loop(at most four names)
            names.append(String(part))
        return names^
    if d == ST_BETA or r == CONT_JOHNSONSB or r == CONT_JOHNSONSU or r == CONT_TRUNCNORM:
        names.append(String("a"))
        names.append(String("b"))
    elif r == CONT_EXPONWEIB:
        names.append(String("a"))
        names.append(String("c"))
    elif d == ST_F or r == CONT_NCF:
        names.append(String("dfn"))
        names.append(String("dfd"))
        if r == CONT_NCF:
            names.append(String("nc"))
    elif r == CONT_NCT or r == CONT_NCX2:
        names.append(String("df"))
        names.append(String("nc"))
    elif d == ST_T or d == ST_CHI2 or r == CONT_CHI:
        names.append(String("df"))
    elif d == ST_GAMMA or r == CONT_INVGAMMA or r == CONT_POWERLAW or r == CONT_SKEWNORM:
        names.append(String("a"))
    elif r == CONT_LOGNORM:
        names.append(String("s"))
    elif r == CONT_PARETO or r == CONT_EXPONPOW:
        names.append(String("b"))
    elif r == CONT_INVGAUSS:
        names.append(String("mu"))
    elif r == CONT_VONMISES:
        names.append(String("kappa"))
    elif not (d == ST_NORM or _is_plain(r) or r == CONT_CAUCHY or r == CONT_HALFCAUCHY):
        names.append(String("c"))
    return names^
