# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LAW'S STANDARDIZED READS BY ITS CODE ALONE (out of core/special_tails_eval.mojo unchanged, lane w1434, 2027-01-01): domain,
support, both tails and both quantiles of distribution DIST, whichever group holds it (core/law_all.mojo `AllLaws`). THIS FILE
COMPILES EVERY LAW: it is for the units that hold every one (the summaries, core/stats_dist_eval.mojo; the fits,
x_prep/stats_fit_entry.mojo). A file that serves one range of the laws takes that range's table instead (core/law_table.mojo).

Each is an inlined call and folds away. No state."""
from core.d64_words import D64, D64_ZERO
from core.law_all import AllLaws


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
