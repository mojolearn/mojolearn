# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATORS OF THE FIRST AND THE TOTAL SOBOL' INDEX, WRITTEN ONCE, over float64 words, a leaf: what a point adds to a sum and what
the sums make. A and B are the values of the function at a point's two rows and AB that at A with one variable (or group) from B:

  first    the mean of B (AB - A), B less the mean of the values, over the variance of A and B together (Saltelli 2010)
  total    half the mean of (AB - A)^2 over that variance (Jansen 1999)

THE USERS, which differ in how the values lie and in what is made of the indices, not in the estimator: sensitivity.analyze.sobol (one
interleaved array, pairs, normal intervals: sensitivity/cells.mojo), stats.sobol_indices (three arrays: x_prep/stats_kde.mojo) and
stats.sobol_indices_bootstrap (BCa intervals: x_prep/stats_sensitivity.mojo).

Scalar, inlined, no launch, no allocation, no state. It imports the float64 words alone."""
from core.d64_words import D64, D64_HALF, dadd, ddiv, dfrom_int, dmul, dsub


@always_inline
def sobol_squares(a: D64, b: D64) -> D64:
    """What a point adds to the sum of the squares of A and B, both less the mean."""
    return dadd(dmul(a, a), dmul(b, b))


@always_inline
def sobol_term(gap: D64, b: D64, total: Bool) -> D64:
    """What a point adds to the sum of the first index, or of the `total` one: `gap` AB - A, `b` B less the mean."""
    return dmul(gap, gap if total else b)


@always_inline
def sobol_index(plain: D64, squares: D64, part: D64, count: Int, total: Bool) -> D64:
    """The index of the sums over `count` points: `plain` of A + B, `squares` of `sobol_squares`, `part` of `sobol_term`."""
    var twice = dfrom_int(2 * count)
    var m = ddiv(plain, twice)
    var r = ddiv(ddiv(part, dfrom_int(count)), dsub(ddiv(squares, twice), dmul(m, m)))
    return dmul(D64_HALF, r) if total else r
