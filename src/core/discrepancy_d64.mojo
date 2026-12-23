# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TWO FACTORS OF THE CENTERED DISCREPANCY (Hickernell 1998; audit w769, 2026-12-23), one coordinate each, in binary64
words: the one body of scipy.stats.qmc.discrepancy (x_prep/stats_space.mojo) and of the engines' optimization='random-cd'
(randstreams/qmc_improve.mojo). No state, no loop."""
from core.d64_words import D64, D64_HALF, D64_ONE, dabs, dadd, dmul, dsub


@always_inline
def cd_own(x: D64) -> D64:
    """A point's own factor: 1 + |z| / 2 - z^2 / 2, z = x - 1/2."""
    var z = dsub(x, D64_HALF)
    return dadd(D64_ONE, dmul(D64_HALF, dsub(dabs(z), dmul(z, z))))


@always_inline
def cd_pair(x: D64, y: D64) -> D64:
    """A pair's factor: 1 + (|x - 1/2| + |y - 1/2| - |x - y|) / 2."""
    var sides = dadd(dabs(dsub(x, D64_HALF)), dabs(dsub(y, D64_HALF)))
    return dadd(D64_ONE, dmul(D64_HALF, dsub(sides, dabs(dsub(x, y)))))
