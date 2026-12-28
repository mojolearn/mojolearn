# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TRUSTWORTHINESS FROM DISTANCES (lane w1050): the one read of a distance matrix by the rank count of both columns
(metrics/impl/stats/detail/trustworthiness_score.mojo `trust_rank_kernel`, metrics/host/classification_oracle.mojo
`host_trustworthiness`), for a metric other than the euclidean distance and for 'precomputed'. No import but the flush, no
state."""
from std.memory import bitcast
from checks.numerics import ftz


@always_inline
def trust_given_distance(cell: Float32, itself: Bool) -> Float32:
    """What a row's `cell` of the n x n matrix counts as; the row `itself` before every other row, whatever the diagonal
    holds. scikit-learn sets the diagonal to infinity and ranks the other rows alone; the count here includes the row
    itself, first, so the others' places are theirs plus one, as in the euclidean form. A pair without a distance (NaN: no
    feature present in both rows, a constant row's correlation) is farther than every pair that has one, as a sort places
    it; such pairs keep the order of their rows."""
    if itself:
        return Float32(-1.0)
    var v = ftz(cell)
    return v if v == v else bitcast[DType.float32](UInt32(0x7F800000))
