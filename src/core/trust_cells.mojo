# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TRUSTWORTHINESS FROM DISTANCES (lane w1050): the one read of a distance matrix by the rank count of both columns
(metrics/impl/stats/detail/trustworthiness_score.mojo `trust_rank_kernel`, metrics/host/classification_oracle.mojo
`host_trustworthiness`), for a metric other than the euclidean distance and for 'precomputed'. In the shared floor, as
core/ranking_area.mojo is, since the host column's body is a leaf other families link. No import but the flush, no state.

THE ORDER of a row's others: ascending distance, then ascending row index; a pair without a distance (NaN) after every
pair that has one. scikit-learn sorts the row with its diagonal at infinity: the row itself stands after every distance
and before every NaN, so a NaN's place is one further than its count of other rows (`trust_first_place`)."""
from std.memory import bitcast
from checks.numerics import ftz

comptime _BEYOND = UInt32(0x7F800000)   # infinity: a pair without a distance
comptime _LARGEST = UInt32(0x7F7FFFFF)  # the largest float32: a distance float32 cannot hold, before every such pair


@always_inline
def trust_given_distance(cell: Float32, itself: Bool) -> Float32:
    """What a row's `cell` of the n x n matrix counts as; the row `itself` before every other row, whatever the diagonal
    holds: the count includes it, first, so the others' places are theirs plus one, as in the euclidean form. A pair
    without a distance (NaN: no feature present in both rows, a constant row's correlation) is infinitely far."""
    if itself:
        return Float32(-1.0)
    var v = ftz(cell)
    if v != v:
        return bitcast[DType.float32](_BEYOND)
    return min(v, bitcast[DType.float32](_LARGEST))


@always_inline
def trust_first_place[GIVEN: Bool](held: Float32) -> Int32:
    """What the count of the rows before a neighbour at `held` (`trust_given_distance`) starts from: 1 for a pair without a
    distance, which scikit-learn's sort places after the row itself too; 0 for every other and for the euclidean form."""
    comptime if GIVEN:
        return Int32(1) if held == bitcast[DType.float32](_BEYOND) else Int32(0)
    else:
        return Int32(0)
