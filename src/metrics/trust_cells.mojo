# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TRUSTWORTHINESS FROM DISTANCES (lane w1050): the one read of a distance matrix by the rank count of both columns
(metrics/impl/stats/detail/trustworthiness_score.mojo `trust_rank_kernel`, metrics/host/classification_oracle.mojo
`host_trustworthiness`), for a metric other than the euclidean distance and for 'precomputed'. No import but the flush, no
state."""
from checks.numerics import ftz


@always_inline
def trust_given_distance[o: Origin, //](dm: Pointer[Float32, o], row: Int, other: Int, n: Int) -> Float32:
    """The distance of `other` from `row` in the n x n matrix; `row` itself before every other row, whatever the diagonal
    holds. scikit-learn sets the diagonal to infinity and ranks the other rows alone; the count here includes the row
    itself, first, so the others' places are theirs plus one, as in the euclidean form."""
    if other == row:
        return Float32(-1.0)
    return ftz(dm.unsafe_load(row * n + other))
