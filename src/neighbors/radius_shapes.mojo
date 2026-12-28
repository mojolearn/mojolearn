# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The refusals of a ball cover query's shapes and radius, one body for both columns (lane w1078, 2026-12-28:
neighbors/estimator.mojo and neighbors/knn_host_impl.mojo each held it). A leaf: no import, once a call."""


def radius_check_shapes(
    n_index: Int, n_queries: Int, n_features: Int, radius: Float32, who: String
) raises:
    """Every shape the ball cover cannot serve, refused by name.

    Same discipline as `knn_search`: a clamp would return a wrong answer
    quietly, and this repository has paid for that more than once.
    """
    if n_index <= 0:
        raise Error(who + ": n_index must be positive, got " + String(n_index))
    if n_queries <= 0:
        raise Error(
            who + ": n_queries must be positive, got " + String(n_queries)
        )
    if n_features <= 0:
        raise Error(
            who + ": n_features must be positive, got " + String(n_features)
        )
    if not (radius > Float32(0.0)):
        raise Error(
            who
            + ": radius must be positive and finite, got "
            + String(radius)
            + ". A radius of zero returns each query's exact duplicates only,"
            " which the index is not built to answer, and a negative or NaN"
            " radius has no neighbourhood at all."
        )
