# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT `cpp/include/raft/stats/detail/v_measure.cuh` (ebf9268).

THEIRS (:27-50):

    h = homogeneity_score(truth, pred, ...)
    c = homogeneity_score(pred, truth, ...)            (= completeness)
    if (c + h == 0.0) v = 0.0
    else              v = (1 + beta) * h * c / (beta * h + c)

sklearn: `if homogeneity + completeness == 0.0: v = 0.0 else (1 + beta) *
homogeneity * completeness / (beta * homogeneity + completeness)` -- the
same, `beta = 1.0` default on both. Host Float64: two multiplies, a
multiply then an add, and a division; correctly rounded everywhere. The
`beta * h` of `beta * h + c` is the pinned product (`v_measure_from`): the
x86-64 host compiler DID contract the bare form where it inlined (contraction
census, 2026-12-14), so it is no longer left to it. The NaN case of
theirs (h or c NaN from an MI/entropy NaN) propagates as theirs does.
"""

from max.gpu.host import DeviceBuffer, DeviceContext

from metrics.impl.stats.detail.homogeneity_score import homogeneity_score
from metrics.impl.stats.detail.v_measure_compose import v_measure_from


def v_measure(
    ctx: DeviceContext,
    mut truth_cluster_array: DeviceBuffer[DType.int32],
    mut pred_cluster_array: DeviceBuffer[DType.int32],
    size: Int,
    lower_label_range: Int32,
    upper_label_range: Int32,
    beta: Float64 = 1.0,
) raises -> Float64:
    """`v_measure(truth, pred, size, lower, upper, stream, beta)` (:27-50)."""
    var computed_homogeneity = homogeneity_score(
        ctx,
        truth_cluster_array,
        pred_cluster_array,
        size,
        lower_label_range,
        upper_label_range,
    )
    var computed_completeness = homogeneity_score(
        ctx,
        pred_cluster_array,
        truth_cluster_array,
        size,
        lower_label_range,
        upper_label_range,
    )
    return v_measure_from(computed_homogeneity, computed_completeness, beta)
