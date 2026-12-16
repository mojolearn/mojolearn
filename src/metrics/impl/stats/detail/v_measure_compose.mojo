# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The V-measure from a homogeneity and a completeness (RAFT
`v_measure.cuh` :27-50, scikit-learn `homogeneity_completeness_v_measure`):
`0.0` when both are zero, else `(1 + beta) h c / (beta h + c)`. Host
Float64, spelled exactly as `v_measure` and the host oracle spelled it (two
multiplies, a multiply then an add, a division), so every caller that
composes it from the same h and c gets the same bits. No GPU imports: the
device and the host column both use it."""


from checks.numerics import identical_mul64


# CONTRACTION CENSUS (lane w95-census-d, 2026-12-14; box job cpc1-0018): the bare `beta * h + c` was fused into one
# fma by the x86-64 (+fma) build wherever this inlines (metrics_cluster_host_v1 3/1 on the host column and in the
# host code of the sm_89 / gfx942 libraries; homogeneity_completeness_v_measure_host 1/0 in the GPU libraries) and
# not where it is called out of line, so the V-measure's last bit rested on inlining. The product is now the pinned
# one (`identical_mul64`: pinned_mul_f64 under IDENTICAL, a plain product under FAST), then the add: two roundings on
# every column and at every call site. Bits change wherever the fused form ran (the V-measure of the host column and
# of the GPU entries' host-side composition), onto the unfused words. Once per call, no loop.
def v_measure_from(homogeneity: Float64, completeness: Float64, beta: Float64) -> Float64:
    if completeness + homogeneity == 0.0:
        return 0.0
    var num = (1.0 + beta) * homogeneity * completeness
    var den = identical_mul64(beta, homogeneity) + completeness
    return num / den
