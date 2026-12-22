# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROW TERM OF ONE TARGET'S LEAF MOMENTS in a multi-output random forest regression leaf (tree_'s impurity), one
body for the device pass (ensemble/decisiontree/batched_levelalgo/kernels/builder_kernels_impl.mojo
`leaf_target_moments_kernel`) and the host column's leaf (ensemble/host/rf_oracle.mojo `_host_multi_reg_leaf`).
Integers: the sums are the same in any order, so every column holds the same words. A single-output leaf forms the
same term inside its own fused label loop (`leaf_kernel` LEAF_MOMENTS, `_rf_host_tree`), beside the histogram that
loop fills."""


@always_inline
def leaf_moment_add(qn: Int64, rf: Float32, mut q: Int64, mut z: Int64) -> Bool:
    """One row into a leaf's label sum `q` and second moment `z`: `qn` the row's fixed-point (weighted) label, the
    word the leaf value sums, and `rf` its UNWEIGHTED label at the same scale, so qn * Int32(rf) = w y^2 s^2 (qn * qn
    for an unweighted fit). Returns True, adding nothing, for a label past the 32-bit scale: the caller then
    marks the leaf (its second moment Int64.MIN)."""
    if rf > Float32(2147483520.0) or rf < Float32(-2147483520.0):
        return True
    q += qn
    z += qn * Int64(Int32(rf))
    return False
