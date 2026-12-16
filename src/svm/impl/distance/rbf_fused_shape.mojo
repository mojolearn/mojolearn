# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The shape of the fused RBF tile kernels: the three constants and the grid rule that the `fast` kernel
(svm/impl/distance/kernel_matrices_fast.mojo) and the `identical` kernel (svm/impl/distance/kernel_matrices.mojo,
`idn_rbf_fused_tile_kernel`) share. A leaf: both of those modules import it, so the fast-only module does not
import the module it was cut from. Moved from kernel_matrices.mojo unchanged."""

comptime RBF_FUSED_TPB = 256
comptime RBF_FUSED_TILE_FLOATS = 3072
comptime RBF_FUSED_KREG = 64


def _grid_tpb(n: Int, tpb: Int) -> Int:
    return (n + tpb - 1) // tpb
