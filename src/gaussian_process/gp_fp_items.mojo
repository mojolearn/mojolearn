# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Gaussian-process fingerprint kernels' one cell (lane chem-graph-4,
2026-11-29): `TanimotoKernel(variance)` and `MinMaxKernel(variance)`.

    Tanimoto  k(x, y) = variance * <x, y> / (<x, x> + <y, y> - <x, y>)
    MinMax    k(x, y) = variance * sum_f min(x_f, y_f) / sum_f max(x_f, y_f)

References: the Tanimoto / MinMax kernels of the GAUCHE library
(`gauche.kernels.fingerprint_kernels`, TanimotoKernel and MinMaxKernel; a
ScaleKernel there is the `variance` here) and RDKit's similarity of the same
names. Two all-zero rows are identical (1), so `k(x, x) = variance` for every
row: the diagonal is the constant `gp_kernel_diag` already assumes.

The similarity is `x_neighbors/fp_items.mojo`'s, not a second spelling:
`fp_tanimoto_dense_cell` (float rows: one column per bit, or counts) and
`fp_minmax_cell` (the MinMax of the fingerprint metrics, `dist = 0`), then one
`identical_mul` by the variance. Both drivers call this one function: the
device kernels in `gaussian_process/checks/kernels.mojo` and
`gaussian_process/gp_optim.mojo` (one thread per cell) and the host column in
`gaussian_process/host/gpr_oracle.mojo` (rows across the cores), so every
column folds the same features in the same order.

Nothing here imports a GPU module, so the CPU-only host binding compiles it.
"""
from checks.numerics import ftz, identical_mul
from x_neighbors.fp_cells import fp_minmax_cell, fp_tanimoto_dense_cell


@always_inline
def gp_fp_value(
    x: MutPointer[Float32, MutAnyOrigin],
    i: Int,
    y: MutPointer[Float32, MutAnyOrigin],
    j: Int,
    d: Int,
    minmax: Bool,
    variance: Float32,
) -> Float32:
    """Cell (i, j) of a fingerprint leaf: `variance` times the Tanimoto
    (`minmax` False) or MinMax similarity of row i of x and row j of y."""
    return gp_fp_scaled(variance, gp_fp_similarity(x, i, y, j, d, minmax))


@always_inline
def gp_fp_similarity(
    x: MutPointer[Float32, MutAnyOrigin],
    i: Int,
    y: MutPointer[Float32, MutAnyOrigin],
    j: Int,
    d: Int,
    minmax: Bool,
) -> Float32:
    """The similarity of cell (i, j), before the variance: a function of the
    rows alone, so an optimizer keeps it across its evaluations."""
    return fp_minmax_cell(x, i, y, j, d, 0) if minmax else fp_tanimoto_dense_cell(x, i, y, j, d)


@always_inline
def gp_fp_scaled(variance: Float32, s: Float32) -> Float32:
    """`gp_fp_value`'s last statement: the variance times similarity `s`."""
    return ftz(identical_mul(ftz(variance), s))


# The elementwise cells of the GP kernel stack, one body each for the device kernels
# (gaussian_process/checks/kernels.mojo) and the host column (gaussian_process/host/gpr_oracle.mojo); lane one-body,
# 2026-12-02.


@always_inline
def gp_combine_cell(a: Float32, b: Float32, is_prod: Bool) -> Float32:
    """`Sum` (`kernels.py:871`) / `Product` (`kernels.py:971`) of one cell, the LEFT (deeper) operand first."""
    var av = ftz(a)
    var bv = ftz(b)
    if is_prod:
        return ftz(identical_mul(av, bv))
    return ftz(av + bv)


@always_inline
def gp_white_cell(i: Int, j: Int, is_self: Bool, noise: Float32) -> Float32:
    """`WhiteKernel.__call__`'s cell at global row i, column j: the noise on the diagonal when `is_self` (sklearn's
    `Y is None`, a STRUCTURAL flag: DEVIATION 1762), zero elsewhere."""
    if is_self and i == j:
        return ftz(noise)
    return Float32(0.0)
