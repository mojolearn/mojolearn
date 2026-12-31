# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding; product, not only a check.
"""The host column of the equilibrated Cholesky solve (glm/impl/gs_solve.mojo): the same scales, `chol_serial`, the same
trust gate and the same triangular-solve statements in the device's column order. No GPU import.

(lane w1289: moved here from glm/host/gram_solve_host.mojo unchanged, for its second user, the logistic Newton step.)"""
from checks.numerics import ftz, identical_mul, identical_mul_add
from glm.impl.gram_solve_cells import gs_equilibrated_cell, gs_pivot_trusted, gs_regularized_diag, gs_scaled_rhs
from glm.impl.ols_cells import ols_equilibration_scale
from x_decomp.cells import F32Ptr, chol_serial, div0


def gs_solve_host(g: List[Float32], c: List[Float32], d: Int, alpha: Float32, mut w: List[Float32]) -> Bool:
    """w = (G + alpha I)^-1 c (d words); False, with `w` untouched, when the factor is not trusted."""
    var a = List[Float32](length=d * d, fill=Float32(0.0))
    var adiag = List[Float32](length=d, fill=Float32(0.0))
    var b = List[Float32](length=d, fill=Float32(0.0))
    var sv = List[Float32](length=d, fill=Float32(0.0))
    var fg = F32Ptr(unsafe_from_address=Int(g.unsafe_ptr()))
    var fc = F32Ptr(unsafe_from_address=Int(c.unsafe_ptr()))
    for i in range(d):
        sv[i] = ols_equilibration_scale(gs_regularized_diag(g[i * d + i], alpha))
    for q in range(d * d):
        var i = q // d
        var j = q - i * d
        var v = gs_equilibrated_cell(fg, i, j, d, alpha, sv[i], sv[j])
        a[q] = v
        if i == j:
            adiag[i] = v
            b[i] = gs_scaled_rhs(fc, i, sv[i])
    var info = List[Float32](length=1, fill=Float32(0.0))
    var fa = F32Ptr(unsafe_from_address=Int(a.unsafe_ptr()))
    chol_serial(fa, d, F32Ptr(unsafe_from_address=Int(info.unsafe_ptr())))
    var ok = info[0] == Float32(0)
    for j in range(d):
        if not gs_pivot_trusted(a[j * d + j], adiag[j]):
            ok = False
    if not ok:
        return False
    # forward L z = b (column steps, rows below in order), then L^T w = z:
    # the device kernels' statements, z and w in their own vectors
    var z = List[Float32](length=d, fill=Float32(0.0))
    for j in range(d):
        var zj = div0(ftz(b[j]), a[j * d + j])
        for i in range(j + 1, d):
            b[i] = ftz(identical_mul_add(-ftz(a[i * d + j]), zj, ftz(b[i])))
        z[j] = zj
    for jj in range(d):
        var j = d - 1 - jj
        var wj = div0(ftz(z[j]), a[j * d + j])
        for i in range(j):
            z[i] = ftz(identical_mul_add(-ftz(a[j * d + i]), wj, ftz(z[i])))
        w[j] = wj
    for i in range(d):
        w[i] = ftz(identical_mul(ftz(sv[i]), ftz(w[i])))
    return True
