# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The polynomial and sigmoid (tanh) kernel epilogues of one cell, one body for the device kernels
(kernel_methods/impl/distance/kernel_matrices.mojo) and the host columns (svm/host/smo_oracle.mojo; lane one-body,
2026-12-02), and the kernel-matrix cells of kernel_methods/checks/kernel_matrix.mojo and kernel_methods/estimator.mojo
that kernel_methods/host/km_host_oracle.mojo used to restate. No GPU import: the CPU bindings import this file."""
from checks.numerics import ftz, identical_cos, identical_div, identical_exp, identical_mul, identical_mul_add, identical_tanh

comptime _KMC_F32P = MutPointer[Float32, MutAnyOrigin]


@always_inline
def poly_epilogue_cell(dot: Float32, gain: Float32, offset: Float32, degree: Int) -> Float32:
    """`pow(gain * dot + offset, degree)` (`polynomial_kernel_nopad`, `kernel_matrices.cu:27-34`): t =
    ftz(fma(gain, ftz(dot), offset)), then DEVIATION 1663's ascending repeated product from exactly 1.0 (so
    `degree == 0` is 1.0, as `pow(x, 0)`)."""
    var t = ftz(identical_mul_add(gain, ftz(dot), offset))
    var acc = Float32(1.0)
    for _ in range(degree):  # small-loop(the polynomial degree)
        acc = ftz(identical_mul(acc, t))
    return acc


@always_inline
def tanh_epilogue_cell(dot: Float32, gain: Float32, offset: Float32) -> Float32:
    """`tanh(gain * dot + offset)` (`tanh_kernel_nopad`, `kernel_matrices.cu:66-72`): ftz(identical_tanh(
    ftz(fma(gain, ftz(dot), offset))))."""
    var t = ftz(identical_mul_add(gain, ftz(dot), offset))
    return ftz(identical_tanh(t))


@always_inline
def km_dot_chain(a: _KMC_F32P, a_off: Int, b: _KMC_F32P, b_off: Int, k: Int) -> Float32:
    """One chain over c ascending of ftz(fma(ftz(a_c), ftz(b_c), dot)) from +0.0 (KM_IDN_DOT_CELL's dot)."""
    var dot = Float32(0.0)
    for c in range(k):  # one cell's features
        dot = ftz(identical_mul_add(ftz(a.unsafe_load(a_off + c)), ftz(b.unsafe_load(b_off + c)), dot))
    return dot


@always_inline
def km_dot_cell(a: _KMC_F32P, a_off: Int, b: _KMC_F32P, b_off: Int, k: Int, gain: Float32, offset: Float32,
                degree: Int, poly: Bool) -> Float32:
    """KM_IDN_DOT_CELL's cell: the dot chain, then the polynomial or tanh epilogue (`poly_epilogue_cell` /
    `tanh_epilogue_cell`; the chain is already flushed, so their input flush is the identity)."""
    var dot = km_dot_chain(a, a_off, b, b_off, k)
    if poly:
        return poly_epilogue_cell(dot, gain, offset, degree)
    return tanh_epilogue_cell(dot, gain, offset)


@always_inline
def km_chi2_cell(a: _KMC_F32P, a_off: Int, b: _KMC_F32P, b_off: Int, k: Int, gain: Float32, exp_it: Bool) -> Float32:
    """scikit-learn's `_chi2_kernel_fast` cell: res = sum_c (x - y)^2 / (x + y) over the features where x + y != 0,
    ascending, every operation rounded once; `chi2` is exp(gain * res) with gain = -gamma, `additive_chi2` is -res."""
    var acc = Float32(0.0)
    for c in range(k):  # one cell's features
        var x = ftz(a.unsafe_load(a_off + c))
        var y = ftz(b.unsafe_load(b_off + c))
        var s = ftz(x + y)
        if s != Float32(0.0):
            var d = ftz(x - y)
            acc = ftz(acc + ftz(identical_div(ftz(identical_mul(d, d)), s)))
    if exp_it:
        return ftz(identical_exp(ftz(identical_mul(gain, acc))))
    return -acc


@always_inline
def krr_weight_cell(kij: Float32, si: Float32, sj: Float32) -> Float32:
    """`K *= outer(sw, sw)`'s cell in float32: ftz(ftz(K_ij) * ftz(ftz(s_i) * ftz(s_j))), the pair product rounded
    first (DEVIATION 1688)."""
    var w = ftz(ftz(si) * ftz(sj))
    return ftz(ftz(kij) * w)


@always_inline
def rbf_proj_chain(x: _KMC_F32P, x_off: Int, w: _KMC_F32P, j: Int, q: Int, d: Int) -> Float32:
    """The random-feature projection's cell: one chain over the d features ascending of
    ftz(fma(ftz(x_f), ftz(w[f, j])), acc) from +0.0, w row-major d x q (kernel_methods/rbf_fused.mojo)."""
    var acc = Float32(0.0)
    for f in range(d):  # one cell's features
        acc = ftz(identical_mul_add(ftz(x.unsafe_load(x_off + f)), ftz(w.unsafe_load(f * q + j)), acc))
    return acc


@always_inline
def rbf_feature_cell(p: Float32, offset: Float32, scale: Float32) -> Float32:
    """The feature map's epilogue of one projected cell: ftz(cos(ftz(ftz(p) + ftz(offset))) * scale)."""
    var shifted = ftz(ftz(p) + ftz(offset))
    return ftz(identical_mul(identical_cos(shifted), scale))
