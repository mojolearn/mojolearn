# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The polynomial and sigmoid (tanh) kernel epilogues of one cell, one body for the device kernels
(kernel_methods/impl/distance/kernel_matrices.mojo) and the host columns (svm/host/smo_oracle.mojo; lane one-body,
2026-12-02). No GPU import: the CPU bindings import this file."""
from checks.numerics import ftz, identical_mul, identical_mul_add, identical_tanh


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
