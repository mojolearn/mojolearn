# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOUSEHOLDER QR'S ELEMENT CELLS and the guarded scalar steps they and the reflector use (lane w713; moved
word for word out of x_decomp/cells.mojo, which imports them back, under that file's rules: every operand and result
through `ftz`, every product and quotient the `identical_*` spelling, a zero divisor yields 0). A leaf of its own, so
that the one QR (x_decomp/qr_sliced.mojo, qr_sliced_device.mojo, qr_sliced_host.mojo) that mojolearn.nn.init.orthogonal_
runs in the training unit compiles none of the other decomposition cells; imports only checks/numerics.mojo and the leaf
core/pinned_scalar.mojo (the flushed difference)."""
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from core.pinned_scalar import pk_s as sub

comptime F32Ptr = MutPointer[Float32, MutAnyOrigin]


# DEVIATION 5303 (REPLACE; row 131, Clause B): a zero divisor yields 0, a log
# argument is floored, exp is clamped, sqrt of a non-positive is 0: no computed
# NaN or inf reaches an output; arm 5303_zero_guard. (The log's floor and the
# exponential's clamp are x_decomp/cells.mojo's log_floor and exp_c.)
@always_inline
def div0(a: Float32, b: Float32) -> Float32:
    """a / b, and 0 for a zero divisor (never inf, never NaN)."""
    var bb = ftz(b)
    if bb == Float32(0):
        return Float32(0)
    return ftz(identical_div(ftz(a), bb))


@always_inline
def sqrt0(a: Float32) -> Float32:
    var x = ftz(a)
    if not (x > Float32(0)):
        return Float32(0)
    return ftz(identical_sqrt(x))


# DEVIATION 5320 (PIN; row 134): the Householder QR that KEEPS its reflectors
# (LAPACK geqrf, unblocked, dlarfg's sign: beta = -sign(alpha) * ||(alpha, x)||)
# and the explicit Q (orgqr): every norm and every reflector product w = v^T c
# folded over SLICES of rows by a fixed tree (x_decomp/qr_sliced.mojo, lane
# hr-qr, 2026-10-02: the order, the reflector, the device kernels and their
# host replay live there); reflectors are applied to A in order k ascending
# and to e_j in order k descending. The cells below are the per-element
# steps both columns share. Arm 5320_householder_order.
@always_inline
def geqrf_scale_elem(a: F32Ptr, scal: F32Ptr, k: Int, i: Int, n: Int):
    """v[i] = a[i, k] / (alpha - beta), i > k, when step k acts."""
    if scal.unsafe_load(1) != Float32(0):
        a.unsafe_store(i * n + k, div0(a.unsafe_load(i * n + k), scal.unsafe_load(0)))


@always_inline
def geqrf_update_elem(a: F32Ptr, tau: F32Ptr, scal: F32Ptr, k: Int, i: Int, j: Int, n: Int, w: Float32):
    """a[i, j] -= tau v[i] w (i >= k, j > k) when step k acts: row k the
    plain subtraction (v[k] = 1), the rows below one fused multiply-add."""
    if scal.unsafe_load(1) == Float32(0):
        return
    var tw = ftz(identical_mul(tau.unsafe_load(k), w))
    if i == k:
        a.unsafe_store(k * n + j, sub(a.unsafe_load(k * n + j), tw))
    else:
        a.unsafe_store(i * n + j, ftz(identical_mul_add(-tw, ftz(a.unsafe_load(i * n + k)), ftz(a.unsafe_load(i * n + j)))))


@always_inline
def orgqr_init_elem(q: F32Ptr, i: Int, j: Int, qc: Int):
    q.unsafe_store(i * qc + j, Float32(1) if i == j else Float32(0))


@always_inline
def orgqr_update_elem(h: F32Ptr, tau: F32Ptr, q: F32Ptr, k: Int, i: Int, j: Int, n: Int, qc: Int, w: Float32):
    """q[i, j] -= tau v[i] w (i >= k) when H_k acts."""
    var t = ftz(tau.unsafe_load(k))
    if t == Float32(0):
        return
    var tw = ftz(identical_mul(t, w))
    if i == k:
        q.unsafe_store(k * qc + j, sub(q.unsafe_load(k * qc + j), tw))
    else:
        q.unsafe_store(i * qc + j, ftz(identical_mul_add(-tw, ftz(h.unsafe_load(i * n + k)), ftz(q.unsafe_load(i * qc + j)))))
