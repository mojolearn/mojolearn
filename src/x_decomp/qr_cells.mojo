# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOUSEHOLDER QR'S ELEMENT CELLS and the guarded scalar steps they and the reflector use (lane w713; moved
word for word out of x_decomp/cells.mojo, which imports them back, under that file's rules: every operand and result
through `ftz`, every product and quotient the `identical_*` spelling, a zero divisor yields 0). A leaf of its own, so
that the one QR (x_decomp/qr_sliced.mojo, qr_sliced_device.mojo, qr_sliced_host.mojo) that mojolearn.nn.init.orthogonal_
runs in the training unit compiles none of the other decomposition cells; imports only the leaves core/pinned_scalar.mojo
(the flushed difference) and core/width_words.mojo.

OVER THE WORD W (lane S10e, 2027-01-02): DType.float32, whose operations are the ones named above, or DType.uint64, a binary64
number in 64 bits. The arguments are words or their pointers, so a caller of float32 numbers names no W."""
from core.pinned_scalar import pk_s as sub
from core.width_words import ueq, ufma, uflush, ugt, uminus, uneg, unum, uover, uroot, utimes

comptime F32Ptr = MutPointer[Float32, MutAnyOrigin]
#: words of either width, a kernel's argument (x_decomp/width_cells.mojo WordPtr)
comptime QrWords[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]


# DEVIATION 5303 (REPLACE; row 131, Clause B): a zero divisor yields 0, a log
# argument is floored, exp is clamped, sqrt of a non-positive is 0: no computed
# NaN or inf reaches an output; arm 5303_zero_guard. (The log's floor and the
# exponential's clamp are x_decomp/cells.mojo's log_floor and exp_c.)
@always_inline
def div0[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """a / b, and 0 for a zero divisor (never inf, never NaN)."""
    var bb = uflush(b)
    if ueq(bb, unum[W, 0.0]()):
        return unum[W, 0.0]()
    return uover(uflush(a), bb)


@always_inline
def sqrt0[W: DType](a: Scalar[W]) -> Scalar[W]:
    var x = uflush(a)
    if not ugt(x, unum[W, 0.0]()):
        return unum[W, 0.0]()
    return uroot(x)


# DEVIATION 5320 (PIN; row 134): the Householder QR that KEEPS its reflectors
# (LAPACK geqrf, unblocked, dlarfg's sign: beta = -sign(alpha) * ||(alpha, x)||)
# and the explicit Q (orgqr): every norm and every reflector product w = v^T c
# folded over SLICES of rows by a fixed tree (x_decomp/qr_sliced.mojo, lane
# hr-qr, 2026-10-02: the order, the reflector, the device kernels and their
# host replay live there); reflectors are applied to A in order k ascending
# and to e_j in order k descending. The cells below are the per-element
# steps both columns share. Arm 5320_householder_order.
@always_inline
def geqrf_scale_elem[W: DType](a: QrWords[W], scal: QrWords[W], k: Int, i: Int, n: Int):
    """v[i] = a[i, k] / (alpha - beta), i > k, when step k acts."""
    if not ueq(scal.unsafe_load(1), unum[W, 0.0]()):
        a.unsafe_store(i * n + k, div0(a.unsafe_load(i * n + k), scal.unsafe_load(0)))


@always_inline
def geqrf_update_elem[W: DType](a: QrWords[W], tau: QrWords[W], scal: QrWords[W], k: Int, i: Int, j: Int, n: Int, w: Scalar[W]):
    """a[i, j] -= tau v[i] w (i >= k, j > k) when step k acts: row k the
    plain subtraction (v[k] = 1), the rows below one fused multiply-add."""
    if ueq(scal.unsafe_load(1), unum[W, 0.0]()):
        return
    var tw = utimes(tau.unsafe_load(k), w)
    if i == k:
        a.unsafe_store(k * n + j, uminus(uflush(a.unsafe_load(k * n + j)), uflush(tw)))
    else:
        a.unsafe_store(i * n + j, ufma(uneg(tw), uflush(a.unsafe_load(i * n + k)), uflush(a.unsafe_load(i * n + j))))


@always_inline
def orgqr_init_elem[W: DType](q: QrWords[W], i: Int, j: Int, qc: Int):
    q.unsafe_store(i * qc + j, unum[W, 1.0]() if i == j else unum[W, 0.0]())


@always_inline
def orgqr_update_elem[W: DType](h: QrWords[W], tau: QrWords[W], q: QrWords[W], k: Int, i: Int, j: Int, n: Int, qc: Int, w: Scalar[W]):
    """q[i, j] -= tau v[i] w (i >= k) when H_k acts."""
    var t = uflush(tau.unsafe_load(k))
    if ueq(t, unum[W, 0.0]()):
        return
    var tw = utimes(t, w)
    if i == k:
        q.unsafe_store(k * qc + j, uminus(uflush(q.unsafe_load(k * qc + j)), uflush(tw)))
    else:
        q.unsafe_store(i * qc + j, ufma(uneg(tw), uflush(h.unsafe_load(i * n + k)), uflush(q.unsafe_load(i * qc + j))))
