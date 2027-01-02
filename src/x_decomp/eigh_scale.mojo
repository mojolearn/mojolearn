# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The eigh's power-of-two range scale (lane idn-cov-overflow, 2026-10-05).

The Jacobi's convergence test folds squares: sum of a_ij^2 off the diagonal
and sum of a_kk^2 (x_decomp/rr.mojo `rr_off_fold`). In float32 those sums
overflow once max |a_ij| passes about 2^63 / n, while every entry, every
rotation and every eigenvalue is still finite. FastICA's whitening Gram and
IncrementalPCA's batch Gram on Istella (M3 idn5, n = 220: "off-diagonal
mass 6.6e+31 of inf") are such matrices: the diagonal sum is inf,
`rr_converged(off, inf)` holds at sweep 0 and `rr_fro_kept(inf, inf)`
(inf - inf = nan) refuses the solve (DEVIATION 590), with no sweep run.
Symmetrically, below about 2^-63 the squares flush to zero and the test
passes on an unrotated matrix.

The rule: max |a_ij| in [2^(e - 1), 2^e). When e lies in [ES_LO, ES_HI] the
matrix is untouched (no write, the same words as before this lane). Outside
it A is multiplied by 2^-e (max |a| then in [0.5, 1), so the folded sums are
at most n^2 and n < 2^32 cannot overflow them), the solve runs, and the
eigenvalues are multiplied by 2^e. A power-of-two scale is exact in binary32
unless a value leaves the normal range, and the rotation (c, s), the test's
ratio off <= tol^2 fro and the Frobenius check are all homogeneous in A, so
the vectors are the unscaled solve's wherever that solve's arithmetic was
finite and normal. A value-range rule from the float32 exponent range, not a
size or dataset rule. The max is exact in any order, so every column (NVIDIA,
AMD, Apple, host) reads the same e. A NaN or infinite entry (exponent field
255), a zero or subnormal max (field 0) keeps the matrix as it is.

The same rule serves the one-sided Jacobi SVDs (x_decomp `svd`, PCA's
full route, `svdvals`, FA's grid SVD): A m x n scaled before the QR (whose
column norms are folded squares too), the singular values multiplied back,
U and V unmoved; and the decomposition / glm / x_prep / Nystroem eigh
routes, whose eigenvalues stay on the matrix diagonal
(`es_unscale_diag_kernel`). Every device route and its host replay apply it
at the same point.

Each scale is two multiplications (2^-e1, then 2^-e2, e1 = e // 2): every
factor is a normal power of two for e in [-125, 128], and each product is
flushed (`ftz`), the host's and every device's denormal policy.

OF BINARY64 WORDS (lane S10e, 2027-01-02; W = DType.uint64) the same rule from
that format's exponents: the band is [-256, 256], its squares below 2^512, and
e reaches from -1021 to 1024."""
from max.gpu import block_idx, thread_idx
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier

from core.width_words import uabs, ueq, ugt, unum, utimes
from x_decomp.cells import F32Ptr, QrWords

comptime ES_LO = -32
"""The least exponent e left unscaled (max |a| >= 2^-33)."""
comptime ES_HI = 32
"""The greatest exponent e left unscaled (max |a| < 2^32): the folded squares
are then at most n^2 2^64 < 2^128 for every n < 2^32."""
comptime ES_TPB = 256
"""Block width of `es_fold_kernel`."""


@always_inline
def _pow2[W: DType](k: Int) -> Scalar[W]:
    """2^k, a normal number of the word (binary32: k in [-126, 127])."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](UInt64(k + 1023) << 52)
    else:
        return rebind[Scalar[W]](bitcast[DType.float32](UInt32(k + 127) << 23))


@always_inline
def es_absmax[W: DType](acc: Scalar[W], x: Scalar[W]) -> Scalar[W]:
    """max(acc, |x|) by an ordered compare: a NaN never wins (it compares
    false), so every column folds the same word in any order."""
    var a = uabs(x)
    return a if ugt(a, acc) else acc


def es_factors[W: DType](mx: Scalar[W]) -> SIMD[W, 4]:
    """(f1, f2, g1, g2) for a matrix whose max |a_ij| is mx: A f1 f2 is the
    scaled matrix and w g1 g2 the eigenvalues back; (1, 1, 1, 1) inside the
    band, for a zero or subnormal mx and for a nonfinite one."""
    var one = SIMD[W, 4](unum[W, 1.0]())
    var e: Int
    comptime if W == DType.uint64:
        var be = Int((rebind[UInt64](mx) >> 52) & UInt64(0x7FF))
        if be == 0 or be == 2047:
            return one
        e = be - 1022
        if e >= 8 * ES_LO and e <= 8 * ES_HI:
            return one
    else:
        var be = Int((bitcast[DType.uint32](rebind[Float32](mx)) >> 23) & UInt32(0xFF))
        if be == 0 or be == 255:
            return one
        e = be - 126
        if e >= ES_LO and e <= ES_HI:
            return one
    var e1 = e // 2
    var e2 = e - e1
    return SIMD[W, 4](_pow2[W](-e1), _pow2[W](-e2), _pow2[W](e1), _pow2[W](e2))


@always_inline
def es_mul2[W: DType](x: Scalar[W], f1: Scalar[W], f2: Scalar[W]) -> Scalar[W]:
    """x f1 f2, each product flushed."""
    return utimes(utimes(x, f1), f2)


def es_row_max[W: DType](a: QrWords[W], n: Int, r: Int) -> Scalar[W]:
    """max |a| over the n words of row r (a + r n)."""
    var mx = unum[W, 0.0]()
    for j in range(n):
        mx = es_absmax(mx, a.unsafe_load(r * n + j))
    return mx


def es_rowmax_kernel[W: DType](a: QrWords[W], rm: QrWords[W], rows_in: Int32, n_in: Int32):
    """rm[r] = max |a| over row r of `rows` rows of n (batch problems of n x n
    stacked: rows = batch n). One thread a row."""
    var r = Int(block_idx.x) * ES_TPB + Int(thread_idx.x)
    if r < Int(rows_in):
        rm.unsafe_store(r, es_row_max(a, Int(n_in), r))


def es_rowmax_strided_kernel(a: F32Ptr, rm: F32Ptr, total_in: Int32, rows_in: Int32, n_in: Int32, pstride_in: Int32):
    """`es_rowmax_kernel` on problems `pstride` words apart: rm[b rows + k] =
    max |a| over row k (n words) of problem b. One thread a row."""
    var r = Int(block_idx.x) * ES_TPB + Int(thread_idx.x)
    if r < Int(total_in):
        var rows = Int(rows_in)
        var b = r // rows
        rm.unsafe_store(r, es_row_max(a.unsafe_offset(b * Int(pstride_in)), Int(n_in), r - b * rows))


def es_fold_kernel[W: DType](rm: QrWords[W], fac: QrWords[W], n_in: Int32):
    """Block b: the max over problem b's n row maxima (thread t takes rows t,
    t + ES_TPB, ..., then the tree), fac[4 b .. 4 b + 3] = `es_factors`.
    One block a problem (the max is exact in any order)."""
    var n = Int(n_in)
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var sm = stack_allocation[ES_TPB, Scalar[W], address_space = AddressSpace.SHARED]()
    var mx = unum[W, 0.0]()
    var k = tid
    while k < n:
        mx = es_absmax(mx, rm.unsafe_load(b * n + k))
        k += ES_TPB
    sm[unsafe_offset=tid] = mx
    barrier()
    var w = ES_TPB // 2
    while w > 0:
        if tid < w:
            sm[unsafe_offset=tid] = es_absmax(sm[unsafe_offset=tid], sm[unsafe_offset=tid + w])
        barrier()
        w = w // 2
    if tid == 0:
        var f = es_factors(sm[unsafe_offset=0])
        for i in range(4):
            fac.unsafe_store(4 * b + i, f[i])


@always_inline
def _moves[W: DType](f1: Scalar[W], f2: Scalar[W]) -> Bool:
    """Whether the two factors are not both 1."""
    return not (ueq(f1, unum[W, 1.0]()) and ueq(f2, unum[W, 1.0]()))


def es_apply_kernel[W: DType](a: QrWords[W], fac: QrWords[W], per_in: Int32, total_in: Int32):
    """a[t] = a[t] f1 f2 with problem t // per's (f1, f2); no write when both
    are 1 (inside the band)."""
    var t = Int(block_idx.x) * ES_TPB + Int(thread_idx.x)
    if t < Int(total_in):
        var b = t // Int(per_in)
        var f1 = fac.unsafe_load(4 * b)
        var f2 = fac.unsafe_load(4 * b + 1)
        if _moves(f1, f2):
            a.unsafe_store(t, es_mul2(a.unsafe_load(t), f1, f2))


def es_unscale_kernel[W: DType](w: QrWords[W], fac: QrWords[W], per_in: Int32, total_in: Int32):
    """w[t] = w[t] g1 g2 with problem t // per's (g1, g2); no write when both
    are 1."""
    var t = Int(block_idx.x) * ES_TPB + Int(thread_idx.x)
    if t < Int(total_in):
        var b = t // Int(per_in)
        var g1 = fac.unsafe_load(4 * b + 2)
        var g2 = fac.unsafe_load(4 * b + 3)
        if _moves(g1, g2):
            w.unsafe_store(t, es_mul2(w.unsafe_load(t), g1, g2))


def es_apply_strided_kernel(a: F32Ptr, fac: F32Ptr, per_in: Int32, total_in: Int32, pstride_in: Int32):
    """`es_apply_kernel` on problems `pstride` words apart (per = the
    problem's words, contiguous)."""
    var t = Int(block_idx.x) * ES_TPB + Int(thread_idx.x)
    if t < Int(total_in):
        var per = Int(per_in)
        var b = t // per
        var f1 = fac.unsafe_load(4 * b)
        var f2 = fac.unsafe_load(4 * b + 1)
        if f1 != Float32(1.0) or f2 != Float32(1.0):
            var at = b * Int(pstride_in) + (t - b * per)
            a.unsafe_store(at, es_mul2(a.unsafe_load(at), f1, f2))


def host_es_scale(mut m: List[Float32], n: Int) -> SIMD[DType.float32, 4]:
    """The host's `es_rowmax_kernel`, `es_fold_kernel` and `es_apply_kernel`
    on one n x n problem (m row major, scaled in place): the factors."""
    return host_es_scale_ptr(F32Ptr(unsafe_from_address=Int(m.unsafe_ptr())), n * n)


def host_es_scale_ptr[W: DType](m: QrWords[W], count: Int) -> SIMD[W, 4]:
    """`host_es_scale` on `count` words at m (one problem of any shape: the
    max is the same word in any order)."""
    var mx = unum[W, 0.0]()
    for i in range(count):
        mx = es_absmax(mx, m.unsafe_load(i))
    var f = es_factors(mx)
    if _moves(f[0], f[1]):
        for i in range(count):
            m.unsafe_store(i, es_mul2(m.unsafe_load(i), f[0], f[1]))
    return f


def host_es_unscale_ptr[W: DType](w: QrWords[W], count: Int, f: SIMD[W, 4]):
    """The host's `es_unscale_kernel` on `count` words at w."""
    if _moves(f[2], f[3]):
        for i in range(count):
            w.unsafe_store(i, es_mul2(w.unsafe_load(i), f[2], f[3]))


def host_es_unscale(mut w: List[Float32], f: SIMD[DType.float32, 4]):
    """The host's `es_unscale_kernel`: every word of w times g1 g2."""
    if f[2] != Float32(1.0) or f[3] != Float32(1.0):
        for i in range(len(w)):
            w[i] = es_mul2(w[i], f[2], f[3])


def es_unscale_diag_kernel(a: F32Ptr, fac: F32Ptr, n_in: Int32):
    """a_kk = a_kk g1 g2 on one n x n matrix (fac[2], fac[3]): the diagonal
    of a solve that leaves its eigenvalues in place (decomposition/impl/
    linalg/detail/pca.mojo `eig_and_truncate`). No write when both are 1."""
    var n = Int(n_in)
    var k = Int(block_idx.x) * ES_TPB + Int(thread_idx.x)
    if k < n:
        var g1 = fac.unsafe_load(2)
        var g2 = fac.unsafe_load(3)
        if g1 != Float32(1.0) or g2 != Float32(1.0):
            a.unsafe_store(k * n + k, es_mul2(a.unsafe_load(k * n + k), g1, g2))


def host_es_unscale_diag(mut a: List[Float32], n: Int, f: SIMD[DType.float32, 4]):
    """The host's `es_unscale_diag_kernel`."""
    if f[2] != Float32(1.0) or f[3] != Float32(1.0):
        for k in range(n):
            a[k * n + k] = es_mul2(a[k * n + k], f[2], f[3])


def _es_blocks(count: Int) -> Int:
    return (count + ES_TPB - 1) // ES_TPB if count > 0 else 1


def enqueue_es_scale(ctx: DeviceContext, a: F32Ptr, batch: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """x_decomp/eigh_scale.mojo on `batch` n x n problems stacked at `a`
    (device): `enqueue_es_scale_rect` with rows = cols = n."""
    return enqueue_es_scale_rect(ctx, a, batch, n, n)


def enqueue_es_scale_rect[W: DType](
    ctx: DeviceContext, a: QrWords[W], batch: Int, rows: Int, cols: Int
) raises -> DeviceBuffer[W]:
    """Each of `batch` rows x cols problems stacked at `a` (device) takes its
    power-of-two range scale in place (no write inside the band). Returns
    one buffer: the factors (4 a problem) for the unscale launches, then the
    row maxima (kept in the same buffer so nothing is freed while a launch
    still reads it). Three launches, nothing read back."""
    var dfac = ctx.enqueue_create_buffer[W](es_rect_words(batch, rows))
    enqueue_es_scale_rect_into(ctx, a, batch, rows, cols, QrWords[W](unsafe_from_address=Int(dfac.unsafe_ptr())))
    return dfac^


@always_inline
def es_rect_words(batch: Int, rows: Int) -> Int:
    """Scratch words `enqueue_es_scale_rect_into` takes: 4 factors a problem,
    then the row maxima."""
    return 4 * max(batch, 1) + max(batch * rows, 1)


@always_inline
def enqueue_es_scale_rect_into[W: DType](
    ctx: DeviceContext, a: QrWords[W], batch: Int, rows: Int, cols: Int, pf: QrWords[W]
) raises:
    """`enqueue_es_scale_rect` with the factors and the row maxima at the
    caller's device words `pf` (`es_rect_words`)."""
    var prm = pf.unsafe_offset(4 * max(batch, 1))
    ctx.enqueue_function[es_rowmax_kernel[W]](
        a, prm, Int32(batch * rows), Int32(cols), grid_dim=_es_blocks(batch * rows), block_dim=ES_TPB
    )
    ctx.enqueue_function[es_fold_kernel[W]](prm, pf, Int32(rows), grid_dim=max(batch, 1), block_dim=ES_TPB)
    ctx.enqueue_function[es_apply_kernel[W]](
        a, pf, Int32(rows * cols), Int32(batch * rows * cols), grid_dim=_es_blocks(batch * rows * cols), block_dim=ES_TPB
    )


def enqueue_es_unscale[W: DType](ctx: DeviceContext, w: QrWords[W], dfac: DeviceBuffer[W], batch: Int, n: Int) raises:
    """The eigenvalues of `enqueue_es_scale`'s problems (batch x n at `w`,
    device) back to the input's scale."""
    ctx.enqueue_function[es_unscale_kernel[W]](
        w, QrWords[W](unsafe_from_address=Int(dfac.unsafe_ptr())), Int32(n), Int32(batch * n), grid_dim=_es_blocks(batch * n), block_dim=ES_TPB
    )


def enqueue_es_unscale_diag(ctx: DeviceContext, a: F32Ptr, dfac: DeviceBuffer[DType.float32], n: Int) raises:
    """The diagonal of `enqueue_es_scale`'s one n x n problem (eigenvalues
    left in place by the solve) back to the input's scale."""
    ctx.enqueue_function[es_unscale_diag_kernel](
        a, F32Ptr(unsafe_from_address=Int(dfac.unsafe_ptr())), Int32(n), grid_dim=_es_blocks(n), block_dim=ES_TPB
    )


def es_strided_words(batch: Int, n: Int) -> Int:
    """Scratch words `enqueue_es_scale_strided` takes: 4 factors a problem,
    then the n row maxima a problem."""
    return batch * (4 + n)


def enqueue_es_scale_strided(
    ctx: DeviceContext, a: F32Ptr, pstride: Int, batch: Int, n: Int, scratch: F32Ptr
) raises:
    """`batch` n x n problems at a, a + pstride, ... (device, each row
    major) take their power-of-two range scale in place; the factors land
    in scratch[0, 4 batch) (for `enqueue_es_unscale_ptr`), the row maxima
    after them (`es_strided_words`). Three launches, nothing read back."""
    var prm = scratch.unsafe_offset(4 * batch)
    ctx.enqueue_function[es_rowmax_strided_kernel](
        a, prm, Int32(batch * n), Int32(n), Int32(n), Int32(pstride), grid_dim=_es_blocks(batch * n), block_dim=ES_TPB
    )
    ctx.enqueue_function[es_fold_kernel[DType.float32]](prm, scratch, Int32(n), grid_dim=max(batch, 1), block_dim=ES_TPB)
    ctx.enqueue_function[es_apply_strided_kernel](
        a, scratch, Int32(n * n), Int32(batch * n * n), Int32(pstride), grid_dim=_es_blocks(batch * n * n), block_dim=ES_TPB
    )


def enqueue_es_unscale_ptr(ctx: DeviceContext, w: F32Ptr, fac: F32Ptr, batch: Int, n: Int) raises:
    """`enqueue_es_unscale` with the factors at a device pointer."""
    ctx.enqueue_function[es_unscale_kernel[DType.float32]](
        w, fac, Int32(n), Int32(batch * n), grid_dim=_es_blocks(batch * n), block_dim=ES_TPB
    )


def enqueue_es_unscale_diag_ptr(ctx: DeviceContext, a: F32Ptr, fac: F32Ptr, n: Int) raises:
    """`enqueue_es_unscale_diag` with the factors at a device pointer."""
    ctx.enqueue_function[es_unscale_diag_kernel](a, fac, Int32(n), grid_dim=_es_blocks(n), block_dim=ES_TPB)
