# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane/apple-fast-gap-linalg2-kpca (2026-10-03): KPCA_FAST_LANCZOS_DEV,
the Lanczos steps of `_expansion_decomp._lanczos_top` on the device with no
host read inside a batch (every mode and vendor since lane cpu2-l8-decomp;
the host column: x_decomp/lanczos_host.mojo).

The Python loop paid, per Lanczos step, a download of q (QT grows on the
host), an upload of the whole basis Q_j twice (a fresh host `_M` each
product), and three scalar reads (alpha's two halves and beta's dot), each a
device drain: KernelPCA at 10,000 rows spent most of its fit there. Here the
basis lives in one pooled device matrix (row j = q_j), and steps j0 .. j1-1
run as enqueued launches, the same products in the same order as the
Python step (`launch_gemm`, the kit's `mm`):

    w = A q_j;  c = Q_j w;  alpha = c[j];  w -= Q_j^T c;
    c = Q_j w;  alpha += c[j];  w -= Q_j^T c;  beta = sqrt(max(w . w, 0));
    q_{j+1} = w / beta   (at a breakdown, beta <= 1e-9 max(|alpha|, beta_prev),
                          beta = 0 and q_{j+1} is the orthogonalized fixed
                          breakdown vector: x_decomp/lanczos_step.mojo)

alpha and beta land in a device array (alphas at [0, cap), betas at
[cap, 2 cap)) the host reads ONCE per batch. Differences from the old Python
step: alpha's two halves add in float32 (Python added them in float64) and
1 / beta is a float32 reciprocal; both are below the route's 1e-7 Ritz
residual test, which still decides convergence on the host.
"""

from max.gpu import block_dim, block_idx, thread_idx
from x_decomp.cells import F32Ptr
from x_decomp.device import TPB, _blocks, gemm_scratch, launch_gemm, xd_ctx
from x_decomp.lanczos_step import (
    LZ_BREAK_SALT, LZ_EXHAUSTED, lz_alpha, lz_beta, lz_break_inv, lz_break_word, lz_inv, lz_kept, lz_q, lz_w,
)
from x_decomp.resident import pool_buffer, _ptr, pool_alloc, pool_free
from x_decomp.eigh_ops import eigh_op_tridiag, eigh_op_tridiag_words
from core.step_gate import step_gate_open_word
from max.gpu.host import DeviceBuffer, DeviceContext

#: The FAST + Apple default since 2026-10-03 (M3 A/B, one run per arm:
#: kernel-pca taxi -9%, istella -12.5%, tags gl2k-kpca-lzdev-taxi/-istella;
#: the board reports no kernel-pca quality, so the M2 quality-only check
#: gl2k-kpca-quality-r3: eigenvalues max relative difference 1.795e-07,
#: transform subspace angle 1.879e-06 rad against arm A).
#: Lane cpu2-l8-decomp (2026-10-04, re-audit L8 `_lanczos_top`): THE route,
#: in every mode on every vendor. The host-driven Python loop (the basis
#: downloaded and re-uploaded every step) is deleted; the host column runs
#: x_decomp/lanczos_host.mojo, the same steps through HostExec's gemm and the
#: same scalar functions (x_decomp/lanczos_step.mojo), so the words agree.
#: The scalar steps moved to the cells' flush-to-zero arithmetic (alpha's
#: halves add in float32, beta through the correctly rounded sqrt, 1 / beta
#: through the correctly rounded division): FAST Apple's words change.
# (Sweep 2026-11-15: comptime KPCA_FAST_LANCZOS_DEV removed; always True, nothing read it.)


def lz_sub_kernel(w: F32Ptr, t: F32Ptr, ab: F32Ptr, c: F32Ptr, j: Int32, add: Int32, n: Int32):
    """w -= t; thread 0 also folds c[j] into alpha[j] (stored, or added on
    the second pass)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        w.unsafe_store(i, lz_w(w.unsafe_load(i), t.unsafe_load(i)))
    if i == 0:
        ab.unsafe_store(Int(j), lz_alpha(ab.unsafe_load(Int(j)), c.unsafe_load(Int(j)), Int(add) != 0))


def lz_scale_kernel(w: F32Ptr, dot: F32Ptr, ab: F32Ptr, q: F32Ptr, brk: F32Ptr, j: Int32, cap: Int32, n: Int32):
    """beta[j] (an exact 0 at a breakdown, x_decomp/lanczos_step.mojo
    `lz_kept`) and q_{j+1} = w / beta (0 at a breakdown; `_dev_breakdown`
    then writes it). Every thread forms the same beta; thread 0 stores it
    and, at the segment's first breakdown, its step in brk[0] (launches run
    in stream order, so the first one sets it)."""
    var beta_prev = ab.unsafe_load(Int(cap) + Int(j) - 1) if Int(j) > 0 else Float32(0)
    var b = lz_kept(lz_beta(dot.unsafe_load(0)), ab.unsafe_load(Int(j)), beta_prev)
    var s = lz_inv(b)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i == 0:
        ab.unsafe_store(Int(cap) + Int(j), b)
        if b == Float32(0) and brk.unsafe_load(0) < Float32(0):
            brk.unsafe_store(0, Float32(Int(j)))
    if i < Int(n):
        q.unsafe_store(i, lz_q(w.unsafe_load(i), s))


def lz_flag_kernel(brk: F32Ptr):
    """brk[0] = -1: no breakdown seen in this segment yet."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        brk.unsafe_store(0, Float32(-1))


def lz_break_kernel(w: F32Ptr, seed: UInt64, n: Int32):
    """w = the breakdown vector (x_decomp/lanczos_step.mojo `lz_break_word`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        w.unsafe_store(i, lz_break_word(seed, i))


def lz_wsub_kernel(w: F32Ptr, t: F32Ptr, n: Int32):
    """w -= t (a breakdown vector's Gram-Schmidt pass: no alpha)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        w.unsafe_store(i, lz_w(w.unsafe_load(i), t.unsafe_load(i)))


def lz_break_scale_kernel(w: F32Ptr, dot: F32Ptr, ab: F32Ptr, q: F32Ptr, j: Int32, cap: Int32, n: Int32):
    """q_{j+1} = u / ||u|| for the orthogonalized breakdown vector u; an
    exhausted basis leaves q_{j+1} at 0 and stores LZ_EXHAUSTED as beta[j]."""
    var s = lz_break_inv(dot.unsafe_load(0))
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if s == Float32(0):
        if i == 0:
            ab.unsafe_store(Int(cap) + Int(j), LZ_EXHAUSTED)
        return
    if i < Int(n):
        q.unsafe_store(i, lz_q(w.unsafe_load(i), s))


def dev_lanczos_run(ia: Int, iq: Int, iab: Int, n: Int, j0: Int, j1: Int, cap: Int) raises -> Int:
    """`dev_lanczos_py`'s typed body: Lanczos steps j0 .. j1-1 (see the module
    docstring), enqueued, on pool buffers ia (n x n), iq (the basis, cap + 1
    rows) and iab (2 cap floats); returns the step count.

    Breakdowns (lane nf-leftovers, 2026-12-02; x_decomp/lanczos_step.mojo
    LZ_BREAK_REL): the steps run enqueued as before; the scale step marks
    the first zero beta of a segment in one device word, read once per
    segment (one sync per batch without a breakdown; the driver's download
    of ab follows it). A zero beta at step jj (jj + 1 < n) discards the
    steps after it:
    `_dev_breakdown` writes q_{jj+1} and the steps jj+1 .. j1-1 run again, so
    the words are the host twin's, which takes the breakdown inside its loop.
    An exhausted basis (beta[jj] = LZ_EXHAUSTED) ends the batch; the driver
    stops at it."""
    if j1 > cap or j0 > j1 or n < 1:
        raise Error("x_decomp: dev_lanczos steps out of range")
    var pa = _ptr(ia, n * n)
    var pq = _ptr(iq, (cap + 1) * n)
    var pab = _ptr(iab, 2 * cap)
    var ns = max(gemm_scratch(n, n, 1), gemm_scratch(cap, n, 1), gemm_scratch(n, cap, 1), gemm_scratch(1, n, 1), 1)
    var wid = pool_alloc(n)
    var tid = pool_alloc(n)
    var cid = pool_alloc(max(cap, 1))
    var did = pool_alloc(1)
    var sid = pool_alloc(ns)
    var bid = pool_alloc(1)
    var pw = _ptr(wid, n)
    var pt = _ptr(tid, n)
    var pc = _ptr(cid, cap)
    var pd = _ptr(did, 1)
    var ps = _ptr(sid, ns)
    var pb = _ptr(bid, 1)
    var ctx = xd_ctx()
    var ab_buf = pool_buffer(iab, 2 * cap)
    var brk_buf = pool_buffer(bid, 1)
    var hb = ctx.enqueue_create_host_buffer[DType.float32](1)
    var s0 = j0
    while s0 < j1:  # driver-loop: over the breakdown segments of one batch (one per breakdown)
        ctx.enqueue_function[lz_flag_kernel](pb, grid_dim=1, block_dim=1)
        for j in range(s0, j1):
            var qj = pq.unsafe_offset(j * n)
            launch_gemm(ctx, pa, qj, pw, ps, n, n, 1, False, False)
            for h in range(2):
                launch_gemm(ctx, pq, pw, pc, ps, j + 1, n, 1, False, False)
                launch_gemm(ctx, pq, pc, pt, ps, n, j + 1, 1, True, False)
                ctx.enqueue_function[lz_sub_kernel](pw, pt, pab, pc, Int32(j), Int32(h), Int32(n), grid_dim=_blocks(n), block_dim=TPB)
            launch_gemm(ctx, pw, pw, pd, ps, 1, n, 1, True, False)
            ctx.enqueue_function[lz_scale_kernel](
                pw, pd, pab, pq.unsafe_offset((j + 1) * n), pb, Int32(j), Int32(cap), Int32(n), grid_dim=_blocks(n), block_dim=TPB
            )
        # the segment's first breakdown (-1: none), one word per segment
        ctx.enqueue_copy(dst_ptr=hb.unsafe_ptr(), src_buf=brk_buf)
        ctx.synchronize()
        var broke = Int(hb.unsafe_ptr().unsafe_load(0))
        if broke < 0 or broke + 1 >= n:
            break
        if not _dev_breakdown(ctx, ab_buf, pq, pab, pw, pt, pc, pd, ps, n, broke, cap):
            break
        s0 = broke + 1
    _ = hb^
    _ = brk_buf^
    _ = ab_buf^
    pool_free(bid)
    pool_free(sid)
    pool_free(did)
    pool_free(cid)
    pool_free(tid)
    pool_free(wid)
    return j1 - j0


def _dev_breakdown(
    ctx: DeviceContext, ab_buf: DeviceBuffer[DType.float32], pq: F32Ptr, pab: F32Ptr, pw: F32Ptr, pt: F32Ptr, pc: F32Ptr, pd: F32Ptr, ps: F32Ptr,
    n: Int, j: Int, cap: Int,
) raises -> Bool:
    """q_{j+1} = the breakdown vector for slot j + 1, orthogonalized twice
    against q_0 .. q_j and normalized (the host twin
    x_decomp/lanczos_host.mojo `lanczos_breakdown_host`: the same products
    and scalar steps). One sync, for the exhausted test; False when the basis
    is exhausted (beta[j] = LZ_EXHAUSTED)."""
    ctx.enqueue_function[lz_break_kernel](pw, LZ_BREAK_SALT + UInt64(j + 1), Int32(n), grid_dim=_blocks(n), block_dim=TPB)
    for _ in range(2):  # driver-loop: over the two Gram-Schmidt passes
        launch_gemm(ctx, pq, pw, pc, ps, j + 1, n, 1, False, False)
        launch_gemm(ctx, pq, pc, pt, ps, n, j + 1, 1, True, False)
        ctx.enqueue_function[lz_wsub_kernel](pw, pt, Int32(n), grid_dim=_blocks(n), block_dim=TPB)
    launch_gemm(ctx, pw, pw, pd, ps, 1, n, 1, True, False)
    ctx.enqueue_function[lz_break_scale_kernel](
        pw, pd, pab, pq.unsafe_offset((j + 1) * n), Int32(j), Int32(cap), Int32(n), grid_dim=_blocks(n), block_dim=TPB
    )
    var hs = ctx.enqueue_create_host_buffer[DType.float32](1)
    var word = ab_buf.create_sub_buffer[DType.float32](cap + j, 1)
    ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=word)
    ctx.synchronize()
    _ = word^
    var ok = hs.unsafe_ptr().unsafe_load(0) != LZ_EXHAUSTED
    _ = hs^
    return ok


#: lane/apple-fast-gap-linalg2-kpca: IPCA_FAST_DEV, the FAST + Apple default
#: (M3 A/B, one run per arm: incremental-pca taxi 159 -> 136 ms, output digest
#: bit-identical; tag gl2k-ipca-dev-taxi): IncrementalPCA.fit stacks each batch
#: on the device instead of downloading the centered batch to stack it on the
#: host. No kernel of its own, and nothing read the constant any more (the
#: Python reader is gone), so IPCA_FAST_DEV went with its rollback.
# TOMBSTONE: MOJOLEARN_IPCA_FAST_DEV_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 91dc329408.
# Restore: git apply experiments/removed/MOJOLEARN_IPCA_FAST_DEV_OFF.patch; record in docs/TOMBSTONES.md.


def dev_eigh_tridiag_run(iab: Int, iw: Int, iz: Int, j: Int, cap: Int) raises -> Int:
    """The Lanczos projected solve on the device (lane n9-decomp-eigh-families,
    2026-11-09): T of the batch's own alphas (ab[0, j)) and betas (ab[cap,
    cap + j - 1)), read where `dev_lanczos_run` wrote them, through the
    executor op x_decomp/eigh_ops.mojo `eigh_op_tridiag` (bisection and
    twisted vectors, the Jacobi of T on a refusal) into the pool matrices w
    (1 x j, ascending) and z (j x j, eigenvector c in column c,
    sign-flipped). The host column runs `eigh_op_tridiag_host`
    (x_decomp/lanczos_host.mojo `eigh_tridiag_host_run`). One sync, for the
    status word: a solve that holds on neither route raises.

    Before, the driver (bindings/mani_decomp_native.mojo) assembled T as a
    j x j host matrix and ran the dense eigh on it (an upload of j^2 floats
    and the dense route per basis round)."""
    if j < 1 or j > cap:
        raise Error("x_decomp: the Lanczos projected solve needs 1 <= j <= cap, got j=" + String(j) + " cap=" + String(cap))
    var source = pool_buffer(iab, 2 * cap)
    var weights = pool_buffer(iw, j)
    var vectors = pool_buffer(iz, j * j)
    var ctx = xd_ctx()
    var d = source.create_sub_buffer[DType.float32](0, j)
    var e = source.create_sub_buffer[DType.float32](cap, max(j - 1, 1))
    var w = weights.create_sub_buffer[DType.float32](0, j)
    var z = vectors.create_sub_buffer[DType.float32](0, j * j)
    var gate = step_gate_open_word(ctx)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    var scratch = ctx.enqueue_create_buffer[DType.float32](eigh_op_tridiag_words(j))
    eigh_op_tridiag(ctx, gate, d, e, w, z, status, j, F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr())))
    var hs = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    var bad = Int(hs.unsafe_ptr().unsafe_load(0))
    _ = d^
    _ = e^
    _ = w^
    _ = z^
    _ = source^
    _ = weights^
    _ = vectors^
    _ = gate^
    _ = status^
    _ = scratch^
    _ = hs^
    if bad != 0:
        raise Error(
            "x_decomp: the Lanczos projected tridiagonal solve (j = " + String(j) + ") did not hold on the"
            " bisection route nor on its Jacobi fallback. An unconverged decomposition is not returned as if"
            " it were one; check the input for NaN or infinity and rescale columns of very different size."
        )
    return j
