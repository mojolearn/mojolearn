# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR ALGEBRA OF A MATRIX LENT WHERE IT LIES (lane w890, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): the x_decomp table's operations XD_DEV_LEND .. XD_DEV_QR_R (x_decomp/descriptor_schema.mojo), GPU images only.

A call of the linear algebra given a matrix a Session, or a caller, lent on the device (the schema's "device_read") lends
this family's context to the session first (`dev_lend_run`), so every operation of its kit runs on the queue that wrote the
matrix. The matrix is copied into a pool id once (the factorizations work in place, and a lent array is never written), the
kit's operations run on pool ids as they always have, and the answer's words are copied from their pool id into the
RESULT's own device memory.

The other operations here are the host-address operations' own launches on pool ids, for the steps a call given host arrays
runs between two host addresses: the same kernels in the same order, so the same words. Two kernels move data and compute
nothing: `part_kernel` (the part of a square matrix a function reads) and `permute_kernel` (an axis order).

A pool id's buffer outlives the launches queued on it; a buffer made here is named after the wait. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from cholesky.checks.potrf import (
    CHOL_ELEM_TPB, CHOL_NB_PINNED, CHOL_PANEL_TPB, add_jitter, chol_default_nb_hint, chol_nb_for, chol_workspace_floats,
    potrf_lower,
)
from cholesky.checks.trsm import cho_solve
from cholesky.estimator import triangular_solve_on
from core.admitted_finite_status import enqueue_finite_word
from core.device_fields import device_answer_end, device_view
from core.device_zero import enqueue_fill_addr
from core.fn_entry_kit import FN_F32
from core.identity_trace import IdentityTrace
from core.neural_context import ctx_lend, ctx_lend_back
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.device import (
    DevExec, LU_SCAL_LEN, TPB, XD_CTX_SLOT, _blocks, _down, _down_i, _p, launch_lu, launch_lu_solve, norm_launch,
    pivot_order_launch, xd_ctx,
)
from x_decomp.descriptor_ops import xd_f32, xd_float, xd_i32
from x_decomp.descriptor_schema import (
    XD_DEV_CHOL, XD_DEV_CHO_SOLVE, XD_DEV_FROM_LENT, XD_DEV_LEND, XD_DEV_LENT_FILL, XD_DEV_LENT_FINITE, XD_DEV_LU_SOLVE_T,
    XD_DEV_NORM, XD_DEV_PART, XD_DEV_PERMUTE, XD_DEV_PIVOT_ORDER, XD_DEV_QR_R, XD_DEV_SVDVALS, XD_DEV_SVD_TO,
    XD_DEV_TO_LENT, XD_DEV_TRSM, XD_PART_DIAGONAL, XD_PART_LOWER, XD_PART_SYM_LOWER, XD_PART_SYM_UPPER,
    XD_PART_TRIDIAGONAL, XD_PART_UPPER, xd_dim,
)
from x_decomp.householder_qr import qr_factor, qr_slice_count
from x_decomp.linalg_public_device import device_svdvals_into
from x_decomp.resident import pool_buffer, pool_exchange
from x_decomp.qr_bounded import QRB_CELLS

comptime _I32_MAX = 2147483647


def dev_lend_run(on: Bool) raises -> Int:
    """The family's context and its pool's idle buffers lent to the session for this thread's call, or given back. 1 when
    this call lent them (it gives them back on every path), 0 when the thread had."""
    if on:
        if not ctx_lend[XD_CTX_SLOT]():
            return 0
        pool_exchange()
        return 1
    pool_exchange()
    ctx_lend_back[XD_CTX_SLOT]()
    return 1


def dev_from_lent_run(address: Int, dst: Int, n: Int) raises -> Int:
    """The n float32 words at device `address` into pool id `dst`: one copy. Waits. Returns n."""
    if n < 1:
        return 0
    var ctx = xd_ctx()
    var source = device_view[DType.float32](ctx, address, n)
    var target = pool_buffer(dst, n)
    ctx.enqueue_copy(dst_buf=target.create_sub_buffer[DType.float32](0, n), src_buf=source)
    ctx.synchronize()
    _ = source^
    _ = target^
    return n


def dev_to_lent_run(src: Int, address: Int, n: Int) raises -> Int:
    """Pool id `src`'s first n words into the answer's device memory at `address`, published. Waits. Returns n."""
    if n < 1:
        return 0
    var ctx = xd_ctx()
    var source = pool_buffer(src, n)
    var target = device_view[DType.float32](ctx, address, n)
    ctx.enqueue_copy(dst_buf=target, src_buf=source.create_sub_buffer[DType.float32](0, n))
    device_answer_end(ctx, address, n, FN_F32)
    _ = source^
    _ = target^
    return n


def dev_lent_finite_run(address: Int, n: Int) raises -> Int:
    """0 when the n float32 words at device `address` are finite, else 1: tested there, one word to the host."""
    if n < 1:
        return 0
    var ctx = xd_ctx()
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_finite_word(ctx, F32Ptr(unsafe_from_address=address), n, status, 0)
    var word = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=word.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    var flagged = Int(word.unsafe_ptr()[0])
    _ = word^
    _ = status^
    return 1 if flagged != 0 else 0


def dev_lent_fill_run(address: Int, n: Int, value: Float32) raises -> Int:
    """`value` in the n float32 words of the answer at device `address`. Waits. Returns n."""
    if n < 1:
        return 0
    var ctx = xd_ctx()
    enqueue_fill_addr[DType.float32](ctx, address, n, value)
    ctx.synchronize()
    return n


def dev_svd_to_run(ia: Int, si: Int, iv: Int, m: Int, n: Int) raises -> Int:
    """`dev_svd_run` with its values and vectors left on the device in the order its caller sorts them into: s (n,
    descending) into pool id `si` and Vt (n x n) into pool id `iv` (`DevExec.svd_desc_into`). Waits. Returns n."""
    if n <= 0 or m < n:
        raise Error("x_decomp: svd needs m >= n >= 1 (a tall matrix)")
    var cells = m * n
    if cells > _I32_MAX:
        raise Error("x_decomp: svd exceeds the Int32 index bound")
    var ctx = xd_ctx()
    var source = pool_buffer(ia, cells)
    var held_s = pool_buffer(si, n)
    var held_v = pool_buffer(iv, n * n)
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    var s = held_s.create_sub_buffer[DType.float32](0, n)
    var vt = held_v.create_sub_buffer[DType.float32](0, n * n)
    var tail = DevExec.svd_desc_into(ctx, da, m, n, QRB_CELLS, s, vt)
    ctx.synchronize()
    _ = tail^
    _ = da^
    _ = s^
    _ = vt^
    _ = source^
    _ = held_s^
    _ = held_v^
    return n


def part_kernel[part: Int](src: F32Ptr, dst: F32Ptr, n: Int32):
    """Cell (i, j) of the part of src a function reads (PART_*). No arithmetic on any value."""
    var nn = Int(n)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= nn * nn:
        return
    var i = t // nn
    var j = t - i * nn
    var at = t
    var kept = True
    comptime if part == PART_SYM_LOWER:
        at = max(i, j) * nn + min(i, j)
    elif part == PART_SYM_UPPER:
        at = min(i, j) * nn + max(i, j)
    elif part == PART_LOWER:
        kept = j <= i
    elif part == PART_UPPER:
        kept = j >= i
    elif part == PART_DIAGONAL:
        kept = i == j
    else:
        kept = j - i <= 1 and i - j <= 1
    dst.unsafe_store(t, src.unsafe_load(at) if kept else Float32(0))


def dev_part_run(src: Int, dst: Int, n: Int, part: Int) raises -> Int:
    """The PART_* `part` of the n x n pool matrix `src` into pool id `dst`: one launch, enqueued. Returns n."""
    if n < 1:
        return 0
    if n * n > _I32_MAX:
        raise Error("x_decomp: the matrix exceeds the Int32 index bound")
    var ctx = xd_ctx()
    var x = pool_buffer(src, n * n)
    var y = pool_buffer(dst, n * n)
    var grid = _blocks(n * n)
    if part == PART_SYM_LOWER:
        ctx.enqueue_function[part_kernel[PART_SYM_LOWER]](_p(x), _p(y), Int32(n), grid_dim=grid, block_dim=TPB)
    elif part == PART_SYM_UPPER:
        ctx.enqueue_function[part_kernel[PART_SYM_UPPER]](_p(x), _p(y), Int32(n), grid_dim=grid, block_dim=TPB)
    elif part == PART_LOWER:
        ctx.enqueue_function[part_kernel[PART_LOWER]](_p(x), _p(y), Int32(n), grid_dim=grid, block_dim=TPB)
    elif part == PART_UPPER:
        ctx.enqueue_function[part_kernel[PART_UPPER]](_p(x), _p(y), Int32(n), grid_dim=grid, block_dim=TPB)
    elif part == PART_DIAGONAL:
        ctx.enqueue_function[part_kernel[PART_DIAGONAL]](_p(x), _p(y), Int32(n), grid_dim=grid, block_dim=TPB)
    else:
        ctx.enqueue_function[part_kernel[PART_TRIDIAGONAL]](_p(x), _p(y), Int32(n), grid_dim=grid, block_dim=TPB)
    _ = x^  # the pool holds both buffers: read by the queued launch above
    _ = y^
    return n


def dev_chol_run(src: Int, dst: Int, n: Int) raises -> Int:
    """The Cholesky factor L (zeros above) of the whole symmetric n x n pool matrix `src`, no ridge, into pool id `dst`:
    the estimator's factorization (cholesky/estimator.mojo `cholesky_factor_host`'s launches). Waits. Returns 0, or the
    order of the leading minor that is not positive definite."""
    if n < 1:
        return 0
    var cells = n * n
    var ctx = xd_ctx()
    var source = pool_buffer(src, cells)
    var target = pool_buffer(dst, cells)
    var da = target.create_sub_buffer[DType.float32](0, cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    var ws = ctx.enqueue_create_buffer[DType.float32](chol_workspace_floats(n, chol_nb_for(n, CHOL_NB_PINNED)))
    var trace = IdentityTrace.disabled()
    add_jitter(ctx, da, n, Float32(0.0), CHOL_ELEM_TPB)
    var run = potrf_lower(ctx, da, ws, n, trace, chol_default_nb_hint(), CHOL_PANEL_TPB, CHOL_ELEM_TPB)
    ctx.synchronize()
    _ = ws^
    _ = da^
    _ = source^
    _ = target^
    return run.info


def dev_trsm_run(ia: Int, ib: Int, n: Int, nrhs: Int, lower: Bool, trans: Bool, unit: Bool) raises -> Int:
    """The n x nrhs pool matrix `ib` := T^-1 ib, T the triangle of pool matrix `ia` (`solve_triangular_device`'s launches).
    Waits. Returns n."""
    if n < 1 or nrhs < 1:
        return 0
    var ctx = xd_ctx()
    var held_a = pool_buffer(ia, n * n)
    var held_b = pool_buffer(ib, n * nrhs)
    var da = held_a.create_sub_buffer[DType.float32](0, n * n)
    var db = held_b.create_sub_buffer[DType.float32](0, n * nrhs)
    var operand = triangular_solve_on(ctx, da, db, n, nrhs, lower, trans, unit)
    ctx.synchronize()
    _ = operand^
    _ = da^
    _ = db^
    _ = held_a^
    _ = held_b^
    return n


def dev_cho_solve_run(il: Int, ib: Int, n: Int, nrhs: Int) raises -> Int:
    """The n x nrhs pool matrix `ib` := (L L^T)^-1 ib, L the lower triangle of pool matrix `il` (`cholesky_solve_host`'s
    launches). Waits. Returns n."""
    if n < 1 or nrhs < 1:
        return 0
    var ctx = xd_ctx()
    var held_l = pool_buffer(il, n * n)
    var held_b = pool_buffer(ib, n * nrhs)
    var dl = held_l.create_sub_buffer[DType.float32](0, n * n)
    var db = held_b.create_sub_buffer[DType.float32](0, n * nrhs)
    var trace = IdentityTrace.disabled()
    cho_solve(ctx, dl, db, n, nrhs, trace)
    ctx.synchronize()
    _ = dl^
    _ = db^
    _ = held_l^
    _ = held_b^
    return n


def dev_norm_run(ix: Int, dst: Int, outer: Int, length: Int, inner: Int, kind: Int, p: Float32) raises -> Int:
    """XD_NORM of the (outer, length, inner) words of pool id `ix` into pool id `dst` (outer x inner values). Waits. Returns
    the count of values."""
    var count = outer * inner
    if count < 1 or length < 1:
        return 0
    var ctx = xd_ctx()
    var x = pool_buffer(ix, count * length)
    var y = pool_buffer(dst, count)
    var held = norm_launch(ctx, _p(x), _p(y), outer, length, inner, kind, p)
    ctx.synchronize()
    _ = held^
    _ = x^
    _ = y^
    return count


def dev_lu_solve_t_run(ia: Int, ib: Int, ix: Int, pinf: F32Ptr, n: Int, nrhs: Int) raises -> Int:
    """`dev_lu_gesv_run` for the transposed system: X = A^-T B by lu_factor's launches and lu_solve(trans=1)'s, A and B left
    as they are; info (one word) into host memory at pinf. Waits. Returns n."""
    if n < 1 or nrhs < 1:
        return 0
    if n * n > _I32_MAX or n * nrhs > _I32_MAX:
        raise Error("x_decomp: the transposed solve exceeds the Int32 index bound")
    var ctx = xd_ctx()
    var sa = pool_buffer(ia, n * n)
    var sb = pool_buffer(ib, n * nrhs)
    var sx = pool_buffer(ix, n * nrhs)
    var da = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_copy(dst_buf=da, src_buf=sa.create_sub_buffer[DType.float32](0, n * n))
    var ub = ctx.enqueue_create_buffer[DType.float32](n * nrhs)
    ctx.enqueue_copy(dst_buf=ub, src_buf=sb.create_sub_buffer[DType.float32](0, n * nrhs))
    var dp = ctx.enqueue_create_buffer[DType.int32](n)
    var di = ctx.enqueue_create_buffer[DType.float32](1)
    var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
    var dact = ctx.enqueue_create_buffer[DType.float32](n)
    var ui = ctx.enqueue_create_buffer[DType.float32](n)
    var pp = I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr()))
    launch_lu(ctx, _p(da), pp, _p(di), _p(ds), _p(dact), n)
    ctx.synchronize()
    launch_lu_solve(ctx, _p(da), pp, _p(ub), _p(ui), _p(sx), n, nrhs, 1)
    _down(ctx, di, pinf, 1)
    ctx.synchronize()
    _ = da^
    _ = ub^
    _ = dp^
    _ = di^
    _ = ds^
    _ = dact^
    _ = ui^
    _ = sa^
    _ = sb^
    _ = sx^
    return n


def permute_kernel(src: F32Ptr, dst: F32Ptr, words: MutPointer[Int64, MutAnyOrigin], nd: Int64, count: Int64):
    """Word t of the C-order output: words[axis] is its extent there, words[nd + axis] the input's stride. No arithmetic on
    any value."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    var rest = t
    var offset = 0
    for axis in range(Int(nd) - 1, -1, -1):
        var extent = Int(words.unsafe_load(axis))
        offset += (rest % extent) * Int(words.unsafe_load(Int(nd) + axis))
        rest //= extent
    dst.unsafe_store(t, src.unsafe_load(offset))


def dev_permute_run(src: Int, dst: Int, p: List[Int]) raises -> Int:
    """Pool id `src` with its axes in another order into pool id `dst`: p = [src, dst, nd, the output's eight extents, the
    input's stride along each]. Waits. Returns the word count."""
    var nd = p[2]
    if nd < 1 or nd > 8:
        raise Error("x_decomp: an axis order needs 1 to 8 axes")
    var count = 1
    for axis in range(nd):  # small-loop(the array's axes)
        count *= p[3 + axis]
    if count < 1:
        return 0
    var ctx = xd_ctx()
    var x = pool_buffer(src, count)
    var y = pool_buffer(dst, count)
    var stage = ctx.enqueue_create_host_buffer[DType.int64](2 * nd)
    var at = stage.unsafe_ptr()
    for axis in range(nd):  # small-loop(the array's axes)
        at[axis] = Int64(p[3 + axis])
        at[nd + axis] = Int64(p[11 + axis])
    var words = ctx.enqueue_create_buffer[DType.int64](2 * nd)
    ctx.enqueue_copy(dst_buf=words, src_ptr=at)
    ctx.enqueue_function[permute_kernel](
        _p(x), _p(y), words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int64(nd), Int64(count),
        grid_dim=_blocks(count), block_dim=TPB,
    )
    ctx.synchronize()
    _ = stage^
    _ = words^
    _ = x^
    _ = y^
    return count


def dev_pivot_order_run(ix: Int, order: I32Ptr, m: Int, n: Int, parts: Int) raises -> Int:
    """XD_PIVOT_ORDER of pool matrix `ix`: the order (n int32) into host memory at `order`. Waits. Returns n."""
    if m < 1 or n < 1:
        return 0
    var ctx = xd_ctx()
    var x = pool_buffer(ix, m * n * parts)
    var dp = ctx.enqueue_create_buffer[DType.int32](n)
    var held = pivot_order_launch(ctx, _p(x), I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr())), m, n, parts)
    _down_i(ctx, dp, order, n)
    ctx.synchronize()
    _ = held^
    _ = dp^
    _ = x^
    return n


def dev_svdvals_run(ix: Int, si: Int, m: Int, n: Int) raises -> Int:
    """The n singular values, descending, of the tall m x n pool matrix `ix` into pool id `si`: linalg.svdvals' body
    (`device_svdvals_into`) on a device copy. Waits. Returns n."""
    var ctx = xd_ctx()
    var x = pool_buffer(ix, m * n)
    var held = pool_buffer(si, n)
    var da = ctx.enqueue_create_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=da, src_buf=x.create_sub_buffer[DType.float32](0, m * n))
    var s = held.create_sub_buffer[DType.float32](0, n)
    device_svdvals_into(ctx, da, s, m, n)
    ctx.synchronize()
    _ = da^
    _ = s^
    _ = x^
    _ = held^
    return n


def dev_qr_r_run(ix: Int, ir: Int, m: Int, n: Int) raises -> Int:
    """R (n x n) of the tall m x n pool matrix `ix` into pool id `ir`: linalg.qr(mode='r')'s body (`qr_factor`) on a device
    copy. Waits. Returns n."""
    if n < 1 or m < n:
        raise Error("x_decomp: qr_r needs m >= n >= 1 (a tall matrix)")
    var ctx = xd_ctx()
    var x = pool_buffer(ix, m * n)
    var held = pool_buffer(ir, n * n)
    var da = ctx.enqueue_create_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=da, src_buf=x.create_sub_buffer[DType.float32](0, m * n))
    var scratch = ctx.enqueue_create_buffer[DType.float32](qr_slice_count(m, n) * n * n)
    var r = held.create_sub_buffer[DType.float32](0, n * n)
    ctx.synchronize()
    _ = qr_factor(ctx, da, scratch, r, m, n)
    ctx.synchronize()
    _ = da^
    _ = scratch^
    _ = r^
    _ = x^
    _ = held^
    return n


def xd_lent_op(op: Int, p: List[Int], floats: Int, a: List[Int]) raises -> Int:
    """The operations of this module (x_decomp/descriptor_resident.mojo `xd_resident_op`, past its own)."""
    if op == XD_DEV_LEND:
        return dev_lend_run(p[0] != 0)
    if op == XD_DEV_FROM_LENT:
        return dev_from_lent_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_TO_LENT:
        return dev_to_lent_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_LENT_FINITE:
        return dev_lent_finite_run(p[0], xd_dim(p[1]))
    if op == XD_DEV_LENT_FILL:
        return dev_lent_fill_run(p[0], xd_dim(p[1]), Float32(xd_float(floats, 0)))
    if op == XD_DEV_SVD_TO:
        return dev_svd_to_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_PART:
        return dev_part_run(p[0], p[1], xd_dim(p[2]), p[3])
    if op == XD_DEV_CHOL:
        return dev_chol_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_TRSM:
        return dev_trsm_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]), p[4] != 0, p[5] != 0, p[6] != 0)
    if op == XD_DEV_CHO_SOLVE:
        return dev_cho_solve_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]))
    if op == XD_DEV_NORM:
        return dev_norm_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]), xd_dim(p[4]), p[5], Float32(xd_float(floats, 0)))
    if op == XD_DEV_LU_SOLVE_T:
        return dev_lu_solve_t_run(p[0], p[1], p[2], xd_f32(a[0]), xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_PERMUTE:
        return dev_permute_run(p[0], p[1], p)
    if op == XD_DEV_PIVOT_ORDER:
        return dev_pivot_order_run(p[0], xd_i32(a[0]), xd_dim(p[1]), xd_dim(p[2]), p[3])
    if op == XD_DEV_SVDVALS:
        return dev_svdvals_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]))
    if op == XD_DEV_QR_R:
        return dev_qr_r_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]))
    raise Error("x_decomp native ABI: unknown resident operation " + String(op))
