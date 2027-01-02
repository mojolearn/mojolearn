# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KIT'S OPERATIONS ON BINARY64 MATRICES OF THE POOL (lane S10e, 2027-01-02): x_decomp/descriptor_schema.mojo's XD_WIDE beside a resident
operation. A matrix of n such numbers is 2 n float32 words of the pool (x_decomp/resident.mojo), read as 64-bit ones; the pool's own copies
(XD_DEV_ALLOC, _FREE, _UPLOAD, _DOWNLOAD, _FROM_LENT) move them without knowing. The launches are the float32 operations' own, of the one kernel
over the word W (x_decomp/device.mojo `launch_*`, `svd_desc_into`, qr_sliced_device.mojo, moves_device.mojo, select_dev.mojo). What has no such
form: x_decomp/wide_ops.mojo's note.

Enqueued, no wait, as the float32 forms; the QR, the SVD, the finite test and the copy into an answer wait, as theirs do. CARE: once a kit
operation. No state. Unsafe memory operations: the addresses of the pool's buffers, which it keeps."""
from core.device_lent import LENT_INFINITE, LENT_NAN, device_answer_end, device_view, lent_marks
from core.fn_entry_kit import FN_F64
from core.d64_words import dcanon, dfrom_f32, dw
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from x_decomp.cells import F32Ptr, I32Ptr, QrWords, ew_wide_serves
from x_decomp.descriptor_schema import (
    XD_DEV_ABSMAX, XD_DEV_COLSUM, XD_DEV_EW, XD_DEV_EYE, XD_DEV_FINITE, XD_DEV_GEMM, XD_DEV_GEQRF, XD_DEV_LU_GESV, XD_DEV_MOVE, XD_DEV_ORGQR,
    XD_DEV_PIVOT_ORDER, XD_DEV_REDUCE,
    XD_DEV_ROWSUM, XD_DEV_SVD_TO, XD_DEV_TO_LENT, XD_DEV_TRIU, XD_DEV_WIDEN, xd_dim, xd_wide_refused,
)
from x_decomp.device import (
    DevExec, TPB, _blocks, absmax_scratch, colsum_scratch, gemm_scratch, launch_absmax, launch_colsum, launch_ew, launch_gemm, launch_rowsum,
    pivot_order_down, rowsum_scratch, xd_ctx,
)
from x_decomp.moves import MOVE_FILL0, MOVE_LAST, MOVE_TAKE_ROWS
from x_decomp.moves_device import launch_move
from x_decomp.qr_bounded import QRB_CELLS
from x_decomp.qr_sliced_device import qs_geqrf_device, qs_geqrf_words, qs_orgqr_device, qs_orgqr_words
from x_decomp.request_floats import xd_f32
from x_decomp.resident import _ptr, pool_alloc, pool_buffer, pool_free
from x_decomp.resident_qr import RQ_TPB, eye_kernel, triu_rows_kernel
from x_decomp.resident_train import dev_lu_gesv_run
from x_decomp.select_dev import enqueue_sel_reduce
from x_decomp.select_ops import SEL_LAST

comptime W64 = DType.uint64
comptime WideP = QrWords[W64]
comptime _MOST = 2147483647


def _at(id: Int, count: Int) raises -> WideP:
    """The first `count` numbers of pool matrix `id`."""
    return WideP(unsafe_from_address=Int(_ptr(id, 2 * max(count, 1))))


def _bounded(cells: Int) raises -> Int:
    if cells > _MOST // 2:
        raise Error("x_decomp: a float64 matrix of the pool has fewer than 2^30 numbers")
    return cells


def _view(ctx: DeviceContext, id: Int, count: Int) raises -> DeviceBuffer[W64]:
    """The same as a buffer, which owns nothing: the pool's stays live until its owner frees the id."""
    return device_view[W64](ctx, Int(_at(id, count)), max(count, 1))


def widen_kernel(src: F32Ptr, dst: WideP, count: Int32):
    """dst[t] = src[t], exactly."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst.unsafe_store(t, dcanon(dfrom_f32(src.unsafe_load(t))))


def _svd(a: Int, s: Int, vt: Int, m: Int, n: Int) raises -> Int:
    """x_decomp/resident.mojo `dev_svd_to_run`."""
    if n < 1 or m < n:
        raise Error("x_decomp: svd needs m >= n >= 1 (a tall matrix)")
    var cells = _bounded(m * n)
    var ctx = xd_ctx()
    var source = _view(ctx, a, cells)
    var da = ctx.enqueue_create_buffer[W64](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source)
    var ds = _view(ctx, s, n)
    var dv = _view(ctx, vt, n * n)
    var tail = DevExec.svd_desc_into(ctx, da, m, n, QRB_CELLS, ds, dv)
    ctx.synchronize()
    _ = tail^  # read by the launches the wait ended
    _ = da^
    _ = source^
    _ = ds^
    _ = dv^
    return n


def _geqrf(a: Int, h: Int, t: Int, m: Int, n: Int) raises -> Int:
    """x_decomp/resident_qr.mojo `dev_geqrf_run`."""
    if m < 1 or n < 1:
        raise Error("x_decomp: geqrf needs m, n >= 1")
    var cells = _bounded(m * n)
    var kk = min(m, n)
    var ctx = xd_ctx()
    var source = _view(ctx, a, cells)
    var dh = _view(ctx, h, cells)
    var dt = _view(ctx, t, kk)
    ctx.enqueue_copy(dst_buf=dh, src_buf=source)
    var scratch = ctx.enqueue_create_buffer[W64](qs_geqrf_words(m, n))
    qs_geqrf_device(ctx, dh, dt, m, n, WideP(unsafe_from_address=Int(scratch.unsafe_ptr())))
    ctx.synchronize()
    _ = scratch^  # read by the launches the wait ended
    _ = source^
    _ = dh^
    _ = dt^
    return kk


def _orgqr(h: Int, t: Int, q: Int, m: Int, n: Int, kk: Int, qc: Int) raises -> Int:
    """x_decomp/resident_qr.mojo `dev_orgqr_run`."""
    if m < 1 or n < 1 or kk > min(m, n) or qc > m or qc < 1:
        raise Error("x_decomp: orgqr needs 1 <= qc <= m and kk <= min(m, n)")
    var ctx = xd_ctx()
    var dh = _view(ctx, h, _bounded(m * n))
    var dt = _view(ctx, t, kk)
    var dq = _view(ctx, q, _bounded(m * qc))
    var scratch = ctx.enqueue_create_buffer[W64](qs_orgqr_words(m, qc))
    qs_orgqr_device(ctx, dh, dt, dq, m, n, kk, qc, WideP(unsafe_from_address=Int(scratch.unsafe_ptr())))
    ctx.synchronize()
    _ = scratch^  # read by the launches the wait ended
    _ = dh^
    _ = dt^
    _ = dq^
    return qc


def xd_wide_device_op(op: Int, a: List[Int], p: List[Int], floats: Int) raises -> Int:
    """Resident operation `op` (without XD_WIDE) on binary64 matrices; the request is the float32 operation's."""
    if op == XD_DEV_LU_GESV:
        var told = F32Ptr(unsafe_from_address=Int(0)) if a[0] == 0 else xd_f32(a[0])
        _ = _bounded(xd_dim(p[3]) * xd_dim(p[3]))
        _ = _bounded(xd_dim(p[3]) * xd_dim(p[4]))
        return dev_lu_gesv_run[W64](p[0], p[1], p[2], told, p[3], p[4])
    if op == XD_DEV_PIVOT_ORDER:
        var m = xd_dim(p[1])
        var n = xd_dim(p[2])
        if m < 1 or n < 1:
            return 0
        if a[0] == 0:
            raise Error("x_decomp: null int32 buffer address")
        var tolerance = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=floats)[unsafe_offset=0]
        pivot_order_down(xd_ctx(), _at(p[0], _bounded(m * n * p[3])), I32Ptr(unsafe_from_address=a[0]), m, n, p[3], xd_dim(p[4]), dw(tolerance))
        return n
    if op == XD_DEV_EW:
        var count = _bounded(xd_dim(p[5]))
        var d = xd_dim(p[6])
        if d < 1:
            raise Error("x_decomp: ew needs a positive row width")
        if not ew_wide_serves(p[4]):
            raise Error("NotImplementedError: x_decomp: elementwise operation " + String(p[4]) + " has no float64 form")
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=floats)[unsafe_offset=0]
        launch_ew(xd_ctx(), p[4], _at(p[0], count), _at(p[1], xd_dim(p[7])), p[8], _at(p[2], xd_dim(p[9])), p[10], _at(p[3], count), count, d,
                  dw(s))
        return count
    if op == XD_DEV_GEMM:
        var m = xd_dim(p[3])
        var k = xd_dim(p[4])
        var n = xd_dim(p[5])
        _ = _bounded(m * k)
        _ = _bounded(k * n)
        var cells = _bounded(m * n)
        var ns = gemm_scratch(m, k, n)
        var sid = pool_alloc(2 * max(ns, 1))
        launch_gemm(xd_ctx(), _at(p[0], m * k), _at(p[1], k * n), _at(p[2], cells), _at(sid, ns), m, k, n, p[6] != 0, p[7] != 0)
        pool_free(sid)
        return cells
    if op == XD_DEV_COLSUM or op == XD_DEV_ROWSUM:
        var n = xd_dim(p[2])
        var d = xd_dim(p[3])
        var columns = op == XD_DEV_COLSUM
        var ns = colsum_scratch(n, d) if columns else rowsum_scratch(n, d)
        var sid = pool_alloc(2 * max(ns, 1))
        if columns:
            launch_colsum(xd_ctx(), _at(p[0], n * d), _at(p[1], d), _at(sid, ns), n, d)
        else:
            launch_rowsum(xd_ctx(), _at(p[0], n * d), _at(p[1], n), _at(sid, ns), n, d)
        pool_free(sid)
        return d if columns else n
    if op == XD_DEV_MOVE:
        if p[3] < MOVE_TAKE_ROWS or p[3] > MOVE_LAST:
            raise Error("x_decomp: unknown move op")
        if p[3] != MOVE_FILL0 and p[5] <= 0 and p[4] > 0:
            raise Error("x_decomp: move needs a positive width")
        launch_move(xd_ctx(), p[3], _at(p[0], xd_dim(p[10])), _ptr(p[1], max(p[12], 1)), _at(p[2], xd_dim(p[11])), xd_dim(p[4]), xd_dim(p[5]),
                    xd_dim(p[6]), xd_dim(p[7]), xd_dim(p[8]), xd_dim(p[9]))
        return p[4]
    if op == XD_DEV_REDUCE:
        if p[2] < 1 or p[3] < 0 or p[3] > SEL_LAST:
            raise Error("x_decomp: reduce needs a value or more and a known op")
        enqueue_sel_reduce(_at(p[0], p[2]), p[2], p[3], _at(p[1], 1))
        return 1
    if op == XD_DEV_ABSMAX:
        var n = xd_dim(p[2])
        var d = xd_dim(p[3])
        var by_col = p[4] != 0
        var count = d if by_col else n
        var ns = absmax_scratch(n, d, by_col)
        var sid = pool_alloc(2 * max(ns, 1))
        launch_absmax(xd_ctx(), _at(p[0], n * d), _at(p[1], count), _at(sid, ns), n, d, by_col)
        pool_free(sid)
        return count
    if op == XD_DEV_SVD_TO:
        return _svd(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_GEQRF:
        return _geqrf(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_ORGQR:
        return _orgqr(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]), xd_dim(p[5]), xd_dim(p[6]))
    if op == XD_DEV_TRIU:
        var cells = _bounded(xd_dim(p[2]) * xd_dim(p[3]))
        if cells > 0:
            xd_ctx().enqueue_function[triu_rows_kernel[W64]](_at(p[0], cells), _at(p[1], cells), Int32(p[2]), Int32(p[3]),
                                                            grid_dim=(cells + RQ_TPB - 1) // RQ_TPB, block_dim=RQ_TPB)
        return cells
    if op == XD_DEV_EYE:
        var cells = _bounded(xd_dim(p[1]) * xd_dim(p[2]))
        if cells > 0:
            xd_ctx().enqueue_function[eye_kernel[W64]](_at(p[0], cells), Int32(cells), Int32(p[2]), grid_dim=(cells + RQ_TPB - 1) // RQ_TPB,
                                                      block_dim=RQ_TPB)
        return cells
    if op == XD_DEV_FINITE:
        return 1 if lent_marks[W64](xd_ctx(), Int(_at(p[0], p[1])), xd_dim(p[1])) & (LENT_NAN | LENT_INFINITE) != 0 else 0
    if op == XD_DEV_TO_LENT:
        var count = xd_dim(p[2])
        if count > 0:
            var ctx = xd_ctx()
            var source = _view(ctx, p[0], count)
            var target = device_view[W64](ctx, p[1], count)
            ctx.enqueue_copy(dst_buf=target, src_buf=source)
            device_answer_end(ctx, p[1], count, FN_F64)
            _ = source^  # views, read by the copy the wait ended
            _ = target^
        return count
    if op == XD_DEV_WIDEN:
        var count = _bounded(xd_dim(p[2]))
        if count > 0:
            xd_ctx().enqueue_function[widen_kernel](_ptr(p[0], count), _at(p[1], count), Int32(count), grid_dim=_blocks(count), block_dim=TPB)
        return count
    raise xd_wide_refused(op)
