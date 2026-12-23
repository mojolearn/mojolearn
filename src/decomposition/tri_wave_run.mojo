# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF THE TRIANGULAR RECURRENCES (lane w746, 2026-12-23) on the host column and on this library's GPU: one matrix
(or one equation) through the one body decomposition/tri_wave_cells.mojo (its module note names the recurrences and the
waves). Every unit is a function of that file, called by the host's tasks and by the kernels alike, so the host column and
every GPU column make the same words.

THE HOST COLUMN. A wave's entries are split over the cores. THE GPU. One launch per wave, one thread per entry; one
upload of the operands, one download of the answer. The logarithm keeps its matrices on the device through its square
roots and reads n words (the columns' sums) once per root: how many roots it takes is known only from them.

CARE: once per call. No state: a second binary compiling this file holds nothing; the device context is the tridiagonal
functions' (decomposition/tridiag_fn_run.mojo TD_CTX_SLOT)."""
from max.gpu.host import DeviceContext

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _fp, _gid, _grid, _ip
from decomposition.tri_wave_cells import (
    TW_LOG, TW_LOG_ROOTS, TW_LOG_THETA, TW_NODES, TW_SIGN, TW_SQRT, tl_fold_unit, tl_norm_unit, tl_place_unit,
    tl_root_unit, tl_start_unit, tw_nodes, tw_spread_unit, tw_unit, tw_units, tw_waves,
)
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr


struct Planar(Copyable, Movable):
    """A rows x cols float32 matrix on the host, row-major, its real and imaginary parts apart; `im` holds no word for a
    real matrix."""
    var rows: Int
    var cols: Int
    var re: List[Float32]
    var im: List[Float32]

    def __init__(out self, rows: Int, cols: Int, complex: Bool):
        self.rows = rows
        self.cols = cols
        self.re = List[Float32](length=rows * cols, fill=Float32(0.0))
        self.im = List[Float32](length=rows * cols if complex else 0, fill=Float32(0.0))

    def is_complex(self) -> Bool:
        return len(self.im) > 0


# ---------------------------------------------------------------- the host column


def _host_waves[KIND: Int](m: Int, n: Int, ar: F32Ptr, ai: F32Ptr, br: F32Ptr, bi: F32Ptr, cr: F32Ptr, ci: F32Ptr,
                           flag: I32Ptr, smin: Float32):
    for d in range(tw_waves[KIND](m, n)):  # driver-loop: over the waves (each reads the ones before it)
        var units = tw_units[KIND](d, m, n)
        var tasks = host_predict_task_count_work(units, 16 * units * (d + 1))
        var chunk = host_predict_chunk(units, tasks)

        def entries(u: Int) {imm m, imm n, imm ar, imm ai, imm br, imm bi, imm cr, imm ci, imm flag, imm smin, imm d,
                             imm units, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, units)):  # parallel: this task's entries of the wave
                tw_unit[KIND](t, d, m, n, ar, ai, br, bi, cr, ci, flag, smin)

        host_parallelize(entries, tasks)


def _host_log(t: Planar, mut c: Planar):
    """log of an upper triangular complex matrix with no zero on its diagonal, on the host's cores."""
    var n = t.rows
    var cells = n * n
    var rl = t.copy()
    var sl = Planar(n, n, True)
    var xrl = List[Float32](length=n, fill=Float32(0.0))
    var xil = List[Float32](length=n, fill=Float32(0.0))
    var lrl = List[Float32](length=n, fill=Float32(0.0))
    var lil = List[Float32](length=n, fill=Float32(0.0))
    var sums = List[Float32](length=n, fill=Float32(0.0))
    var yrl = List[Float32](length=TW_NODES * cells, fill=Float32(0.0))
    var yil = List[Float32](length=TW_NODES * cells, fill=Float32(0.0))
    var fl = List[Int32](length=n, fill=Int32(0))
    var points = tw_nodes()
    var tr = _fp(t.re)
    var ti = _fp(t.im)
    var xr = _fp(xrl)
    var xi = _fp(xil)
    var lr = _fp(lrl)
    var li = _fp(lil)
    var sm = _fp(sums)
    var yr = _fp(yrl)
    var yi = _fp(yil)
    var flag = _ip(fl)
    var pt = _fp(points)
    var rr = _fp(rl.re)
    var ri = _fp(rl.im)
    var sr = _fp(sl.re)
    var si = _fp(sl.im)
    for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per call)
        tl_start_unit(i, n, tr, ti, xr, xi, lr, li)
    var roots = 0
    while roots < TW_LOG_ROOTS:  # driver-loop: over the square roots (each reads the last one's answer)

        def column(j: Int) {imm n, imm rr, imm ri, imm xr, imm xi, imm sm}:
            sm.unsafe_store(j, tl_norm_unit(j, n, rr, ri, xr, xi))

        host_parallelize(column, n, 2 * cells)
        if _largest(sums) <= TW_LOG_THETA:
            break
        _host_waves[TW_SQRT](n, n, rr, ri, yr, yi, sr, si, flag, Float32(0.0))
        for i in range(n):  # small-loop(the diagonal: n words, once per root)
            tl_root_unit(i, n, sr, si, xr, xi)
        swap(rr, sr)
        swap(ri, si)
        roots += 1
    for i in range(n):  # small-loop(the diagonal: n words, once per call)
        tl_place_unit(i, n, rr, ri, xr, xi)
    _host_waves[TW_LOG](n, n, rr, ri, pt, pt, yr, yi, flag, Float32(0.0))
    var cr = _fp(c.re)
    var ci = _fp(c.im)

    def row(i: Int) {imm n, imm roots, imm pt, imm yr, imm yi, imm lr, imm li, imm cr, imm ci}:
        for u in range(i * n, (i + 1) * n):  # parallel: this task's row
            tl_fold_unit(u, n, roots, pt + TW_NODES, yr, yi, lr, li, cr, ci)

    host_parallelize(row, n, 4 * TW_NODES * cells)
    _ = len(rl.re)  # every list is read through its pointer by the tasks above
    _ = len(rl.im)
    _ = len(sl.re)
    _ = len(sl.im)
    _ = len(xrl)
    _ = len(xil)
    _ = len(lrl)
    _ = len(lil)
    _ = len(sums)
    _ = len(yrl)
    _ = len(yil)
    _ = len(fl)
    _ = len(points)


def _largest(words: List[Float32]) -> Float32:
    var top = Float32(0.0)
    for i in range(len(words)):  # small-loop(one word per column)
        top = max(top, words[i])
    return top


# ---------------------------------------------------------------- the device column


def twk_wave_kernel[KIND: Int](ar: F32Ptr, ai: F32Ptr, br: F32Ptr, bi: F32Ptr, cr: F32Ptr, ci: F32Ptr, flag: I32Ptr,
                               d: Int64, m: Int64, n: Int64, units: Int64, smin: Float32):
    var t = _gid()
    if t < Int(units):
        tw_unit[KIND](t, Int(d), Int(m), Int(n), ar, ai, br, bi, cr, ci, flag, smin)


def tlk_start_kernel(tr: F32Ptr, ti: F32Ptr, xr: F32Ptr, xi: F32Ptr, lr: F32Ptr, li: F32Ptr, n: Int64):
    var i = _gid()
    if i < Int(n):
        tl_start_unit(i, Int(n), tr, ti, xr, xi, lr, li)


def tlk_norm_kernel(rr: F32Ptr, ri: F32Ptr, xr: F32Ptr, xi: F32Ptr, sums: F32Ptr, n: Int64):
    var j = _gid()
    if j < Int(n):
        sums.unsafe_store(j, tl_norm_unit(j, Int(n), rr, ri, xr, xi))


def tlk_root_kernel(rr: F32Ptr, ri: F32Ptr, xr: F32Ptr, xi: F32Ptr, n: Int64):
    var i = _gid()
    if i < Int(n):
        tl_root_unit(i, Int(n), rr, ri, xr, xi)


def tlk_place_kernel(rr: F32Ptr, ri: F32Ptr, xr: F32Ptr, xi: F32Ptr, n: Int64):
    var i = _gid()
    if i < Int(n):
        tl_place_unit(i, Int(n), rr, ri, xr, xi)


def tlk_fold_kernel(w: F32Ptr, yr: F32Ptr, yi: F32Ptr, lr: F32Ptr, li: F32Ptr, cr: F32Ptr, ci: F32Ptr, n: Int64,
                    roots: Int64):
    var t = _gid()
    if t < Int(n) * Int(n):
        tl_fold_unit(t, Int(n), Int(roots), w, yr, yi, lr, li, cr, ci)


def _device_waves[KIND: Int](ctx: DeviceContext, m: Int, n: Int, ar: F32Ptr, ai: F32Ptr, br: F32Ptr, bi: F32Ptr,
                             cr: F32Ptr, ci: F32Ptr, flag: I32Ptr, smin: Float32) raises:
    """One launch per wave (the caller holds every buffer to its own wait)."""
    for d in range(tw_waves[KIND](m, n)):  # driver-loop: over the waves
        var units = tw_units[KIND](d, m, n)
        ctx.enqueue_function[twk_wave_kernel[KIND]](ar, ai, br, bi, cr, ci, flag, Int64(d), Int64(m), Int64(n),
                                                    Int64(units), smin, grid_dim=_grid(units), block_dim=GE_TPB)


def _device_log(t: Planar, mut c: Planar) raises:
    """`_host_log` on this library's GPU."""
    var n = t.rows
    var cells = n * n
    var ctx = process_ctx[TD_CTX_SLOT]()
    var rrb = ctx.enqueue_create_buffer[DType.float32](cells)
    var rib = ctx.enqueue_create_buffer[DType.float32](cells)
    var srb = ctx.enqueue_create_buffer[DType.float32](cells)
    var sib = ctx.enqueue_create_buffer[DType.float32](cells)
    var xrb = ctx.enqueue_create_buffer[DType.float32](n)
    var xib = ctx.enqueue_create_buffer[DType.float32](n)
    var lrb = ctx.enqueue_create_buffer[DType.float32](n)
    var lib = ctx.enqueue_create_buffer[DType.float32](n)
    var smb = ctx.enqueue_create_buffer[DType.float32](n)
    var yrb = ctx.enqueue_create_buffer[DType.float32](TW_NODES * cells)
    var yib = ctx.enqueue_create_buffer[DType.float32](TW_NODES * cells)
    var crb = ctx.enqueue_create_buffer[DType.float32](cells)
    var cib = ctx.enqueue_create_buffer[DType.float32](cells)
    var flb = ctx.enqueue_create_buffer[DType.int32](n)
    var points = tw_nodes()
    var ptb = ctx.enqueue_create_buffer[DType.float32](2 * TW_NODES)
    var unb = ctx.enqueue_create_buffer[DType.float32](1)  # the operands a wave of this kind does not read
    var umb = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_buf=rrb, src_ptr=_fp(t.re))
    ctx.enqueue_copy(dst_buf=rib, src_ptr=_fp(t.im))
    ctx.enqueue_copy(dst_buf=ptb, src_ptr=_fp(points))
    srb.enqueue_fill(Float32(0.0))
    sib.enqueue_fill(Float32(0.0))
    flb.enqueue_fill(Int32(0))
    var rr = _dfp(rrb)
    var ri = _dfp(rib)
    var sr = _dfp(srb)
    var si = _dfp(sib)
    var xr = _dfp(xrb)
    var xi = _dfp(xib)
    var lr = _dfp(lrb)
    var li = _dfp(lib)
    var yr = _dfp(yrb)
    var yi = _dfp(yib)
    var pt = _dfp(ptb)
    var un = _dfp(unb)
    var um = _dfp(umb)
    var flag = _dip(flb)
    ctx.enqueue_function[tlk_start_kernel](rr, ri, xr, xi, lr, li, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
    var sums = List[Float32](length=n, fill=Float32(0.0))
    var roots = 0
    while roots < TW_LOG_ROOTS:  # driver-loop: over the square roots (one read of n words each)
        ctx.enqueue_function[tlk_norm_kernel](rr, ri, xr, xi, _dfp(smb), Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_fp(sums), src_buf=smb)
        ctx.synchronize()
        if _largest(sums) <= TW_LOG_THETA:
            break
        _device_waves[TW_SQRT](ctx, n, n, rr, ri, un, um, sr, si, flag, Float32(0.0))
        ctx.enqueue_function[tlk_root_kernel](sr, si, xr, xi, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        swap(rr, sr)
        swap(ri, si)
        roots += 1
    ctx.enqueue_function[tlk_place_kernel](rr, ri, xr, xi, Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
    _device_waves[TW_LOG](ctx, n, n, rr, ri, pt, um, yr, yi, flag, Float32(0.0))
    ctx.enqueue_function[tlk_fold_kernel](pt + TW_NODES, yr, yi, lr, li, _dfp(crb), _dfp(cib), Int64(n), Int64(roots),
                                          grid_dim=_grid(cells), block_dim=GE_TPB)
    ctx.enqueue_copy(dst_ptr=_fp(c.re), src_buf=crb)
    ctx.enqueue_copy(dst_ptr=_fp(c.im), src_buf=cib)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = rrb^
    _ = rib^
    _ = srb^
    _ = sib^
    _ = xrb^
    _ = xib^
    _ = lrb^
    _ = lib^
    _ = smb^
    _ = yrb^
    _ = yib^
    _ = crb^
    _ = cib^
    _ = flb^
    _ = ptb^
    _ = unb^
    _ = umb^
    _ = len(points)
    _ = len(sums)


# ---------------------------------------------------------------- both columns


def tw_run[KIND: Int, DEVICE: Bool](a: Planar, b: Planar, mut c: Planar, smin: Float32) raises -> Bool:
    """The recurrence KIND (not TW_LOG: `tw_log`) over c, m x n: a and b as `tw_unit` names them, both complex; whether a
    divisor was 0 (TW_SQRT: with a numerator above smin; TW_SYLVESTER: below smin, and taken as smin)."""
    var m = c.rows
    var n = c.cols
    var fl = List[Int32](length=m, fill=Int32(0))
    var side = n if KIND == TW_SIGN else 1
    var scratch = Planar(side, side, True)
    comptime own = KIND == TW_SIGN or KIND == TW_SQRT
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var arb = ctx.enqueue_create_buffer[DType.float32](a.rows * a.cols)
        var aib = ctx.enqueue_create_buffer[DType.float32](a.rows * a.cols)
        var b_words = n * n if KIND == TW_SIGN else max(b.rows * b.cols, 1)
        var brb = ctx.enqueue_create_buffer[DType.float32](b_words)
        var bib = ctx.enqueue_create_buffer[DType.float32](b_words)
        var crb = ctx.enqueue_create_buffer[DType.float32](m * n)
        var cib = ctx.enqueue_create_buffer[DType.float32](m * n)
        var flb = ctx.enqueue_create_buffer[DType.int32](m)
        ctx.enqueue_copy(dst_buf=arb, src_ptr=_fp(a.re))
        ctx.enqueue_copy(dst_buf=aib, src_ptr=_fp(a.im))
        comptime if not own:
            if b.rows * b.cols > 0:
                ctx.enqueue_copy(dst_buf=brb, src_ptr=_fp(b.re))
                ctx.enqueue_copy(dst_buf=bib, src_ptr=_fp(b.im))
        ctx.enqueue_copy(dst_buf=crb, src_ptr=_fp(c.re))
        ctx.enqueue_copy(dst_buf=cib, src_ptr=_fp(c.im))
        flb.enqueue_fill(Int32(0))
        _device_waves[KIND](ctx, m, n, _dfp(arb), _dfp(aib), _dfp(brb), _dfp(bib), _dfp(crb), _dfp(cib), _dip(flb), smin)
        ctx.enqueue_copy(dst_ptr=_fp(c.re), src_buf=crb)
        ctx.enqueue_copy(dst_ptr=_fp(c.im), src_buf=cib)
        ctx.enqueue_copy(dst_ptr=_ip(fl), src_buf=flb)
        ctx.synchronize()
        _ = arb^  # read by the queued launches and copies above: named past the drain
        _ = aib^
        _ = brb^
        _ = bib^
        _ = crb^
        _ = cib^
        _ = flb^
    else:
        var br = _fp(scratch.re)
        var bi = _fp(scratch.im)
        comptime if not own:
            br = _fp(b.re)
            bi = _fp(b.im)
        _host_waves[KIND](m, n, _fp(a.re), _fp(a.im), br, bi, _fp(c.re), _fp(c.im), _ip(fl), smin)
    var found = False
    for i in range(m):  # small-loop(one word per row, once per call)
        if fl[i] != Int32(0):
            found = True
    _ = len(scratch.re)  # read through their pointers above
    _ = len(scratch.im)
    _ = len(a.re)
    _ = len(b.re)
    return found


def twk_spread_kernel(tr: F32Ptr, ti: F32Ptr, gaps: F32Ptr, sums: F32Ptr, n: Int64):
    var j = _gid()
    if j < Int(n):
        tw_spread_unit(j, Int(n), tr, ti, gaps, sums)


def tw_spread[DEVICE: Bool](t: Planar, mut least: Float32, mut size: Float32) raises:
    """The smallest distance of two eigenvalues of an upper triangular complex matrix (or |T_00|, when that is smaller) and
    the 1-norm of its part above the diagonal: one unit per column."""
    var n = t.rows
    var gaps = List[Float32](length=n, fill=Float32(0.0))
    var sums = List[Float32](length=n, fill=Float32(0.0))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var trb = ctx.enqueue_create_buffer[DType.float32](n * n)
        var tib = ctx.enqueue_create_buffer[DType.float32](n * n)
        var gab = ctx.enqueue_create_buffer[DType.float32](n)
        var smb = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=trb, src_ptr=_fp(t.re))
        ctx.enqueue_copy(dst_buf=tib, src_ptr=_fp(t.im))
        ctx.enqueue_function[twk_spread_kernel](_dfp(trb), _dfp(tib), _dfp(gab), _dfp(smb), Int64(n), grid_dim=_grid(n),
                                                block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_fp(gaps), src_buf=gab)
        ctx.enqueue_copy(dst_ptr=_fp(sums), src_buf=smb)
        ctx.synchronize()
        _ = trb^  # read by the queued launch and copies above: named past the drain
        _ = tib^
        _ = gab^
        _ = smb^
    else:
        var tr = _fp(t.re)
        var ti = _fp(t.im)
        var gp = _fp(gaps)
        var sp = _fp(sums)

        def column(j: Int) {imm n, imm tr, imm ti, imm gp, imm sp}:
            tw_spread_unit(j, n, tr, ti, gp, sp)

        host_parallelize(column, n, 4 * n * n)
    _ = len(t.re)  # read through their pointers above
    _ = len(t.im)
    least = gaps[0]
    for j in range(1, n):  # small-loop(one word per column, once per call)
        least = min(least, gaps[j])
    size = _largest(sums)


def tw_log[DEVICE: Bool](t: Planar) raises -> Planar:
    """The principal logarithm of an upper triangular complex matrix with no zero on its diagonal: square roots until
    ||T^(1/2^s) - I||_1 <= TW_LOG_THETA, the approximant, 2^s times it (Higham, algorithm 11.9)."""
    var c = Planar(t.rows, t.cols, True)
    comptime if DEVICE:
        _device_log(t, c)
    else:
        _host_log(t, c)
    return c^
