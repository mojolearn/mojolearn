# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF THE TRIANGULAR RECURRENCES (lane w746, 2026-12-23) on the host column and on this library's GPU: one matrix
(or one equation) through the one body decomposition/tri_wave_cells.mojo (its module note names the recurrences and the
waves). Every unit is a function of that file, called by the host's tasks and by the kernels alike, so the host column and
every GPU column make the same words.

THE HOST COLUMN. A wave's entries are split over the cores. THE GPU. One launch per wave, one thread per entry. A matrix that
the run before left on the device (`Planar.there`, lane w924a) is read there, one on the host is uploaded once, and the
answer stays on the device for the run after it. What comes home is what the host decides by: whether a divisor was 0 (a
word a row), and the columns' sums of the logarithm once per square root: how many roots it takes is known only from them.

CARE: once per call. No state: a second binary compiling this file holds nothing; the device context is the tridiagonal
functions' (decomposition/tridiag_fn_run.mojo TD_CTX_SLOT)."""
from max.gpu.host import DeviceBuffer, DeviceContext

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
    """A rows x cols float32 matrix, row-major, its real and imaginary parts apart; `im` holds no word for a real matrix.
    Between two runs of a GPU column its words stay on the device (`planar_on`): `re` and `im` are then empty, and `there`
    holds the real part's buffer, or a complex matrix' two parts and the one buffer they are the halves of.
    wide (lane S10e): binary64 numbers, two float32 words each, for a matrix kit of them; no run of this file reads one."""
    var rows: Int
    var cols: Int
    var re: List[Float32]
    var im: List[Float32]
    var there: List[DeviceBuffer[DType.float32]]
    var wide: Bool

    def __init__(out self, rows: Int, cols: Int, complex: Bool, wide: Bool = False):
        self.rows = rows
        self.cols = cols
        var count = 2 * rows * cols if wide else rows * cols
        self.re = List[Float32](length=count, fill=Float32(0.0))
        self.im = List[Float32](length=count if complex else 0, fill=Float32(0.0))
        self.there = List[DeviceBuffer[DType.float32]]()
        self.wide = wide

    @always_inline
    def on_device(self) -> Bool:
        return len(self.there) > 0

    def is_complex(self) -> Bool:
        return len(self.im) > 0 or len(self.there) > 1

    def at(self, part: Int) -> Int:
        """The address of the real part's words (0) or the imaginary part's (1), where they lie."""
        if self.on_device():
            return Int(self.there[part].unsafe_ptr())
        return Int(self.im.unsafe_ptr()) if part == 1 else Int(self.re.unsafe_ptr())


def planar_on(ctx: DeviceContext, rows: Int, cols: Int, complex: Bool, zeros: Bool, wide: Bool = False) raises -> Planar:
    """A matrix on `ctx`'s device: zeros, or words that a launch or a copy writes before any is read. The imaginary part lies
    behind the real one."""
    var p = Planar(0, 0, False, wide)
    p.rows = rows
    p.cols = cols
    var cells = max(2 * rows * cols if wide else rows * cols, 1)
    var whole = ctx.enqueue_create_buffer[DType.float32](2 * cells if complex else cells)
    if zeros:
        whole.enqueue_fill(Float32(0.0))
    if complex:
        p.there.append(whole.create_sub_buffer[DType.float32](0, cells))
        p.there.append(whole.create_sub_buffer[DType.float32](cells, cells))
    p.there.append(whole^)
    return p^


def planar_zeros[DEVICE: Bool](rows: Int, cols: Int) raises -> Planar:
    """A complex matrix of zeros on the run's column."""
    comptime if DEVICE:
        return planar_on(process_ctx[TD_CTX_SLOT](), rows, cols, True, True)
    else:
        return Planar(rows, cols, True)


def _part(ctx: DeviceContext, p: Planar, part: Int) raises -> DeviceBuffer[DType.float32]:
    """The real (0) or the imaginary (1) part of p on the device: its own buffer, or one upload, enqueued (the caller names p
    after its wait)."""
    if p.on_device():
        return p.there[part].copy()  # (a counted handle on the one buffer)
    var words = ctx.enqueue_create_buffer[DType.float32](max(p.rows * p.cols, 1))
    if p.rows * p.cols > 0:
        if part == 0:
            ctx.enqueue_copy(dst_buf=words, src_ptr=_fp(p.re))
        else:
            ctx.enqueue_copy(dst_buf=words, src_ptr=_fp(p.im))
    return words^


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
            tl_fold_unit(u, n, roots, pt.unsafe_offset(TW_NODES), yr, yi, lr, li, cr, ci)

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


def _device_log(t: Planar) raises -> Planar:
    """`_host_log` on this library's GPU, the answer left there."""
    var n = t.rows
    var cells = n * n
    var ctx = process_ctx[TD_CTX_SLOT]()
    var c = planar_on(ctx, n, n, True, False)
    var trb = _part(ctx, t, 0)
    var tib = _part(ctx, t, 1)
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
    var flb = ctx.enqueue_create_buffer[DType.int32](n)
    var points = tw_nodes()
    var ptb = ctx.enqueue_create_buffer[DType.float32](2 * TW_NODES)
    var unb = ctx.enqueue_create_buffer[DType.float32](1)  # the operands a wave of this kind does not read
    var umb = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_buf=rrb, src_buf=trb)  # (the roots are written over these words)
    ctx.enqueue_copy(dst_buf=rib, src_buf=tib)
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
    ctx.enqueue_function[tlk_fold_kernel](pt.unsafe_offset(TW_NODES), yr, yi, lr, li, _dfp(c.there[0]), _dfp(c.there[1]), Int64(n),
                                          Int64(roots), grid_dim=_grid(cells), block_dim=GE_TPB)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = trb^
    _ = tib^
    _ = len(t.re)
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
    _ = flb^
    _ = ptb^
    _ = unb^
    _ = umb^
    _ = len(points)
    _ = len(sums)
    return c^


# ---------------------------------------------------------------- both columns


def tw_run[KIND: Int, DEVICE: Bool](a: Planar, b: Planar, mut c: Planar, smin: Float32) raises -> Bool:
    """The recurrence KIND (not TW_LOG: `tw_log`) over c, m x n: a and b as `tw_unit` names them, both complex; whether a
    divisor was 0 (TW_SQRT: with a numerator above smin; TW_SYLVESTER: below smin, and taken as smin). On a GPU c lies on the
    device from here on, whatever it was."""
    var m = c.rows
    var n = c.cols
    var fl = List[Int32](length=m, fill=Int32(0))
    comptime own = KIND == TW_SIGN or KIND == TW_SQRT
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var arb = _part(ctx, a, 0)
        var aib = _part(ctx, a, 1)
        # (the recurrences that read no b: the sign's own n x n words, else one word)
        var brb = ctx.enqueue_create_buffer[DType.float32](n * n if KIND == TW_SIGN else 1)
        var bib = ctx.enqueue_create_buffer[DType.float32](n * n if KIND == TW_SIGN else 1)
        comptime if not own:
            brb = _part(ctx, b, 0)
            bib = _part(ctx, b, 1)
        var made = Planar(0, 0, False)
        if c.on_device():
            swap(made, c)
        else:
            made = planar_on(ctx, m, n, True, False)
            ctx.enqueue_copy(dst_buf=made.there[0], src_ptr=_fp(c.re))
            ctx.enqueue_copy(dst_buf=made.there[1], src_ptr=_fp(c.im))
        var flb = ctx.enqueue_create_buffer[DType.int32](m)
        flb.enqueue_fill(Int32(0))
        _device_waves[KIND](ctx, m, n, _dfp(arb), _dfp(aib), _dfp(brb), _dfp(bib), _dfp(made.there[0]),
                            _dfp(made.there[1]), _dip(flb), smin)
        ctx.enqueue_copy(dst_ptr=_ip(fl), src_buf=flb)
        ctx.synchronize()
        swap(made, c)  # (a host c's words were read by the copies the wait ended)
        _ = made^
        _ = arb^  # read by the queued launches and copies above: named past the drain
        _ = aib^
        _ = brb^
        _ = bib^
        _ = flb^
    else:
        var side = n if KIND == TW_SIGN else 1
        var scratch = Planar(side, side, True)
        var br = _fp(scratch.re)
        var bi = _fp(scratch.im)
        comptime if not own:
            br = _fp(b.re)
            bi = _fp(b.im)
        _host_waves[KIND](m, n, _fp(a.re), _fp(a.im), br, bi, _fp(c.re), _fp(c.im), _ip(fl), smin)
        _ = len(scratch.re)  # read through their pointers above
        _ = len(scratch.im)
    var found = False
    for i in range(m):  # small-loop(one word per row, once per call)
        if fl[i] != Int32(0):
            found = True
    _ = len(a.re)  # read through their pointers above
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
        var trb = _part(ctx, t, 0)
        var tib = _part(ctx, t, 1)
        var gab = ctx.enqueue_create_buffer[DType.float32](n)
        var smb = ctx.enqueue_create_buffer[DType.float32](n)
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
    comptime if DEVICE:
        return _device_log(t)
    else:
        var c = Planar(t.rows, t.cols, True)
        _host_log(t, c)
        return c^


# ---------------------------------------------------------------- the diagonal of a triangular matrix


def twk_diagonal_kernel(tr: F32Ptr, ti: F32Ptr, words: F32Ptr, n: Int64):
    """The diagonal as (re, im) pairs."""
    var i = _gid()
    if i < Int(n):
        words.unsafe_store(2 * i, tr.unsafe_load(i * Int(n) + i))
        words.unsafe_store(2 * i + 1, ti.unsafe_load(i * Int(n) + i))


def twk_place_kernel(words: F32Ptr, cr: F32Ptr, ci: F32Ptr, n: Int64):
    """(re, im) pairs as the diagonal."""
    var i = _gid()
    if i < Int(n):
        cr.unsafe_store(i * Int(n) + i, words.unsafe_load(2 * i))
        ci.unsafe_store(i * Int(n) + i, words.unsafe_load(2 * i + 1))


def tw_diagonal[DEVICE: Bool](t: Planar) raises -> List[Float32]:
    """The n eigenvalues of an upper triangular complex matrix, its diagonal, on the host as (re, im) pairs: what the host
    decides by (a singular matrix, an eigenvalue on the negative real axis, the largest one). One small download from the
    device; no arithmetic."""
    var n = t.rows
    var words = List[Float32](length=2 * n, fill=Float32(0.0))
    comptime if DEVICE:
        if t.on_device():
            var ctx = process_ctx[TD_CTX_SLOT]()
            var made = ctx.enqueue_create_buffer[DType.float32](2 * n)
            ctx.enqueue_function[twk_diagonal_kernel](_dfp(t.there[0]), _dfp(t.there[1]), _dfp(made), Int64(n),
                                                      grid_dim=_grid(n), block_dim=GE_TPB)
            ctx.enqueue_copy(dst_ptr=_fp(words), src_buf=made)
            ctx.synchronize()
            _ = made^  # written by the launch and read by the copy: named after the wait
            return words^
    for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
        words[2 * i] = t.re[i * n + i]
        words[2 * i + 1] = t.im[i * n + i]
    return words^


def tw_set_diagonal[DEVICE: Bool](mut c: Planar, words: List[Float32]) raises:
    """The (re, im) pairs `words`, one an eigenvalue, as the diagonal of the complex matrix c, where it lies."""
    var n = c.rows
    comptime if DEVICE:
        if c.on_device():
            var ctx = process_ctx[TD_CTX_SLOT]()
            var given = ctx.enqueue_create_buffer[DType.float32](2 * n)
            ctx.enqueue_copy(dst_buf=given, src_ptr=_fp(words))
            ctx.enqueue_function[twk_place_kernel](_dfp(given), _dfp(c.there[0]), _dfp(c.there[1]), Int64(n),
                                                   grid_dim=_grid(n), block_dim=GE_TPB)
            ctx.synchronize()
            _ = given^  # read by the launch, as `words` by the copy: named after the wait
            _ = len(words)
            return
    for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
        c.re[i * n + i] = words[2 * i]
        c.im[i * n + i] = words[2 * i + 1]
