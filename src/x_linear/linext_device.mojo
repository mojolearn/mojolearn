# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR-EXT FAMILY ON THE DEVICE COLUMN (lane w550-a4): `LxDevice`, x_linear/linext_column.mojo's `LxColumn` as
grid launches on the family's process context: one thread a unit (a split statistic, a Gram cell, a prediction, a
subset's draw and solve, a trial, a row's mask, a refit block, a chunk of an order statistic's count, a solution's
distance, one Weiszfeld sum), one block of LINEAR_TPB threads a multi-task problem (x_linear/team.mojo's team, so the
sweep is the host's statements), one thread for the few-word steps (an order statistic's chunk total, the TSQR's
second stage, the Weiszfeld update). Every kernel calls the cell the host column calls (x_linear/linext_host.mojo):
the same words on every vendor and on the CPU.

THE GPU PATH (AGENTS.md): no host step inside a fit or a prediction; the host only plans (offsets, descriptors, the
roles of a split), reads a few words back where the next launch depends on them (an order statistic's key, the
Weiszfeld change, the CV choice) and copies the fitted words out once. A kernel argument is a buffer's own pointer;
offsets are Int32 words added inside the kernel (Metal). The context is the family's own process context."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_emit, fold_x_fill
from core.neural_context import process_ctx
from core.science_ctx_slots import LINEXT_CTX_SLOT
from core.session_queue import on_session_queue
from x_decomp.ops import FP, IP, ld, st
from x_decomp.cells import omp_row_path
from glm.linear_refusals import LINEAR_INDEX_MOST
from x_linear.team import team_at, team_work, LINEAR_TPB
from x_linear.linext_column import LxColumn
from x_linear.linext_cells import (
    lx_stats_cell, lx_gram_cell, lx_gram_cells, lx_predict_cell, lx_subset_draw, lx_combination, lx_subset_lstsq,
    lx_subset_scratch, lx_trial_eval, lx_trial_loss, lx_block_r, lx_stack_solve, lx_count_le_cell, ts_mean_cell,
    ts_norm_cell, ts_fold_cell, ts_update, lx_intercept_cell, lx_transpose_cell, lx_omp_mse_cell, lx_mt_grid_cell,
    lx_split_words, lx_sb_g, lx_sb_xty,
)
from x_linear.linext_mt import MtLayout, mt_problem

#: the family's ONE process-lifetime context (core/neural_context.mojo): a context per call exhausts Metal queues. It is
#: the session's (core/session_queue.mojo): a session's tensor is read where it lies (lane w923)
comptime LX_DEVCTX_SLOT = LINEXT_CTX_SLOT
comptime LX_TPB = 256
#: words one thread of an order statistic's count reads
comptime LX_DCOUNT_CHUNK = 1024
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    return max((total + LX_TPB - 1) // LX_TPB, 1)


# ---------------------------------------------------------------- the kernels (one unit a thread; the bodies)


def lx_stats_kernel(x: FP, y: FP, sw: FP, f: FP, n: Int32, d: Int32, tn: Int32, has_w: Int32, center: Int32,
                    sb: Int32, roles: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        var per = Int(d) + Int(tn) + 2
        var s = u // per
        lx_stats_cell(x, y, sw, has_w != 0, f.unsafe_offset(Int(roles)), Int(n), Int(d), Int(tn), center != 0, f, Int(sb), s,
                      u - s * per)


def lx_gram_kernel(x: FP, y: FP, sw: FP, f: FP, n: Int32, d: Int32, tn: Int32, has_w: Int32, tmajor: Int32,
                   sb: Int32, roles: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        var per = lx_gram_cells(Int(d), Int(tn))
        var s = u // per
        lx_gram_cell(x, y, sw, has_w != 0, f.unsafe_offset(Int(roles)), Int(n), Int(d), Int(tn), tmajor != 0, f, Int(sb), s,
                     u - s * per)


def lx_omp_kernel(f: FP, g: Int32, q: Int32, rows: Int32, k: Int32, nnz: Int32, tol: Float32, norms: Int32,
                  steps: Int32, w: Int32, scr: Int32, path: Int32, na: Int32):
    var r = _tid()
    if r < Int(rows):
        var norm2 = ld(f, Int(norms) + r) if tol >= Float32(0) else Float32(0)
        st(f, Int(na) + r, omp_row_path[True](f.unsafe_offset(Int(g)), f.unsafe_offset(Int(q)), f.unsafe_offset(Int(w)), f.unsafe_offset(Int(scr)), r, Int(k), Int(nnz),
                                              tol, norm2, f.unsafe_offset(Int(path)), Int(steps)))


def lx_mt_kernel(x: FP, y: FP, sw: FP, has_w: Int32, f: FP, ip: IP, desc: Int32, ts: FP, tw: Int32, n: Int32,
                 d: Int32, tn: Int32, sb: Int32, ro: Int32, po: Int32, mo: Int32, a_n: Int32, f_n: Int32,
                 max_iter: Int32, tol: Float32, center: Int32, roles: Int32):
    """One block per problem: the team of the block's threads runs `mt_problem` (the descriptors at ip[desc], the
    offset added here: a kernel argument is a buffer's own pointer)."""
    var p = Int(block_idx.x)
    var t = team_at(Int(thread_idx.x), Int(block_dim.x), ts.unsafe_offset(p * Int(tw)), Int(n), 1, 0)
    var lay = MtLayout(Int(n), Int(d), Int(tn), Int(sb), Int(ro), Int(po), Int(mo), Int(a_n), Int(f_n),
                       Int(max_iter), tol, center != 0)
    mt_problem(t, x, y, sw, has_w != 0, f.unsafe_offset(Int(roles)), f, ip.unsafe_offset(Int(desc)), lay, p)


def lx_predict_kernel(x: FP, f: FP, y_out: FP, d: Int32, tn: Int32, coef: Int32, intercept: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        lx_predict_cell(x, f.unsafe_offset(Int(coef)), f.unsafe_offset(Int(intercept)), Int(d), Int(tn), u, y_out)


def lx_draw_kernel(ip: IP, n: Int32, seed_lo: UInt32, seed_hi: UInt32, stream0: Int32, m: Int32, comb: Int32,
                   idx: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        if comb != 0:
            lx_combination(Int(n), Int(m), u, ip, Int(idx) + u * Int(m))
        else:
            var seed = UInt64(seed_lo) | (UInt64(seed_hi) << 32)
            lx_subset_draw(seed, UInt64(Int(stream0) + u), Int(n), Int(m), ip, Int(idx) + u * Int(m))


def lx_subsets_kernel(x: FP, y: FP, sw: FP, f: FP, ip: IP, m: Int32, idx: Int32, d: Int32, tn: Int32, has_w: Int32,
                      intercept: Int32, scr: Int32, dst: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        var p = Int(d) + 1 if intercept != 0 else Int(d)
        var per = lx_subset_scratch(Int(m), p, Int(tn))
        lx_subset_lstsq(x, y, sw, has_w != 0, ip, Int(idx) + u * Int(m), Int(m), Int(d), Int(tn), intercept != 0, f,
                        Int(scr) + u * per, f, Int(dst) + u * p * Int(tn))


def lx_trials_kernel(x: FP, y: FP, sw: FP, f: FP, n: Int32, d: Int32, tn: Int32, has_w: Int32, intercept: Int32,
                     coef: Int32, squared: Int32, thr: Float32, res: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        var p = Int(d) + 1 if intercept != 0 else Int(d)
        lx_trial_eval(x, y, sw, has_w != 0, Int(n), Int(d), Int(tn), intercept != 0, f, Int(coef) + u * p * Int(tn),
                      squared != 0, thr, f, Int(res) + 2 * u)


def lx_mask_kernel(x: FP, y: FP, f: FP, n: Int32, d: Int32, tn: Int32, intercept: Int32, coef: Int32, squared: Int32,
                   thr: Float32, mask: Int32):
    var i = _tid()
    if i < Int(n):
        var keep = lx_trial_loss(x, y, Int(n), Int(d), Int(tn), intercept != 0, f, Int(coef), squared != 0, i) <= thr
        st(f, Int(mask) + i, Float32(1) if keep else Float32(0))


def lx_blocks_kernel(x: FP, y: FP, sw: FP, f: FP, n: Int32, rows: Int32, d: Int32, tn: Int32, has_w: Int32,
                     intercept: Int32, mask: Int32, scr: Int32, stack: Int32, blocks: Int32):
    var b = _tid()
    if b < Int(blocks):
        var p = Int(d) + 1 if intercept != 0 else Int(d)
        var cols = p + Int(tn)
        var per = Int(rows) * cols + p + 1
        lx_block_r(x, y, sw, has_w != 0, f.unsafe_offset(Int(mask)), Int(n), b * Int(rows), Int(rows), Int(d), Int(tn),
                   intercept != 0, f, Int(scr) + b * per, f, Int(stack) + b * p * cols)


def lx_stack_kernel(f: FP, blocks: Int32, p: Int32, tn: Int32, stack: Int32, scr: Int32, dst: Int32):
    if _tid() == 0:
        lx_stack_solve(f.unsafe_offset(Int(stack)), Int(blocks), Int(p), Int(tn), f, Int(scr), f, Int(dst))


@always_inline
def _kth_end(parts: IP, chunks: Int, turn: Int, high: Bool) -> UInt32:
    """An end of the keys still possible before halving `turn`: every key before the first, else what the halving before
    it left at parts[chunks] (the low end) and parts[chunks + 1] (the high one)."""
    if turn == 0:
        return UInt32(0xFFFFFFFF) if high else UInt32(0)
    return bitcast[DType.uint32](parts.unsafe_load(chunks + (1 if high else 0)))


def lx_count_kernel(f: FP, y: FP, src: Int32, parts: IP, count: Int32, center: Float32, absdev: Int32, turn: Int32,
                    chunks: Int32):
    """One chunk's count at or below the middle key of halving `turn`, over the arena's words at src (y's words for
    src < 0; the offset added here)."""
    var k = _tid()
    if k < Int(chunks):
        var lo = _kth_end(parts, Int(chunks), Int(turn), False)
        var key = lo + (_kth_end(parts, Int(chunks), Int(turn), True) - lo) // 2
        var v = y if Int(src) < 0 else f.unsafe_offset(Int(src))
        parts.unsafe_store(k, Int32(lx_count_le_cell(v, Int(count), center, absdev != 0, key, k * LX_DCOUNT_CHUNK,
                                                     (k + 1) * LX_DCOUNT_CHUNK)))


def lx_count_fold_kernel(parts: IP, chunks: Int32, turn: Int32, kth: Int32):
    """The chunks' integer counts summed (exact in any order; one thread, a few words) and the keys halved by the sum:
    the ends of halving `turn` + 1 into parts[chunks] and parts[chunks + 1]."""
    if _tid() == 0:
        var total = 0
        for k in range(Int(chunks)):
            total += Int(parts.unsafe_load(k))
        var lo = _kth_end(parts, Int(chunks), Int(turn), False)
        var hi = _kth_end(parts, Int(chunks), Int(turn), True)
        if lo < hi:
            var mid = lo + (hi - lo) // 2
            if total > Int(kth):
                hi = mid
            else:
                lo = mid + 1
        parts.unsafe_store(Int(chunks), bitcast[DType.int32](lo))
        parts.unsafe_store(Int(chunks) + 1, bitcast[DType.int32](hi))


def ts_mean_kernel(f: FP, nsub: Int32, p: Int32, sol: Int32, med: Int32):
    var c = _tid()
    if c < Int(p):
        st(f, Int(med) + c, ts_mean_cell(f.unsafe_offset(Int(sol)), Int(nsub), Int(p), c))


def ts_norm_kernel(f: FP, nsub: Int32, p: Int32, sol: Int32, med: Int32, norms: Int32):
    var k = _tid()
    if k < Int(nsub):
        st(f, Int(norms) + k, ts_norm_cell(f.unsafe_offset(Int(sol)), f.unsafe_offset(Int(med)), Int(p), k))


def ts_fold_kernel(f: FP, nsub: Int32, p: Int32, sol: Int32, med: Int32, norms: Int32, folds: Int32):
    var c = _tid()
    if c < 2 * Int(p) + 2:
        st(f, Int(folds) + c, ts_fold_cell(f.unsafe_offset(Int(sol)), f.unsafe_offset(Int(med)), f.unsafe_offset(Int(norms)), Int(nsub), Int(p), c))


def ts_update_kernel(f: FP, nsub: Int32, p: Int32, med: Int32, folds: Int32, nxt: Int32):
    """The update into nxt (p words) and the squared change at nxt[p] (one thread, p words)."""
    if _tid() == 0:
        st(f, Int(nxt) + Int(p), ts_update(f.unsafe_offset(Int(med)), f.unsafe_offset(Int(folds)), Int(nsub), Int(p), f.unsafe_offset(Int(nxt))))


def lx_copy_kernel(f: FP, src: Int32, dst: Int32, count: Int32):
    var u = _tid()
    if u < Int(count):
        st(f, Int(dst) + u, ld(f, Int(src) + u))


def lx_intercepts_kernel(f: FP, sb: Int32, s: Int32, d: Int32, tn: Int32, w: Int32, feature_major: Int32, dst: Int32):
    var t = _tid()
    if t < Int(tn):
        st(f, Int(dst) + t, lx_intercept_cell(f, Int(sb), Int(s), Int(d), Int(tn), f, Int(w), feature_major != 0, t))


def lx_transpose_kernel(f: FP, src: Int32, rows: Int32, cols: Int32, dst: Int32):
    var u = _tid()
    if u < Int(rows) * Int(cols):
        lx_transpose_cell(f.unsafe_offset(Int(src)), Int(rows), Int(cols), f.unsafe_offset(Int(dst)), u)


def lx_omp_folds_kernel(f: FP, first: Int32, count: Int32, sb: Int32, d: Int32, nnz: Int32, steps: Int32, w: Int32,
                        scr: Int32, path: Int32, na: Int32):
    var r = _tid()
    if r < Int(count):
        var dd = Int(d)
        var base = Int(sb) + (Int(first) + r) * lx_split_words(dd, 1)
        st(f, Int(na) + r, omp_row_path[True](f.unsafe_offset(base).unsafe_offset(lx_sb_g(dd, 1)), f.unsafe_offset(base).unsafe_offset(lx_sb_xty(dd, 1)),
                                              f.unsafe_offset(Int(w)).unsafe_offset(r * dd), f.unsafe_offset(Int(scr)).unsafe_offset(r * (dd * dd + 3 * dd)), 0, dd,
                                              Int(nnz), Float32(-1), Float32(0), f.unsafe_offset(Int(path)).unsafe_offset(r * Int(steps) * dd),
                                              Int(steps)))


def lx_omp_mse_kernel(x: FP, y: FP, f: FP, n: Int32, folds: Int32, steps: Int32, sb: Int32, roles: Int32, d: Int32,
                      path: Int32, na: Int32, mse: Int32):
    var u = _tid()
    if u < Int(folds) * Int(steps):
        var s = u // Int(steps)
        var step = u - s * Int(steps)
        st(f, Int(mse) + u, lx_omp_mse_cell(x, y, f.unsafe_offset(Int(roles)), Int(n), Int(d), f, Int(sb), s, f,
                                            Int(path) + s * Int(steps) * Int(d), step, ld(f, Int(na) + s)))


def lx_grid_kernel(f: FP, ratios: Int32, a_n: Int32, eps: Float32, sb: Int32, s_all: Int32, d: Int32, tn: Int32,
                   ro: Int32, ao: Int32):
    var u = _tid()
    if u < Int(ratios) * Int(a_n):
        var r = u // Int(a_n)
        st(f, Int(ao) + u, lx_mt_grid_cell(f, Int(sb), Int(s_all), Int(d), Int(tn), Int(ro), r, Int(a_n),
                                           u - r * Int(a_n), eps))


# ---------------------------------------------------------------- the column


struct LxDevice(LxColumn):
    """One device run: the arenas, the uploaded X (n x d), y (n x T) and weights, on the family's context."""
    var ctx: DeviceContext
    var df: DeviceBuffer[DType.float32]
    var di: DeviceBuffer[DType.int32]
    var dx: DeviceBuffer[DType.float32]
    var dy: DeviceBuffer[DType.float32]
    var dw: DeviceBuffer[DType.float32]
    var parts: DeviceBuffer[DType.int32]  # `kth_key`'s counts a chunk and the two ends of the keys still possible
    var x: Int
    var y: Int
    var sw: Int
    var n: Int
    var d: Int
    var tn: Int
    var has_w: Bool

    def __init__(out self, x: Int, y: Int, sw: Int, n: Int, d: Int, tn: Int) raises:
        comptime assert on_session_queue(LX_DEVCTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
        var ctx = process_ctx[LX_DEVCTX_SLOT]()
        self.df = ctx.enqueue_create_buffer[DType.float32](1)
        self.di = ctx.enqueue_create_buffer[DType.int32](1)
        self.dx = ctx.enqueue_create_buffer[DType.float32](1)
        self.dy = ctx.enqueue_create_buffer[DType.float32](1)
        self.dw = ctx.enqueue_create_buffer[DType.float32](1)
        self.parts = ctx.enqueue_create_buffer[DType.int32](1)
        self.ctx = ctx^  # its last use (the form x_linear/device.mojo uses)
        self.x = x
        self.y = y
        self.sw = sw
        self.n = n
        self.d = d
        self.tn = tn
        self.has_w = sw != 0

    # The buffers' own typed pointers, handed to the kernels as they are (x_linear/ridge_grid.mojo's form: never a
    # pointer made from an integer address, which reads zeros on an Apple GPU; tools/ops/check_metal_pointers.py)
    # (w570: under the kernels' origin, as x_linear/device.mojo:6390 hands a buffer of a borrowed owner; still the typed pointer)
    @always_inline
    def _f(self) -> FP:
        return self.df.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _i(self) -> IP:
        return self.di.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _xp(self) -> FP:
        return self.dx.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _yp(self) -> FP:
        return self.dy.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _wp(self) -> FP:
        return self.dw.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    def begin(mut self, words: Int, iwords: Int) raises:
        # every launch takes its arena offsets and its units (n x T at most) as Int32: refused before a buffer is made
        var most = max(max(words, iwords), self.n * self.tn)
        if most > LINEAR_INDEX_MOST:
            raise Error("ValueError: mojolearn: this fit or prediction needs " + String(most) + " words of device "
                        + "workspace, more than the 2147483647 its launches index; fit fewer targets, folds or features "
                        + "at once")
        self.df = self.ctx.enqueue_create_buffer[DType.float32](max(words, 1))
        self.ctx.enqueue_memset(self.df, Float32(0))
        self.di = self.ctx.enqueue_create_buffer[DType.int32](max(iwords, 1))
        self.ctx.enqueue_memset(self.di, Int32(0))
        if self.x != 0 and self.n * self.d > 0:
            self.dx = self.ctx.enqueue_create_buffer[DType.float32](self.n * self.d)
            fold_x_fill(self.ctx, self.dx, self.x, self.n * self.d)  # host rows, or a hand-off slot (lane w833)
        if self.y != 0 and self.n * self.tn > 0:
            self.dy = self.ctx.enqueue_create_buffer[DType.float32](self.n * self.tn)
            fold_x_fill(self.ctx, self.dy, self.y, self.n * self.tn)  # host words, or a hand-off slot (lane w923)
        if self.sw != 0 and self.n > 0:
            self.dw = self.ctx.enqueue_create_buffer[DType.float32](self.n)
            fold_x_fill(self.ctx, self.dw, self.sw, self.n)  # host words, or a hand-off slot (lane w1132c)
        self.ctx.synchronize()

    def put(mut self, dst: Int, values: List[Float32]) raises:
        if len(values) > 0:
            var part = self.df.create_sub_buffer[DType.float32](dst, len(values))
            self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
            self.ctx.synchronize()
            _ = part^

    def put_word(mut self, dst: Int, word: Int, count: Int) raises:
        if count > 0:
            var part = self.df.create_sub_buffer[DType.float32](dst, count)
            fold_x_fill(self.ctx, part, word, count)
            self.ctx.synchronize()
            _ = part^

    def put_i(mut self, dst: Int, values: List[Int32]) raises:
        if len(values) > 0:
            var part = self.di.create_sub_buffer[DType.int32](dst, len(values))
            self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
            self.ctx.synchronize()
            _ = part^

    def fetch(mut self, src: Int, count: Int) raises -> List[Float32]:
        var out = List[Float32](length=max(count, 0), fill=Float32(0))
        if count > 0:
            var part = self.df.create_sub_buffer[DType.float32](src, count)
            self.ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=part)
            self.ctx.synchronize()
            _ = part^
        return out^

    def stats(mut self, splits: Int, d: Int, tn: Int, center: Bool, sb: Int, roles: Int) raises:
        var units = splits * (d + tn + 2)
        self.ctx.enqueue_function[lx_stats_kernel](
            self._xp(), self._yp(), self._wp(), self._f(), Int32(self.n), Int32(d), Int32(tn), Int32(Int(self.has_w)),
            Int32(Int(center)), Int32(sb), Int32(roles), Int32(units), grid_dim=_grid(units), block_dim=LX_TPB)

    def gram(mut self, splits: Int, d: Int, tn: Int, tmajor: Bool, sb: Int, roles: Int) raises:
        var units = splits * lx_gram_cells(d, tn)
        self.ctx.enqueue_function[lx_gram_kernel](
            self._xp(), self._yp(), self._wp(), self._f(), Int32(self.n), Int32(d), Int32(tn), Int32(Int(self.has_w)),
            Int32(Int(tmajor)), Int32(sb), Int32(roles), Int32(units), grid_dim=_grid(units), block_dim=LX_TPB)

    def omp(mut self, g: Int, q: Int, rows: Int, k: Int, nnz: Int, tol: Float32, norms: Int, steps: Int, w: Int,
            scr: Int, path: Int, na: Int) raises:
        self.ctx.enqueue_function[lx_omp_kernel](
            self._f(), Int32(g), Int32(q), Int32(rows), Int32(k), Int32(nnz), tol, Int32(norms), Int32(steps),
            Int32(w), Int32(scr), Int32(path), Int32(na), grid_dim=_grid(rows), block_dim=LX_TPB)

    def mt(mut self, problems: Int, desc: Int, roles: Int, sb: Int, ro: Int, po: Int, mo: Int, a_n: Int, f_n: Int,
           d: Int, tn: Int, max_iter: Int, tol: Float32, center: Bool) raises:
        var tw = team_work(self.n, 1, 0)
        var ts = self.ctx.enqueue_create_buffer[DType.float32](max(problems * tw, 1))
        self.ctx.enqueue_memset(ts, Float32(0))
        var tsp: FP = ts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        self.ctx.enqueue_function[lx_mt_kernel](
            self._xp(), self._yp(), self._wp(), Int32(Int(self.has_w)), self._f(), self._i(), Int32(desc), tsp,
            Int32(tw), Int32(self.n), Int32(d), Int32(tn), Int32(sb),
            Int32(ro), Int32(po), Int32(mo), Int32(a_n), Int32(f_n), Int32(max_iter), tol, Int32(Int(center)),
            Int32(roles), grid_dim=max(problems, 1), block_dim=LINEAR_TPB)
        self.ctx.synchronize()
        _ = ts^  # read by the launch above: freed only after it

    def predict(mut self, d: Int, tn: Int, coef: Int, intercept: Int, dst: Int) raises:
        var units = self.n * tn
        var dout = self.ctx.enqueue_create_buffer[DType.float32](max(units, 1))
        self.ctx.enqueue_function[lx_predict_kernel](
            self._xp(), self._f(), dout.unsafe_ptr(), Int32(d), Int32(tn), Int32(coef),
            Int32(intercept), Int32(units), grid_dim=_grid(units), block_dim=LX_TPB)
        fold_x_emit(self.ctx, dout, dst, units)  # to the host, or into a hand-off slot (lane w1041); waits
        _ = dout^

    def draw(mut self, units: Int, seed: UInt64, stream0: Int, m: Int, comb: Bool, idx: Int) raises:
        self.ctx.enqueue_function[lx_draw_kernel](
            self._i(), Int32(self.n), UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0xFFFFFFFF), Int32(stream0),
            Int32(m), Int32(Int(comb)), Int32(idx), Int32(units), grid_dim=_grid(units), block_dim=LX_TPB)

    def subsets(mut self, units: Int, m: Int, idx: Int, d: Int, tn: Int, intercept: Bool, scr: Int, dst: Int) raises:
        self.ctx.enqueue_function[lx_subsets_kernel](
            self._xp(), self._yp(), self._wp(), self._f(), self._i(), Int32(m), Int32(idx), Int32(d), Int32(tn),
            Int32(Int(self.has_w)), Int32(Int(intercept)), Int32(scr), Int32(dst), Int32(units),
            grid_dim=_grid(units), block_dim=LX_TPB)

    def trials(mut self, units: Int, d: Int, tn: Int, intercept: Bool, coef: Int, squared: Bool, thr: Float32,
               res: Int) raises:
        self.ctx.enqueue_function[lx_trials_kernel](
            self._xp(), self._yp(), self._wp(), self._f(), Int32(self.n), Int32(d), Int32(tn), Int32(Int(self.has_w)),
            Int32(Int(intercept)), Int32(coef), Int32(Int(squared)), thr, Int32(res), Int32(units),
            grid_dim=_grid(units), block_dim=LX_TPB)

    def mask(mut self, d: Int, tn: Int, intercept: Bool, coef: Int, squared: Bool, thr: Float32, mask: Int) raises:
        self.ctx.enqueue_function[lx_mask_kernel](
            self._xp(), self._yp(), self._f(), Int32(self.n), Int32(d), Int32(tn), Int32(Int(intercept)), Int32(coef),
            Int32(Int(squared)), thr, Int32(mask), grid_dim=_grid(self.n), block_dim=LX_TPB)

    def blocks(mut self, blocks: Int, rows: Int, d: Int, tn: Int, intercept: Bool, mask: Int, scr: Int,
               stack: Int) raises:
        self.ctx.enqueue_function[lx_blocks_kernel](
            self._xp(), self._yp(), self._wp(), self._f(), Int32(self.n), Int32(rows), Int32(d), Int32(tn),
            Int32(Int(self.has_w)), Int32(Int(intercept)), Int32(mask), Int32(scr), Int32(stack), Int32(blocks),
            grid_dim=_grid(blocks), block_dim=LX_TPB)

    def stack_solve(mut self, blocks: Int, p: Int, tn: Int, stack: Int, scr: Int, dst: Int) raises:
        self.ctx.enqueue_function[lx_stack_kernel](
            self._f(), Int32(blocks), Int32(p), Int32(tn), Int32(stack), Int32(scr), Int32(dst), grid_dim=1,
            block_dim=1)

    def kth_key(mut self, src: Int, count: Int, center: Float32, absdev: Bool, k: Int) raises -> UInt32:
        """One wait: the device halves the keys itself, so the 32 halvings are queued behind each other."""
        var chunks = max((count + LX_DCOUNT_CHUNK - 1) // LX_DCOUNT_CHUNK, 1)
        if len(self.parts) < chunks + 2:  # (every call before waited: nothing reads the shorter one)
            self.parts = self.ctx.enqueue_create_buffer[DType.int32](chunks + 2)
        var pp: IP = self.parts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for turn in range(32):  # driver-loop: over the key's 32 halvings
            self.ctx.enqueue_function[lx_count_kernel](
                self._f(), self._yp(), Int32(src), pp, Int32(count), center, Int32(Int(absdev)), Int32(turn),
                Int32(chunks), grid_dim=_grid(chunks), block_dim=LX_TPB)
            self.ctx.enqueue_function[lx_count_fold_kernel](
                pp, Int32(chunks), Int32(turn), Int32(k), grid_dim=1, block_dim=1)
        var h = List[Int32](length=1, fill=Int32(0))
        var low = self.parts.create_sub_buffer[DType.int32](chunks, 1)
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=low)
        self.ctx.synchronize()
        _ = low^
        return bitcast[DType.uint32](h[0])

    def ts_mean(mut self, nsub: Int, p: Int, sol: Int, med: Int) raises:
        self.ctx.enqueue_function[ts_mean_kernel](
            self._f(), Int32(nsub), Int32(p), Int32(sol), Int32(med), grid_dim=_grid(p), block_dim=LX_TPB)

    def ts_step(mut self, nsub: Int, p: Int, sol: Int, med: Int, norms: Int, folds: Int, nxt: Int) raises -> Float32:
        self.ctx.enqueue_function[ts_norm_kernel](
            self._f(), Int32(nsub), Int32(p), Int32(sol), Int32(med), Int32(norms), grid_dim=_grid(nsub),
            block_dim=LX_TPB)
        self.ctx.enqueue_function[ts_fold_kernel](
            self._f(), Int32(nsub), Int32(p), Int32(sol), Int32(med), Int32(norms), Int32(folds),
            grid_dim=_grid(2 * p + 2), block_dim=LX_TPB)
        self.ctx.enqueue_function[ts_update_kernel](
            self._f(), Int32(nsub), Int32(p), Int32(med), Int32(folds), Int32(nxt), grid_dim=1, block_dim=1)
        return self.fetch(nxt + p, 1)[0]

    def copy_words(mut self, src: Int, dst: Int, count: Int) raises:
        if count > 0:
            self.ctx.enqueue_function[lx_copy_kernel](
                self._f(), Int32(src), Int32(dst), Int32(count), grid_dim=_grid(count), block_dim=LX_TPB)

    def intercepts(mut self, sb: Int, s: Int, d: Int, tn: Int, w: Int, feature_major: Bool, dst: Int) raises:
        self.ctx.enqueue_function[lx_intercepts_kernel](
            self._f(), Int32(sb), Int32(s), Int32(d), Int32(tn), Int32(w), Int32(Int(feature_major)), Int32(dst),
            grid_dim=_grid(tn), block_dim=LX_TPB)

    def transpose(mut self, src: Int, rows: Int, cols: Int, dst: Int) raises:
        self.ctx.enqueue_function[lx_transpose_kernel](
            self._f(), Int32(src), Int32(rows), Int32(cols), Int32(dst), grid_dim=_grid(rows * cols),
            block_dim=LX_TPB)

    def omp_folds(mut self, first: Int, count: Int, sb: Int, d: Int, nnz: Int, steps: Int, w: Int, scr: Int,
                  path: Int, na: Int) raises:
        self.ctx.enqueue_function[lx_omp_folds_kernel](
            self._f(), Int32(first), Int32(count), Int32(sb), Int32(d), Int32(nnz), Int32(steps), Int32(w),
            Int32(scr), Int32(path), Int32(na), grid_dim=_grid(count), block_dim=LX_TPB)

    def omp_mse(mut self, folds: Int, steps: Int, sb: Int, roles: Int, d: Int, path: Int, na: Int, mse: Int) raises:
        self.ctx.enqueue_function[lx_omp_mse_kernel](
            self._xp(), self._yp(), self._f(), Int32(self.n), Int32(folds), Int32(steps), Int32(sb), Int32(roles),
            Int32(d), Int32(path), Int32(na), Int32(mse), grid_dim=_grid(folds * steps), block_dim=LX_TPB)

    def grid(mut self, ratios: Int, a_n: Int, eps: Float32, sb: Int, s_all: Int, d: Int, tn: Int, ro: Int,
             ao: Int) raises:
        self.ctx.enqueue_function[lx_grid_kernel](
            self._f(), Int32(ratios), Int32(a_n), eps, Int32(sb), Int32(s_all), Int32(d), Int32(tn), Int32(ro),
            Int32(ao), grid_dim=_grid(ratios * a_n), block_dim=LX_TPB)
