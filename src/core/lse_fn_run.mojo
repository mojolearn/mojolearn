# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF `special.logsumexp`, `special.softmax` AND `special.log_softmax` ON ONE COLUMN (lane w530-t5, 2026-12-20).
core/lse_fn_entry.mojo plans a call (the lines, the gathers, the route) and hands this module the words; every item
here calls core/lse_line.mojo, the one body, so the host column and every GPU vendor give the same words.

THE ITEMS (one function per stage, `lse_item[STAGE, OP, WEIGHTED]`, the same function on the host and in the kernels):
  LSE_ST_GATHER_A / _B   element t of the planned array: a's (b's) word at the source offset of t's coordinates
                         (a broadcast axis has source stride 0; a permutation moves the reduced axes last)
  LSE_ST_LINE            line l whole, serially (one host task item or one device thread per line): the route for
                         many lines
  LSE_ST_SLOT_MAX        (line, slot): the slot's candidate maximum (32 per line)
  LSE_ST_LINE_MAX        line l: the slots' candidates combined in slot order (core/lse_line.mojo lse_best_takes: a
                         total order, so this is the serial scan's element), the line's shift
  LSE_ST_SLOT_SUM        (line, slot): the slot's shifted sum (softmax parks each exponential in the output), or for an
                         infinite maximum the slot's settle partials
  LSE_ST_LINE_FINISH     line l: `tree32` of its slots, then the log-sum-exp and sign, or the softmax's total / the
                         log-softmax's log total
  LSE_ST_ELEM            element t: the softmax division, or the log-softmax's (x - shift) - log total
  LSE_ST_SCATTER         element t of a permuted softmax: back to its place in x's layout
The slot route (few lines, each long) and the line route (many lines) compute the same slots in the same order: the
route decides which thread computes a word, never the word (LSE_SLOT_ROUTE_LINES).

THE WORDS (an Int64 list, LSE_W_LEN words, uploaded once per call to the device): see the LSE_W_* names.

CARE: everything is once per call (the plan, one upload of each input, the launches, one download of each output, one
synchronize); no host step between the device launches. The scratch of the slot route is 32 words a line, only for
fewer than LSE_SLOT_ROUTE_LINES lines. No state: the device context is the process's one context of this module's
slot (core/neural_context.mojo `process_ctx`).
"""
from std.math import ceildiv
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_log
from core.neural_context import process_ctx
from core.host_parallel import host_parallelize
from core.lse_line import (
    LSE_SLOTS, lse_neg_inf, lse_is_infinite, lse_load, lse_value, lse_line, lse_line_max, lse_slot_max,
    lse_best_takes, lse_slot_sum, lse_slot_park_sum, lse_slot_settle, lse_settle_value, lse_signed, lse_finish,
    lse_div, lse_softmax_from_max, lse_log_softmax_from_max, lse_scipy_log_softmax_shift, lse_settle_products,
)
from core.fold32 import tree32
from core.d64_words import D64, D64_ZERO, D64_NAN, D64_NEG_INF, dsub, ddiv, dlog, dlt, dcanon
from core.lse_line64 import (
    LSE64_SLOTS, lse64_is_infinite, lse64_load, lse64_line, lse64_line_max, lse64_slot_max, lse64_best_takes,
    lse64_slot_sum, lse64_slot_park_sum, lse64_slot_settle, lse64_settle_value, lse64_signed, lse64_tree,
    lse64_softmax_from_max, lse64_log_softmax_from_max, lse64_scipy_log_softmax_shift, lse64_settle_products,
)

comptime LseF = MutPointer[Float32, MutAnyOrigin]
#: the float64 column's words (core/d64_words.mojo: binary64 as UInt64, so the Apple GPU runs them too)
comptime LseD = MutPointer[UInt64, MutAnyOrigin]
comptime LseI = MutPointer[Int32, MutAnyOrigin]
comptime LseW = MutPointer[Int64, MutAnyOrigin]

#: the operations (the entry table's operation words)
comptime LSE_OP_LOGSUMEXP = 0
comptime LSE_OP_SOFTMAX = 1
comptime LSE_OP_LOG_SOFTMAX = 2

#: the stages (module note)
comptime LSE_ST_GATHER_A = 0
comptime LSE_ST_GATHER_B = 1
comptime LSE_ST_LINE = 2
comptime LSE_ST_SLOT_MAX = 3
comptime LSE_ST_LINE_MAX = 4
comptime LSE_ST_SLOT_SUM = 5
comptime LSE_ST_LINE_FINISH = 6
comptime LSE_ST_ELEM = 7
comptime LSE_ST_SCATTER = 8

#: The words of a call.
comptime LSE_W_LINES = 0  # lines (the product of the kept extents)
comptime LSE_W_LEN = 1  # elements of a line (the product of the reduced extents)
comptime LSE_W_INNER = 2  # a line's stride (the product of the extents after the reduced block; 1 when permuted)
comptime LSE_W_N = 3  # elements of the planned array (lines * len)
comptime LSE_W_RANK = 4  # the planned array's rank (gathers only)
comptime LSE_W_RETURN_SIGN = 5  # logsumexp's return_sign (0: a negative sum is NaN)
comptime LSE_W_DIMS = 8  # 8 words: the planned array's extents
comptime LSE_W_STR_A = 16  # 8 words: a's source stride of each planned axis (0: broadcast)
comptime LSE_W_STR_B = 24  # 8 words: b's
comptime LSE_W_STR_OUT = 32  # 8 words: the stride in x's layout of each planned axis (the softmax scatter)
comptime LSE_W_LEN_WORDS = 40

#: Below this many lines the slot route (32 threads a line) runs, else one thread a line. A cost rule from the hardware,
#: not from any input's dimensions: a GPU needs on the order of 10^5 threads in flight to fill its cores, so fewer than
#: 4096 lines leave it mostly idle with one thread a line and fill it with 32; above it the line route has the threads
#: already and spends no scratch. The host column takes the same rule (few lines: the slots split one long line over
#: its cores). The words are the same on both routes (module note).
comptime LSE_SLOT_ROUTE_LINES = 4096

#: Threads per block of every launch here (one thread per item, no shared memory: a hardware choice).
comptime LSE_TPB = 256

#: This module's ONE process-lifetime DeviceContext (core/neural_context.mojo): a context per call exhausts Metal
#: command queues.
comptime LSE_CTX_SLOT = ("MojolearnSpecialLseContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnSpecialLseContextFastV1")


@always_inline
def _wi(w: LseW, k: Int) -> Int:
    return Int(w.unsafe_load(k))


@always_inline
def _line_base(w: LseW, l: Int) -> Int:
    """The first element of line l: l = o * inner + i, base = o * len * inner + i."""
    var inner = _wi(w, LSE_W_INNER)
    var o = l // inner
    return o * _wi(w, LSE_W_LEN) * inner + (l - o * inner)


@always_inline
def _elem_line(w: LseW, t: Int) -> Int:
    """The line of element t of the planned array."""
    var inner = _wi(w, LSE_W_INNER)
    var block = _wi(w, LSE_W_LEN) * inner
    var o = t // block
    return o * inner + (t - o * block) % inner


@always_inline
def _offset(w: LseW, t: Int, strides_at: Int) -> Int:
    """The offset of element t's coordinates (the planned extents, C order) under the strides at `strides_at`."""
    var rank = _wi(w, LSE_W_RANK)
    var rest = t
    var off = 0
    for kk in range(rank):  # small-loop(the array's axes: at most 8)
        var k = rank - 1 - kk
        var n = _wi(w, LSE_W_DIMS + k)
        var c = rest % n
        rest = rest // n
        off += c * _wi(w, strides_at + k)
    return off


@always_inline
def lse_item[STAGE: Int, OP: Int, WEIGHTED: Bool](
    t: Int, a: LseF, bsrc: LseF, x: LseF, b: LseF, y: LseF, sg: LseF, pm: LseF, pi: LseI, ps: LseF, pn: LseI,
    pw: LseI, lm: LseF, lt: LseF, w: LseW,
):
    """Item t of stage STAGE (module note). a / bsrc the caller's arrays (gathers only), x / b the planned arrays, y the
    output (lines for logsumexp, elements for the softmaxes), sg the signs, pm / pi / ps / pn / pw the slot partials,
    lm the lines' shifts, lt their totals."""
    comptime if STAGE == LSE_ST_GATHER_A:
        x.unsafe_store(t, a.unsafe_load(_offset(w, t, LSE_W_STR_A)))
    elif STAGE == LSE_ST_GATHER_B:
        b.unsafe_store(t, bsrc.unsafe_load(_offset(w, t, LSE_W_STR_B)))
    elif STAGE == LSE_ST_SCATTER:
        y.unsafe_store(_offset(w, t, LSE_W_STR_OUT), x.unsafe_load(t))
    elif STAGE == LSE_ST_LINE:
        var n = _wi(w, LSE_W_LEN)
        var inner = _wi(w, LSE_W_INNER)
        var base = _line_base(w, t)
        comptime if OP == LSE_OP_LOGSUMEXP:
            var r = lse_line[WEIGHTED](x, b, base, inner, n)
            _lse_store(t, r[0], r[1], y, sg, w)
        elif OP == LSE_OP_SOFTMAX:
            if n > 0:
                lse_softmax_from_max(x, y, base, inner, n, lse_line_max(x, base, inner, n))
        else:
            if n > 0:
                var shift = lse_scipy_log_softmax_shift(lse_line_max(x, base, inner, n))
                lse_log_softmax_from_max(x, y, base, inner, n, shift)
    elif STAGE == LSE_ST_SLOT_MAX:
        var l = t // LSE_SLOTS
        var part = lse_slot_max[WEIGHTED](x, b, _line_base(w, l), _wi(w, LSE_W_INNER), _wi(w, LSE_W_LEN),
                                          t - l * LSE_SLOTS)
        pm.unsafe_store(t, part[0])
        pi.unsafe_store(t, part[1])
    elif STAGE == LSE_ST_LINE_MAX:
        var m = Float32(0.0)
        var i = Int32(-1)
        for j in range(LSE_SLOTS):  # small-loop(the 32 slot candidates of one line)
            var om = pm.unsafe_load(t * LSE_SLOTS + j)
            var oi = pi.unsafe_load(t * LSE_SLOTS + j)
            if lse_best_takes(m, i, om, oi):
                m = om
                i = oi
        if i < 0:
            m = lse_neg_inf()  # an empty line
        comptime if OP == LSE_OP_LOG_SOFTMAX:
            m = lse_scipy_log_softmax_shift(m)
        lm.unsafe_store(t, m)
    elif STAGE == LSE_ST_SLOT_SUM:
        var l = t // LSE_SLOTS
        var slot = t - l * LSE_SLOTS
        var n = _wi(w, LSE_W_LEN)
        var inner = _wi(w, LSE_W_INNER)
        var base = _line_base(w, l)
        var m = lm.unsafe_load(l)
        comptime if OP == LSE_OP_SOFTMAX:
            ps.unsafe_store(t, lse_slot_park_sum(x, y, base, inner, n, m, slot))
        elif OP == LSE_OP_LOG_SOFTMAX:
            ps.unsafe_store(t, lse_slot_sum[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, inner, n, m, slot))
        else:
            if lse_is_infinite(m):
                var part = lse_slot_settle[WEIGHTED](x, b, base, inner, n, slot)
                pn.unsafe_store(t, part[0])
                pw.unsafe_store(t, part[1])
            else:
                ps.unsafe_store(t, lse_slot_sum[WEIGHTED](x, b, base, inner, n, m, slot))
    elif STAGE == LSE_ST_LINE_FINISH:
        var m = lm.unsafe_load(t)
        comptime if OP == LSE_OP_LOGSUMEXP:
            var n = _wi(w, LSE_W_LEN)
            if n <= 0:
                _lse_store(t, lse_neg_inf(), Float32(0.0), y, sg, w)
            elif lse_is_infinite(m):
                var first = -1
                var signs = 0
                for j in range(LSE_SLOTS):  # small-loop(the 32 slot settle partials of one line)
                    var f = Int(pn.unsafe_load(t * LSE_SLOTS + j))
                    if f >= 0 and (first < 0 or f < first):
                        first = f
                    signs |= Int(pw.unsafe_load(t * LSE_SLOTS + j))
                var word = Float32(0.0)
                if first >= 0:
                    word = lse_load(x, _line_base(w, t), _wi(w, LSE_W_INNER), first)
                var r = lse_settle_value(m, word, first >= 0, signs)
                var s = lse_settle_products[WEIGHTED](r[0], r[1], x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n)
                _lse_store(t, s[0], s[1], y, sg, w)
            else:
                # the sign of an unweighted line is NaN for a NaN sum too (lse_signed), as the serial line's
                var r = lse_signed(m, _slot_total(ps, t))
                var s = lse_settle_products[WEIGHTED](r[0], r[1], x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n)
                _lse_store(t, s[0], s[1], y, sg, w)
        elif OP == LSE_OP_SOFTMAX:
            lt.unsafe_store(t, _slot_total(ps, t))
        else:
            lt.unsafe_store(t, ftz(identical_log(_slot_total(ps, t))))
    elif STAGE == LSE_ST_ELEM:
        var l = _elem_line(w, t)
        comptime if OP == LSE_OP_SOFTMAX:
            y.unsafe_store(t, lse_div(ftz(y.unsafe_load(t)), lt.unsafe_load(l)))
        else:
            y.unsafe_store(t, ftz(ftz(ftz(x.unsafe_load(t)) - lm.unsafe_load(l)) - lt.unsafe_load(l)))


@always_inline
def _slot_total(ps: LseF, l: Int) -> Float32:
    """`tree32` of line l's 32 slot sums (core/lse_line.mojo's fold32 order)."""
    var s = Array[Float32, LSE_SLOTS](fill=Float32(0.0))
    for j in range(LSE_SLOTS):  # small-loop(the 32 slot sums of one line)
        s[j] = ps.unsafe_load(l * LSE_SLOTS + j)
    return tree32(s)


@always_inline
def _lse_store(l: Int, value: Float32, sign: Float32, y: LseF, sg: LseF, w: LseW):
    """Line l's log-sum-exp and sign: without return_sign a negative sum is NaN (SciPy's rule)."""
    var v = value
    if _wi(w, LSE_W_RETURN_SIGN) == 0 and sign < Float32(0.0):
        v = bitcast[DType.float32](UInt32(0x7FC00000))  # the quiet NaN, one word on every vendor
    y.unsafe_store(l, v)
    sg.unsafe_store(l, sign)




# ---------------------------------------------------------------- the plan of one run (the entry fills it)


struct LseRun(Movable):
    """One call's run: the words, the caller's arrays (addresses) and what the plan decided."""
    var words: List[Int64]
    var a: Int  # the caller's a (float32 words)
    var b: Int  # the caller's b (float32 words; 0 without weights)
    var a_count: Int  # a's element count (the device upload)
    var b_count: Int
    var gather_a: Bool  # a is broadcast or permuted into the planned array
    var gather_b: Bool
    var scatter: Bool  # a permuted softmax goes back to x's layout
    var y: Int  # the output field (lines for logsumexp, elements for the softmaxes)
    var sg: Int  # the signs field (logsumexp with return_sign; 0 otherwise: a scratch takes them)

    def __init__(out self):
        self.words = List[Int64](length=LSE_W_LEN_WORDS, fill=Int64(0))
        self.a = 0
        self.b = 0
        self.a_count = 0
        self.b_count = 0
        self.gather_a = False
        self.gather_b = False
        self.scatter = False
        self.y = 0
        self.sg = 0

    def word(self, k: Int) -> Int:
        return Int(self.words[k])


def _addr_f(x: Int) -> LseF:
    return LseF(unsafe_from_address=x)


def _addr_i(x: Int) -> LseI:
    return LseI(unsafe_from_address=x)


def _stage_count(run: LseRun, stage: Int) -> Int:
    """The items of a stage."""
    if stage == LSE_ST_GATHER_A or stage == LSE_ST_GATHER_B or stage == LSE_ST_ELEM or stage == LSE_ST_SCATTER:
        return run.word(LSE_W_N)
    if stage == LSE_ST_SLOT_MAX or stage == LSE_ST_SLOT_SUM:
        return run.word(LSE_W_LINES) * LSE_SLOTS
    return run.word(LSE_W_LINES)


# ---------------------------------------------------------------- the host column


def _host_stage[STAGE: Int, OP: Int, WEIGHTED: Bool](
    count: Int, a: Int, bsrc: Int, x: Int, b: Int, y: Int, sg: Int, pm: Int, pi: Int, ps: Int, pn: Int, pw: Int,
    lm: Int, lt: Int, w: Int, cost: Int,
):
    """Stage STAGE's items across the host's cores (core/host_parallel.mojo): the split decides which thread computes
    an item, never what it computes."""
    if count <= 0:
        return

    def task(t: Int) {imm a, imm bsrc, imm x, imm b, imm y, imm sg, imm pm, imm pi, imm ps, imm pn, imm pw, imm lm, imm lt, imm w}:
        lse_item[STAGE, OP, WEIGHTED](t, _addr_f(a), _addr_f(bsrc), _addr_f(x), _addr_f(b), _addr_f(y), _addr_f(sg),
                                      _addr_f(pm), _addr_i(pi), _addr_f(ps), _addr_i(pn), _addr_i(pw), _addr_f(lm),
                                      _addr_f(lt), LseW(unsafe_from_address=w))

    host_parallelize(task, count, count * cost)


def lse_run_host[OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    """The call on the host column: the gathers, the route's stages, the scatter, each across the host's cores."""
    var lines = run.word(LSE_W_LINES)
    var n = run.word(LSE_W_N)
    var line_len = run.word(LSE_W_LEN)
    var w = Int(run.words.unsafe_ptr())
    var dummy = List[Float32](length=1, fill=Float32(0))
    var dummy_i = List[Int32](length=1, fill=Int32(0))
    var d = Int(dummy.unsafe_ptr())
    var di = Int(dummy_i.unsafe_ptr())
    var xs = List[Float32](length=max(n, 1) if run.gather_a else 1, fill=Float32(0))
    var bs = List[Float32](length=max(n, 1) if run.gather_b else 1, fill=Float32(0))
    var x = Int(xs.unsafe_ptr()) if run.gather_a else run.a
    var b = Int(bs.unsafe_ptr()) if run.gather_b else (run.b if WEIGHTED else x)
    # a permuted softmax computes into its own planned buffer, then scatters into the output field
    var ys = List[Float32](length=max(n, 1) if run.scatter else 1, fill=Float32(0))
    var y = Int(ys.unsafe_ptr()) if run.scatter else run.y
    var sgs = List[Float32](length=max(lines, 1) if run.sg == 0 else 1, fill=Float32(0))
    var sg = run.sg if run.sg != 0 else Int(sgs.unsafe_ptr())
    if run.gather_a:
        _host_stage[LSE_ST_GATHER_A, OP, WEIGHTED](n, run.a, d, x, d, d, d, d, di, d, di, di, d, d, w, 8)
    comptime if WEIGHTED:
        if run.gather_b:
            _host_stage[LSE_ST_GATHER_B, OP, WEIGHTED](n, d, run.b, x, b, d, d, d, di, d, di, di, d, d, w, 8)
    if lines < LSE_SLOT_ROUTE_LINES:
        var slots = max(lines * LSE_SLOTS, 1)
        var pm = List[Float32](length=slots, fill=Float32(0))
        var pi = List[Int32](length=slots, fill=Int32(-1))
        var ps = List[Float32](length=slots, fill=Float32(0))
        var pn = List[Int32](length=slots, fill=Int32(-1))
        var pw = List[Int32](length=slots, fill=Int32(0))
        var lm = List[Float32](length=max(lines, 1), fill=Float32(0))
        var lt = List[Float32](length=max(lines, 1), fill=Float32(0))
        var pma = Int(pm.unsafe_ptr())
        var pia = Int(pi.unsafe_ptr())
        var psa = Int(ps.unsafe_ptr())
        var pna = Int(pn.unsafe_ptr())
        var pwa = Int(pw.unsafe_ptr())
        var lma = Int(lm.unsafe_ptr())
        var lta = Int(lt.unsafe_ptr())
        var slot_cost = 20 * (line_len // LSE_SLOTS + 1)
        _host_stage[LSE_ST_SLOT_MAX, OP, WEIGHTED](lines * LSE_SLOTS, d, d, x, b, y, sg, pma, pia, psa, pna, pwa,
                                                   lma, lta, w, slot_cost)
        _host_stage[LSE_ST_LINE_MAX, OP, WEIGHTED](lines, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w, 64)
        _host_stage[LSE_ST_SLOT_SUM, OP, WEIGHTED](lines * LSE_SLOTS, d, d, x, b, y, sg, pma, pia, psa, pna, pwa,
                                                   lma, lta, w, slot_cost)
        _host_stage[LSE_ST_LINE_FINISH, OP, WEIGHTED](lines, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w,
                                                      64)
        comptime if OP != LSE_OP_LOGSUMEXP:
            _host_stage[LSE_ST_ELEM, OP, WEIGHTED](n, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w, 8)
        # read in place by the stages above
        _ = len(pm)
        _ = len(pi)
        _ = len(ps)
        _ = len(pn)
        _ = len(pw)
        _ = len(lm)
        _ = len(lt)
    else:
        _host_stage[LSE_ST_LINE, OP, WEIGHTED](lines, d, d, x, b, y, sg, d, di, d, di, di, d, d, w, 40 * max(line_len, 1))
    if run.scatter:
        _host_stage[LSE_ST_SCATTER, OP, WEIGHTED](n, d, d, y, d, run.y, d, d, di, d, di, di, d, d, w, 8)
    _ = len(xs)
    _ = len(bs)
    _ = len(ys)
    _ = len(sgs)
    _ = len(dummy)
    _ = len(dummy_i)
    _ = len(run.words)


# ---------------------------------------------------------------- the device column


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def lse_kernel[STAGE: Int, OP: Int, WEIGHTED: Bool](
    a: LseF, bsrc: LseF, x: LseF, b: LseF, y: LseF, sg: LseF, pm: LseF, pi: LseI, ps: LseF, pn: LseI, pw: LseI,
    lm: LseF, lt: LseF, w: LseW, count: Int64,
):
    """One thread per item of stage STAGE (`lse_item`, the host's function)."""
    var t = _gid()
    if t >= Int(count):
        return
    lse_item[STAGE, OP, WEIGHTED](t, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)


def _launch[STAGE: Int, OP: Int, WEIGHTED: Bool](
    ctx: DeviceContext, count: Int, a: LseF, bsrc: LseF, x: LseF, b: LseF, y: LseF, sg: LseF, pm: LseF, pi: LseI,
    ps: LseF, pn: LseI, pw: LseI, lm: LseF, lt: LseF, w: LseW,
) raises:
    if count <= 0:
        return
    ctx.enqueue_function[lse_kernel[STAGE, OP, WEIGHTED]](
        a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w, Int64(count),
        grid_dim=ceildiv(count, LSE_TPB), block_dim=LSE_TPB,
    )


def lse_run_device[OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    """The call on this library's GPU: one upload of a (and b), the gathers, the route's launches and the scatter on
    the device, one download of the output (and the signs), one synchronize."""
    var lines = run.word(LSE_W_LINES)
    var n = run.word(LSE_W_N)
    var ctx = process_ctx[LSE_CTX_SLOT]()
    var dw = ctx.enqueue_create_buffer[DType.int64](LSE_W_LEN_WORDS)
    ctx.enqueue_copy(dst_buf=dw, src_ptr=LseW(unsafe_from_address=Int(run.words.unsafe_ptr())))
    var da = ctx.enqueue_create_buffer[DType.float32](max(run.a_count, 1))
    if run.a_count > 0:
        ctx.enqueue_copy(dst_buf=da, src_ptr=_addr_f(run.a))
    var db = ctx.enqueue_create_buffer[DType.float32](max(run.b_count, 1) if WEIGHTED else 1)
    comptime if WEIGHTED:
        if run.b_count > 0:
            ctx.enqueue_copy(dst_buf=db, src_ptr=_addr_f(run.b))
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n, 1) if run.gather_a else 1)
    var dbp = ctx.enqueue_create_buffer[DType.float32](max(n, 1) if run.gather_b else 1)
    var out_count = lines if OP == LSE_OP_LOGSUMEXP else n
    var dy = ctx.enqueue_create_buffer[DType.float32](max(out_count, 1))
    var dyp = ctx.enqueue_create_buffer[DType.float32](max(n, 1) if run.scatter else 1)
    var dsg = ctx.enqueue_create_buffer[DType.float32](max(lines, 1) if OP == LSE_OP_LOGSUMEXP else 1)
    var slot_route = lines < LSE_SLOT_ROUTE_LINES
    var slots = max(lines * LSE_SLOTS, 1) if slot_route else 1
    var dpm = ctx.enqueue_create_buffer[DType.float32](slots)
    var dpi = ctx.enqueue_create_buffer[DType.int32](slots)
    var dps = ctx.enqueue_create_buffer[DType.float32](slots)
    var dpn = ctx.enqueue_create_buffer[DType.int32](slots)
    var dpw = ctx.enqueue_create_buffer[DType.int32](slots)
    var dlm = ctx.enqueue_create_buffer[DType.float32](max(lines, 1) if slot_route else 1)
    var dlt = ctx.enqueue_create_buffer[DType.float32](max(lines, 1) if slot_route else 1)
    if slot_route:
        dpn.enqueue_fill(Int32(-1))
        dpw.enqueue_fill(Int32(0))
    # every pointer as an any-origin word (x/fp_dev.mojo's form): x is a's buffer and b is x's when nothing is gathered,
    # and one buffer under two typed origins in one launch is refused as a mutable alias
    var a: LseF = da.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var bsrc: LseF = db.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var x: LseF = a
    if run.gather_a:
        x = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var b: LseF = x
    comptime if WEIGHTED:
        b = bsrc
    if run.gather_b:
        b = dbp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y_out: LseF = dy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y: LseF = y_out
    if run.scatter:
        y = dyp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sg: LseF = dsg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pm: LseF = dpm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pi: LseI = dpi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ps: LseF = dps.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pn: LseI = dpn.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pw: LseI = dpw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lm: LseF = dlm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lt: LseF = dlt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var w: LseW = dw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if run.gather_a:
        _launch[LSE_ST_GATHER_A, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    comptime if WEIGHTED:
        if run.gather_b:
            _launch[LSE_ST_GATHER_B, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    if slot_route:
        _launch[LSE_ST_SLOT_MAX, OP, WEIGHTED](ctx, lines * LSE_SLOTS, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm,
                                               lt, w)
        _launch[LSE_ST_LINE_MAX, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
        _launch[LSE_ST_SLOT_SUM, OP, WEIGHTED](ctx, lines * LSE_SLOTS, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm,
                                               lt, w)
        _launch[LSE_ST_LINE_FINISH, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
        comptime if OP != LSE_OP_LOGSUMEXP:
            _launch[LSE_ST_ELEM, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    else:
        _launch[LSE_ST_LINE, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    if run.scatter:
        # x of the scatter is the planned output, y the output in x's layout
        _launch[LSE_ST_SCATTER, OP, WEIGHTED](ctx, n, a, bsrc, y, b, y_out, sg, pm, pi, ps, pn, pw, lm, lt,
                                              w)
    if out_count > 0:
        ctx.enqueue_copy(dst_ptr=_addr_f(run.y), src_buf=dy)
    comptime if OP == LSE_OP_LOGSUMEXP:
        if run.sg != 0 and lines > 0:
            ctx.enqueue_copy(dst_ptr=_addr_f(run.sg), src_buf=dsg)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = dw^
    _ = da^
    _ = db^
    _ = dx^
    _ = dbp^
    _ = dy^
    _ = dyp^
    _ = dsg^
    _ = dpm^
    _ = dpi^
    _ = dps^
    _ = dpn^
    _ = dpw^
    _ = dlm^
    _ = dlt^
    _ = len(run.words)


# ================================================================ THE FLOAT64 COLUMN (lane w871, 2026-12-25)
#
# A call whose arrays are float64 (or integers, which SciPy takes as float64) is computed and answered in float64, as
# SciPy does and as every other function of `special` does (box round r41: logsumexp([1000, 1000, -1000]) was
# 1000.6931762695312, the float32 nearest 1000.6931471805599). The stages, the routes, the words of a call, the plan
# and the order of every sum are the float32 column's above; only the word is core/d64_words.mojo's binary64 (as
# UInt64, so the Apple GPU runs it by integer arithmetic) and the bodies core/lse_line64.mojo's. A call whose arrays
# are float32 runs the float32 column as before and pays nothing for this one. The two columns are kept statement for
# statement: a change of a stage is made in both.


@always_inline
def _lse_store64(l: Int, value: D64, sign: D64, y: LseD, sg: LseD, w: LseW):
    """Line l's log-sum-exp and sign: without return_sign a negative sum is NaN (SciPy's rule). Published words: a NaN
    is the canonical one on every column."""
    var v = value
    if _wi(w, LSE_W_RETURN_SIGN) == 0 and dlt(sign, D64_ZERO):
        v = D64_NAN
    y.unsafe_store(l, dcanon(v))
    sg.unsafe_store(l, dcanon(sign))


@always_inline
def _slot_total64(ps: LseD, l: Int) -> D64:
    """The fold32 tree of line l's 32 slot sums (`_slot_total`'s order)."""
    var s = Array[UInt64, LSE64_SLOTS](fill=D64_ZERO)
    for j in range(LSE64_SLOTS):  # small-loop(the 32 slot sums of one line)
        s[j] = ps.unsafe_load(l * LSE64_SLOTS + j)
    return lse64_tree(s, LSE64_SLOTS)


@always_inline
def lse_item64[STAGE: Int, OP: Int, WEIGHTED: Bool](
    t: Int, a: LseD, bsrc: LseD, x: LseD, b: LseD, y: LseD, sg: LseD, pm: LseD, pi: LseI, ps: LseD, pn: LseI,
    pw: LseI, lm: LseD, lt: LseD, w: LseW,
):
    """Item t of stage STAGE on float64 words: `lse_item`'s statements over core/lse_line64.mojo."""
    comptime if STAGE == LSE_ST_GATHER_A:
        x.unsafe_store(t, a.unsafe_load(_offset(w, t, LSE_W_STR_A)))
    elif STAGE == LSE_ST_GATHER_B:
        b.unsafe_store(t, bsrc.unsafe_load(_offset(w, t, LSE_W_STR_B)))
    elif STAGE == LSE_ST_SCATTER:
        y.unsafe_store(_offset(w, t, LSE_W_STR_OUT), x.unsafe_load(t))
    elif STAGE == LSE_ST_LINE:
        var n = _wi(w, LSE_W_LEN)
        var inner = _wi(w, LSE_W_INNER)
        var base = _line_base(w, t)
        comptime if OP == LSE_OP_LOGSUMEXP:
            var r = lse64_line[WEIGHTED](x, b, base, inner, n)
            _lse_store64(t, r[0], r[1], y, sg, w)
        elif OP == LSE_OP_SOFTMAX:
            if n > 0:
                lse64_softmax_from_max(x, y, base, inner, n, lse64_line_max(x, base, inner, n))
        else:
            if n > 0:
                var shift = lse64_scipy_log_softmax_shift(lse64_line_max(x, base, inner, n))
                lse64_log_softmax_from_max(x, y, base, inner, n, shift)
    elif STAGE == LSE_ST_SLOT_MAX:
        var l = t // LSE64_SLOTS
        var part = lse64_slot_max[WEIGHTED](x, b, _line_base(w, l), _wi(w, LSE_W_INNER), _wi(w, LSE_W_LEN),
                                            t - l * LSE64_SLOTS)
        pm.unsafe_store(t, part[0])
        pi.unsafe_store(t, part[1])
    elif STAGE == LSE_ST_LINE_MAX:
        var m = D64_ZERO
        var i = Int32(-1)
        for j in range(LSE64_SLOTS):  # small-loop(the 32 slot candidates of one line)
            var om = pm.unsafe_load(t * LSE64_SLOTS + j)
            var oi = pi.unsafe_load(t * LSE64_SLOTS + j)
            if lse64_best_takes(m, i, om, oi):
                m = om
                i = oi
        if i < 0:
            m = D64_NEG_INF  # an empty line
        comptime if OP == LSE_OP_LOG_SOFTMAX:
            m = lse64_scipy_log_softmax_shift(m)
        lm.unsafe_store(t, m)
    elif STAGE == LSE_ST_SLOT_SUM:
        var l = t // LSE64_SLOTS
        var slot = t - l * LSE64_SLOTS
        var n = _wi(w, LSE_W_LEN)
        var inner = _wi(w, LSE_W_INNER)
        var base = _line_base(w, l)
        var m = lm.unsafe_load(l)
        comptime if OP == LSE_OP_SOFTMAX:
            ps.unsafe_store(t, lse64_slot_park_sum(x, y, base, inner, n, m, slot))
        elif OP == LSE_OP_LOG_SOFTMAX:
            ps.unsafe_store(t, lse64_slot_sum[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, inner, n, m, slot))
        else:
            if lse64_is_infinite(m):
                var part = lse64_slot_settle[WEIGHTED](x, b, base, inner, n, slot)
                pn.unsafe_store(t, part[0])
                pw.unsafe_store(t, part[1])
            else:
                ps.unsafe_store(t, lse64_slot_sum[WEIGHTED](x, b, base, inner, n, m, slot))
    elif STAGE == LSE_ST_LINE_FINISH:
        var m = lm.unsafe_load(t)
        comptime if OP == LSE_OP_LOGSUMEXP:
            var n = _wi(w, LSE_W_LEN)
            if n <= 0:
                _lse_store64(t, D64_NEG_INF, D64_ZERO, y, sg, w)
            elif lse64_is_infinite(m):
                var first = -1
                var signs = 0
                for j in range(LSE64_SLOTS):  # small-loop(the 32 slot settle partials of one line)
                    var f = Int(pn.unsafe_load(t * LSE64_SLOTS + j))
                    if f >= 0 and (first < 0 or f < first):
                        first = f
                    signs |= Int(pw.unsafe_load(t * LSE64_SLOTS + j))
                var word = D64_ZERO
                if first >= 0:
                    word = lse64_load(x, _line_base(w, t), _wi(w, LSE_W_INNER), first)
                var r = lse64_settle_value(m, word, first >= 0, signs)
                var s = lse64_settle_products[WEIGHTED](r[0], r[1], x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n)
                _lse_store64(t, s[0], s[1], y, sg, w)
            else:
                var r = lse64_signed(m, _slot_total64(ps, t))
                var s = lse64_settle_products[WEIGHTED](r[0], r[1], x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n)
                _lse_store64(t, s[0], s[1], y, sg, w)
        elif OP == LSE_OP_SOFTMAX:
            lt.unsafe_store(t, _slot_total64(ps, t))
        else:
            lt.unsafe_store(t, dlog(_slot_total64(ps, t)))
    elif STAGE == LSE_ST_ELEM:
        var l = _elem_line(w, t)
        comptime if OP == LSE_OP_SOFTMAX:
            y.unsafe_store(t, dcanon(ddiv(y.unsafe_load(t), lt.unsafe_load(l))))
        else:
            y.unsafe_store(t, dcanon(dsub(dsub(x.unsafe_load(t), lm.unsafe_load(l)), lt.unsafe_load(l))))


def _addr_d(x: Int) -> LseD:
    return LseD(unsafe_from_address=x)


def _host_stage64[STAGE: Int, OP: Int, WEIGHTED: Bool](
    count: Int, a: Int, bsrc: Int, x: Int, b: Int, y: Int, sg: Int, pm: Int, pi: Int, ps: Int, pn: Int, pw: Int,
    lm: Int, lt: Int, w: Int, cost: Int,
):
    """Stage STAGE's float64 items across the host's cores (`_host_stage`'s split)."""
    if count <= 0:
        return

    def task(t: Int) {imm a, imm bsrc, imm x, imm b, imm y, imm sg, imm pm, imm pi, imm ps, imm pn, imm pw, imm lm, imm lt, imm w}:
        lse_item64[STAGE, OP, WEIGHTED](t, _addr_d(a), _addr_d(bsrc), _addr_d(x), _addr_d(b), _addr_d(y), _addr_d(sg),
                                        _addr_d(pm), _addr_i(pi), _addr_d(ps), _addr_i(pn), _addr_i(pw), _addr_d(lm),
                                        _addr_d(lt), LseW(unsafe_from_address=w))

    host_parallelize(task, count, count * cost)


def lse_run_host64[OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    """The float64 call on the host column: `lse_run_host`'s stages over float64 words (run.a, run.b, run.y and run.sg
    are float64 arrays)."""
    var lines = run.word(LSE_W_LINES)
    var n = run.word(LSE_W_N)
    var line_len = run.word(LSE_W_LEN)
    var w = Int(run.words.unsafe_ptr())
    var dummy = List[UInt64](length=1, fill=D64_ZERO)
    var dummy_i = List[Int32](length=1, fill=Int32(0))
    var d = Int(dummy.unsafe_ptr())
    var di = Int(dummy_i.unsafe_ptr())
    var xs = List[UInt64](length=max(n, 1) if run.gather_a else 1, fill=D64_ZERO)
    var bs = List[UInt64](length=max(n, 1) if run.gather_b else 1, fill=D64_ZERO)
    var x = Int(xs.unsafe_ptr()) if run.gather_a else run.a
    var b = Int(bs.unsafe_ptr()) if run.gather_b else (run.b if WEIGHTED else x)
    # a permuted softmax computes into its own planned buffer, then scatters into the output field
    var ys = List[UInt64](length=max(n, 1) if run.scatter else 1, fill=D64_ZERO)
    var y = Int(ys.unsafe_ptr()) if run.scatter else run.y
    var sgs = List[UInt64](length=max(lines, 1) if run.sg == 0 else 1, fill=D64_ZERO)
    var sg = run.sg if run.sg != 0 else Int(sgs.unsafe_ptr())
    if run.gather_a:
        _host_stage64[LSE_ST_GATHER_A, OP, WEIGHTED](n, run.a, d, x, d, d, d, d, di, d, di, di, d, d, w, 8)
    comptime if WEIGHTED:
        if run.gather_b:
            _host_stage64[LSE_ST_GATHER_B, OP, WEIGHTED](n, d, run.b, x, b, d, d, d, di, d, di, di, d, d, w, 8)
    if lines < LSE_SLOT_ROUTE_LINES:
        var slots = max(lines * LSE64_SLOTS, 1)
        var pm = List[UInt64](length=slots, fill=D64_ZERO)
        var pi = List[Int32](length=slots, fill=Int32(-1))
        var ps = List[UInt64](length=slots, fill=D64_ZERO)
        var pn = List[Int32](length=slots, fill=Int32(-1))
        var pw = List[Int32](length=slots, fill=Int32(0))
        var lm = List[UInt64](length=max(lines, 1), fill=D64_ZERO)
        var lt = List[UInt64](length=max(lines, 1), fill=D64_ZERO)
        var pma = Int(pm.unsafe_ptr())
        var pia = Int(pi.unsafe_ptr())
        var psa = Int(ps.unsafe_ptr())
        var pna = Int(pn.unsafe_ptr())
        var pwa = Int(pw.unsafe_ptr())
        var lma = Int(lm.unsafe_ptr())
        var lta = Int(lt.unsafe_ptr())
        var slot_cost = 20 * (line_len // LSE64_SLOTS + 1)
        _host_stage64[LSE_ST_SLOT_MAX, OP, WEIGHTED](lines * LSE64_SLOTS, d, d, x, b, y, sg, pma, pia, psa, pna, pwa,
                                                     lma, lta, w, slot_cost)
        _host_stage64[LSE_ST_LINE_MAX, OP, WEIGHTED](lines, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w, 64)
        _host_stage64[LSE_ST_SLOT_SUM, OP, WEIGHTED](lines * LSE64_SLOTS, d, d, x, b, y, sg, pma, pia, psa, pna, pwa,
                                                     lma, lta, w, slot_cost)
        _host_stage64[LSE_ST_LINE_FINISH, OP, WEIGHTED](lines, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w,
                                                        64)
        comptime if OP != LSE_OP_LOGSUMEXP:
            _host_stage64[LSE_ST_ELEM, OP, WEIGHTED](n, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w, 8)
        # read in place by the stages above
        _ = len(pm)
        _ = len(pi)
        _ = len(ps)
        _ = len(pn)
        _ = len(pw)
        _ = len(lm)
        _ = len(lt)
    else:
        _host_stage64[LSE_ST_LINE, OP, WEIGHTED](lines, d, d, x, b, y, sg, d, di, d, di, di, d, d, w,
                                                 40 * max(line_len, 1))
    if run.scatter:
        _host_stage64[LSE_ST_SCATTER, OP, WEIGHTED](n, d, d, y, d, run.y, d, d, di, d, di, di, d, d, w, 8)
    _ = len(xs)
    _ = len(bs)
    _ = len(ys)
    _ = len(sgs)
    _ = len(dummy)
    _ = len(dummy_i)
    _ = len(run.words)


def lse_kernel64[STAGE: Int, OP: Int, WEIGHTED: Bool](
    a: LseD, bsrc: LseD, x: LseD, b: LseD, y: LseD, sg: LseD, pm: LseD, pi: LseI, ps: LseD, pn: LseI, pw: LseI,
    lm: LseD, lt: LseD, w: LseW, count: Int64,
):
    """One thread per float64 item of stage STAGE (`lse_item64`, the host's function)."""
    var t = _gid()
    if t >= Int(count):
        return
    lse_item64[STAGE, OP, WEIGHTED](t, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)


def _launch64[STAGE: Int, OP: Int, WEIGHTED: Bool](
    ctx: DeviceContext, count: Int, a: LseD, bsrc: LseD, x: LseD, b: LseD, y: LseD, sg: LseD, pm: LseD, pi: LseI,
    ps: LseD, pn: LseI, pw: LseI, lm: LseD, lt: LseD, w: LseW,
) raises:
    if count <= 0:
        return
    ctx.enqueue_function[lse_kernel64[STAGE, OP, WEIGHTED]](
        a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w, Int64(count),
        grid_dim=ceildiv(count, LSE_TPB), block_dim=LSE_TPB,
    )


def lse_run_device64[OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    """The float64 call on this library's GPU: `lse_run_device`'s uploads, launches and downloads over float64 words
    (binary64 as UInt64 buffers), one synchronize."""
    var lines = run.word(LSE_W_LINES)
    var n = run.word(LSE_W_N)
    var ctx = process_ctx[LSE_CTX_SLOT]()
    var dw = ctx.enqueue_create_buffer[DType.int64](LSE_W_LEN_WORDS)
    ctx.enqueue_copy(dst_buf=dw, src_ptr=LseW(unsafe_from_address=Int(run.words.unsafe_ptr())))
    var da = ctx.enqueue_create_buffer[DType.uint64](max(run.a_count, 1))
    if run.a_count > 0:
        ctx.enqueue_copy(dst_buf=da, src_ptr=_addr_d(run.a))
    var db = ctx.enqueue_create_buffer[DType.uint64](max(run.b_count, 1) if WEIGHTED else 1)
    comptime if WEIGHTED:
        if run.b_count > 0:
            ctx.enqueue_copy(dst_buf=db, src_ptr=_addr_d(run.b))
    var dx = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) if run.gather_a else 1)
    var dbp = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) if run.gather_b else 1)
    var out_count = lines if OP == LSE_OP_LOGSUMEXP else n
    var dy = ctx.enqueue_create_buffer[DType.uint64](max(out_count, 1))
    var dyp = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) if run.scatter else 1)
    var dsg = ctx.enqueue_create_buffer[DType.uint64](max(lines, 1) if OP == LSE_OP_LOGSUMEXP else 1)
    var slot_route = lines < LSE_SLOT_ROUTE_LINES
    var slots = max(lines * LSE64_SLOTS, 1) if slot_route else 1
    var dpm = ctx.enqueue_create_buffer[DType.uint64](slots)
    var dpi = ctx.enqueue_create_buffer[DType.int32](slots)
    var dps = ctx.enqueue_create_buffer[DType.uint64](slots)
    var dpn = ctx.enqueue_create_buffer[DType.int32](slots)
    var dpw = ctx.enqueue_create_buffer[DType.int32](slots)
    var dlm = ctx.enqueue_create_buffer[DType.uint64](max(lines, 1) if slot_route else 1)
    var dlt = ctx.enqueue_create_buffer[DType.uint64](max(lines, 1) if slot_route else 1)
    if slot_route:
        dpn.enqueue_fill(Int32(-1))
        dpw.enqueue_fill(Int32(0))
    # every pointer as an any-origin word (`lse_run_device`'s note: x is a's buffer and b is x's when nothing is gathered)
    var a: LseD = da.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var bsrc: LseD = db.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var x: LseD = a
    if run.gather_a:
        x = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var b: LseD = x
    comptime if WEIGHTED:
        b = bsrc
    if run.gather_b:
        b = dbp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y_out: LseD = dy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y: LseD = y_out
    if run.scatter:
        y = dyp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sg: LseD = dsg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pm: LseD = dpm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pi: LseI = dpi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ps: LseD = dps.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pn: LseI = dpn.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pw: LseI = dpw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lm: LseD = dlm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lt: LseD = dlt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var w: LseW = dw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if run.gather_a:
        _launch64[LSE_ST_GATHER_A, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    comptime if WEIGHTED:
        if run.gather_b:
            _launch64[LSE_ST_GATHER_B, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    if slot_route:
        _launch64[LSE_ST_SLOT_MAX, OP, WEIGHTED](ctx, lines * LSE64_SLOTS, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm,
                                                 lt, w)
        _launch64[LSE_ST_LINE_MAX, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
        _launch64[LSE_ST_SLOT_SUM, OP, WEIGHTED](ctx, lines * LSE64_SLOTS, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm,
                                                 lt, w)
        _launch64[LSE_ST_LINE_FINISH, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
        comptime if OP != LSE_OP_LOGSUMEXP:
            _launch64[LSE_ST_ELEM, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    else:
        _launch64[LSE_ST_LINE, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    if run.scatter:
        # x of the scatter is the planned output, y the output in x's layout
        _launch64[LSE_ST_SCATTER, OP, WEIGHTED](ctx, n, a, bsrc, y, b, y_out, sg, pm, pi, ps, pn, pw, lm, lt,
                                                w)
    if out_count > 0:
        ctx.enqueue_copy(dst_ptr=_addr_d(run.y), src_buf=dy)
    comptime if OP == LSE_OP_LOGSUMEXP:
        if run.sg != 0 and lines > 0:
            ctx.enqueue_copy(dst_ptr=_addr_d(run.sg), src_buf=dsg)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = dw^
    _ = da^
    _ = db^
    _ = dx^
    _ = dbp^
    _ = dy^
    _ = dyp^
    _ = dsg^
    _ = dpm^
    _ = dpi^
    _ = dps^
    _ = dpn^
    _ = dpw^
    _ = dlm^
    _ = dlt^
    _ = len(run.words)
