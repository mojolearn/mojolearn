# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF `special.logsumexp`, `special.softmax` AND `special.log_softmax` ON ONE COLUMN (lane w530-t5, 2026-12-20).
core/lse_fn_entry.mojo plans a call (the lines, the gathers, the route) and hands this module the words; every item
here calls core/lse_line.mojo, the one body, so the host column and every GPU vendor give the same words.
THE WIDTH W of a call is a compile-time parameter of every function here (lane w874): float32, or uint64 for a call in float64
(core/width_words.mojo: a binary64 in a 64-bit word, so the Apple GPU runs it by integer arithmetic). One text for both.

THE ITEMS (one function per stage, `lse_item[W, STAGE, OP, WEIGHTED]`, the same function on the host and in the kernels):
  LSE_ST_GATHER_A / _B   element t of the planned array: a's (b's) word at the source offset of t's coordinates
                         (a broadcast axis has source stride 0; a permutation moves the reduced axes last)
  LSE_ST_LINE            line l whole, serially (one host task item or one device thread per line): the route for
                         many lines
  LSE_ST_SLOT_MAX        (line, slot): the slot's candidate maximum (32 per line)
  LSE_ST_LINE_MAX        line l: the slots' candidates combined in slot order (core/lse_line.mojo lse_best_takes: a
                         total order, so this is the serial scan's element), the line's shift, and the position left out
                         of its sums (`lse_rest_at`), kept in the line's first slot candidate, which nothing reads again
  LSE_ST_SLOT_SUM        (line, slot): the slot's shifted sum, for a logarithm without the line's maximum's own term
                         (softmax: all of it, each exponential parked in the output), or for an
                         infinite maximum the slot's settle partials
  LSE_ST_LINE_FINISH     line l: `tree32` of its slots, then the log-sum-exp and sign, or the softmax's total / the
                         log-softmax's log total
  LSE_ST_ELEM            element t: the softmax division, or the log-softmax's (x - shift) - log total
  LSE_ST_SCATTER         element t of a permuted softmax: back to its place in x's layout
The slot route (few lines, each long) and the line route (many lines) compute the same slots in the same order: the
route decides which thread computes a word, never the word (LSE_SLOT_ROUTE_LINES).

THE WORDS (an Int64 list, LSE_W_LEN words, uploaded once per call to the device): see the LSE_W_* names.

CARE: everything is once per call (the plan, one upload of each input, the launches, one download of each output, one
synchronize; neither copy for an array lent where it lies on the device and the answer made there: core/lent_operand.mojo);
no host step between the device launches. The scratch of the slot route is 32 words a line, only for
fewer than LSE_SLOT_ROUTE_LINES lines. No state: the device context is the process's one context of this module's
slot (core/neural_context.mojo `process_ctx`).
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from core.device_write import land_words
from core.host_parallel import host_parallelize
from core.lent_operand import words_up
from core.session_queue import SPECIAL_LSE_CTX_SLOT
from core.lse_line import (
    LSE_SLOTS, lse_neg_inf, lse_is_infinite, lse_load, lse_line, lse_line_best, lse_line_close, lse_line_max, lse_log_total,
    lse_rest_at, lse_slot_max, lse_best_takes, lse_slot_sum,
    lse_slot_park_sum, lse_slot_settle, lse_settle_value, lse_div, lse_log_div, lse_softmax_from_max,
    lse_log_softmax_from_max, lse_scipy_log_softmax_shift, lse_settle_products,
)
from core.fold32 import tree32
from core.width_words import ucanon, uflush, ult, unan, unum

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
#: command queues. The session's queue (core/session_queue.mojo SPECIAL_LSE_CTX_SLOT, the same two names as before), so
#: an array a Session lent is read where it lies with no choice of a context at the run.
comptime LSE_CTX_SLOT = SPECIAL_LSE_CTX_SLOT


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
def lse_item[W: DType, STAGE: Int, OP: Int, WEIGHTED: Bool](
    t: Int,
    a: MutPointer[Scalar[W], MutAnyOrigin], bsrc: MutPointer[Scalar[W], MutAnyOrigin], x: MutPointer[Scalar[W], MutAnyOrigin],
    b: MutPointer[Scalar[W], MutAnyOrigin], y: MutPointer[Scalar[W], MutAnyOrigin], sg: MutPointer[Scalar[W], MutAnyOrigin],
    pm: MutPointer[Scalar[W], MutAnyOrigin], pi: LseI, ps: MutPointer[Scalar[W], MutAnyOrigin], pn: LseI, pw: LseI,
    lm: MutPointer[Scalar[W], MutAnyOrigin], lt: MutPointer[Scalar[W], MutAnyOrigin], w: LseW,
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
                var best = lse_line_best(x, base, inner, n)
                var m = lse_load(x, base, inner, best)
                lse_log_softmax_from_max(x, y, base, inner, n, lse_scipy_log_softmax_shift(m), lse_rest_at(m, best))
    elif STAGE == LSE_ST_SLOT_MAX:
        var l = t // LSE_SLOTS
        var part = lse_slot_max[WEIGHTED](x, b, _line_base(w, l), _wi(w, LSE_W_INNER), _wi(w, LSE_W_LEN),
                                          t - l * LSE_SLOTS)
        pm.unsafe_store(t, part[0])
        pi.unsafe_store(t, part[1])
    elif STAGE == LSE_ST_LINE_MAX:
        var m = unum[W, 0.0]()
        var i = Int32(-1)
        for j in range(LSE_SLOTS):  # small-loop(the 32 slot candidates of one line)
            var om = pm.unsafe_load(t * LSE_SLOTS + j)
            var oi = pi.unsafe_load(t * LSE_SLOTS + j)
            if lse_best_takes(m, i, om, oi):
                m = om
                i = oi
        if i < 0:
            m = lse_neg_inf[W]()  # an empty line
        comptime if OP != LSE_OP_SOFTMAX:
            pi.unsafe_store(t * LSE_SLOTS, Int32(lse_rest_at(m, Int(i))))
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
            ps.unsafe_store(t, lse_slot_sum[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, inner, n, m, slot,
                                                   Int(pi.unsafe_load(l * LSE_SLOTS))))
        else:
            if lse_is_infinite(m):
                var part = lse_slot_settle[WEIGHTED](x, b, base, inner, n, slot)
                pn.unsafe_store(t, part[0])
                pw.unsafe_store(t, part[1])
            else:
                ps.unsafe_store(t, lse_slot_sum[WEIGHTED](x, b, base, inner, n, m, slot,
                                                          Int(pi.unsafe_load(l * LSE_SLOTS))))
    elif STAGE == LSE_ST_LINE_FINISH:
        var m = lm.unsafe_load(t)
        comptime if OP == LSE_OP_LOGSUMEXP:
            var n = _wi(w, LSE_W_LEN)
            if n <= 0:
                _lse_store(t, lse_neg_inf[W](), unum[W, 0.0](), y, sg, w)
            elif lse_is_infinite(m):
                var first = -1
                var signs = 0
                for j in range(LSE_SLOTS):  # small-loop(the 32 slot settle partials of one line)
                    var f = Int(pn.unsafe_load(t * LSE_SLOTS + j))
                    if f >= 0 and (first < 0 or f < first):
                        first = f
                    signs |= Int(pw.unsafe_load(t * LSE_SLOTS + j))
                var word = unum[W, 0.0]()
                if first >= 0:
                    word = lse_load(x, _line_base(w, t), _wi(w, LSE_W_INNER), first)
                var r = lse_settle_value(m, word, first >= 0, signs)
                var s = lse_settle_products[WEIGHTED](r[0], r[1], x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n)
                _lse_store(t, s[0], s[1], y, sg, w)
            else:
                # the sign of an unweighted line is NaN for a NaN sum too (lse_signed), as the serial line's
                var r = lse_line_close[WEIGHTED](x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n, m,
                                                 Int(pi.unsafe_load(t * LSE_SLOTS)), _slot_total(ps, t))
                var s = lse_settle_products[WEIGHTED](r[0], r[1], x, b, _line_base(w, t), _wi(w, LSE_W_INNER), n)
                _lse_store(t, s[0], s[1], y, sg, w)
        elif OP == LSE_OP_SOFTMAX:
            lt.unsafe_store(t, _slot_total(ps, t))
        else:
            lt.unsafe_store(t, lse_log_total(_slot_total(ps, t), Int(pi.unsafe_load(t * LSE_SLOTS))))
    elif STAGE == LSE_ST_ELEM:
        var l = _elem_line(w, t)
        comptime if OP == LSE_OP_SOFTMAX:
            y.unsafe_store(t, lse_div(uflush(y.unsafe_load(t)), lt.unsafe_load(l)))
        else:
            y.unsafe_store(t, lse_log_div(uflush(x.unsafe_load(t)), lm.unsafe_load(l), lt.unsafe_load(l)))


@always_inline
def _slot_total[W: DType](ps: MutPointer[Scalar[W], MutAnyOrigin], l: Int) -> Scalar[W]:
    """`tree32` of line l's 32 slot sums (core/lse_line.mojo's fold32 order)."""
    var s = Array[Scalar[W], LSE_SLOTS](fill=unum[W, 0.0]())
    for j in range(LSE_SLOTS):  # small-loop(the 32 slot sums of one line)
        s[j] = ps.unsafe_load(l * LSE_SLOTS + j)
    return tree32(s)


@always_inline
def _lse_store[W: DType](
    l: Int, value: Scalar[W], sign: Scalar[W], y: MutPointer[Scalar[W], MutAnyOrigin], sg: MutPointer[Scalar[W], MutAnyOrigin], w: LseW,
):
    """Line l's log-sum-exp and sign, published: without return_sign a negative sum is NaN (SciPy's rule)."""
    var v = value
    if _wi(w, LSE_W_RETURN_SIGN) == 0 and ult(sign, unum[W, 0.0]()):
        v = unan[W]()
    y.unsafe_store(l, ucanon(v))
    sg.unsafe_store(l, ucanon(sign))



# ---------------------------------------------------------------- the plan of one run (the entry fills it)


struct LseRun(Movable):
    """One call's run: the words, the caller's arrays (addresses) and what the plan decided."""
    var words: List[Int64]
    var a: Int  # the caller's a (words of the call's width)
    var b: Int  # the caller's b (the same; 0 without weights)
    var a_count: Int  # a's element count (the device upload)
    var b_count: Int
    var gather_a: Bool  # a is broadcast or permuted into the planned array
    var gather_b: Bool
    var scatter: Bool  # a permuted softmax goes back to x's layout
    var y: Int  # the output field (lines for logsumexp, elements for the softmaxes)
    var sg: Int  # the signs field (logsumexp with return_sign; 0 otherwise: a scratch takes them)
    var lent: Int  # the lent word (core/lent_operand.mojo): slot 0 a, 1 b; 0 on the host column
    var out_word: Int  # the dtype word of y's and sg's memory when they lie on the device; 0 host memory

    def __init__(out self):
        self.lent = 0
        self.out_word = 0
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


def _addr[W: DType](x: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    return MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=x)


def _addr_i(x: Int) -> LseI:
    return LseI(unsafe_from_address=x)




# ---------------------------------------------------------------- the host column


def _host_stage[W: DType, STAGE: Int, OP: Int, WEIGHTED: Bool](
    count: Int, a: Int, bsrc: Int, x: Int, b: Int, y: Int, sg: Int, pm: Int, pi: Int, ps: Int, pn: Int, pw: Int,
    lm: Int, lt: Int, w: Int, cost: Int,
):
    """Stage STAGE's items across the host's cores (core/host_parallel.mojo): the split decides which thread computes
    an item, never what it computes."""
    if count <= 0:
        return

    def task(t: Int) {imm a, imm bsrc, imm x, imm b, imm y, imm sg, imm pm, imm pi, imm ps, imm pn, imm pw, imm lm, imm lt, imm w}:
        lse_item[W, STAGE, OP, WEIGHTED](t, _addr[W](a), _addr[W](bsrc), _addr[W](x), _addr[W](b), _addr[W](y),
                                         _addr[W](sg), _addr[W](pm), _addr_i(pi), _addr[W](ps), _addr_i(pn), _addr_i(pw),
                                         _addr[W](lm), _addr[W](lt), LseW(unsafe_from_address=w))

    host_parallelize(task, count, count * cost)


def lse_run_host[W: DType, OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    """The call on the host column: the gathers, the route's stages, the scatter, each across the host's cores."""
    var lines = run.word(LSE_W_LINES)
    var n = run.word(LSE_W_N)
    var line_len = run.word(LSE_W_LEN)
    var w = Int(run.words.unsafe_ptr())
    var dummy = List[Scalar[W]](length=1, fill=Scalar[W](0))
    var dummy_i = List[Int32](length=1, fill=Int32(0))
    var d = Int(dummy.unsafe_ptr())
    var di = Int(dummy_i.unsafe_ptr())
    var xs = List[Scalar[W]](length=max(n, 1) if run.gather_a else 1, fill=Scalar[W](0))
    var bs = List[Scalar[W]](length=max(n, 1) if run.gather_b else 1, fill=Scalar[W](0))
    var x = Int(xs.unsafe_ptr()) if run.gather_a else run.a
    var b = Int(bs.unsafe_ptr()) if run.gather_b else (run.b if WEIGHTED else x)
    # a permuted softmax computes into its own planned buffer, then scatters into the output field
    var ys = List[Scalar[W]](length=max(n, 1) if run.scatter else 1, fill=Scalar[W](0))
    var y = Int(ys.unsafe_ptr()) if run.scatter else run.y
    var sgs = List[Scalar[W]](length=max(lines, 1) if run.sg == 0 else 1, fill=Scalar[W](0))
    var sg = run.sg if run.sg != 0 else Int(sgs.unsafe_ptr())
    if run.gather_a:
        _host_stage[W, LSE_ST_GATHER_A, OP, WEIGHTED](n, run.a, d, x, d, d, d, d, di, d, di, di, d, d, w, 8)
    comptime if WEIGHTED:
        if run.gather_b:
            _host_stage[W, LSE_ST_GATHER_B, OP, WEIGHTED](n, d, run.b, x, b, d, d, d, di, d, di, di, d, d, w, 8)
    if lines < LSE_SLOT_ROUTE_LINES:
        var slots = max(lines * LSE_SLOTS, 1)
        var pm = List[Scalar[W]](length=slots, fill=Scalar[W](0))
        var pi = List[Int32](length=slots, fill=Int32(-1))
        var ps = List[Scalar[W]](length=slots, fill=Scalar[W](0))
        var pn = List[Int32](length=slots, fill=Int32(-1))
        var pw = List[Int32](length=slots, fill=Int32(0))
        var lm = List[Scalar[W]](length=max(lines, 1), fill=Scalar[W](0))
        var lt = List[Scalar[W]](length=max(lines, 1), fill=Scalar[W](0))
        var pma = Int(pm.unsafe_ptr())
        var pia = Int(pi.unsafe_ptr())
        var psa = Int(ps.unsafe_ptr())
        var pna = Int(pn.unsafe_ptr())
        var pwa = Int(pw.unsafe_ptr())
        var lma = Int(lm.unsafe_ptr())
        var lta = Int(lt.unsafe_ptr())
        var slot_cost = 20 * (line_len // LSE_SLOTS + 1)
        _host_stage[W, LSE_ST_SLOT_MAX, OP, WEIGHTED](lines * LSE_SLOTS, d, d, x, b, y, sg, pma, pia, psa, pna, pwa,
                                                   lma, lta, w, slot_cost)
        _host_stage[W, LSE_ST_LINE_MAX, OP, WEIGHTED](lines, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w, 64)
        _host_stage[W, LSE_ST_SLOT_SUM, OP, WEIGHTED](lines * LSE_SLOTS, d, d, x, b, y, sg, pma, pia, psa, pna, pwa,
                                                   lma, lta, w, slot_cost)
        _host_stage[W, LSE_ST_LINE_FINISH, OP, WEIGHTED](lines, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w,
                                                      64)
        comptime if OP != LSE_OP_LOGSUMEXP:
            _host_stage[W, LSE_ST_ELEM, OP, WEIGHTED](n, d, d, x, b, y, sg, pma, pia, psa, pna, pwa, lma, lta, w, 8)
        # read in place by the stages above
        _ = len(pm)
        _ = len(pi)
        _ = len(ps)
        _ = len(pn)
        _ = len(pw)
        _ = len(lm)
        _ = len(lt)
    else:
        _host_stage[W, LSE_ST_LINE, OP, WEIGHTED](lines, d, d, x, b, y, sg, d, di, d, di, di, d, d, w, 40 * max(line_len, 1))
    if run.scatter:
        _host_stage[W, LSE_ST_SCATTER, OP, WEIGHTED](n, d, d, y, d, run.y, d, d, di, d, di, di, d, d, w, 8)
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


def lse_kernel[W: DType, STAGE: Int, OP: Int, WEIGHTED: Bool](
    a: MutPointer[Scalar[W], MutAnyOrigin], bsrc: MutPointer[Scalar[W], MutAnyOrigin], x: MutPointer[Scalar[W], MutAnyOrigin],
    b: MutPointer[Scalar[W], MutAnyOrigin], y: MutPointer[Scalar[W], MutAnyOrigin], sg: MutPointer[Scalar[W], MutAnyOrigin],
    pm: MutPointer[Scalar[W], MutAnyOrigin], pi: LseI, ps: MutPointer[Scalar[W], MutAnyOrigin], pn: LseI, pw: LseI,
    lm: MutPointer[Scalar[W], MutAnyOrigin], lt: MutPointer[Scalar[W], MutAnyOrigin], w: LseW, count: Int64,
):
    """One thread per item of stage STAGE (`lse_item`, the host's function)."""
    var t = _gid()
    if t >= Int(count):
        return
    lse_item[W, STAGE, OP, WEIGHTED](t, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)


def _launch[W: DType, STAGE: Int, OP: Int, WEIGHTED: Bool](
    ctx: DeviceContext, count: Int,
    a: MutPointer[Scalar[W], MutAnyOrigin], bsrc: MutPointer[Scalar[W], MutAnyOrigin], x: MutPointer[Scalar[W], MutAnyOrigin],
    b: MutPointer[Scalar[W], MutAnyOrigin], y: MutPointer[Scalar[W], MutAnyOrigin], sg: MutPointer[Scalar[W], MutAnyOrigin],
    pm: MutPointer[Scalar[W], MutAnyOrigin], pi: LseI, ps: MutPointer[Scalar[W], MutAnyOrigin], pn: LseI, pw: LseI,
    lm: MutPointer[Scalar[W], MutAnyOrigin], lt: MutPointer[Scalar[W], MutAnyOrigin], w: LseW,
) raises:
    if count <= 0:
        return
    ctx.enqueue_function[lse_kernel[W, STAGE, OP, WEIGHTED]](
        a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w, Int64(count),
        grid_dim=ceildiv(count, LSE_TPB), block_dim=LSE_TPB,
    )


def lse_run_device[W: DType, OP: Int, WEIGHTED: Bool](mut run: LseRun) raises:
    """The call on this library's GPU: one upload of a (and b), the gathers, the route's launches and the scatter on
    the device, one download of the output (and the signs), one synchronize. An array that lies on the device is read there
    (never written: a gather writes its own buffer) and the outputs of a call with one are handed over there."""
    var lines = run.word(LSE_W_LINES)
    var n = run.word(LSE_W_N)
    var ctx = process_ctx[LSE_CTX_SLOT]()
    var dw = ctx.enqueue_create_buffer[DType.int64](LSE_W_LEN_WORDS)
    ctx.enqueue_copy(dst_buf=dw, src_ptr=LseW(unsafe_from_address=Int(run.words.unsafe_ptr())))
    var da = words_up[W](ctx, run.a, run.a_count, run.lent, 0)
    var db = words_up[W](ctx, run.b, run.b_count if WEIGHTED else 0, run.lent, 1)
    var dx = ctx.enqueue_create_buffer[W](max(n, 1) if run.gather_a else 1)
    var dbp = ctx.enqueue_create_buffer[W](max(n, 1) if run.gather_b else 1)
    var out_count = lines if OP == LSE_OP_LOGSUMEXP else n
    var dy = ctx.enqueue_create_buffer[W](max(out_count, 1))
    var dyp = ctx.enqueue_create_buffer[W](max(n, 1) if run.scatter else 1)
    var dsg = ctx.enqueue_create_buffer[W](max(lines, 1) if OP == LSE_OP_LOGSUMEXP else 1)
    var slot_route = lines < LSE_SLOT_ROUTE_LINES
    var slots = max(lines * LSE_SLOTS, 1) if slot_route else 1
    var dpm = ctx.enqueue_create_buffer[W](slots)
    var dpi = ctx.enqueue_create_buffer[DType.int32](slots)
    var dps = ctx.enqueue_create_buffer[W](slots)
    var dpn = ctx.enqueue_create_buffer[DType.int32](slots)
    var dpw = ctx.enqueue_create_buffer[DType.int32](slots)
    var dlm = ctx.enqueue_create_buffer[W](max(lines, 1) if slot_route else 1)
    var dlt = ctx.enqueue_create_buffer[W](max(lines, 1) if slot_route else 1)
    if slot_route:
        dpn.enqueue_fill(Int32(-1))
        dpw.enqueue_fill(Int32(0))
    # every pointer as an any-origin word (x/fp_dev.mojo's form): x is a's buffer and b is x's when nothing is gathered,
    # and one buffer under two typed origins in one launch is refused as a mutable alias
    var a: MutPointer[Scalar[W], MutAnyOrigin] = da.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var bsrc: MutPointer[Scalar[W], MutAnyOrigin] = db.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var x: MutPointer[Scalar[W], MutAnyOrigin] = a
    if run.gather_a:
        x = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var b: MutPointer[Scalar[W], MutAnyOrigin] = x
    comptime if WEIGHTED:
        b = bsrc
    if run.gather_b:
        b = dbp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y_out: MutPointer[Scalar[W], MutAnyOrigin] = dy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y: MutPointer[Scalar[W], MutAnyOrigin] = y_out
    if run.scatter:
        y = dyp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sg: MutPointer[Scalar[W], MutAnyOrigin] = dsg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pm: MutPointer[Scalar[W], MutAnyOrigin] = dpm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pi: LseI = dpi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ps: MutPointer[Scalar[W], MutAnyOrigin] = dps.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pn: LseI = dpn.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pw: LseI = dpw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lm: MutPointer[Scalar[W], MutAnyOrigin] = dlm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lt: MutPointer[Scalar[W], MutAnyOrigin] = dlt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var w: LseW = dw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if run.gather_a:
        _launch[W, LSE_ST_GATHER_A, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    comptime if WEIGHTED:
        if run.gather_b:
            _launch[W, LSE_ST_GATHER_B, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    if slot_route:
        _launch[W, LSE_ST_SLOT_MAX, OP, WEIGHTED](ctx, lines * LSE_SLOTS, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm,
                                               lt, w)
        _launch[W, LSE_ST_LINE_MAX, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
        _launch[W, LSE_ST_SLOT_SUM, OP, WEIGHTED](ctx, lines * LSE_SLOTS, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm,
                                               lt, w)
        _launch[W, LSE_ST_LINE_FINISH, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
        comptime if OP != LSE_OP_LOGSUMEXP:
            _launch[W, LSE_ST_ELEM, OP, WEIGHTED](ctx, n, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    else:
        _launch[W, LSE_ST_LINE, OP, WEIGHTED](ctx, lines, a, bsrc, x, b, y, sg, pm, pi, ps, pn, pw, lm, lt, w)
    if run.scatter:
        # x of the scatter is the planned output, y the output in x's layout
        _launch[W, LSE_ST_SCATTER, OP, WEIGHTED](ctx, n, a, bsrc, y, b, y_out, sg, pm, pi, ps, pn, pw, lm, lt,
                                              w)
    if out_count > 0:
        land_words[W](ctx, dy, run.y, out_count, run.out_word)
    comptime if OP == LSE_OP_LOGSUMEXP:
        if run.sg != 0 and lines > 0:
            land_words[W](ctx, dsg, run.sg, lines, run.out_word)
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
