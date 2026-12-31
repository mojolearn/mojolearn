# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX TIMES A DENSE BLOCK, IN THE MATRIX' OWN FORMAT (lane w1238, 2026-12-31), and the gradient of it in the numbers
the matrix stores.

float32 (matrix and block): one plan of the linear operators' runner (operators/product.mojo), so a matrix type, aslinearoperator of
it and a solver's product are one body with one set of words.
  csr A X, csc A' X     the rows as they stand (spectral/spmv_order.mojo)
  dia A X, A' X         the table of diagonals (operators/cells.mojo `operator_formed`): no index is read but the offsets
  bsr A X               the blocks
  csr A' X, csc A X, coo, bsr A' X   the numbers put by line first (`line_order`: a stable sort of their places), none added
float64 and integers: the steps AR_DOT_* over 64-bit words, by the same choice of format; those of the last row go through the
canonical lines.

ON THE DEVICE the numbers of the matrix, its places, the block and the answer stay where a session has them; an array the caller
has on the host is uploaded once a call. The places a plan makes (`line_order`, the cells of `pull_f32`) are made and read there: none
comes home (audit w1238a: they were brought back and sent again). All of it runs on the session's one queue (core/session_context.mojo),
which the arena of formats/sparse_make_run.mojo runs on too. Once per call. State: none."""
from max.gpu.host import DeviceBuffer
from core.device_lent import answer_land, answer_words, lent_words
from core.host_column import host_items
from core.launch_words import launch_tid as _gid
from core.member_dtypes import MEMBER_F32
from core.session_context import sequence_ctx
from core.step_run import StepInts
from checks.numerics import ftz, identical_mul_add
from formats.sparse_lent import Numbers
from formats.sparse_make_run import Made, Place, SP_BSR, SP_CSC, SP_CSR, SP_DIA, given, lent_room
from operators.product import PRODUCT_BLOCK, product_device, product_host
from operators.steps import (
    IN_ANSWER, IN_SOURCE, OF_ITSELF, OpLeaf, OpPlace, OperatorPlan, ST_MATRIX, banded_step, blocked_step,
)
from sparse.array_body import (
    AR_DOT_BANDED, AR_DOT_BANDED_TURNED, AR_DOT_BLOCKED, AR_DOT_LINES, AR_DOT_PULL, AR_WHOLE,
)
from sparse.array_run import ArrayMaker, LineOrder, cells, line_order, lines, numbers_of, opened, places_address
from usermodel.arith import UF32P, ufp

comptime _TPB = 256
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


def array_gather_kernel(d: UF32P, s: UF32P, order: _I32P, total: Int64):
    """d[t] = s[order[t]]."""
    var t = _gid()
    if t < Int(total):
        d.unsafe_store(t, s.unsafe_load(Int(order.unsafe_load(t))))


@always_inline
def _pulled(x: UF32P, g: UF32P, row: _I32P, col: _I32P, k: Int, t: Int) -> Float32:
    """The sum over the k vectors of X[col, v] G[row, v] of stored number t; 0 for a cell outside the matrix."""
    var acc = Float32(0.0)
    var c = Int(col.unsafe_load(t))
    if c >= 0:
        var r = Int(row.unsafe_load(t))
        for v in range(k):
            acc = ftz(identical_mul_add(ftz(x.unsafe_load(c * k + v)), ftz(g.unsafe_load(r * k + v)), acc))
    return acc


def array_pull_kernel(d: UF32P, x: UF32P, g: UF32P, row: _I32P, col: _I32P, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        d.unsafe_store(t, _pulled(x, g, row, col, Int(k), t))


def product_f32[DEVICE: Bool](a: Made, data: Int, data_there: Bool, turned: Bool, x: Int, x_there: Bool, k: Int, y: Int,
                              y_there: Bool) raises:
    """y = A X, or A' X (module note). `a` gives the places; `data`, `x` and `y` are float32 words at addresses (`.._there`: of the
    device), X and Y by rows with k >= 1 columns. The matrix has at least one row and one column."""
    var m = a.cols if turned else a.rows
    var n = a.rows if turned else a.cols
    var plan = OperatorPlan(m, n, min(k, PRODUCT_BLOCK))
    var src = OpPlace(IN_SOURCE, 0, n)
    var dst = OpPlace(IN_ANSWER, 0, m)
    var numbers = a.numbers()
    var offsets = List[Int32]()  # what a leaf reads by address: named again after the run
    var numbers_by_line = List[Float32]()
    var by_line = List[LineOrder]()
    var there = List[DeviceBuffer[DType.float32]]()
    var places = List[DeviceBuffer[DType.int32]]()
    if a.format == (SP_CSC if turned else SP_CSR) or (a.format == SP_BSR and not turned):
        # (one array of places on the device and the other the host's: the leaf reads both there)
        var first = a.there.indptr if a.there.indptr != 0 else Int(a.indptr.unsafe_ptr())
        var second = a.there.indices if a.there.indices != 0 else Int(a.indices.unsafe_ptr())
        var entries = numbers
        var rows = m
        if a.format == SP_BSR:
            entries = a.data_shape[0]
            rows = m // a.data_shape[1]
        comptime if DEVICE:
            if a.there.places():
                var ctx = sequence_ctx()
                places.append(lent_words[DType.int32](ctx, first, rows + 1, a.there.indptr != 0))
                places.append(lent_words[DType.int32](ctx, second, entries, a.there.indices != 0))
                first = Int(places[0].unsafe_ptr())
                second = Int(places[1].unsafe_ptr())
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(rows, entries, first, second, data, numbers, data_there, a.there.places()))
        if a.format == SP_BSR:
            blocked_step(plan, leaf, m, a.data_shape[1], a.data_shape[2], 1, src, dst)
        else:
            plan.put(ST_MATRIX, 1, m, src, dst, leaf=leaf, work=1 + numbers // m)
    elif a.format == SP_DIA:
        var width = a.data_shape[1]
        offsets = a.offsets.copy()
        offsets.append(Int32(width))  # (a leaf has one word more than it has lines)
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(len(a.offsets), 0, Int(offsets.unsafe_ptr()), 0, data, numbers, data_there))
        banded_step(plan, leaf, turned, a.rows, a.cols, width, 1, src, dst)
    else:
        by_line.append(line_order(a, turned))
        var pointers = by_line[0].address(by_line[0].pointers)
        var across = by_line[0].address(by_line[0].across)
        var order = by_line[0].address(by_line[0].order)
        var values = 0
        comptime if DEVICE:
            values = _gathered(there, data, data_there, order, numbers)
        else:
            numbers_by_line = List[Float32](length=max(numbers, 1), fill=Float32(0.0))
            var from_ = ufp(data) if numbers > 0 else ufp(Int(numbers_by_line.unsafe_ptr()))
            var at = _I32P(unsafe_from_address=order)

            def one(t: Int) {mut numbers_by_line, imm from_, imm at}:
                numbers_by_line[t] = from_.unsafe_load(Int(at.unsafe_load(t)))

            host_items(one, numbers, 2 * numbers)
            values = Int(numbers_by_line.unsafe_ptr())
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(m, numbers, pointers, across, values, numbers, DEVICE, DEVICE))
        plan.put(ST_MATRIX, 1, m, src, dst, leaf=leaf, work=1 + numbers // m)
    comptime if DEVICE:
        product_device(sequence_ctx(), plan^, x, x_there, k, y, y_there)  # (it waits: what the leaves name may go)
    else:
        product_host(plan^, ufp(x), k, ufp(y))
    _ = len(offsets)
    _ = len(by_line)
    _ = len(numbers_by_line)
    _ = len(there)
    _ = len(places)
    _ = len(a.indptr)
    _ = len(a.indices)


def _gathered(mut there: List[DeviceBuffer[DType.float32]], data: Int, data_there: Bool, order: Int, count: Int) raises -> Int:
    """The numbers at `data` in the order that stands at device address `order`: the device address of words `there` owns, enqueued.
    Host numbers are uploaded first, into words `there` owns too."""
    var ctx = sequence_ctx()
    there.append(lent_words[DType.float32](ctx, data, count, data_there and count > 0))
    there.append(ctx.enqueue_create_buffer[DType.float32](max(count, 1)))
    var made = Int(there[1].unsafe_ptr())
    if count > 0:
        ctx.enqueue_function[array_gather_kernel](ufp(made), ufp(Int(there[0].unsafe_ptr())), _I32P(unsafe_from_address=order),
                                                  Int64(count), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
    return made


def pull_f32[DEVICE: Bool](a: Made, x: Int, x_there: Bool, g: Int, g_there: Bool, k: Int, y: Int, y_there: Bool, turned: Bool) raises:
    """The gradient of the sum of G * (A X) (`turned`: G * (A' X)) in every number `a` stores, at address `y`."""
    var total = a.numbers()
    if total == 0:
        return
    var p = Place(0, 0, 0)
    var arena = opened(a, True, p, False)
    var e = cells(arena, p)
    var row = _I32P(unsafe_from_address=places_address(arena, e.row))
    var col = _I32P(unsafe_from_address=places_address(arena, e.col))
    comptime if DEVICE:
        var ctx = sequence_ctx()
        var x_words = lent_words[DType.float32](ctx, x, (a.rows if turned else a.cols) * k, x_there)
        var g_words = lent_words[DType.float32](ctx, g, (a.cols if turned else a.rows) * k, g_there)
        var answer = answer_words[DType.float32](ctx, y, total, y_there)
        # (of A' X the number at (r, c) meets G's row c and X's row r: the two blocks change places)
        var over = ufp(Int(g_words.unsafe_ptr()) if turned else Int(x_words.unsafe_ptr()))
        var by = ufp(Int(x_words.unsafe_ptr()) if turned else Int(g_words.unsafe_ptr()))
        ctx.enqueue_function[array_pull_kernel](
            ufp(Int(answer.unsafe_ptr())), over, by, row, col, Int64(k), Int64(total), grid_dim=(total + _TPB - 1) // _TPB, block_dim=_TPB)
        answer_land(ctx, answer, y, total, y_there, MEMBER_F32)
        ctx.synchronize()
        _ = x_words^  # read by the launch the wait ended
        _ = g_words^
        _ = answer^
    else:
        var d = ufp(y)
        var over = ufp(g if turned else x)
        var by = ufp(x if turned else g)

        def one(t: Int) {imm d, imm over, imm by, imm row, imm col, imm k}:
            d.unsafe_store(t, _pulled(over, by, row, col, k, t))

        host_items(one, total, 2 * total * k)
    _ = arena^  # its places are read through their addresses above


def product_words(a: Made, x: Numbers, k: Int, turned: Bool, real: Bool, dtype: Int) raises -> Numbers:
    """y = A X, or A' X, over 64-bit words (float64's, or integers), X and y by rows with k columns, y in `dtype`."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var sent = len(words)
    words.extend(Span(x.words))
    var m = a.cols if turned else a.rows
    var total = m * k
    var more = lent_room(a) + (x.count if x.there != 0 else 0)
    var r = ArrayMaker(ints^, words^, 4 * p.numbers + more, p.numbers + total + more, real)
    r.lent(a, p)
    var at = r.numbers(x, sent)
    var into = r.take_words(total)
    var each = p.numbers // max(m, 1) + 1
    if a.format == SP_DIA:
        var q = StepInts(p.offsets, p.height, p.value, at, k, into, p.width, a.rows if turned else min(p.width, a.cols))
        if turned:
            _dot[AR_DOT_BANDED_TURNED](r, total, 2 * total * (p.height + 1), q)
        else:
            _dot[AR_DOT_BANDED](r, total, 2 * total * (p.height + 1), q)
    elif a.format == SP_BSR and not turned:
        _dot[AR_DOT_BLOCKED](r, total, 2 * total * each, StepInts(p.pointers, p.minor, p.value, at, k, into, p.height, p.width))
    elif a.format == (SP_CSC if turned else SP_CSR):
        _dot[AR_DOT_LINES](r, total, 2 * total * each, StepInts(p.pointers, p.minor, p.value, at, k, into))
    else:
        var l = lines(r, p, turned)
        _dot[AR_DOT_LINES](r, total, 2 * total * each, StepInts(l.pointers, l.across(), l.e.value, at, k, into))
    return numbers_of(r, into, total, dtype)


def _dot[STEP: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts) raises:
    if m.real:
        m.run.run[STEP](count, work, q)
    else:
        m.run.run[STEP + AR_WHOLE](count, work, q)


def pull_words(a: Made, x: Numbers, g: Numbers, k: Int, turned: Bool, dtype: Int) raises -> Numbers:
    """`pull_f32` over float64 words, in `dtype`."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var x_sent = len(words)
    words.extend(Span(x.words))
    var g_sent = len(words)
    words.extend(Span(g.words))
    var more = lent_room(a) + (x.count if x.there != 0 else 0) + (g.count if g.there != 0 else 0)
    var m = ArrayMaker(ints^, words^, 4 * p.numbers + more, p.numbers + more, True)
    m.lent(a, p, False)
    var x_at = m.numbers(x, x_sent)
    var g_at = m.numbers(g, g_sent)
    var e = cells(m, p)
    var into = m.take_words(e.count)
    # (of A' X: the number at (r, c) meets G's row c and X's row r, so the two blocks change places)
    m.run.run[AR_DOT_PULL](e.count, 2 * e.count * k,
                           StepInts(e.row, e.col, g_at if turned else x_at, x_at if turned else g_at, k, into))
    return numbers_of(m, into, e.count, dtype)
