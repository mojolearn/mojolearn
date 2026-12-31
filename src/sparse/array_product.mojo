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

ON THE DEVICE the numbers of the matrix, the block and the answer stay where a session has them. The places (indices, offsets) are the
caller's host arrays, uploaded once a call. Once per call. State: none."""
from max.gpu.host import DeviceBuffer
from core.device_lent import answer_land, answer_words, lent_words
from core.host_column import host_items
from core.launch_words import launch_tid as _gid
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.step_run import StepInts
from core.structured_context import STRUCTURED_CTX_SLOT
from core.transfer import transfer_upload_list
from checks.numerics import ftz, identical_mul_add
from formats.sparse_make_run import Made, SP_BSR, SP_CSC, SP_CSR, SP_DIA
from operators.product import PRODUCT_BLOCK, product_device, product_host
from operators.steps import (
    IN_ANSWER, IN_SOURCE, OF_ITSELF, OpLeaf, OpPlace, OperatorPlan, ST_MATRIX, banded_step, blocked_step,
)
from sparse.array_body import (
    AR_DOT_BANDED, AR_DOT_BANDED_TURNED, AR_DOT_BLOCKED, AR_DOT_LINES, AR_DOT_PULL, AR_WHOLE,
)
from sparse.array_run import ArrayMaker, LineOrder, cell_places, cells, given, line_order, lines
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
    var numbers = 1
    for j in range(len(a.data_shape)):  # small-loop(the array's axes: at most 3)
        numbers *= a.data_shape[j]
    var offsets = List[Int32]()  # what a leaf reads by address: named again after the run
    var by_line = LineOrder(List[Int32](), List[Int32](), List[Int32]())
    var numbers_by_line = List[Float32]()
    var there = List[DeviceBuffer[DType.float32]]()
    if a.format == (SP_CSC if turned else SP_CSR):
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(m, numbers, Int(a.indptr.unsafe_ptr()), Int(a.indices.unsafe_ptr()), data, numbers,
                                                      data_there))
        plan.put(ST_MATRIX, 1, m, src, dst, leaf=leaf, work=1 + numbers // m)
    elif a.format == SP_DIA:
        var width = a.data_shape[1]
        offsets = a.offsets.copy()
        offsets.append(Int32(width))  # (a leaf has one word more than it has lines)
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(len(a.offsets), 0, Int(offsets.unsafe_ptr()), 0, data, numbers, data_there))
        banded_step(plan, leaf, turned, a.rows, a.cols, width, 1, src, dst)
    elif a.format == SP_BSR and not turned:
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(len(a.indptr) - 1, len(a.indices), Int(a.indptr.unsafe_ptr()),
                                                      Int(a.indices.unsafe_ptr()), data, numbers, data_there))
        blocked_step(plan, leaf, m, a.data_shape[1], a.data_shape[2], 1, src, dst)
    else:
        by_line = line_order(a, turned)
        var values = 0
        var lent = data_there and numbers > 0
        comptime if DEVICE:
            if lent:
                values = _gathered(there, data, by_line.order)
        if not lent:
            numbers_by_line = List[Float32](length=max(numbers, 1), fill=Float32(0.0))
            var from_ = ufp(data) if numbers > 0 else ufp(Int(numbers_by_line.unsafe_ptr()))

            def one(t: Int) {mut numbers_by_line, imm from_, imm by_line}:
                numbers_by_line[t] = from_.unsafe_load(Int(by_line.order[t]))

            host_items(one, numbers, 2 * numbers)
            values = Int(numbers_by_line.unsafe_ptr())
        var leaf = plan.add_leaf(0, OF_ITSELF, OpLeaf(m, numbers, Int(by_line.pointers.unsafe_ptr()), Int(by_line.across.unsafe_ptr()),
                                                      values, numbers, lent))
        plan.put(ST_MATRIX, 1, m, src, dst, leaf=leaf, work=1 + numbers // m)
    comptime if DEVICE:
        product_device(plan^, x, x_there, k, y, y_there)  # (it waits: what the leaves name may go)
    else:
        product_host(plan^, ufp(x), k, ufp(y))
    _ = len(offsets)
    _ = len(by_line.pointers)
    _ = len(numbers_by_line)
    _ = len(there)
    _ = len(a.data_shape)


def _gathered(mut there: List[DeviceBuffer[DType.float32]], data: Int, order: List[Int32]) raises -> Int:
    """The numbers at device address `data` in the order given: the device address of words `there` owns. Enqueued; the upload of the
    order is waited for."""
    comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "a lent array is read on the session's queue"
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var n = len(order)
    var places = transfer_upload_list[DType.int32](ctx, order, n, n)
    var made = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[array_gather_kernel](ufp(Int(made.unsafe_ptr())), ufp(data), places.unsafe_ptr(), Int64(n),
                                              grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB)
    ctx.synchronize()
    _ = places^  # read by the launch the wait ended
    var address = Int(made.unsafe_ptr())
    there.append(made^)
    return address


def pull_f32[DEVICE: Bool](a: Made, x: Int, x_there: Bool, g: Int, g_there: Bool, k: Int, y: Int, y_there: Bool, turned: Bool) raises:
    """The gradient of the sum of G * (A X) (`turned`: G * (A' X)) in every number `a` stores, at address `y`."""
    var row = List[Int32]()
    var col = List[Int32]()
    cell_places(a, row, col)
    var total = len(row)
    if total == 0:
        return
    comptime if DEVICE:
        comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "a lent array is read on the session's queue"
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
        var x_words = lent_words[DType.float32](ctx, x, (a.rows if turned else a.cols) * k, x_there)
        var g_words = lent_words[DType.float32](ctx, g, (a.cols if turned else a.rows) * k, g_there)
        var rows_there = transfer_upload_list[DType.int32](ctx, row, total, total)
        var cols_there = transfer_upload_list[DType.int32](ctx, col, total, total)
        var answer = answer_words[DType.float32](ctx, y, total, y_there)
        # (of A' X the number at (r, c) meets G's row c and X's row r: the two blocks change places)
        var over = ufp(Int(g_words.unsafe_ptr()) if turned else Int(x_words.unsafe_ptr()))
        var by = ufp(Int(x_words.unsafe_ptr()) if turned else Int(g_words.unsafe_ptr()))
        ctx.enqueue_function[array_pull_kernel](
            ufp(Int(answer.unsafe_ptr())), over, by, rows_there.unsafe_ptr(), cols_there.unsafe_ptr(), Int64(k), Int64(total), grid_dim=(total + _TPB - 1) // _TPB, block_dim=_TPB)
        answer_land(ctx, answer, y, total, y_there, MEMBER_F32)
        ctx.synchronize()
        _ = x_words^  # read by the launch the wait ended
        _ = g_words^
        _ = rows_there^
        _ = cols_there^
        _ = answer^
    else:
        var d = ufp(y)
        var over = ufp(g if turned else x)
        var by = ufp(x if turned else g)
        var rp = _I32P(unsafe_from_address=Int(row.unsafe_ptr()))
        var cp = _I32P(unsafe_from_address=Int(col.unsafe_ptr()))

        def one(t: Int) {imm d, imm over, imm by, imm rp, imm cp, imm k}:
            d.unsafe_store(t, _pulled(over, by, rp, cp, k, t))

        host_items(one, total, 2 * total * k)
    _ = len(row)  # read through their addresses above
    _ = len(col)


def product_words(a: Made, x: List[UInt64], k: Int, turned: Bool, real: Bool) raises -> List[UInt64]:
    """y = A X, or A' X, over 64-bit words (float64's, or integers), X and y by rows with k columns."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var at = len(words)
    words.extend(Span(x))
    var m = a.cols if turned else a.rows
    var total = m * k
    var r = ArrayMaker(ints^, words^, 4 * p.numbers, p.numbers + total, real)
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
    return r.run.words(into, total)


def _dot[STEP: Int](mut m: ArrayMaker, count: Int, work: Int, q: StepInts) raises:
    if m.real:
        m.run.run[STEP](count, work, q)
    else:
        m.run.run[STEP + AR_WHOLE](count, work, q)


def pull_words(a: Made, x: List[UInt64], g: List[UInt64], k: Int, turned: Bool) raises -> List[UInt64]:
    """`pull_f32` over float64 words."""
    var ints = List[Int32]()
    var words = List[UInt64]()
    var p = given(a, ints, words)
    var x_at = len(words)
    words.extend(Span(x))
    var g_at = len(words)
    words.extend(Span(g))
    var m = ArrayMaker(ints^, words^, 4 * p.numbers, p.numbers, True)
    var e = cells(m, p)
    var into = m.take_words(e.count)
    # (of A' X: the number at (r, c) meets G's row c and X's row r, so the two blocks change places)
    m.run.run[AR_DOT_PULL](e.count, 2 * e.count * k,
                           StepInts(e.row, e.col, g_at if turned else x_at, x_at if turned else g_at, k, into))
    return m.run.words(into, e.count)
