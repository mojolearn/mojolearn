# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF sparse.linalg's LINEAR OPERATORS (lane w1188, 2026-12-30): the table "mojolearn.sparse.operator.v1", one
`NativeDescriptorCall` per column (`operator_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU;
operators/function_rows_operators.mojo names the instance of the column). core/schema/functions/sparse_linalg_operator.json
describes the public functions over the operations below, and the object LinearOperator that holds what they answer.

THE OPERATIONS: 0 linear_operator, 1 operator_from_matrix, 2 operator_identity, 3 operator_diagonal, 4 operator_block_diagonal,
5 operator_kronecker, 6 operator_sum, 7 operator_difference, 8 operator_product, 9 operator_scaled, 10 operator_power, 11
operator_adjoint, 12 operator_apply, 13 operator_args_gradient. The first twelve make an operator's words on the host
(operators/words.mojo): no launch, no arithmetic but the sign of a difference. operator_apply is the product on the column, of
one vector or of a block, by the runner every solver has (operators/device.mojo, operators/host_run.mojo), and
operator_args_gradient the same runner's over the steps of operators/pull.mojo.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (OP_FN_ADDRESSES): 0 the matrix, the operator or the diagonal, 1 the other operator, 2 x, 3 args' numbers (float32;
    0: none), 4 the shape's numbers (float64), 5 y
  ints (OP_FN_INTS): 0 the dtype word of address 0, 1 its first extent (an operator's count of words), 2 its second, 3 its rank,
    4 the other operator's dtype, 5 its count, 6 x's dtype, 7 its rank, 8 .. 15 its extents, 16 how many numbers args has, 17
    how many the shape has, 18 matvec's state, 19 rmatvec given, 20 its state, 21 n, 22 p, 23 the adjoint's product is asked, 24 args'
    dtype, 25 y's dtype, 26 its rank, 27 .. 34 its extents
  floats (OP_FN_FLOATS): 0 alpha
THE RESULT: a RESULT this entry mints: `operator` (uint32 words) and `shape` (int64, 2); operator_apply's `y`.

ON THE DEVICE. operator_apply reads x where a session has it and leaves y there. An operator's words are a host array, as a
program's plan is: they are uploaded once a call.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from max.gpu.host import DeviceBuffer
from autograd.program_literals import ProgramLiterals
from core.device_lent import LentAnswers, answer_land, answer_words, lent_words, on_device_array
from core.device_write import on_device
from core.fn_entry_kit import (
    FN_F32, FN_I64, FN_U32, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent, fn_shape_text,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_F32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_admit_csr32, sparse_desc_read
from core.sparse_coo_csr_impl import sparse_dense_fill, sparse_dense_row_counts
from core.structured_context import STRUCTURED_CTX_SLOT
from operators.cells import operator_move
from operators.device import OperatorDevice, operator_move_kernel
from operators.host_run import OperatorHost
from operators.pull import operator_pull_plan
from operators.steps import OperatorPlan, ST_TURN
from operators.words import (
    OW_ADJOINT, OW_FORWARD, OperatorView, operator_admit, operator_args_count, operator_blocks, operator_diagonal,
    operator_identity, operator_kronecker, operator_matrix, operator_power, operator_product, operator_program, operator_scaled,
    operator_sum, operator_turned, operator_with_args,
)
from optimize.fn_shared import opt_objective_plan, opt_objective_record
from usermodel.arith import UF32P, ufp
from usermodel.lower import um_pull_record

comptime OP_FN_ABI = "mojolearn.sparse.operator.v1"
comptime OP_FN_OPERATION_COUNT = 14
comptime OP_FN_OPERATIONS = "0 linear_operator -;1 operator_from_matrix -;2 operator_identity -;3 operator_diagonal -;4 operator_block_diagonal -;5 operator_kronecker -;6 operator_sum -;7 operator_difference -;8 operator_product -;9 operator_scaled -;10 operator_power -;11 operator_adjoint -;12 operator_apply -;13 operator_args_gradient -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime OP_FN_ADDRESSES = 6
comptime OP_FN_INTS = 35
comptime OP_FN_FLOATS = 1

comptime OPF_NEW = 0
comptime OPF_MATRIX = 1
comptime OPF_IDENTITY = 2
comptime OPF_DIAGONAL = 3
comptime OPF_BLOCKS = 4
comptime OPF_KRON = 5
comptime OPF_SUM = 6
comptime OPF_DIFFERENCE = 7
comptime OPF_PRODUCT = 8
comptime OPF_SCALED = 9
comptime OPF_POWER = 10
comptime OPF_ADJOINT = 11
comptime OPF_APPLY = 12
comptime OPF_ARGS_GRADIENT = 13

comptime _A_FIRST = 0
comptime _A_OTHER = 1
comptime _A_X = 2
comptime _A_ARGS = 3
comptime _A_SHAPE = 4
comptime _A_Y = 5
comptime _Q_DTYPE = 0
comptime _Q_ROWS = 1
comptime _Q_COLS = 2
comptime _Q_OTHER = 5
comptime _Q_X_DTYPE = 6
comptime _Q_X_RANK = 7
comptime _Q_ARGS = 16
comptime _Q_SHAPE = 17
comptime _Q_MATVEC = 18
comptime _Q_RMATVEC_GIVEN = 19
comptime _Q_RMATVEC = 20
comptime _Q_N = 21
comptime _Q_P = 22
comptime _Q_ADJOINT = 23
comptime _Q_ARGS_DTYPE = 24
comptime _Q_Y_DTYPE = 25
comptime _Q_Y_RANK = 26

comptime _MOST = 2147483647
#: the most vectors of one product of `operator_apply`: a program's words are held once a vector
comptime _BLOCK = 256
comptime _TPB = 256
comptime _WHO = "LinearOperator"


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.sparse.linalg.LinearOperator: " + text)


def _shape_given(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    """The two whole numbers of `shape`."""
    var given = fn_lent[DType.float64](a[unsafe_offset=_A_SHAPE], q[unsafe_offset=_Q_SHAPE])
    var dims = List[Int]()
    for k in range(len(given)):  # small-loop(the shape's numbers)
        var v = given[k]
        if not (v >= 1.0 and v <= Float64(_MOST - 1)) or Float64(Int(v)) != v:
            raise _refused("shape is (M, N), two whole numbers of at least 1")
        dims.append(Int(v))
    if len(dims) != 2:
        raise _refused("shape is (M, N), two whole numbers; got " + String(len(dims)))
    return dims^


def _finite_words(name: String, address: Int, count: Int) raises -> List[Float32]:
    var given = fn_lent[DType.float32](address, count)
    var words = List[Float32](capacity=count)
    for k in range(len(given)):  # admission: args' numbers, once a call
        if not (abs(given[k]) <= Float32.MAX):
            raise _refused(name + " must not contain infs or NaNs")
        words.append(given[k])
    return words^


def _new(a: FnIntPtr, q: FnIntPtr) raises -> List[UInt32]:
    """linear_operator: the programs' plans, lowered when their UserObjectives were made."""
    var dims = _shape_given(a, q)
    var where = String("mojolearn.sparse.linalg.LinearOperator")
    if q[unsafe_offset=_Q_MATVEC] == 0:
        raise Error("TypeError: " + where + ": matvec must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops "
            + "program that takes the vector and answers the product")
    var forward = opt_objective_plan(q[unsafe_offset=_Q_MATVEC], where,
        String("matvec must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
    var adjoint = List[Float32]()
    if q[unsafe_offset=_Q_RMATVEC_GIVEN] != 0:
        adjoint = opt_objective_plan(q[unsafe_offset=_Q_RMATVEC], where,
            String("rmatvec must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program, or None"))
    var args = _finite_words(String("args"), a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS])
    var pull = List[Float32]()
    if len(args) > 0:  # the gradient in args is a program of its own, made here once, so a solve's rule lowers nothing
        var record = opt_objective_record(q[unsafe_offset=_Q_MATVEC], where,
            String("matvec must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
        var wide = ProgramLiterals()
        pull = um_pull_record(record, dims[0]).lowered(List[Int](), wide)
    return operator_program(dims[0], dims[1], forward, adjoint, pull, args)


def _from_matrix(a: FnIntPtr, q: FnIntPtr) raises -> List[UInt32]:
    """The nonzeros of a dense array, or the entries of a sparse matrix (a CSC's or COO's grouped by row)."""
    var address = a[unsafe_offset=_A_FIRST]
    var dtype = q[unsafe_offset=_Q_DTYPE]
    var rows = q[unsafe_offset=_Q_ROWS]
    var cols = q[unsafe_offset=_Q_COLS]
    if dtype == FN_U32:  # an operator already: scipy's aslinearoperator answers it as it is
        _ = operator_admit(address, rows, String("aslinearoperator"), String("A"))
        var words = List[UInt32](capacity=rows)
        words.extend(fn_lent[DType.uint32](address, rows))
        return words^
    if q[unsafe_offset=3] == 1:
        raise Error("ValueError: mojolearn.sparse.linalg.aslinearoperator: A has one axis; it is a matrix, sparse or dense, or "
            + "a LinearOperator")
    if rows < 1 or cols < 1:
        raise Error("ValueError: mojolearn.sparse.linalg.aslinearoperator: A must have at least one row and one column")
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        var d = sparse_desc_read(address, rows, cols, String("aslinearoperator"))
        if d.nnz > 0 and d.data == 0:
            raise Error("ValueError: mojolearn.sparse.linalg.aslinearoperator: A needs its stored values (data is NULL, a "
                + "pattern matrix)")
        var held = sparse_admit_csr32(d, String("aslinearoperator"), True, False, False)
        var words = operator_matrix(rows, cols, held.nnz, held.block[0], held.block[1], held.block[2])
        _ = held^  # read through its addresses above
        return words^
    if cols > _MOST // rows:
        raise Error("ValueError: mojolearn.sparse.linalg.aslinearoperator: a dense A holds at most 2^31 - 1 elements; give it "
            + "as a sparse matrix")
    var offsets = List[Int32](length=rows + 1, fill=Int32(0))
    var entries = sparse_dense_row_counts(rows, cols, address, Int(offsets.unsafe_ptr()))
    var columns = List[Int32](unsafe_uninit_length=max(entries, 1))
    var values = List[Float32](unsafe_uninit_length=max(entries, 1))
    if entries > 0:
        sparse_dense_fill(rows, cols, address, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()))
    var words = operator_matrix(rows, cols, entries, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()),
                                Int(values.unsafe_ptr()))
    _ = len(offsets)  # read through their addresses above
    _ = len(columns)
    _ = len(values)
    return words^


def _operator(address: Int, count: Int, what: String) raises -> OperatorView:
    return operator_admit(address, count, String(_WHO), what)


def _made(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> List[UInt32]:
    if operation == OPF_NEW:
        return _new(a, q)
    if operation == OPF_MATRIX:
        return _from_matrix(a, q)
    if operation == OPF_IDENTITY:
        var n = q[unsafe_offset=_Q_N]
        if n < 1:
            raise _refused("n must be at least 1")
        return operator_identity(n)
    var first = a[unsafe_offset=_A_FIRST]
    var count = q[unsafe_offset=_Q_ROWS]
    if operation == OPF_DIAGONAL:
        if count < 1:
            raise _refused("the diagonal must have at least one element")
        return operator_diagonal(first, count)
    var one = _operator(first, count, String("operator"))
    if operation == OPF_SCALED:
        return operator_scaled(one, Float32(f[unsafe_offset=0]))
    if operation == OPF_POWER:
        return operator_power(one, q[unsafe_offset=_Q_P])
    if operation == OPF_ADJOINT:
        return operator_turned(one)
    var two = _operator(a[unsafe_offset=_A_OTHER], q[unsafe_offset=_Q_OTHER], String("other"))
    if operation == OPF_BLOCKS:
        return operator_blocks(one, two)
    if operation == OPF_KRON:
        return operator_kronecker(one, two)
    if operation == OPF_SUM:
        return operator_sum(one, two)
    if operation == OPF_PRODUCT:
        return operator_product(one, two)
    # A - B is A + (-1) B, as SciPy has it
    var less = operator_scaled(two, Float32(-1.0))
    var words = operator_sum(one, OperatorView(Int(less.unsafe_ptr()), len(less)))
    _ = len(less)  # read through its address above
    return words^


# ---------------------------------------------------------------- the product


def _turn_host(d: UF32P, s: UF32P, lines: Int, wide: Int):
    """d = the transpose of the lines x wide words s."""
    var total = lines * wide
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm d, imm s, imm lines, imm wide, imm total, imm chunk}:
        for i in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's elements)
            operator_move[ST_TURN](d, s, s, Float32(1.0), lines, wide, i)

    host_parallelize(part, tasks)


def _apply_host(a: OperatorView, turned: Bool, x: UF32P, k: Int, y: UF32P) raises:
    """y (m x k) = the operator times x (n x k)."""
    var plan = OperatorPlan(a, turned, min(k, _BLOCK), String(_WHO))
    var n = plan.cols
    var m = plan.rows
    var run = OperatorHost(plan^)
    if k == 1:
        run.apply(1, x, y)
        return
    var rows = List[Float32](unsafe_uninit_length=n * k)  # a row a vector
    var made = List[Float32](unsafe_uninit_length=m * k)
    var rp = ufp(Int(rows.unsafe_ptr()))
    var mp = ufp(Int(made.unsafe_ptr()))
    _turn_host(rp, x, n, k)
    var first = 0
    while first < k:  # driver-loop: over the blocks of vectors
        var count = min(_BLOCK, k - first)
        run.apply(count, rp.unsafe_offset(first * n), mp.unsafe_offset(first * m))
        first += count
    _turn_host(y, mp, k, m)
    _ = len(rows)  # read through their addresses above
    _ = len(made)


def _apply_device(a: OperatorView, turned: Bool, x: FnArray, x_there: Bool, k: Int, y: Int, y_there: Bool) raises:
    """`_apply_host` on the device: x and y are device words where the call has them there, host words else. Waits once at the
    runner's making and once at the end."""
    comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "a lent vector is read on the session's queue"
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var plan = OperatorPlan(a, turned, min(k, _BLOCK), String(_WHO))
    var n = plan.cols
    var m = plan.rows
    var given = lent_words[DType.float32](ctx, x.address, n * k, x_there)
    var answer = answer_words[DType.float32](ctx, y, m * k, y_there)
    var run = OperatorDevice(ctx, plan^)
    var xp = ufp(Int(given.unsafe_ptr()))
    var yp = ufp(Int(answer.unsafe_ptr()))
    var rooms = List[DeviceBuffer[DType.float32]]()
    if k == 1:
        run.apply(1, xp, yp)
    else:
        rooms.append(ctx.enqueue_create_buffer[DType.float32](n * k))  # a row a vector
        rooms.append(ctx.enqueue_create_buffer[DType.float32](m * k))
        var rp = ufp(Int(rooms[0].unsafe_ptr()))
        var mp = ufp(Int(rooms[1].unsafe_ptr()))
        var into = n * k
        ctx.enqueue_function[operator_move_kernel[ST_TURN]](
            rp, xp, xp, Float32(1.0), Int64(n), Int64(k), Int64(into), Int64(0), Int64(0), Int64(into),
            grid_dim=((into + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
        )
        var first = 0
        while first < k:  # driver-loop: over the blocks of vectors
            var count = min(_BLOCK, k - first)
            run.apply(count, rp.unsafe_offset(first * n), mp.unsafe_offset(first * m))
            first += count
        var back = m * k
        ctx.enqueue_function[operator_move_kernel[ST_TURN]](
            yp, mp, mp, Float32(1.0), Int64(k), Int64(m), Int64(back), Int64(0), Int64(0), Int64(back),
            grid_dim=((back + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
        )
    answer_land(ctx, answer, y, m * k, y_there, MEMBER_F32)
    ctx.synchronize()
    _ = run^  # read by the launches the wait ended
    _ = len(rooms)
    _ = given^
    _ = answer^


def _asked(a: FnIntPtr, q: FnIntPtr, mut held: List[UInt32]) raises -> OperatorView:
    """The operator of a product, with args' numbers in its programs where the call gives any (`held` keeps those words)."""
    var one = _operator(a[unsafe_offset=_A_FIRST], q[unsafe_offset=_Q_ROWS], String("operator"))
    if a[unsafe_offset=_A_ARGS] == 0:
        return one
    held = operator_with_args(one, a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS], on_device(q[unsafe_offset=_Q_ARGS_DTYPE]),
                              String(_WHO))
    return OperatorView(Int(held.unsafe_ptr()), len(held))


def _args_gradient[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """operator_args_gradient: the gradient of the sum of y * (A(args) x) in args (operators/pull.mojo)."""
    var held = List[UInt32]()
    var one = _asked(a, q, held)
    var x = fn_array(a, q, _A_X, _Q_X_RANK, _Q_X_DTYPE)
    var y = fn_array(a, q, _A_Y, _Q_Y_RANK, _Q_Y_DTYPE)
    var x_there = on_device_array(x)
    var y_there = on_device_array(y)
    var k = x.dims[1] if x.rank() == 2 else 1
    var fine = (x.rank() == 1 or x.rank() == 2) and y.rank() == x.rank() and x.dims[0] == one.cols and y.dims[0] == one.rows
    if not fine or (x.rank() == 2 and y.dims[1] != k) or k < 1:
        raise Error("ValueError: dimension mismatch: operator_args_gradient takes x of " + String(one.cols) + " numbers and y of "
            + String(one.rows) + ", or as many columns of each; x has shape " + fn_shape_text(x.dims) + " and y "
            + fn_shape_text(y.dims))
    var total = operator_args_count(one)
    if total < 1:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: no program of this operator takes args, so it has no "
            + "gradient in them")
    if k > _MOST // (one.cols + one.rows):
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: a block of " + String(k) + " vectors passes 2^31 - 1 "
            + "elements; give fewer at a time")
    var plan = operator_pull_plan(one, k, String(_WHO))
    var answers = LentAnswers(x_there and y_there)
    var made = answers.alloc(fields, 0, [total])
    var n = one.cols
    var m = one.rows
    comptime if DEVICE:
        comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "a lent vector is read on the session's queue"
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
        var x_words = lent_words[DType.float32](ctx, x.address, n * k, x_there)
        var y_words = lent_words[DType.float32](ctx, y.address, m * k, y_there)
        var pairs = ctx.enqueue_create_buffer[DType.float32]((n + m) * k)  # x's rows, a vector each, then y's
        var answer = answer_words[DType.float32](ctx, made, total, answers.there)
        var to = ufp(Int(pairs.unsafe_ptr()))
        for side in range(2):  # small-loop(x and y)
            var from_ = ufp(Int(x_words.unsafe_ptr()) if side == 0 else Int(y_words.unsafe_ptr()))
            var lines = n if side == 0 else m
            var count = lines * k
            ctx.enqueue_function[operator_move_kernel[ST_TURN]](
                to.unsafe_offset(0 if side == 0 else n * k), from_, from_, Float32(1.0), Int64(lines), Int64(k), Int64(count),
                Int64(0), Int64(0), Int64(count), grid_dim=((count + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
            )
        var run = OperatorDevice(ctx, plan^)
        run.apply(1, to, ufp(Int(answer.unsafe_ptr())))
        answer_land(ctx, answer, made, total, answers.there, MEMBER_F32)
        ctx.synchronize()
        _ = run^  # read by the launches the wait ended
        _ = pairs^
        _ = x_words^
        _ = y_words^
        _ = answer^
    else:
        var pairs = List[Float32](unsafe_uninit_length=(n + m) * k)
        var to = ufp(Int(pairs.unsafe_ptr()))
        _turn_host(to, ufp(x.address), n, k)
        _turn_host(to.unsafe_offset(n * k), ufp(y.address), m, k)
        var run = OperatorHost(plan^)
        run.apply(1, to, ufp(made))
        _ = len(pairs)  # read through its address above
    _ = len(held)
    answers.give(fields)


def _apply[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """operator_apply: y = A x or A^T x, x's form with the operator's other extent first."""
    var held = List[UInt32]()
    var one = _asked(a, q, held)
    var turned = q[unsafe_offset=_Q_ADJOINT] != 0
    var name = String("rmatvec") if turned else String("matvec")
    var lacks = one.ways & (OW_ADJOINT if turned else OW_FORWARD) == 0
    if lacks:
        raise Error("NotImplementedError: mojolearn.sparse.linalg.LinearOperator: " + name + " is not defined: "
            + ("this operator was made without an rmatvec" if turned else "it is the adjoint of an operator made without an "
               + "rmatvec") + "; give LinearOperator a saved program of the transpose's product")
    var x = fn_array(a, q, _A_X, _Q_X_RANK, _Q_X_DTYPE)
    var x_there = on_device_array(x)
    var n = one.rows if turned else one.cols
    var m = one.cols if turned else one.rows
    if (x.rank() != 1 and x.rank() != 2) or x.dims[0] != n:
        raise Error("ValueError: dimension mismatch: the operator's " + name + " takes " + String(n) + " numbers, or a matrix of "
            + "that many rows; x has shape " + fn_shape_text(x.dims))
    var k = x.dims[1] if x.rank() == 2 else 1
    var shape: List[Int] = [m]
    if x.rank() == 2:
        shape.append(k)
    if k > 0 and max(m, n) > _MOST // k:
        raise Error("ValueError: mojolearn.sparse.linalg.LinearOperator: a block of " + String(k) + " vectors passes 2^31 - 1 "
            + "elements; give fewer at a time")
    var answers = LentAnswers(x_there and k > 0)
    var y = answers.alloc(fields, 0, shape)
    if k == 0:
        return
    comptime if DEVICE:
        _apply_device(one, turned, x, x_there, k, y, answers.there)
    else:
        _apply_host(one, turned, ufp(x.address), k, ufp(y))
    _ = len(held)  # read through its address above
    answers.give(fields)


def operator_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                 context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.operator.v1" on the column DEVICE names (module note)."""
    try:
        if (na != OP_FN_ADDRESSES or np != OP_FN_INTS or nf != OP_FN_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.sparse.linalg operator entry: the request layout differs")
        if operation < 0 or operation >= OP_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg operator entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var names = List[String]()
        var dtypes = List[Int]()
        if operation == OPF_APPLY or operation == OPF_ARGS_GRADIENT:
            names = [String("y") if operation == OPF_APPLY else String("gradient")]
            dtypes = [FN_F32]
        else:
            names = [String("operator"), String("shape")]
            dtypes = [FN_U32, FN_I64]
        var fields = FnResult(names^, dtypes^)
        if operation == OPF_APPLY:
            _apply[DEVICE](a, q, fields)
        elif operation == OPF_ARGS_GRADIENT:
            _args_gradient[DEVICE](a, q, fields)
        else:
            var words = _made(operation, a, q, f)
            var made = OperatorView(Int(words.unsafe_ptr()), len(words))
            fn_lent[DType.uint32](fields.alloc(0, [len(words)]), len(words)).copy_from(Span(words))
            fields.alloc_ints(1, [2], [made.rows, made.cols])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
