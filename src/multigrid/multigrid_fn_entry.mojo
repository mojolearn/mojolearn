# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF sparse.linalg's ALGEBRAIC MULTIGRID (lane w1204, 2026-12-31): the table "mojolearn.sparse.multigrid.v1", one
`NativeDescriptorCall` per column (`multigrid_fn_v1[DEVICE]`; multigrid/function_rows_multigrid.mojo names the instance of the
column). core/schema/functions/sparse_linalg_multigrid.json describes the public functions over the operations below.

THE OPERATIONS: 0 ruge_stuben_hierarchy, 1 smoothed_aggregation_hierarchy, 2 multigrid_solve, 3 multigrid_preconditioner, 4
multigrid_levels, 5 multigrid_level, 6 multigrid_operator_complexity, 7 multigrid_grid_complexity.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (MF_ADDRESSES): 0 A, 1 the hierarchy, 2 b, 3 x0, 4 B, 5 .. 7 the column's linalg, x_decomp and pkpd tables (the route
    row's companions, for the coarsest level's pseudo-inverse)
  ints (MF_INTS): 0 A's dtype word, 1 rows, 2 columns, 3 its rank, 4 the hierarchy's count of words, 5 b's dtype, 6 its rank, 7 ..
    14 its extents, 15 x0's dtype, 16 its rank, 17 .. 24 its extents, 25 B's rank, 26 .. 33 its extents, 34 strength, 35
    interpolation, 36 P is smoothed, 37 the symmetry's word, 38 block_size, 39 presmoother, 40 postsmoother, 41 iterations, 42
    degree, 43 max_levels, 44 max_coarse, 45 random_state, 46 maxiter, 47 cycle, 48 accel, 49 level, 50 method, 51 smoother_omega
    is given, 52 the caller keeps the RESULT (operations 0, 1 and 5)
  floats (MF_FLOATS): 0 theta, 1 omega, 2 smoother_omega, 3 tol
THE RESULT: a RESULT this entry mints; of multigrid_solve with accel, the solver's own (x and info).

A HIERARCHY is the uint32 words of a linear operator (operators/words.mojo ON_CYCLE), or of the transpose of one, whose solve is
that of A^T: what the gradient of a solve asks (multigrid/rules_multigrid.mojo).
ON THE DEVICE. b and x0 are read where a session has them, and x stays there where b was. The matrices of a hierarchy made in a
session on a GPU stay there too, in one slot its RESULT owns (multigrid/hierarchy_held.mojo), and so do those a solve makes, for the call: a solve and a product read them
where they lie, and multigrid_level answers a level's arrays there; for a caller that does not keep the RESULT it brings that
level home, counted.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent, fn_shape_text,
)
from core.host_finite_scan import host_all_finite_f32
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray
from core.session_queue import on_session_queue
from core.sparse_admit import SPARSE_CSC, SPARSE_LAYOUT_BIT, SparseDesc, sparse_admit_csr32
from core.structured_context import STRUCTURED_CTX_SLOT
from multigrid.hierarchy_held import HeldSlot, hierarchy_field, hierarchy_held
from multigrid.setup import (
    MG_AGGREGATION, MG_RUGE_STUBEN, MG_SOLVED_MOST, MgAsk, MgCsr, MgHierarchy, SMOOTHER_L1_JACOBI, SMOOTHER_NONE, mg_canonical, mg_defaults,
    mg_lent, mg_turned, multigrid_setup,
)
from multigrid.solve import MgSystem, MgVector, multigrid_iterate
from operators.from_matrix import operator_of_matrix
from operators.held import held_csr_answer, held_csr_home, held_home
from operators.words import (
    HELD_SPARSE, OC_LEVELS, ON_COLS, ON_HEAD, ON_KIND, ON_MATRIX, ON_ROWS, OW_HEAD, OW_NESTED, OperatorView, OpWords, cycle_at,
    cycle_nodes, cycle_with_form, held_as, node_entries, op_int, op_words, operator_admit, operator_held_dense,
)
from spectral.seam_sparse_linalg import seam_sparse_linalg
from spectral.sparse_linalg_request import (
    SPARSE_SOLVE_A_RANK, SPARSE_SOLVE_B_DTYPE, SPARSE_SOLVE_BICGSTAB, SPARSE_SOLVE_CG, SPARSE_SOLVE_DTYPE,
    SPARSE_SOLVE_GMRES, SPARSE_SOLVE_M, SPARSE_SOLVE_M_DTYPE, SPARSE_SOLVE_M_RANK, SPARSE_SOLVE_MINRES, SPARSE_SOLVE_X0,
    SPARSE_SOLVE_X0_DTYPE, SPARSE_SOLVE_X0_RANK, sparse_solve_addresses, sparse_solve_floats, sparse_solve_ints,
)

comptime MF_ABI = "mojolearn.sparse.multigrid.v1"
comptime MF_OPERATION_COUNT = 8
comptime MF_OPERATIONS = "0 ruge_stuben_hierarchy -;1 smoothed_aggregation_hierarchy -;2 multigrid_solve -;3 multigrid_preconditioner -;4 multigrid_levels -;5 multigrid_level -;6 multigrid_operator_complexity -;7 multigrid_grid_complexity -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime MF_ADDRESSES = 8
comptime MF_INTS = 53
comptime MF_FLOATS = 4

comptime MF_RUGE_STUBEN = 0
comptime MF_AGGREGATION = 1
comptime MF_SOLVE = 2
comptime MF_PRECONDITIONER = 3
comptime MF_LEVELS = 4
comptime MF_LEVEL = 5
comptime MF_OPERATOR_COMPLEXITY = 6
comptime MF_GRID_COMPLEXITY = 7

comptime _A_A = 0
comptime _A_HIERARCHY = 1
comptime _A_B = 2
comptime _A_X0 = 3
comptime _A_NEAR = 4
#: the slots the route row's companions fill
comptime MF_LIN = 5
comptime MF_XD = 6
comptime MF_PKPD = 7
comptime _Q_DTYPE = 0
comptime _Q_ROWS = 1
comptime _Q_COLS = 2
comptime _Q_RANK = 3
comptime _Q_HIERARCHY = 4
comptime _Q_B_DTYPE = 5
comptime _Q_B_RANK = 6
comptime _Q_X0_DTYPE = 15
comptime _Q_X0_RANK = 16
comptime _Q_NEAR_RANK = 25
comptime _Q_STRENGTH = 34
comptime _Q_INTERPOLATION = 35
comptime _Q_SMOOTHED = 36
comptime _Q_SYMMETRY = 37
comptime _Q_BLOCK = 38
comptime _Q_BEFORE = 39
comptime _Q_AFTER = 40
comptime _Q_ITERATIONS = 41
comptime _Q_DEGREE = 42
comptime _Q_MAX_LEVELS = 43
comptime _Q_MAX_COARSE = 44
comptime _Q_SEED = 45
comptime _Q_MAXITER = 46
comptime _Q_CYCLE = 47
comptime _Q_ACCEL = 48
comptime _Q_LEVEL = 49
comptime _Q_METHOD = 50
comptime _Q_OMEGA_GIVEN = 51
comptime _Q_KEEPS = 52

comptime _ACCEL_NONE = 0  # 1 .. 4: cg, bicgstab, gmres, minres


def _refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.sparse.linalg." + who + ": " + text)


# ---------------------------------------------------------------- the matrix and the hierarchy


def _matrix_at(p: OpWords, at: Int) raises -> MgCsr:
    """The matrix of the ON_MATRIX node at word `at`, on the host; of one that lies on the device its words come home, counted."""
    var rows = op_int(p, at + ON_ROWS)
    var entries = node_entries(p, at)
    if held_as(p, at, HELD_SPARSE):
        var home = held_csr_home(p, at)
        var here = Int(home.unsafe_ptr())
        var made = mg_lent(rows, op_int(p, at + ON_COLS), entries, here, here + 4 * (rows + 1), here + 4 * (rows + 1 + entries))
        _ = len(home)  # read through its address above
        return made^
    var first = Int(p) + 4 * (at + ON_HEAD + 1)
    return mg_lent(rows, op_int(p, at + ON_COLS), entries, first, first + 4 * (rows + 1), first + 4 * (rows + 1 + entries))


def _matrix(a: FnIntPtr, q: FnIntPtr, who: String) raises -> MgCsr:
    """A, square, finite, each row's columns ascending and none twice."""
    var words = operator_of_matrix(a[unsafe_offset=_A_A], q[unsafe_offset=_Q_DTYPE], q[unsafe_offset=_Q_RANK], q[unsafe_offset=_Q_ROWS],
                                   q[unsafe_offset=_Q_COLS], who)
    var given = OperatorView(Int(words.unsafe_ptr()), len(words))
    var held = operator_held_dense(given)
    if held != 0:  # (an operator of a matrix on the device: the setup's graphs are made of its entries on the host)
        var rows = given.rows  # (read before `words`, which `given` looks into, is replaced)
        var cols = given.cols
        var dense = held_home(held, rows, cols)
        words = operator_of_matrix(Int(dense.unsafe_ptr()), MEMBER_F32, 2, rows, cols, who)
        _ = len(dense)  # read through its address above
    var p = op_words(Int(words.unsafe_ptr()))
    if op_int(p, OW_HEAD + ON_KIND) != ON_MATRIX:
        raise _refused(who, "a hierarchy is made of the entries of A, which this LinearOperator does not show; give the matrix")
    var made = _matrix_at(p, OW_HEAD)
    _ = len(words)  # read through its address above
    if made.rows != made.cols:
        var shape: List[Int] = [made.rows, made.cols]
        raise Error("ValueError: expected square matrix, but got shape=(" + fn_shape_text(shape) + ",)")
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(made.val.unsafe_ptr())), made.entries()):
        raise _refused(who, "A must not contain infs or NaNs")
    if not mg_canonical(made):
        # the core's admission of A's arrays as the CSC of its transpose puts the columns in order and adds entries stored twice,
        # and so does a second transpose, which finds none
        made = _ordered(_ordered(made, who), who)
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(made.val.unsafe_ptr())),
                                   made.entries()):
            raise _refused(who, "the entries of A that share a place add to more than float32 holds")
    return made^


def _ordered(a: MgCsr, who: String) raises -> MgCsr:
    """A^T, each row's columns ascending and none twice (admission, across the cores: a matrix stored otherwise alone)."""
    var d = SparseDesc()
    d.layout = SPARSE_CSC
    d.rows = a.cols
    d.cols = a.rows
    d.nnz = a.entries()
    d.data = Int(a.val.unsafe_ptr())
    d.data_dtype = MEMBER_F32
    d.indices = Int(a.idx.unsafe_ptr())
    d.index_dtype = MEMBER_I32
    d.pointers = Int(a.ptr.unsafe_ptr())
    d.pointer_dtype = MEMBER_I32
    var held = sparse_admit_csr32(d, who, True, False, True)
    _ = a.entries()  # read through its addresses above
    var made = mg_lent(a.cols, a.rows, held.nnz, held.block[0], held.block[1], held.block[2])
    _ = held^  # read through its addresses above
    return made^


def _hierarchy(a: FnIntPtr, q: FnIntPtr, who: String) raises -> OperatorView:
    var made = operator_admit(a[unsafe_offset=_A_HIERARCHY], q[unsafe_offset=_Q_HIERARCHY], who, String("hierarchy"))
    if cycle_at(made) < 0:
        raise _refused(who, "hierarchy is a linear operator, but no multigrid hierarchy: make one with ruge_stuben_solver or "
            + "smoothed_aggregation_solver")
    return made


def _nodes(h: OperatorView) -> List[Int]:
    return cycle_nodes(op_words(h.address), cycle_at(h))


# ---------------------------------------------------------------- the setup


def _between(who: String, name: String, value: Float64, low: Float64, high: Float64, closed: Bool) raises -> Float64:
    var fine = (value >= low and value <= high) if closed else (value > low and value < high)
    if not fine:
        raise _refused(who, name + " must be " + ("from " if closed else "above ") + String(low) + (" to " if closed else " and below ")
            + String(high) + ", got " + String(value))
    return value


def _tables(a: FnIntPtr, mut ask: MgAsk):
    ask.lin = a[unsafe_offset=MF_LIN]
    ask.xd = a[unsafe_offset=MF_XD]
    ask.pkpd = a[unsafe_offset=MF_PKPD]


def _asked(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, n: Int) raises -> MgAsk:
    var aggregated = operation == MF_AGGREGATION
    var who = String("smoothed_aggregation_solver") if aggregated else String("ruge_stuben_solver")
    var ask = mg_defaults(MG_AGGREGATION if aggregated else MG_RUGE_STUBEN, who)
    _tables(a, ask)
    ask.strength = q[unsafe_offset=_Q_STRENGTH]
    ask.theta = _between(who, String("theta"), f[unsafe_offset=0], 0.0, 1.0, True)
    ask.interpolation = q[unsafe_offset=_Q_INTERPOLATION]
    ask.before = q[unsafe_offset=_Q_BEFORE]
    ask.after = q[unsafe_offset=_Q_AFTER]
    ask.iterations = q[unsafe_offset=_Q_ITERATIONS]
    ask.degree = q[unsafe_offset=_Q_DEGREE]
    ask.max_levels = q[unsafe_offset=_Q_MAX_LEVELS]
    ask.max_coarse = q[unsafe_offset=_Q_MAX_COARSE]
    ask.seed = q[unsafe_offset=_Q_SEED]
    if ask.before == SMOOTHER_NONE and ask.after == SMOOTHER_NONE:
        raise _refused(who, "presmoother and postsmoother are both None: a cycle needs one of them")
    var l1_before = ask.before == SMOOTHER_L1_JACOBI
    var l1_after = ask.after == SMOOTHER_L1_JACOBI
    if (l1_before and ask.after != SMOOTHER_NONE and not l1_after) or (l1_after and ask.before != SMOOTHER_NONE and not l1_before):
        raise _refused(who, "'l1_jacobi' weighs the residual by the rows' sums and the other smoothers by the diagonal, and a level "
            + "holds one of the two: take 'l1_jacobi' on both sides, or on one with None on the other")
    if ask.degree > 8 or ask.iterations > 64:
        raise _refused(who, "degree is at most 8 and iterations at most 64")
    if ask.max_levels > OW_NESTED or ask.max_coarse > MG_SOLVED_MOST:
        raise _refused(who, "max_levels is at most " + String(OW_NESTED) + " and max_coarse at most " + String(MG_SOLVED_MOST))
    if q[unsafe_offset=_Q_OMEGA_GIVEN] != 0:
        ask.smoother_omega = _between(who, String("smoother_omega"), f[unsafe_offset=2], 0.0, 2.0, False)
    elif l1_before or l1_after:
        ask.smoother_omega = 1.0
    if not aggregated:
        return ask^
    ask.smoothed = q[unsafe_offset=_Q_SMOOTHED] != 0
    ask.turned = q[unsafe_offset=_Q_SYMMETRY] != 0 and ask.smoothed  # (a tentative P has no A in it: R is its transpose)
    ask.omega = _between(who, String("omega"), f[unsafe_offset=1], 0.0, 2.0, False)
    ask.block = q[unsafe_offset=_Q_BLOCK]
    if n % ask.block != 0:
        raise _refused(who, "block_size " + String(ask.block) + " does not divide A's " + String(n) + " rows")
    var near = fn_array(a, q, _A_NEAR, _Q_NEAR_RANK, -1)
    if near.address != 0:
        if near.rank() < 1 or near.rank() > 2 or near.dims[0] != n:
            raise _refused(who, "B holds the near-nullspace in columns of " + String(n) + " numbers; it has shape " + fn_shape_text(near.dims))
        ask.columns = near.dims[1] if near.rank() == 2 else 1
        if ask.columns < 1 or ask.columns > 64:
            raise _refused(who, "B has from 1 to 64 columns")
        var numbers = fn_lent[DType.float64](near.address, n * ask.columns)
        for k in range(len(numbers)):  # admission: B's numbers, once a call
            if not (abs(numbers[k]) <= 1e150):
                raise _refused(who, "B must not contain infs or NaNs, nor a number above 1e150")
        ask.b.extend(fn_lent[DType.uint64](near.address, n * ask.columns))
    return ask^


# ---------------------------------------------------------------- the solve


def _vector(who: String, name: String, a: FnIntPtr, q: FnIntPtr, slot: Int, rank_at: Int, dtype_at: Int, n: Int) raises -> MgVector:
    var x = fn_array(a, q, slot, rank_at, dtype_at)
    if x.address == 0:
        return MgVector(0, False)
    var fits = (x.rank() == 1 or (x.rank() == 2 and x.dims[1] == 1)) and x.dims[0] == n
    if not fits:
        var shape: List[Int] = [n, n]
        raise Error("ValueError: shapes of A " + fn_shape_text(shape) + " and " + name + " " + fn_shape_text(x.dims)
            + " are incompatible")
    return MgVector(x.address, on_device(x.dtype))


def _accelerated(accel: Int, cycle: OperatorView, m: MgSystem, b: MgVector, x0: MgVector, tol: Float64, maxiter: Int) raises -> Int:
    """sparse.linalg's own solver with the cycle as its M: its RESULT."""
    var operations: List[Int] = [SPARSE_SOLVE_CG, SPARSE_SOLVE_BICGSTAB, SPARSE_SOLVE_GMRES, SPARSE_SOLVE_MINRES]
    var desc = m.described()
    var addresses = sparse_solve_addresses(Int(desc.unsafe_ptr()), b.address)
    addresses[SPARSE_SOLVE_M] = cycle.address
    addresses[SPARSE_SOLVE_X0] = x0.address
    var ints = sparse_solve_ints(m.rows, m.rows, maxiter)
    ints[SPARSE_SOLVE_DTYPE] = MEMBER_F32 | SPARSE_LAYOUT_BIT
    ints[SPARSE_SOLVE_A_RANK] = 2
    ints[SPARSE_SOLVE_M_DTYPE] = MEMBER_U32
    ints[SPARSE_SOLVE_M_DTYPE + 1] = cycle.count
    ints[SPARSE_SOLVE_M_RANK] = 1
    ints[SPARSE_SOLVE_B_DTYPE] = b.dtype()
    ints[SPARSE_SOLVE_X0_DTYPE] = x0.dtype()
    ints[SPARSE_SOLVE_X0_RANK] = 1
    ints[SPARSE_SOLVE_X0_RANK + 1] = m.rows
    var handle = seam_sparse_linalg(operations[accel - 1], addresses, ints, sparse_solve_floats(tol, 0.0, 0.0, 0.0))
    _ = len(desc)  # read through their addresses above
    m.keep()
    return handle


def _solve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> Int:
    """multigrid_solve: the RESULT's handle."""
    var who = String("multigrid_solve")
    var held = List[UInt32]()
    var own = HeldSlot()  # of a hierarchy this call makes on the device
    var m = MgSystem(MgCsr(0, 0))
    var by_matrix = a[unsafe_offset=_A_A] != 0
    if by_matrix:
        m = MgSystem(_matrix(a, q, who))
    if a[unsafe_offset=_A_HIERARCHY] != 0:
        var h = _hierarchy(a, q, who)
        if not by_matrix:
            var finest = _nodes(h)[0]
            var turned = cycle_at(h) != OW_HEAD  # (the transpose of a hierarchy: the system of A^T)
            if held_as(op_words(h.address), finest, HELD_SPARSE):
                m = MgSystem(op_words(h.address), finest, turned)
            elif turned:
                m = MgSystem(mg_turned[DEVICE](_matrix_at(op_words(h.address), finest)))
            else:
                m = MgSystem(_matrix_at(op_words(h.address), finest))
        elif h.rows != m.rows:
            raise _refused(who, "the hierarchy is of a matrix of " + String(h.rows) + " rows and A has " + String(m.rows))
        held = cycle_with_form(h, q[unsafe_offset=_Q_CYCLE])
    elif by_matrix:
        var ask = mg_defaults(q[unsafe_offset=_Q_METHOD], who)
        _tables(a, ask)
        var hierarchy = multigrid_setup[DEVICE](m.host.copy(), ask)
        var made: List[UInt32]
        comptime if DEVICE:  # (its matrices stay where they were made, in a slot of this call's)
            made = hierarchy_held(hierarchy, own)
        else:
            made = hierarchy.words()
        _ = len(hierarchy.nodes)  # (read by the copies above, which have ended)
        held = cycle_with_form(OperatorView(Int(made.unsafe_ptr()), len(made)), q[unsafe_offset=_Q_CYCLE])
        _ = len(made)  # read through its address above
    else:
        raise _refused(who, "give A, a hierarchy, or both")
    var n = m.rows
    var b = _vector(who, String("b"), a, q, _A_B, _Q_B_RANK, _Q_B_DTYPE, n)
    var x0 = _vector(who, String("x0"), a, q, _A_X0, _Q_X0_RANK, _Q_X0_DTYPE, n)
    var tol = f[unsafe_offset=3]
    if not (tol >= 0.0 and tol < 1.0):
        raise _refused(who, "tol must be at least 0 and below 1, got " + String(tol))
    var cycle = OperatorView(Int(held.unsafe_ptr()), len(held))
    var accel = q[unsafe_offset=_Q_ACCEL]
    var maxiter = q[unsafe_offset=_Q_MAXITER]
    if accel != _ACCEL_NONE:
        var handle = _accelerated(accel, cycle, m, b, x0, tol, maxiter)
        _ = len(held)  # read through its address above
        own.keep()
        return handle
    comptime if DEVICE:
        comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "a lent vector is read on the session's queue"
    var names: List[String] = [String("x"), String("info"), String("residuals")]
    var dtypes: List[Int] = [FN_F32, FN_I64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(b.there or x0.there)
    var to = answers.alloc(fields, 0, [n])
    var lengths = List[Float64]()
    var info = multigrid_iterate[DEVICE](cycle, m, b, x0, tol, maxiter, MgVector(to, answers.there), lengths, who)
    _ = len(held)  # read through its address above
    own.keep()
    m.keep()
    fields.alloc_ints(1, List[Int](), [info])
    fn_lent[DType.float64](fields.alloc(2, [len(lengths)]), len(lengths)).copy_from(Span(lengths))
    answers.give(fields)
    return fields.mint()


# ---------------------------------------------------------------- what a hierarchy is


def _sparse_field(mut fields: FnResult, name: String, a: MgCsr) raises:
    """`a` as the four fields of a sparse answer: int64 offsets, int32 columns, float32 values, the shape."""
    var offsets = fn_lent[DType.int64](fields.alloc(fields.named(name + ".indptr", FN_I64), [a.rows + 1]), a.rows + 1)
    for r in range(a.rows + 1):  # small-loop(one widening a row, packing the answer)
        offsets[r] = Int64(a.ptr[r])
    var entries = a.entries()
    var columns = fields.alloc(fields.named(name + ".indices", FN_I32), [entries])
    var values = fields.alloc(fields.named(name + ".data", FN_F32), [entries])
    if entries > 0:
        fn_lent[DType.int32](columns, entries).copy_from(Span(a.idx))
        fn_lent[DType.int32](values, entries).copy_from(Span(a.val))
    fields.alloc_ints(fields.named(name + ".shape", FN_I64), [2], [a.rows, a.cols])


def _sparse_field_there(mut fields: FnResult, mut stay: LentAnswers, name: String, p: OpWords, at: Int, turned: Bool) raises:
    """`_sparse_field` of the matrix on the device at word `at`, or of its transpose, whose arrays stay there; the shape is a
    host field."""
    var rows = op_int(p, at + ON_ROWS)
    var cols = op_int(p, at + ON_COLS)
    var entries = node_entries(p, at)
    var shown: List[Int] = [cols, rows] if turned else [rows, cols]
    var offsets = stay.alloc(fields, fields.named(name + ".indptr", FN_I64), [shown[0] + 1])
    var columns = stay.alloc(fields, fields.named(name + ".indices", FN_I32), [entries])
    var values = stay.alloc(fields, fields.named(name + ".data", FN_F32), [entries])
    held_csr_answer(p, at, rows, cols, entries, turned, offsets, columns, values)
    fields.alloc_ints(fields.named(name + ".shape", FN_I64), [2], shown)


def _described_hierarchy[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """Operations 4 to 7: the RESULT's handle."""
    var names: List[String] = [String("multigrid_levels"), String("multigrid_level"), String("multigrid_operator_complexity"),
                               String("multigrid_grid_complexity")]
    var who = names[operation - MF_LEVELS].copy()
    var h = _hierarchy(a, q, who)
    var p = op_words(h.address)
    var nodes = _nodes(h)
    var levels = op_int(p, cycle_at(h) + ON_HEAD + OC_LEVELS)
    var turned = cycle_at(h) != OW_HEAD
    if operation == MF_LEVEL:
        var level = q[unsafe_offset=_Q_LEVEL]
        if level < 0 or level >= levels:
            raise Error("IndexError: mojolearn.sparse.linalg.multigrid_level: level " + String(level) + " of a hierarchy of "
                + String(levels) + " levels")
        var fields = FnResult(List[String](), List[Int]())
        # (of the transpose of a hierarchy: A^T, R^T and P^T)
        var order: List[Int] = [0, 3, 2] if turned else [0, 2, 3]
        # (lane w1433) matrices that lie on the device are answered there to a caller that keeps the RESULT
        var stay = LentAnswers(DEVICE and q[unsafe_offset=_Q_KEEPS] != 0 and held_as(p, nodes[4 * level], HELD_SPARSE))
        for k in range(3 if level < levels - 1 else 1):  # small-loop(A, P and R)
            var label = String("A") if k == 0 else (String("P") if k == 1 else String("R"))
            if stay.there:
                _sparse_field_there(fields, stay, label, p, nodes[4 * level + order[k]], turned)
                continue
            var one = _matrix_at(p, nodes[4 * level + order[k]])
            if turned:
                one = mg_turned[DEVICE](one)
            _sparse_field(fields, label, one)
        if level == levels - 1:  # (the coarsest: no unknowns below it, so P has no column and R no row)
            var unknowns = op_int(p, nodes[4 * level] + ON_ROWS)
            _sparse_field(fields, String("P"), MgCsr(unknowns, 0))
            _sparse_field(fields, String("R"), MgCsr(0, unknowns))
        stay.give(fields)
        return fields.mint()
    var rows = List[Int]()
    var entries = List[Int]()
    for l in range(levels):  # small-loop(the levels)
        rows.append(op_int(p, nodes[4 * l] + ON_ROWS))
        entries.append(node_entries(p, nodes[4 * l]))
    if operation == MF_LEVELS:
        var one: List[String] = [String("levels")]
        var dtypes: List[Int] = [FN_I64]
        var fields = FnResult(one^, dtypes^)
        var table = List[Int]()
        for l in range(levels):  # small-loop(the levels)
            table.append(rows[l])
            table.append(entries[l])
        fields.alloc_ints(0, [levels, 2], table)
        return fields.mint()
    var total = 0
    var counts = entries.copy() if operation == MF_OPERATOR_COMPLEXITY else rows.copy()
    for l in range(levels):  # small-loop(the levels)
        total += counts[l]
    var one: List[String] = [String("complexity")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(one^, dtypes^)
    var answer = fn_lent[DType.float64](fields.alloc(0, List[Int]()), 1)
    answer[0] = Float64(total) / Float64(max(counts[0], 1))
    return fields.mint()


def _hierarchy_answer[DEVICE: Bool](hierarchy: MgHierarchy, keeps: Bool) raises -> Int:
    """The hierarchy the setup made. A caller that keeps the RESULT (a session does: schema "device_answers"; operators/
    operator_fn_entry.mojo `_Q_KEEPS` says why another is given the numbers) has its matrices on the device from here on."""
    var held = List[ResultArray]()
    comptime if DEVICE:
        if keeps:
            var own = HeldSlot()
            var named = hierarchy_held(hierarchy, own)
            held.append(hierarchy_field(own))
            return _words_answer([String("hierarchy")], named, held)
    return _words_answer([String("hierarchy")], hierarchy.words(), held)


def _words_answer(var names: List[String], words: List[UInt32], mut held: List[ResultArray]) raises -> Int:
    """An operator's words as the field names[0]; with a second name, its shape. `held`: the device field the RESULT owns beside
    them, or none."""
    var dtypes: List[Int] = [FN_U32]
    var with_shape = len(names) > 1
    if with_shape:
        dtypes.append(FN_I64)
    var fields = FnResult(names^, dtypes^)
    fn_lent[DType.uint32](fields.alloc(0, [len(words)]), len(words)).copy_from(Span(words))
    if with_shape:
        var made = OperatorView(Int(words.unsafe_ptr()), len(words))
        fields.alloc_ints(1, [2], [made.rows, made.cols])
        _ = len(words)  # read through its address above
    if len(held) > 0:
        fields.fields.append(held.pop())
    return fields.mint()


def multigrid_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.multigrid.v1" on the column DEVICE names (module note)."""
    try:
        if na != MF_ADDRESSES or np != MF_INTS or nf != MF_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.sparse.linalg multigrid entry: the request layout differs")
        if operation < 0 or operation >= MF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg multigrid entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var handle: Int
        if operation == MF_SOLVE:
            handle = _solve[DEVICE](a, q, f)
        elif operation == MF_RUGE_STUBEN or operation == MF_AGGREGATION:
            var who = String("ruge_stuben_solver") if operation == MF_RUGE_STUBEN else String("smoothed_aggregation_solver")
            var m = _matrix(a, q, who)
            var ask = _asked(operation, a, q, f, m.rows)
            var hierarchy = multigrid_setup[DEVICE](m^, ask)
            handle = _hierarchy_answer[DEVICE](hierarchy,q[unsafe_offset=_Q_KEEPS] != 0)
        elif operation == MF_PRECONDITIONER:
            var h = _hierarchy(a, q, String("multigrid_preconditioner"))
            # (of a hierarchy on the device the operator names the same slot, which the hierarchy's RESULT owns)
            var none = List[ResultArray]()
            handle = _words_answer([String("operator"), String("shape")], cycle_with_form(h, q[unsafe_offset=_Q_CYCLE]), none)
        else:
            handle = _described_hierarchy[DEVICE](operation, a, q)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
