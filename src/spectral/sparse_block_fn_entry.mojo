# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF sparse.linalg's BLOCK EIGENSOLVER AND ITS MATRIX-FUNCTION ACTION (lane w811, 2026-12-24): the table
"mojolearn.sparse.linalg.block.v1", one `NativeDescriptorCall` per column (`sparse_block_fn_v1[DEVICE]`: DEVICE False
the host column, True this library's GPU; spectral/function_rows_sparse_linalg.mojo names the instance of the column).
core/schema/functions/sparse_linalg_block.json describes the two public functions over the operations below.

A table of its own beside "mojolearn.sparse.linalg.v1" (spectral/sparse_linalg_fn_entry.mojo) because that one's request
is the one Ridge's named solvers lay out (spectral/sparse_linalg_request.mojo: 5 addresses), and lobpcg alone takes five
arrays and three tables.

THE OPERATIONS: 0 lobpcg (spectral/lobpcg_block.mojo), 1 funm_multiply_krylov (spectral/funm_krylov.mojo).
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SB_FN_ADDRESSES): 0 A (a descriptor when its dtype word says so, else rows x cols float32 words), 1 X
    (lobpcg) or b (funm_multiply_krylov), as given, 2 B (0: not given; as A), 3 M (as B), 4 Y (0: not given; as X), 5 the
    column's x_decomp table, 6 its linalg table, 7 its pkpd table (the route row's companions: lobpcg's dense branch
    runs on the first, linalg.funm's entry is lent all three)
  ints (SB_FN_INTS): 0 A's dtype word, 1 rows, 2 columns, 3 X's / b's dtype, 4 its rank, 5 .. 12 its extents, 13 B's
    dtype word, 14 rows, 15 columns, 16 M's dtype word, 17 rows, 18 columns, 19 Y's dtype, 20 its rank, 21 .. 28 its
    extents, 29 maxiter given, 30 maxiter, 31 largest, 32 retLambdaHistory, 33 retResidualNormsHistory, 34
    restartControl, 35 tol given, 36 f's word (linalg.funm's), 37 assume_a's code (0 general, 1 hermitian), 38
    restart_every_m given, 39 restart_every_m, 40 max_restarts, 41 .. 43 the ranks of A, B and M, 44 how many numbers args
    has, 45 its dtype word (address 8: the float32 numbers of the operator A's programs)
  floats (SB_FN_FLOATS): 0 tol, 1 t, 2 atol, 3 rtol
THE RESULT: a RESULT this entry mints: lobpcg's w, v and, when asked for and made, lambdaHistory and
ResidualNormsHistory, with SciPy's warnings as notices; funm_multiply_krylov's y.

A LINEAR OPERATOR (lane w1188): A, B and M may each be sparse.linalg's LinearOperator (its words: spectral/sparse_lent.mojo
`MatrixArgument`); the iterations take its products, and the dense branch its matrix, made by them.

THE DTYPES. The arithmetic is float32 on every column (the same bits on each); X, Y and b are taken as given and cast
once. A float64 X (b) gets float64 answers, each word widened exactly (core/fn_entry_kit.mojo `fn_result_widen_f64`,
the form scipy.ndimage's answers have here), which is SciPy's rule for the result's dtype; an integer X is cast with
SciPy's warning. lobpcg's default tol is sqrt(eps) n with float32's eps for either dtype, because the arithmetic is
float32.

LOBPCG'S DENSE BRANCH. With n - sizeY below 5 k SciPy warns and calls scipy.linalg.eigh(A, B) for the k wanted pairs
(and refuses constraints); so does this entry, on the column's kit: without B the dense symmetric eigensolver; with B
the same solver twice, B = Q diag(d) Q^T, T = Q diag(d)^(-1/2), (T^T A T) Z = Z diag(w), V = T Z, so that V^T B V = I
(the symmetric form of LAPACK's reduction; the kit has no triangular factor of a device matrix). No histories, as
SciPy.

THE SIGN. Each eigenvector is answered with its entry of largest magnitude positive, the convention eigsh and svds have
here, so that the answer is one vector and not one of two; SciPy answers whichever sign its eigensolver gave.

ON THE DEVICE (lane w913b). funm_multiply_krylov reads A (a dense one, or a sparse one's values) and b where a session has
them and leaves y there (spectral/sparse_lent.mojo); the projected matrix, whose function linalg.funm takes, is the host's.
lobpcg (lane w924) reads A, B, M, X and Y where a session has them and leaves v there; its last step, the signs, reads the
iteration's own buffer on a GPU. w and the histories are host fields: the stopping test has read them. The dense branch lays
a sparse matrix whose values lie on the device out there (spectral/sparse_lent.mojo `lent_dense`).

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing."""
from core.device_lent import LentAnswers, on_device_array
from core.entry_table import EntryRef, entry_ref_call
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_as_f32, fn_result_widen_f64,
    fn_shape_text,
)
from core.host_finite_scan import host_all_finite_f32
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from decomposition.matrix_fn_request import MATRIX_FN_WORD_COUNT
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from spectral.funm_krylov import FunmAsk, funm_krylov, funm_krylov_basis, funm_krylov_sizes
from spectral.host.krylov_host import KrylovHostOps
from spectral.krylov import KrylovCsr, KrylovMatrices, KrylovWords
from spectral.krylov_cells import KRY_EPS
from spectral.krylov_device import KrylovDeviceOps
from spectral.lobpcg_block import LB_IO, LobpcgAnswer, LobpcgAsk, lobpcg_block, lobpcg_block_sizes
from spectral.sparse_eigs_run import _index_row, _kit_words, dense_operand, kit_answer
from spectral.sparse_lent import LaidOperator, MatrixArgument, SolveMatrix, lay_out, lent_largest, operand_there
from x_decomp.cells import OP_SQRT
from x_decomp.descriptor_schema import XD_CAPABILITIES
from x_decomp.eigh_tridiag_cells import tf_mul, tf_sqrt
from x_decomp.linalg_ops_kit_run import LinKit, OP_MUL, OP_RECIP

comptime SB_FN_ABI = "mojolearn.sparse.linalg.block.v1"
comptime SB_FN_OPERATION_COUNT = 2
comptime SB_FN_OPERATIONS = "0 lobpcg -;1 funm_multiply_krylov -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SB_FN_ADDRESSES = 9
comptime SB_FN_INTS = 46
comptime SB_FN_FLOATS = 4

comptime SB_OP_LOBPCG = 0
comptime SB_OP_FUNM = 1

comptime _A_A = 0
comptime _A_X = 1
comptime _A_B = 2
comptime _A_M = 3
comptime _A_Y = 4
#: the slots the route row's companions fill
comptime SB_FN_XD = 5
comptime SB_FN_LIN = 6
comptime SB_FN_PKPD = 7
comptime _Q_A_DTYPE = 0
comptime _Q_X_DTYPE = 3
comptime _Q_X_RANK = 4
comptime _Q_B_DTYPE = 13
comptime _Q_M_DTYPE = 16
comptime _Q_Y_DTYPE = 19
comptime _Q_Y_RANK = 20
comptime _Q_MAXITER_GIVEN = 29
comptime _Q_MAXITER = 30
comptime _Q_LARGEST = 31
comptime _Q_VALUES_HISTORY = 32
comptime _Q_NORMS_HISTORY = 33
comptime _Q_RESTART_CONTROL = 34
comptime _Q_TOL_GIVEN = 35
comptime _Q_WORD = 36
comptime _Q_ASSUME = 37
comptime _Q_CYCLE_GIVEN = 38
comptime _Q_CYCLE = 39
comptime _Q_MAX_RESTARTS = 40
#: the ranks of A, B and M (lane w1188): 1 is a linear operator's words, or refused
comptime _Q_A_RANK = 41
comptime _Q_B_RANK = 42
comptime _Q_M_RANK = 43
comptime _A_ARGS = 8
comptime _Q_ARGS = 44
comptime _Q_ARGS_DTYPE = 45
comptime _F_TOL = 0
comptime _F_T = 1
comptime _F_ATOL = 2
comptime _F_RTOL = 3

comptime _I32_MAX = 2147483647
#: the dense branch's n x n words and funm's projected matrix are indexed by 32 bits on the device
comptime _DENSE_MAX = 46340
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: SciPy's warnings are UserWarning (core/fn_entry_kit.mojo `FnResult.notice`)
comptime _USER_WARNING = 1


def _put_words(at: Int, words: List[Float32], count: Int):
    """`count` of `words` into a RESULT field at address `at` (the one place this file writes through a field's
    address)."""
    var p = _F32P(unsafe_from_address=at)
    for i in range(count):  # small-loop(k eigenvalues, or a history's rows: a few words each)
        p[unsafe_offset=i] = words[i]


def _widen(mut fields: FnResult, count: Int) raises:
    """The first `count` fields that were allocated, answered as float64 (module note THE DTYPES); once per call."""
    var at = Int(MutPointer(to=fields))
    for which in range(count):  # small-loop(the call's fields; one not allocated is left alone)
        fn_result_widen_f64(at, which)


def _not_finite(who: String, name: String) -> Error:
    return Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " must not contain infs or NaNs")


def _finite(who: String, name: String, address: Int, count: Int) raises:
    if not host_all_finite_f32(_F32P(unsafe_from_address=address), count):
        raise _not_finite(who, name)


def _vector[DEVICE: Bool](who: String, name: String, x: FnArray, there: Bool, count: Int,
                          mut held: List[Float32]) raises -> KrylovWords:
    """An array of vectors as float32 words where the call has them, every one finite; `held` holds the words of a host array
    of another dtype."""
    comptime if DEVICE:
        if there:
            if lent_largest(x.address, count) < Float32(0.0):
                raise _not_finite(who, name)
            return KrylovWords(x.address, True)
    var words = fn_as_f32(x)
    _finite(who, name, words.address, count)
    swap(held, words.held)
    return KrylovWords(words.address)


def _square(who: String, name: String, a: FnIntPtr, q: FnIntPtr, slot: Int, dtype_at: Int, rank_at: Int, n: Int,
            of: String) raises -> MatrixArgument:
    """The matrix argument at address `slot` (its dtype word at int `dtype_at`, its extents the two after it), n x n when it is
    given."""
    var one = MatrixArgument(a[unsafe_offset=slot], q[unsafe_offset=dtype_at], q[unsafe_offset=rank_at],
                             q[unsafe_offset=dtype_at + 1], q[unsafe_offset=dtype_at + 2], who, name)
    if one.address != 0 and (one.rows != n or one.cols != n):
        var shape: List[Int] = [one.rows, one.cols]
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " has shape " + fn_shape_text(shape)
            + "; " + of + ", so " + name + " must be (" + String(n) + ", " + String(n) + ")")
    if slot == _A_A:  # (args' numbers are A's programs')
        one.take_args(a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS], q[unsafe_offset=_Q_ARGS_DTYPE], who)
    return one^


def _integer_name(dtype: Int) -> String:
    """numpy's name of an integer dtype code (the one warning that prints it)."""
    if dtype == FN_I32:
        return String("int32")
    if dtype == FN_I64:
        return String("int64")
    return String("uint8") if dtype == FN_U8 else String("an integer or bool type")


def _kit(a: FnIntPtr) raises -> LinKit:
    """The typed kit over the column's x_decomp table."""
    if a[unsafe_offset=SB_FN_XD] == 0:
        raise Error("RuntimeError: mojolearn.sparse.linalg block entry: the request names no x_decomp table")
    var xd = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=SB_FN_XD])[unsafe_offset=0], 0)
    var caps = entry_ref_call(xd, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    return LinKit(xd, caps)


def _matrix[DEVICE: Bool](who: String, address: Int, dtype: Int, n: Int) raises -> SolveMatrix[DEVICE]:
    """A matrix argument where its numbers lie, every entry finite; the empty one when it is not given."""
    if address == 0:
        return SolveMatrix[DEVICE]()
    var op = SolveMatrix[DEVICE](address, dtype, n, n, who)
    _ = op.norm(who)
    return op^


@always_inline
def _lent_matrix[DEVICE: Bool](address: Int, dtype: Int) -> Bool:
    """Whether a matrix argument's numbers lie on the device."""
    comptime if DEVICE:
        return operand_there(address, dtype)
    return False


def _dense_matrix[DEVICE: Bool](mut kit: LinKit, who: String, name: String, address: Int, dtype: Int, n: Int,
                                mut held: List[Float32]) raises -> Int:
    """`dense_operand` of an n x n matrix argument, every entry finite, asked where it lies."""
    var m = dense_operand[DEVICE](kit, address, dtype, n, n, who, held)
    if not (kit.finite(m) if kit.on_device(m) else host_all_finite_f32(kit.ptr(m), n * n)):
        raise _not_finite(who, name)
    return m


# ---------------------------------------------------------------- lobpcg


def _lobpcg_dense[DEVICE: Bool](a: FnIntPtr, a_given: MatrixArgument, b_given: MatrixArgument, n: Int, k: Int, largest: Bool,
                                mut answers: LentAnswers, mut fields: FnResult) raises:
    """SciPy's dense branch (module note): the k largest eigenpairs, the largest first, or the k smallest, ascending."""
    var who = String("lobpcg")
    if n > _DENSE_MAX:
        raise Error("ValueError: mojolearn.sparse.linalg.lobpcg: the problem is too small for the block iteration (n - "
            + "sizeY < 5 k) and too large for the dense eigensolver that SciPy takes then (at most 46340 rows); pass "
            + "fewer columns in X")
    var laid = List[LaidOperator[DEVICE]]()
    var a_at = a_given.address
    var a_dtype = a_given.dtype
    lay_out[DEVICE](a_at, a_dtype, who, laid)
    var b_at = b_given.address
    var b_dtype = b_given.dtype
    lay_out[DEVICE](b_at, b_dtype, who, laid)
    var kit = _kit(a)
    try:
        var held_a = List[Float32]()
        var held_b = List[Float32]()
        var am = _dense_matrix[DEVICE](kit, who, String("A"), a_at, a_dtype, n, held_a)
        var v = 0
        var w = 0
        if b_at != 0:
            var bm = _dense_matrix[DEVICE](kit, who, String("B"), b_at, b_dtype, n, held_b)
            var qb = 0
            var wb = kit.eigh(bm, 1, qb)
            if not (kit.ptr(wb)[unsafe_offset=0] > Float32(0.0)):
                raise Error("RuntimeError: Dense eigensolver failed with error\nB is not positive definite: its smallest "
                    + "eigenvalue is not positive in float32\n")
            var scale = kit.ew(OP_RECIP, kit.ew(OP_SQRT, wb))
            var tm = kit.ew(OP_MUL, qb, scale)
            var left = kit.mm(tm, am, ta=True)
            var c = kit.mm(left, tm)
            var z = 0
            w = kit.eigh(c, 1, z)
            v = kit.mm(tm, z)
        else:
            w = kit.eigh(am, 1, v)
        var columns = List[Int]()
        for t in range(k):  # small-loop(the wanted pairs: SciPy's order)
            columns.append(n - 1 - t if largest else t)
        var index = _index_row(kit, columns)
        var values = kit.take_cols_m(w, index, k)
        var vectors = kit.take_cols_m(v, index, k)
        var signs = kit.absmax_signs(vectors, True)
        var signed = kit.ew(OP_MUL, vectors, signs)
        _kit_words(kit, values, fields.alloc(0, [k]))
        kit_answer(kit, signed, answers.alloc(fields, 1, [n, k]), answers.there)
        _ = len(held_a)  # read through their addresses by the kit above
        _ = len(held_b)
        _ = len(laid)
    finally:
        kit.close()


def _positive_columns[DEVICE: Bool](a: FnIntPtr, source: Int, n: Int, k: Int, vectors: Int, there: Bool) raises:
    """Each of the k eigenvectors at address `source` (n x k; on the device column the iteration's own buffer) with its entry
    of largest magnitude positive, as the answer at `vectors`: the sign eigsh and svds give theirs here (SciPy leaves it to
    its eigensolver). Once per call."""
    var kit = _kit(a)
    try:
        var given = 0
        comptime if DEVICE:
            given = kit.lend(source, n, k)
        else:
            given = kit.borrow(source, n, k)
        var signs = kit.absmax_signs(given, True)
        var signed = kit.ew(OP_MUL, given, signs)
        kit_answer(kit, signed, vectors, there)
    finally:
        kit.close()


def _lobpcg[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """lobpcg, in SciPy's order of checks (scipy/sparse/linalg/_eigen/lobpcg/lobpcg.py)."""
    var who = String("lobpcg")
    var x = fn_array(a, q, _A_X, _Q_X_RANK, _Q_X_DTYPE)
    var y = fn_array(a, q, _A_Y, _Q_Y_RANK, _Q_Y_DTYPE)
    var x_there = on_device_array(x)
    var y_there = on_device_array(y)
    var constrained = y.given()
    if constrained and y.rank() != 2:
        fields.notice(_USER_WARNING, "Expected rank-2 array for argument Y, instead got " + String(y.rank())
            + ", so ignore it and use no constraints.")
        constrained = False
    if not x.given():
        raise Error("ValueError: The mandatory initial matrix X cannot be None")
    if x.rank() != 2:
        raise Error("ValueError: expected rank-2 array for argument X")
    var n = x.dims[0]
    var k = x.dims[1]
    if x.dtype != FN_F32 and x.dtype != FN_F64:
        fields.notice(_USER_WARNING, "Data type for argument X is " + _integer_name(x.dtype)
            + ", which is not inexact, so casted to np.float32.")
    if n == 0 or k == 0:
        raise Error("ValueError: mojolearn.sparse.linalg.lobpcg: X has shape " + fn_shape_text(x.dims)
            + "; it needs at least one row and one column")
    var of = String("X has ") + String(n) + " rows"
    var a_given = _square(who, String("A"), a, q, _A_A, _Q_A_DTYPE, _Q_A_RANK, n, of)
    var b_given = _square(who, String("B"), a, q, _A_B, _Q_B_DTYPE, _Q_B_RANK, n, of)
    var m_given = _square(who, String("M"), a, q, _A_M, _Q_M_DTYPE, _Q_M_RANK, n, of)
    var size_y = 0
    if constrained:
        if y.dims[0] != n:
            raise Error("ValueError: mojolearn.sparse.linalg.lobpcg: Y has shape " + fn_shape_text(y.dims) + "; " + of
                + ", so Y must have " + String(n) + " rows")
        size_y = y.dims[1]
    var x_held = List[Float32]()
    var starts = _vector[DEVICE](who, String("X"), x, x_there, n * k, x_held)
    var largest = q[unsafe_offset=_Q_LARGEST] != 0
    var wide = x.dtype == FN_F64
    if n - size_y < 5 * k:
        fields.notice(_USER_WARNING, "The problem size " + String(n) + " minus the constraints size " + String(size_y)
            + " is too small relative to the block size " + String(k) + ". Using a dense eigensolver instead of LOBPCG "
            + "iterations.No output of the history of the iterations.")
        if constrained:
            raise Error("NotImplementedError: The dense eigensolver does not support constraints.")
        var dense = LentAnswers(not wide and (x_there or _lent_matrix[DEVICE](a_given.address, a_given.dtype)
                                              or _lent_matrix[DEVICE](b_given.address, b_given.dtype)))
        _lobpcg_dense[DEVICE](a, a_given, b_given, n, min(k, n), largest, dense, fields)
        dense.give(fields)
        if wide:
            _widen(fields, 2)
        return
    if 3 * k > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg.lobpcg: a basis of 3 k = " + String(3 * k) + " vectors of "
            + String(n) + " elements passes 2^31 - 1 elements; pass fewer columns in X")
    var bounds = KrylovWords(0)
    var y_held = List[Float32]()
    if size_y > 0:
        bounds = _vector[DEVICE](who, String("Y"), y, y_there, n * size_y, y_held)
    # SciPy's defaults: 20 iterations; a tol that is None or not positive is sqrt(eps) n
    var maxiter = q[unsafe_offset=_Q_MAXITER] if q[unsafe_offset=_Q_MAXITER_GIVEN] != 0 else 20
    var tol = Float32(f[unsafe_offset=_F_TOL]) if q[unsafe_offset=_Q_TOL_GIVEN] != 0 else Float32(0.0)
    if not (tol > Float32(0.0)):
        tol = tf_mul(tf_sqrt(KRY_EPS), Float32(n))
    var op_a = _matrix[DEVICE](who, a_given.address, a_given.dtype, n)
    var op_b = _matrix[DEVICE](who, b_given.address, b_given.dtype, n)
    var op_m = _matrix[DEVICE](who, m_given.address, m_given.dtype, n)
    # v stays where the call was lent an array; a float64 X's is widened on the host
    var answers = LentAnswers(not wide and (starts.there or bounds.there or op_a.there() or op_b.there() or op_m.there()))
    var matrices = KrylovMatrices(op_a.csr(), op_b.csr(), op_m.csr(), KrylovCsr.none())
    var ask = LobpcgAsk(n, k, size_y, starts^, bounds^, a[unsafe_offset=_A_B] != 0, a[unsafe_offset=_A_M] != 0, tol, maxiter, largest,
                        max(min(q[unsafe_offset=_Q_RESTART_CONTROL], 400), -400))
    var sizes = lobpcg_block_sizes(n, k, size_y, ask.has_b, ask.has_m)
    var answer = LobpcgAnswer()
    var vectors = answers.alloc(fields, 1, [n, k])
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ops = KrylovDeviceOps(ctx, matrices, sizes, 0)
        lobpcg_block(ops, ask, 0, answer)
        # (the vectors go from the iteration's buffer through the sign step to the answer: no host copy between)
        _positive_columns[DEVICE](a, Int(ops.f[LB_IO].unsafe_ptr()), n, k, vectors, answers.there)
        _ = ops^
    else:
        var ops = KrylovHostOps(matrices, sizes)
        lobpcg_block(ops, ask, vectors, answer)
        _ = ops^
        _positive_columns[DEVICE](a, vectors, n, k, vectors, False)
    op_a.keep()  # read through their addresses above
    op_b.keep()
    op_m.keep()
    _ = len(a_given.desc)
    _ = len(b_given.desc)
    _ = len(m_given.desc)
    _ = len(x_held)
    _ = len(y_held)
    answers.give(fields)
    _put_words(fields.alloc(0, [k]), answer.values, k)
    if q[unsafe_offset=_Q_VALUES_HISTORY] != 0:
        _put_words(fields.alloc(2, [answer.rows, k]), answer.lambda_history, answer.rows * k)
    if q[unsafe_offset=_Q_NORMS_HISTORY] != 0:
        _put_words(fields.alloc(3, [answer.rows, k]), answer.norm_history, answer.rows * k)
    for i in range(len(answer.notices)):  # small-loop(the call's warnings: at most three)
        fields.notice(_USER_WARNING, answer.notices[i].copy())
    if wide:
        _widen(fields, 4)


# ---------------------------------------------------------------- funm_multiply_krylov


def _funm[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """funm_multiply_krylov, in SciPy's order of checks (scipy/sparse/linalg/_funm_multiply_krylov.py)."""
    var who = String("funm_multiply_krylov")
    var word = q[unsafe_offset=_Q_WORD]
    if word < 0 or word >= MATRIX_FN_WORD_COUNT:
        raise Error("RuntimeError: mojolearn.sparse.linalg block entry: the request names function " + String(word))
    var b = fn_array(a, q, _A_X, _Q_X_RANK, _Q_X_DTYPE)
    var b_there = on_device_array(b)
    if not b.given() or b.rank() != 1:
        raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: argument 'b' must be a 1D array.")
    var n = b.dims[0]
    var m = q[unsafe_offset=_Q_CYCLE] if q[unsafe_offset=_Q_CYCLE_GIVEN] != 0 else min(20, n)
    var max_restarts = q[unsafe_offset=_Q_MAX_RESTARTS]
    if m <= 0:
        raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: argument 'restart_every_m' must be "
            + "positive.")
    if max_restarts <= 0:
        raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: argument 'max_restarts' must be "
            + "positive.")
    var a_given = _square(who, String("A"), a, q, _A_A, _Q_A_DTYPE, _Q_A_RANK, n, String("b has ") + String(n) + " elements")
    if not (f[unsafe_offset=_F_ATOL] >= 0.0):
        raise Error("ValueError: 'mojolearn.sparse.linalg.funm_multiply_krylov' called with invalid `atol`; if set, "
            + "`atol` must be a real, non-negative number.")
    var atol = Float32(f[unsafe_offset=_F_ATOL])
    var rtol = Float32(f[unsafe_offset=_F_RTOL])
    var t = Float32(f[unsafe_offset=_F_T])
    if not (abs(rtol) <= Float32.MAX) or not (abs(t) <= Float32.MAX):
        raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: t and rtol must be finite numbers")
    if n == 0:
        # an empty b is its own answer (SciPy: norm(b) is 0)
        _ = fields.alloc(0, [0])
        return
    max_restarts = min(max_restarts, n // m + 1)
    if m + 1 > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: a basis of restart_every_m + 1 = "
            + String(m + 1) + " vectors of " + String(n) + " elements passes 2^31 - 1 elements; pass a smaller "
            + "restart_every_m")
    if m * max_restarts > _DENSE_MAX:
        raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: restart_every_m * max_restarts = "
            + String(m * max_restarts) + " is the order of the dense matrix whose function is taken, at most 46340; "
            + "pass fewer restarts")
    var held = List[Float32]()  # b's float32 words when they are not the caller's own
    var start = _vector[DEVICE](who, String("b"), b, b_there, n, held)
    var matrix = SolveMatrix[DEVICE](a_given.address, a_given.dtype, n, n, who)
    _ = matrix.norm(who)  # every entry finite
    # y stays where the call was lent an array; a float64 b's is widened on the host
    var answers = LentAnswers((b_there or matrix.there()) and b.dtype != FN_F64)
    var ask = FunmAsk(n, start^, word, q[unsafe_offset=_Q_ASSUME] != 0, t, atol, rtol, m, max_restarts,
                      a[unsafe_offset=SB_FN_LIN], a[unsafe_offset=SB_FN_XD], a[unsafe_offset=SB_FN_PKPD])
    var sizes = funm_krylov_sizes(n, m)
    var dst = KrylovWords(answers.alloc(fields, 0, [n]), answers.there)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ops = KrylovDeviceOps(ctx, KrylovMatrices.of(matrix.csr()), sizes, funm_krylov_basis(m))
        funm_krylov(ops, ask, dst)
        if answers.there:
            ctx.synchronize()  # y is complete
        _ = ops^
    else:
        var ops = KrylovHostOps(KrylovMatrices.of(matrix.csr()), sizes)
        funm_krylov(ops, ask, dst)
        _ = ops^
    answers.give(fields)
    matrix.keep()  # read through its addresses above
    _ = len(a_given.desc)
    _ = len(held)
    if b.dtype == FN_F64:
        _widen(fields, 1)


def _fields(operation: Int) -> FnResult:
    """The answer's fields by name, in SciPy's order."""
    var names = List[String]()
    var dtypes = List[Int]()
    if operation == SB_OP_LOBPCG:
        names = [String("w"), String("v"), String("lambdaHistory"), String("ResidualNormsHistory")]
        dtypes = [FN_F32, FN_F32, FN_F32, FN_F32]
    else:
        names = [String("y")]
        dtypes = [FN_F32]
    return FnResult(names^, dtypes^)


def sparse_block_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.linalg.block.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SB_FN_ADDRESSES or np != SB_FN_INTS or nf != SB_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.sparse.linalg block entry: the request layout differs")
        if operation < 0 or operation >= SB_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg block entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var fields = _fields(operation)
        if operation == SB_OP_LOBPCG:
            _lobpcg[DEVICE](a, q, f, fields)
        else:
            _funm[DEVICE](a, q, f, fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
