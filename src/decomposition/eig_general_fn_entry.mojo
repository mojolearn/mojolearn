# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF `linalg.eig`, `eigvals`, `schur` AND `hessenberg` (lane w729, 2026-12-23; section E of
docs/plans/OPEN_WORK_0.9.2.md): the table "mojolearn.linalg.eig.v1", one Python-free `NativeDescriptorCall` per column
(`linalg_eig_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU; decomposition/
function_rows_eig_general.mojo names the instance of the column). core/schema/functions/linalg.json describes the four
public functions over the operations below; the work is decomposition/eig_general_run.mojo's.

Searched before adding: linalg.eigh / eigvalsh take a symmetric matrix (one triangle is read, the eigenvalues are real);
no public name, and no body in src/, solved a general matrix or answered its Hessenberg or Schur form. SciPy has the
four names, and eigvals is eig without vectors: one body here.

THE OPERATIONS: 0 eig, 1 eigvals, 2 schur, 3 hessenberg.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (GE_FN_ADDRESSES): 0 a, 1 b (float32 words, C order; 0: not given)
  ints (GE_FN_INTS): 0 a's rank, 1 .. 8 its extents, 9 b's rank, 10 .. 17 its extents, 18 left, 19 right, 20
    check_finite, 21 homogeneous_eigvals, 22 calc_q, 23 output's code (0 real, 1 complex), 24 sort's code (0 None, 1
    'lhp', 2 'rhp', 3 'iuc', 4 'ouc': decomposition/schur_order_cells.mojo SO_*), 25 and 26 a's and b's dtype words, read
    for their device bit alone (lane w910a: an array on the device is read there and every answer but sdim stays there)
  floats (GE_FN_FLOATS): none
THE RESULT: a RESULT this entry mints.
  eig       w (complex64: the stack's extents then (M,), or (2, M) when homogeneous), vl with left, vr with right
            ((M, M); float32 when every eigenvalue of the call is real, else complex64, as SciPy answers them)
  eigvals   w
  schur     T, Z (complex64 with output 'complex'), and sdim with sort (int64, the stack's extents)
  hessenberg H, and Q with calc_q

SciPy 1.18's order of checks, kept (scipy/linalg/_decomp.py eig, hessenberg; _decomp_schur.py schur): eig: finite, then
square, then b the same way and of a's shape; schur and hessenberg: the stack's zero-size refusal
(`_apply_over_batch`), finite, then square; the empty matrix's empty answers. THE DIFFERENCES are in the docstrings:
float32 results; the eigenvalues in the order of the Schur form's diagonal; the eigenvectors' phase fixed; a function
as sort refused; an infinity or NaN refused even with check_finite=False (the iteration has no answer for it).

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnResult, fn_shape_text, FN_F32, FN_C64, FN_I64, FnIntPtr
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_marks
from core.device_write import on_device
from core.host_finite_scan import host_all_finite_f32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from decomposition.eig_general_run import GeRun, ge_run_device, ge_run_host
from decomposition.qz_run import gq_run_device, gq_run_host
from decomposition.tridiag_fn_run import TD_CTX_SLOT

comptime GE_FN_ABI = "mojolearn.linalg.eig.v1"
comptime GE_FN_OPERATION_COUNT = 4
comptime GE_FN_OPERATIONS = "0 eig -;1 eigvals -;2 schur -;3 hessenberg -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime GE_FN_ADDRESSES = 2
comptime GE_FN_INTS = 27
comptime GE_FN_FLOATS = 0

comptime GE_OP_EIG = 0
comptime GE_OP_EIGVALS = 1
comptime GE_OP_SCHUR = 2
comptime GE_OP_HESSENBERG = 3

comptime _A_A = 0
comptime _A_B = 1
comptime _Q_A_RANK = 0
comptime _Q_B_RANK = 9
comptime _Q_LEFT = 18
comptime _Q_RIGHT = 19
comptime _Q_CHECK_FINITE = 20
comptime _Q_HOMOGENEOUS = 21
comptime _Q_CALC_Q = 22
comptime _Q_OUTPUT = 23
comptime _Q_SORT = 24
comptime _Q_A_DTYPE = 25
comptime _Q_B_DTYPE = 26

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _FINITE_TEXT = "ValueError: array must not contain infs or NaNs"


def _dims(q: FnIntPtr, at: Int) raises -> List[Int]:
    """The shape at ints `at` .. (rank, then the extents); an empty array lent with a NULL address keeps it."""
    var rank = q[unsafe_offset=at]
    if rank < 0 or rank > 8:
        raise Error("RuntimeError: mojolearn.linalg eig entry: the request gives an array of rank " + String(rank))
    var dims = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[unsafe_offset=at + 1 + k])
    return dims^


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
        n *= dims[k]
    return n


def _finite(address: Int, count: Int, there: Bool) raises -> Bool:
    if there and count > 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            return (lent_marks(process_ctx[TD_CTX_SLOT](), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    return count == 0 or host_all_finite_f32(_F32P(unsafe_from_address=address), count)


def _square(dims: List[Int]) -> Bool:
    var nd = len(dims)
    return nd >= 2 and dims[nd - 1] == dims[nd - 2]


def _not_finite(who: String, name: String) -> Error:
    return Error("ValueError: " + who + ": " + name + " must be finite (check_finite=False skips SciPy's check, whose "
        + "LAPACK answer is then undefined; this library refuses instead)")


def _admit_b(who: String, a_dims: List[Int], a: FnIntPtr, q: FnIntPtr) raises:
    """b given: SciPy's checks of it (finite, square, of a's shape)."""
    var dims = _dims(q, _Q_B_RANK)
    var finite = _finite(a[unsafe_offset=_A_B], _count(dims), on_device(q[unsafe_offset=_Q_B_DTYPE]))
    if not finite and q[unsafe_offset=_Q_CHECK_FINITE] != 0:
        raise Error(_FINITE_TEXT)
    if not _square(dims):
        raise Error("ValueError: expected square matrix")
    var same = len(dims) == len(a_dims)
    if same:
        for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
            if dims[k] != a_dims[k]:
                same = False
    if not same:
        raise Error("ValueError: a and b must have the same shape")
    if not finite:
        raise _not_finite(who, String("b"))


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var dims = _dims(q, _Q_A_RANK)
    var nd = len(dims)
    var count = _count(dims)
    var eigen = operation == GE_OP_EIG or operation == GE_OP_EIGVALS
    var who = String("mojolearn.linalg.eig")
    if operation == GE_OP_EIGVALS:
        who = String("mojolearn.linalg.eigvals")
    elif operation == GE_OP_SCHUR:
        who = String("mojolearn.linalg.schur")
    elif operation == GE_OP_HESSENBERG:
        who = String("mojolearn.linalg.hessenberg")
    var run = GeRun()
    var items = 1
    for k in range(nd - 2):  # small-loop(the stack's axes: at most 6)
        run.batch.append(dims[k])
        items *= dims[k]
    if not eigen and items == 0:
        # SciPy's _apply_over_batch
        var leaf = String("schur") if operation == GE_OP_SCHUR else String("hessenberg")
        raise Error("ValueError: `" + leaf + "` does not support zero-size batches.")
    if on_device(q[unsafe_offset=_Q_A_DTYPE]):
        run.there = 1
    var finite = _finite(a[unsafe_offset=_A_A], count, run.there != 0)
    if not finite and q[unsafe_offset=_Q_CHECK_FINITE] != 0:
        raise Error(_FINITE_TEXT)
    if not _square(dims):
        if eigen:
            raise Error("ValueError: Expected a square matrix or a batch of square matrices. Got a.shape = "
                + fn_shape_text(dims))
        raise Error("ValueError: expected square matrix")
    var n = dims[nd - 1]
    var generalized = eigen and (a[unsafe_offset=_A_B] != 0 or q[unsafe_offset=_Q_B_RANK] > 0)
    if generalized:
        _admit_b(who, dims, a, q)
        run.b = a[unsafe_offset=_A_B]
        if on_device(q[unsafe_offset=_Q_B_DTYPE]):
            run.there |= 2
    if not finite:
        raise _not_finite(who, String("a"))
    run.nb = items
    run.n = n
    run.a = a[unsafe_offset=_A_A]
    run.eigen = eigen
    run.schur = operation != GE_OP_HESSENBERG
    if operation == GE_OP_EIG:
        run.left = q[unsafe_offset=_Q_LEFT] != 0
        run.right = q[unsafe_offset=_Q_RIGHT] != 0
    run.homogeneous = eigen and q[unsafe_offset=_Q_HOMOGENEOUS] != 0
    run.wantt = operation == GE_OP_SCHUR or run.left or run.right
    run.wantz = run.wantt or (operation == GE_OP_HESSENBERG and q[unsafe_offset=_Q_CALC_Q] != 0)
    var names: List[String] = [String("w"), String("vl"), String("vr")]
    var dtypes: List[Int] = [FN_C64, FN_C64, FN_C64]
    if operation == GE_OP_SCHUR:
        run.sort = q[unsafe_offset=_Q_SORT]
        run.complex = q[unsafe_offset=_Q_OUTPUT] != 0
        var form = FN_C64 if run.complex else FN_F32
        names = [String("T"), String("Z"), String("sdim")]
        dtypes = [form, form, FN_I64]
    elif operation == GE_OP_HESSENBERG:
        names = [String("H"), String("Q")]
        dtypes = [FN_F32, FN_F32]
    var fields = FnResult(names^, dtypes^)
    if count == 0:
        _empty(run, fields)
    else:
        comptime if DEVICE:
            if generalized:
                gq_run_device(run, fields)
            else:
                ge_run_device(run, fields)
        else:
            if generalized:
                gq_run_host(run, fields)
            else:
                ge_run_host(run, fields)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _empty(run: GeRun, mut fields: FnResult) raises:
    """The answers of an a holding no element (SciPy's: every array empty, the vectors real)."""
    var square = run.batch.copy()
    square.append(run.n)
    square.append(run.n)
    if not run.eigen:
        _ = fields.alloc(0, square)
        if run.wantz:
            _ = fields.alloc(1, square)
        if run.sort != 0:
            # no eigenvalue meets the condition, in any matrix of the stack
            var sdim = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(2, run.batch))
            for b in range(run.nb):  # small-loop(the stack's matrices: one word each)
                sdim[unsafe_offset=b] = Int64(0)
        return
    var values = run.batch.copy()
    if run.homogeneous:
        values.append(2)
    values.append(run.n)
    _ = fields.alloc(0, values)
    fields.dtypes[1] = FN_F32
    fields.dtypes[2] = FN_F32
    if run.left:
        _ = fields.alloc(1, square)
    if run.right:
        _ = fields.alloc(2, square)


def linalg_eig_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.linalg.eig.v1" on the column DEVICE names (module note)."""
    try:
        if na != GE_FN_ADDRESSES or np != GE_FN_INTS or nf != GE_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.linalg eig entry: the request layout differs")
        if operation < 0 or operation >= GE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.linalg eig entry: unknown operation " + String(operation)
                + " (of eig eigvals schur hessenberg)")
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
