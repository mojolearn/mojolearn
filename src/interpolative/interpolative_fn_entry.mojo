# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF linalg.interpolative (lane w1236, 2026-12-31): the table "mojolearn.linalg.interpolative.v1", one
`NativeDescriptorCall` per column (`interpolative_fn_v1[DEVICE]`; interpolative/function_rows_interpolative.mojo names the instance
of the column). core/schema/functions/linalg_interpolative.json describes the public functions over the operations below; the
work is interpolative/decompose.mojo's and norm_estimate.mojo's.

THE OPERATIONS: 0 interp_decomp, 1 reconstruct_matrix_from_id, 2 reconstruct_interp_matrix, 3 reconstruct_skel_matrix, 4
id_to_svd, 5 svd, 6 estimate_spectral_norm, 7 estimate_spectral_norm_diff, 8 estimate_rank.
THE REQUEST is the linalg table's own layout (gemm/linalg_fn_entry.mojo THE REQUEST), whose helpers and kit are called:
  arrays  0 A or B, a float32 or complex64 matrix or (A alone) the uint32 words of a linear operator (operators/words.mojo),
          1 proj, or the second matrix of 7, 2 idx, int64
  ints    0 rand, 1 the seed, 2 a seed is given, 3 its, 4 k
  floats  0 eps_or_k, or eps
THE RESULT: a RESULT this entry mints.

AN ARRAY LENT ON THE DEVICE is read where it lies, and the call's matrices stay there; k, idx, the rank and a norm are host fields.

CARE: once per call; the loops are over idx, one index a column. No state: a second binary compiling this file holds nothing."""
from std.math import isfinite
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_C64, FN_F32, FN_I64, FN_U32, fn_lent
from core.lent_call import LentCall, lent_inputs
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.result_words import result_bytes
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.tensor_view import shape_text
from decomposition.planar_kit import KitPair, MxIntPtr, StackOut, mx_beside, mx_mul, mx_operand
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_CALL, LINALG_FN_DTYPE0, LINALG_FN_FLOATS, LINALG_FN_IN0, LINALG_FN_INTS, LINALG_FN_OWN_WORDS,
    _finite_or_refuse, _kit, _lent_call, linalg_fn_count, linalg_fn_field, linalg_fn_mint, linalg_fn_own_words, linalg_fn_shape,
)
from interpolative.decompose import (
    IpFound, IpSource, ip_chosen, ip_columns, ip_decomposed, ip_factors, ip_inverse, ip_pairs, ip_qr, ip_refused,
)
from interpolative.norm_estimate import ip_spectral_norm
from operators.words import OW_BOTH, operator_admit
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, I32_MAX, LinKit

comptime IF_ABI = "mojolearn.linalg.interpolative.v1"
comptime IF_OPERATION_COUNT = 9
comptime IF_OPERATIONS = "0 interp_decomp -;1 reconstruct_matrix_from_id -;2 reconstruct_interp_matrix -;3 reconstruct_skel_matrix -;4 id_to_svd -;5 svd -;6 estimate_spectral_norm -;7 estimate_spectral_norm_diff -;8 estimate_rank -"  # (the operations as text: tools/ops/check_hand_numbers.py)

comptime IF_DECOMP = 0
comptime IF_MATRIX = 1
comptime IF_INTERP = 2
comptime IF_SKEL = 3
comptime IF_ID_TO_SVD = 4
comptime IF_SVD = 5
comptime IF_NORM = 6
comptime IF_NORM_DIFF = 7
comptime IF_RANK = 8

comptime _A = 0
comptime _PROJ = 1
comptime _IDX = 2
comptime _Q_RAND = 0
comptime _Q_SEED = 1
comptime _Q_SEED_GIVEN = 2
comptime _Q_ITS = 3
comptime _Q_K = 4

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _name_of(operation: Int) -> String:
    var names: List[String] = [
        String("interp_decomp"), String("reconstruct_matrix_from_id"), String("reconstruct_interp_matrix"),
        String("reconstruct_skel_matrix"), String("id_to_svd"), String("svd"), String("estimate_spectral_norm"),
        String("estimate_spectral_norm_diff"), String("estimate_rank"),
    ]
    return names[operation].copy()


# ---------------------------------------------------------------- the arguments


@always_inline
def _dtype(q: MxIntPtr, which: Int) -> Int:
    return q[unsafe_offset=LINALG_FN_DTYPE0 + which] & ~DEVICE_ARRAY_BIT


@always_inline
def _lies(a: MxIntPtr, which: Int) -> Bool:
    """Input `which` lies on the device."""
    return a[unsafe_offset=LINALG_FN_CALL] != 0 and _lent_call(a)[].lies(which)


def _extents(a: MxIntPtr, which: Int, name: String, who: String) raises -> List[Int]:
    """The two extents of matrix argument `which`, any of which may be 0."""
    var shape = linalg_fn_shape(a, which)
    if len(shape) != 2:
        raise ip_refused(who, name + " must be a 2-D array, got shape " + shape_text(shape))
    return shape^


def _loaded(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, cols: Int) raises -> KitPair:
    """Matrix argument `which`, of an element or more, on the kit; a NaN or an infinity is refused."""
    var at = a[unsafe_offset=LINALG_FN_IN0 + which]
    if _dtype(q, which) == FN_C64:
        _finite_or_refuse(a, which, 2 * rows * cols)
        return mx_operand[True](kit, at, rows, cols, _lies(a, which))
    _finite_or_refuse(a, which, rows * cols)
    return mx_operand[False](kit, at, rows, cols, _lies(a, which))


def _source[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, name: String,
                          who: String) raises -> IpSource[DEVICE]:
    """The matrix or linear operator of argument `which`."""
    if _dtype(q, which) == FN_U32:
        var shape = linalg_fn_shape(a, which)
        if len(shape) != 1:
            raise Error("TypeError: mojolearn.linalg.interpolative." + who + ": " + name + " is a uint32 array of shape "
                + shape_text(shape) + "; it is a real or complex matrix or a LinearOperator")
        var view = operator_admit(a[unsafe_offset=LINALG_FN_IN0 + which], shape[0], who, name)
        if view.ways & OW_BOTH != OW_BOTH:
            raise ip_refused(who, "the products with " + name + " and with its transpose are asked, and this LinearOperator has only "
                + "one of the two: make it with LinearOperator(shape, matvec, rmatvec)")
        return IpSource[DEVICE](view, who)
    var shape = _extents(a, which, name, who)
    if shape[0] < 1 or shape[1] < 1:
        raise ip_refused(who, name + " must have at least one row and one column, got shape " + shape_text(shape))
    var x = _loaded(a, q, kit, which, shape[0], shape[1])
    return IpSource[DEVICE](shape[0], shape[1], x^, who)


def _columns_fit(n: Int, who: String) raises:
    if n >= F32_INDEX_MAX:
        raise ip_refused(who, "a matrix of fewer than 16777216 columns is taken, got " + String(n))


def _asked(value: Float64, small: Int, who: String, mut eps: Float64) raises -> Int:
    """eps_or_k: the rank, or -1 and `eps`."""
    if not isfinite(value) or value < 0.0:
        raise ip_refused(who, "eps_or_k is a relative precision from 0 to below 1, or a rank of at least 1; got " + String(value))
    if value < 1.0:
        eps = value
        return -1
    if value >= Float64(small + 1):
        raise ip_refused(who, "eps_or_k asks for rank " + String(value) + ", and the matrix has " + String(small)
            + " rows or columns")
    return Int(value)


def _seed(q: MxIntPtr, who: String) raises -> UInt64:
    if q[unsafe_offset=_Q_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.linalg.interpolative.") + who)
    return UInt64(q[unsafe_offset=_Q_SEED])


def _places(a: MxIntPtr, n: Int, whole: Bool, count: Int, who: String) raises -> List[Int32]:
    """idx, whose numbers name columns 0 .. n - 1: `count` of them, or (whole False) its first `count`. whole: each column
    once."""
    var shape = linalg_fn_shape(a, _IDX)
    if len(shape) != 1:
        raise ip_refused(who, "idx must be a 1-D array, got shape " + shape_text(shape))
    if shape[0] < count or (whole and shape[0] != count):
        raise ip_refused(who, "idx has " + String(shape[0]) + " numbers, and "
            + (String("") if whole else String("at least ")) + String(count) + " are taken here")
    var places = List[Int32](capacity=count)
    if count == 0:
        return places^
    var given = fn_lent[DType.int64](a[unsafe_offset=LINALG_FN_IN0 + _IDX], count)
    var seen = List[Bool](length=n if whole else 0, fill=False)
    for t in range(count):  # admission: idx, one number a column
        var c = Int(given[t])
        if c < 0 or c >= n:
            raise Error("IndexError: mojolearn.linalg.interpolative." + who + ": idx names column " + String(c) + " of a matrix of "
                + String(n))
        if whole:
            if seen[c]:
                raise ip_refused(who, "idx names column " + String(c) + " twice; it is an order of the columns")
            seen[c] = True
        places.append(Int32(c))
    return places^


# ---------------------------------------------------------------- the fields


def _field(a: MxIntPtr, mut kit: LinKit, var name: String, shape: List[Int], x: KitPair, complex: Bool) raises:
    """The field `name` of the matrix x's words, by rows: complex64 where the call's arrays are, on the device where one was lent
    there. x is not read where the field has no element."""
    var out_field = StackOut(a, name^, shape, complex)
    if linalg_fn_count(shape) > 0:
        var words = ip_pairs(kit, x) if complex else x.re
        out_field.put(kit, words, 0)
    out_field.end(a)


def _whole_field(a: MxIntPtr, var name: String, shape: List[Int], words: List[Int64]) raises:
    linalg_fn_field(a, name^, FN_I64, shape, result_bytes(words.unsafe_ptr(), len(words)))


def _factor_fields[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, found: IpFound, m: Int, n: Int, complex: Bool,
                                 mut held: List[Planar]) raises:
    """U, S and V of a decomposition."""
    var k = found.k
    var none = KitPair(-1, -1)
    if k == 0:
        _field(a, kit, String("U"), [m, 0], none, complex)
        _field(a, kit, String("S"), [0], none, False)
        _field(a, kit, String("V"), [n, 0], none, complex)
        return
    var made = ip_factors[DEVICE](a, kit, found, n, held)
    _field(a, kit, String("U"), [m, k], made.u, complex)
    _field(a, kit, String("S"), [k], KitPair(made.s, -1), False)
    _field(a, kit, String("V"), [n, k], made.v, complex)


# ---------------------------------------------------------------- the functions


def _decomposed[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, who: String,
                              mut held: List[Planar]) raises:
    """interp_decomp, svd and estimate_rank."""
    var src = _source[DEVICE](a, q, kit, _A, String("A"), who)
    _columns_fit(src.cols, who)
    var complex = _dtype(q, _A) == FN_C64
    var eps = 0.0
    var rank = -1
    var value = f[unsafe_offset=0]
    if operation == IF_RANK:
        if not (value >= 0.0 and value < 1.0):
            raise ip_refused(who, "eps is a relative precision from 0 to below 1, got " + String(value))
        eps = value
    else:
        rank = _asked(value, min(src.rows, src.cols), who, eps)
    var rand = operation == IF_RANK or q[unsafe_offset=_Q_RAND] != 0
    var seed = _seed(q, who)
    if operation == IF_RANK:
        var k = 0
        _ = ip_chosen[DEVICE](kit, src, eps, rank, rand, seed, k)
        _whole_field(a, String("rank"), List[Int](), [Int64(k)])
        return
    var found = ip_decomposed[DEVICE](a, kit, src, eps, rank, rand, seed, held)
    var m = src.rows
    var n = src.cols
    if operation == IF_SVD:
        _factor_fields[DEVICE](a, kit, found, m, n, complex, held)
        return
    var k = found.k
    if rank < 0:
        _whole_field(a, String("k"), List[Int](), [Int64(k)])
    var idx = List[Int64](capacity=n)
    for t in range(n):  # small-loop(one index a column, packing the answer)
        idx.append(Int64(found.order[t]))
    _whole_field(a, String("idx"), [n], idx)
    _field(a, kit, String("proj"), [k, n - k], found.proj, complex)


def _rebuilt[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, who: String,
                           mut held: List[Planar]) raises:
    """reconstruct_matrix_from_id, reconstruct_interp_matrix and id_to_svd: what is made of B (m, k) and proj (k, n - k)."""
    var by = _extents(a, _PROJ, String("proj"), who)
    var k = by[0]
    var rest = by[1]
    var n = k + rest
    _columns_fit(n, who)
    if n < 1:
        raise ip_refused(who, "proj has shape " + shape_text(by) + ": the matrix has no column")
    var order = _places(a, n, True, n, who)
    var complex = _dtype(q, _PROJ) == FN_C64
    var proj = KitPair(-1, -1)
    if k > 0 and rest > 0:
        proj = _loaded(a, q, kit, _PROJ, k, rest)
    if operation == IF_INTERP:
        var none = KitPair(-1, -1)
        if k == 0:
            _field(a, kit, String("P"), [0, n], none, complex)
            return
        var line = KitPair(kit.eye(k, k), -1)
        if rest > 0:
            line = mx_beside(kit, line, proj)
        var made = ip_columns(kit, line, ip_inverse(order), 0, n)
        _field(a, kit, String("P"), [k, n], made, complex)
        return
    var shape = _extents(a, _A, String("B"), who)
    var m = shape[0]
    complex = complex or _dtype(q, _A) == FN_C64
    if shape[1] != k or m < 1:
        raise ip_refused(who, "B has shape " + shape_text(shape) + " and proj " + shape_text(by)
            + ": B has a row at least, and a column for each row of proj")
    if m > I32_MAX // n:
        raise ip_refused(who, "a matrix of shape (" + String(m) + ", " + String(n) + ") passes 2^31 - 1 elements")
    if operation == IF_MATRIX:
        if k == 0:
            _field(a, kit, String("A"), [m, n], KitPair(kit.zeros(m, n), -1), complex)
            return
        var skeleton = _loaded(a, q, kit, _A, m, k)
        var line = skeleton.copy()
        if rest > 0:
            var others = mx_mul(kit, skeleton, proj)
            line = mx_beside(kit, skeleton, others)
        var made = ip_columns(kit, line, ip_inverse(order), 0, n)
        _field(a, kit, String("A"), [m, n], made, complex)
        return
    if m < k:
        raise ip_refused(who, "B has shape " + shape_text(shape) + ": it holds k columns of a matrix of rank k or more, so it has "
            + "at least as many rows as columns")
    var found = IpFound(k, order^)
    if k > 0:
        var skeleton = _loaded(a, q, kit, _A, m, k)
        var r = KitPair(-1, -1)
        found.q = ip_qr[DEVICE](a, kit, skeleton, r, held)
        found.r = r^
        found.proj = proj^
    _factor_fields[DEVICE](a, kit, found, m, n, complex, held)


def _skeleton(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, who: String) raises:
    """reconstruct_skel_matrix: A[:, idx[:k]]."""
    var shape = _extents(a, _A, String("A"), who)
    var m = shape[0]
    var n = shape[1]
    var k = q[unsafe_offset=_Q_K]
    if m < 1 or n < 1:
        raise ip_refused(who, "A must have at least one row and one column, got shape " + shape_text(shape))
    _columns_fit(n, who)
    if k < 0 or k > n:
        raise ip_refused(who, "k is from 0 to A's " + String(n) + " columns, got " + String(k))
    var places = _places(a, n, False, k, who)
    var complex = _dtype(q, _A) == FN_C64
    var made = KitPair(-1, -1)
    if k > 0:
        var x = _loaded(a, q, kit, _A, m, n)
        made = ip_columns(kit, x, places, 0, k)
    _field(a, kit, String("B"), [m, k], made, complex)


def _norms[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, who: String) raises:
    """estimate_spectral_norm and estimate_spectral_norm_diff."""
    var first = _source[DEVICE](a, q, kit, _A, String("A"), who)
    var second = List[IpSource[DEVICE]]()
    if operation == IF_NORM_DIFF:
        second.append(_source[DEVICE](a, q, kit, _PROJ, String("B"), who))
        if second[0].rows != first.rows or second[0].cols != first.cols:
            raise ip_refused(who, "A has shape (" + String(first.rows) + ", " + String(first.cols) + ") and B ("
                + String(second[0].rows) + ", " + String(second[0].cols) + ")")
    var norm = ip_spectral_norm[DEVICE](a, kit, first, second, q[unsafe_offset=_Q_ITS], _seed(q, who), who)
    var words: List[Float32] = [norm]
    linalg_fn_field(a, String("norm"), FN_F32, List[Int](), result_bytes(words.unsafe_ptr(), 1))
    _ = len(words)  # read through its address by the copy above


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    var who = _name_of(operation)
    var held = List[Planar]()
    var kit = _kit(a)
    try:
        if operation == IF_DECOMP or operation == IF_SVD or operation == IF_RANK:
            _decomposed[DEVICE](operation, a, q, f, kit, who, held)
        elif operation == IF_SKEL:
            _skeleton(a, q, kit, who)
        elif operation == IF_NORM or operation == IF_NORM_DIFF:
            _norms[DEVICE](operation, a, q, kit, who)
        else:
            _rebuilt[DEVICE](operation, a, q, kit, who, held)
    finally:
        kit.close()
    _ = len(held)  # its words were read in place by the kit


def interpolative_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.linalg.interpolative.v1" on the column DEVICE names (module note)."""
    try:
        if (na != LINALG_FN_ADDRESSES or np != LINALG_FN_INTS or nf != LINALG_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.linalg.interpolative entry: the request layout differs")
        if operation < 0 or operation >= IF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.linalg.interpolative entry: unknown operation " + String(operation))
        var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var a = MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = MxIntPtr(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var there = lent_inputs(q[unsafe_offset=LINALG_FN_DTYPE0], q[unsafe_offset=LINALG_FN_DTYPE0 + 1],
                                a[unsafe_offset=LINALG_FN_IN0], a[unsafe_offset=LINALG_FN_IN0 + 1])
        if there != 0:
            var call = LentCall(there)
            a[unsafe_offset=LINALG_FN_CALL] = Int(MutPointer(to=call))
            _run[DEVICE](operation, a, q, f)
            call.give(fields)
        else:
            _run[DEVICE](operation, a, q, f)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own` by the operation above
        _ = len(own)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
