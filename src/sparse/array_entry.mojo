# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE SPARSE MATRIX TYPES (lane w1238, 2026-12-31): the table "mojolearn.sparse.arrays.v1", one entry per column
(`sparse_arrays_fn_v1[DEVICE]`; sparse/function_rows_sparse_arrays.mojo names the column's). core/schema/functions/sparse_arrays.json
describes the functions, and the classes csr_array, csc_array, coo_array, bsr_array, dia_array, dok_array and lil_array (and the
_matrix spellings) whose methods they are.

A MATRIX IS ITS ARRAYS: data, shape and, by its format, indices and indptr (csr, csc, bsr, lil), row and col (coo, dok) or offsets (dia).
dok and lil are the two forms a matrix is built in: a dok one holds coo arrays sorted by place, a lil one csr's.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (AF_ADDRESSES): 0 data, 1 indices, 2 indptr, 3 row, 4 col, 5 offsets (int32), 6 shape (int64); 7 the other matrix, a sparse
    descriptor or a dense array; 8 x (the dense block, the numbers to multiply by or to set); 9 rows, 10 columns (int64, or int32 on the
    device); 11 arg1's list; 12 y (the block's gradient, or the gradient of a product's stored numbers), 13, 14 that product's indices
    and indptr (int32); 15 blocksize; 16 the new shape (int64)
  ints (AF_INTS): 0 the format (SP_*), 1 data's dtype, 2 its rank, 3 .. 10 extents, 11 .. 16 the counts of addresses 1 .. 6; 17 the other's
    dtype word, 18, 19 its rows and columns; 20 x's dtype, 21 its rank, 22 .. 29 extents; 30 y's dtype, 31 its rank, 32 .. 39 extents;
    40, 41 the counts of 13 and 14; 42 the dtype asked for (its code + 1; 0: none); 43 k; 44 the axis, 45 given; 46 blocksize's count;
    47 which of an operation's forms; 48 the transpose is meant; 49 the format to make; 50 the new shape's count; 51 whether a copy is
    asked for, met by every answer; 52 rows' rank, 53 .. 60 extents; 61 columns' rank, 62 .. 69 extents; 70 .. 75 the dtype words of
    indices, indptr, row, col, rows and columns; 76 the other's rank, 77 .. 84 its extents, where it may be a number; 85, 86 the dtype
    words of 13 and 14; 87 whether a greatest or least is of the numbers stored alone
  floats: 0 a power's exponent
THE RESULT: a matrix by its arrays (`_give`), a dense array or a number.

ON THE DEVICE (audit w1238a) every operation reads the arrays a session has there, those of either matrix, the block, the numbers and
the positions, and then leaves every array of its answer there. What is the host's always: the shape and the count of an answer, the
offsets of a dia matrix (one a diagonal), blocksize. What comes home: the counts a plan needs, the verdict on the places, a number a
matrix is compared with, and M and N or offsets given as tensors inside arg1. Once per call; no state."""
from std.math import floor
from std.memory import bitcast
from core.device_lent import LentAnswers, lent_home, on_device_array, words_home
from core.device_write import on_device
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FnArray, FnIntPtr, FnResult, field_i64, fields_mint, fn_array, fn_floats, fn_ints, fn_lent,
    fn_numbers, fn_shape_text,
)
from core.host_column import host_items
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray
from core.result_words import result_words
from formats.sparse_lent import LP_COL, LP_INDICES, LP_INDPTR, LP_ROW, Numbers
from formats.sparse_make_run import Entries, Made, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DENSE, SP_DIA, shape_checked
from formats.sparse_matrix import (
    _dtype_of, _entries, _form_kept, _index_field, _stored, data_field, lent_there, matrix_as_given, matrix_misfit, narrowed,
    numbers_field, numbers_given, place_field,
)
from formats.sparse_values import values_dtype_is_real, values_dtype_of, values_dtype_with, words_given
from sparse.array_body import (
    AR_ABS, AR_ADD, AR_COMPARE, AR_FUNCTION, AR_MAXIMUM, AR_MINIMUM, AR_MULTIPLY, AR_NEGATE, AR_POWER, AR_SIGN, AR_SUBTRACT, AR_WHOLE_POWER,
    num_holds,
)
from sparse.array_elementary import EL_CEIL, EL_FLOOR, EL_SIGN, EL_TRUNC, ELEMENTARY_COUNT
from sparse.array_product import product_f32, product_words, pull_f32, pull_words
from sparse.array_run import (
    AXIS_ALL, COMPARISONS, COUNT_NO, COUNT_NONZERO, COUNT_STORED, FOLD_MAX, FOLD_MIN, FOLD_SUM, Positions, arg_folded, compared_cells,
    compared_number, converted, dense, diagonal_of, extreme, extremes, folded, found, greatest_there, holds_of_zeros, joined, made_of, mapped, multiplied,
    multiplied_pull, nonzero_places, powered_below, recast_there, replaced, reshaped, sampled, scaled, taken, turned, with_numbers,
    without_zeros,
)

comptime AF_ABI = "mojolearn.sparse.arrays.v1"
comptime AF_ADDRESSES = 17
comptime AF_INTS = 88
comptime AF_FLOATS = 1

comptime AF_MAKE = 0
comptime AF_CONVERT = 1
comptime AF_ASTYPE = 2
comptime AF_TRANSPOSE = 3
comptime AF_TOARRAY = 4
comptime AF_DOT = 5
comptime AF_DOT_GRADIENT = 6
comptime AF_MATMUL = 7
comptime AF_MATMUL_GRADIENT = 8
comptime AF_JOIN = 9
comptime AF_SCALE = 10
comptime AF_MAP = 11
comptime AF_FOLD = 12
comptime AF_DIAGONAL = 13
comptime AF_TRACE = 14
comptime AF_NO_ZEROS = 15
comptime AF_NO_REPEATS = 16
comptime AF_SELECT = 17
comptime AF_VALUES_AT = 18
comptime AF_SET = 19
comptime AF_SETDIAG = 20
comptime AF_RESHAPE = 21
comptime AF_SAMPLE = 22
comptime AF_COMPARE = 23
comptime AF_ARG = 24
comptime AF_NONZERO = 25
comptime AF_FUNCTION = 26
comptime AF_OPERATION_COUNT = 27
#: (the operations as text: the generator's entry check and tools/ops/check_hand_numbers.py)
comptime AF_OPERATIONS = "0 array_csr -;1 array_tocsr -;2 array_astype -;3 array_transpose -;4 array_toarray -;5 array_dot -;6 array_dot_gradient -;7 array_matmul -;8 array_matmul_gradient -;9 array_add -;10 array_scale -;11 array_abs -;12 array_sum -;13 array_diagonal -;14 array_trace -;15 array_eliminate_zeros -;16 array_sum_duplicates -;17 array_select -;18 array_values_at -;19 array_set -;20 array_setdiag -;21 array_reshape -;22 array_sample -;23 array_compare -;24 array_argmax -;25 array_nonzero -;26 array_sin -"

comptime SP_DOK = 6
comptime SP_LIL = 7

comptime _A_OTHER = 7
comptime _A_X = 8
comptime _A_ROWS = 9
comptime _A_COLUMNS = 10
comptime _A_ARG1 = 11
comptime _A_Y = 12
comptime _A_Y_INDICES = 13
comptime _A_Y_INDPTR = 14
comptime _A_BLOCK = 15
comptime _A_NEW = 16
comptime _Q_OTHER = 17
comptime _Q_X = 20
comptime _Q_Y = 30
comptime _Q_Y_INDICES = 40
comptime _Q_Y_INDPTR = 41
comptime _Q_ASKED = 42
comptime _Q_K = 43
comptime _Q_AXIS = 44
comptime _Q_BLOCK = 46
comptime _Q_FORM = 47
comptime _Q_TURNED = 48
comptime _Q_TARGET = 49
comptime _Q_NEW = 50
comptime _Q_ROWS = 52
comptime _Q_COLUMNS = 61
comptime _Q_PLACES = 70  # the dtype words of indices, indptr, row and col
comptime _Q_ROWS_DTYPE = 74
comptime _Q_COLUMNS_DTYPE = 75
comptime _Q_OTHER_RANK = 76
comptime _Q_Y_PLACES = 85
comptime _Q_EXPLICIT = 87


def _named(format: Int) -> String:
    var names: List[String] = [String("csr"), String("csc"), String("coo"), String("dia"), String("bsr"), String(""), String("dok"),
                               String("lil")]
    return names[format] + "_array"


def _base(format: Int) -> Int:
    """The format whose arrays a matrix holds."""
    return SP_COO if format == SP_DOK else (SP_CSR if format == SP_LIL else format)


# ---------------------------------------------------------------- the matrices of a request


struct Held(Movable):
    """A matrix of the request: its places, its numbers as words of `dtype` where they were asked for, and as they were given."""
    var format: Int
    var made: Made
    var dtype: Int
    var data: FnArray
    var there: Bool

    def __init__(out self, format: Int, var made: Made, dtype: Int, var data: FnArray, there: Bool):
        self.format = format
        self.made = made^
        self.dtype = dtype
        self.data = data^
        self.there = there

    def real(self) -> Bool:
        return values_dtype_is_real(self.dtype)

    def numbers(mut self, dtype: Int) raises:
        """The numbers as words of `dtype`: read here, or by the plan where they lie on the device."""
        self.dtype = dtype
        self.made.dtype = dtype
        self.made.take_numbers(numbers_given(self.data, self.there, dtype))

    def taken_out(mut self) -> Made:
        """The matrix, moved out (AGENTS.md part 6: a field is transferred by a swap with an empty value)."""
        var made = Made(self.made.format, 0, 0)
        swap(made, self.made)
        return made^


def _index32(address: Int, count: Int) -> List[Int32]:
    var got = List[Int32]()
    got.extend(fn_lent[DType.int32](address, count))
    return got^


def _places_of(a: FnIntPtr, q: FnIntPtr, mut made: Made, part: Int, address: Int, count: Int, word: Int):
    """An array of places (LP_*) of the request: `word` the int that is its dtype word."""
    var n = q[unsafe_offset=count]
    if on_device(q[unsafe_offset=word]) and a[unsafe_offset=address] != 0 and n > 0:
        made.there.put(part, a[unsafe_offset=address], n)
        made.stays = True
        return
    made.put(part, _index32(a[unsafe_offset=address], n))


def _whole(a: FnIntPtr, q: FnIntPtr, address: Int, count: Int) -> List[Int]:
    """The few int64 numbers of a shape."""
    var got = List[Int]()
    var given = fn_lent[DType.int64](a[unsafe_offset=address], q[unsafe_offset=count])
    for k in range(len(given)):  # small-loop(a shape)
        got.append(Int(given[k]))
    return got^


def _two(shape: List[Int], who: String) raises:
    if len(shape) != 2:
        raise Error("ValueError: mojolearn.sparse." + who + ": shape is (rows, columns), got " + String(len(shape)) + " numbers; a matrix "
            + "here has two axes")
    shape_checked(who, shape[0], shape[1])


def _fits(mut made: Made, who: String) raises:
    var why = matrix_misfit(made)
    if why.byte_length() > 0:
        raise Error("ValueError: mojolearn.sparse." + who + ": the matrix holds " + why)


def _held(a: FnIntPtr, q: FnIntPtr, who: String) raises -> Held:
    """The matrix, its places checked against its shape. Its numbers are not read."""
    var format = q[unsafe_offset=0]
    var shape = _whole(a, q, 6, 16)
    _two(shape, who)
    var data = fn_array(a, q, 0, 2, 1)
    if a[unsafe_offset=0] == 0:  # (an array without a number may come without an address: its extents are read all the same)
        for k in range(max(0, min(q[unsafe_offset=2], 8))):  # small-loop(the array's axes: at most 8)
            data.dims.append(q[unsafe_offset=3 + k])
        data.dtype = q[unsafe_offset=1]
        if data.count() > 0:
            raise Error("ValueError: mojolearn.sparse." + who + ": the matrix comes without its numbers")
    var there = on_device_array(data)
    var made = Made(_base(format), shape[0], shape[1])
    made.stays = there
    made.data_shape = data.dims.copy()
    _places_of(a, q, made, LP_INDICES, 1, 11, _Q_PLACES)
    _places_of(a, q, made, LP_INDPTR, 2, 12, _Q_PLACES + 1)
    _places_of(a, q, made, LP_ROW, 3, 13, _Q_PLACES + 2)
    _places_of(a, q, made, LP_COL, 4, 14, _Q_PLACES + 3)
    made.offsets = _index32(a[unsafe_offset=5], q[unsafe_offset=15])
    _fits(made, who)
    var dtype = values_dtype_of(data.dtype & 255)
    made.dtype = dtype
    return Held(format, made^, dtype, data^, there)


def _read(a: FnIntPtr, q: FnIntPtr, who: String) raises -> Held:
    """`_held` with its numbers in their own dtype."""
    var h = _held(a, q, who)
    h.numbers(h.dtype)
    return h^


def _other(a: FnIntPtr, q: FnIntPtr) -> FnArray:
    """The other matrix: a csr, csc or coo one by the C interface's descriptor (another format comes as csr), or a dense array."""
    return FnArray(a[unsafe_offset=_A_OTHER], q[unsafe_offset=_Q_OTHER], [q[unsafe_offset=_Q_OTHER + 1], q[unsafe_offset=_Q_OTHER + 2]])


def _other_any(a: FnIntPtr, q: FnIntPtr) -> FnArray:
    """`_other` of a function whose second operand may be a number or a vector too: its extents by its rank, a sparse one's two."""
    var dims = List[Int]()
    for k in range(max(0, min(q[unsafe_offset=_Q_OTHER_RANK], 8))):  # small-loop(the array's axes: at most 8)
        dims.append(q[unsafe_offset=_Q_OTHER_RANK + 1 + k])
    return FnArray(a[unsafe_offset=_A_OTHER], q[unsafe_offset=_Q_OTHER], dims^)


def _other_made(x: FnArray, dtype: Int, who: String) raises -> Made:
    """It in its own form, its numbers as `dtype`; of a dense one the numbers that are not zero, by rows, and of a sparse one whose
    arrays the core has to convert its entries in stored order, as a coo matrix."""
    if lent_there(x) or ((x.dtype & MEMBER_LAYOUT_SPARSE) != 0 and _form_kept(x)):
        return matrix_as_given(x, dtype, who)
    var e = _entries(x, dtype, who)
    var made = Made(SP_COO, e.rows, e.cols)
    made.dtype = dtype
    made.data_shape = [e.count()]
    swap(made.row, e.row)
    swap(made.col, e.col)
    swap(made.data, e.value)
    return made^


def _stay_with(mut made: Made, stays: Bool):
    """An operand of the call lies on the device: so does its answer."""
    made.stays = made.stays or stays


def _alike(x: Made, y: Made) raises:
    if x.rows != y.rows or x.cols != y.cols:
        raise Error("ValueError: inconsistent shapes: (" + String(x.rows) + ", " + String(x.cols) + ") and (" + String(y.rows) + ", "
            + String(y.cols) + ")")


def _chained(x: Made, y: Made) raises:
    if x.cols != y.rows:
        raise Error("ValueError: matmul: dimension mismatch: (" + String(x.rows) + ", " + String(x.cols) + ") and (" + String(y.rows)
            + ", " + String(y.cols) + ")")


# ---------------------------------------------------------------- the answers


def _give(var made: Made, dtype: Int, only: Int = -1) raises -> Int:
    """A matrix by its arrays; `only`: the arrays of that format alone, else every name, an array its format has not being empty."""
    var fields = List[ResultArray]()
    var shape: List[Int64] = [Int64(made.rows), Int64(made.cols)]
    fields.append(result_words("shape", shape))
    fields.append(field_i64("nnz", _stored(made)))
    fields.append(data_field(made, dtype, "data"))
    if only < 0 or only == SP_CSR or only == SP_CSC or only == SP_BSR:
        fields.append(place_field(made, LP_INDICES, "indices"))
        fields.append(place_field(made, LP_INDPTR, "indptr"))
    if only < 0 or only == SP_COO:
        fields.append(place_field(made, LP_ROW, "row"))
        fields.append(place_field(made, LP_COL, "col"))
    if only < 0 or only == SP_DIA:
        fields.append(_index_field("offsets", made.offsets))
    return fields_mint(fields^)


def _give_dense(var numbers: Numbers, shape: List[Int], dtype: Int, name: String) raises -> Int:
    var fields = List[ResultArray]()
    fields.append(numbers_field(numbers^, shape, dtype, name.copy()))
    return fields_mint(fields^)


def _as_type(var made: Made, format: Int, real: Bool) raises -> Made:
    """Arrays made in some format as the ones a matrix of type `format` holds."""
    if made.format == _base(format) and format != SP_DOK:
        return made^
    return converted(made, real, _base(format), format == SP_DOK)


# ---------------------------------------------------------------- making one


def _places(x: FnArray, who: String, name: String) raises -> List[Int32]:
    """An array of whole numbers a caller gives inside arg1, on the host: one on the device comes home, counted."""
    var dtype = x.dtype & 255
    if values_dtype_is_real(values_dtype_of(dtype)):
        raise Error("TypeError: mojolearn.sparse." + who + ": " + name + " must be whole numbers")
    var got = List[Int32]()
    var count = x.count() if x.address != 0 else 0
    var bad: Int
    if on_device(x.dtype) and count > 0:
        if dtype == FN_I32:
            return lent_home[DType.int32](x.address, count)
        var home = lent_home[DType.int64](x.address, count)
        bad = narrowed(words_given(Int(home.unsafe_ptr()), FN_I64, count, FN_I64), got)
        _ = len(home)  # read through its address above
    else:
        bad = narrowed(words_given(x.address, dtype, count, FN_I64), got)
    if bad >= 0:
        raise Error("ValueError: mojolearn.sparse." + who + ": a number in " + name + " does not fit an int32")
    return got^


def _put_places(mut made: Made, part: Int, x: FnArray, first: Int, count: Int, who: String, name: String) raises:
    """`count` of the whole numbers of `x`, from `first` on, as an array of places (LP_*): int32 ones stay on the device."""
    if on_device(x.dtype) and (x.dtype & 255) == FN_I32 and count > 0:
        made.there.put(part, x.address + 4 * first, count)
        made.stays = True
        return
    var values = _places(x, who, name)
    if first == 0 and count == len(values):
        made.put(part, values^)
        return
    var some = List[Int32]()
    some.extend(Span(values)[first : first + count])
    made.put(part, some^)


def _most(there: Int, count: Int, values: List[Int32]) raises -> Int:
    """One more than the greatest number of an array of places, `count` of them at device address `there` or the host's (0 there), 0
    for none."""
    if there != 0:
        return greatest_there(there, count) + 1
    var blocks = (len(values) + 65535) // 65536
    var each = List[Int](length=max(blocks, 1), fill=-1)

    def block(b: Int) {mut each, imm values}:
        for k in range(b * 65536, min((b + 1) * 65536, len(values))):  # the block's numbers
            each[b] = max(each[b], Int(values[k]))

    host_items(block, blocks, len(values))
    var most = -1
    for b in range(blocks):  # small-loop(a block of 65536 numbers)
        most = max(most, each[b])
    return most + 1


def _block_asked(a: FnIntPtr, q: FnIntPtr, who: String, rows: Int, cols: Int) raises -> Tuple[Int, Int]:
    """The block's shape asked for; (0, 0): the reference's estimate."""
    if a[unsafe_offset=_A_BLOCK] == 0:
        return (0, 0)
    var given = fn_numbers(a[unsafe_offset=_A_BLOCK], q[unsafe_offset=_Q_BLOCK])
    if len(given) != 2 or given[0] < 1 or given[1] < 1:
        raise Error("ValueError: invalid blocksize: two whole numbers of at least 1")
    if Float64(rows) % given[0] != 0 or Float64(cols) % given[1] != 0:
        raise Error("ValueError: invalid blocksize (" + String(Int(given[0])) + ", " + String(Int(given[1])) + ") for a matrix of shape ("
                    + String(rows) + ", " + String(cols) + ")")
    return (Int(given[0]), Int(given[1]))


def _asked(q: FnIntPtr, own: Int) -> Int:
    return own if q[unsafe_offset=_Q_ASKED] == 0 else q[unsafe_offset=_Q_ASKED] - 1


def _make(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """A type's constructor, by what arg1 is, as SciPy reads it: one matrix, dense or sparse; (M, N), an empty one; (data, (row, col));
    (data, indices, indptr); for a dia one (data, offsets)."""
    var format = q[unsafe_offset=_Q_TARGET]
    var base = _base(format)
    var who = _named(format)
    var items = fn_array_list(a[unsafe_offset=_A_ARG1])
    var shape = _whole(a, q, 6, 16)
    var shaped = a[unsafe_offset=6] != 0
    if shaped:
        _two(shape, who)
    if len(items) == 0 or len(items) > 3:
        raise Error("TypeError: mojolearn.sparse." + who + ": arg1 is a matrix, (M, N), (data, (row, col))"
            + (", (data, indices, indptr)" if base == SP_CSR or base == SP_CSC or base == SP_BSR else "")
            + (", (data, offsets)" if base == SP_DIA else ""))
    if len(items) == 1:
        var dtype = _asked(q, _dtype_of(items[0], who))
        var e = _entries(items[0], dtype, who)
        if shaped and (shape[0] != e.rows or shape[1] != e.cols):
            raise Error("ValueError: inconsistent shapes: (" + String(e.rows) + ", " + String(e.cols) + ") is given with shape ("
                + String(shape[0]) + ", " + String(shape[1]) + ")")
        var block = _block_asked(a, q, who, e.rows, e.cols)
        var real = e.real
        return _give(made_of(e^, base, real, format == SP_DOK, block[0], block[1]), dtype, base)
    if len(items) == 2 and items[0].rank() == 0 and items[1].rank() == 0:
        var extents = _places(items[0], who, String("(M, N)"))
        extents.extend(Span(_places(items[1], who, String("(M, N)"))))
        shape_checked(who, Int(extents[0]), Int(extents[1]))
        var dtype = _asked(q, FN_F64)
        var real = values_dtype_is_real(dtype)
        return _give(made_of(Entries(Int(extents[0]), Int(extents[1]), real), base, real, False), dtype, base)
    var there = on_device_array(items[0])
    var dtype = _asked(q, values_dtype_of(items[0].dtype & 255))
    var real = values_dtype_is_real(dtype)
    var made = Made(base, 0, 0)
    made.dtype = dtype
    made.stays = there
    made.data_shape = items[0].dims.copy()
    if items[0].address != 0:
        made.take_numbers(numbers_given(items[0], there, dtype))
    if len(items) == 2 and base == SP_DIA and items[1].rank() < 2:
        if not shaped:
            raise Error("ValueError: expected a shape argument")
        made.rows = shape[0]
        made.cols = shape[1]
        if len(made.data_shape) == 1:
            made.data_shape = [1, items[0].dims[0]]
        made.offsets = _places(items[1], who, String("offsets"))
        _fits(made, who)
        return _give_as_held(made^, dtype, SP_DIA)
    if len(items) == 2:
        if items[1].rank() != 2 or items[1].dims[0] != 2 or items[0].rank() != 1 or items[1].dims[1] != items[0].dims[0]:
            raise Error("ValueError: mojolearn.sparse." + who + ": arg1 is (data, (row, col)) with one row and one column for each number of "
                + "data; data has shape " + fn_shape_text(items[0].dims) + " and the second " + fn_shape_text(items[1].dims))
        var n = items[0].dims[0]
        made.format = SP_COO
        _put_places(made, LP_ROW, items[1], 0, n, who, String("(row, col)"))
        _put_places(made, LP_COL, items[1], n, n, who, String("(row, col)"))
        if not shaped and n == 0:
            raise Error("ValueError: cannot infer dimensions from zero sized index arrays")
        made.rows = shape[0] if shaped else _most(made.there.row, made.there.n_row, made.row)
        made.cols = shape[1] if shaped else _most(made.there.col, made.there.n_col, made.col)
        _fits(made, who)
        var block = _block_asked(a, q, who, made.rows, made.cols)
        if base == SP_COO and format != SP_DOK:
            return _give_as_held(made^, dtype, base)
        return _give(converted(made, real, base, format == SP_DOK, block[0], block[1]), dtype, base)
    if base != SP_CSR and base != SP_CSC and base != SP_BSR:
        raise Error("TypeError: mojolearn.sparse." + who + ": arg1 of three arrays is (data, indices, indptr), which csr, csc and bsr take")
    _put_places(made, LP_INDICES, items[1], 0, items[1].count(), who, String("indices"))
    _put_places(made, LP_INDPTR, items[2], 0, items[2].count(), who, String("indptr"))
    if base == SP_BSR and items[0].rank() != 3:
        raise Error("ValueError: mojolearn.sparse." + who + ": data is an array of blocks, (blocks, rows, columns)")
    var height = items[0].dims[1] if base == SP_BSR else 1
    var width = items[0].dims[2] if base == SP_BSR else 1
    var lines = (made.held(LP_INDPTR) - 1) * height
    if not shaped and lines < 0:
        raise Error("ValueError: unable to infer matrix dimensions")
    var across = 0 if shaped else _most(made.there.indices, made.there.n_indices, made.indices) * width
    made.rows = shape[0] if shaped else (across if base == SP_CSC else lines)
    made.cols = shape[1] if shaped else (lines if base == SP_CSC else across)
    _fits(made, who)
    if base == SP_BSR:
        return _give_as_held(made^, dtype, base)
    return _give(converted(made, real, base), dtype, base)


def _give_as_held(var made: Made, dtype: Int, only: Int = -1) raises -> Int:
    """`_give` of a matrix whose arrays are the caller's: numbers that lie on the device in another dtype are made anew there."""
    if made.there.data != 0 and made.there.given != dtype:
        return _give(recast_there(made), dtype, only)
    return _give(made^, dtype, only)


def _convert(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """Another format; form 1: every name of a matrix' arrays (`asformat`, whose format is a value)."""
    var format = q[unsafe_offset=_Q_TARGET]
    var base = _base(format)
    var h = _read(a, q, String("to") + String(_named(format)[byte=0:3]))
    var block = _block_asked(a, q, _named(format), h.made.rows, h.made.cols)
    var only = -1 if q[unsafe_offset=_Q_FORM] == 1 else base
    if h.made.format == base and block[0] == 0 and format != SP_DOK:
        return _give(h.taken_out(), h.dtype, only)
    return _give(converted(h.made, h.real(), base, format == SP_DOK, block[0], block[1]), h.dtype, only)


# ---------------------------------------------------------------- products


def _block_of(x: FnArray, lines: Int, who: String) raises -> Int:
    """How many vectors a dense block of `lines` rows holds."""
    if (x.rank() != 1 and x.rank() != 2) or x.dims[0] != lines:
        raise Error("ValueError: mojolearn.sparse." + who + ": dimension mismatch: the product takes " + String(lines)
            + " numbers, or a block of that many rows; it is given shape " + fn_shape_text(x.dims))
    return x.dims[1] if x.rank() == 2 else 1


def _dot[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """A X, or A' X."""
    var who = String("dot")
    var h = _held(a, q, who)
    var is_turned = q[unsafe_offset=_Q_TURNED] != 0
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    if a[unsafe_offset=_A_X] == 0:
        raise Error("ValueError: mojolearn.sparse.dot: the block has no numbers")
    var x_there = on_device_array(x)
    _stay_with(h.made, x_there)
    var n = h.made.rows if is_turned else h.made.cols
    var m = h.made.cols if is_turned else h.made.rows
    var k = _block_of(x, n, who)
    var shape: List[Int] = [m]
    if x.rank() == 2:
        shape.append(k)
    if k > 0 and max(m, n) > 2147483647 // k:
        raise Error("ValueError: mojolearn.sparse.dot: a block of " + String(k) + " vectors passes 2^31 - 1 elements; give fewer at a time")
    if h.dtype == FN_F32 and (x.dtype & 255) == FN_F32:
        var fields = FnResult([String("y")], [FN_F32])
        var some = m > 0 and n > 0 and k > 0
        var answers = LentAnswers(h.made.stays and some)
        var y = answers.alloc(fields, 0, shape)
        if some:
            product_f32[DEVICE](h.made, h.data.address, h.there, is_turned, x.address, x_there, k, y, answers.there)
        else:
            var zeros = fn_lent[DType.float32](y, m * k)
            for t in range(len(zeros)):  # small-loop(a matrix without a column: a number a row, no arithmetic)
                zeros[t] = Float32(0)
        answers.give(fields)
        return fields.mint()
    var dtype = values_dtype_with(h.dtype, values_dtype_of(x.dtype & 255))
    h.numbers(dtype)
    return _give_dense(product_words(h.made, numbers_given(x, x_there, dtype), k, is_turned, values_dtype_is_real(dtype), dtype), shape,
                       dtype, String("y"))


def _dot_gradient[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of the sum of Y * (A X), or Y * (A' X), in the numbers A stores, in data's shape."""
    var who = String("dot_gradient")
    var h = _held(a, q, who)
    var is_turned = q[unsafe_offset=_Q_TURNED] != 0
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var y = fn_array(a, q, _A_Y, _Q_Y + 1, _Q_Y)
    var x_there = on_device_array(x)
    var y_there = on_device_array(y)
    _stay_with(h.made, x_there or y_there)
    var k = _block_of(x, h.made.rows if is_turned else h.made.cols, who)
    if _block_of(y, h.made.cols if is_turned else h.made.rows, who) != k or x.rank() != y.rank():
        raise Error("ValueError: mojolearn.sparse.dot_gradient: x and y have as many columns, got shapes " + fn_shape_text(x.dims) + " and "
            + fn_shape_text(y.dims))
    var total = h.data.count()
    if h.dtype == FN_F32 and (x.dtype & 255) == FN_F32 and (y.dtype & 255) == FN_F32 and k > 0:
        var fields = FnResult([String("gradient")], [FN_F32])
        var answers = LentAnswers(h.made.stays and total > 0)
        var into = answers.alloc(fields, 0, h.data.dims)
        pull_f32[DEVICE](h.made, x.address, x_there, y.address, y_there, k, into, answers.there, is_turned)
        answers.give(fields)
        return fields.mint()
    return _give_dense(pull_words(h.made, numbers_given(x, x_there, FN_F64), numbers_given(y, y_there, FN_F64), k, is_turned, FN_F64),
                       h.data.dims, FN_F64, String("gradient"))


def _matmul(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("matmul")
    var x = _held(a, q, who)
    var given = _other(a, q)
    var dtype = values_dtype_with(x.dtype, _dtype_of(given, who))
    var y = _other_made(given, dtype, who)
    _chained(x.made, y)
    x.numbers(dtype)
    _stay_with(x.made, y.stays)
    return _give(multiplied(x.made, y, values_dtype_is_real(dtype)), dtype)


def _matmul_gradient(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of the sum of Y * (A @ B) in the numbers A stores (form 0), or B stores (form 1), Y on the product's csr pattern."""
    var who = String("matmul_gradient")
    var x = _held(a, q, who)
    var given = _other(a, q)
    var y = _other_made(given, FN_F64, who)
    if y.format == SP_DENSE:  # (what a dense matrix stores is its numbers that are not zero)
        y = converted(y, True, SP_COO)
    _chained(x.made, y)
    var g = fn_array(a, q, _A_Y, _Q_Y + 1, _Q_Y)
    var g_there = on_device_array(g)
    var by = Made(SP_CSR, x.made.rows, y.cols)
    by.stays = g_there
    by.data_shape = g.dims.copy()
    _places_of(a, q, by, LP_INDICES, _A_Y_INDICES, _Q_Y_INDICES, _Q_Y_PLACES)
    _places_of(a, q, by, LP_INDPTR, _A_Y_INDPTR, _Q_Y_INDPTR, _Q_Y_PLACES + 1)
    _fits(by, who)
    by.dtype = FN_F64
    by.take_numbers(numbers_given(g, g_there, FN_F64))
    var of_b = q[unsafe_offset=_Q_FORM] == 1
    var own = _dtype_of(given, who) if of_b else x.dtype
    var dtype = own if values_dtype_is_real(own) else FN_F64
    var dims: List[Int] = [y.numbers()]
    if not of_b:
        dims = x.data.dims.copy()
    var stays = x.made.stays or y.stays or by.stays
    if of_b:  # (B' at (j, k): A' and Y' in the places of B and Y)
        x.numbers(FN_F64)
        var first = turned(y, True)
        _stay_with(first, stays)
        return _give_dense(multiplied_pull(first, turned(x.made, True), turned(by, True), True, dtype), dims, dtype, String("gradient"))
    _stay_with(x.made, stays)
    return _give_dense(multiplied_pull(x.made, y, by, True, dtype), dims, dtype, String("gradient"))


# ---------------------------------------------------------------- arithmetic

comptime _JOIN_MULTIPLY = 2


def _give_scaled(var made: Made, dtype: Int, by_rows: Bool) raises -> Int:
    """A matrix with other numbers; `by_rows`: one by its entries' places is answered as csr, as the reference answers the arithmetic
    of the form that is built place by place and every product of a coo matrix with another operand."""
    if by_rows and made.format == SP_COO:
        return _give(converted(made, values_dtype_is_real(dtype), SP_CSR), dtype)
    return _give(made^, dtype)


def _join(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var operations: List[Int] = [AR_ADD, AR_SUBTRACT, AR_MULTIPLY, AR_MAXIMUM, AR_MINIMUM]
    var form = q[unsafe_offset=_Q_FORM]
    var who = String("add")
    var x = _held(a, q, who)
    var given = _other_any(a, q) if form == _JOIN_MULTIPLY else _other(a, q)
    if form == _JOIN_MULTIPLY and (given.rank() != 2 or given.dims[0] != x.made.rows or given.dims[1] != x.made.cols):
        return _multiplied_by(x^, given^)
    var dtype = values_dtype_with(x.dtype, _dtype_of(given, who))
    var y = _other_made(given, dtype, who)
    _alike(x.made, y)
    x.numbers(dtype)
    _stay_with(x.made, y.stays)
    return _give(joined(x.made, y, operations[form], values_dtype_is_real(dtype)), dtype)


def _multiplied_by(var h: Held, var other: FnArray) raises -> Int:
    """The matrix times what is no matrix of its shape: a number, a row, a column, dense or sparse."""
    if (other.dtype & MEMBER_LAYOUT_SPARSE) == 0:
        var there = on_device_array(other)
        return _scaled_by(h^, other^, there, False, True)
    var own = _dtype_of(other, "multiply")
    var row = _other_made(other, own, "multiply")
    if (row.rows != 1 and row.rows != h.made.rows) or (row.cols != 1 and row.cols != h.made.cols):
        _alike(h.made, row)
    var dtype = values_dtype_with(h.dtype, own)
    row.dtype = dtype
    if row.there.data == 0 and own != dtype:
        row = _other_made(other, dtype, "multiply")
    var numbers = dense(row, values_dtype_is_real(dtype))
    h.numbers(dtype)
    _stay_with(h.made, row.stays)
    return _give_scaled(scaled(h.made, numbers, row.cols if row.rows > 1 else 0, 1 if row.cols > 1 else 0, False,
                               values_dtype_is_real(dtype)), dtype, True)


def _scale(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _held(a, q, "multiply")
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var there = on_device_array(x)
    var built = h.format == SP_DOK
    return _scaled_by(h^, x^, there, q[unsafe_offset=_Q_FORM] == 1, built)


def _scaled_by(var h: Held, var x: FnArray, there: Bool, divide: Bool, by_rows: Bool) raises -> Int:
    """The matrix times (over) a number, a row, a column or a dense matrix, place by place (`by_rows`: `_give_scaled`)."""
    var own = values_dtype_of(x.dtype & 255)
    var dtype = values_dtype_with(h.dtype, own)
    if x.rank() == 0:  # (a number alone does not widen the matrix: NumPy's rule for a Python number)
        dtype = h.dtype if h.real() or not values_dtype_is_real(own) else FN_F64
    if divide and not values_dtype_is_real(dtype):
        dtype = FN_F64
    var down = 0
    var across = 0
    var fine = x.rank() <= 2
    if x.rank() == 1:
        fine = x.dims[0] == h.made.cols or x.dims[0] == 1
        across = 1 if x.dims[0] > 1 else 0
    elif x.rank() == 2:
        fine = (x.dims[0] == h.made.rows or x.dims[0] == 1) and (x.dims[1] == h.made.cols or x.dims[1] == 1)
        down = x.dims[1] if x.dims[0] > 1 else 0
        across = 1 if x.dims[1] > 1 else 0
    if not fine:
        raise Error("ValueError: inconsistent shapes: (" + String(h.made.rows) + ", " + String(h.made.cols) + ") and " + fn_shape_text(x.dims))
    h.numbers(dtype)
    _stay_with(h.made, there)
    return _give_scaled(scaled(h.made, numbers_given(x, there, dtype), down, across, divide, values_dtype_is_real(dtype)), dtype, by_rows)


comptime _MAP_ABS = 0
comptime _MAP_NEGATIVE = 1


def _map(a: FnIntPtr, q: FnIntPtr, n: Float64) raises -> Int:
    """|A|, -A, or A to a power, number by number."""
    var form = q[unsafe_offset=_Q_FORM]
    var h = _held(a, q, "power")
    if form == _MAP_ABS or form == _MAP_NEGATIVE:
        h.numbers(h.dtype)
        var words = mapped[AR_ABS](h.made, h.real(), h.dtype) if form == _MAP_ABS else mapped[AR_NEGATE](h.made, h.real(), h.dtype)
        return _give_scaled(with_numbers(h.made, words^), h.dtype, h.format == SP_DOK)
    if n == 0.0:
        raise Error("NotImplementedError: zero power is not supported as it would densify the matrix.")
    if not (n >= -1.7976931348623157e308 and n <= 1.7976931348623157e308):
        raise Error("ValueError: mojolearn.sparse.power: n is a finite number")
    var size = abs(n)
    var whole = floor(size) == size and size < 1024.0
    if n < 0.0 and floor(size) == size and not h.real():
        raise Error("ValueError: Integers to negative integer powers are not allowed.")
    var dtype = h.dtype if h.real() or whole else FN_F64
    h.numbers(dtype)
    var built = h.format == SP_DOK
    if whole and n < 0.0:
        return _give_scaled(with_numbers(h.made, powered_below(h.made, Int(size), dtype)), dtype, built)
    if whole:
        return _give_scaled(with_numbers(h.made, mapped[AR_WHOLE_POWER](h.made, values_dtype_is_real(dtype), dtype, Int(n))), dtype, built)
    return _give_scaled(with_numbers(h.made, mapped[AR_POWER](h.made, True, dtype, Int(bitcast[DType.uint64](n)))), dtype, built)


def _function(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """A function of each number stored (sparse/array_elementary.mojo EL_*), those of 0 at 0: whole numbers become float64, but for
    the four that answer whole numbers of whole ones."""
    var form = q[unsafe_offset=_Q_FORM]
    var h = _held(a, q, "sin")
    if not h.real():
        h.numbers(h.dtype)
        if form == EL_SIGN:
            return _give(with_numbers(h.made, mapped[AR_SIGN](h.made, False, h.dtype)), h.dtype)
        if form == EL_FLOOR or form == EL_CEIL or form == EL_TRUNC:
            return _give(h.taken_out(), h.dtype)
        h.numbers(FN_F64)
    else:
        h.numbers(h.dtype)
    comptime for K in range(ELEMENTARY_COUNT):  # (one launched)
        if form == K:
            return _give(with_numbers(h.made, mapped[AR_FUNCTION + K](h.made, True, h.dtype)), h.dtype)
    raise Error("RuntimeError: mojolearn sparse matrix types' entry: no function " + String(form))


# ---------------------------------------------------------------- comparisons


def _holds(comparison: Int, x: UInt64, y: UInt64, real: Bool) -> Bool:
    comptime for C in range(COMPARISONS):  # (the six comparisons)
        if comparison == C:
            return num_holds[False, C](x, y) if real else num_holds[True, C](x, y)
    return False


def _one_number(x: FnArray, there: Bool, dtype: Int) raises -> UInt64:
    """The one number of an operand as a value of `dtype`, on the host: a plan is chosen by it."""
    if not there:
        return words_given(x.address, x.dtype & 255, 1, dtype)[0]
    if (x.dtype & 255) == FN_F32 or (x.dtype & 255) == FN_I32:
        var home = words_home[DType.int32](x.address, 1)
        var word = words_given(Int(home.unsafe_ptr()), x.dtype & 255, 1, dtype)[0]
        _ = len(home)  # read through its address above
        return word
    var home = words_home[DType.int64](x.address, 1)
    var word = words_given(Int(home.unsafe_ptr()), x.dtype & 255, 1, dtype)[0]
    _ = len(home)  # read through its address above
    return word


def _compare(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """1 (int32) at each place where the comparison of A with a number or a matrix of its shape holds; the others are no entries."""
    var who = String("compare")
    var comparison = q[unsafe_offset=_Q_FORM]
    var x = _held(a, q, who)
    var given = _other_any(a, q)
    if (given.dtype & MEMBER_LAYOUT_SPARSE) == 0 and given.rank() < 2 and given.count() == 1:
        var there = on_device_array(given)
        var own = values_dtype_of(given.dtype & 255)
        # (a number alone does not widen the matrix, as in a product with one)
        var dtype = x.dtype if x.real() or not values_dtype_is_real(own) else FN_F64
        var real = values_dtype_is_real(dtype)
        var number = _one_number(given, there, dtype)
        x.numbers(dtype)
        _stay_with(x.made, there)
        return _give(compared_number(x.made, number, comparison, _holds(comparison, UInt64(0), number, real), real), FN_I32)
    if given.rank() != 2:
        raise Error("ValueError: mojolearn.sparse.compare: other is a number or a matrix, got shape " + fn_shape_text(given.dims))
    var dtype = values_dtype_with(x.dtype, _dtype_of(given, who))
    var y = _other_made(given, dtype, who)
    _alike(x.made, y)
    x.numbers(dtype)
    _stay_with(x.made, y.stays)
    if holds_of_zeros(comparison):
        return _give(compared_cells(x.made, y, comparison, values_dtype_is_real(dtype)), FN_I32)
    return _give(joined(x.made, y, AR_COMPARE + comparison, values_dtype_is_real(dtype)), FN_I32)


# ---------------------------------------------------------------- folds

comptime _FOLD_SUM = 0
comptime _FOLD_MEAN = 1
comptime _FOLD_MAX = 2
comptime _FOLD_MIN = 3
comptime _FOLD_STORED = 4
comptime _FOLD_NONZERO = 5


def _axis(q: FnIntPtr) raises -> Int:
    if q[unsafe_offset=_Q_AXIS + 1] == 0:
        return AXIS_ALL
    var axis = q[unsafe_offset=_Q_AXIS]
    if axis < -2 or axis > 1:
        raise Error("ValueError: axis out of range: a matrix has the axes 0 and 1, got " + String(axis))
    return (axis + 2) % 2


def _fold(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var form = q[unsafe_offset=_Q_FORM]
    var h = _held(a, q, "sum")
    var axis = _axis(q)
    var rows = h.made.rows
    var cols = h.made.cols
    var over = rows * cols if axis == AXIS_ALL else (rows if axis == 0 else cols)
    if over == 0 and (form == _FOLD_MAX or form == _FOLD_MIN):
        raise Error("ValueError: zero-size array to reduction operation")
    if over == 0 and form == _FOLD_MEAN:
        raise Error("ZeroDivisionError: mojolearn.sparse.mean: the mean of no numbers")
    var dtype = h.dtype
    if form == _FOLD_MEAN and not h.real():
        dtype = FN_F64
    h.numbers(dtype)
    var real = values_dtype_is_real(dtype)
    var shape = List[Int]()
    if axis != AXIS_ALL:
        shape.append(cols if axis == 0 else rows)
    if form == _FOLD_SUM:
        dtype = dtype if real else FN_I64
        return _give_dense(folded[FOLD_SUM](h.made, real, axis, dtype), shape, dtype, String("result"))
    if form == _FOLD_MEAN:
        return _give_dense(folded[FOLD_SUM](h.made, True, axis, dtype, COUNT_NO, bitcast[DType.uint64](Float64(over))), shape, dtype,
                           String("result"))
    if form == _FOLD_MAX or form == _FOLD_MIN:
        # (over an axis the reference's answer: a coo matrix; of everything one number)
        var explicit = q[unsafe_offset=_Q_EXPLICIT] != 0
        if axis != AXIS_ALL:
            return _give(extremes[FOLD_MAX](h.made, real, axis, explicit) if form == _FOLD_MAX else extremes[FOLD_MIN](
                h.made, real, axis, explicit), dtype, SP_COO)
        if explicit:
            return _give_dense(extreme[FOLD_MAX](h.made, real, dtype) if form == _FOLD_MAX else extreme[FOLD_MIN](
                h.made, real, dtype), shape, dtype, String("result"))
        return _give_dense(folded[FOLD_MAX](h.made, real, axis, dtype) if form == _FOLD_MAX else folded[FOLD_MIN](
            h.made, real, axis, dtype), shape, dtype, String("result"))
    return _give_dense(folded[FOLD_SUM](h.made, real, axis, FN_I64, COUNT_STORED if form == _FOLD_STORED else COUNT_NONZERO), shape, FN_I64,
                       String("result"))


def _arg(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`argmax` (form 0) and `argmin` (1)."""
    var least = q[unsafe_offset=_Q_FORM] == 1
    var who = String("argmin" if least else "argmax")
    var h = _read(a, q, who)
    var axis = _axis(q)
    var rows = h.made.rows
    var cols = h.made.cols
    if (rows * cols if axis == AXIS_ALL else (rows if axis == 0 else cols)) == 0:
        raise Error("ValueError: Cannot perform the operation along zero-sized dimension: " + who + " of a matrix of shape (" + String(rows)
            + ", " + String(cols) + ")")
    var shape = List[Int]()
    if axis != AXIS_ALL:
        shape.append(cols if axis == 0 else rows)
    return _give_dense(arg_folded(h.made, h.real(), axis, not least), shape, FN_I64, String("result"))


# ---------------------------------------------------------------- places


def _positions(a: FnIntPtr, q: FnIntPtr, address: Int, rank: Int, word: Int, bound: Int, name: String) raises -> Positions:
    """Positions along an axis of `bound`, the negative ones counted from its end; one number is one position. Those on the device are
    counted and checked there (sparse/array_run.mojo `positions_at`)."""
    if q[unsafe_offset=rank] > 1:
        raise Error("IndexError: the " + name + " positions are one number or a vector")
    var count = q[unsafe_offset=rank + 1] if q[unsafe_offset=rank] == 1 else 1
    if on_device(q[unsafe_offset=word]) and a[unsafe_offset=address] != 0 and count > 0:
        return Positions(List[Int32](), a[unsafe_offset=address], q[unsafe_offset=word] & 255, count, bound, name.copy())
    var given = fn_lent[DType.int64](a[unsafe_offset=address], count)
    var n = len(given)
    var got = List[Int32](length=n, fill=Int32(0))
    var wrong = List[UInt8](length=max(n, 1), fill=UInt8(0))

    def one(t: Int) {mut got, mut wrong, imm given, imm bound}:
        var v = Int(given[t])
        var at = v + bound if v < 0 else v
        if at < 0 or at >= bound:
            wrong[t] = 1
        else:
            got[t] = Int32(at)

    host_items(one, n, 4 * n)
    for t in range(n):  # admission: one compare a position
        if wrong[t] != 0:
            raise Error("IndexError: " + name + " index (" + String(Int(given[t])) + ") out of range")
    return Positions(got^, 0, FN_I32, n, bound, name.copy())


def _select(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "select")
    # (an empty list may come without an address, but with its rank of 1)
    var every_row = a[unsafe_offset=_A_ROWS] == 0 and q[unsafe_offset=_Q_ROWS] == 0
    var every_col = a[unsafe_offset=_A_COLUMNS] == 0 and q[unsafe_offset=_Q_COLUMNS] == 0
    var rows = _positions(a, q, _A_ROWS, _Q_ROWS, _Q_ROWS_DTYPE, h.made.rows, String("row"))
    var cols = _positions(a, q, _A_COLUMNS, _Q_COLUMNS, _Q_COLUMNS_DTYPE, h.made.cols, String("column"))
    _stay_with(h.made, rows.there != 0 or cols.there != 0)
    return _give(taken(h.made, rows, every_row, cols, every_col, h.real(), SP_CSC if h.made.format == SP_CSC else SP_CSR), h.dtype)


def _go_together(rows: Positions, cols: Positions) raises:
    """Pairs of positions: as many of one axis as of the other, or one that goes with every one of the other."""
    if rows.count != cols.count and rows.count != 1 and cols.count != 1:
        raise Error("IndexError: number of row and column indices differ")


def _values_at(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "values_at")
    var rows = _positions(a, q, _A_ROWS, _Q_ROWS, _Q_ROWS_DTYPE, h.made.rows, String("row"))
    var cols = _positions(a, q, _A_COLUMNS, _Q_COLUMNS, _Q_COLUMNS_DTYPE, h.made.cols, String("column"))
    _go_together(rows, cols)
    _stay_with(h.made, rows.there != 0 or cols.there != 0)
    var n = rows.count if cols.count == 1 else cols.count
    return _give_dense(found(h.made, rows, cols, h.real()), [n], h.dtype, String("values"))


def _nonzero(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "nonzero")
    var made = nonzero_places(h.made, h.real())
    var fields = List[ResultArray]()
    fields.append(place_field(made, LP_ROW, "row"))
    fields.append(place_field(made, LP_COL, "col"))
    return fields_mint(fields^)


def _sample(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The other matrix' number at every place this one stores, in data's shape; 0 where it stores none, and for a cell of a table of
    diagonals outside the matrix. No number of this one is read."""
    var who = String("sample")
    var h = _held(a, q, who)
    var given = _other(a, q)
    var dtype = _dtype_of(given, who)
    var y = _other_made(given, dtype, who)
    _alike(h.made, y)
    _stay_with(h.made, y.stays)
    return _give_dense(sampled(h.made, y, values_dtype_is_real(dtype), dtype), h.data.dims, dtype, String("values"))


def _put(h: Held, rows: Positions, cols: Positions, numbers: Numbers) raises -> Int:
    """The matrix with one number, or a number a place, at the places."""
    var n = rows.count if cols.count == 1 else cols.count
    if numbers.count != n and numbers.count != 1:
        raise Error("ValueError: mojolearn.sparse.set: " + String(numbers.count) + " values for " + String(n) + " places")
    var built = h.format == SP_DOK or h.format == SP_LIL
    return _give(_as_type(replaced(h.made, rows, cols, numbers, h.real(), built), h.format, h.real()), h.dtype)


def _set(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "set")
    var rows = _positions(a, q, _A_ROWS, _Q_ROWS, _Q_ROWS_DTYPE, h.made.rows, String("row"))
    var cols = _positions(a, q, _A_COLUMNS, _Q_COLUMNS, _Q_COLUMNS_DTYPE, h.made.cols, String("column"))
    _go_together(rows, cols)
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var there = on_device_array(x)
    _stay_with(h.made, there or rows.there != 0 or cols.there != 0)
    return _put(h, rows, cols, numbers_given(x, there, h.dtype))


def _setdiag(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """Numbers along the k-th diagonal: one for all of it, or as many as it has or fewer, from its start."""
    var h = _read(a, q, "setdiag")
    var k = q[unsafe_offset=_Q_K]
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var there = on_device_array(x)
    if k <= -h.made.rows or k >= h.made.cols:
        raise Error("ValueError: k exceeds array dimensions")
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.sparse.setdiag: values is one number or a vector")
    var length = min(h.made.rows + min(k, 0), h.made.cols - max(k, 0))
    if x.rank() == 1:
        length = min(length, x.dims[0])
        x.dims[0] = length  # (the numbers past the diagonal's end are not read)
    var rows = List[Int32](length=length, fill=Int32(0))
    var cols = List[Int32](length=length, fill=Int32(0))

    def one(t: Int) {mut rows, mut cols, imm k}:
        rows[t] = Int32(t - min(k, 0))
        cols[t] = Int32(t + max(k, 0))

    host_items(one, length, 2 * length)
    if length == 0:
        return _give(h.taken_out(), h.dtype)
    _stay_with(h.made, there)
    return _put(h, Positions(rows^, 0, FN_I32, length, h.made.rows, String("row")),
                Positions(cols^, 0, FN_I32, length, h.made.cols, String("column")), numbers_given(x, there, h.dtype))


def _reshape(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`reshape` (form 0; one -1 is worked out) and `resize` (form 1)."""
    var crop = q[unsafe_offset=_Q_FORM] == 1
    var who = String("resize") if crop else String("reshape")
    var h = _read(a, q, who)
    var shape = _whole(a, q, _A_NEW, _Q_NEW)
    var cells = h.made.rows * h.made.cols
    if len(shape) == 2 and not crop:
        if shape[0] == -1 and shape[1] > 0 and cells % shape[1] == 0:
            shape[0] = cells // shape[1]
        elif shape[1] == -1 and shape[0] > 0 and cells % shape[0] == 0:
            shape[1] = cells // shape[0]
    _two(shape, who)
    if not crop and shape[0] * shape[1] != cells:
        raise Error("ValueError: cannot reshape array of size " + String(cells) + " into shape (" + String(shape[0]) + ", " + String(shape[1]) + ")")
    return _give(_as_type(reshaped(h.made, shape[0], shape[1], h.real(), crop), h.format, h.real()), h.dtype)


# ---------------------------------------------------------------- the entry


def _one(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The operations of one matrix that have nothing else to read."""
    if operation == AF_ASTYPE:
        var h = _held(a, q, "astype")
        h.numbers(q[unsafe_offset=_Q_ASKED] - 1)
        return _give_as_held(h.taken_out(), h.dtype)
    var h = _read(a, q, "asarray")
    var real = h.real()
    if operation == AF_TRANSPOSE:
        # (a csr matrix answers csc arrays and the reverse; the forms a matrix is built in answer their own)
        if h.format == SP_DOK or h.format == SP_LIL:
            return _give(_as_type(turned(h.made, real), h.format, real), h.dtype)
        return _give(turned(h.made, real), h.dtype)
    if operation == AF_TOARRAY:
        return _give_dense(dense(h.made, real), [h.made.rows, h.made.cols], h.dtype, String("array"))
    if operation == AF_NO_ZEROS:
        return _give(without_zeros(h.made, real), h.dtype)
    if operation == AF_NO_REPEATS:
        if h.made.format == SP_DIA:  # (it holds nothing twice)
            return _give(h.taken_out(), h.dtype)
        var height = h.made.data_shape[1] if h.made.format == SP_BSR else 0
        var width = h.made.data_shape[2] if h.made.format == SP_BSR else 0
        return _give(converted(h.made, real, h.made.format, True, height, width), h.dtype)
    var k = q[unsafe_offset=_Q_K]
    k = max(-h.made.rows, min(h.made.cols, k))  # (a diagonal beyond the matrix is empty, as one at its edge is)
    if operation == AF_DIAGONAL:
        var length = max(min(h.made.rows + min(k, 0), h.made.cols - max(k, 0)), 0)
        return _give_dense(diagonal_of(h.made, real, k, h.dtype), [length], h.dtype, String("diagonal"))
    var dtype = h.dtype if real else FN_I64
    return _give_dense(diagonal_of(h.made, real, k, dtype, True), List[Int](), dtype, String("trace"))


def sparse_arrays_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.arrays.v1" on the column DEVICE names (module note)."""
    try:
        if na != AF_ADDRESSES or np != AF_INTS or nf != AF_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn sparse matrix types' entry: the request layout differs")
        var a = fn_ints(aa)
        var q = fn_ints(pp)
        var handle: Int
        if operation == AF_MAKE:
            handle = _make(a, q)
        elif operation == AF_CONVERT:
            handle = _convert(a, q)
        elif operation == AF_DOT:
            handle = _dot[DEVICE](a, q)
        elif operation == AF_DOT_GRADIENT:
            handle = _dot_gradient[DEVICE](a, q)
        elif operation == AF_MATMUL:
            handle = _matmul(a, q)
        elif operation == AF_MATMUL_GRADIENT:
            handle = _matmul_gradient(a, q)
        elif operation == AF_JOIN:
            handle = _join(a, q)
        elif operation == AF_SCALE:
            handle = _scale(a, q)
        elif operation == AF_MAP:
            handle = _map(a, q, fn_floats(ff)[unsafe_offset=0])
        elif operation == AF_FOLD:
            handle = _fold(a, q)
        elif operation == AF_SELECT:
            handle = _select(a, q)
        elif operation == AF_VALUES_AT:
            handle = _values_at(a, q)
        elif operation == AF_SET:
            handle = _set(a, q)
        elif operation == AF_SETDIAG:
            handle = _setdiag(a, q)
        elif operation == AF_RESHAPE:
            handle = _reshape(a, q)
        elif operation == AF_SAMPLE:
            handle = _sample(a, q)
        elif operation == AF_COMPARE:
            handle = _compare(a, q)
        elif operation == AF_ARG:
            handle = _arg(a, q)
        elif operation == AF_NONZERO:
            handle = _nonzero(a, q)
        elif operation == AF_FUNCTION:
            handle = _function(a, q)
        elif operation >= 0 and operation < AF_OPERATION_COUNT:
            handle = _one(operation, a, q)
        else:
            raise Error("RuntimeError: mojolearn sparse matrix types' entry: unknown operation " + String(operation))
        fn_ints(result)[unsafe_offset=0] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
