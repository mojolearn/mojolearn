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
    descriptor or a dense array; 8 x (the dense block, the numbers to multiply by or to set); 9 rows, 10 columns (int64); 11 arg1's
    list; 12 y (the block's gradient, or the gradient of a product's stored numbers), 13, 14 that product's indices and indptr
    (int32); 15 blocksize; 16 the new shape (int64)
  ints (AF_INTS): 0 the format (SP_*), 1 data's dtype, 2 its rank, 3 .. 10 extents, 11 .. 16 the counts of addresses 1 .. 6; 17 the other's
    dtype word, 18, 19 its rows and columns; 20 x's dtype, 21 its rank, 22 .. 29 extents; 30 y's dtype, 31 its rank, 32 .. 39 extents;
    40, 41 the counts of 13 and 14; 42 the dtype asked for (its code + 1; 0: none); 43 k; 44 the axis, 45 given; 46 blocksize's count;
    47 which of an operation's forms; 48 the transpose is meant; 49 the format to make; 50 the new shape's count; 51 whether a copy is
    asked for, met by every answer; 52 rows' rank, 53 .. 60 extents; 61 columns' rank, 62 .. 69 extents
  floats: 0 a power's exponent
THE RESULT: a matrix by its arrays (`_give`), a dense array or a number.

ON THE DEVICE array_dot and its gradient read float32 numbers where a session has them and leave the answer there; every other
operation runs its steps on the device over the caller's host arrays. Once per call; no state."""
from std.math import floor
from std.memory import bitcast
from core.device_lent import LentAnswers, lent_home, on_device_array
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FnArray, FnIntPtr, FnResult, field_i64, fields_mint, fn_array, fn_floats, fn_ints, fn_lent,
    fn_numbers, fn_shape_text,
)
from core.host_column import host_items
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray
from core.result_words import result_words
from formats.sparse_make_run import Entries, Made, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DIA, shape_checked
from formats.sparse_matrix import _dtype_of, _entries, _index_field, _recast, _stored, matrix_misfit, narrowed, words_field
from formats.sparse_values import values_dtype_is_real, values_dtype_of, values_dtype_with, words_given
from sparse.array_body import (
    AR_ABS, AR_ADD, AR_MAXIMUM, AR_MINIMUM, AR_MULTIPLY, AR_NEGATE, AR_POWER, AR_SUBTRACT, AR_WHOLE_POWER,
)
from sparse.array_product import product_f32, product_words, pull_f32, pull_words
from sparse.array_run import (
    AXIS_ALL, COUNT_NO, COUNT_NONZERO, COUNT_STORED, FOLD_MAX, FOLD_MIN, FOLD_SUM, cell_places, converted, dense, diagonal_of, folded,
    found, joined, made_of, mapped, multiplied, multiplied_pull, replaced, reshaped, scaled, taken, total_of, turned, with_numbers, without_zeros,
)

comptime AF_ABI = "mojolearn.sparse.arrays.v1"
comptime AF_ADDRESSES = 17
comptime AF_INTS = 70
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
comptime AF_OPERATION_COUNT = 23
#: (the operations as text: the generator's entry check and tools/ops/check_hand_numbers.py)
comptime AF_OPERATIONS = "0 array_csr -;1 array_tocsr -;2 array_astype -;3 array_transpose -;4 array_toarray -;5 array_dot -;6 array_dot_gradient -;7 array_matmul -;8 array_matmul_gradient -;9 array_add -;10 array_scale -;11 array_abs -;12 array_sum -;13 array_diagonal -;14 array_trace -;15 array_eliminate_zeros -;16 array_sum_duplicates -;17 array_select -;18 array_values_at -;19 array_set -;20 array_setdiag -;21 array_reshape -;22 array_sample -"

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
        """The numbers as words of `dtype`."""
        var count = self.data.count()
        self.dtype = dtype
        if self.there and count > 0:
            var home = lent_home[DType.float32](self.data.address, count)
            self.made.data = words_given(Int(home.unsafe_ptr()), FN_F32, count, dtype)
            _ = len(home)  # read through its address above
            return
        self.made.data = words_given(self.data.address if count > 0 else 0, self.data.dtype & 255, count, dtype)


def _index32(a: FnIntPtr, q: FnIntPtr, address: Int, count: Int) -> List[Int32]:
    var got = List[Int32]()
    got.extend(fn_lent[DType.int32](a[unsafe_offset=address], q[unsafe_offset=count]))
    return got^


def _whole(a: FnIntPtr, q: FnIntPtr, address: Int, count: Int) -> List[Int]:
    """The few int64 numbers of a shape."""
    var got = List[Int]()
    var given = fn_lent[DType.int64](a[unsafe_offset=address], q[unsafe_offset=count])
    for k in range(len(given)):  # small-loop(a shape)
        got.append(Int(given[k]))
    return got^


def _two(shape: List[Int], who: String) raises:
    if len(shape) != 2:
        raise Error("ValueError: mojolearn.sparse." + who + ": shape is (rows, columns), got " + String(len(shape)) + " numbers")
    shape_checked(who, shape[0], shape[1])


def _fits(made: Made, who: String) raises:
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
    made.data_shape = data.dims.copy()
    made.indices = _index32(a, q, 1, 11)
    made.indptr = _index32(a, q, 2, 12)
    made.row = _index32(a, q, 3, 13)
    made.col = _index32(a, q, 4, 14)
    made.offsets = _index32(a, q, 5, 15)
    _fits(made, who)
    var dtype = values_dtype_of(data.dtype & 255)
    return Held(format, made^, dtype, data^, there)


def _read(a: FnIntPtr, q: FnIntPtr, who: String) raises -> Held:
    """`_held` with its numbers in their own dtype."""
    var h = _held(a, q, who)
    h.numbers(h.dtype)
    return h^


def _other(a: FnIntPtr, q: FnIntPtr) -> FnArray:
    """The other matrix: a csr, csc or coo one by the C interface's descriptor (another format comes as csr), or a dense array."""
    return FnArray(a[unsafe_offset=_A_OTHER], q[unsafe_offset=_Q_OTHER], [q[unsafe_offset=_Q_OTHER + 1], q[unsafe_offset=_Q_OTHER + 2]])


def _other_made(x: FnArray, dtype: Int, who: String) raises -> Made:
    """Its entries in stored order as a coo matrix (of a dense one the numbers that are not zero), as words of `dtype`."""
    var e = _entries(x, dtype, who)
    var made = Made(SP_COO, e.rows, e.cols)
    made.data_shape = [e.count()]
    swap(made.row, e.row)
    swap(made.col, e.col)
    swap(made.data, e.value)
    return made^


def _alike(x: Made, y: Made) raises:
    if x.rows != y.rows or x.cols != y.cols:
        raise Error("ValueError: inconsistent shapes: (" + String(x.rows) + ", " + String(x.cols) + ") and (" + String(y.rows) + ", "
            + String(y.cols) + ")")


def _chained(x: Made, y: Made) raises:
    if x.cols != y.rows:
        raise Error("ValueError: matmul: dimension mismatch: (" + String(x.rows) + ", " + String(x.cols) + ") and (" + String(y.rows)
            + ", " + String(y.cols) + ")")


# ---------------------------------------------------------------- the answers


def _give(made: Made, dtype: Int, only: Int = -1) raises -> Int:
    """A matrix by its arrays; `only`: the arrays of that format alone, else every name, an array its format has not being empty."""
    var fields = List[ResultArray]()
    var shape: List[Int64] = [Int64(made.rows), Int64(made.cols)]
    fields.append(result_words("shape", shape))
    fields.append(field_i64("nnz", _stored(made)))
    fields.append(words_field(made.data, made.data_shape, dtype, "data"))
    if only < 0 or only == SP_CSR or only == SP_CSC or only == SP_BSR:
        fields.append(_index_field("indices", made.indices))
        fields.append(_index_field("indptr", made.indptr))
    if only < 0 or only == SP_COO:
        fields.append(_index_field("row", made.row))
        fields.append(_index_field("col", made.col))
    if only < 0 or only == SP_DIA:
        fields.append(_index_field("offsets", made.offsets))
    return fields_mint(fields^)


def _give_dense(words: List[UInt64], shape: List[Int], dtype: Int, name: String) raises -> Int:
    var fields = List[ResultArray]()
    fields.append(words_field(words, shape, dtype, name.copy()))
    return fields_mint(fields^)


def _as_type(var made: Made, format: Int, real: Bool) raises -> Made:
    """Arrays made in some format as the ones a matrix of type `format` holds."""
    if made.format == _base(format) and format != SP_DOK:
        return made^
    return converted(made, real, _base(format), format == SP_DOK)


# ---------------------------------------------------------------- making one


def _places(x: FnArray, who: String, name: String) raises -> List[Int32]:
    """An array of whole numbers a caller gives inside arg1."""
    var dtype = x.dtype & 255
    if values_dtype_is_real(values_dtype_of(dtype)):
        raise Error("TypeError: mojolearn.sparse." + who + ": " + name + " must be whole numbers")
    var got = List[Int32]()
    if narrowed(words_given(x.address, dtype, x.count() if x.address != 0 else 0, FN_I64), got) >= 0:
        raise Error("ValueError: mojolearn.sparse." + who + ": a number in " + name + " does not fit an int32")
    return got^


def _most(values: List[Int32]) -> Int:
    """One more than the greatest number, 0 for none."""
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
        return _give(made_of(e, base, e.real, format == SP_DOK, block[0], block[1]), dtype, base)
    if len(items) == 2 and items[0].rank() == 0 and items[1].rank() == 0:
        var extents = _places(items[0], who, String("(M, N)"))
        extents.extend(Span(_places(items[1], who, String("(M, N)"))))
        shape_checked(who, Int(extents[0]), Int(extents[1]))
        var dtype = _asked(q, FN_F64)
        var none = Entries(Int(extents[0]), Int(extents[1]), values_dtype_is_real(dtype))
        return _give(made_of(none, base, none.real, False), dtype, base)
    var dtype = _asked(q, values_dtype_of(items[0].dtype & 255))
    var real = values_dtype_is_real(dtype)
    var words = words_given(items[0].address, items[0].dtype & 255, items[0].count() if items[0].address != 0 else 0,
                            values_dtype_of(items[0].dtype & 255))
    _recast(words, values_dtype_of(items[0].dtype & 255), dtype)
    if len(items) == 2 and base == SP_DIA and items[1].rank() < 2:
        if not shaped:
            raise Error("ValueError: expected a shape argument")
        var made = Made(SP_DIA, shape[0], shape[1])
        made.data = words^
        made.data_shape = items[0].dims.copy()
        if len(made.data_shape) == 1:
            made.data_shape = [1, items[0].dims[0]]
        made.offsets = _places(items[1], who, String("offsets"))
        _fits(made, who)
        return _give(made, dtype, SP_DIA)
    if len(items) == 2:
        if items[1].rank() != 2 or items[1].dims[0] != 2 or items[0].rank() != 1 or items[1].dims[1] != items[0].dims[0]:
            raise Error("ValueError: mojolearn.sparse." + who + ": arg1 is (data, (row, col)) with one row and one column for each number of "
                + "data; data has shape " + fn_shape_text(items[0].dims) + " and the second " + fn_shape_text(items[1].dims))
        var both = _places(items[1], who, String("(row, col)"))
        var n = items[0].dims[0]
        var made = Made(SP_COO, 0, 0)
        made.row.extend(Span(both)[0:n])
        made.col.extend(Span(both)[n : 2 * n])
        if not shaped and n == 0:
            raise Error("ValueError: cannot infer dimensions from zero sized index arrays")
        made.rows = shape[0] if shaped else _most(made.row)
        made.cols = shape[1] if shaped else _most(made.col)
        made.data = words^
        made.data_shape = [n]
        _fits(made, who)
        var block = _block_asked(a, q, who, made.rows, made.cols)
        if base == SP_COO and format != SP_DOK:
            return _give(made, dtype, base)
        return _give(converted(made, real, base, format == SP_DOK, block[0], block[1]), dtype, base)
    if base != SP_CSR and base != SP_CSC and base != SP_BSR:
        raise Error("TypeError: mojolearn.sparse." + who + ": arg1 of three arrays is (data, indices, indptr), which csr, csc and bsr take")
    var made = Made(base, 0, 0)
    made.data = words^
    made.data_shape = items[0].dims.copy()
    made.indices = _places(items[1], who, String("indices"))
    made.indptr = _places(items[2], who, String("indptr"))
    if base == SP_BSR and items[0].rank() != 3:
        raise Error("ValueError: mojolearn.sparse." + who + ": data is an array of blocks, (blocks, rows, columns)")
    var height = items[0].dims[1] if base == SP_BSR else 1
    var width = items[0].dims[2] if base == SP_BSR else 1
    var lines = (len(made.indptr) - 1) * (height if base == SP_BSR else 1)
    var across = _most(made.indices) * width
    if not shaped and lines < 0:
        raise Error("ValueError: unable to infer matrix dimensions")
    made.rows = shape[0] if shaped else (across if base == SP_CSC else lines)
    made.cols = shape[1] if shaped else (lines if base == SP_CSC else across)
    _fits(made, who)
    if base == SP_BSR:
        return _give(made, dtype, base)
    return _give(converted(made, real, base), dtype, base)


def _convert(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var format = q[unsafe_offset=_Q_TARGET]
    var base = _base(format)
    var h = _read(a, q, String("to") + String(_named(format)[byte=0:3]))
    var block = _block_asked(a, q, _named(format), h.made.rows, h.made.cols)
    if h.made.format == base and block[0] == 0 and format != SP_DOK:
        return _give(h.made, h.dtype, base)
    return _give(converted(h.made, h.real(), base, format == SP_DOK, block[0], block[1]), h.dtype, base)


# ---------------------------------------------------------------- products


def _block_of(x: FnArray, lines: Int, who: String) raises -> Int:
    """How many vectors a dense block of `lines` rows holds."""
    if (x.rank() != 1 and x.rank() != 2) or x.dims[0] != lines:
        raise Error("ValueError: mojolearn.sparse." + who + ": dimension mismatch: the product takes " + String(lines)
            + " numbers, or a block of that many rows; it is given shape " + fn_shape_text(x.dims))
    return x.dims[1] if x.rank() == 2 else 1


def _words_of(x: FnArray, there: Bool, dtype: Int) raises -> List[UInt64]:
    var count = x.count()
    if there and count > 0:
        var home = lent_home[DType.float32](x.address, count)
        var words = words_given(Int(home.unsafe_ptr()), FN_F32, count, dtype)
        _ = len(home)  # read through its address above
        return words^
    return words_given(x.address if count > 0 else 0, x.dtype & 255, count, dtype)


def _dot[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """A X, or A' X."""
    var who = String("dot")
    var h = _held(a, q, who)
    var is_turned = q[unsafe_offset=_Q_TURNED] != 0
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    if a[unsafe_offset=_A_X] == 0:
        raise Error("ValueError: mojolearn.sparse.dot: the block has no numbers")
    var x_there = on_device_array(x)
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
        var answers = LentAnswers((x_there or h.there) and some)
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
    return _give_dense(product_words(h.made, _words_of(x, x_there, dtype), k, is_turned, values_dtype_is_real(dtype)), shape, dtype,
                       String("y"))


def _dot_gradient[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of the sum of Y * (A X), or Y * (A' X), in the numbers A stores, in data's shape."""
    var who = String("dot_gradient")
    var h = _held(a, q, who)
    var is_turned = q[unsafe_offset=_Q_TURNED] != 0
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var y = fn_array(a, q, _A_Y, _Q_Y + 1, _Q_Y)
    var x_there = on_device_array(x)
    var y_there = on_device_array(y)
    var k = _block_of(x, h.made.rows if is_turned else h.made.cols, who)
    if _block_of(y, h.made.cols if is_turned else h.made.rows, who) != k or x.rank() != y.rank():
        raise Error("ValueError: mojolearn.sparse.dot_gradient: x and y have as many columns, got shapes " + fn_shape_text(x.dims) + " and "
            + fn_shape_text(y.dims))
    var total = h.data.count()
    if h.dtype == FN_F32 and (x.dtype & 255) == FN_F32 and (y.dtype & 255) == FN_F32 and k > 0:
        var fields = FnResult([String("gradient")], [FN_F32])
        var answers = LentAnswers((x_there or y_there or h.there) and total > 0)
        var into = answers.alloc(fields, 0, h.data.dims)
        pull_f32[DEVICE](h.made, x.address, x_there, y.address, y_there, k, into, answers.there, is_turned)
        answers.give(fields)
        return fields.mint()
    h.made.data = List[UInt64]()
    return _give_dense(pull_words(h.made, _words_of(x, x_there, FN_F64), _words_of(y, y_there, FN_F64), k, is_turned), h.data.dims,
                       FN_F64, String("gradient"))


def _matmul(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("matmul")
    var x = _held(a, q, who)
    var given = _other(a, q)
    var dtype = values_dtype_with(x.dtype, _dtype_of(given, who))
    var y = _other_made(given, dtype, who)
    _chained(x.made, y)
    x.numbers(dtype)
    return _give(multiplied(x.made, y, values_dtype_is_real(dtype)), dtype)


def _matmul_gradient(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The gradient of the sum of Y * (A @ B) in the numbers A stores (form 0), or B stores (form 1), Y on the product's csr pattern."""
    var who = String("matmul_gradient")
    var x = _held(a, q, who)
    var given = _other(a, q)
    var y = _other_made(given, FN_F64, who)
    _chained(x.made, y)
    var g = fn_array(a, q, _A_Y, _Q_Y + 1, _Q_Y)
    var g_there = on_device_array(g)
    var by = Made(SP_CSR, x.made.rows, y.cols)
    by.data_shape = g.dims.copy()
    by.indices = _index32(a, q, _A_Y_INDICES, _Q_Y_INDICES)
    by.indptr = _index32(a, q, _A_Y_INDPTR, _Q_Y_INDPTR)
    _fits(by, who)
    by.data = _words_of(g, g_there, FN_F64)
    var own = _dtype_of(given, who) if q[unsafe_offset=_Q_FORM] == 1 else x.dtype
    var dtype = own if values_dtype_is_real(own) else FN_F64
    var dims: List[Int] = [len(y.data)]
    if q[unsafe_offset=_Q_FORM] != 1:
        dims = x.data.dims.copy()
    x.numbers(FN_F64)
    if q[unsafe_offset=_Q_FORM] == 1:  # (B' at (j, k): A' and Y' in the places of B and Y)
        return _give_dense(multiplied_pull(turned(y, True), turned(x.made, True), turned(by, True), True), dims, dtype,
                           String("gradient"))
    return _give_dense(multiplied_pull(x.made, y, by, True), dims, dtype, String("gradient"))


# ---------------------------------------------------------------- arithmetic


def _join(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var operations: List[Int] = [AR_ADD, AR_SUBTRACT, AR_MULTIPLY, AR_MAXIMUM, AR_MINIMUM]
    var who = String("add")
    var x = _held(a, q, who)
    var given = _other(a, q)
    var dtype = values_dtype_with(x.dtype, _dtype_of(given, who))
    var y = _other_made(given, dtype, who)
    _alike(x.made, y)
    x.numbers(dtype)
    return _give(joined(x.made, y, operations[q[unsafe_offset=_Q_FORM]], values_dtype_is_real(dtype)), dtype)


def _scale(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The matrix times (over) a number, a row, a column or a dense matrix, place by place."""
    var divide = q[unsafe_offset=_Q_FORM] == 1
    var h = _held(a, q, "multiply")
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var x_there = on_device_array(x)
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
    return _give(scaled(h.made, _words_of(x, x_there, dtype), down, across, divide, values_dtype_is_real(dtype)), dtype)


comptime _MAP_ABS = 0
comptime _MAP_NEGATIVE = 1


def _map(a: FnIntPtr, q: FnIntPtr, n: Float64) raises -> Int:
    """|A|, -A, or A to a power, number by number."""
    var form = q[unsafe_offset=_Q_FORM]
    var h = _held(a, q, "power")
    if form == _MAP_ABS or form == _MAP_NEGATIVE:
        h.numbers(h.dtype)
        var words = mapped[AR_ABS](h.made, h.real()) if form == _MAP_ABS else mapped[AR_NEGATE](h.made, h.real())
        return _give(with_numbers(h.made, words^), h.dtype)
    if not (n > 0.0 and n <= 1.7976931348623157e308):
        raise Error("ValueError: mojolearn.sparse.power: n is a finite number above 0: every cell without an entry would become a number")
    var whole = floor(n) == n and n < 1024.0
    var dtype = h.dtype if h.real() or whole else FN_F64
    h.numbers(dtype)
    if whole:
        return _give(with_numbers(h.made, mapped[AR_WHOLE_POWER](h.made, values_dtype_is_real(dtype), Int(n))), dtype)
    return _give(with_numbers(h.made, mapped[AR_POWER](h.made, True, Int(bitcast[DType.uint64](n)))), dtype)


# ---------------------------------------------------------------- folds

comptime _FOLD_SUM = 0
comptime _FOLD_MEAN = 1
comptime _FOLD_MAX = 2
comptime _FOLD_MIN = 3
comptime _FOLD_STORED = 4
comptime _FOLD_NONZERO = 5


def _fold(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var form = q[unsafe_offset=_Q_FORM]
    var h = _held(a, q, "sum")
    var axis = AXIS_ALL
    if q[unsafe_offset=_Q_AXIS + 1] != 0:
        axis = q[unsafe_offset=_Q_AXIS]
        if axis < -2 or axis > 1:
            raise Error("ValueError: axis out of range: a matrix has the axes 0 and 1, got " + String(axis))
        axis = (axis + 2) % 2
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
    var words: List[UInt64]
    if form == _FOLD_SUM:
        words = folded[FOLD_SUM](h.made, real, axis)
        dtype = dtype if real else FN_I64
    elif form == _FOLD_MEAN:
        words = folded[FOLD_SUM](h.made, True, axis, COUNT_NO, bitcast[DType.uint64](Float64(over)))
    elif form == _FOLD_MAX:
        words = folded[FOLD_MAX](h.made, real, axis)
    elif form == _FOLD_MIN:
        words = folded[FOLD_MIN](h.made, real, axis)
    else:
        words = folded[FOLD_SUM](h.made, real, axis, COUNT_STORED if form == _FOLD_STORED else COUNT_NONZERO)
        dtype = FN_I64
    var shape = List[Int]()
    if axis != AXIS_ALL:
        shape.append(len(words))
    return _give_dense(words, shape, dtype, String("result"))


# ---------------------------------------------------------------- places


def _positions(a: FnIntPtr, q: FnIntPtr, address: Int, rank: Int, bound: Int, name: String) raises -> List[Int32]:
    """Positions along an axis of `bound`, the negative ones counted from its end; one number is one position."""
    if q[unsafe_offset=rank] > 1:
        raise Error("IndexError: the " + name + " positions are one number or a vector")
    var given = fn_lent[DType.int64](a[unsafe_offset=address], q[unsafe_offset=rank + 1] if q[unsafe_offset=rank] == 1 else 1)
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
    return got^


def _select(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "select")
    # (an empty list may come without an address, but with its rank of 1)
    var every_row = a[unsafe_offset=_A_ROWS] == 0 and q[unsafe_offset=_Q_ROWS] == 0
    var every_col = a[unsafe_offset=_A_COLUMNS] == 0 and q[unsafe_offset=_Q_COLUMNS] == 0
    var rows = _positions(a, q, _A_ROWS, _Q_ROWS, h.made.rows, String("row"))
    var cols = _positions(a, q, _A_COLUMNS, _Q_COLUMNS, h.made.cols, String("column"))
    return _give(taken(h.made, rows, every_row, cols, every_col, h.real(), SP_CSC if h.made.format == SP_CSC else SP_CSR), h.dtype)


def _asked_places(a: FnIntPtr, q: FnIntPtr, h: Held, mut rows: List[Int32], mut cols: List[Int32]) raises:
    """Pairs of positions; one given alone goes with every one of the other."""
    rows = _positions(a, q, _A_ROWS, _Q_ROWS, h.made.rows, String("row"))
    cols = _positions(a, q, _A_COLUMNS, _Q_COLUMNS, h.made.cols, String("column"))
    if len(rows) != len(cols) and len(rows) == 1:
        rows = List[Int32](length=len(cols), fill=rows[0])
    elif len(rows) != len(cols) and len(cols) == 1:
        cols = List[Int32](length=len(rows), fill=cols[0])
    if len(rows) != len(cols):
        raise Error("IndexError: number of row and column indices differ")


def _values_at(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "values_at")
    var rows = List[Int32]()
    var cols = List[Int32]()
    _asked_places(a, q, h, rows, cols)
    return _give_dense(found(h.made, rows, cols, h.real()), [len(rows)], h.dtype, String("values"))


def _sample(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The other matrix' number at every place this one stores, in data's shape; 0 where it stores none, and for a cell of a table of
    diagonals outside the matrix. No number of this one is read."""
    var who = String("sample")
    var h = _held(a, q, who)
    var given = _other(a, q)
    var dtype = _dtype_of(given, who)
    var y = _other_made(given, dtype, who)
    _alike(h.made, y)
    var rows = List[Int32]()
    var cols = List[Int32]()
    cell_places(h.made, rows, cols)
    var outside = List[Int32](length=len(cols), fill=Int32(0))

    def inward(t: Int) {mut outside, mut cols}:
        if cols[t] < 0:
            outside[t] = 1
            cols[t] = 0

    host_items(inward, len(cols), len(cols))
    if len(cols) == 0:
        return _give_dense(List[UInt64](), h.data.dims, dtype, String("values"))
    var words = found(y, rows, cols, values_dtype_is_real(dtype))

    def none(t: Int) {mut words, imm outside}:
        if outside[t] != 0:
            words[t] = UInt64(0)

    host_items(none, len(words), len(words))
    return _give_dense(words, h.data.dims, dtype, String("values"))


def _put(h: Held, rows: List[Int32], cols: List[Int32], var numbers: List[UInt64]) raises -> Int:
    """The matrix with one number, or a number a place, at the places."""
    if len(numbers) == 1 and len(rows) != 1:
        numbers = List[UInt64](length=len(rows), fill=numbers[0])
    if len(numbers) != len(rows):
        raise Error("ValueError: mojolearn.sparse.set: " + String(len(numbers)) + " values for " + String(len(rows)) + " places")
    var built = h.format == SP_DOK or h.format == SP_LIL
    return _give(_as_type(replaced(h.made, rows, cols, numbers, h.real(), built), h.format, h.real()), h.dtype)


def _set(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var h = _read(a, q, "set")
    var rows = List[Int32]()
    var cols = List[Int32]()
    _asked_places(a, q, h, rows, cols)
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var own = values_dtype_of(x.dtype & 255)
    var numbers = _words_of(x, on_device_array(x), own)
    _recast(numbers, own, h.dtype)
    return _put(h, rows, cols, numbers^)


def _setdiag(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """Numbers along the k-th diagonal: one for all of it, or as many as it has or fewer, from its start."""
    var h = _read(a, q, "setdiag")
    var k = q[unsafe_offset=_Q_K]
    var x = fn_array(a, q, _A_X, _Q_X + 1, _Q_X)
    var own = values_dtype_of(x.dtype & 255)
    var numbers = _words_of(x, on_device_array(x), own)
    _recast(numbers, own, h.dtype)
    if k <= -h.made.rows or k >= h.made.cols:
        raise Error("ValueError: k exceeds array dimensions")
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.sparse.setdiag: values is one number or a vector")
    var length = min(h.made.rows + min(k, 0), h.made.cols - max(k, 0))
    if x.rank() == 1:
        length = min(length, len(numbers))
        numbers.resize(length, UInt64(0))
    var rows = List[Int32](length=length, fill=Int32(0))
    var cols = List[Int32](length=length, fill=Int32(0))

    def one(t: Int) {mut rows, mut cols, imm k}:
        rows[t] = Int32(t - min(k, 0))
        cols[t] = Int32(t + max(k, 0))

    host_items(one, length, 2 * length)
    if length == 0:
        return _give(h.made, h.dtype)
    return _put(h, rows, cols, numbers^)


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
    var h = _read(a, q, "asarray")
    var real = h.real()
    if operation == AF_ASTYPE:
        var dtype = q[unsafe_offset=_Q_ASKED] - 1
        var words = h.made.data.copy()
        _recast(words, h.dtype, dtype)
        return _give(with_numbers(h.made, words^), dtype)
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
            return _give(h.made, h.dtype)
        var height = h.made.data_shape[1] if h.made.format == SP_BSR else 0
        var width = h.made.data_shape[2] if h.made.format == SP_BSR else 0
        return _give(converted(h.made, real, h.made.format, True, height, width), h.dtype)
    var k = q[unsafe_offset=_Q_K]
    k = max(-h.made.rows, min(h.made.cols, k))  # (a diagonal beyond the matrix is empty, as one at its edge is)
    var words = diagonal_of(h.made, real, k)
    if operation == AF_DIAGONAL:
        return _give_dense(words, [len(words)], h.dtype, String("diagonal"))
    return _give_dense([total_of(words^, real)], List[Int](), h.dtype if real else FN_I64, String("trace"))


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
        elif operation >= 0 and operation < AF_OPERATION_COUNT:
            handle = _one(operation, a, q)
        else:
            raise Error("RuntimeError: mojolearn sparse matrix types' entry: unknown operation " + String(operation))
        fn_ints(result)[unsafe_offset=0] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
