# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX COMING IN AND GOING OUT, for every entry of the family (lane w1238, 2026-12-31): whether the arrays of a
matrix fit its format and shape (`matrix_misfit`, out of formats/sparse_npz.mojo, unchanged), a caller's matrix as its entries
(`_entries`, out of formats/sparse_make_entry.mojo, unchanged) and the fields of an answer (`_data_field`, `_index_field`,
`_stored`, likewise). The constructors (formats/sparse_make_entry.mojo), the .npz files (formats/sparse_npz.mojo) and the matrix
types (sparse/array_entry.mojo) read them here, so that an edit of a file's reader rebuilds no matrix type.

Host code over the cores, once per call. No launch, no state."""
from std.builtin.sort import sort
from std.memory import bitcast
from core.d64_words import dcanon
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FnArray
from core.host_column import host_items
from core.hostptr import read_i32
from core.member_convert import member_convert
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.result_array import ResultArray, result_shaped
from core.result_words import result_bytes, result_words
from core.sparse_admit import sparse_coo_triples, sparse_desc_read
from formats.sparse_make_run import Entries, Made, SP_BSR, SP_COO, SP_CSC, SP_DIA
from formats.sparse_values import real_as, values_dtype_is_real, values_dtype_of, whole_as, word_of_f32, words_given

# ---------------------------------------------------------------- whether the arrays make a matrix

comptime _CHECKED_AT_ONCE = 1 << 16


def _first_of(found: List[Int]) -> Int:
    """The first block's find that is one, or -1."""
    for b in range(len(found)):  # small-loop(a verdict a block of 65536 numbers)
        if found[b] >= 0:
            return found[b]
    return -1


def narrowed(words: List[UInt64], mut dst: List[Int32]) -> Int:
    """`dst` becomes the int64 numbers as int32; the place of the first that does not fit one, or -1."""
    dst = List[Int32](length=len(words), fill=Int32(0))
    var found = List[Int](length=(len(words) + _CHECKED_AT_ONCE - 1) // _CHECKED_AT_ONCE, fill=-1)

    def block(b: Int) {mut dst, mut found, imm words}:
        for k in range(b * _CHECKED_AT_ONCE, min((b + 1) * _CHECKED_AT_ONCE, len(words))):  # the block's numbers
            dst[k] = words[k].cast[DType.int32]()  # (the low 32 bits)
            if UInt64(Int(dst[k])) != words[k] and found[b] < 0:
                found[b] = k

    host_items(block, len(found), 4 * len(words))
    return _first_of(found)


def _first_outside(values: List[Int32], bound: Int) -> Int:
    """The place of the first number that is not one of 0 .. bound - 1, or -1."""
    var found = List[Int](length=(len(values) + _CHECKED_AT_ONCE - 1) // _CHECKED_AT_ONCE, fill=-1)

    def block(b: Int) {mut found, imm values, imm bound}:
        for k in range(b * _CHECKED_AT_ONCE, min((b + 1) * _CHECKED_AT_ONCE, len(values))):  # the block's numbers
            if values[k] < 0 or Int(values[k]) >= bound:
                found[b] = k
                return

    host_items(block, len(found), 2 * len(values))
    return _first_of(found)


def _first_fall(values: List[Int32]) -> Int:
    """The place of the first number below the one before it, or -1."""
    var found = List[Int](length=(len(values) + _CHECKED_AT_ONCE - 1) // _CHECKED_AT_ONCE, fill=-1)

    def block(b: Int) {mut found, imm values}:
        for k in range(max(b * _CHECKED_AT_ONCE, 1), min((b + 1) * _CHECKED_AT_ONCE, len(values))):  # the block's numbers
            if values[k] < values[k - 1]:
                found[b] = k
                return

    host_items(block, len(found), 2 * len(values))
    return _first_of(found)


def _outside(name: String, values: List[Int32], bound: Int) -> String:
    var at = _first_outside(values, bound)
    if at < 0:
        return String()
    return "the number " + String(Int(values[at])) + " in '" + name + "', outside a matrix of " + String(bound)


def matrix_misfit(made: Made) -> String:
    """Why the arrays are no matrix of their format and shape, as words after "holds", or nothing. Every length, offset and
    index a reader of the matrix would follow is held against what is there: the one check of a file read and of the arrays
    a caller gives to be written."""
    var rank = len(made.data_shape)
    var entries = made.data_shape[0] if rank > 0 else 0
    if made.format == SP_COO:
        if rank != 1 or len(made.row) != entries or len(made.col) != entries:
            return "'row', 'col' and 'data' of different lengths"
        var why = _outside("row", made.row, made.rows)
        if why.byte_length() > 0:
            return why^
        return _outside("col", made.col, made.cols)
    if made.format == SP_DIA:
        if rank != 2 or len(made.offsets) != entries:
            return String(len(made.offsets)) + " offsets for the diagonals of 'data'"
        var ordered = made.offsets.copy()
        sort(ordered)
        for k in range(1, len(ordered)):  # small-loop(the diagonals)
            if ordered[k] == ordered[k - 1]:
                return "the diagonal " + String(Int(ordered[k])) + " twice in 'offsets'"
        return String()
    var height = 1
    var width = 1
    if made.format == SP_BSR and rank == 3:
        height = made.data_shape[1]
        width = made.data_shape[2]
    if rank != (3 if made.format == SP_BSR else 1) or len(made.indices) != entries or height < 1 or width < 1:
        return "'indices' and 'data' that do not go together"
    if made.rows % height != 0 or made.cols % width != 0:
        return "blocks that do not fill its shape"
    var lines = made.cols if made.format == SP_CSC else made.rows // height
    if len(made.indptr) != lines + 1 or made.indptr[0] != 0 or Int(made.indptr[lines]) != len(made.indices):
        return "an 'indptr' that does not fit its shape and 'indices'"
    var fall = _first_fall(made.indptr)
    if fall >= 0:
        return "an 'indptr' that falls at " + String(fall)
    return _outside("indices", made.indices, made.rows if made.format == SP_CSC else made.cols // width)


# ---------------------------------------------------------------- the caller's matrices


def _sparse_word(dtype: Int) -> Bool:
    return (dtype & MEMBER_LAYOUT_SPARSE) != 0


def _shape_of(x: FnArray, who: String, item: Int) raises -> Tuple[Int, Int]:
    """A matrix' rows and columns: a vector is one row, a number one cell."""
    if x.rank() == 2:
        return (x.dims[0], x.dims[1])
    if x.rank() == 1:
        return (1, x.dims[0])
    if x.rank() == 0:
        return (1, 1)
    raise Error("ValueError: mojolearn.sparse." + who + ": item " + String(item) + " has " + String(x.rank())
                + " dimensions; a matrix has 2")


def _dtype_of(x: FnArray, who: String) raises -> Int:
    """The dtype its numbers have in the answer."""
    if not _sparse_word(x.dtype):
        return values_dtype_of(x.dtype & 255)
    var d = sparse_desc_read(x.address, x.dims[0], x.dims[1], "sparse." + who)
    return FN_F64 if d.data == 0 else values_dtype_of(d.data_dtype)


def _recast(mut words: List[UInt64], given: Int, dtype: Int):
    """Values of dtype `given` as values of `dtype`."""
    if given == dtype or (values_dtype_is_real(given) and dtype == FN_F64) or (not values_dtype_is_real(given) and dtype == FN_I64):
        return
    var real = values_dtype_is_real(given)

    def one(k: Int) {mut words, imm real, imm dtype}:
        words[k] = real_as(bitcast[DType.float64](words[k]), dtype) if real else whole_as(Int(words[k].cast[DType.int64]()), dtype)

    host_items(one, len(words), 2 * len(words))


def _sparse_entries(x: FnArray, dtype: Int, who: String) raises -> Entries:
    """The entries of a sparse argument in stored order; the core's admission checks its structure."""
    var d = sparse_desc_read(x.address, x.dims[0], x.dims[1], "sparse." + who)
    var values = d.data
    d.data = 0  # (the structure alone: the values are read below in their own dtype)
    var held = sparse_coo_triples(d, "sparse." + who)
    var got = Entries(d.rows, d.cols, values_dtype_is_real(dtype))
    if d.nnz == 0:
        return got^
    got.row = read_i32(held.block[0], d.nnz)
    got.col = read_i32(held.block[1], d.nnz)
    _ = held^  # read through its addresses above
    var own = values_dtype_of(d.data_dtype)
    if values != 0 and own != d.data_dtype:  # (a narrow number: once into the dtype it is held as)
        if own == FN_F32:
            var wide = List[Float32](length=d.nnz, fill=Float32(0))
            member_convert(values, d.data_dtype, 1, Int(wide.unsafe_ptr()), FN_F32, d.nnz, 1, False)
            got.value = words_given(Int(wide.unsafe_ptr()), FN_F32, d.nnz, dtype)
            _ = len(wide)
        else:
            var wide = List[Int64](length=d.nnz, fill=Int64(0))
            member_convert(values, d.data_dtype, 1, Int(wide.unsafe_ptr()), FN_I64, d.nnz, 1, False)
            got.value = words_given(Int(wide.unsafe_ptr()), FN_I64, d.nnz, dtype)
            _ = len(wide)
        return got^
    got.value = words_given(values, d.data_dtype, d.nnz, dtype)
    return got^


def _dense_entries(x: FnArray, rows: Int, cols: Int, dtype: Int, zeros_too: Bool) raises -> Entries:
    """The numbers of a dense matrix that are not zero (a NaN is an entry), row by row; `zeros_too`: all of them."""
    var own = values_dtype_of(x.dtype & 255)
    var got = Entries(rows, cols, values_dtype_is_real(dtype))
    var words = words_given(x.address, x.dtype & 255, rows * cols, own)
    var real = values_dtype_is_real(own)
    var ends = List[Int](length=rows + 1, fill=0)

    def count(r: Int) {mut ends, imm words, imm cols, imm real, imm zeros_too}:
        var c = 0
        for j in range(cols):  # row r
            if zeros_too or (bitcast[DType.float64](words[r * cols + j]) != 0.0 if real else words[r * cols + j] != 0):
                c += 1
        ends[r + 1] = c

    host_items(count, rows, rows * cols)
    for r in range(rows):  # the running sum (serial by nature)
        ends[r + 1] += ends[r]
    var n = ends[rows]
    var row = List[Int32](length=n, fill=Int32(0))
    var col = List[Int32](length=n, fill=Int32(0))
    var value = List[UInt64](length=n, fill=UInt64(0))

    def fill(r: Int) {mut row, mut col, mut value, imm ends, imm words, imm cols, imm real}:
        var at = ends[r]
        var all = ends[r + 1] - at == cols
        for j in range(cols):  # row r
            var w = words[r * cols + j]
            if all or (bitcast[DType.float64](w) != 0.0 if real else w != 0):
                row[at] = Int32(r)
                col[at] = Int32(j)
                value[at] = w
                at += 1

    host_items(fill, rows, 2 * rows * cols)
    _recast(value, own, dtype)
    got.row = row^
    got.col = col^
    got.value = value^
    return got^


def _entries(x: FnArray, dtype: Int, who: String, item: Int = 0, zeros_too: Bool = False) raises -> Entries:
    if _sparse_word(x.dtype):
        return _sparse_entries(x, dtype, who)
    var shape = _shape_of(x, who, item)
    return _dense_entries(x, shape[0], shape[1], dtype, zeros_too)


# ---------------------------------------------------------------- the answer


def _index_field(var name: String, values: List[Int32]) -> ResultArray:
    return result_words(name^, values)


def _data_field(made: Made, dtype: Int, var name: String) raises -> ResultArray:
    """The values in their dtype, a NaN as the one quiet NaN."""
    return words_field(made.data, made.data_shape, dtype, name^)


def words_field(data: List[UInt64], shape: List[Int], dtype: Int, var name: String) raises -> ResultArray:
    """Words of a matrix' values (formats/sparse_values.mojo) as a field of `dtype`, a NaN as the one quiet NaN."""
    var n = len(data)
    if dtype == FN_F64 or dtype == FN_I64:
        var words = List[UInt64](length=n, fill=UInt64(0))
        var real = dtype == FN_F64

        def wide(k: Int) {mut words, imm data, imm real}:
            words[k] = dcanon(data[k]) if real else data[k]

        host_items(wide, n, n)
        return result_shaped(name^, dtype, shape, result_bytes(words.unsafe_ptr(), n))
    var narrow = List[UInt32](length=n, fill=UInt32(0))
    var real = dtype == FN_F32

    def half(k: Int) {mut narrow, imm data, imm real}:
        narrow[k] = word_of_f32(data[k]) if real else data[k].cast[DType.uint32]()

    host_items(half, n, n)
    return result_shaped(name^, dtype, shape, result_bytes(narrow.unsafe_ptr(), n))


def _stored(made: Made) -> Int:
    """The entries stored, as the reference counts them: a table of diagonals counts its cells inside the matrix."""
    if made.format != SP_DIA:
        return len(made.data)
    var total = 0
    var width = min(made.data_shape[1], made.cols)
    for k in range(len(made.offsets)):  # small-loop(the diagonals)
        var offset = Int(made.offsets[k])
        total += max(min(made.rows + offset, width) - max(offset, 0), 0)
    return total
