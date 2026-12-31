# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE SPARSE CONSTRUCTORS (lane w1000, 2026-12-28): the table "mojolearn.sparse_make.functions.v1"
(formats/function_rows_sparse_make.mojo routes it; core/schema/functions/sparse_construct.json describes it): scipy.sparse's
construction functions, find, tril, triu, save_npz and load_npz.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SPARSE_MAKE_FN_ADDRESSES): 0 the matrix A, or spdiags' table; 1 B; 2 the list of blocks or of diagonals; 3 the
    offsets (int64); 4 the shape, or the axes (int64); 5 the blocks of each row of blocks; 6 the path
    expand_dims' A: its rank and extents where spdiags' table has them (38, 39 .. 46), the axis in 35
  ints (SPARSE_MAKE_FN_INTS): 0 A's dtype word, 1, 2 its rows and columns; 3 B's, 4, 5 its; 6 the format (SP_*; SP_OWN: None), 7 the dtype
    asked for (its code + 1; 0: the values' own), 8 k, 9 m, 10 n, 11 n given; 12 the offsets' rank, 13 .. 20 extents; 21 the shape's
    rank, 22 .. 29 extents; 30 the seed, 31 given; 32 the path's bytes; 33 compressed; 34 the rows of blocks; 35, 36 the two
    axes; 37 permute_dims' copy, met by every answer; 38 the rank of spdiags' table, 39 .. 46 its extents; 47 the
    answer of a call of numbers alone stays on the device
  save_npz' dia and bsr matrices (no sparse argument: address 0 is 0): addresses 1 data, 3 offsets, 4 shape, 2 indices, 5
    indptr (int64); ints 3 data's dtype word, 38 its rank, 39 .. 46 its extents, 4 and 5 the counts of indices and indptr
  floats: 0 the density
THE RESULT: a matrix in its format by the reference's names (`_answer`); find's three arrays; save_npz none.

TWO NAMES, ONE OPERATION. SciPy has eye and eye_array, diags and diags_array, bmat and block_array, random, rand and
random_array because it has two families of classes; each pair runs one operation here.

The caller's arrays are admitted on the host (checked, a dense matrix' numbers that are not zero listed row by row: the
core's admission of a sparse argument, core/sparse_admit.mojo and core/sparse_typed.mojo, does the same), and the entries
are made on the column (formats/sparse_make_run.mojo). ON THE DEVICE a matrix, a block or a diagonal that a session has there
is read there, dense or sparse, and the answer's arrays stay (audit w1238a); the offsets of a dia answer, its shape and its
counts are the host's, and save_npz' matrix comes home to be written. Once per call; no state."""
from std.math import floor
from core.device_lent import on_device_array
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import (
    FN_F32, FN_F64, FN_I32, FN_I64, FnArray, FnIntPtr, field_i64, fields_mint, fn_array, fn_floats, fn_ints,
    fn_lent, fn_numbers, fn_text,
)
from core.fn_f5_shared import f5_text_field
from core.fn_words import fn_given
from core.host_ran import HOST_RAN_REPORTS
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray, result_ran_on_cpu
from core.result_words import result_words
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.sparse_admit import SPARSE_CSC, SPARSE_CSR, sparse_desc_read
from formats.sparse_make_body import KEEP_LOWER, KEEP_UPPER
from formats.sparse_make_run import (
    MAKE_HOME, Made, SP_BSR, SP_COO, SP_CSC, SP_CSR, SP_DIA, SP_OWN, make_diagonals, make_found, make_from, make_kron,
    make_kronsum, make_part, make_random, make_stack, make_table, shape_checked, Entries,
)
from formats.sparse_lent import LP_COL, LP_INDICES, LP_INDPTR, LP_ROW, Numbers
from formats.sparse_matrix import (
    _dtype_of, _entries, _index_field, _shape_of, _sparse_entries, _sparse_word, _stored, data_field, matrix_misfit, narrowed,
    numbers_given, place_field,
)
from formats.sparse_npz import format_name, npz_load, npz_save
from formats.sparse_values import values_dtype_is_real, values_dtype_of, values_dtype_with, whole_as, words_given

comptime SPARSE_MAKE_FN_ABI = "mojolearn.sparse_make.functions.v1"
comptime SPARSE_MAKE_FN_KRON = 0
comptime SPARSE_MAKE_FN_KRONSUM = 1
comptime SPARSE_MAKE_FN_TRIL = 2
comptime SPARSE_MAKE_FN_TRIU = 3
comptime SPARSE_MAKE_FN_FIND = 4
comptime SPARSE_MAKE_FN_HSTACK = 5
comptime SPARSE_MAKE_FN_VSTACK = 6
comptime SPARSE_MAKE_FN_BLOCK_ARRAY = 7
comptime SPARSE_MAKE_FN_BLOCK_DIAG = 8
comptime SPARSE_MAKE_FN_EYE = 9
comptime SPARSE_MAKE_FN_DIAGS = 10
comptime SPARSE_MAKE_FN_SPDIAGS = 11
comptime SPARSE_MAKE_FN_RANDOM = 12
comptime SPARSE_MAKE_FN_RANDOM_ARRAY = 13
comptime SPARSE_MAKE_FN_SWAPAXES = 14
comptime SPARSE_MAKE_FN_PERMUTE_DIMS = 15
comptime SPARSE_MAKE_FN_MATRIX_TRANSPOSE = 16
comptime SPARSE_MAKE_FN_SAVE_NPZ = 17
comptime SPARSE_MAKE_FN_LOAD_NPZ = 18
comptime SPARSE_MAKE_FN_IDENTITY = 19
comptime SPARSE_MAKE_FN_EXPAND_DIMS = 20
comptime SPARSE_MAKE_FN_OPERATION_COUNT = 21
#: (the operations as text: the generator's entry check and tools/ops/check_hand_numbers.py)
comptime SPARSE_MAKE_FN_OPERATIONS = "0 kron -;1 kronsum -;2 tril -;3 triu -;4 find -;5 hstack -;6 vstack -;7 block_array -;8 block_diag -;9 eye -;10 diags -;11 spdiags -;12 random density;13 random_array density;14 swapaxes -;15 permute_dims -;16 matrix_transpose -;17 save_npz -;18 load_npz -;19 identity -;20 expand_dims -"
comptime SPARSE_MAKE_FN_ADDRESSES = 7
comptime SPARSE_MAKE_FN_INTS = 48
comptime SPARSE_MAKE_FN_FLOATS = 1

comptime _OWN_DTYPE = -1


# ---------------------------------------------------------------- the caller's matrices (formats/sparse_matrix.mojo)


def _matrix(a: FnIntPtr, q: FnIntPtr, address: Int, at: Int) -> FnArray:
    """A or B of the request."""
    return FnArray(a[unsafe_offset=address], q[unsafe_offset=at], [q[unsafe_offset=at + 1], q[unsafe_offset=at + 2]])


def _whole_list(a: FnIntPtr, q: FnIntPtr, address: Int, rank: Int) raises -> List[Int]:
    """An int64 array of the request (the offsets, the shape, the axes), one number or several."""
    var x = fn_array(a, q, address, rank, -1)
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.sparse: the offsets, a shape and axes are one number or a list of numbers")
    var got = List[Int]()
    var src = fn_lent[DType.int64](x.address, x.count())
    for k in range(len(src)):  # small-loop(a shape, the axes or the diagonals)
        got.append(Int(src[k]))
    return got^


# ---------------------------------------------------------------- the answer


def _answer(var made: Made, dtype: Int, on_host: Bool = False) raises -> Int:
    var fields = List[ResultArray]()
    fields.append(f5_text_field("format", [format_name(made.format)], 0))
    var shape: List[Int64] = [Int64(made.rows), Int64(made.cols)]
    fields.append(result_words("shape", shape))
    fields.append(field_i64("nnz", _stored(made)))
    fields.append(data_field(made, dtype, "data"))
    if made.format == SP_COO:
        fields.append(place_field(made, LP_ROW, "row"))
        fields.append(place_field(made, LP_COL, "col"))
    elif made.format == SP_DIA:
        fields.append(_index_field("offsets", made.offsets))
    else:
        fields.append(place_field(made, LP_INDICES, "indices"))
        fields.append(place_field(made, LP_INDPTR, "indptr"))
    comptime if HOST_RAN_REPORTS:
        if on_host:
            result_ran_on_cpu(fields, "the file is read into host memory")
    return fields_mint(fields^)


def sparse_formatted(descriptor: Int, rows: Int, cols: Int, format: Int) raises -> Int:
    """The matrix of a sparse descriptor in `format` (SP_*), its values in their own dtype: the RESULT a constructor answers,
    for a function of another unit that offers scipy.sparse's formats (formats/seam_sparse_make.mojo). Once per such call."""
    comptime who = "sparse_format"
    var x = FnArray(descriptor, MEMBER_LAYOUT_SPARSE, [rows, cols])
    var dtype = _dtype_of(x, who)
    return _answer(make_from(_sparse_entries(x, dtype, who), format), dtype)


# ---------------------------------------------------------------- the operations


def _asked(q: FnIntPtr, own: Int) -> Int:
    return own if q[unsafe_offset=7] == 0 else q[unsafe_offset=7] - 1


def _format(q: FnIntPtr, own: Int) -> Int:
    """The format asked for; `own` where the caller left it to the function (format=None)."""
    return own if q[unsafe_offset=6] == SP_OWN else q[unsafe_offset=6]


def _format_held(x: FnArray, who: String) raises -> Int:
    """The format a sparse argument has; SP_COO for a dense one."""
    if not _sparse_word(x.dtype):
        return SP_COO
    var d = sparse_desc_read(x.address, x.dims[0], x.dims[1], "sparse." + who)
    return SP_CSR if d.layout == SPARSE_CSR else (SP_CSC if d.layout == SPARSE_CSC else SP_COO)


def _format_of_all(items: List[FnArray], who: String) raises -> Int:
    """What the reference's stacks answer without a format: csr for csr blocks alone, csc for csc ones, else coo."""
    var first = _format_held(items[0], who)
    for k in range(1, len(items)):  # driver-loop: over the blocks
        if _format_held(items[k], who) != first:
            return SP_COO
    return first


def _pair(a: FnIntPtr, q: FnIntPtr, sum: Bool) raises -> Int:
    var who = String("kronsum" if sum else "kron")
    var x = _matrix(a, q, 0, 0)
    var y = _matrix(a, q, 1, 3)
    if sum and x.dims[0] != x.dims[1]:
        raise Error("ValueError: A is not square")
    if sum and y.dims[0] != y.dims[1]:
        raise Error("ValueError: B is not square")
    var dtype = values_dtype_with(_dtype_of(x, who), _dtype_of(y, who))
    var first = _entries(x, dtype, who)
    var second = _entries(y, dtype, who)
    if sum:
        return _answer(make_kronsum(first, second, _format(q, SP_CSR)), dtype)
    return _answer(make_kron(first, second, _format(q, SP_COO)), dtype)


def _one(a: FnIntPtr, q: FnIntPtr, operation: Int) raises -> Int:
    """tril, triu, find and the transposes: one matrix."""
    var x = _matrix(a, q, 0, 0)
    var turned = operation == SPARSE_MAKE_FN_MATRIX_TRANSPOSE
    var who = String("tril")
    if operation == SPARSE_MAKE_FN_TRIU:
        who = "triu"
    elif operation == SPARSE_MAKE_FN_FIND:
        who = "find"
    elif operation == SPARSE_MAKE_FN_MATRIX_TRANSPOSE:
        who = "matrix_transpose"
    elif operation == SPARSE_MAKE_FN_SWAPAXES:
        who = "swapaxes"
        var first = q[unsafe_offset=35]
        var second = q[unsafe_offset=36]
        if first < -2 or first > 1 or second < -2 or second > 1:
            raise Error("ValueError: Invalid axis: a matrix has the axes 0 and 1, got " + String(first) + " and " + String(second))
        turned = (first + 2) % 2 != (second + 2) % 2
    elif operation == SPARSE_MAKE_FN_PERMUTE_DIMS:
        who = "permute_dims"
        turned = True  # (None: the axes in reverse)
        if a[unsafe_offset=4] != 0:
            var axes = _whole_list(a, q, 4, 21)
            if len(axes) != 2 or min(axes[0], axes[1]) < -2 or max(axes[0], axes[1]) > 1 or (axes[0] + 2) % 2 == (axes[1] + 2) % 2:
                raise Error("ValueError: mojolearn.sparse.permute_dims: axes are the numbers 0 and 1 of a matrix, each once")
            turned = (axes[0] + 2) % 2 == 1
    var dtype = _dtype_of(x, who)
    var e = _entries(x, dtype, who)
    if operation == SPARSE_MAKE_FN_FIND:
        var made = make_found(e)
        var fields = List[ResultArray]()
        fields.append(place_field(made, LP_ROW, "I"))
        fields.append(place_field(made, LP_COL, "J"))
        fields.append(data_field(made, dtype, "V"))
        return fields_mint(fields^)
    if operation == SPARSE_MAKE_FN_TRIL or operation == SPARSE_MAKE_FN_TRIU:
        var what = KEEP_LOWER if operation == SPARSE_MAKE_FN_TRIL else KEEP_UPPER
        # (a diagonal beyond the matrix keeps all of it or nothing, as one at its edge does)
        var k = max(-2147483647, min(2147483647, q[unsafe_offset=8]))
        return _answer(make_part(e, what, k, _format(q, SP_COO)), dtype)
    # the reference: axes in their own order are the matrix in its own format; a transpose is coo, but matrix_transpose reads
    # a csr matrix' arrays as a csc one's and the reverse
    var format = SP_COO
    var held = _format_held(x, who)
    if not turned:
        format = held
    elif operation == SPARSE_MAKE_FN_MATRIX_TRANSPOSE and held != SP_COO:
        format = SP_CSC if held == SP_CSR else SP_CSR
    return _answer(make_from(e, format, turned), dtype)


def _expand(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`expand_dims(A, axis)` of one axis: a row (axis 0) or a column (axis 1), as coo. Of a matrix it would have three axes, which no
    matrix here has."""
    comptime who = "expand_dims"
    var x = fn_array(a, q, 0, 38, 0)
    var rank = 2 if _sparse_word(x.dtype) else x.rank()
    if rank != 1:
        raise Error("ValueError: mojolearn.sparse.expand_dims: A has one axis, so that the answer is a matrix; of " + String(rank)
                    + " axes it would have " + String(rank + 1) + ", which no matrix here has")
    var axis = q[unsafe_offset=35]
    if axis < -2 or axis > 1:
        raise Error("ValueError: mojolearn.sparse.expand_dims: axis is 0 or 1 (or -2, -1) of the matrix answered, got " + String(axis))
    var dtype = _dtype_of(x, who)
    return _answer(make_from(_entries(x, dtype, who), SP_COO, (axis + 2) % 2 == 1), dtype)  # (a vector's entries are one row's)


def _stack(a: FnIntPtr, q: FnIntPtr, operation: Int) raises -> Int:
    """hstack, vstack, block_array (bmat) and block_diag: blocks, each with its place."""
    var items = fn_array_list(a[unsafe_offset=2])
    var who = String("block_array")
    var counts = List[Int]()  # the blocks of each row of blocks
    if operation == SPARSE_MAKE_FN_HSTACK:
        who = "hstack"
        counts.append(len(items))
    elif operation == SPARSE_MAKE_FN_VSTACK:
        who = "vstack"
        for _ in range(len(items)):  # small-loop(the blocks)
            counts.append(1)
    elif operation == SPARSE_MAKE_FN_BLOCK_DIAG:
        who = "block_diag"
    else:
        var given = fn_numbers(a[unsafe_offset=5], q[unsafe_offset=34] if a[unsafe_offset=5] != 0 else 0)
        var total = 0
        for k in range(len(given)):  # small-loop(the rows of blocks)
            counts.append(Int(given[k]))
            total += counts[k]
            if counts[k] != counts[0]:
                raise Error("ValueError: blocks must be 2-D")
        if total != len(items):
            raise Error("ValueError: blocks must be 2-D")
    if len(items) == 0:
        raise Error("ValueError: need at least one array to concatenate" if operation == SPARSE_MAKE_FN_BLOCK_DIAG
                    else "ValueError: blocks must be 2-D")
    # a block of shape (0, 0) is no block
    var shapes_r = List[Int]()
    var shapes_c = List[Int]()
    var own = _OWN_DTYPE
    for k in range(len(items)):  # driver-loop: over the blocks
        var shape = _shape_of(items[k], who, k)
        shapes_r.append(shape[0])
        shapes_c.append(shape[1])
        if shape[0] > 0 or shape[1] > 0:
            var here = _dtype_of(items[k], who)
            own = here if own == _OWN_DTYPE else values_dtype_with(own, here)
    var dtype = _asked(q, FN_F64 if own == _OWN_DTYPE else own)
    var first_row = List[Int]()
    var first_col = List[Int]()
    var rows = 0
    var cols = 0
    if operation == SPARSE_MAKE_FN_BLOCK_DIAG:
        for k in range(len(items)):  # driver-loop: over the blocks
            first_row.append(rows)
            first_col.append(cols)
            rows += shapes_r[k]
            cols += shapes_c[k]
    else:
        var across = counts[0]
        var heights = List[Int](length=len(counts), fill=0)
        var widths = List[Int](length=across, fill=0)
        for k in range(len(items)):  # driver-loop: over the blocks
            var i = k // across
            var j = k - i * across
            if shapes_r[k] == 0 and shapes_c[k] == 0:
                continue
            var place = String(i) + "," + String(j)
            if heights[i] == 0:
                heights[i] = shapes_r[k]
            elif heights[i] != shapes_r[k]:
                raise Error("ValueError: blocks[" + String(i) + ",:] has incompatible row dimensions. Got blocks[" + place
                            + "].shape[0] == " + String(shapes_r[k]) + ", expected " + String(heights[i]) + ".")
            if widths[j] == 0:
                widths[j] = shapes_c[k]
            elif widths[j] != shapes_c[k]:
                raise Error("ValueError: blocks[:," + String(j) + "] has incompatible column dimensions. Got blocks[" + place
                            + "].shape[1] == " + String(shapes_c[k]) + ", expected " + String(widths[j]) + ".")
        var starts = List[Int]()
        for j in range(across):  # small-loop(the columns of blocks)
            starts.append(cols)
            cols += widths[j]
        for i in range(len(counts)):  # small-loop(the rows of blocks)
            for j in range(across):  # small-loop(its blocks)
                first_row.append(rows)
                first_col.append(starts[j])
            rows += heights[i]
    var blocks = List[Entries]()
    for k in range(len(items)):  # driver-loop: over the blocks
        # (block_diag stores a dense matrix' zeros, as the reference does, but not those of a number or a list of numbers)
        blocks.append(_entries(items[k], dtype, who, k, operation == SPARSE_MAKE_FN_BLOCK_DIAG and items[k].rank() == 2))
    var format = _format(q, SP_COO if operation == SPARSE_MAKE_FN_BLOCK_DIAG else _format_of_all(items, who))
    return _answer(make_stack(blocks, first_row, first_col, rows, cols, values_dtype_is_real(dtype), format, who), dtype)


def _eye(q: FnIntPtr, square: Bool) raises -> Int:
    """`eye(m, n, k)`: ones on diagonal k; `identity(n)`."""
    var n = q[unsafe_offset=10]
    var m = n if square else q[unsafe_offset=9]
    if not square and not fn_given(q, 11):
        n = m
    if m < 0 or n < 0:
        raise Error("ValueError: mojolearn.sparse.eye: m and n are not negative, got " + String(m) + " and " + String(n))
    var dtype = _asked(q, FN_F64)
    var one = List[Numbers]()
    one.append(Numbers([whole_as(1, dtype)], dtype))
    var k = 0 if square else q[unsafe_offset=8]
    if k < -m or k > n:  # (one at the edge is an empty diagonal)
        raise Error("ValueError: Offset " + String(k) + " (index 0) out of bounds")
    return _answer(make_diagonals(one^, [0, 1], [k], m, n, values_dtype_is_real(dtype), _format(q, SP_CSR), _keeps(q, dtype)),
                   dtype)


def _keeps(q: FnIntPtr, dtype: Int) -> Int:
    """`keeps` of eye, identity and the random matrices, which are lent nothing: a session of the device keeps their answers
    there (schema "device_answers")."""
    if q[unsafe_offset=47] == 0:
        return MAKE_HOME
    return dtype


def _diags(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`diags(diagonals, offsets, shape)`: numbers alone with one offset are one diagonal."""
    var items = fn_array_list(a[unsafe_offset=2])
    var offsets: List[Int] = [0]
    var several = False
    if a[unsafe_offset=3] != 0:
        offsets = _whole_list(a, q, 3, 12)
        several = q[unsafe_offset=12] == 1
    var numbers = not several and (len(items) == 0 or items[0].rank() == 0)
    if not numbers and len(items) != len(offsets):
        raise Error("ValueError: Different number of diagonals and offsets.")
    if len(offsets) == 0:
        raise Error("ValueError: Different number of diagonals and offsets.")
    var own = FN_F32
    var starts: List[Int] = [0]
    var total = 0
    var there = List[Bool]()
    for j in range(len(items)):  # driver-loop: over the diagonals
        there.append(on_device_array(items[j]))
        if items[j].rank() > 1:
            raise Error("ValueError: mojolearn.sparse.diags: diagonal " + String(j) + " has " + String(items[j].rank())
                        + " dimensions; a diagonal has 1")
        # (the reference's np.common_type: integers become float64)
        own = values_dtype_with(own, items[j].dtype & 255) if (items[j].dtype & 255) != FN_I32 and (items[j].dtype & 255) != FN_I64 else FN_F64
        total += items[j].count()
        if not numbers:
            starts.append(total)
    if numbers:
        starts.append(total)
    var dtype = _asked(q, FN_F64 if len(items) == 0 else own)
    var words = List[Numbers]()
    for j in range(len(items)):  # driver-loop: over the diagonals
        words.append(numbers_given(items[j], there[j], dtype))
    var rows = starts[1] + abs(offsets[0])
    var cols = rows
    if a[unsafe_offset=4] != 0:
        var shape = _whole_list(a, q, 4, 21)
        if len(shape) != 2:
            raise Error("ValueError: mojolearn.sparse.diags: shape is (rows, columns), got " + String(len(shape)) + " numbers")
        rows = shape[0]
        cols = shape[1]
    for j in range(len(offsets)):  # driver-loop: over the diagonals
        var length = min(min(rows + offsets[j], cols - offsets[j]), min(rows, cols))
        var given = starts[j + 1] - starts[j]
        if length < 0:
            raise Error("ValueError: Offset " + String(offsets[j]) + " (index " + String(j) + ") out of bounds")
        # (a longer diagonal is cut to the matrix, one number fills it)
        if given < length and given != 1:
            raise Error("ValueError: Diagonal length (index " + String(j) + ": " + String(given) + " at offset "
                        + String(offsets[j]) + ") does not agree with array size (" + String(rows) + ", " + String(cols) + ").")
        for i in range(j):  # small-loop(the diagonals before it)
            if offsets[i] == offsets[j]:
                raise Error("ValueError: offset array contains duplicate values")
    return _answer(make_diagonals(words^, starts, offsets, rows, cols, values_dtype_is_real(dtype), _format(q, SP_CSR)), dtype)


def _spdiags(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var x = fn_array(a, q, 0, 38, 0)
    var there = on_device_array(x)
    if x.rank() == 1:  # (a vector: one diagonal)
        x.dims = [1, x.dims[0]]
    if x.rank() != 2:
        raise Error("ValueError: data array must have rank 2")
    var offsets = _whole_list(a, q, 3, 12)
    if len(offsets) != x.dims[0]:
        raise Error("ValueError: number of diagonals (" + String(x.dims[0]) + ") does not match the number of offsets ("
                    + String(len(offsets)) + ")")
    for j in range(len(offsets)):  # small-loop(the diagonals)
        for i in range(j):  # small-loop(the diagonals before it)
            if offsets[i] == offsets[j]:
                raise Error("ValueError: offset array contains duplicate values")
        if abs(offsets[j]) > 2147483646:
            raise Error("ValueError: mojolearn.sparse.spdiags: offset " + String(offsets[j]) + " does not fit an int32")
    var rows = x.dims[1]
    var cols = x.dims[1]
    if a[unsafe_offset=4] != 0:
        var shape = _whole_list(a, q, 4, 21)
        if fn_given(q, 11):
            if len(shape) != 1:
                raise Error("ValueError: mojolearn.sparse.spdiags: m is one number where n is given")
            rows = shape[0]
            cols = q[unsafe_offset=10]
        elif len(shape) == 2:
            rows = shape[0]
            cols = shape[1]
        else:
            raise Error("ValueError: mojolearn.sparse.spdiags: give m and n, or m as (rows, columns)")
    elif fn_given(q, 11):
        raise Error("ValueError: mojolearn.sparse.spdiags: give m with n")
    var dtype = values_dtype_of(x.dtype)
    var words = numbers_given(x, there, dtype)
    return _answer(make_table(words^, x.dims[1], offsets, rows, cols, values_dtype_is_real(dtype), _format(q, SP_CSR), "spdiags"), dtype)


def _random(a: FnIntPtr, q: FnIntPtr, density: Float64, array: Bool) raises -> Int:
    var rows = q[unsafe_offset=9]
    var cols = q[unsafe_offset=10]
    if array:
        var shape = _whole_list(a, q, 4, 21)
        if len(shape) != 2:
            raise Error("ValueError: mojolearn.sparse.random_array: shape is (rows, columns), got " + String(len(shape))
                        + " numbers; a matrix has 2 dimensions")
        rows = shape[0]
        cols = shape[1]
    if not (density >= 0.0 and density <= 1.0):
        raise Error("ValueError: density expected to be 0 <= density <= 1")
    if rows < 0 or cols < 0 or rows > 2147483646 or cols > 2147483646:
        raise Error("ValueError: mojolearn.sparse.random: a matrix of (" + String(rows) + ", " + String(cols) + ") is not made")
    # Python's round: to the nearest, a half to the even one
    var exact = density * Float64(rows * cols)
    var count = Int(floor(exact))
    var rest = exact - Float64(count)
    if rest > 0.5 or (rest == 0.5 and count % 2 == 1):
        count += 1
    count = min(count, rows * cols)
    var seed = q[unsafe_offset=30] if fn_given(q, 31) else Int(seed_of_none(SEED_NONE_SAMPLER, "sparse.random"))
    var dtype = _asked(q, FN_F64)
    var made = make_random(rows, cols, count, seed, values_dtype_is_real(dtype), _format(q, SP_COO), _keeps(q, dtype))
    return _answer(made^, dtype)


def _save(a: FnIntPtr, q: FnIntPtr) raises:
    """`save_npz(file, matrix, compressed)`: the matrix in its own format. A csr, csc or coo one is a sparse argument; a dia or
    bsr one, which the C interface's sparse descriptor has no layout for, is given by its arrays, and those are written."""
    var path = fn_text(a[unsafe_offset=6], q[unsafe_offset=32])
    var compressed = q[unsafe_offset=33] != 0
    if a[unsafe_offset=0] == 0:
        var dtype = values_dtype_of(q[unsafe_offset=3] & 255)
        npz_save(path, _made_of_arrays(a, q, dtype), dtype, compressed)
        return
    var x = _matrix(a, q, 0, 0)
    if not _sparse_word(x.dtype):
        raise Error("TypeError: mojolearn.sparse.save_npz: matrix is a sparse matrix, got a dense array")
    var dtype = _dtype_of(x, "save_npz")
    npz_save(path, make_from(_entries(x, dtype, "save_npz"), _format_held(x, "save_npz")), dtype, compressed)


def _index_list(a: FnIntPtr, address: Int, count: Int, name: String) raises -> List[Int32]:
    """An int64 array of a matrix as int32."""
    var words = words_given(a[unsafe_offset=address], FN_I64, count if a[unsafe_offset=address] != 0 else 0, FN_I64)
    var got = List[Int32]()
    if narrowed(words, got) >= 0:
        raise Error("ValueError: mojolearn.sparse.save_npz: a number in '" + name + "' does not fit an int32")
    return got^


def _made_of_arrays(a: FnIntPtr, q: FnIntPtr, dtype: Int) raises -> Made:
    """save_npz' dia matrix (data, offsets, shape) or bsr one (data, indices, indptr, shape), held against its shape."""
    if a[unsafe_offset=4] == 0:
        raise Error("TypeError: mojolearn.sparse.save_npz: matrix is a sparse matrix; a dia or bsr one is given by its arrays "
                    + "data, shape and offsets, or data, shape, indices and indptr")
    var shape = _whole_list(a, q, 4, 21)
    if len(shape) != 2:
        raise Error("ValueError: mojolearn.sparse.save_npz: shape is (rows, columns), got " + String(len(shape)) + " numbers")
    shape_checked("save_npz", shape[0], shape[1])
    var blocks = a[unsafe_offset=5] != 0
    if blocks == (a[unsafe_offset=3] != 0):
        raise Error("ValueError: mojolearn.sparse.save_npz: give offsets for a dia matrix, or indices and indptr for a bsr one")
    var made = Made(SP_BSR if blocks else SP_DIA, shape[0], shape[1])
    var x = fn_array(a, q, 1, 38, 3)
    # (an array without a number may come without an address: its extents are read all the same)
    made.data_shape = List[Int]()
    for k in range(max(0, min(q[unsafe_offset=38], 8))):  # small-loop(the array's axes: at most 8)
        made.data_shape.append(q[unsafe_offset=39 + k])
    if x.given():
        made.data = words_given(x.address, x.dtype & 255, x.count(), dtype)
    if blocks:
        made.indices = _index_list(a, 2, q[unsafe_offset=4], "indices")
        made.indptr = _index_list(a, 5, q[unsafe_offset=5], "indptr")
    else:
        made.offsets = _index_list(a, 3, q[unsafe_offset=13] if q[unsafe_offset=12] == 1 else 1, "offsets")
    var why = matrix_misfit(made)
    if why.byte_length() == 0 and _cells(made.data_shape) != len(made.data):
        why = "no 'data'"
    if why.byte_length() > 0:
        raise Error("ValueError: mojolearn.sparse.save_npz: the matrix holds " + why)
    return made^


def _cells(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(the array's axes: at most 8)
        n *= shape[k]
    return n


def sparse_make_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse_make.functions.v1" (module note)."""
    try:
        if na != SPARSE_MAKE_FN_ADDRESSES or np != SPARSE_MAKE_FN_INTS or nf != SPARSE_MAKE_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn sparse constructors' entry: the request layout differs")
        var a = fn_ints(aa)
        var q = fn_ints(pp)
        var handle = 0
        if operation == SPARSE_MAKE_FN_KRON or operation == SPARSE_MAKE_FN_KRONSUM:
            handle = _pair(a, q, operation == SPARSE_MAKE_FN_KRONSUM)
        elif operation == SPARSE_MAKE_FN_TRIL or operation == SPARSE_MAKE_FN_TRIU or operation == SPARSE_MAKE_FN_FIND or (
                operation >= SPARSE_MAKE_FN_SWAPAXES and operation <= SPARSE_MAKE_FN_MATRIX_TRANSPOSE):
            handle = _one(a, q, operation)
        elif operation >= SPARSE_MAKE_FN_HSTACK and operation <= SPARSE_MAKE_FN_BLOCK_DIAG:
            handle = _stack(a, q, operation)
        elif operation == SPARSE_MAKE_FN_EYE or operation == SPARSE_MAKE_FN_IDENTITY:
            handle = _eye(q, operation == SPARSE_MAKE_FN_IDENTITY)
        elif operation == SPARSE_MAKE_FN_DIAGS:
            handle = _diags(a, q)
        elif operation == SPARSE_MAKE_FN_SPDIAGS:
            handle = _spdiags(a, q)
        elif operation == SPARSE_MAKE_FN_RANDOM or operation == SPARSE_MAKE_FN_RANDOM_ARRAY:
            handle = _random(a, q, fn_floats(ff)[unsafe_offset=0], operation == SPARSE_MAKE_FN_RANDOM_ARRAY)
        elif operation == SPARSE_MAKE_FN_SAVE_NPZ:
            _save(a, q)
        elif operation == SPARSE_MAKE_FN_EXPAND_DIMS:
            handle = _expand(a, q)
        elif operation == SPARSE_MAKE_FN_LOAD_NPZ:
            var loaded = npz_load(fn_text(a[unsafe_offset=6], q[unsafe_offset=32]))
            var kept = Made(SP_COO, 0, 0)
            swap(kept, loaded.made)
            handle = _answer(kept^, loaded.dtype, True)
        else:
            raise Error("RuntimeError: mojolearn sparse constructors' entry: unknown operation " + String(operation))
        fn_ints(result)[unsafe_offset=0] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
