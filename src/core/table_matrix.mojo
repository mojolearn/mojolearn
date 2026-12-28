# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A TABLE X OF NUMBERS IS THE MATRIX ITS COLUMNS SPELL (lane w711a, 2026-12-23): a `mojolearn_table`
(core/admission_table.mojo) whose every piece is a NUMBERS piece, read as ONE `mojolearn_strided` matrix in its columns'
own type, so a language gives a table of numeric columns (an R data frame) as the columns it holds and makes no matrix
of its own (R's `as.matrix`, a serial copy of every column, was the adapter's). Every reader of a matrix X then takes it:
the methods that take no table, the form entries, X as given. `table_admit` keeps every table with another kind of
column; before this a table of numbers was read there too, as float32 whatever its columns held.

THE TYPE (`_common_dtype`): columns of one type keep it (R's logicals stay BOOL32, its integers int32 with their NA
mark); R's logicals and integers together are int32; other whole-number and bool columns together are int64; any mix
with a floating or uint64 column, or of columns with and without the NA mark, is float64, NA as NaN. No column is
rounded to float32.

COST: one column in one piece is its own memory (no copy). Else one copy, column-major (each column one block, a
contiguous column of the matrix's type a block copy), the elements split across the host's cores; then the matrix goes
where a caller's column-major matrix goes, unchanged. A sizing question (`sizing`) reads the pieces' words only. Once
per call that gives a table; one test of the X word for every other call. State: none. No device code."""
from std.memory import unsafe_memcpy
from core.admission_array import (
    admission_item_bytes, _kind, _KIND_COMPLEX, _convert_one, _na_one, ADMIT_STRIDED_WORDS, ADMIT_STRIDED_SWAP,
    ADMIT_STRIDED_INT_NA, ADMIT_DTYPE_U64,
)
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_BFLOAT
from core.checked_size import checked_mul
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_BOOL32

comptime _TM_I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _TM_U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: the piece kind and a piece's int64 words as core/admission_table.mojo TABLE_COLUMN_NUMBERS / TABLE_COLUMN_WORDS state
#: them (restated: that module is the whole table admission; capi `_CallArrays` asserts them equal at compile time)
comptime TABLE_MATRIX_NUMBERS = 1
comptime TABLE_MATRIX_WORDS = 12


@always_inline
def _piece(pieces: Int, p: Int) -> _TM_I64P:
    """Piece `p` of the table: its TABLE_MATRIX_WORDS words."""
    return _TM_I64P(unsafe_from_address=pieces + 8 * TABLE_MATRIX_WORDS * p)


def _in_int64(code: Int) -> Bool:
    """Whether every value of the real-number type `code` is an int64."""
    var kind = _kind(code)
    return kind != CAST_KIND_FLOAT and kind != CAST_KIND_BFLOAT and code != ADMIT_DTYPE_U64


def _common_dtype(a: Int, a_na: Bool, b: Int, b_na: Bool) -> Int:
    """The type of columns of types `a` and `b` together (module note, THE TYPE); `_na`: with the NA mark."""
    if a_na == b_na:
        if a == b:
            return a
        if (a == MEMBER_I32 or a == MEMBER_BOOL32) and (b == MEMBER_I32 or b == MEMBER_BOOL32):
            return MEMBER_I32
        if not a_na and _in_int64(a) and _in_int64(b):
            return MEMBER_I64
    return MEMBER_F64


@always_inline
def _column_rows(desc: Int, first: Int, n: Int, target: Int, keep_na: Bool, dst: Int):
    """Rows first .. first + n - 1 of the rank-1 column described at `desc` into `dst`, contiguous, as `target`
    (`keep_na`: the NA mark goes with the matrix, so NA keeps its word). Every address read is inside the column:
    `table_matrix` checked its rows, its data and its stride's reach."""
    var d = _TM_I64P(unsafe_from_address=desc)
    var source = Int(d[unsafe_offset=1])
    var item = admission_item_bytes(source)
    var width = admission_item_bytes(target)
    var stride = Int(d[unsafe_offset=14])
    var swap = (Int(d[unsafe_offset=4]) & ADMIT_STRIDED_SWAP) != 0
    var src = Int(d[unsafe_offset=0]) + first * stride
    if (Int(d[unsafe_offset=4]) & ADMIT_STRIDED_INT_NA) != 0 and not keep_na:
        for r in range(n):  # native data loop (this task's rows of one column), NA as NaN
            _na_one(src + r * stride, swap, False, dst + r * width, source == MEMBER_I64)
        return
    if item == width and stride == item and not swap and (source == target or keep_na):
        unsafe_memcpy(dest=_TM_U8P(unsafe_from_address=dst), src=_TM_U8P(unsafe_from_address=src), count=n * item)
        return
    var kind = _kind(source)
    for r in range(n):  # native data loop (this task's rows of one column)
        _ = _convert_one(src + r * stride, kind, item, source, swap, target, width, dst + r * width, 0, 1, Int64(0),
                         Int64(0))


def table_matrix(descriptor: Int, sizing: Bool, mut words: List[Int64], mut held: List[UInt64]) raises -> Bool:
    """The `mojolearn_table` at `descriptor` as a matrix (module note): True with `words` its rank-2
    `mojolearn_strided`, whose data is the one column itself or the copy in `held` (the caller keeps both to the end of
    the call); `sizing`: nothing is copied and the data word is never to be read. False, nothing made, for any other
    table: a piece of another kind, no columns, or words `table_admit` refuses in its own terms (it reads them next)."""
    if descriptor == 0:
        return False
    var t = _TM_I64P(unsafe_from_address=descriptor)
    var rows = Int(t[unsafe_offset=0])
    var cols = Int(t[unsafe_offset=1])
    var n_pieces = Int(t[unsafe_offset=2])
    var pieces = Int(t[unsafe_offset=3])
    if rows < 0 or cols < 1 or n_pieces < cols or pieces == 0:
        return False
    for p in range(n_pieces):  # small-loop(the pieces' kind words, up to the first that is no NUMBERS piece)
        if Int(_piece(pieces, p)[unsafe_offset=0]) != TABLE_MATRIX_NUMBERS:
            return False
    var filled = List[Int](length=cols, fill=0)  # per column: the rows its pieces gave so far
    var descs = List[Int](length=n_pieces, fill=0)  # per piece: its strided descriptor
    var places = List[Int](length=n_pieces, fill=0)  # per piece: its first element's place in the matrix
    var starts = List[Int](length=n_pieces + 1, fill=0)  # the elements of the pieces before each
    var target = -1
    var na = False
    for p in range(n_pieces):  # driver-loop: over the table's pieces (their words only)
        var w = _piece(pieces, p)
        var feature = Int(w[unsafe_offset=1])
        var n = Int(w[unsafe_offset=2])
        var desc = Int(w[unsafe_offset=4])
        if feature < 0 or feature >= cols or n < 0 or desc == 0 or n > rows - filled[feature]:
            return False
        var d = _TM_I64P(unsafe_from_address=desc)
        var code = Int(d[unsafe_offset=1])
        var flags = Int(d[unsafe_offset=4])
        var kind = _kind(code)
        var marked = (flags & ADMIT_STRIDED_INT_NA) != 0
        if (Int(d[unsafe_offset=2]) != 1 or Int(d[unsafe_offset=6]) != n or kind < 0 or kind >= _KIND_COMPLEX or (n > 0 and Int(d[unsafe_offset=0]) == 0)
                or (flags & ~(ADMIT_STRIDED_SWAP | ADMIT_STRIDED_INT_NA)) != 0
                or (marked and code != MEMBER_I32 and code != MEMBER_BOOL32 and code != MEMBER_I64)):
            return False
        # (the last row's byte offset cannot wrap: the rows are then read freely)
        var stride = Int(d[unsafe_offset=14])
        _ = checked_mul(n, stride if stride >= 0 else -stride, "a table column's offsets")
        if target < 0:
            target = code
            na = marked
        else:
            target = _common_dtype(target, na, code, marked)
            na = na and marked and target != MEMBER_F64
        descs[p] = desc
        places[p] = feature * rows + filled[feature]
        starts[p + 1] = starts[p] + n
        filled[feature] += n
    for j in range(cols):  # small-loop(the table's columns)
        if filled[j] != rows:
            return False
    var width = admission_item_bytes(target)
    var total = checked_mul(rows, cols, "a table's rows x columns")
    var nbytes = checked_mul(total, width, "a table's bytes")
    words = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    words[0] = Int64(descriptor)  # (a real address where no element is read: no rows, or a sizing question)
    words[1] = Int64(target)
    words[2] = 2
    words[4] = Int64(ADMIT_STRIDED_INT_NA if na else 0)
    words[6] = Int64(rows)
    words[7] = Int64(cols)
    words[14] = Int64(width)
    words[15] = Int64(rows * width)
    if sizing or total == 0:
        return True
    if n_pieces == 1:  # one column in one piece: its own memory, in its own stride and byte order
        var d = _TM_I64P(unsafe_from_address=descs[0])
        words[0] = d[unsafe_offset=0]
        words[4] = d[unsafe_offset=4]
        words[14] = d[unsafe_offset=14]
        return True
    held = List[UInt64](unsafe_uninit_length=(nbytes + 7) // 8)  # every element is written below
    var dst = Int(held.unsafe_ptr())
    words[0] = Int64(dst)
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def lay(task: Int) {imm descs, imm places, imm starts, imm total, imm chunk, imm target, imm width, imm na, imm dst}:
        var at = task * chunk
        var end = min(at + chunk, total)
        var p = 0
        while at < end:  # this task's pieces: a run of rows of each
            while starts[p + 1] <= at:  # small-loop(the pieces: at most once each per task)
                p += 1
            var first = at - starts[p]
            var n = min(starts[p + 1], end) - at
            _column_rows(descs[p], first, n, target, na, dst + (places[p] + first) * width)
            at += n

    host_parallelize(lay, tasks)
    _ = len(held)  # written through `dst` above
    return True
