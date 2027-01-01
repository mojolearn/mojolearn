# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed reads of Arrow C data interface columns (no Python import).

THE ARROW y AND THE ARROW ARRAYS behind the C interface (lane caps-behind-c, 2026-12-10): a y, a function's array or
a method's declared array given as a `mojolearn_table` of Arrow number columns (MOJOLEARN_X_TABLE in its dtype word;
capi/mojolearn_core.h, the same descriptor a table X is) is admitted by `table_numeric_array` into ONE C-order array
of the promoted dtype of its columns, through the plan and the parallel writer below (the old door's read, moved:
e8b04101e1^ bindings/arrow_table_unpack.mojo `arrow_table_ndarray`, which classical_labels_door / classical_arrays_door
called for a pyarrow or Polars y and array). A table X keeps its own admission (core/admission_table.mojo
`_arrow_numbers`: a numeric Arrow X column is read there as numbers, for every family).

Lane dataframe-1 (2026-11-28). A pyarrow Table, RecordBatch, ChunkedArray or
Array, or a Polars DataFrame or Series, reaches the boundary
(bindings/arrow_table_unpack.mojo), which reads its ArrowSchema and
ArrowArray structs as words and hands this module one `ArrowPiece` per
(column, batch): plain addresses, lengths and the element kind. Here the
pieces are planned (one result dtype, the promotion of a list or ndarray
input: core/sequential_input_plan.mojo `sequence_promote`) and written into
one C-order rows x cols (or rows) destination, one split of row units over
every piece across the host's cores (`arrow_table_write`).

Missing values follow pandas: a null in a floating column is written as NaN
(the NaN pandas exports for a null of an Arrow float column; the door's own
finiteness rule then refuses or keeps it, as for a pandas NaN); a null in an
integer or boolean column is refused, as pandas' nullable columns are
(core/classical_pandas_impl.mojo `pd_mask_check`).

Formats read (one character): "b" boolean (bit-packed), "c" "C" "s" "S" "i"
"I" "l" "L" int8 .. uint64, "e" "f" "g" float16 .. float64, and a DICTIONARY
(any integer index) whose values are one of those: the number column it
encodes, row r its dictionary value [index r]. Anything else is
refused by the boundary with its format string. The Arrow-backed TEXT column
of a pandas frame has its own reader (bindings/arrow_c_data_unpack.mojo,
gbdt/data/category_map.mojo); this module reads numbers only.
"""
from std.memory import bitcast
from core.cast_in import cast_w64_bits, CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL
from core.classical_pandas_impl import pd_raw_at
from core.sequential_input_plan import sequence_promote, sequence_kind_code, _sequence_store
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_F16, MEMBER_BOOL, MEMBER_I8, MEMBER_I16, MEMBER_I32, MEMBER_I64, MEMBER_U8,
    MEMBER_U16, MEMBER_U32, MEMBER_U64,
)
from core.abi.abi_core import member_keeps_label_dtype  # lane caps2-core: `table_label_word`
# lane interchange: a fixed-size list (a matrix in one buffer) goes through the one strided admission
from core.admission_array import admission_array, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2
# a DICTIONARY of numbers: the index read and the refusal of an index outside the dictionary are the table X's
from core.category_map import _arrow_index_at, category_arrow_index_refusal
from core.checked_size import checked_add, checked_mul  # lane w461 (safe input): counts and spans cannot wrap

comptime _AT_U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _AT_I64P = MutPointer[Int64, MutUntrackedOrigin]
#: capi/mojolearn_core.h MOJOLEARN_COLUMN_ARROW (core/admission_table.mojo TABLE_COLUMN_ARROW: the same word)
comptime ARROW_TABLE_COLUMN_ARROW = 4
#: the int64 words of one `mojolearn_column` piece (core/admission_table.mojo TABLE_COLUMN_WORDS)
comptime _AT_PIECE_WORDS = 12
# ArrowSchema / ArrowArray words (the C data interface, 64-bit pointers; core/admission_table.mojo reads the same)
comptime _AT_SCHEMA_FORMAT = 0
comptime _AT_SCHEMA_DICTIONARY = 6
comptime _AT_SCHEMA_RELEASE = 7
comptime _AT_ARRAY_LENGTH = 0
comptime _AT_ARRAY_NULL_COUNT = 1
comptime _AT_ARRAY_OFFSET = 2
comptime _AT_ARRAY_N_BUFFERS = 3
comptime _AT_ARRAY_BUFFERS = 5
comptime _AT_ARRAY_DICTIONARY = 7
comptime _AT_ARRAY_RELEASE = 8
# what a unit of rows found (`_arrow_piece_rows`): a null in an integer or boolean column; a dictionary index outside
# its dictionary
comptime _AT_ROWS_NULL = 1
comptime _AT_ROWS_INDEX = 2
# float64 quiet NaN: the word a null of a floating column is written as
comptime ARROW_NAN64 = UInt64(0x7FF8000000000000)


struct ArrowFormat(Copyable, Movable):
    """One Arrow primitive format: its kind letter ("b" "i" "u" "f"), item
    bytes, CastIn kind and whether its values are bit-packed (boolean)."""
    var letter: String
    var itemsize: Int
    var kind: Int
    var bits: Bool

    def __init__(out self):
        self.letter = String()
        self.itemsize = 0
        self.kind = -1
        self.bits = False

    def valid(self) -> Bool:
        return self.kind >= 0


def arrow_format(address: Int) -> ArrowFormat:
    """The primitive numeric format at `address` (a NUL-terminated Arrow
    format string), or an invalid ArrowFormat for any other format."""
    var result = ArrowFormat()
    if address == 0:
        return result^
    var p = _AT_U8P(unsafe_from_address=address)
    var c = Int(p[unsafe_offset=0])
    if c == 0 or Int(p[unsafe_offset=1]) != 0:
        return result^
    if c == 98:  # 'b'
        result.letter = "b"
        result.itemsize = 1
        result.kind = CAST_KIND_BOOL
        result.bits = True
    elif c == 99 or c == 115 or c == 105 or c == 108:  # 'c' 's' 'i' 'l'
        result.letter = "i"
        result.itemsize = 1 if c == 99 else (2 if c == 115 else (4 if c == 105 else 8))
        result.kind = CAST_KIND_SIGNED
    elif c == 67 or c == 83 or c == 73 or c == 76:  # 'C' 'S' 'I' 'L'
        result.letter = "u"
        result.itemsize = 1 if c == 67 else (2 if c == 83 else (4 if c == 73 else 8))
        result.kind = CAST_KIND_UNSIGNED
    elif c == 101 or c == 102 or c == 103:  # 'e' 'f' 'g'
        result.letter = "f"
        result.itemsize = 2 if c == 101 else (4 if c == 102 else 8)
        result.kind = CAST_KIND_FLOAT
    return result^


def arrow_format_is_struct(address: Int) -> Bool:
    """Whether the format string at `address` is "+s" (a struct: the record
    batch of a table, one child per column)."""
    if address == 0:
        return False
    var p = _AT_U8P(unsafe_from_address=address)
    return Int(p[0]) == 43 and Int(p[1]) == 115 and Int(p[2]) == 0  # '+' 's'


def arrow_text(address: Int, limit: Int) -> String:
    """The NUL-terminated string at `address` (an Arrow format string or a
    column name) for a refusal: at most `limit` bytes, printable ASCII only."""
    var text = String()
    if address == 0:
        return text^
    var p = _AT_U8P(unsafe_from_address=address)
    for i in range(limit):  # small-loop(a format string or column name of a refusal): bounded by `limit` bytes
        var c = Int(p[unsafe_offset=i])
        if c == 0:
            break
        if c >= 32 and c < 127:
            text += chr(c)
        else:
            text += "?"
    return text^


struct ArrowPiece(Copyable, Movable):
    """One (column, batch) of an Arrow input as plain addresses: `rows`
    values from element `offset` of the data buffer (validity 0: no nulls),
    written to rows `start` .. `start + rows` of destination column
    `column`."""
    var rows: Int
    var offset: Int
    var validity: Int
    var data: Int
    var kind: Int
    var itemsize: Int
    var bits: Bool
    var column: Int
    var start: Int
    # lane interchange: the ArrowArray's null_count (-1: not computed by the producer), read for the zero-copy rule only
    var nulls: Int
    # A DICTIONARY piece (`indices` != 0; 0: a plain column, nothing below is read): `offset`, `validity`, `data`,
    # `kind`, `itemsize` and `bits` above are then its DICTIONARY's values (`dict_rows` of them), and row i's value is
    # dictionary value [index (index_offset + i)], the indices `index_size`-byte integers at `indices`
    # (`index_validity` 0: no null index). Set by `_plan_dictionary` after construction.
    var indices: Int
    var index_size: Int
    var index_signed: Bool
    var index_offset: Int
    var index_validity: Int
    var dict_rows: Int

    def __init__(out self, rows: Int, offset: Int, validity: Int, data: Int, format: ArrowFormat,
                 column: Int, start: Int, nulls: Int):
        self.indices = 0
        self.index_size = 0
        self.index_signed = False
        self.index_offset = 0
        self.index_validity = 0
        self.dict_rows = 0
        self.rows = rows
        self.offset = offset
        self.validity = validity
        self.data = data
        self.kind = format.kind
        self.itemsize = format.itemsize
        self.bits = format.bits
        self.column = column
        self.start = start
        self.nulls = nulls

    def clean(self) -> Bool:
        """No null in this piece: no validity bitmap, or the producer's null_count says 0 (the Arrow C data interface
        lets a producer give a bitmap with no null in it). A null_count of -1 (not computed) is not read as clean: the
        piece is written by `arrow_table_write`, which reads its bitmap."""
        return self.validity == 0 or self.nulls == 0


struct ArrowTablePlan(Movable):
    """The pieces of one Arrow input and its result: `rank` 2 (a table:
    rows x cols, C order) or 1 (one column: rows), of the promoted kind
    `letter` and `itemsize` (the promotion of a list or ndarray input)."""
    var pieces: List[ArrowPiece]
    var rows: Int
    var cols: Int
    var rank: Int
    var letter: String
    var itemsize: Int

    def __init__(out self):
        self.pieces = List[ArrowPiece]()
        self.rows = 0
        self.cols = 0
        self.rank = 0
        self.letter = String()
        self.itemsize = 0

    def column_format(mut self, format: ArrowFormat) raises:
        """Promote the result dtype with one column's format."""
        sequence_promote(self.letter, self.itemsize, format.letter, format.itemsize)

    def add(mut self, var piece: ArrowPiece):
        self.pieces.append(piece^)

    def count(self) -> Int:
        return self.rows * (self.cols if self.rank == 2 else 1)


def arrow_span(offset: Int, n: Int) raises:
    """Lane w461 (safe input): an Arrow array's slots `offset` .. `offset + n` (and an offsets buffer's slot past
    them), as byte offsets of at most 8-byte items, cannot wrap; `offset` and `n` are >= 0 where it is called. Once per
    piece or dictionary (here and in core/admission_table.mojo), before any element is read; the rows then read
    freely."""
    _ = checked_mul(checked_add(checked_add(offset, n, "an Arrow array's offset + length"), 1,
                                "an Arrow array's offset + length"), 8, "an Arrow array's byte offsets")


def arrow_buffers(a: _AT_I64P, what: String) raises -> _AT_I64P:
    """Lane w461 (safe input): an ArrowArray's buffers array (its address word), refused when NULL (was read as an
    address). Once per piece or dictionary."""
    var at = Int(a[unsafe_offset=_AT_ARRAY_BUFFERS])
    if at == 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow array whose buffers are NULL")
    return _AT_I64P(unsafe_from_address=at)


@always_inline
def _arrow_bit(address: Int, at: Int) -> Bool:
    """Bit `at` of the LSB-ordered Arrow bitmap at `address`."""
    var p = _AT_U8P(unsafe_from_address=address)
    return ((Int(p[unsafe_offset=at >> 3]) >> (at & 7)) & 1) != 0


comptime _AT_IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _AT_PieceP = MutPointer[ArrowPiece, MutUntrackedOrigin]


@always_inline
def _arrow_store_value(validity: Int, data: Int, kind: Int, itemsize: Int, bits: Bool, floating: Bool, at: Int,
                       target_kind: Int, width: Int, destination: Int, index: Int) -> Bool:
    """THE ONE STORE of an Arrow number: element `at` of the values buffer `data` (its validity bitmap `validity`, 0:
    no null) written as item `index` of the destination, of `target_kind` and `width` bytes
    (core/sequential_input_plan.mojo `_sequence_store`, the store of a promoted number). A null of a floating
    column is written as NaN; a null of an integer or boolean column answers False (nothing written). A plain
    column's row and a dictionary's value both go through here: one conversion per input dtype."""
    if validity != 0 and not _arrow_bit(validity, at):
        if floating:
            _sequence_store(ARROW_NAN64, CAST_KIND_FLOAT, target_kind, width, destination, index)
            return True
        return False
    var raw = UInt64(1) if (bits and _arrow_bit(data, at)) else UInt64(0)
    if not bits:
        raw = pd_raw_at(data, at * itemsize, itemsize, True)
    _sequence_store(cast_w64_bits(raw, kind, itemsize), kind, target_kind, width, destination, index)
    return True


def _arrow_dictionary_rows(piece: ArrowPiece, lo: Int, hi: Int, destination: Int, cols: Int, target_kind: Int,
                           width: Int) -> Int:
    """Rows `lo` .. `hi` of a DICTIONARY piece of numbers: row i is dictionary value [index i], written by the plain
    column's store (`_arrow_store_value`), so the column is the plain (decoded) column it encodes: a null index or a
    null dictionary value is NaN in a floating dictionary and _AT_ROWS_NULL in an integer or boolean one; an index
    outside 0 .. dict_rows - 1 is _AT_ROWS_INDEX (the caller refuses). Run by `_arrow_piece_rows`' callers' workers."""
    var offset = piece.offset
    var validity = piece.validity
    var data = piece.data
    var kind = piece.kind
    var itemsize = piece.itemsize
    var bits = piece.bits
    var column = piece.column
    var start = piece.start
    var indices = piece.indices
    var index_size = piece.index_size
    var index_signed = piece.index_signed
    var index_offset = piece.index_offset
    var index_validity = piece.index_validity
    var dict_rows = piece.dict_rows
    var floating = kind == CAST_KIND_FLOAT
    var status = 0
    for i in range(lo, hi):  # native input marshaling: one dictionary index per row of this unit
        var at = index_offset + i
        var index = (start + i) * cols + column
        if index_validity != 0 and not _arrow_bit(index_validity, at):
            if floating:
                _sequence_store(ARROW_NAN64, CAST_KIND_FLOAT, target_kind, width, destination, index)
            else:
                status |= _AT_ROWS_NULL
            continue
        var code = _arrow_index_at(indices, index_size, index_signed, at)
        if code < 0 or code >= dict_rows:
            status |= _AT_ROWS_INDEX
            continue
        if not _arrow_store_value(validity, data, kind, itemsize, bits, floating, offset + code, target_kind, width,
                                  destination, index):
            status |= _AT_ROWS_NULL
    return status


@always_inline
def _arrow_piece_rows(piece: ArrowPiece, lo: Int, hi: Int, destination: Int, cols: Int, target_kind: Int,
                      width: Int) -> Int:
    """Write rows `lo` .. `hi` of one piece into its destination column
    (`cols` columns, C order; 1 for a one-column result) as items of
    `target_kind` and `width` bytes (`_arrow_store_value`). A null of a
    floating piece is written as NaN. Returns 0, or _AT_ROWS_NULL when a
    null sits in an integer or boolean piece (the caller refuses; every
    other row is still written). A dictionary piece (one test per unit of
    rows, nothing per row of a plain column) is `_arrow_dictionary_rows`'."""
    if piece.indices != 0:
        return _arrow_dictionary_rows(piece, lo, hi, destination, cols, target_kind, width)
    var offset = piece.offset
    var validity = piece.validity
    var data = piece.data
    var kind = piece.kind
    var itemsize = piece.itemsize
    var bits = piece.bits
    var column = piece.column
    var start = piece.start
    var floating = kind == CAST_KIND_FLOAT
    var clean = True
    for i in range(lo, hi):  # native input marshaling: one Arrow value per row of this unit
        if not _arrow_store_value(validity, data, kind, itemsize, bits, floating, offset + i, target_kind, width,
                                  destination, (start + i) * cols + column):
            clean = False
    return 0 if clean else _AT_ROWS_NULL


def arrow_table_write(plan: ArrowTablePlan, destination: Int, target_letter: String, width: Int,
                      name: String) raises:
    """Write every piece of `plan` into `destination` (plan.count() items of
    `width` bytes of kind `target_letter`). Refuses a null in an integer or
    boolean column, as pandas refuses a missing nullable value, and a
    dictionary index outside its dictionary.

    ONE split over the whole table (lane loop-audit-4, 2026-11-28): the
    pieces are cut into row units of at most `chunk` rows (the task count
    and chunk of the table's total rows and bytes, `host_predict_task_count_work`),
    and contiguous runs of units are the tasks of one `host_parallelize`.
    Before, every (column, batch) piece made its own split: one pool dispatch
    and one flag list per piece, so a wide table (thousands of columns) paid
    thousands of dispatches, and a wide table of few rows ran every piece
    serially on the calling thread (each piece under the grain floor). Every
    item is still one store of its own value at its own index, so the bytes
    written are the same whatever the cut (no fold across items)."""
    var target_kind = sequence_kind_code(target_letter)
    var cols = plan.cols if plan.rank == 2 else 1
    var npieces = len(plan.pieces)
    var total_rows = 0
    var total_work = 0
    for k in range(npieces):  # driver-loop: over Arrow (column, batch) pieces, their sizes only
        var r = max(plan.pieces[k].rows, 0)
        total_rows += r
        total_work += r * max(plan.pieces[k].itemsize, 1)
    var tasks = host_predict_task_count_work(total_rows, total_work) if total_rows > 0 else 1
    var status = 0  # _AT_ROWS_* of every unit, or-ed
    if tasks <= 1:
        # under the grain floor: the calling thread, no unit lists, no dispatch
        for k in range(npieces):  # driver-loop: over Arrow (column, batch) pieces of a table under the grain floor
            status |= _arrow_piece_rows(plan.pieces[k], 0, max(plan.pieces[k].rows, 0), destination, cols,
                                        target_kind, width)
    else:
        var chunk = max(host_predict_chunk(total_rows, tasks), 1)
        var unit_piece = List[Int]()
        var unit_lo = List[Int]()
        for k in range(npieces):  # driver-loop: over pieces, each cut into row units of at most `chunk` rows
            var r = plan.pieces[k].rows
            var lo = 0
            while lo < r:  # driver-loop: the piece's units (its rows over `chunk`)
                unit_piece.append(k)
                unit_lo.append(lo)
                lo += chunk
        var units = len(unit_piece)
        var groups = max(min(tasks, units), 1)
        var per = (units + groups - 1) // groups
        var flags = List[UInt8](length=groups, fill=UInt8(0))
        var flag_ptr = rebind[_AT_U8P](flags.unsafe_ptr())
        var pieces = _AT_PieceP(unsafe_from_address=Int(plan.pieces.unsafe_ptr()))
        var up = _AT_IntP(unsafe_from_address=Int(unit_piece.unsafe_ptr()))
        var ul = _AT_IntP(unsafe_from_address=Int(unit_lo.unsafe_ptr()))

        def _units(t: Int) {imm pieces, imm up, imm ul, imm flag_ptr, imm units, imm per, imm chunk,
                            imm destination, imm cols, imm target_kind, imm width}:
            var u1 = min(units, (t + 1) * per)
            var found = 0
            for u in range(t * per, u1):  # this task's units
                var k = up[unsafe_offset=u]
                var lo = ul[unsafe_offset=u]
                var hi = min(pieces[unsafe_offset=k].rows, lo + chunk)
                found |= _arrow_piece_rows(pieces[unsafe_offset=k], lo, hi, destination, cols, target_kind, width)
            if found != 0:
                flag_ptr.unsafe_store(t, UInt8(found))

        if groups <= 1:
            _units(0)
        else:
            host_parallelize(_units, groups)
        for t in range(groups):  # driver-loop: over native worker results (at most one per core)
            status |= Int(flags[t])
        _ = len(flags)  # the lists the tasks read through pointers outlive them
        _ = len(unit_piece)
        _ = len(unit_lo)
        _ = len(plan.pieces)
    if (status & _AT_ROWS_INDEX) != 0:
        raise Error(category_arrow_index_refusal())
    if (status & _AT_ROWS_NULL) != 0:
        raise Error("TypeError: mojolearn: " + name + " holds a missing value in Arrow integer or boolean storage; "
                    + "missing values are admitted in floating columns only (as NaN)")


@fieldwise_init
struct TableArray(Copyable, Movable):
    """A numeric table admitted as one array (`table_numeric_array`): `address` its C-order elements in the caller's
    `held` words, `rows` x `cols` (`rank` 1: one column, `cols` 1), `dtype` the MEMBER_* code written (float64,
    float32 or int64) and `source` the MEMBER_* code of the columns' promoted dtype before it was widened (the label
    dtype a classifier answers in: capi `_strided_in`'s `held.y_source` rule). `borrowed` (lane interchange): the
    address is the Arrow values buffer itself (`_by_pointer`), nothing was written into `held`; the buffer is the
    producer's and read-only (Arrow's contract), so an entry written in place still refuses a table."""
    var address: Int
    var rows: Int
    var cols: Int
    var rank: Int
    var dtype: Int
    var source: Int
    var borrowed: Bool


def _arrow_member_code(letter: String, itemsize: Int) -> Int:
    """The MEMBER_* code of a promoted kind letter and item size (once per admitted table)."""
    if letter == "f":
        return MEMBER_F64 if itemsize == 8 else (MEMBER_F32 if itemsize == 4 else MEMBER_F16)
    if letter == "b":
        return MEMBER_BOOL
    if letter == "i":
        return MEMBER_I8 if itemsize == 1 else (MEMBER_I16 if itemsize == 2 else (MEMBER_I32 if itemsize == 4 else MEMBER_I64))
    return MEMBER_U8 if itemsize == 1 else (MEMBER_U16 if itemsize == 2 else (MEMBER_U32 if itemsize == 4 else MEMBER_U64))


def table_numeric_array(name: String, descriptor: Int, accept: Int, mut held: List[UInt64]) raises -> TableArray:
    """A `mojolearn_table` given where an ARRAY goes (a y, a function's array, a method's declared array; capi
    MOJOLEARN_X_TABLE in its dtype word) whose pieces are Arrow boolean, integer or floating columns (a pyarrow
    Array / ChunkedArray / Table / RecordBatch, a Polars Series / DataFrame, an Arrow.jl or R arrow column: one ARROW
    piece per chunk, the old door's inputs): ONE C-order array of `rows` x `cols` (one column: a vector) written into
    `held` by `arrow_table_write` (row units across the host's cores). The columns' dtype is promoted as a list's is
    (`sequence_promote`); the array is float64 (a float64 or uint64 column among them), float32 (floating columns of
    at most 4 bytes) or int64 (integers and booleans). A null in a floating column is NaN, in an integer or boolean
    column refused (pandas' nullable rule, the old door's). `accept` (bits 1 << MEMBER_*; 0: any) is what the reader
    takes: when the written dtype is not among them it is float64, else float32, else int64, whichever is (a method's
    float32-only array is written float32 here, with no second cast). A DICTIONARY column of numbers is the number column
    it encodes (row r is dictionary value [index r]; its dtype its values'; the same nulls rule for a null index or a null
    dictionary value; an index outside its dictionary refused). Refused in words: a piece that is not an Arrow column, a
    text, temporal or nested column or a dictionary of those (by its format), a released export, pieces that do not cover
    each column's rows. Once per call that gives such a table; nothing here runs for any other array."""
    var listed = List[Int64]()
    if arrow_fixed_list_strided(name, descriptor, listed):
        # lane interchange: a FIXED-SIZE LIST of numbers (a matrix in one buffer: "+w:<n>") is the strided array it is,
        # admitted by the one strided admission (by pointer when the reader takes its dtype, else converted once): the
        # same words a strided matrix of the same values gives
        var a = admission_array(Int(listed.unsafe_ptr()), accept if accept != 0 else ADMIT_ACCEPT_CORE_REALS,
                                ADMIT_RANK_2, name, True, False, held)
        _ = len(listed)
        return TableArray(a.address, a.rows, a.cols, 2, a.dtype & 255, Int(listed[1]), not a.copied)
    var plan = _table_plan(name, descriptor)
    var rows = plan.rows
    var cols = plan.cols
    var source = _arrow_member_code(plan.letter, plan.itemsize) if plan.itemsize > 0 else MEMBER_F64
    var letter = String("f")
    var width = 8
    var dtype = _table_written(plan, accept, letter, width)
    if _by_pointer(plan, accept, source, dtype):
        # lane interchange: ONE null-free chunk of one column in a dtype the reader takes as it is: the values buffer
        # itself (no copy), as a dense strided array of that dtype is taken by pointer (core/admission_array.mojo rule
        # 2), so the same values give the same words either way
        var p = plan.pieces[0].copy()
        return TableArray(p.data + p.offset * p.itemsize, rows, 1, 1, source, source, True)
    # lane w461 (safe input): the array's elements and bytes cannot wrap (once per table)
    var count = checked_mul(rows, cols, "a table's rows x columns")
    held = List[UInt64](unsafe_uninit_length=max((checked_mul(count, width, "a table's bytes") + 7) // 8, 1))
    var address = Int(held.unsafe_ptr())
    if count > 0:
        arrow_table_write(plan, address, letter, width, name)
    return TableArray(address, rows, cols, plan.rank, dtype, source, False)


def _format_fixed_list(address: Int) -> Int:
    """The list size N of an Arrow format "+w:N" (a fixed-size list) at `address`, -1 for any other format."""
    if address == 0:
        return -1
    var p = _AT_U8P(unsafe_from_address=address)
    if Int(p[unsafe_offset=0]) != 43 or Int(p[unsafe_offset=1]) != 119 or Int(p[unsafe_offset=2]) != 58:  # "+w:"
        return -1
    var n = 0
    var i = 3
    while Int(p[unsafe_offset=i]) != 0:  # small-loop(the digits of a format string)
        var c = Int(p[unsafe_offset=i])
        if c < 48 or c > 57 or i > 20:
            return -1
        n = n * 10 + (c - 48)
        i += 1
    return n if i > 3 else -1


def _member_of_format(format: ArrowFormat) -> Int:
    """The MOJOLEARN_DTYPE_* of a primitive Arrow format (the strided descriptor's word), -1 for a boolean (bits)."""
    if format.bits:
        return -1
    if format.letter == "f":
        return MEMBER_F64 if format.itemsize == 8 else (MEMBER_F32 if format.itemsize == 4 else MEMBER_F16)
    return _arrow_member_code(format.letter, format.itemsize)


def arrow_fixed_list_strided(name: String, descriptor: Int, mut words: List[Int64]) raises -> Bool:
    """Lane interchange (brief 2b, "X as a fixed-size-list"): when the `mojolearn_table` at `descriptor` is ONE Arrow
    piece of a FIXED-SIZE LIST ("+w:N") of numbers, `words` becomes the rank-2 `mojolearn_strided` of its values (rows x
    N, C order: the list's own layout, its child's values from (child offset + parent offset x N), no copy) and the
    answer is True; any other table answers False (nothing read beyond the first piece's format). Refused in words: a
    list or its values holding a null (a matrix has no missing row or cell here: give its rows as a struct of columns,
    whose float nulls are NaN), a boolean or non-numeric value type, several chunks (rechunk it to one), a list size
    that does not match the table's columns. Once per table given as an array or X."""
    if descriptor == 0:
        return False
    var t = _AT_I64P(unsafe_from_address=descriptor)
    var rows = Int(t[unsafe_offset=0])
    var cols = Int(t[unsafe_offset=1])
    var n_pieces = Int(t[unsafe_offset=2])
    var pieces = Int(t[unsafe_offset=3])
    if n_pieces < 1 or pieces == 0:
        return False
    var w = _AT_I64P(unsafe_from_address=pieces)
    if Int(w[unsafe_offset=0]) != ARROW_TABLE_COLUMN_ARROW or Int(w[unsafe_offset=4]) == 0 or Int(w[unsafe_offset=5]) == 0:
        return False
    var s = _AT_I64P(unsafe_from_address=Int(w[unsafe_offset=5]))
    var size = _format_fixed_list(Int(s[unsafe_offset=_AT_SCHEMA_FORMAT]))
    if size < 0:
        return False
    var what = name + " (an Arrow fixed-size list)"
    if n_pieces != 1:
        raise Error("ValueError: mojolearn: " + what + " in " + String(n_pieces) + " chunks: a matrix is read from one "
                    + "chunk (combine its chunks first: pyarrow combine_chunks(), Polars rechunk())")
    var a = _AT_I64P(unsafe_from_address=Int(w[unsafe_offset=4]))
    if Int(s[unsafe_offset=_AT_SCHEMA_RELEASE]) == 0 or Int(a[unsafe_offset=_AT_ARRAY_RELEASE]) == 0:
        raise Error("TypeError: mojolearn: " + what + "'s Arrow export is already released")
    # (the table may count the list as its one column, as an adapter that does not read formats says it, or as its N
    # columns; the matrix is rows x N either way)
    if (size != cols and cols != 1) or Int(a[unsafe_offset=_AT_ARRAY_LENGTH]) != rows:
        raise Error("ValueError: mojolearn core: " + what + " of " + String(Int(a[unsafe_offset=_AT_ARRAY_LENGTH])) + " rows of "
                    + String(size) + " values where its table says " + String(rows) + " x " + String(cols))
    # lane w461 (safe input): the children arrays and the child itself are addresses, refused when NULL (were read)
    if Int(s[unsafe_offset=4]) != 1 or Int(a[unsafe_offset=4]) != 1 or Int(s[unsafe_offset=5]) == 0 or Int(a[unsafe_offset=6]) == 0:
        raise Error("ValueError: mojolearn core: " + what + " without its one child array")
    var parent_nulls = Int(a[unsafe_offset=_AT_ARRAY_NULL_COUNT])
    var parent_validity = Int(arrow_buffers(a, what)[unsafe_offset=0]) if Int(a[unsafe_offset=_AT_ARRAY_N_BUFFERS]) > 0 else 0
    var child_schema = Int(_AT_I64P(unsafe_from_address=Int(s[unsafe_offset=5]))[unsafe_offset=0])
    var child = Int(_AT_I64P(unsafe_from_address=Int(a[unsafe_offset=6]))[unsafe_offset=0])
    if child_schema == 0 or child == 0:
        raise Error("ValueError: mojolearn core: " + what + " without its one child array")
    var c = _AT_I64P(unsafe_from_address=child)
    var cs = _AT_I64P(unsafe_from_address=child_schema)
    var format = arrow_format(Int(cs[unsafe_offset=_AT_SCHEMA_FORMAT]))
    var dtype = _member_of_format(format) if format.valid() else -1
    if Int(cs[unsafe_offset=_AT_SCHEMA_DICTIONARY]) != 0:
        # DECIDED: a fixed-size list whose values are a DICTIONARY stays refused. This route is the matrix read by
        # pointer from one values buffer; a dictionary's buffer holds indices, so serving it would be a decode into a
        # copy, which a struct of dictionary columns already is (`_table_plan`, table X: `_arrow_numbers`)
        raise Error("TypeError: mojolearn: " + what + " of dictionary-encoded values: a matrix is read from plain "
                    + "integer or floating values (give its columns as a struct of columns, where a dictionary of "
                    + "numbers is read as its numbers)")
    if dtype < 0:
        raise Error("TypeError: mojolearn: " + what + " of '" + arrow_text(Int(cs[unsafe_offset=_AT_SCHEMA_FORMAT]), 16)
                    + "' values: a matrix is read from integer or floating values (booleans are bits: give a struct "
                    + "of columns)")
    var child_nulls = Int(c[unsafe_offset=_AT_ARRAY_NULL_COUNT])
    if Int(c[unsafe_offset=_AT_ARRAY_N_BUFFERS]) != 2:
        # lane w461 (safe input): a primitive child holds its validity and values buffers (its second was read)
        raise Error("TypeError: mojolearn: " + what + " values are an Arrow number array with "
                    + String(Int(c[unsafe_offset=_AT_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
    var child_buffers = arrow_buffers(c, what)
    var child_validity = Int(child_buffers[unsafe_offset=0])
    if (parent_validity != 0 and parent_nulls != 0) or (child_validity != 0 and child_nulls != 0):
        raise Error("ValueError: mojolearn: " + what + " holds a missing row or value (or does not count its nulls): "
                    + "give the matrix as a struct of columns, where a missing float is NaN")
    # lane w461 (safe input): the list's offsets and its values' span (offset + rows x size items) cannot wrap; once per
    # table, before the strided words are made (core/admission_array.mojo then checks the extents' product)
    var child_offset = Int(c[unsafe_offset=_AT_ARRAY_OFFSET])
    var parent_offset = Int(a[unsafe_offset=_AT_ARRAY_OFFSET])
    if rows < 0 or child_offset < 0 or parent_offset < 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow array of negative length or offset")
    var offset = checked_add(child_offset, checked_mul(parent_offset, size, "an Arrow list's offset"),
                             "an Arrow list's offset")
    var elements = checked_mul(rows, size, "an Arrow list's values")
    arrow_span(offset, elements)
    var values = Int(child_buffers[unsafe_offset=1])
    if values == 0 and elements > 0:
        raise Error("TypeError: mojolearn: " + what + " without its values buffer")
    words = List[Int64](length=22, fill=Int64(0))
    words[0] = Int64(values + offset * format.itemsize)
    words[1] = Int64(dtype)
    words[2] = 2
    words[6] = Int64(rows)
    words[7] = Int64(size)
    words[14] = Int64(size * format.itemsize)
    words[15] = Int64(format.itemsize)
    return True


def arrow_column_strided(descriptor: Int, mut words: List[Int64]) -> Bool:
    """Lane interchange: when the `mojolearn_table` at `descriptor` is ONE column in ONE Arrow piece of integer or
    floating values with no null (`ArrowPiece.clean`'s rule: no bitmap, or null_count 0), `words` becomes the rank-2
    `mojolearn_strided` (rows x 1) of its values (no copy) and the answer is True; any other table False (its own
    admission reads it, refusals included). Words only, once per table X."""
    if descriptor == 0:
        return False
    var t = _AT_I64P(unsafe_from_address=descriptor)
    var rows = Int(t[unsafe_offset=0])
    if Int(t[unsafe_offset=1]) != 1 or Int(t[unsafe_offset=2]) != 1 or Int(t[unsafe_offset=3]) == 0 or rows <= 0:
        return False
    var w = _AT_I64P(unsafe_from_address=Int(t[unsafe_offset=3]))
    if Int(w[unsafe_offset=0]) != ARROW_TABLE_COLUMN_ARROW or Int(w[unsafe_offset=2]) != rows or Int(w[unsafe_offset=4]) == 0 or Int(w[unsafe_offset=5]) == 0:
        return False
    var s = _AT_I64P(unsafe_from_address=Int(w[unsafe_offset=5]))
    var a = _AT_I64P(unsafe_from_address=Int(w[unsafe_offset=4]))
    if Int(s[unsafe_offset=_AT_SCHEMA_RELEASE]) == 0 or Int(a[unsafe_offset=_AT_ARRAY_RELEASE]) == 0 or Int(s[unsafe_offset=_AT_SCHEMA_DICTIONARY]) != 0:
        return False
    var format = arrow_format(Int(s[unsafe_offset=_AT_SCHEMA_FORMAT]))
    if not format.valid() or Int(a[unsafe_offset=_AT_ARRAY_N_BUFFERS]) != 2 or Int(a[unsafe_offset=_AT_ARRAY_LENGTH]) != rows:
        return False
    var dtype = _member_of_format(format)
    if Int(a[unsafe_offset=_AT_ARRAY_BUFFERS]) == 0:
        return False  # lane w461: a NULL buffers array (was read); `_arrow_numbers` refuses it in words
    var buffers = _AT_I64P(unsafe_from_address=Int(a[unsafe_offset=_AT_ARRAY_BUFFERS]))
    var values = Int(buffers[unsafe_offset=1])
    if dtype < 0 or values == 0 or (Int(buffers[unsafe_offset=0]) != 0 and Int(a[unsafe_offset=_AT_ARRAY_NULL_COUNT]) != 0):
        return False
    var offset = Int(a[unsafe_offset=_AT_ARRAY_OFFSET])
    # lane w461 (safe input): a negative offset or a span that wraps is not served by pointer here; the table's own
    # admission (core/admission_table.mojo `_arrow_numbers`) then refuses it in its words. Once per table X
    if offset < 0:
        return False
    try:
        arrow_span(offset, rows)
    except:
        return False
    words = List[Int64](length=22, fill=Int64(0))
    words[0] = Int64(values + offset * format.itemsize)
    words[1] = Int64(dtype)
    words[2] = 2
    words[6] = Int64(rows)
    words[7] = 1
    words[14] = Int64(format.itemsize)
    words[15] = Int64(format.itemsize)
    return True


def _by_pointer(plan: ArrowTablePlan, accept: Int, source: Int, dtype: Int) -> Bool:
    """Lane interchange (DLPack and Arrow at the C boundary, brief 2b): whether a table given as an array is read BY
    POINTER: one column in ONE piece with no null (`ArrowPiece.clean`), not bit-packed (a boolean column is bits: it is
    written), in a dtype the reader takes as it is: one `accept` lists (bits 1 << MEMBER_*: the strided rule 2), or,
    for a reader that names none (`accept` 0), the dtype the table would be written in anyway (float64, float32,
    int64: then the copy would hold the same words). A chunked, null-holding, several-column or bit-packed table is
    written once as before. Once per admitted table: a few compares."""
    if plan.rank != 1 or len(plan.pieces) != 1 or plan.rows <= 0:
        return False
    if plan.pieces[0].bits or not plan.pieces[0].clean() or plan.pieces[0].indices != 0:
        return False  # (a dictionary piece's buffer is its dictionary's values, not its rows: it is written)
    if accept != 0:
        return (accept & (1 << source)) != 0
    return source == dtype


#: core/member_present.mojo MEMBER_Y_MATRIX (capi MOJOLEARN_LAYOUT_Y_MATRIX): a y of several columns, restated so this
#: module imports no presentation module
comptime _AT_Y_MATRIX = 4096


def table_label_word(descriptor: Int, accept: Int) raises -> Int:
    """Lane caps2-core (caps2-adapt's finding: a sizing call given an Arrow y read its MOJOLEARN_X_TABLE word's low byte,
    0, as float32 labels): the y dtype word a fit given this table as y keeps, read from the pieces' words and Arrow
    formats only (no element read, nothing written): the columns' own promoted dtype where a classifier keeps it
    (`member_keeps_label_dtype`: bool, int8 / int16, uint8 .. uint64, float16; capi `_strided_in`'s `held.y_source`
    rule), else the dtype `table_numeric_array` writes under `accept`; with the y-matrix bit for several columns. Once
    per sizing call that names such a table."""
    var listed = List[Int64]()
    if arrow_fixed_list_strided("y", descriptor, listed):
        # lane interchange: a fixed-size-list y (a y matrix) is admitted as the strided matrix it is: its own dtype where
        # the reader takes it, else the strided rule's target (an integer to int64, a float to float64)
        var own = Int(listed[1])
        var taken = accept if accept != 0 else ADMIT_ACCEPT_CORE_REALS
        if (taken & (1 << own)) != 0:
            return own | _AT_Y_MATRIX
        var floating = own == MEMBER_F16 or own == MEMBER_F32 or own == MEMBER_F64
        return (MEMBER_F64 if floating else MEMBER_I64) | _AT_Y_MATRIX
    var plan = _table_plan("y", descriptor)
    var source = _arrow_member_code(plan.letter, plan.itemsize) if plan.itemsize > 0 else MEMBER_F64
    var letter = String("f")
    var width = 8
    var dtype = _table_written(plan, accept, letter, width)
    if _by_pointer(plan, accept, source, dtype):
        return source  # lane interchange: read by pointer in its own dtype (`table_numeric_array`), one column
    # audit interchange: a column dtype the reader takes as it is (int32 under the core reals) stays the label dtype when
    # the table is written (several chunks), as when it is read by pointer above and as a strided y of it: one rule per
    # input dtype (capi `_strided_in`'s table y, the same test)
    var taken = accept if accept != 0 else ADMIT_ACCEPT_CORE_REALS
    var word = source if (source != dtype and source >= 0 and (member_keeps_label_dtype(source)
                                                               or (taken & (1 << source)) != 0)) else dtype
    return word | (_AT_Y_MATRIX if plan.cols > 1 else 0)


def _table_written(plan: ArrowTablePlan, accept: Int, mut letter: String, mut width: Int) -> Int:
    """The MEMBER dtype a table of `plan`'s promoted columns is written in (and its kind letter and width): float64
    unless the columns are floats of at most 4 bytes (float32) or integers / booleans that int64 holds (int64); a uint64
    column goes to float64, as numpy promotes uint64 with a signed integer. `accept` (bits 1 << MEMBER_*; 0: any): when
    the reader does not take it, the first of float64, float32, int64 it takes. Once per table."""
    letter = "f"
    width = 8
    var dtype = MEMBER_F64
    if plan.letter == "f" and plan.itemsize > 0 and plan.itemsize < 8:
        width = 4
        dtype = MEMBER_F32
    elif plan.itemsize > 0 and plan.letter != "f" and not (plan.letter == "u" and plan.itemsize == 8):
        letter = "i"
        dtype = MEMBER_I64
    if accept != 0 and (accept & (1 << dtype)) == 0:
        if (accept & (1 << MEMBER_F64)) != 0:
            letter = "f"
            width = 8
            dtype = MEMBER_F64
        elif (accept & (1 << MEMBER_F32)) != 0:
            letter = "f"
            width = 4
            dtype = MEMBER_F32
        elif (accept & (1 << MEMBER_I64)) != 0:
            letter = "i"
            width = 8
            dtype = MEMBER_I64
    return dtype


def _plan_dictionary(mut plan: ArrowTablePlan, what: String, schema: Int, array: Int, index: ArrowFormat, n: Int,
                     feature: Int, start: Int) raises:
    """One DICTIONARY piece of `_table_plan` (a pandas / pyarrow / Polars dictionary-encoded column; `index` the
    format of its indices): a dictionary of boolean, integer or floating values is the number column it encodes, so
    the dtype promoted is its dictionary VALUES' and the piece added reads value[index] per row
    (`_arrow_dictionary_rows`; the nulls rule is the plain column's). Any other dictionary (text, temporal, nested, a
    dictionary of a dictionary) is refused in words. Words and formats only: no element is read. Once per piece."""
    var s = _AT_I64P(unsafe_from_address=schema)
    var a = _AT_I64P(unsafe_from_address=array)
    var ds = _AT_I64P(unsafe_from_address=Int(s[unsafe_offset=_AT_SCHEMA_DICTIONARY]))
    var format = arrow_format(Int(ds[unsafe_offset=_AT_SCHEMA_FORMAT]))
    var integer_index = index.valid() and (index.kind == CAST_KIND_SIGNED or index.kind == CAST_KIND_UNSIGNED)
    if Int(ds[unsafe_offset=_AT_SCHEMA_DICTIONARY]) != 0:
        # (its values' format would be the inner dictionary's INDICES': never read as the column's numbers)
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary whose values are a dictionary again; "
                    + "only boolean, integer and floating Arrow columns and dictionaries of those are admitted")
    if not integer_index or not format.valid():
        raise Error("TypeError: mojolearn: " + what + " is an Arrow column of format '"
                    + arrow_text(Int(s[unsafe_offset=_AT_SCHEMA_FORMAT]), 16) + "' (a dictionary of '"
                    + arrow_text(Int(ds[unsafe_offset=_AT_SCHEMA_FORMAT]), 16) + "' values); only boolean, integer and floating "
                    + "Arrow columns and dictionaries of those are admitted")
    var length = Int(a[unsafe_offset=_AT_ARRAY_LENGTH])
    var offset = Int(a[unsafe_offset=_AT_ARRAY_OFFSET])
    if length != n or offset < 0:
        raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece of " + String(length)
                    + " rows (offset " + String(offset) + ") where its piece says " + String(n))
    arrow_span(offset, n)  # lane w461: once per piece
    if Int(a[unsafe_offset=_AT_ARRAY_N_BUFFERS]) != 2:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array with "
                    + String(Int(a[unsafe_offset=_AT_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
    var buffers = arrow_buffers(a, what)
    var indices = Int(buffers[unsafe_offset=1])
    if indices == 0 and n > 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array without indices")
    var dict_array = Int(a[unsafe_offset=_AT_ARRAY_DICTIONARY])
    if dict_array == 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array without its dictionary")
    var da = _AT_I64P(unsafe_from_address=dict_array)
    # the dictionary's own two structs are exports too: a released one (release word 0) holds no buffers to read
    if Int(ds[unsafe_offset=_AT_SCHEMA_RELEASE]) == 0 or Int(da[unsafe_offset=_AT_ARRAY_RELEASE]) == 0:
        raise Error("TypeError: mojolearn: " + what + "'s Arrow dictionary is already released")
    var dict_rows = Int(da[unsafe_offset=_AT_ARRAY_LENGTH])
    var dict_offset = Int(da[unsafe_offset=_AT_ARRAY_OFFSET])
    if dict_rows < 0 or dict_offset < 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary of negative length or offset")
    arrow_span(dict_offset, dict_rows)  # lane w461: once per dictionary
    if Int(da[unsafe_offset=_AT_ARRAY_N_BUFFERS]) != 2:
        raise Error("TypeError: mojolearn: " + what + " dictionary is an Arrow number array with "
                    + String(Int(da[unsafe_offset=_AT_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
    var dict_buffers = arrow_buffers(da, what)
    var values = Int(dict_buffers[unsafe_offset=1])
    if values == 0 and dict_rows > 0:
        raise Error("TypeError: mojolearn: " + what + " dictionary is an Arrow number array without its values buffer")
    plan.column_format(format)
    # (null_count -1: a dictionary piece is never read by pointer, `_by_pointer`)
    var piece = ArrowPiece(n, dict_offset, Int(dict_buffers[unsafe_offset=0]), values, format, feature, start, -1)
    piece.indices = indices
    piece.index_size = index.itemsize
    piece.index_signed = index.kind == CAST_KIND_SIGNED
    piece.index_offset = offset
    piece.index_validity = Int(buffers[unsafe_offset=0])
    piece.dict_rows = dict_rows
    plan.add(piece^)


def _table_plan(name: String, descriptor: Int) raises -> ArrowTablePlan:
    """The `mojolearn_table` at `descriptor` read as an ArrowTablePlan: every piece checked (an ARROW piece of a
    boolean, integer or floating column or a dictionary of those, not released, its length and buffers) and the
    columns' dtype promoted (a dictionary's is its values'); the pieces must cover each column's rows. Words and
    formats only: no element is read. Once per table."""
    if descriptor == 0:
        raise Error("ValueError: mojolearn core: " + name + ": a table (MOJOLEARN_X_TABLE) needs its mojolearn_table "
                    + "descriptor")
    var t = _AT_I64P(unsafe_from_address=descriptor)
    var rows = Int(t[unsafe_offset=0])
    var cols = Int(t[unsafe_offset=1])
    var n_pieces = Int(t[unsafe_offset=2])
    var pieces = Int(t[unsafe_offset=3])
    if rows < 0 or cols < 1 or n_pieces < 0 or (n_pieces > 0 and pieces == 0):
        raise Error("ValueError: mojolearn core: " + name + ": a table of " + String(rows) + " rows, " + String(cols)
                    + " columns and " + String(n_pieces) + " pieces at address " + String(pieces))
    if rows > 0 and cols > n_pieces:
        # lane w461 (safe input): every column of a table with rows needs a piece; refused before `start` is sized from
        # the stated width. One compare per table
        raise Error("ValueError: mojolearn core: " + name + ": a table of " + String(rows) + " rows and " + String(cols)
                    + " columns given in " + String(n_pieces) + " pieces (every column needs one)")
    var plan = ArrowTablePlan()
    plan.rows = rows
    plan.cols = cols
    plan.rank = 2 if cols > 1 else 1
    var start = List[Int](length=cols, fill=0)
    for p in range(n_pieces):  # driver-loop: over the table's pieces (their words only)
        var w = _AT_I64P(unsafe_from_address=pieces + p * _AT_PIECE_WORDS * 8)
        var kind = Int(w[unsafe_offset=0])
        var feature = Int(w[unsafe_offset=1])
        var n = Int(w[unsafe_offset=2])
        var array = Int(w[unsafe_offset=4])
        var schema = Int(w[unsafe_offset=5])
        if feature < 0 or feature >= cols or n < 0:
            raise Error("ValueError: mojolearn core: " + name + ": piece " + String(p) + " fills column "
                        + String(feature) + " with " + String(n) + " rows of a table of " + String(cols) + " columns")
        var what = name + " column " + String(feature)
        if kind != ARROW_TABLE_COLUMN_ARROW:
            raise Error("TypeError: mojolearn: " + what + " is not an Arrow column; a table given as " + name
                        + " holds Arrow boolean, integer or floating columns (give it as an array otherwise)")
        if array == 0 or schema == 0:
            raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece needs its ArrowArray (data) and its "
                        + "ArrowSchema (aux)")
        var s = _AT_I64P(unsafe_from_address=schema)
        var a = _AT_I64P(unsafe_from_address=array)
        if Int(s[unsafe_offset=_AT_SCHEMA_RELEASE]) == 0 or Int(a[unsafe_offset=_AT_ARRAY_RELEASE]) == 0:
            raise Error("TypeError: mojolearn: " + what + "'s Arrow export is already released")
        var format = arrow_format(Int(s[unsafe_offset=_AT_SCHEMA_FORMAT]))
        if Int(s[unsafe_offset=_AT_SCHEMA_DICTIONARY]) != 0:
            # a DICTIONARY column (its format is its indices'): the number column it encodes when its values are
            # numbers, else refused in words. One word of the schema per piece; a plain column goes on as before
            _plan_dictionary(plan, what, schema, array, format, n, feature, start[feature])
            start[feature] = checked_add(start[feature], n, "a table column's piece rows")  # lane w461: no wrap
            continue
        if not format.valid():
            raise Error("TypeError: mojolearn: " + what + " is an Arrow column of format '"
                        + arrow_text(Int(s[unsafe_offset=_AT_SCHEMA_FORMAT]), 16)
                        + "'; only boolean, integer and floating Arrow columns and dictionaries of those are admitted")
        var length = Int(a[unsafe_offset=_AT_ARRAY_LENGTH])
        var offset = Int(a[unsafe_offset=_AT_ARRAY_OFFSET])
        if length != n or offset < 0:
            raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece of " + String(length)
                        + " rows (offset " + String(offset) + ") where its piece says " + String(n))
        arrow_span(offset, n)  # lane w461: once per piece
        if Int(a[unsafe_offset=_AT_ARRAY_N_BUFFERS]) != 2:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow number array with "
                        + String(Int(a[unsafe_offset=_AT_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
        var buffers = arrow_buffers(a, what)
        var validity = Int(buffers[unsafe_offset=0])
        var values = Int(buffers[unsafe_offset=1])
        if values == 0 and n > 0:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow number array without its values buffer")
        plan.column_format(format)
        plan.add(ArrowPiece(n, offset, validity, values, format, feature, start[feature], Int(a[unsafe_offset=_AT_ARRAY_NULL_COUNT])))
        start[feature] = checked_add(start[feature], n, "a table column's piece rows")  # lane w461: no wrap
    for j in range(cols):  # small-loop(the table's columns)
        if start[j] != rows:
            raise Error("ValueError: mojolearn core: " + name + " column " + String(j) + ": its pieces hold "
                        + String(start[j]) + " rows of a table of " + String(rows))
    _ = len(start)
    return plan^
