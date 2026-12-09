# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed reads of Arrow C data interface columns (no Python import).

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
"I" "l" "L" int8 .. uint64, "e" "f" "g" float16 .. float64. Anything else is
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

comptime _AT_U8P = MutPointer[UInt8, MutUntrackedOrigin]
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
    var c = Int(p[0])
    if c == 0 or Int(p[1]) != 0:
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
        var c = Int(p[i])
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

    def __init__(out self, rows: Int, offset: Int, validity: Int, data: Int, format: ArrowFormat,
                 column: Int, start: Int):
        self.rows = rows
        self.offset = offset
        self.validity = validity
        self.data = data
        self.kind = format.kind
        self.itemsize = format.itemsize
        self.bits = format.bits
        self.column = column
        self.start = start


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


@always_inline
def _arrow_bit(address: Int, at: Int) -> Bool:
    """Bit `at` of the LSB-ordered Arrow bitmap at `address`."""
    var p = _AT_U8P(unsafe_from_address=address)
    return ((Int(p[at >> 3]) >> (at & 7)) & 1) != 0


comptime _AT_IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _AT_PieceP = MutPointer[ArrowPiece, MutUntrackedOrigin]


@always_inline
def _arrow_piece_rows(piece: ArrowPiece, lo: Int, hi: Int, destination: Int, cols: Int, target_kind: Int,
                      width: Int) -> Bool:
    """Write rows `lo` .. `hi` of one piece into its destination column
    (`cols` columns, C order; 1 for a one-column result) as items of
    `target_kind` and `width` bytes (core/sequential_input_plan.mojo
    `_sequence_store`, the store of a list or ndarray input). A null of a
    floating piece is written as NaN. Returns False when a null sits in an
    integer or boolean piece (the caller refuses; every other row is still
    written)."""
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
        var at = offset + i
        var index = (start + i) * cols + column
        if validity != 0 and not _arrow_bit(validity, at):
            if floating:
                _sequence_store(ARROW_NAN64, CAST_KIND_FLOAT, target_kind, width, destination, index)
            else:
                clean = False
            continue
        var raw = UInt64(1) if (bits and _arrow_bit(data, at)) else UInt64(0)
        if not bits:
            raw = pd_raw_at(data, at * itemsize, itemsize, True)
        _sequence_store(cast_w64_bits(raw, kind, itemsize), kind, target_kind, width, destination, index)
    return clean


def arrow_table_write(plan: ArrowTablePlan, destination: Int, target_letter: String, width: Int,
                      name: String) raises:
    """Write every piece of `plan` into `destination` (plan.count() items of
    `width` bytes of kind `target_letter`). Refuses a null in an integer or
    boolean column, as pandas refuses a missing nullable value.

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
    var clean = True
    if tasks <= 1:
        # under the grain floor: the calling thread, no unit lists, no dispatch
        for k in range(npieces):  # driver-loop: over Arrow (column, batch) pieces of a table under the grain floor
            clean = _arrow_piece_rows(plan.pieces[k], 0, max(plan.pieces[k].rows, 0), destination, cols,
                                      target_kind, width) and clean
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
            for u in range(t * per, u1):  # this task's units
                var k = up[u]
                var lo = ul[u]
                var hi = min(pieces[k].rows, lo + chunk)
                if not _arrow_piece_rows(pieces[k], lo, hi, destination, cols, target_kind, width):
                    flag_ptr.unsafe_store(t, UInt8(1))

        if groups <= 1:
            _units(0)
        else:
            host_parallelize(_units, groups)
        for t in range(groups):  # driver-loop: over native worker results (at most one per core)
            if flags[t] != UInt8(0):
                clean = False
        _ = len(flags)  # the lists the tasks read through pointers outlive them
        _ = len(unit_piece)
        _ = len(unit_lo)
        _ = len(plan.pieces)
    if not clean:
        raise Error("TypeError: mojolearn: " + name + " holds a missing value in Arrow integer or boolean storage; "
                    + "missing values are admitted in floating columns only (as NaN)")
