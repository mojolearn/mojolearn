# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE DRIVERS OF mojolearn.recsys SHARE, over either column (cde/column.mojo): the request's settings, the matrix products, the scratch of
a launch, first factors, whole numbers in and out, a CSR answer.

THE PRODUCTS are x_decomp's own (LinKit.mm), and so is a half-step of alternating least squares; the route row lends their table. They run on the
session's queue, as every launch here does, so a launch reads what a product before it wrote and nobody waits.

CARE: once a call or once a half-step; no loop here is over rows or entries but the host column's running sum of the rows of a sparse answer.
State: none."""
from std.math import isfinite
from std.memory import unsafe_memcpy
from cde.column import CdeArgs, CdeCell, CdeColumn, Words
from cde.request import Answers, all_finite
from cde.row_sums import fold_room
from core.device_lent import device_view
from core.device_write import on_device
from core.entry_table import EntryRef, entry_ref_call
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.seed_none import SEED_NONE_MODEL, SEED_NONE_SAMPLER, seed_of_none
from core.session_context import sequence_ctx
from core.sparse_admit import SPARSE_LAYOUT_BIT
from optimize.words import opt_range
from recsys.draws import rs_seed_word
from recsys.matrix import HeldInts, Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import Cleared, Counted, Drawn, Filled, IntsFrom, LastSeen, Outside, RowKept, RowPart, Seen
from recsys.words import A_TABLE, I_DTYPE, Q_SEED, Q_SEED_GIVEN, RI_COLS, RI_HEAD, RI_K, RI_ROWS
from x_decomp.als_cells import ALS_RATED
from x_decomp.descriptor_schema import XD_ALS_ROWS, XD_CAPABILITIES
from x_decomp.linalg_ops_kit_run import LinKit

comptime _I32H = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32H = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the settings


def rs_there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    """Whether array k lies on the device: of a sparse matrix one of its three arrays (core/sparse_admit.mojo, words 5, 7 and 9)."""
    if a[unsafe_offset=k] == 0:
        return False
    var dtype = q[unsafe_offset=I_DTYPE + k]
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        var w = _I64H(unsafe_from_address=a[unsafe_offset=k])
        return on_device(Int(w[unsafe_offset=5] | w[unsafe_offset=7] | w[unsafe_offset=9]))
    return on_device(dtype)


def rs_whole(value: Int, least: Int, name: String, who: String) raises -> Int:
    if value < least:
        raise rs_refused(who, name + " must be at least " + String(least) + ", got " + String(value))
    return value


def rs_number(value: Float64, name: String, who: String, above: Bool = False) raises -> Float32:
    """A finite number of at least 0 (`above`: above 0)."""
    if not isfinite(value) or value < 0.0 or (above and value == 0.0):
        raise rs_refused(who, name + (String(" must be a positive number, got ") if above else String(" must be a number of at least 0, got "))
                         + String(value))
    return Float32(value)


def rs_seed(q: F5IntPtr, who: String, model: Bool = True) raises -> UInt64:
    if q[unsafe_offset=Q_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_MODEL if model else SEED_NONE_SAMPLER, String("mojolearn.recsys.") + who)
    return UInt64(q[unsafe_offset=Q_SEED])


struct Table(ImplicitlyCopyable, Movable):
    """A matrix of factors the caller gave, of `rows` rows and `wide` numbers a row: where it lies."""

    var words: Words
    var rows: Int
    var wide: Int

    def __init__(out self):
        self.words = Words()
        self.rows = 0
        self.wide = 0


def rs_table[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, name: String, who: String, axes: Int = 2) raises -> Table:
    """Array k as a matrix, or with `axes` 1 a vector (a row a number); its numbers finite. One of no numbers, what an object holds before its
    fit, is refused."""
    var made = Table()
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: mojolearn.recsys." + who + ": " + name + " is required")
    var shape = rs_shape(q, k)
    if len(shape) == 2 and shape[0] == 0 or len(shape) == 1 and shape[0] == 0:
        raise rs_refused(who, name + " holds nothing: call fit first")
    if len(shape) != axes or f5_count(shape) < 1:
        raise rs_refused(who, name + (String(" must be a matrix, got shape ") if axes == 2 else String(" must have one axis, got shape "))
                         + f5_shape_text(shape))
    made.rows = shape[0]
    made.wide = shape[1] if axes == 2 else 1
    var there = rs_there(a, q, k)
    if not all_finite(a[unsafe_offset=k], f5_count(shape), there):
        raise rs_refused(who, name + " must not contain infs or NaNs")
    made.words = col.lend(a[unsafe_offset=k], f5_count(shape), there)
    return made


def rs_given(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> Bool:
    """Whether array k is given and holds a number."""
    return a[unsafe_offset=k] != 0 and f5_count(rs_shape(q, k)) > 0


# ---------------------------------------------------------------- whole numbers


def rs_ids[E: CdeColumn](mut col: E, mut held: HeldInts, a: F5IntPtr, q: F5IntPtr, k: Int, below: Int, name: String, who: String) raises -> Words:
    """Array k's whole numbers where the launches read them, each from 0 to `below` - 1 (one launch looks; its one word comes home)."""
    var shape = rs_shape(q, k)
    var count = f5_count(shape)
    if a[unsafe_offset=k] == 0 or count < 1:
        raise rs_refused(who, name + " names nothing")
    if len(shape) > 1:
        raise rs_refused(who, name + " must be a number or have one axis, got shape " + f5_shape_text(shape))
    var words = held.take(a[unsafe_offset=k], count, on_device(q[unsafe_offset=I_DTYPE + k]))
    rs_within[E, 0](col, words, below, name, who)
    return words


def rs_within[E: CdeColumn, LEAST: Int](mut col: E, words: Words, below: Int, name: String, who: String) raises:
    """Refuses whole numbers that are not all from LEAST to `below` - 1 (one launch looks; its one word comes home)."""
    var args = CdeArgs()
    args.p = words
    args.q = col.put_ints([0])
    col.cells[Outside[LEAST]](words.count, 0, below, args, words.count)
    if _I32H(unsafe_from_address=col.home_ints(args.q))[unsafe_offset=0] != 0:
        raise rs_refused(who, name + " names a number outside " + String(LEAST) + " .. " + String(below - 1))


def rs_kinds[E: CdeColumn](mut col: E, words: Words, most: Int) raises -> Int:
    """One more than the largest of whole numbers that are all from 0 to `most` - 1 (`rs_within`): three launches, one word home."""
    var args = CdeArgs()
    args.p = words
    args.q = col.rent_ints(most)
    col.cells[Cleared](most, 0, 0, args, most)
    col.cells[Seen](words.count, 0, 0, args, words.count)
    var last = CdeArgs()
    last.p = args.q
    last.q = col.rent_ints(1)
    col.cells[LastSeen](1, 0, most, last, most)
    return Int(_I32H(unsafe_from_address=col.home_ints(last.q))[unsafe_offset=0])


def rs_counted[E: CdeColumn](mut col: E, count: Int) raises -> Words:
    """0, 1, .. count - 1."""
    var args = CdeArgs()
    args.q = col.rent_ints(count)
    col.cells[Counted](count, 0, 0, args, count)
    return args.q


def rs_place_ints[E: CdeColumn](mut col: E, mut answers: Answers, name: String, shape: List[Int], mut at: Int) raises -> Words:
    """An int32 field of the answer: its address, and where the launches write it."""
    var count = f5_count(shape)
    if answers.there and count > 0:
        at = answers.made.make(name.copy(), MEMBER_I32, shape, 4 * count, len(answers.fields))
        return Words(at, count)
    at = answers.numbers(name, MEMBER_I32, shape)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return Words(at, count)
    else:
        return col.rent_ints(count)


def rs_land_ints[E: CdeColumn](mut col: E, words: Words, at: Int, there: Bool) raises:
    """Such a field's end; waits for a host's."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if not there and words.count > 0:
            unsafe_memcpy(dest=_I32H(unsafe_from_address=at), src=_I32H(unsafe_from_address=col.home_ints(words)), count=words.count)


def rs_plain_head[E: CdeColumn](mut col: E, rows: Int, cols: Int, k: Int) raises -> Words:
    """The ints of a matrix that stores nothing and is not asked for an entry: for cells that read its shape alone."""
    var head = List[Int](length=RI_HEAD, fill=0)
    head[RI_ROWS] = rows
    head[RI_COLS] = cols
    head[RI_K] = k
    return col.put_ints(head)


# ---------------------------------------------------------------- the products


struct Products(Movable):
    """x_decomp's table and what it says it can do, read once a call."""

    var entry: EntryRef
    var caps: Int

    def __init__(out self, a: F5IntPtr) raises:
        if a[unsafe_offset=A_TABLE] == 0:
            raise Error("RuntimeError: mojolearn.recsys entry: the route row lends no table of products")
        self.entry = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=A_TABLE])[unsafe_offset=0], 0)
        self.caps = entry_ref_call(self.entry, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())

    def times(self, x: Words, m: Int, y: Words, n: Int, wide: Int, dst: Words, across: Bool) raises:
        """dst = X Y', m x n, of two matrices of `wide` numbers a row; `across`: X'Y, wide x wide, of two of m = n rows."""
        var kit = LinKit(self.entry, self.caps)
        try:
            if kit.resident:
                var one = kit.lend(x.at, m, wide)
                var two = one
                if y.at != x.at or m != n:
                    two = kit.lend(y.at, n, wide)
                var made = kit.mm(one, two, ta=across, tb=not across)
                kit.land(made, dst.at)
            else:
                var one = kit.borrow(x.at, m, wide)
                var two = kit.borrow(y.at, n, wide)
                var made = kit.mm(one, two, ta=across, tb=not across)
                unsafe_memcpy(dest=_F32H(unsafe_from_address=dst.at), src=kit.ptr(made), count=kit.n(made))
        finally:
            kit.close()

    def least_squares(self, m: Interactions, side: Int, weights: Int, y: Words, yty: Words, x: Words, wide: Int, steps: Int, reg: Float32,
                      alpha: Float32, room: Scratch) raises:
        """One half-step of alternating least squares, x_decomp's own (XD_ALS_ROWS; x_decomp/als_cells.mojo): the row at x of every line of side
        `side` from the other side's rows y, exactly (`steps` 0) or by that many conjugate gradient steps from the rows x holds. `yty`: Y'Y,
        nothing where the numbers are ratings. `weights`: what a stored number says (ALS_RAISED, ALS_RATED, ALS_WEIGHED). `room`: of
        `als_listed_words` a row."""
        var lines = m.cols if side == 1 else m.rows
        var offsets = m.ints.part(RI_HEAD + side * (m.rows + 1), lines + 1)
        var places = m.ints.part(m.columns_at() + side * m.entries, m.entries)
        var squares = y if weights == ALS_RATED else yty  # (an operand is never null; ratings read none)
        var none = List[Int]()
        var words: List[Int] = [m.value(side).at, offsets.at, places.at, y.at, squares.at, x.at, room.words.at, room.most, lines, wide,
                                weights, steps]
        var floats: List[Float64] = [Float64(reg), Float64(alpha)]
        _ = entry_ref_call(self.entry, XD_ALS_ROWS, none, words, floats)


# ---------------------------------------------------------------- launches


struct Scratch(ImplicitlyCopyable, Movable):
    """The threads' own words of a fit's launches, rented once: `most` items a launch."""

    var words: Words
    var most: Int

    def __init__(out self, words: Words, most: Int):
        self.words = words
        self.most = most


def rs_scratch[E: CdeColumn](mut col: E, each: Int, items: Int) raises -> Scratch:
    var most = opt_range(each, items)
    return Scratch(col.rent(most * each), most)


def rs_ranges[E: CdeColumn, F: CdeCell](mut col: E, given: CdeArgs, room: Scratch, items: Int, k: Int, work: Int) raises:
    """Every item of a launch whose threads have scratch (args.g). `work`: of all items together."""
    var args = given
    args.g = room.words
    var first = 0
    while first < items:  # driver-loop: over the ranges of a launch (one unless it is huge)
        var count = min(room.most, items - first)
        col.cells[F](count, first, k, args, work // items * count + 1)
        first += count


def rs_drawn[E: CdeColumn, NORMAL: Bool](mut col: E, table: Words, wide: Int, seed: UInt64, stream: Int, mean: Float32, scale: Float32,
                                         one_at: Int = -1, zero_at: Int = -1) raises:
    """First factors (recsys/rank_cells.mojo `Drawn`)."""
    var word = Int(rs_seed_word(seed))
    var args = CdeArgs()
    args.e = col.put([mean, scale])
    args.f = col.put([Float32(one_at), Float32(1), Float32(zero_at)])
    args.p = col.put_ints([word & 0xFFFF, word >> 16])
    args.q = col.put_ints([stream])
    args.h = table
    col.cells[Drawn[NORMAL]](table.count, 0, wide, args, 40 * table.count)


def rs_fold_room[E: CdeColumn](mut col: E, rows: Int, wide: Int = 1) raises -> Words:
    """The words cde/row_sums.mojo `fold_rows` folds such rows in."""
    return col.rent(max(fold_room(rows, wide), 1))


def rs_filled[E: CdeColumn](mut col: E, words: Words, value: Float32) raises:
    var args = CdeArgs()
    args.e = col.put([value])
    args.h = words
    col.cells[Filled](words.count, 0, 0, args, words.count)


# ---------------------------------------------------------------- a sparse answer: the fields "<name>.data", ".indices", ".indptr", ".shape"
#
# The numbers are float32 and the places int32, as the launches read them, so that an answer that stays on the device is read there by the next
# call without a word crossing.


def rs_csr_data[E: CdeColumn](mut col: E, mut answers: Answers, name: String, count: Int, mut at: Int) raises -> Words:
    """The numbers' field: its address, and where the launches write it."""
    at = answers.place(name + ".data", List[Int](length=1, fill=count))
    return col.answer(at, count, answers.there)


def rs_csr_shape(mut answers: Answers, name: String, rows: Int, cols: Int) raises:
    var words = _I64H(unsafe_from_address=answers.numbers(name + ".shape", MEMBER_I64, List[Int](length=1, fill=2)))
    words[unsafe_offset=0] = Int64(rows)
    words[unsafe_offset=1] = Int64(cols)


def rs_csr_places[E: CdeColumn](mut col: E, mut answers: Answers, name: String, m: Interactions) raises:
    """The other three fields of an answer whose entries are the matrix' own."""
    var counts: List[Int] = [m.entries, m.rows + 1]
    var starts: List[Int] = [m.columns_at(), RI_HEAD]
    var names: List[String] = [name + ".indices", name + ".indptr"]
    for k in range(2):  # small-loop(the two arrays of places)
        var at = 0
        var args = CdeArgs()
        args.p = m.ints
        args.q = rs_place_ints(col, answers, names[k], List[Int](length=1, fill=counts[k]), at)
        if counts[k] > 0:
            col.cells[IntsFrom](counts[k], 0, starts[k], args, counts[k])
        rs_land_ints(col, args.q, at, answers.there)
    rs_csr_shape(answers, name, m.rows, m.cols)


def rs_scanned[E: CdeColumn](mut col: E, words: Words) raises:
    """Each of the counts `words` becomes the sum of those before it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var counts = _I32H(unsafe_from_address=words.at)
        var sum = Int32(0)
        for r in range(words.count):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
            var own = counts[unsafe_offset=r]
            counts[unsafe_offset=r] = sum
            sum += own
    else:
        var ctx = sequence_ctx()
        var blocks = frs_scan_blocks(words.count)
        var room = col.rent_ints(blocks)
        var counts = device_view[DType.int32](ctx, words.at, words.count)
        var sums = device_view[DType.int32](ctx, room.at, blocks)
        frs_exclusive_scan(ctx, counts, words.count, sums)
        _ = counts^  # (views: the column holds the words until `finish`)
        _ = sums^


def rs_csr_part[E: CdeColumn, MARKED: Bool](mut col: E, mut answers: Answers, name: String, m: Interactions, marks: Words) raises:
    """The sparse field `name`: the matrix' entries whose number in `marks` is (MARKED) or is not above 0. One word comes home, how many."""
    var args = CdeArgs()
    args.a = marks
    args.d = m.value(0)
    args.p = m.ints
    var offsets_at = 0
    args.q = rs_place_ints(col, answers, name + ".indptr", List[Int](length=1, fill=m.rows + 1), offsets_at)
    col.cells[RowKept[MARKED]](m.rows + 1, 0, m.rows, args, m.rows + m.entries)
    rs_scanned(col, args.q)
    var kept = Int(_I32H(unsafe_from_address=col.home_ints(args.q.part(m.rows, 1)))[unsafe_offset=0])
    var columns_at = 0
    args.b = rs_place_ints(col, answers, name + ".indices", List[Int](length=1, fill=kept), columns_at)
    var data_at = 0
    args.h = rs_csr_data(col, answers, name, kept, data_at)
    if kept > 0:
        col.cells[RowPart[MARKED]](m.rows, 0, 0, args, m.rows + 2 * m.entries)
    rs_land_ints(col, args.q, offsets_at, answers.there)
    rs_land_ints(col, args.b, columns_at, answers.there)
    col.land(args.h, data_at, answers.there)
    rs_csr_shape(answers, name, m.rows, m.cols)


# ---------------------------------------------------------------- pairs by one of their two sides


def rs_by_line[E: CdeColumn](mut col: E, places: List[Words], lines: Int, a: Int) raises -> Interactions:
    """Of the runs of whole numbers `places` (each from 0 to lines - 1), one behind another, a matrix with a row a number and an entry in the
    column it names: its side 1 lists, for each of the `lines`, where in the runs it stands. `a`: the launches' RI_A."""
    var count = 0
    for k in range(len(places)):  # small-loop(one or two runs)
        count += places[k].count
    var head = RunHead(UInt64(0), 1)
    head.a = a
    return Interactions(rs_counted(col, count + 1), places, count, lines, head)
