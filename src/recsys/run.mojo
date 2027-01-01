# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE DRIVERS OF mojolearn.recsys SHARE, over either column (cde/column.mojo): the request's settings, the matrix products, the scratch of
a launch, first factors, whole numbers in and out, a CSR answer.

THE PRODUCTS are x_decomp's own (LinKit.mm), whose table the route row lends; they run on the session's queue, as every launch here does, so a
launch reads what a product before it wrote and nobody waits.

CARE: once a call or once a half-step; no loop here is over rows or entries but the packing of a sparse answer, which is host memory. State:
none."""
from std.math import isfinite
from std.memory import unsafe_memcpy
from cde.column import CdeArgs, CdeCell, CdeColumn, Words
from cde.request import Answers, all_finite
from cde.run import fold_room
from core.device_write import on_device
from core.entry_table import EntryRef, entry_ref_call
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from core.host_column import host_items
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.seed_none import SEED_NONE_MODEL, SEED_NONE_SAMPLER, seed_of_none
from core.session_context import sequence_ctx
from core.sparse_admit import SPARSE_LAYOUT_BIT
from core.sparse_result import sparse_csr_fields
from optimize.words import opt_range
from recsys.draws import rs_seed_word
from recsys.matrix import HeldInts, Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import Counted, Drawn, Filled, Outside
from recsys.words import A_TABLE, I_DTYPE, Q_SEED, Q_SEED_GIVEN, RI_COLS, RI_HEAD, RI_K, RI_ROWS
from x_decomp.descriptor_schema import XD_CAPABILITIES
from x_decomp.linalg_ops_kit_run import LinKit

comptime _I32H = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32H = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the settings


def rs_there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    """Whether the numbers of array k lie on the device: of a sparse matrix its values (core/sparse_admit.mojo, word 5)."""
    if a[unsafe_offset=k] == 0:
        return False
    var dtype = q[unsafe_offset=I_DTYPE + k]
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        return on_device(Int(_I64H(unsafe_from_address=a[unsafe_offset=k])[unsafe_offset=5]))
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
    """The words cde/run.mojo `fold_rows` folds such rows in."""
    return col.rent(max(fold_room(rows, wide), 1))


def rs_filled[E: CdeColumn](mut col: E, words: Words, value: Float32) raises:
    var args = CdeArgs()
    args.e = col.put([value])
    args.h = words
    col.cells[Filled](words.count, 0, 0, args, words.count)


def rs_settled() raises:
    """Waits: every launch and copy so far has run."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        sequence_ctx().synchronize()


# ---------------------------------------------------------------- a sparse answer


struct HomeCsr(Movable):
    """A matrix' offsets, columns and some numbers of its entries on the host, for an answer that is a sparse matrix of its own."""

    var rows: Int
    var cols: Int
    var entries: Int
    var offsets: Int
    var columns: Int
    var numbers: List[List[Float32]]
    var at: List[Int]

    def __init__[E: CdeColumn](out self, mut col: E, m: Interactions, given: List[Words]) raises:
        """`given`: runs of a number an entry of side 0. Waits."""
        self.rows = m.rows
        self.cols = m.cols
        self.entries = m.entries
        self.numbers = List[List[Float32]]()
        self.at = List[Int]()
        for k in range(len(given)):  # small-loop(the runs asked for)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                self.at.append(given[k].at)
            else:
                var home = List[Float32](length=max(m.entries, 1), fill=Float32(0))
                self.at.append(Int(home.unsafe_ptr()))
                col.land(given[k], self.at[k], False)
                self.numbers.append(home^)
        var ints = col.home_ints(m.ints)
        rs_settled()
        self.offsets = ints + 4 * RI_HEAD
        self.columns = ints + 4 * m.columns_at()


def rs_csr_field(mut answers: Answers, name: String, home: HomeCsr, which: Int) raises:
    """The sparse field `name`: the matrix' entries with the numbers of run `which`."""
    sparse_csr_fields(answers.fields, home.rows, home.cols, home.offsets, home.columns, home.at[which], MEMBER_F32, name + ".")


def rs_csr_part(mut answers: Answers, name: String, home: HomeCsr, marked: Bool) raises:
    """The sparse field `name`: the entries whose number in run 1 is (`marked`) or is not above 0, with their numbers of run 0."""
    var rows = home.rows
    var ptr = _I32H(unsafe_from_address=home.offsets)
    var idx = _I32H(unsafe_from_address=home.columns)
    var val = _F32H(unsafe_from_address=home.at[0])
    var mark = _F32H(unsafe_from_address=home.at[1])
    var offsets = List[Int32](length=rows + 1, fill=Int32(0))
    var to = _I32H(unsafe_from_address=Int(offsets.unsafe_ptr()))

    def count(r: Int) {imm ptr, imm mark, imm to, imm marked}:
        var found = 0
        for t in range(Int(ptr[unsafe_offset=r]), Int(ptr[unsafe_offset=r + 1])):  # PACK: a row's entries
            if (mark[unsafe_offset=t] > Float32(0)) == marked:
                found += 1
        to[unsafe_offset=r + 1] = Int32(found)

    host_items(count, rows, rows + home.entries)
    for r in range(rows):  # PACK: the rows' starts, a running sum
        offsets[r + 1] += offsets[r]
    var kept = Int(offsets[rows])
    var columns = List[Int32](length=max(kept, 1), fill=Int32(0))
    var values = List[Float32](length=max(kept, 1), fill=Float32(0))
    var c_to = _I32H(unsafe_from_address=Int(columns.unsafe_ptr()))
    var v_to = _F32H(unsafe_from_address=Int(values.unsafe_ptr()))

    def fill(r: Int) {imm ptr, imm idx, imm val, imm mark, imm to, imm c_to, imm v_to, imm marked}:
        var at = Int(to[unsafe_offset=r])
        for t in range(Int(ptr[unsafe_offset=r]), Int(ptr[unsafe_offset=r + 1])):  # PACK: a row's entries
            if (mark[unsafe_offset=t] > Float32(0)) == marked:
                c_to[unsafe_offset=at] = idx[unsafe_offset=t]
                v_to[unsafe_offset=at] = val[unsafe_offset=t]
                at += 1

    host_items(fill, rows, rows + 2 * home.entries)
    sparse_csr_fields(answers.fields, rows, home.cols, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()), MEMBER_F32,
                      name + ".")
    _ = len(offsets)  # read through their addresses above
    _ = len(columns)
    _ = len(values)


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
