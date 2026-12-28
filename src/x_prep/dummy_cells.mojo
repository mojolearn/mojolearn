# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF THE DUMMY ESTIMATORS (audit w743a, 2026-12-23; scikit-learn 1.9.1 sklearn/dummy.py): what one unit of a
fit's statistics or of an answer writes. One body: a GPU runs one thread a cell (x_prep/dummy_device.mojo), the host
column the same cells across its cores (x_prep/dummy_host.mojo), so the columns agree bit for bit. The order of the
launches is x_prep/dummy_run.mojo's. No launch, no allocation.

FLOAT64 is core/d64_words.mojo's: words the host, NVIDIA and AMD add and multiply with their double unit and Apple with
integer arithmetic, the same IEEE result. A sum runs over FIXED leaves of DM_LEAF rows, then over the leaves in order: a
function of the rows alone, never of the threads.

THE WORDS of a launch: `y` the call's targets (int32 class codes or float32 values, their bits) and `w` its float32
weights, read only; `v` the 64-bit work words; `o` and `p` the 32-bit and 64-bit answers."""
from std.memory import bitcast
from checks.numerics import ftz
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, deq, dfrom_f32, dgt, dlt, dmul
from randstreams.stream import rs_integer_at, rs_stream, rs_uniform_at

comptime DmU = MutPointer[UInt32, MutUntrackedOrigin]
comptime DmW = MutPointer[UInt64, MutUntrackedOrigin]

#: the rows one unit of a sum's first stage adds: part of the result's order
comptime DM_LEAF = 512

comptime DM_RAN_HOST = 1
comptime DM_RAN_DEVICE = 2


@fieldwise_init
struct DmArgs(ImplicitlyCopyable, Movable):
    """The scalars of one launch: six sizes or places and two words. Which is which: `dm_cell`."""
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var s0: UInt64
    var s1: UInt64


def dm_args(i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0, i5: Int = 0, s0: UInt64 = 0,
            s1: UInt64 = 0) -> DmArgs:
    return DmArgs(i0, i1, i2, i3, i4, i5, s0, s1)


trait DmColumn(Deinitable, Movable):
    """Where a Dummy member's launches run: `DmHost` (x_prep/dummy_host.mojo) or `DmDevice` (x_prep/dummy_device.mojo)."""

    def __init__(out self, y: Int, y_count: Int, weights: Int, weight_count: Int, narrow: Int, narrow_count: Int,
                 wide: Int, wide_count: Int, words: Int) raises:
        """A column over the caller's 32-bit targets and weights (read), its 32-bit and 64-bit answers (addresses and
        counts; 0, 0: none) and `words` 64-bit work words (not cleared)."""
        ...

    def run[CELL: Int](mut self, rows: Int, cols: Int, work: Int, a: DmArgs) raises:
        """The rows x cols cells of the launch CELL; `work` a cell's operations (it sizes the host's tasks)."""
        ...

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        """A table into the work words from `at`."""
        ...

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` work words from `at`; waits."""
        ...

    def order(mut self, count: Int, to: Int) raises:
        """The places 0 .. count - 1 in the order of the first `count` work words (each below 2^32), ties by the lower
        place, into the work words from `to`."""
        ...

    def finish(mut self) raises -> Int:
        """The answers in the caller's words, nothing left in flight; where the launches ran (DM_RAN_*)."""
        ...


# ---------------------------------------------------------------- the bodies


@always_inline
def dm_weight(w: DmU, weighted: Bool, row: Int) -> D64:
    return dfrom_f32(ftz(bitcast[DType.float32](w[unsafe_offset=row]))) if weighted else D64_ONE


@always_inline
def dm_rank_word(value: Float32) -> UInt32:
    """The word that orders as the finite float32 does (both zeros one word)."""
    var x = ftz(value)
    if x == Float32(0.0):
        return 0x80000000
    var bits = bitcast[DType.uint32](x)
    return ~bits if (bits >> 31) != 0 else bits | 0x80000000


@always_inline
def dm_of_rank_word(word: UInt64) -> Float32:
    """The value `dm_rank_word` ordered."""
    var bits = UInt32(word & 0xFFFFFFFF)
    return bitcast[DType.float32](bits ^ 0x80000000 if (bits >> 31) != 0 else ~bits)


@always_inline
def _line_of(offsets: DmW, count: Int, unit: Int) -> Int:
    """The last line whose first unit is not past `unit`."""
    var low = 0
    var high = count
    while high - low > 1:  # bisection of the lines
        var middle = (low + high) // 2
        if offsets[unsafe_offset=middle] <= UInt64(unit):
            low = middle
        else:
            high = middle
    return low


@always_inline
def dm_class_leaf(t: Int, order_at: Int, starts_at: Int, offsets_at: Int, classes: Int, weighted: Bool, to: Int,
                  w: DmU, v: DmW):
    """Leaf t of the classes' weight sums: a run of DM_LEAF rows of one class, in row order."""
    var c = _line_of(v.unsafe_offset(offsets_at), classes, t)
    var first = Int(v[unsafe_offset=starts_at + c]) + (t - Int(v[unsafe_offset=offsets_at + c])) * DM_LEAF
    var total = D64_ZERO
    for q in range(first, min(first + DM_LEAF, Int(v[unsafe_offset=starts_at + c + 1]))):  # the leaf's rows
        total = dadd(total, dm_weight(w, weighted, Int(v[unsafe_offset=order_at + q])))
    v[unsafe_offset=to + t] = total


@always_inline
def dm_mean_leaf(t: Int, j: Int, rows: Int, outputs: Int, weighted: Bool, y: DmU, w: DmU, v: DmW):
    """Leaf t of the sum of weight x value of output j, or for j = outputs of the weights."""
    var total = D64_ZERO
    for i in range(t * DM_LEAF, min((t + 1) * DM_LEAF, rows)):  # the leaf's rows
        var weight = dm_weight(w, weighted, i)
        if j == outputs:
            total = dadd(total, weight)
        else:
            total = dadd(total, dmul(weight, dfrom_f32(ftz(bitcast[DType.float32](y[unsafe_offset=i * outputs + j])))))
    v[unsafe_offset=t * (outputs + 1) + j] = total


@always_inline
def dm_weight_find(rows: Int, order_at: Int, leaves_at: Int, leaves: Int, to: Int, fraction: D64, w: DmU, v: DmW):
    """scikit-learn's `_weighted_percentile` of one column: the first value, ascending, whose cumulative weight reaches
    fraction x the total (the first of positive weight when that is 0). The cumulative weight at a row is the sum of the
    leaves before its own plus the running sum inside it."""
    var total = D64_ZERO
    for t in range(leaves):  # the leaves, in order
        total = dadd(total, v[unsafe_offset=leaves_at + t])
    var aim = dmul(fraction, total)
    var zero = deq(aim, D64_ZERO)
    var found = rows - 1
    var before = D64_ZERO
    for t in range(leaves):  # the leaves, in order
        var through = dadd(before, v[unsafe_offset=leaves_at + t])
        if dlt(through, aim) or (zero and not dgt(through, D64_ZERO)):
            before = through
            continue
        var inside = D64_ZERO
        found = min((t + 1) * DM_LEAF, rows) - 1
        for q in range(t * DM_LEAF, min((t + 1) * DM_LEAF, rows)):  # the leaf's rows
            inside = dadd(inside, dm_weight(w, True, Int(v[unsafe_offset=order_at + q])))
            var held = dadd(before, inside)
            if not (dlt(held, aim) or (zero and not dgt(held, D64_ZERO))):
                found = q
                break
        break
    v[unsafe_offset=to] = v[unsafe_offset=Int(v[unsafe_offset=order_at + found])]


@always_inline
def dm_drawn(r: Int, first: Int, classes: Int, limits_at: Int, uniform: Bool, seed: UInt64, stream: UInt64,
             v: DmW) -> Int:
    """The class one output draws for row r: every class as likely, or the first whose limit passes the draw. A limit is
    the class' cumulative share on the draw's own 2^-24 grid (x_prep/dummy_run.mojo `dummy_limits`)."""
    var s = rs_stream(seed, stream)
    if uniform:
        return Int(rs_integer_at(s, UInt64(r), 0, UInt64(classes)))
    var u = rs_uniform_at(s, UInt64(r), Float32(0.0), Float32(1.0))
    for c in range(classes):  # small-loop(one output's classes)
        if u < bitcast[DType.float32](UInt32(v[unsafe_offset=limits_at + first + c] & 0xFFFFFFFF)):
            return c
    return classes - 1


# ---------------------------------------------------------------- the launches

comptime DM_CELL_CLASS_KEY = 0
comptime DM_CELL_RANK_KEY = 1
comptime DM_CELL_START = 2
comptime DM_CELL_CLASS_LEAF = 3
comptime DM_CELL_CLASS_TOTAL = 4
comptime DM_CELL_MEAN_LEAF = 5
comptime DM_CELL_MEAN_TOTAL = 6
comptime DM_CELL_PICK = 7
comptime DM_CELL_WEIGHT_LEAF = 8
comptime DM_CELL_WEIGHT_FIND = 9
comptime DM_CELL_REPEAT_NARROW = 10
comptime DM_CELL_REPEAT_WIDE = 11
comptime DM_CELL_DRAW = 12
comptime DM_CELL_MARK_NARROW = 13
comptime DM_CELL_MARK_WIDE = 14


@always_inline
def dm_cell[CELL: Int](r: Int, j: Int, a: DmArgs, y: DmU, w: DmU, v: DmW, o: DmU, p: DmW):
    """Cell (r, j) of the launch CELL, a compile-time choice."""
    comptime if CELL == DM_CELL_CLASS_KEY:  # i0 the outputs, i1 the output, i2 its classes; a wrong code sorts last
        var code = Int(bitcast[DType.int32](y[unsafe_offset=r * a.i0 + a.i1]))
        v[unsafe_offset=r] = UInt64(code if code >= 0 and code < a.i2 else a.i2)
    elif CELL == DM_CELL_RANK_KEY:  # i0 the outputs, i1 the output
        v[unsafe_offset=r] = dm_rank_word(bitcast[DType.float32](y[unsafe_offset=r * a.i0 + a.i1])).cast[DType.uint64]()
    elif CELL == DM_CELL_START:  # i0 the rows, i1 their order, i2 the answer: the first sorted row of class r or above
        var low = 0
        var high = a.i0
        while low < high:  # bisection of the sorted keys
            var middle = (low + high) // 2
            if v[unsafe_offset=Int(v[unsafe_offset=a.i1 + middle])] < UInt64(r):
                low = middle + 1
            else:
                high = middle
        v[unsafe_offset=a.i2 + r] = UInt64(low)
    elif CELL == DM_CELL_CLASS_LEAF:
        dm_class_leaf(r, a.i0, a.i1, a.i2, a.i3, True, a.i4, w, v)
    elif CELL == DM_CELL_CLASS_TOTAL:  # i0 the classes' first leaves, i1 the leaves, i2 the answer
        var total = D64_ZERO
        for t in range(Int(v[unsafe_offset=a.i0 + r]), Int(v[unsafe_offset=a.i0 + r + 1])):  # the class' leaves, in order
            total = dadd(total, v[unsafe_offset=a.i1 + t])
        v[unsafe_offset=a.i2 + r] = total
    elif CELL == DM_CELL_MEAN_LEAF:
        dm_mean_leaf(r, j, a.i0, a.i1, a.i2 != 0, y, w, v)
    elif CELL == DM_CELL_MEAN_TOTAL:  # i0 the leaves, i1 the width of one, i2 the answer
        var total = D64_ZERO
        for t in range(a.i0):  # the leaves, in order
            total = dadd(total, v[unsafe_offset=t * a.i1 + r])
        v[unsafe_offset=a.i2 + r] = total
    elif CELL == DM_CELL_PICK:  # i0 the order, i1 the answer, i2 + r the sorted place read, at most i3
        v[unsafe_offset=a.i1 + r] = v[unsafe_offset=Int(v[unsafe_offset=a.i0 + min(a.i2 + r, a.i3)])]
    elif CELL == DM_CELL_WEIGHT_LEAF:  # i0 the rows, i1 their order, i2 the answer
        var total = D64_ZERO
        for q in range(r * DM_LEAF, min((r + 1) * DM_LEAF, a.i0)):  # the leaf's rows
            total = dadd(total, dm_weight(w, True, Int(v[unsafe_offset=a.i1 + q])))
        v[unsafe_offset=a.i2 + r] = total
    elif CELL == DM_CELL_WEIGHT_FIND:
        dm_weight_find(a.i0, a.i1, a.i2, a.i3, a.i4, a.s0, w, v)
    elif CELL == DM_CELL_REPEAT_NARROW:  # i0 the columns; the row's words at 0
        o[unsafe_offset=r * a.i0 + j] = v[unsafe_offset=j].cast[DType.uint32]()
    elif CELL == DM_CELL_REPEAT_WIDE:
        p[unsafe_offset=r * a.i0 + j] = v[unsafe_offset=j]
    elif CELL == DM_CELL_DRAW:  # i0 outputs, i1 (first, classes) of each, i2 uniform, i3 the codes' place or -1: o
        var code = dm_drawn(r, Int(v[unsafe_offset=a.i1 + 2 * j]), Int(v[unsafe_offset=a.i1 + 2 * j + 1]), 0, a.i2 != 0, a.s0, a.s1 | UInt64(j), v)
        if a.i3 < 0:
            o[unsafe_offset=r * a.i0 + j] = UInt32(code)
        else:
            v[unsafe_offset=a.i3 + r * a.i0 + j] = UInt64(code)
    else:  # i0 the columns, i1 the outputs, i2 (first, classes) of each, i3 each column's output, i4 the codes
        var output = Int(v[unsafe_offset=a.i3 + j])
        var held = v[unsafe_offset=a.i4 + r * a.i1 + output] + v[unsafe_offset=a.i2 + 2 * output] == UInt64(j)
        comptime if CELL == DM_CELL_MARK_NARROW:
            o[unsafe_offset=r * a.i0 + j] = (a.s0 if held else a.s1).cast[DType.uint32]()
        else:
            p[unsafe_offset=r * a.i0 + j] = a.s0 if held else a.s1
