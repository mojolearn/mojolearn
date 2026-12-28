# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF A SPARSE LU BY COLUMNS, WITH DROPPING (lane w791, 2026-12-23): sparse.linalg's spilu, and splu and spsolve
of a matrix whose fronts would be too large (decomposition/sparse_lu_plan.mojo `wide`). One function per launch's unit,
called by the host's tasks and by the kernel alike (decomposition/sparse_column_lu_run.mojo). A float64 is its word
(core/d64_words.mojo); a step is cholesky/trsm_cell.mojo's, the pivot's rule decomposition/sparse_lu_cells.mojo's.

A UNIT IS A COLUMN k (Gilbert and Peierls 1988): the column of A, less L_q x_q for every earlier column q whose pivot row
it meets, q ascending; its entries in pivot rows are U's, the pivot is taken among the others, and those over the pivot
are L's. Only what is kept is stored, so the storage is the factors'. THE COLUMNS OF ONE LEVEL of the elimination tree
of A^T A share no row whatever the pivots, so they are one launch. A column touches rows of its own subtree alone, which
are neighbours in the numbering here (decomposition/sparse_lu_plan.mojo `ColumnTree.turn`): the columns of a level work
in disjoint parts of one array of n words, and nothing is allocated a column.

WITHOUT DROPPING the nonzero words are the fronts' own: entry (i, j) takes the steps q ascending, and the pivot's rule
and its tie are the same. A step is passed over here when its multiplier or the entry of U it is taken with is zero (a
zero is stored in neither factor), by fronts when the multiplier is: a zero's sign may differ between the two ways, no
other bit (decomposition/sparse_square_run.mojo THE CONTRACT OF THE TWO WAYS).

WHY ASCENDING q IS ENOUGH (the order of a column's solve). The columns a column k must take are those whose pivot row
holds a number of it; taking q can only bring rows that q's L reaches, whose pivots, if they have one, belong to later
columns than q (a row is a pivot once, after every step that fills it). So the least column not yet taken has every
step before it done: a heap of the columns met, the least out first, is a valid order of the triangular solve, and the
same one on every column of the library.

DROPPING (this library's formulas, written after SuperLU's, Li and Shao 2011; decomposition/sparse_column_lu_run.mojo
states them and makes the numbers from the rules' words). A column is finished with everything its predecessors kept,
and then loses: from U the entries below tol_u times the largest entry of its column of A, from L the multipliers below
tol_l; then, of what is left, all but its room: those not above the room's next largest ('interp': not above a line
between the largest and the least, and where that line leaves more than the room, the room's next largest after all),
so equal magnitudes at the cut go together and a column never keeps more than its room. A pivot is never dropped.

THE MODIFIED FACTORIZATIONS (ILU_MILU; lane w844, after the same paper) put what a column loses on its pivot: SMILU_1 the
sum of it, SMILU_2 that sum's magnitude and SMILU_3 the sum of the magnitudes, both away from zero. What U loses goes on
before the multipliers are made, what L loses after.

THE WORDS: x the tables, z the state, li and lv L's rows and multipliers by columns, ui and uv U's columns and entries, c
A's values by columns, w the work and the pivots, room and count two numbers a column of the level. No launch, no
allocation and no state in this file."""
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dsub
from decomposition.sparse_lu_cells import _ahead, lu_own
from decomposition.structured_cells import StPtr
from x_decomp.cells import I32Ptr

# ---- x, n words a table (CX_OFFSETS n + 1): by the column k in elimination order, or by a row's number r
comptime CX_BASE = 0      # the first row of k's subtree
comptime CX_END = 1       # the one after its last
comptime CX_DIAGONAL = 2  # the row of A of its own column's number
comptime CX_ORDER = 3     # the schedule: the column at each place
comptime CX_NAME = 4      # the row of A numbered r
comptime CX_OFFSETS = 5   # where A's column k begins; after them the rows of A's entries
# ---- z, n words a table
comptime CZ_MARK = 0      # the last column that met row r, plus one
comptime CZ_TAKEN = 1     # the column whose pivot row r is, plus one (0: none yet)
comptime CZ_PIVOT = 2     # the pivot row of column k
comptime CZ_LIST = 3      # a column's part: the columns of its U from the front, the rows of its L from the end
comptime CZ_HEAP = 4      # the columns it still has to take, the least first
comptime CZ_L_AT = 5      # where L's column k begins, and its entries
comptime CZ_L_COUNT = 6
comptime CZ_TABLES = 7
# ---- w, n words a table
comptime CW_VALUE = 0     # a column's entries, by row
comptime CW_SIZE = 1      # their magnitudes, to choose among
comptime CW_PIVOT = 2     # the pivots by column
comptime CW_TABLES = 3

# ---- count: the run's state (CS_WORDS words), then by a column's place in the schedule two counts (L's, U's; n
# places), then two places (where its entries of L and of U begin). room: two rooms a place
comptime CS_STOP = 0      # 0: go on; CS_SINGULAR: a column had no pivot; CS_FULL: a level did not fit the storage
comptime CS_DONE = 1      # the levels whose columns are in the factors
comptime CS_END_L = 2     # the entries of L, and of U, in the factors
comptime CS_END_U = 3
comptime CS_NEED_L = 4    # CS_FULL: where the level that did not fit would end (at most 2^31 - 1)
comptime CS_NEED_U = 5
comptime CS_WORDS = 6
comptime CS_SINGULAR = 1
comptime CS_FULL = 2

comptime CL_COLUMN = 0
comptime CL_COLUMN_INTERP = 1
comptime CL_PACK = 2
comptime CL_MOVE = 3
comptime CL_PLACE = 4
comptime CL_CHAIN = 5
comptime CL_CHAIN_INTERP = 6
comptime CL_MILU = 8


struct ClArgs(ImplicitlyCopyable, Movable):
    """A launch's numbers."""
    var n: Int
    var o1: Int        # the first place of the level in the schedule
    var threshold: D64
    var tol_l: D64
    var tol_u: D64
    var cap_l: Int     # the entries the storage of L, and of U, has room for
    var cap_u: Int
    var run: Int       # CL_PLACE: the level's columns; CL_CHAIN: its levels of one column each

    def __init__(out self, n: Int, o1: Int, threshold: D64, tol_l: D64, tol_u: D64, cap_l: Int = 0, cap_u: Int = 0,
                 run: Int = 0):
        self.n = n
        self.o1 = o1
        self.threshold = threshold
        self.tol_l = tol_l
        self.tol_u = tol_u
        self.cap_l = cap_l
        self.cap_u = cap_u
        self.run = run


@always_inline
def _heap_in(heap: I32Ptr, held: Int, key: Int32):
    """`key` into the heap of `held` keys, the least first."""
    var at = held
    while at > 0:
        var up = (at - 1) // 2
        if heap[unsafe_offset=up] <= key:
            break
        heap[unsafe_offset=at] = heap[unsafe_offset=up]
        at = up
    heap[unsafe_offset=at] = key


@always_inline
def _heap_out(heap: I32Ptr, held: Int):
    """The least key of `held` out: the heap of the other held - 1."""
    var key = heap[unsafe_offset=held - 1]
    var left = held - 1
    var at = 0
    while 2 * at + 1 < left:
        var down = 2 * at + 1
        if down + 1 < left and heap[unsafe_offset=down + 1] < heap[unsafe_offset=down]:
            down += 1
        if key <= heap[unsafe_offset=down]:
            break
        heap[unsafe_offset=at] = heap[unsafe_offset=down]
        at = down
    heap[unsafe_offset=at] = key


@always_inline
def _ranked(size: StPtr, count: Int, rank: Int) -> D64:
    """The word of rank `rank` (0: the largest) among the first `count`, which are reordered."""
    var lo = 0
    var hi = count
    while hi - lo > 1:
        var middle = size[unsafe_offset=(lo + hi) // 2]
        var above = lo  # size[lo .. above) are larger, size[above .. at) equal, size[below .. hi) smaller
        var below = hi
        var at = lo
        while at < below:
            var one = size[unsafe_offset=at]
            if dgt(one, middle):
                size[unsafe_offset=at] = size[unsafe_offset=above]
                size[unsafe_offset=above] = one
                above += 1
                at += 1
            elif dlt(one, middle):
                below -= 1
                size[unsafe_offset=at] = size[unsafe_offset=below]
                size[unsafe_offset=below] = one
            else:
                at += 1
        if rank < above:
            hi = above
        elif rank < below:
            return middle
        else:
            lo = below
    return size[unsafe_offset=lo]


@always_inline
def _line[INTERP: Bool](size: StPtr, count: Int, room: Int, most: D64, least: D64) -> D64:
    """The magnitude an entry must pass to be among the `room` (1 .. count - 1) kept of `count`."""
    comptime if INTERP:
        # between 1 / most and 1 / least, room / count of the way
        var near = ddiv(D64_ONE, most)
        var far = ddiv(D64_ONE, least)
        var line = ddiv(D64_ONE, dadd(near, ddiv(dmul(dsub(far, near), dfrom_int(room)), dfrom_int(count))))
        # a line is no rank: where more than the room lie above it the rank cuts, so the room is a most under every
        # word and fill_factor's bound holds (one pass over the column's entries, on the path that drops, 'interp' only)
        var above = 0
        for i in range(count):
            if dgt(size[unsafe_offset=i], line):
                above += 1
        return _ranked(size, count, room) if above > room else line
    else:
        return _ranked(size, count, room)


@always_inline
def _lose[MILU: Int](mut lost: D64, x: D64):
    """ILU_MILU: what a column loses, summed as it is (1, 2) or by magnitude (3)."""
    comptime if MILU != 0:
        lost = dadd(lost, dabs(x) if MILU == 3 else x)


@always_inline
def _made_up[MILU: Int](pivot: D64, lost: D64) -> D64:
    """The pivot with `lost` added: as it is (SMILU_1), or its magnitude away from 0 (SMILU_2, SMILU_3). One it would make
    0 stays."""
    var add = lost
    comptime if MILU != 1:
        add = dabs(lost)
        if dlt(pivot, D64_ZERO):
            add = dneg(add)
    var made = dadd(pivot, add)
    return pivot if dabs(made) == D64_ZERO else made


@always_inline
def _column[INTERP: Bool, MILU: Int](u: Int, a: ClArgs, x: I32Ptr, z: I32Ptr, li: I32Ptr, lv: StPtr, c: StPtr, w: StPtr,
                          room: I32Ptr, count: I32Ptr):
    """CL_COLUMN. Column k's entries kept, in its part of the lists; count: L's, U's (-1, 0: no pivot)."""
    var n = a.n
    var k = Int(x[unsafe_offset=CX_ORDER * n + a.o1 + u])
    var base = Int(x[unsafe_offset=CX_BASE * n + k])
    var end = Int(x[unsafe_offset=CX_END * n + k])
    var name = x.unsafe_offset(CX_NAME * n)
    var offsets = x.unsafe_offset(CX_OFFSETS * n)
    var rows = offsets.unsafe_offset(n).unsafe_offset(1)
    var mark = z.unsafe_offset(CZ_MARK * n)
    var taken = z.unsafe_offset(CZ_TAKEN * n)
    var pivots = z.unsafe_offset(CZ_PIVOT * n)
    var list = z.unsafe_offset(CZ_LIST * n)
    var heap = z.unsafe_offset(CZ_HEAP * n).unsafe_offset(base)
    var l_at = z.unsafe_offset(CZ_L_AT * n)
    var l_count = z.unsafe_offset(CZ_L_COUNT * n)
    var value = w.unsafe_offset(CW_VALUE * n)
    var size = w.unsafe_offset(CW_SIZE * n).unsafe_offset(base)
    var stamp = Int32(k + 1)
    var ups = 0
    var lows = 0
    var held = 0
    var widest = D64_ZERO
    for e in range(Int(offsets[unsafe_offset=k]), Int(offsets[unsafe_offset=k + 1])):
        var r = Int(rows[unsafe_offset=e])
        mark[unsafe_offset=r] = stamp
        value[unsafe_offset=r] = c[unsafe_offset=e]
        widest = dmax(widest, dabs(c[unsafe_offset=e]))
        if taken[unsafe_offset=r] != Int32(0):
            _heap_in(heap, held, taken[unsafe_offset=r])
            held += 1
        else:
            list[unsafe_offset=end - 1 - lows] = Int32(r)
            lows += 1
    while held > 0:
        var q = Int(heap[unsafe_offset=0]) - 1
        _heap_out(heap, held)
        held -= 1
        list[unsafe_offset=base + ups] = Int32(q)
        ups += 1
        var over = value[unsafe_offset=Int(pivots[unsafe_offset=q])]
        if dabs(over) == D64_ZERO:
            continue
        for e in range(Int(l_at[unsafe_offset=q]), Int(l_at[unsafe_offset=q]) + Int(l_count[unsafe_offset=q])):
            var r = Int(li[unsafe_offset=e])
            if mark[unsafe_offset=r] != stamp:
                mark[unsafe_offset=r] = stamp
                value[unsafe_offset=r] = D64_ZERO
                if taken[unsafe_offset=r] != Int32(0):
                    _heap_in(heap, held, taken[unsafe_offset=r])
                    held += 1
                else:
                    list[unsafe_offset=end - 1 - lows] = Int32(r)
                    lows += 1
            value[unsafe_offset=r] = trsm_term_d64(lv[unsafe_offset=e], over, value[unsafe_offset=r])
    # U: what is not below the tolerance, then the room's
    var lost = D64_ZERO
    var line = dmul(a.tol_u, widest)
    var most = D64_ZERO
    var least = D64_INF
    var kept = 0
    for i in range(ups):
        var q = list[unsafe_offset=base + i]
        var own = dabs(value[unsafe_offset=Int(pivots[unsafe_offset=Int(q)])])
        if own != D64_ZERO and not dlt(own, line):
            list[unsafe_offset=base + kept] = q
            size[unsafe_offset=kept] = own
            most = dmax(most, own)
            least = dmin(least, own)
            kept += 1
        else:
            _lose[MILU](lost, value[unsafe_offset=Int(pivots[unsafe_offset=Int(q)])])
    var places = Int(room[unsafe_offset=2 * u + 1])
    if kept > places:
        var left = 0
        if places > 0:
            line = _line[INTERP](size, kept, places, most, least)
            for i in range(kept):
                var q = list[unsafe_offset=base + i]
                if dgt(dabs(value[unsafe_offset=Int(pivots[unsafe_offset=Int(q)])]), line):
                    list[unsafe_offset=base + left] = q
                    left += 1
                else:
                    _lose[MILU](lost, value[unsafe_offset=Int(pivots[unsafe_offset=Int(q)])])
        elif MILU != 0:
            for i in range(kept):
                _lose[MILU](lost, value[unsafe_offset=Int(pivots[unsafe_offset=Int(list[unsafe_offset=base + i])])])
        kept = left
    count[unsafe_offset=2 * u + 1] = Int32(kept)
    # the pivot
    var best = -1
    var on = -1
    var diagonal = Int(x[unsafe_offset=CX_DIAGONAL * n + k])
    for i in range(lows):
        var r = Int(list[unsafe_offset=end - 1 - i])
        if r == diagonal:
            on = r
        if best < 0 or _ahead(value[unsafe_offset=r], Int(name[unsafe_offset=r]), value[unsafe_offset=best], Int(name[unsafe_offset=best])):
            best = r
    if best < 0 or dabs(value[unsafe_offset=best]) == D64_ZERO:
        count[unsafe_offset=2 * u] = Int32(-1)
        return
    if on >= 0 and lu_own(dabs(value[unsafe_offset=on]), dabs(value[unsafe_offset=best]), a.threshold):
        best = on
    var pivot = value[unsafe_offset=best]
    comptime if MILU != 0:
        pivot = _made_up[MILU](pivot, lost)
        lost = D64_ZERO
    pivots[unsafe_offset=k] = Int32(best)
    taken[unsafe_offset=best] = stamp
    w[unsafe_offset=CW_PIVOT * n + k] = pivot
    # L, the same way
    most = D64_ZERO
    least = D64_INF
    kept = 0
    for i in range(lows):
        var r = Int(list[unsafe_offset=end - 1 - i])
        if r == best or dabs(value[unsafe_offset=r]) == D64_ZERO:
            continue
        var l = trsm_pivot_d64(value[unsafe_offset=r], pivot)
        var own = dabs(l)
        if own != D64_ZERO and not dlt(own, a.tol_l):
            value[unsafe_offset=r] = l
            list[unsafe_offset=end - 1 - kept] = Int32(r)
            size[unsafe_offset=kept] = own
            most = dmax(most, own)
            least = dmin(least, own)
            kept += 1
        else:
            _lose[MILU](lost, l)
    places = Int(room[unsafe_offset=2 * u])
    if kept > places:
        var left = 0
        if places > 0:
            line = _line[INTERP](size, kept, places, most, least)
            for i in range(kept):
                var r = list[unsafe_offset=end - 1 - i]
                if dgt(dabs(value[unsafe_offset=Int(r)]), line):
                    list[unsafe_offset=end - 1 - left] = r
                    left += 1
                else:
                    _lose[MILU](lost, value[unsafe_offset=Int(r)])
        elif MILU != 0:
            for i in range(kept):
                _lose[MILU](lost, value[unsafe_offset=Int(list[unsafe_offset=end - 1 - i])])
        kept = left
    comptime if MILU != 0:
        # (a multiplier stands for itself times the pivot; those kept were made with the pivot before, as SuperLU's are)
        w[unsafe_offset=CW_PIVOT * n + k] = _made_up[MILU](pivot, dmul(pivot, lost))
    count[unsafe_offset=2 * u] = Int32(kept)


@always_inline
def _place(width: Int, a: ClArgs, count: I32Ptr):
    """CL_PLACE. Where the entries of the `width` columns at places a.o1 .. begin in the factors, from their counts, in
    the schedule's order; the run's state moves on. A column without a pivot stops the run (CS_SINGULAR); so does a
    level that ends past the storage (CS_FULL, with where it would end): its columns stay in the work array, nothing
    of it is placed, and the host gives room and places it again. One thread: a place is the sum of the counts
    before it."""
    if count[unsafe_offset=CS_STOP] != Int32(0):
        return
    var counts = count.unsafe_offset(CS_WORDS).unsafe_offset(2 * a.o1)
    var starts = counts.unsafe_offset(2 * a.n)
    var end_l = Int(count[unsafe_offset=CS_END_L])
    var end_u = Int(count[unsafe_offset=CS_END_U])
    for u in range(width):
        if counts[unsafe_offset=2 * u] < Int32(0):
            count[unsafe_offset=CS_STOP] = Int32(CS_SINGULAR)
            return
        starts[unsafe_offset=2 * u] = Int32(min(end_l, 2147483647))
        starts[unsafe_offset=2 * u + 1] = Int32(min(end_u, 2147483647))
        end_l += Int(counts[unsafe_offset=2 * u])
        end_u += Int(counts[unsafe_offset=2 * u + 1])
    if end_l > a.cap_l or end_u > a.cap_u:
        count[unsafe_offset=CS_NEED_L] = Int32(min(end_l, 2147483647))
        count[unsafe_offset=CS_NEED_U] = Int32(min(end_u, 2147483647))
        count[unsafe_offset=CS_STOP] = Int32(CS_FULL)
        return
    count[unsafe_offset=CS_END_L] = Int32(end_l)
    count[unsafe_offset=CS_END_U] = Int32(end_u)
    count[unsafe_offset=CS_DONE] += Int32(1)


@always_inline
def _pack(u: Int, a: ClArgs, x: I32Ptr, z: I32Ptr, li: I32Ptr, lv: StPtr, ui: I32Ptr, uv: StPtr, w: StPtr,
          count: I32Ptr):
    """CL_PACK. The entries column a.o1 + u of the schedule kept, to the places CL_PLACE gave them."""
    var n = a.n
    var k = Int(x[unsafe_offset=CX_ORDER * n + a.o1 + u])
    var base = Int(x[unsafe_offset=CX_BASE * n + k])
    var end = Int(x[unsafe_offset=CX_END * n + k])
    var pivots = z.unsafe_offset(CZ_PIVOT * n)
    var list = z.unsafe_offset(CZ_LIST * n)
    var value = w.unsafe_offset(CW_VALUE * n)
    var counts = count.unsafe_offset(CS_WORDS).unsafe_offset(2 * (a.o1 + u))
    var starts = counts.unsafe_offset(2 * n)
    var at = Int(starts[unsafe_offset=0])
    z[unsafe_offset=CZ_L_AT * n + k] = starts[unsafe_offset=0]
    z[unsafe_offset=CZ_L_COUNT * n + k] = counts[unsafe_offset=0]
    for i in range(Int(counts[unsafe_offset=0])):
        var r = list[unsafe_offset=end - 1 - i]
        li[unsafe_offset=at + i] = r
        lv[unsafe_offset=at + i] = value[unsafe_offset=Int(r)]
    at = Int(starts[unsafe_offset=1])
    for i in range(Int(counts[unsafe_offset=1])):
        var q = list[unsafe_offset=base + i]
        ui[unsafe_offset=at + i] = q
        uv[unsafe_offset=at + i] = value[unsafe_offset=Int(pivots[unsafe_offset=Int(q)])]


@always_inline
def cl_cell[CELL_IN: Int](u: Int, a: ClArgs, x: I32Ptr, z: I32Ptr, li: I32Ptr, lv: StPtr, ui: I32Ptr, uv: StPtr, c: StPtr,
                       w: StPtr, room: I32Ptr, count: I32Ptr):
    """Unit u of the launch CELL. A column, a level's places and its packing do nothing once the run has stopped
    (CS_STOP): the host reads why at its next read, and nothing was written past the storage meanwhile. CELL is one of
    CL_* plus CL_MILU times ILU_MILU's number (0 SILU, 1 .. 3 SMILU_1 .. 3)."""
    comptime MILU = CELL_IN // CL_MILU
    comptime CELL = CELL_IN % CL_MILU
    comptime if CELL == CL_COLUMN:
        if count[unsafe_offset=CS_STOP] == Int32(0):
            _column[False, MILU](u, a, x, z, li, lv, c, w, room.unsafe_offset(2 * a.o1), count.unsafe_offset(CS_WORDS).unsafe_offset(2 * a.o1))
    elif CELL == CL_COLUMN_INTERP:
        if count[unsafe_offset=CS_STOP] == Int32(0):
            _column[True, MILU](u, a, x, z, li, lv, c, w, room.unsafe_offset(2 * a.o1), count.unsafe_offset(CS_WORDS).unsafe_offset(2 * a.o1))
    elif CELL == CL_PLACE:
        # one unit a level
        _place(a.run, a, count)
    elif CELL == CL_PACK:
        if count[unsafe_offset=CS_STOP] == Int32(0):
            _pack(u, a, x, z, li, lv, ui, uv, w, count)
    elif CELL == CL_CHAIN or CELL == CL_CHAIN_INTERP:
        # one unit: a.run levels of one column each, one after the other. A column's own steps are CL_COLUMN's, in
        # its order, and a level's column reads the factors as the levels before left them: the words are those of a
        # launch a level
        for step in range(a.run):
            if count[unsafe_offset=CS_STOP] != Int32(0):
                return
            var one = ClArgs(a.n, a.o1 + step, a.threshold, a.tol_l, a.tol_u, a.cap_l, a.cap_u, 1)
            comptime if CELL == CL_CHAIN_INTERP:
                _column[True, MILU](0, one, x, z, li, lv, c, w, room.unsafe_offset(2 * one.o1), count.unsafe_offset(CS_WORDS).unsafe_offset(2 * one.o1))
            else:
                _column[False, MILU](0, one, x, z, li, lv, c, w, room.unsafe_offset(2 * one.o1), count.unsafe_offset(CS_WORDS).unsafe_offset(2 * one.o1))
            _place(1, one, count)
            if count[unsafe_offset=CS_STOP] != Int32(0):
                return
            _pack(0, one, x, z, li, lv, ui, uv, w, count)
    elif CELL == CL_MOVE:
        # an entry of a factor to larger storage
        ui[unsafe_offset=u] = li[unsafe_offset=u]
        uv[unsafe_offset=u] = lv[unsafe_offset=u]
