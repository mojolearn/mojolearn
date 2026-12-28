# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF A SPARSE LU WITH THRESHOLD PARTIAL PIVOTING AND OF THE SOLVES ON ITS FACTORS (lane w786, 2026-12-23):
Pr A Pc = L U for sparse.linalg's spsolve, splu, factorized and inv (spilu, and a matrix whose fronts would be too large:
decomposition/sparse_column_lu_cells.mojo). One function per launch's unit, called by the host's tasks and by the kernel
alike (decomposition/sparse_lu_run.mojo), so every column makes the same words. A float64 is its word and every operation
core/d64_words.mojo's; a step of an elimination or a substitution is cholesky/trsm_cell.mojo's `trsm_term_d64`, t - l u
in one rounding, and is passed over when l is zero.

THE FRONTS (decomposition/sparse_lu_plan.mojo lays them out). A front is a dense matrix, row by row: its columns are its
pivot columns, then the later columns any of its rows can hold; its rows are the rows of A whose first column is one of
its pivots, after the rows its children did not use. So every row that can hold a number in a pivot column is in the
front, and the pivot is chosen among all of them, as in SuperLU: the largest magnitude, unless the diagonal entry's is at
least diag_pivot_thresh times it. A tie of magnitudes goes to the lower row of A. The rows a front did not use, with what
is left of them, are copied into its parent; nothing is ever added, so the order of the copies is no matter.

THE PIVOT, EXACTLY (SuperLU's rule, its dpivotL; lane w798 read it against the cells). Among the rows of the front not
yet pivots, `best` is the one of largest magnitude in the column, of equal ones the lower row of A (`_ahead` is a strict
order, so chunks, threads and devices find the same row). The diagonal's row is the row of A with the column's own
number in A, whatever the column ordering; it is the pivot when it is still a candidate, its entry is not zero and its
magnitude is at least diag_pivot_thresh times best's (`lu_own`): 1 is partial pivoting with a tie to the diagonal, 0
the diagonal whenever it is not zero. SINGULAR means a pivot that is exactly zero, +0 or -0: every candidate of a column
is zero (Z_SINGULAR; the factorization goes on over zeros and is thrown away). A tiny pivot is a pivot, as in SuperLU:
nothing here calls a matrix singular for being badly conditioned.

THE ORDER OF THE ARITHMETIC, THE SAME ON EVERY COLUMN OF THE LIBRARY. Entry (i, j) of a front takes its steps for k = 0,
1, .. in that order, whatever the block of columns eliminated together and whether one thread takes the whole front
(LU_SMALL) or a launch splits it: a small and a large front, any panel size and every column make the same words. A
step is one fused t - l u (`trsm_term_d64`), a quotient one correctly rounded division; a float64 is its word, in
core/d64_words.mojo's integer arithmetic where the device has no float64 (no cell holds a Float64). Units of one launch
write disjoint words (a row, a column, a tile, a front), so no order among threads enters a word; the fronts of a level
share no row and no column of pivots. The pivot columns' order (the postorder of the elimination tree) changes no word
against the ordering as given: a column is changed by the columns of its own subtree alone.

THE SOLVES ON THE FRONTS. Forward, level by level from the leaves: a front's pivot rows in order (SV_DOWN_TRI), then
its other rows (SV_DOWN_RECT), each row taking the front's multipliers in ascending pivot order; a row lies in one front
a level, so the launches of a level write disjoint words, and a row has taken every earlier front's multipliers when
its own front begins. Subtrees of few words (LU_RUN_WORDS) come before every level, a thread a subtree and right side
walking its fronts in their order (SV_DOWN_RUN), and after every level going back (SV_UP_RUN); a front of few words
above them is one thread's too (SV_DOWN_ONE). Backward from the roots: a pivot row takes its columns DESCENDING, the later ones (all of
ancestor fronts, solved) and then the front's own from the last. L's diagonal is one and is not stored.

ONE ORDER A ROW, SO THE THREADS CHANGE NO WORD. A row's answer is its right side less its terms, one fused step each:
the word depends on the order of that row's own terms and on nothing else. The order is fixed, a row of L ascending
and a row of U descending, and both are the orders a dense triangle allows to be split: going forward, once the first
q columns are solved every row below them can take those columns, ascending, without waiting for a row between; going
backward the same from the last column. (Ascending for U would make row k wait for row k + 1 whole: one thread a
front.) So a large front is solved by blocks of the panel's columns: one thread a front and right side solves the
block's own triangle (SV_DOWN_BLOCK, SV_UP_BLOCK: its rows, each over the block's columns in the order), then one
thread a row and right side takes the block's columns in an in-thread loop in the order (SV_DOWN_ROWS, SV_UP_ROWS; a
row's later columns before any block, SV_UP_OUT). Every row meets the blocks in the order and each block's columns in
the order: the same sequence of steps as one thread walking the row (SV_DOWN_TRI, SV_DOWN_RECT and SV_UP, which a small
front takes), whatever the panel, and as a row of the triangle (decomposition/sparse_work_cells.mojo `_solve_row`,
which reads a lower row ascending and an upper one descending). So a solution has the same words by fronts and by
columns, and from splu_solve on the factors. The units of a launch write their own row's word alone.

THE WORDS a cell reads: t the table (int64), x the lists (int32), z the state (int32), v the fronts, w the threshold and
A's values, y and s the right sides and the solution. No launch, no allocation and no state in this file."""
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import D64, D64_ZERO, dabs, deq, dge, dgt, dmul
from decomposition.structured_cells import StIntPtr, StPtr
from x_decomp.cells import I32Ptr

# ---- a front's words in t: LU_FRONT words a front
comptime F_VALUES = 0   # its first word in v
comptime F_ROWS = 1     # m
comptime F_PIVOTS = 2   # np, at most m
comptime F_COLS = 3     # nc
comptime F_IDS = 4      # in z: the row of A at each of its rows
comptime F_LIST = 5     # in x: its columns, ascending
comptime F_FIRST = 6    # its first pivot column
comptime F_PARENT = 7   # -1: none
comptime F_START = 8    # its first unused row's place in the parent
comptime F_MAP = 9      # in x: the places of its later columns in the parent
comptime F_SCAN = 10    # in z: two words a chunk of the pivot search
comptime F_FACTOR = 11  # its first word among the gathered factors
comptime LU_FRONT = 12

# ---- after the fronts: running sums over the schedule, fronts + 1 words a kind
comptime SUM_ROWS = 0
comptime SUM_COLS = 1
comptime SUM_CHUNKS = 2
comptime SUM_TILES = 3
comptime LU_SUMS = 4

# ---- z: whether a pivot was zero, then the row of the front each pivot came from, a column each
comptime Z_SINGULAR = 0
comptime Z_PIVOTS = 1
# ---- w
comptime W_PIVOT = 0    # diag_pivot_thresh
comptime W_VALUES = 1   # A's values

#: rows of a chunk of the pivot search; columns of a tile of the update
comptime LU_CHUNK = 64
comptime LU_TILE = 16
#: a front of at most this many words is one unit's work: its whole elimination is then about what a launch costs
comptime LU_SMALL_WORDS = 4096
#: a solve walks a front, or a whole subtree of them, of at most this many words in one thread a right side: it takes at
#: most a step a word each way, one after the other, about what the launches of one level cost, and a subtree of small
#: fronts saves the launches of every level but one. A schedule alone: no word depends on it (ONE ORDER A ROW)
comptime LU_RUN_WORDS = 1024

comptime LU_PLACE = 0
comptime LU_SMALL = 1
comptime LU_SCAN = 2
comptime LU_PIVOT = 3
comptime LU_SWAP = 4
comptime LU_ROW = 5
comptime LU_TRAIL = 6
comptime LU_UPDATE = 7
comptime LU_PUSH = 8
comptime LU_GATHER = 9
comptime SV_ZERO = 10
comptime SV_PLACE = 11
comptime SV_DOWN_TRI = 12
comptime SV_DOWN_RECT = 13
comptime SV_UP = 14
comptime SV_ORDER = 15
comptime SV_DOWN_BLOCK = 16
comptime SV_DOWN_ROWS = 17
comptime SV_UP_OUT = 18
comptime SV_UP_BLOCK = 19
comptime SV_UP_ROWS = 20
comptime SV_DOWN_RUN = 21
comptime SV_DOWN_ONE = 22
comptime SV_UP_RUN = 23


struct LuArgs(ImplicitlyCopyable, Movable):
    """A launch's integers."""
    var o1: Int      # the first front of the schedule it reads
    var o2: Int      # the one after its last
    var k0: Int      # the step, or the panel's first step
    var k1: Int      # the step after the panel's last (LU_ROW, LU_SWAP: the step is k0, the panel ends at k1)
    var fronts: Int
    var n: Int
    var width: Int   # the right sides of a solve
    var at: Int      # LU_PLACE: the destinations in t; SV_PLACE: the first column; SV_DOWN_RUN, SV_UP_RUN: the runs in x

    def __init__(out self, o1: Int, o2: Int, k0: Int, k1: Int, fronts: Int, n: Int, width: Int, at: Int):
        self.o1 = o1
        self.o2 = o2
        self.k0 = k0
        self.k1 = k1
        self.fronts = fronts
        self.n = n
        self.width = width
        self.at = at


@always_inline
def _find(kind: Int, u: Int, a: LuArgs, t: StIntPtr, mut within: Int) -> Int:
    """The place in the schedule of the front that holds unit u of the launch, and the unit's number in it."""
    var sums = t.unsafe_offset(a.fronts * LU_FRONT).unsafe_offset(kind * (a.fronts + 1))
    var target = Int(sums[unsafe_offset=a.o1]) + u
    var lo = a.o1
    var hi = a.o2
    while hi - lo > 1:
        var middle = (lo + hi) // 2
        if Int(sums[unsafe_offset=middle]) <= target:
            lo = middle
        else:
            hi = middle
    within = target - Int(sums[unsafe_offset=lo])
    return lo


@always_inline
def lu_step(l: D64, u: D64, t: D64) -> D64:
    """t - l u; t itself when l is zero (most of a front's rows are)."""
    return t if dabs(l) == D64_ZERO else trsm_term_d64(l, u, t)


@always_inline
def _ahead(a: D64, a_id: Int, b: D64, b_id: Int) -> Bool:
    """a's magnitude is larger, or the same with the lower number."""
    var x = dabs(a)
    var y = dabs(b)
    return dgt(x, y) or (a_id < b_id and deq(x, y))


@always_inline
def _search(b: StPtr, ids: I32Ptr, nc: Int, k: Int, lo: Int, hi: Int, diagonal: Int, mut best: Int, mut on: Int):
    """Rows lo .. hi - 1 of column k: the place of the pivot by magnitude, and of the diagonal's row (-1: not here)."""
    best = lo
    on = -1
    for i in range(lo, hi):
        if Int(ids[unsafe_offset=i]) == diagonal:
            on = i
        if i > lo and _ahead(b[unsafe_offset=i * nc + k], Int(ids[unsafe_offset=i]), b[unsafe_offset=best * nc + k], Int(ids[unsafe_offset=best])):
            best = i


@always_inline
def lu_own(own: D64, top: D64, threshold: D64) -> Bool:
    """The diagonal's magnitude `own` makes it the pivot: it is not zero and at least `threshold` times the largest."""
    return own != D64_ZERO and dge(own, dmul(threshold, top))


@always_inline
def _choose(b: StPtr, nc: Int, k: Int, best: Int, on: Int, threshold: D64, mut zero: Bool) -> Int:
    """The pivot's row: the diagonal's when `lu_own` says so, else the largest."""
    var top = dabs(b[unsafe_offset=best * nc + k])
    zero = top == D64_ZERO
    if on >= 0 and lu_own(dabs(b[unsafe_offset=on * nc + k]), top, threshold):
        return on
    return best


@always_inline
def _swap(b: StPtr, nc: Int, r: Int, p: Int, j: Int):
    if r != p:
        var held = b[unsafe_offset=r * nc + j]
        b[unsafe_offset=r * nc + j] = b[unsafe_offset=p * nc + j]
        b[unsafe_offset=p * nc + j] = held


@always_inline
def _push(i: Int, f: StIntPtr, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr):
    """Row i >= np of the front f to its place in the parent."""
    var np = Int(f[unsafe_offset=F_PIVOTS])
    var nc = Int(f[unsafe_offset=F_COLS])
    var up = t.unsafe_offset(Int(f[unsafe_offset=F_PARENT]) * LU_FRONT)
    var row = Int(f[unsafe_offset=F_START]) + i - np
    var src = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * nc)
    var dst = v.unsafe_offset(Int(up[unsafe_offset=F_VALUES])).unsafe_offset(row * Int(up[unsafe_offset=F_COLS]))
    var places = x.unsafe_offset(Int(f[unsafe_offset=F_MAP]))
    for j in range(np, nc):
        dst[unsafe_offset=Int(places[unsafe_offset=j - np])] = src[unsafe_offset=j]
    z[unsafe_offset=Int(up[unsafe_offset=F_IDS]) + row] = z[unsafe_offset=Int(f[unsafe_offset=F_IDS]) + i]


@always_inline
def _whole(f: StIntPtr, a: LuArgs, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr, w: StPtr):
    """LU_SMALL. The whole elimination of a front, then its unused rows to the parent."""
    var m = Int(f[unsafe_offset=F_ROWS])
    var np = Int(f[unsafe_offset=F_PIVOTS])
    var nc = Int(f[unsafe_offset=F_COLS])
    var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
    var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
    var first = Int(f[unsafe_offset=F_FIRST])
    for k in range(np):
        var best = 0
        var on = 0
        _search(b, ids, nc, k, k, m, Int(x[unsafe_offset=a.fronts + first + k]), best, on)
        var zero = False
        var p = _choose(b, nc, k, best, on, w[unsafe_offset=W_PIVOT], zero)
        if zero:
            z[unsafe_offset=Z_SINGULAR] = Int32(1)
        z[unsafe_offset=Z_PIVOTS + first + k] = Int32(p)
        var held = ids[unsafe_offset=k]
        ids[unsafe_offset=k] = ids[unsafe_offset=p]
        ids[unsafe_offset=p] = held
        for j in range(nc):
            _swap(b, nc, k, p, j)
        var pivot = b[unsafe_offset=k * nc + k]
        for i in range(k + 1, m):
            var l = b[unsafe_offset=i * nc + k]
            if dabs(l) != D64_ZERO:
                l = trsm_pivot_d64(l, pivot)
                b[unsafe_offset=i * nc + k] = l
                if dabs(l) != D64_ZERO:  # (a quotient can underflow: passed over, as LU_UPDATE does)
                    for j in range(k + 1, nc):
                        b[unsafe_offset=i * nc + j] = trsm_term_d64(l, b[unsafe_offset=k * nc + j], b[unsafe_offset=i * nc + j])
    if Int(f[unsafe_offset=F_PARENT]) >= 0:
        for i in range(np, m):
            _push(i, f, t, x, z, v)


@always_inline
def _down_front(f: StIntPtr, c: Int, width: Int, z: I32Ptr, v: StPtr, y: StPtr):
    """L z = b in every row of the front f, one right side: the pivot rows, then the others (SV_DOWN_TRI and SV_DOWN_RECT in
    one thread, a row's columns ascending)."""
    var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
    var np = Int(f[unsafe_offset=F_PIVOTS])
    var nc = Int(f[unsafe_offset=F_COLS])
    var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
    for i in range(1, Int(f[unsafe_offset=F_ROWS])):
        var at = Int(ids[unsafe_offset=i]) * width + c
        var held = y[unsafe_offset=at]
        for q in range(min(i, np)):
            held = lu_step(b[unsafe_offset=i * nc + q], y[unsafe_offset=Int(ids[unsafe_offset=q]) * width + c], held)
        y[unsafe_offset=at] = held


@always_inline
def _up_front(f: StIntPtr, c: Int, width: Int, x: I32Ptr, z: I32Ptr, v: StPtr, y: StPtr, s: StPtr):
    """U x = z in a front's pivot rows, one right side, from the last; x lies by the columns' order. A row takes its columns
    descending: the later ones (all of ancestor fronts, solved), then the front's own."""
    var np = Int(f[unsafe_offset=F_PIVOTS])
    var nc = Int(f[unsafe_offset=F_COLS])
    var first = Int(f[unsafe_offset=F_FIRST])
    var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
    var list = x.unsafe_offset(Int(f[unsafe_offset=F_LIST]))
    for back in range(np):
        var k = np - 1 - back
        var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(k * nc)
        var held = y[unsafe_offset=Int(ids[unsafe_offset=k]) * width + c]
        for o in range(nc - np):
            var j = nc - 1 - o
            held = lu_step(row[unsafe_offset=j], s[unsafe_offset=Int(list[unsafe_offset=j]) * width + c], held)
        for inner in range(np - 1 - k):
            var j = np - 1 - inner
            held = lu_step(row[unsafe_offset=j], s[unsafe_offset=(first + j) * width + c], held)
        s[unsafe_offset=(first + k) * width + c] = trsm_pivot_d64(held, row[unsafe_offset=k])


@always_inline
def lu_cell[CELL: Int](u: Int, a: LuArgs, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr, w: StPtr, y: StPtr, s: StPtr):
    """Unit u of the launch CELL."""
    comptime if CELL == LU_PLACE:
        # an entry of A to its front
        v[unsafe_offset=Int(t[unsafe_offset=a.at + u])] = w[unsafe_offset=W_VALUES + u]
    elif CELL == LU_SMALL:
        _whole(t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u]) * LU_FRONT), a, t, x, z, v, w)
    elif CELL == LU_SCAN:
        # a chunk of rows of column k0
        var c = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_CHUNKS, u, a, t, c)]) * LU_FRONT)
        var words = z.unsafe_offset(Int(f[unsafe_offset=F_SCAN])).unsafe_offset(2 * c)
        var lo = max(c * LU_CHUNK, a.k0)
        var hi = min((c + 1) * LU_CHUNK, Int(f[unsafe_offset=F_ROWS]))
        var best = -1
        var on = -1
        if lo < hi:
            _search(v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])), z.unsafe_offset(Int(f[unsafe_offset=F_IDS])), Int(f[unsafe_offset=F_COLS]), a.k0, lo, hi,
                    Int(x[unsafe_offset=a.fronts + Int(f[unsafe_offset=F_FIRST]) + a.k0]), best, on)
        words[unsafe_offset=0] = Int32(best)
        words[unsafe_offset=1] = Int32(on)
    elif CELL == LU_PIVOT:
        # the chunks' answers, one front
        var f = t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u]) * LU_FRONT)
        var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
        var nc = Int(f[unsafe_offset=F_COLS])
        var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
        var words = z.unsafe_offset(Int(f[unsafe_offset=F_SCAN]))
        var best = -1
        var on = -1
        for c in range(a.k0 // LU_CHUNK, (Int(f[unsafe_offset=F_ROWS]) + LU_CHUNK - 1) // LU_CHUNK):
            var other = Int(words[unsafe_offset=2 * c])
            if other >= 0 and (best < 0 or _ahead(b[unsafe_offset=other * nc + a.k0], Int(ids[unsafe_offset=other]), b[unsafe_offset=best * nc + a.k0],
                                                  Int(ids[unsafe_offset=best]))):
                best = other
            on = max(on, Int(words[unsafe_offset=2 * c + 1]))
        var zero = False
        var p = _choose(b, nc, a.k0, best, on, w[unsafe_offset=W_PIVOT], zero)
        if zero:
            z[unsafe_offset=Z_SINGULAR] = Int32(1)
        z[unsafe_offset=Z_PIVOTS + Int(f[unsafe_offset=F_FIRST]) + a.k0] = Int32(p)
        var held = ids[unsafe_offset=a.k0]
        ids[unsafe_offset=a.k0] = ids[unsafe_offset=p]
        ids[unsafe_offset=p] = held
    elif CELL == LU_SWAP:
        # one column of the panel k .. k1 - 1 at step k (the panel's width is a.width)
        var f = t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u // a.width]) * LU_FRONT)
        var j = a.k1 - a.width + u % a.width
        if j < Int(f[unsafe_offset=F_PIVOTS]):
            _swap(v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])), Int(f[unsafe_offset=F_COLS]), a.k0, Int(z[unsafe_offset=Z_PIVOTS + Int(f[unsafe_offset=F_FIRST]) + a.k0]), j)
    elif CELL == LU_ROW:
        # the multiplier of a row at step k0, and its steps inside the panel
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT)
        if i > a.k0:
            var nc = Int(f[unsafe_offset=F_COLS])
            var top = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(a.k0 * nc)
            var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * nc)
            var l = row[unsafe_offset=a.k0]
            if dabs(l) != D64_ZERO:
                l = trsm_pivot_d64(l, top[unsafe_offset=a.k0])
                row[unsafe_offset=a.k0] = l
                if dabs(l) != D64_ZERO:
                    for j in range(a.k0 + 1, min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))):
                        row[unsafe_offset=j] = trsm_term_d64(l, top[unsafe_offset=j], row[unsafe_offset=j])
    elif CELL == LU_TRAIL:
        # a column outside the panel: the panel's exchanges, and right of it the rows of U
        var j = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_COLS, u, a, t, j)]) * LU_FRONT)
        var end = min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))
        if j < a.k0 or j >= end:
            var nc = Int(f[unsafe_offset=F_COLS])
            var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
            var pivots = z.unsafe_offset(Z_PIVOTS).unsafe_offset(Int(f[unsafe_offset=F_FIRST]))
            for k in range(a.k0, end):
                _swap(b, nc, k, Int(pivots[unsafe_offset=k]), j)
            if j >= end:
                for k in range(a.k0, end):
                    var held = b[unsafe_offset=k * nc + j]
                    for q in range(a.k0, k):
                        held = lu_step(b[unsafe_offset=k * nc + q], b[unsafe_offset=q * nc + j], held)
                    b[unsafe_offset=k * nc + j] = held
    elif CELL == LU_UPDATE:
        # LU_TILE columns of a row below the panel
        var c = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_TILES, u, a, t, c)]) * LU_FRONT)
        var nc = Int(f[unsafe_offset=F_COLS])
        var tiles = (nc + LU_TILE - 1) // LU_TILE
        var i = c // tiles
        c -= i * tiles
        var end = min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))
        var lo = max(c * LU_TILE, end)
        var hi = min((c + 1) * LU_TILE, nc)
        if i >= end and lo < hi:
            var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
            var row = b.unsafe_offset(i * nc)
            for k in range(a.k0, end):
                var l = row[unsafe_offset=k]
                if dabs(l) != D64_ZERO:
                    for j in range(lo, hi):
                        row[unsafe_offset=j] = trsm_term_d64(l, b[unsafe_offset=k * nc + j], row[unsafe_offset=j])
    elif CELL == LU_PUSH:
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT)
        if i >= Int(f[unsafe_offset=F_PIVOTS]) and Int(f[unsafe_offset=F_PARENT]) >= 0:
            _push(i, f, t, x, z, v)
    elif CELL == LU_GATHER:
        # a row of the factors: all of it, or its multipliers
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT)
        var np = Int(f[unsafe_offset=F_PIVOTS])
        var nc = Int(f[unsafe_offset=F_COLS])
        var src = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * nc)
        var dst = s.unsafe_offset(Int(f[unsafe_offset=F_FACTOR])).unsafe_offset(i * nc if i < np else np * nc + (i - np) * np)
        for j in range(nc if i < np else np):
            dst[unsafe_offset=j] = src[unsafe_offset=j]
    elif CELL == SV_ZERO:
        y[unsafe_offset=u] = D64_ZERO
    elif CELL == SV_PLACE:
        # a column of a sparse right side, its transpose's row: z its offsets, x its rows, w its values
        for e in range(Int(z[unsafe_offset=a.at + u]), Int(z[unsafe_offset=a.at + u + 1])):
            y[unsafe_offset=Int(x[unsafe_offset=e]) * a.width + u] = w[unsafe_offset=e]
    elif CELL == SV_DOWN_TRI:
        # L z = b in a front's pivot rows, one right side; b and z lie by the rows of A
        var c = u % a.width
        var f = t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u // a.width]) * LU_FRONT)
        var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
        var nc = Int(f[unsafe_offset=F_COLS])
        var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
        for k in range(1, Int(f[unsafe_offset=F_PIVOTS])):
            var at = Int(ids[unsafe_offset=k]) * a.width + c
            var held = y[unsafe_offset=at]
            for q in range(k):
                held = lu_step(b[unsafe_offset=k * nc + q], y[unsafe_offset=Int(ids[unsafe_offset=q]) * a.width + c], held)
            y[unsafe_offset=at] = held
    elif CELL == SV_DOWN_RECT:
        # its other rows
        var c = u % a.width
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u // a.width, a, t, i)]) * LU_FRONT)
        var np = Int(f[unsafe_offset=F_PIVOTS])
        if i >= np:
            var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * Int(f[unsafe_offset=F_COLS]))
            var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
            var at = Int(ids[unsafe_offset=i]) * a.width + c
            var held = y[unsafe_offset=at]
            for q in range(np):
                held = lu_step(row[unsafe_offset=q], y[unsafe_offset=Int(ids[unsafe_offset=q]) * a.width + c], held)
            y[unsafe_offset=at] = held
    elif CELL == SV_DOWN_BLOCK:
        # a large front's pivot rows k0 + 1 .. of the block k0 .. k1 - 1, one right side: the block's own columns
        var c = u % a.width
        var f = t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u // a.width]) * LU_FRONT)
        var end = min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))
        var b = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES]))
        var nc = Int(f[unsafe_offset=F_COLS])
        var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
        for k in range(a.k0 + 1, end):
            var at = Int(ids[unsafe_offset=k]) * a.width + c
            var held = y[unsafe_offset=at]
            for q in range(a.k0, k):
                held = lu_step(b[unsafe_offset=k * nc + q], y[unsafe_offset=Int(ids[unsafe_offset=q]) * a.width + c], held)
            y[unsafe_offset=at] = held
    elif CELL == SV_DOWN_ROWS:
        # a row below the block, a pivot's or not: the block's columns, ascending
        var c = u % a.width
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u // a.width, a, t, i)]) * LU_FRONT)
        var end = min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))
        if i >= end and a.k0 < end:
            var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * Int(f[unsafe_offset=F_COLS]))
            var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
            var at = Int(ids[unsafe_offset=i]) * a.width + c
            var held = y[unsafe_offset=at]
            for q in range(a.k0, end):
                held = lu_step(row[unsafe_offset=q], y[unsafe_offset=Int(ids[unsafe_offset=q]) * a.width + c], held)
            y[unsafe_offset=at] = held
    elif CELL == SV_UP:
        # a small front, one right side
        _up_front(t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u // a.width]) * LU_FRONT), u % a.width, a.width, x, z, v, y, s)
    elif CELL == SV_UP_RUN:
        # a run of fronts, the parents first: the subtree of its last one
        var run = x.unsafe_offset(a.at + 2 * (u // a.width))
        var most = Int(run[unsafe_offset=1])
        for back in range(most - Int(run[unsafe_offset=0]) + 1):
            _up_front(t.unsafe_offset((most - back) * LU_FRONT), u % a.width, a.width, x, z, v, y, s)
    elif CELL == SV_DOWN_ONE:
        # a front of few words, one right side
        _down_front(t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u // a.width]) * LU_FRONT), u % a.width, a.width, z, v, y)
    elif CELL == SV_DOWN_RUN:
        # a run of fronts, the children first
        var run = x.unsafe_offset(a.at + 2 * (u // a.width))
        for g in range(Int(run[unsafe_offset=0]), Int(run[unsafe_offset=1]) + 1):
            _down_front(t.unsafe_offset(g * LU_FRONT), u % a.width, a.width, z, v, y)
    elif CELL == SV_UP_OUT:
        # a pivot row of a large front: the later columns, descending; what is left stays in y
        var c = u % a.width
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u // a.width, a, t, i)]) * LU_FRONT)
        var np = Int(f[unsafe_offset=F_PIVOTS])
        var nc = Int(f[unsafe_offset=F_COLS])
        if i < np:
            var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * nc)
            var list = x.unsafe_offset(Int(f[unsafe_offset=F_LIST]))
            var at = Int(z[unsafe_offset=Int(f[unsafe_offset=F_IDS]) + i]) * a.width + c
            var held = y[unsafe_offset=at]
            for o in range(nc - np):
                var j = nc - 1 - o
                held = lu_step(row[unsafe_offset=j], s[unsafe_offset=Int(list[unsafe_offset=j]) * a.width + c], held)
            y[unsafe_offset=at] = held
    elif CELL == SV_UP_BLOCK:
        # a large front's pivot rows of the block k0 .. k1 - 1 from its last, one right side: the block's own columns
        var c = u % a.width
        var f = t.unsafe_offset(Int(x[unsafe_offset=a.o1 + u // a.width]) * LU_FRONT)
        var end = min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))
        var nc = Int(f[unsafe_offset=F_COLS])
        var first = Int(f[unsafe_offset=F_FIRST])
        var ids = z.unsafe_offset(Int(f[unsafe_offset=F_IDS]))
        for back in range(end - a.k0):
            var k = end - 1 - back
            var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(k * nc)
            var held = y[unsafe_offset=Int(ids[unsafe_offset=k]) * a.width + c]
            for inner in range(end - 1 - k):
                var j = end - 1 - inner
                held = lu_step(row[unsafe_offset=j], s[unsafe_offset=(first + j) * a.width + c], held)
            s[unsafe_offset=(first + k) * a.width + c] = trsm_pivot_d64(held, row[unsafe_offset=k])
    elif CELL == SV_UP_ROWS:
        # a pivot row above the block: the block's columns, descending
        var c = u % a.width
        var i = 0
        var f = t.unsafe_offset(Int(x[unsafe_offset=_find(SUM_ROWS, u // a.width, a, t, i)]) * LU_FRONT)
        var end = min(a.k1, Int(f[unsafe_offset=F_PIVOTS]))
        if i < a.k0 and a.k0 < end:
            var row = v.unsafe_offset(Int(f[unsafe_offset=F_VALUES])).unsafe_offset(i * Int(f[unsafe_offset=F_COLS]))
            var first = Int(f[unsafe_offset=F_FIRST])
            var at = Int(z[unsafe_offset=Int(f[unsafe_offset=F_IDS]) + i]) * a.width + c
            var held = y[unsafe_offset=at]
            for back in range(end - a.k0):
                var j = end - 1 - back
                held = lu_step(row[unsafe_offset=j], s[unsafe_offset=(first + j) * a.width + c], held)
            y[unsafe_offset=at] = held
    elif CELL == SV_ORDER:
        # the solution by the columns of A
        var k = u // a.width
        y[unsafe_offset=Int(x[unsafe_offset=a.fronts + k]) * a.width + u % a.width] = s[unsafe_offset=u]
