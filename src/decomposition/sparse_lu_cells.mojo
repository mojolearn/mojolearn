# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF A SPARSE LU WITH THRESHOLD PARTIAL PIVOTING AND OF THE SOLVES ON ITS FACTORS (lane w786, 2026-12-23):
Pr A Pc = L U for sparse.linalg's spsolve, splu, spilu, factorized and inv. One function per launch's unit, called by the
host's tasks and by the kernel alike (decomposition/sparse_lu_run.mojo), so every column makes the same words. A float64 is
its word and every operation core/d64_words.mojo's; a step of an elimination or a substitution is
cholesky/trsm_cell.mojo's `trsm_term_d64`, t - l u in one rounding, and is passed over when l is zero.

THE FRONTS (decomposition/sparse_lu_plan.mojo lays them out). A front is a dense matrix, row by row: its columns are its
pivot columns, then the later columns any of its rows can hold; its rows are the rows of A whose first column is one of
its pivots, after the rows its children did not use. So every row that can hold a number in a pivot column is in the
front, and the pivot is chosen among all of them, as in SuperLU: the largest magnitude, unless the diagonal entry's is at
least diag_pivot_thresh times it. A tie of magnitudes goes to the lower row of A. The rows a front did not use, with what
is left of them, are copied into its parent; nothing is ever added, so the order of the copies is no matter.

THE ORDER OF THE ARITHMETIC. Entry (i, j) of a front takes its steps for k = 0, 1, .. in that order, whatever the block of
columns eliminated together and whether one thread takes the whole front (LU_SMALL) or a launch splits it: a small and a
large front, any panel size and every column make the same words.

DROPPING (DROP, spilu; Saad's ILUT with SuperLU's rules): 0 none; 1 'basic': a multiplier below drop_tol is zero, and an
entry of U below drop_tol times the largest entry of its column of A; 2 also 'column': of what is left, a column of L and a
row of U keep their largest entries, as many as the column's quota. A pivot is never dropped.

THE WORDS a cell reads: t the table (int64), x the lists (int32), z the state (int32), v the fronts, w the thresholds and
A's values, y and s the right sides and the solution. No launch, no allocation and no state in this file."""
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import D64, D64_ZERO, dabs, deq, dge, dgt, dlt, dmul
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
comptime F_MARKS = 11   # in z: a word a row or column, for the quotas
comptime F_FACTOR = 12  # its first word among the gathered factors
comptime LU_FRONT = 13

# ---- after the fronts: running sums over the schedule, fronts + 1 words a kind
comptime SUM_ROWS = 0
comptime SUM_COLS = 1
comptime SUM_CHUNKS = 2
comptime SUM_TILES = 3
comptime SUM_PIVOTS = 4
comptime LU_SUMS = 5

# ---- z: whether a pivot was zero, then the row of the front each pivot came from, a column each
comptime Z_SINGULAR = 0
comptime Z_PIVOTS = 1
# ---- w
comptime W_PIVOT = 0    # diag_pivot_thresh
comptime W_DROP = 1     # drop_tol
comptime W_COLUMNS = 2  # the least entry of U kept, a column each; then A's values

#: rows of a chunk of the pivot search; columns of a tile of the update
comptime LU_CHUNK = 64
comptime LU_TILE = 16
#: a front of at most this many words is one unit's work: its whole elimination is then about what a launch costs
comptime LU_SMALL_WORDS = 4096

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
comptime LU_RANK_L = 10
comptime LU_CUT_L = 11
comptime LU_RANK_U = 12
comptime LU_CUT_U = 13
comptime SV_ZERO = 14
comptime SV_PLACE = 15
comptime SV_DOWN_TRI = 16
comptime SV_DOWN_RECT = 17
comptime SV_UP_RECT = 18
comptime SV_UP_TRI = 19
comptime SV_ORDER = 20


struct LuArgs(ImplicitlyCopyable, Movable):
    """A launch's integers."""
    var o1: Int      # the first front of the schedule it reads
    var o2: Int      # the one after its last
    var k0: Int      # the step, or the panel's first step
    var k1: Int      # the step after the panel's last (LU_ROW, LU_SWAP: the step is k0, the panel ends at k1)
    var fronts: Int
    var n: Int
    var width: Int   # the right sides of a solve
    var at: Int      # LU_PLACE: the destinations in t; the ranks: the quotas in x; SV_PLACE: the first column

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
    var sums = t + a.fronts * LU_FRONT + kind * (a.fronts + 1)
    var target = Int(sums[a.o1]) + u
    var lo = a.o1
    var hi = a.o2
    while hi - lo > 1:
        var middle = (lo + hi) // 2
        if Int(sums[middle]) <= target:
            lo = middle
        else:
            hi = middle
    within = target - Int(sums[lo])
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
def _kept(x: D64, least: D64) -> D64:
    return D64_ZERO if dlt(dabs(x), least) else x


@always_inline
def _search(b: StPtr, ids: I32Ptr, nc: Int, k: Int, lo: Int, hi: Int, diagonal: Int, mut best: Int, mut on: Int):
    """Rows lo .. hi - 1 of column k: the place of the pivot by magnitude, and of the diagonal's row (-1: not here)."""
    best = lo
    on = -1
    for i in range(lo, hi):
        if Int(ids[i]) == diagonal:
            on = i
        if i > lo and _ahead(b[i * nc + k], Int(ids[i]), b[best * nc + k], Int(ids[best])):
            best = i


@always_inline
def _choose(b: StPtr, nc: Int, k: Int, best: Int, on: Int, threshold: D64, mut zero: Bool) -> Int:
    """The pivot's row: the diagonal's when it is not zero and at least `threshold` times the largest."""
    var top = dabs(b[best * nc + k])
    zero = top == D64_ZERO
    if on >= 0:
        var own = dabs(b[on * nc + k])
        if own != D64_ZERO and dge(own, dmul(threshold, top)):
            return on
    return best


@always_inline
def _swap(b: StPtr, nc: Int, r: Int, p: Int, j: Int):
    if r != p:
        var held = b[r * nc + j]
        b[r * nc + j] = b[p * nc + j]
        b[p * nc + j] = held


@always_inline
def _dropped_rank_l(b: StPtr, ids: I32Ptr, m: Int, nc: Int, k: Int, i: Int, quota: Int) -> Bool:
    """Whether `quota` multipliers of column k are ahead of row i's (it stops at the quota, so a small one ends soon)."""
    var own = b[i * nc + k]
    if dabs(own) == D64_ZERO:
        return False
    var ahead = 0
    for e in range(k + 1, m):
        if ahead >= quota:
            break
        if e != i and _ahead(b[e * nc + k], Int(ids[e]), own, Int(ids[i])):
            ahead += 1
    return ahead >= quota


@always_inline
def _dropped_rank_u(b: StPtr, nc: Int, k: Int, j: Int, quota: Int) -> Bool:
    """The same for column j of the pivot's row k."""
    var own = b[k * nc + j]
    if dabs(own) == D64_ZERO:
        return False
    var ahead = 0
    for e in range(k + 1, nc):
        if ahead >= quota:
            break
        if e != j and _ahead(b[k * nc + e], e, own, j):
            ahead += 1
    return ahead >= quota


@always_inline
def _push(i: Int, f: StIntPtr, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr):
    """Row i >= np of the front f to its place in the parent."""
    var np = Int(f[F_PIVOTS])
    var nc = Int(f[F_COLS])
    var up = t + Int(f[F_PARENT]) * LU_FRONT
    var row = Int(f[F_START]) + i - np
    var src = v + Int(f[F_VALUES]) + i * nc
    var dst = v + Int(up[F_VALUES]) + row * Int(up[F_COLS])
    var places = x + Int(f[F_MAP])
    for j in range(np, nc):
        dst[Int(places[j - np])] = src[j]
    z[Int(up[F_IDS]) + row] = z[Int(f[F_IDS]) + i]


@always_inline
def _whole[DROP: Int](f: StIntPtr, a: LuArgs, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr, w: StPtr):
    """LU_SMALL. The whole elimination of a front, then its unused rows to the parent."""
    var m = Int(f[F_ROWS])
    var np = Int(f[F_PIVOTS])
    var nc = Int(f[F_COLS])
    var b = v + Int(f[F_VALUES])
    var ids = z + Int(f[F_IDS])
    var list = x + Int(f[F_LIST])
    var first = Int(f[F_FIRST])
    var marks = z + Int(f[F_MARKS])
    for k in range(np):
        var best = 0
        var on = 0
        _search(b, ids, nc, k, k, m, Int(x[a.fronts + first + k]), best, on)
        var zero = False
        var p = _choose(b, nc, k, best, on, w[W_PIVOT], zero)
        if zero:
            z[Z_SINGULAR] = Int32(1)
        z[Z_PIVOTS + first + k] = Int32(p)
        var held = ids[k]
        ids[k] = ids[p]
        ids[p] = held
        for j in range(nc):
            _swap(b, nc, k, p, j)
            comptime if DROP > 0:
                if j > k:
                    b[k * nc + j] = _kept(b[k * nc + j], w[W_COLUMNS + Int(list[j])])
        var pivot = b[k * nc + k]
        for i in range(k + 1, m):
            var l = b[i * nc + k]
            if dabs(l) != D64_ZERO:
                l = trsm_pivot_d64(l, pivot)
                comptime if DROP > 0:
                    l = _kept(l, w[W_DROP])
                b[i * nc + k] = l
        comptime if DROP == 2:
            var quota = x + a.at + 2 * (first + k)
            for i in range(k + 1, m):
                marks[i] = Int32(1 if _dropped_rank_l(b, ids, m, nc, k, i, Int(quota[0])) else 0)
            for i in range(k + 1, m):
                if marks[i] != Int32(0):
                    b[i * nc + k] = D64_ZERO
            for j in range(k + 1, nc):
                marks[j] = Int32(1 if _dropped_rank_u(b, nc, k, j, Int(quota[1])) else 0)
            for j in range(k + 1, nc):
                if marks[j] != Int32(0):
                    b[k * nc + j] = D64_ZERO
        for i in range(k + 1, m):
            var l = b[i * nc + k]
            if dabs(l) != D64_ZERO:
                for j in range(k + 1, nc):
                    b[i * nc + j] = trsm_term_d64(l, b[k * nc + j], b[i * nc + j])
    if Int(f[F_PARENT]) >= 0:
        for i in range(np, m):
            _push(i, f, t, x, z, v)


@always_inline
def lu_cell[CELL: Int, DROP: Int](u: Int, a: LuArgs, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr, w: StPtr, y: StPtr,
                                  s: StPtr):
    """Unit u of the launch CELL."""
    comptime if CELL == LU_PLACE:
        # an entry of A to its front
        v[Int(t[a.at + u])] = w[W_COLUMNS + a.n + u]
    elif CELL == LU_SMALL:
        _whole[DROP](t + Int(x[a.o1 + u]) * LU_FRONT, a, t, x, z, v, w)
    elif CELL == LU_SCAN:
        # a chunk of rows of column k0
        var c = 0
        var f = t + Int(x[_find(SUM_CHUNKS, u, a, t, c)]) * LU_FRONT
        var words = z + Int(f[F_SCAN]) + 2 * c
        var lo = max(c * LU_CHUNK, a.k0)
        var hi = min((c + 1) * LU_CHUNK, Int(f[F_ROWS]))
        var best = -1
        var on = -1
        if lo < hi:
            _search(v + Int(f[F_VALUES]), z + Int(f[F_IDS]), Int(f[F_COLS]), a.k0, lo, hi,
                    Int(x[a.fronts + Int(f[F_FIRST]) + a.k0]), best, on)
        words[0] = Int32(best)
        words[1] = Int32(on)
    elif CELL == LU_PIVOT:
        # the chunks' answers, one front
        var f = t + Int(x[a.o1 + u]) * LU_FRONT
        var b = v + Int(f[F_VALUES])
        var nc = Int(f[F_COLS])
        var ids = z + Int(f[F_IDS])
        var words = z + Int(f[F_SCAN])
        var best = -1
        var on = -1
        for c in range(a.k0 // LU_CHUNK, (Int(f[F_ROWS]) + LU_CHUNK - 1) // LU_CHUNK):
            var other = Int(words[2 * c])
            if other >= 0 and (best < 0 or _ahead(b[other * nc + a.k0], Int(ids[other]), b[best * nc + a.k0],
                                                  Int(ids[best]))):
                best = other
            on = max(on, Int(words[2 * c + 1]))
        var zero = False
        var p = _choose(b, nc, a.k0, best, on, w[W_PIVOT], zero)
        if zero:
            z[Z_SINGULAR] = Int32(1)
        z[Z_PIVOTS + Int(f[F_FIRST]) + a.k0] = Int32(p)
        var held = ids[a.k0]
        ids[a.k0] = ids[p]
        ids[p] = held
    elif CELL == LU_SWAP:
        # one column of the panel k .. k1 - 1 at step k (the panel's width is a.width)
        var f = t + Int(x[a.o1 + u // a.width]) * LU_FRONT
        var j = a.k1 - a.width + u % a.width
        if j < Int(f[F_PIVOTS]):
            var b = v + Int(f[F_VALUES])
            var nc = Int(f[F_COLS])
            _swap(b, nc, a.k0, Int(z[Z_PIVOTS + Int(f[F_FIRST]) + a.k0]), j)
            comptime if DROP > 0:
                if j > a.k0:
                    b[a.k0 * nc + j] = _kept(b[a.k0 * nc + j], w[W_COLUMNS + Int(f[F_FIRST]) + j])
    elif CELL == LU_ROW:
        # the multiplier of a row at step k0, and its steps inside the panel
        var i = 0
        var f = t + Int(x[_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT
        if i > a.k0:
            var nc = Int(f[F_COLS])
            var top = v + Int(f[F_VALUES]) + a.k0 * nc
            var row = v + Int(f[F_VALUES]) + i * nc
            var l = row[a.k0]
            if dabs(l) != D64_ZERO:
                l = trsm_pivot_d64(l, top[a.k0])
                comptime if DROP > 0:
                    l = _kept(l, w[W_DROP])
                row[a.k0] = l
                if dabs(l) != D64_ZERO:
                    for j in range(a.k0 + 1, min(a.k1, Int(f[F_PIVOTS]))):
                        row[j] = trsm_term_d64(l, top[j], row[j])
    elif CELL == LU_TRAIL:
        # a column outside the panel: the panel's exchanges, and right of it the rows of U
        var j = 0
        var f = t + Int(x[_find(SUM_COLS, u, a, t, j)]) * LU_FRONT
        var end = min(a.k1, Int(f[F_PIVOTS]))
        if j < a.k0 or j >= end:
            var nc = Int(f[F_COLS])
            var b = v + Int(f[F_VALUES])
            var pivots = z + Z_PIVOTS + Int(f[F_FIRST])
            for k in range(a.k0, end):
                _swap(b, nc, k, Int(pivots[k]), j)
            if j >= end:
                var column = Int(x[Int(f[F_LIST]) + j])
                for k in range(a.k0, end):
                    var held = b[k * nc + j]
                    for q in range(a.k0, k):
                        held = lu_step(b[k * nc + q], b[q * nc + j], held)
                    comptime if DROP > 0:
                        held = _kept(held, w[W_COLUMNS + column])
                    b[k * nc + j] = held
    elif CELL == LU_UPDATE:
        # LU_TILE columns of a row below the panel
        var c = 0
        var f = t + Int(x[_find(SUM_TILES, u, a, t, c)]) * LU_FRONT
        var nc = Int(f[F_COLS])
        var tiles = (nc + LU_TILE - 1) // LU_TILE
        var i = c // tiles
        c -= i * tiles
        var end = min(a.k1, Int(f[F_PIVOTS]))
        var lo = max(c * LU_TILE, end)
        var hi = min((c + 1) * LU_TILE, nc)
        if i >= end and lo < hi:
            var b = v + Int(f[F_VALUES])
            var row = b + i * nc
            for k in range(a.k0, end):
                var l = row[k]
                if dabs(l) != D64_ZERO:
                    for j in range(lo, hi):
                        row[j] = trsm_term_d64(l, b[k * nc + j], row[j])
    elif CELL == LU_PUSH:
        var i = 0
        var f = t + Int(x[_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT
        if i >= Int(f[F_PIVOTS]) and Int(f[F_PARENT]) >= 0:
            _push(i, f, t, x, z, v)
    elif CELL == LU_GATHER:
        # a row of the factors: all of it, or its multipliers
        var i = 0
        var f = t + Int(x[_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT
        var np = Int(f[F_PIVOTS])
        var nc = Int(f[F_COLS])
        var src = v + Int(f[F_VALUES]) + i * nc
        var dst = s + Int(f[F_FACTOR]) + (i * nc if i < np else np * nc + (i - np) * np)
        for j in range(nc if i < np else np):
            dst[j] = src[j]
    elif CELL == LU_RANK_L or CELL == LU_CUT_L:
        var i = 0
        var f = t + Int(x[_find(SUM_ROWS, u, a, t, i)]) * LU_FRONT
        if i > a.k0:
            var b = v + Int(f[F_VALUES])
            var nc = Int(f[F_COLS])
            var mark = Int(f[F_MARKS]) + i
            comptime if CELL == LU_RANK_L:
                var quota = Int(x[a.at + 2 * (Int(f[F_FIRST]) + a.k0)])
                z[mark] = Int32(1 if _dropped_rank_l(b, z + Int(f[F_IDS]), Int(f[F_ROWS]), nc, a.k0, i, quota) else 0)
            else:
                if z[mark] != Int32(0):
                    b[i * nc + a.k0] = D64_ZERO
    elif CELL == LU_RANK_U or CELL == LU_CUT_U:
        var j = 0
        var f = t + Int(x[_find(SUM_COLS, u, a, t, j)]) * LU_FRONT
        if j > a.k0:
            var b = v + Int(f[F_VALUES])
            var nc = Int(f[F_COLS])
            var mark = Int(f[F_MARKS]) + j
            comptime if CELL == LU_RANK_U:
                var quota = Int(x[a.at + 2 * (Int(f[F_FIRST]) + a.k0) + 1])
                z[mark] = Int32(1 if _dropped_rank_u(b, nc, a.k0, j, quota) else 0)
            else:
                if z[mark] != Int32(0):
                    b[a.k0 * nc + j] = D64_ZERO
    elif CELL == SV_ZERO:
        y[u] = D64_ZERO
    elif CELL == SV_PLACE:
        # a column of a sparse right side, its transpose's row: z its offsets, x its rows, w its values
        for e in range(Int(z[a.at + u]), Int(z[a.at + u + 1])):
            y[Int(x[e]) * a.width + u] = w[e]
    elif CELL == SV_DOWN_TRI:
        # L z = b in a front's pivot rows, one right side; b and z lie by the rows of A
        var c = u % a.width
        var f = t + Int(x[a.o1 + u // a.width]) * LU_FRONT
        var b = v + Int(f[F_VALUES])
        var nc = Int(f[F_COLS])
        var ids = z + Int(f[F_IDS])
        for k in range(1, Int(f[F_PIVOTS])):
            var at = Int(ids[k]) * a.width + c
            var held = y[at]
            for q in range(k):
                held = lu_step(b[k * nc + q], y[Int(ids[q]) * a.width + c], held)
            y[at] = held
    elif CELL == SV_DOWN_RECT:
        # its other rows
        var c = u % a.width
        var i = 0
        var f = t + Int(x[_find(SUM_ROWS, u // a.width, a, t, i)]) * LU_FRONT
        var np = Int(f[F_PIVOTS])
        if i >= np:
            var row = v + Int(f[F_VALUES]) + i * Int(f[F_COLS])
            var ids = z + Int(f[F_IDS])
            var at = Int(ids[i]) * a.width + c
            var held = y[at]
            for q in range(np):
                held = lu_step(row[q], y[Int(ids[q]) * a.width + c], held)
            y[at] = held
    elif CELL == SV_UP_RECT:
        # U x = z: what the later columns take from a pivot row; x lies by the columns' order
        var c = u % a.width
        var k = 0
        var f = t + Int(x[_find(SUM_PIVOTS, u // a.width, a, t, k)]) * LU_FRONT
        var row = v + Int(f[F_VALUES]) + k * Int(f[F_COLS])
        var list = x + Int(f[F_LIST])
        var at = Int(z[Int(f[F_IDS]) + k]) * a.width + c
        var held = y[at]
        for j in range(Int(f[F_PIVOTS]), Int(f[F_COLS])):
            held = lu_step(row[j], s[Int(list[j]) * a.width + c], held)
        y[at] = held
    elif CELL == SV_UP_TRI:
        var c = u % a.width
        var f = t + Int(x[a.o1 + u // a.width]) * LU_FRONT
        var np = Int(f[F_PIVOTS])
        var nc = Int(f[F_COLS])
        var first = Int(f[F_FIRST])
        var ids = z + Int(f[F_IDS])
        for back in range(np):
            var k = np - 1 - back
            var row = v + Int(f[F_VALUES]) + k * nc
            var held = y[Int(ids[k]) * a.width + c]
            for j in range(k + 1, np):
                held = lu_step(row[j], s[(first + j) * a.width + c], held)
            s[(first + k) * a.width + c] = trsm_pivot_d64(held, row[k])
    elif CELL == SV_ORDER:
        # the solution by the columns of A
        var k = u // a.width
        y[Int(x[a.fronts + k]) * a.width + u % a.width] = s[u]
