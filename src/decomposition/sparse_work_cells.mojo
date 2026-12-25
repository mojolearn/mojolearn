# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF sparse.linalg's TRIANGULAR SOLVES, NORMS, 1-NORM ESTIMATE AND EXPONENTIAL ACTION (lane w786,
2026-12-23): one function per launch's unit over a CSR matrix with float64 words (decomposition/sparse_matrix64.mojo),
called by the host's tasks and by the kernel alike (decomposition/sparse_work_run.mojo), so every column makes the same
words. A block of vectors is n rows of `width` words.

  TR_   a substitution by level scheduling: a row is solved when the rows it reads are. A lower row takes its entries
        ascending and an upper row descending, each step cholesky/trsm_cell.mojo's; a wide level is one unit a row and right side, a run of
        narrow levels one unit a right side, which walks their rows in order; TR_LEVEL and TR_OPENING find the levels on a
        GPU (lane w842)
  PT_   the rows of a block put or taken through a permutation
  SM_   the product 2nd = c (A - m I) 1st of a block and the sums of a Taylor series
  LN_   one number a row of the matrix: a sum of magnitudes, of squares or of powers, the largest, the least, a count
  FD_   the fold of a list by runs of WK_RUN neighbours, applied to its own answers until one is left
  OE_   the steps of Higham and Tisseur's block 1-norm estimator (their algorithm 2.4)
  LZ_   the steps of a Lanczos iteration on a basis stored as the columns of a block (sparse_spectral_run.mojo)

Every sum is folded in ascending order from +0. No launch, no allocation and no state in this file."""
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import (
    D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from decomposition.structured_cells import StPtr
from x_decomp.cells import I32Ptr
from x_decomp.lanczos_step import lz_break_word

#: neighbours folded by one unit
comptime WK_RUN = 256

comptime TR_ROW = 0
comptime TR_CHAIN = 1
comptime PT_PUT = 2
comptime PT_TAKE = 3
comptime SM_MUL = 4
comptime SM_ADD = 5
comptime SM_STEP = 6
comptime SM_ROW = 7
comptime LN_SUM = 8
comptime LN_SQUARES = 9
comptime LN_MOST = 10
comptime LN_LEAST = 11
comptime LN_COUNT = 12
comptime LN_POWERS = 13
comptime LN_ROOT = 14
comptime LN_POWER_ROOT = 15
comptime FD_SUM = 16
comptime FD_MOST = 17
comptime FD_LEAST = 18
comptime WK_COPY = 19
comptime OE_START = 20
comptime OE_DRAW = 21
comptime OE_SIGN = 22
comptime OE_AGREE = 23
comptime OE_AGREED = 24
comptime OE_PART = 25
comptime OE_COLUMN = 26
comptime OE_WIDEST = 27
comptime OE_BEST = 28
comptime OE_BEST_OF = 29
comptime OE_UNIT = 30
comptime OE_TAKE = 31
comptime LN_DIAGONAL = 32
comptime LN_SHIFTED = 33
comptime SM_SIZES = 34
comptime LN_BELOW = 35
comptime LN_ABOVE = 36
comptime LZ_PART = 37
comptime LZ_LESS = 38
comptime LZ_PUT = 39
comptime LZ_START = 40
comptime LZ_MUL = 41
comptime LZ_LIFT = 42
comptime LZ_LOWER = 43
comptime TR_LEVEL = 44
comptime TR_OPENING = 45

#: the rows one unit of TR_LEVEL numbers in a round, at most: a launch stays short of a display GPU's time limit
comptime TR_FOLLOW = 4096


struct WkArgs(ImplicitlyCopyable, Movable):
    """A launch's integers; each cell names those it reads."""
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var width: Int

    def __init__(out self, i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, width: Int = 1):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.i3 = i3
        self.width = width


@always_inline
def _solve_row(r: Int, c: Int, width: Int, lower: Bool, unit: Bool, ptr: I32Ptr, idx: I32Ptr, val: StPtr, y: StPtr):
    """y's word (r, c) becomes the solution's. A unit triangle's stored diagonal is not read. A lower row takes its
    entries ascending and an upper row descending, each from the side its substitution comes from: the one order a row
    in which a dense block of the triangle can be solved a row a thread (decomposition/sparse_lu_cells.mojo ONE ORDER A
    ROW), so the fronts of a sparse LU and its factors as triangles give the same words. The direction is found before
    the loop: a step of the place for the range's own, and no test an entry more."""
    var held = y[r * width + c]
    var pivot = D64_ONE
    var lo = Int(ptr[r])
    var hi = Int(ptr[r + 1])
    var e = lo if lower else hi - 1
    var stride = 1 if lower else -1
    for _ in range(hi - lo):
        var j = Int(idx[e])
        if j == r:
            pivot = val[e]
        elif (j < r) == lower:
            held = trsm_term_d64(val[e], y[j * width + c], held)
        e += stride
    y[r * width + c] = held if unit else trsm_pivot_d64(held, pivot)


@always_inline
def _level_rows(u: Int, a: WkArgs, ptr: I32Ptr, idx: I32Ptr, marks: I32Ptr, level: StPtr):
    """TR_LEVEL (lane w842). Unit u of round i1 numbers row u of the i0 rows in the substitution's order (i2 lower), when
    every row it reads was numbered before the round, and then the rows after it, one after another, while each reads only
    such rows and rows this unit numbered in this round, one of those at least. So a row has one unit that can number it,
    whatever the threads do: a row numbered in this round by another unit is as good as not numbered. A row whose reads
    were all numbered before is always taken, so there are no more rounds than levels, and a band takes few.
    level[r]: 1 + the row's level as a float64 (0: none yet); marks[r]: the round it was numbered in; marks[i0 + r]: its
    unit + 1."""
    var n = a.i0
    var now = Int32(a.i1)
    var lower = a.i2 != 0
    for step in range(min(TR_FOLLOW, n - u)):
        var k = u + step
        var r = k if lower else n - 1 - k
        if marks[r] != 0:
            return
        var above = 0
        var mine = step == 0
        for e in range(Int(ptr[r]), Int(ptr[r + 1])):  # the row's entries on the triangle's side
            var j = Int(idx[e])
            if j == r or (j < r) != lower:
                continue
            var made = marks[j]
            if made == 0 or (made == now and marks[n + j] != Int32(u + 1)):
                return
            mine = mine or made == now
            above = max(above, dto_int(level[j]))
        if not mine:
            return
        level[r] = dfrom_int(above + 1)
        marks[n + r] = Int32(u + 1)
        marks[r] = now


@always_inline
def _better(x: D64, i: Int, y: D64, j: Int) -> Bool:
    """x at i before y at j: larger, or the same and lower; anything before j < 0."""
    return j < 0 or dgt(x, y) or (i < j and not dlt(x, y))


@always_inline
def wk_cell[CELL: Int](u: Int, a: WkArgs, ptr: I32Ptr, idx: I32Ptr, list: I32Ptr, mark: I32Ptr, val: StPtr, p: StPtr,
                       q: StPtr, w: StPtr):
    """Unit u of the launch CELL."""
    comptime if CELL == TR_ROW:
        # row list[i0 + k] of the block p; i2 lower, i3 unit
        _solve_row(Int(list[a.i0 + u // a.width]), u % a.width, a.width, a.i2 != 0, a.i3 != 0, ptr, idx, val, p)
    elif CELL == TR_CHAIN:
        # rows list[i0] .. list[i1 - 1], in order
        for k in range(a.i0, a.i1):
            _solve_row(Int(list[k]), u, a.width, a.i2 != 0, a.i3 != 0, ptr, idx, val, p)
    elif CELL == TR_LEVEL:
        _level_rows(u, a, ptr, idx, list, p)
    elif CELL == TR_OPENING:
        # where level u begins among the i0 rows list, sorted by their levels p: how many are below it
        var low = 0
        var high = a.i0
        while low < high:
            var middle = (low + high) // 2
            if dto_int(p[Int(list[middle])]) <= u:
                low = middle + 1
            else:
                high = middle
        mark[u] = Int32(low)
    elif CELL == PT_PUT:
        q[Int(list[u // a.width]) * a.width + u % a.width] = p[u]
    elif CELL == PT_TAKE:
        q[u] = p[Int(list[u // a.width]) * a.width + u % a.width]
    elif CELL == SM_MUL:
        # q = w[0] (A p - w[1] p)
        var r = u // a.width
        var c = u - r * a.width
        var held = D64_ZERO
        for e in range(Int(ptr[r]), Int(ptr[r + 1])):
            held = dfma(val[e], p[Int(idx[e]) * a.width + c], held)
        q[u] = dmul(w[0], dfma(dneg(w[1]), p[u], held))
    elif CELL == SM_ADD:
        q[u] = dadd(q[u], p[u])
    elif CELL == SM_STEP:
        # the end of a step of the series: q = w[2] q, and p = q
        var grown = dmul(w[2], q[u])
        q[u] = grown
        p[u] = grown
    elif CELL == SM_SIZES:
        # q = w[0] |A| p, one vector
        var held = D64_ZERO
        for e in range(Int(ptr[u]), Int(ptr[u + 1])):
            held = dfma(dabs(val[e]), p[Int(idx[e])], held)
        q[u] = dmul(w[0], held)
    elif CELL == LZ_MUL:
        # q = w[0] A p, one vector (A of any shape)
        var held = D64_ZERO
        for e in range(Int(ptr[u]), Int(ptr[u + 1])):
            held = dfma(val[e], p[Int(idx[e])], held)
        q[u] = dmul(w[0], held)
    elif CELL == LZ_LIFT:
        # i0 zeros, then p
        q[u] = p[u - a.i0] if u >= a.i0 else D64_ZERO
    elif CELL == LZ_LOWER:
        # what follows the first i0 words of p, negated
        q[u] = dneg(p[a.i0 + u])
    elif CELL == LN_BELOW:
        # how far a row of the matrix reaches left of the diagonal (its columns ascend)
        q[u] = dfrom_int(max(u - Int(idx[Int(ptr[u])]), 0)) if ptr[u + 1] > ptr[u] else D64_ZERO
    elif CELL == LN_ABOVE:
        # and right of it
        q[u] = dfrom_int(max(Int(idx[Int(ptr[u + 1]) - 1]) - u, 0)) if ptr[u + 1] > ptr[u] else D64_ZERO
    elif CELL == LZ_PART:
        # a run of i1 rows of the dot product of column c of the block p, i0 of its a.width columns in all, with q: to w
        var c = u // a.i2
        var run = u - c * a.i2
        var total = D64_ZERO
        for r in range(run * WK_RUN, min((run + 1) * WK_RUN, a.i1)):
            total = dfma(p[r * a.width + c], q[r], total)
        w[u] = total
    elif CELL == LZ_LESS:
        # q less the first i0 columns of the block p, each times its number in w
        var held = q[u]
        for c in range(a.i0):
            held = dfma(dneg(p[u * a.width + c]), w[c], held)
        q[u] = held
    elif CELL == LZ_PUT:
        # q / w[0] as column i0 of the block p
        p[u * a.width + a.i0] = ddiv(q[u], w[0])
    elif CELL == LZ_START:
        # a first vector with a part in every direction: signs of a fixed hash of the place over 1, 2 or 3
        var sized = ddiv(D64_ONE, dfrom_int(1 + u % 3))
        q[u] = sized if lz_break_word(UInt64(1), u) >= Float32(0.0) else dneg(sized)
    elif CELL == SM_ROW:
        # the sum of magnitudes of a row of the block p
        var total = D64_ZERO
        for c in range(a.width):
            total = dadd(total, dabs(p[u * a.width + c]))
        q[u] = total
    elif CELL == LN_SUM or CELL == LN_SQUARES or CELL == LN_COUNT or CELL == LN_POWERS or CELL == LN_MOST:
        # one row of the matrix; what it does not store is zero, and adds nothing
        var total = D64_ZERO
        for e in range(Int(ptr[u]), Int(ptr[u + 1])):
            comptime if CELL == LN_SUM:
                total = dadd(total, dabs(val[e]))
            elif CELL == LN_SQUARES:
                total = dfma(val[e], val[e], total)
            elif CELL == LN_COUNT:
                if dabs(val[e]) != D64_ZERO:
                    total = dadd(total, D64_ONE)
            elif CELL == LN_MOST:
                total = dmax(total, dabs(val[e]))
            else:
                if dabs(val[e]) != D64_ZERO:
                    total = dadd(total, dpow(dabs(val[e]), w[0]))
        q[u] = total
    elif CELL == LN_LEAST:
        # the least magnitude of a row of i0 elements: zero unless every one is stored
        var lo = Int(ptr[u])
        var hi = Int(ptr[u + 1])
        var least = D64_ZERO
        if hi - lo == a.i0 and hi > lo:
            least = dabs(val[lo])
            for e in range(lo + 1, hi):
                least = dmin(least, dabs(val[e]))
        q[u] = least
    elif CELL == LN_DIAGONAL:
        var own = D64_ZERO
        for e in range(Int(ptr[u]), Int(ptr[u + 1])):
            if Int(idx[e]) == u:
                own = val[e]
        q[u] = own
    elif CELL == LN_SHIFTED:
        # the sum of magnitudes of a row of the matrix less w[0] I
        var own = D64_ZERO
        var total = D64_ZERO
        for e in range(Int(ptr[u]), Int(ptr[u + 1])):
            if Int(idx[e]) == u:
                own = val[e]
            else:
                total = dadd(total, dabs(val[e]))
        q[u] = dadd(total, dabs(dsub(own, w[0])))
    elif CELL == LN_ROOT:
        q[u] = dsqrt(q[u])
    elif CELL == LN_POWER_ROOT:
        # (sum of powers)^(1 / ord), w[1] = 1 / ord; a negative order of a row with a zero (i0 elements) is zero
        var total = q[u]
        if dabs(total) == D64_ZERO:
            q[u] = D64_ZERO
            return
        if a.i1 != 0:
            var stored = 0
            for e in range(Int(ptr[u]), Int(ptr[u + 1])):
                if dabs(val[e]) != D64_ZERO:
                    stored += 1
            if stored < a.i0:
                q[u] = D64_ZERO
                return
        q[u] = dpow(total, w[1])
    elif CELL == FD_SUM or CELL == FD_MOST or CELL == FD_LEAST:
        # words i0 + WK_RUN u .. of the i1 from p's word i0 on, to q's word i2 + u
        var lo = u * WK_RUN
        var held = p[a.i0 + lo]
        for k in range(lo + 1, min(lo + WK_RUN, a.i1)):
            comptime if CELL == FD_SUM:
                held = dadd(held, p[a.i0 + k])
            elif CELL == FD_MOST:
                held = dmax(held, p[a.i0 + k])
            else:
                held = dmin(held, p[a.i0 + k])
        q[a.i2 + u] = held
    elif CELL == WK_COPY:
        q[u] = p[a.i0 + u]
    elif CELL == OE_START:
        # the first block: a column of 1 / n (w[0]), the others its magnitude under the signs of the block q
        p[u] = w[0] if u % a.width == 0 or q[u] == D64_ONE else dneg(w[0])
    elif CELL == OE_DRAW:
        # column i0 of the signs q drawn anew, the draw's number i1
        q[u * a.width + a.i0] = D64_ONE if lz_break_word(UInt64(a.i1), u) >= Float32(0.0) else dneg(D64_ONE)
    elif CELL == OE_SIGN:
        # the signs of the block p (of zero: 1)
        q[u] = dneg(D64_ONE) if dlt(p[u], D64_ZERO) else D64_ONE
    elif CELL == OE_AGREE:
        # in a run of i1 rows, where column c of the signs p and column d agree: d < width of p, else of the signs q
        var pair = u // a.i2
        var run = u - pair * a.i2
        var c = pair // (2 * a.width)
        var d = pair - c * 2 * a.width
        var same = 0
        for r in range(run * WK_RUN, min((run + 1) * WK_RUN, a.i1)):
            var other = p[r * a.width + d] if d < a.width else q[r * a.width + d - a.width]
            if p[r * a.width + c] == other:
                same += 1
        mark[u] = Int32(same)
    elif CELL == OE_AGREED:
        var same = 0
        for run in range(a.i2):
            same += Int(mark[u * a.i2 + run])
        list[u] = Int32(same)
    elif CELL == OE_PART:
        # a run of i1 rows of a column of the block p: its magnitudes' sum
        var c = u // a.i2
        var run = u - c * a.i2
        var total = D64_ZERO
        for r in range(run * WK_RUN, min((run + 1) * WK_RUN, a.i1)):
            total = dadd(total, dabs(p[r * a.width + c]))
        q[u] = total
    elif CELL == OE_COLUMN:
        var total = D64_ZERO
        for run in range(a.i2):
            total = dadd(total, p[u * a.i2 + run])
        q[u] = total
    elif CELL == OE_WIDEST:
        # the largest magnitude of a row of the block p
        var most = D64_ZERO
        for c in range(a.width):
            most = dmax(most, dabs(p[u * a.width + c]))
        q[u] = most
    elif CELL == OE_BEST:
        # the largest of a run of the i1 words p whose mark is below i0: its place (-1: none)
        var best = -1
        for k in range(u * WK_RUN, min((u + 1) * WK_RUN, a.i1)):
            if Int(mark[k]) < a.i0 and _better(p[k], k, p[max(best, 0)], best):
                best = k
        list[u] = Int32(best)
    elif CELL == OE_BEST_OF:
        # of the i2 runs' answers; the chosen one's mark becomes i0, its place the first word of idx
        var best = -1
        for run in range(a.i2):
            var k = Int(list[run])
            if k >= 0 and _better(p[k], k, p[max(best, 0)], best):
                best = k
        idx[0] = Int32(best)
        if best >= 0:
            mark[best] = Int32(a.i0)
    elif CELL == OE_UNIT:
        # the block of the unit vectors list[0] .. list[width - 1]
        p[u] = D64_ONE if Int(list[u % a.width]) == u // a.width else D64_ZERO
    elif CELL == OE_TAKE:
        q[u] = p[u * a.width + a.i0]
