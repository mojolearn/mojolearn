# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF PRODUCTS AND SUMS OF SPARSE MATRICES (lane w791, 2026-12-23), for sparse.linalg's expm and matrix_power:
one function per launch's unit over CSR matrices with float64 words whose columns ascend in every row, called by the
host's tasks and by the kernel alike (decomposition/sparse_algebra_run.mojo), so every column makes the same words.

  AL_BOUND    how many entries a row of A B can have, at most
  AL_ROW      a row of A B (Gustavson 1978): each entry a fold of a_ij b_jc over j ascending, every step one rounding,
              gathered in the row's own table: an address a column where the row may fill half of them, else by hashing,
              sorted after. The table's kind moves no word: a column's terms come in the same order in both
  AL_PACK     a row's entries from its table to the answer
  AL_COUNT, AL_FILL  a row of alpha A + beta B: how many entries, then the entries
  AL_NORM     a row's sum of magnitudes
  AL_MOVE     an entry to larger storage
  AL_BAND     a row's entry on the diagonal and the one before it
  AL_CORNERS  those two entries of the exponential of a triangular matrix, from the matrix' own (Al-Mohy and Higham 2009,
              code fragment 2.1; Higham 2008, equation 10.42)

An entry that comes to zero is left out, as SciPy's products and sums leave it. No launch, no allocation and no state in
this file."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfma, dfrom_int, dlt, dmul, dsub,
)
from decomposition.structured_cells import StPtr
from x_decomp.cells import I32Ptr

comptime AL_BOUND = 0
comptime AL_ROW = 1
comptime AL_PACK = 2
comptime AL_COUNT = 3
comptime AL_FILL = 4
comptime AL_NORM = 5
comptime AL_MOVE = 6
comptime AL_BAND = 7
comptime AL_CORNERS = 8


struct AlArgs(ImplicitlyCopyable, Movable):
    """A launch's numbers."""
    var first: Int   # the row of unit 0
    var cols: Int    # the answer's columns
    var alpha: D64
    var beta: D64

    def __init__(out self, first: Int = 0, cols: Int = 0, alpha: D64 = D64_ONE, beta: D64 = D64_ONE):
        self.first = first
        self.cols = cols
        self.alpha = alpha
        self.beta = beta


@always_inline
def _sift(keys: I32Ptr, sums: StPtr, top: Int, count: Int):
    """The heap of the largest key below `top`, whose word alone may be out of its place."""
    var at = top
    var key = keys[unsafe_offset=at]
    var word = sums[unsafe_offset=at]
    while 2 * at + 1 < count:
        var down = 2 * at + 1
        if down + 1 < count and keys[unsafe_offset=down + 1] > keys[unsafe_offset=down]:
            down += 1
        if key >= keys[unsafe_offset=down]:
            break
        keys[unsafe_offset=at] = keys[unsafe_offset=down]
        sums[unsafe_offset=at] = sums[unsafe_offset=down]
        at = down
    keys[unsafe_offset=at] = key
    sums[unsafe_offset=at] = word


@always_inline
def _by_key(keys: I32Ptr, sums: StPtr, count: Int):
    """The `count` entries by ascending key (heapsort: the keys differ, so the order is one)."""
    for back in range(count // 2):
        _sift(keys, sums, count // 2 - 1 - back, count)
    for back in range(1, count):
        var last = count - back
        var key = keys[unsafe_offset=0]
        var word = sums[unsafe_offset=0]
        keys[unsafe_offset=0] = keys[unsafe_offset=last]
        sums[unsafe_offset=0] = sums[unsafe_offset=last]
        keys[unsafe_offset=last] = key
        sums[unsafe_offset=last] = word
        _sift(keys, sums, 0, last)


@always_inline
def _row(r: Int, cols: Int, room: Int, ap: I32Ptr, ai: I32Ptr, av: StPtr, bp: I32Ptr, bi: I32Ptr, bv: StPtr, keys: I32Ptr,
         sums: StPtr) -> Int:
    """AL_ROW: the entries of row r of A B, ascending, at the front of its table of `room` places; how many."""
    for s in range(room):
        keys[unsafe_offset=s] = Int32(-1)
    var direct = room == cols
    for e in range(Int(ap[unsafe_offset=r]), Int(ap[unsafe_offset=r + 1])):
        var j = Int(ai[unsafe_offset=e])
        var x = av[unsafe_offset=e]
        for f in range(Int(bp[unsafe_offset=j]), Int(bp[unsafe_offset=j + 1])):
            var c = bi[unsafe_offset=f]
            var s = Int(c)
            if not direct:
                # (room is a power of two; an odd factor spreads neighbouring columns)
                s = (Int(c) * 40503) & (room - 1)
                while keys[unsafe_offset=s] != c and keys[unsafe_offset=s] != Int32(-1):
                    s = (s + 1) & (room - 1)
            if keys[unsafe_offset=s] == Int32(-1):
                keys[unsafe_offset=s] = c
                sums[unsafe_offset=s] = D64_ZERO
            sums[unsafe_offset=s] = dfma(x, bv[unsafe_offset=f], sums[unsafe_offset=s])
    var kept = 0
    for s in range(room):
        if keys[unsafe_offset=s] != Int32(-1) and dabs(sums[unsafe_offset=s]) != D64_ZERO:
            keys[unsafe_offset=kept] = keys[unsafe_offset=s]
            sums[unsafe_offset=kept] = sums[unsafe_offset=s]
            kept += 1
    if not direct:
        _by_key(keys, sums, kept)
    return kept


@always_inline
def _sum[FILL: Bool](r: Int, a: AlArgs, ap: I32Ptr, ai: I32Ptr, av: StPtr, bp: I32Ptr, bi: I32Ptr, bv: StPtr, at: Int,
                     ci: I32Ptr, cv: StPtr) -> Int:
    """Row r of alpha A + beta B, merged; how many entries."""
    var x = Int(ap[unsafe_offset=r])
    var y = Int(bp[unsafe_offset=r])
    var x_end = Int(ap[unsafe_offset=r + 1])
    var y_end = Int(bp[unsafe_offset=r + 1])
    var kept = 0
    while x < x_end or y < y_end:
        var cx = Int(ai[unsafe_offset=x]) if x < x_end else a.cols
        var cy = Int(bi[unsafe_offset=y]) if y < y_end else a.cols
        var word: D64
        if cx < cy:
            word = dmul(a.alpha, av[unsafe_offset=x])
        elif cy < cx:
            word = dmul(a.beta, bv[unsafe_offset=y])
        else:
            word = dadd(dmul(a.alpha, av[unsafe_offset=x]), dmul(a.beta, bv[unsafe_offset=y]))
        if cx <= cy:
            x += 1
        if cy <= cx:
            y += 1
        if dabs(word) != D64_ZERO:
            comptime if FILL:
                ci[unsafe_offset=at + kept] = Int32(min(cx, cy))
                cv[unsafe_offset=at + kept] = word
            kept += 1
    return kept


@always_inline
def _corner(lam_1: D64, lam_2: D64, t_12: D64) -> D64:
    """The entry (1, 2) of exp([[lam_1, t_12], [0, lam_2]]): t_12 exp(a) sinh(b) / b, a and b half the sum and half the
    difference of the two; the series of sinh(b) / b below 0.0135."""
    var a = dmul(D64_HALF, dadd(lam_1, lam_2))
    var b = dmul(D64_HALF, dsub(lam_1, lam_2))
    var value: D64
    if dlt(dabs(b), ddiv(dfrom_int(135), dfrom_int(10000))):
        var x2 = dmul(b, b)
        var series = dadd(D64_ONE, ddiv(x2, dfrom_int(42)))
        series = dadd(D64_ONE, dmul(ddiv(x2, dfrom_int(20)), series))
        series = dadd(D64_ONE, dmul(ddiv(x2, dfrom_int(6)), series))
        value = dmul(dexp(a), series)
    else:
        value = ddiv(dsub(dexp(dadd(a, b)), dexp(dsub(a, b))), dmul(D64_TWO, b))
    return dmul(t_12, value)


@always_inline
def al_cell[CELL: Int](u: Int, a: AlArgs, ap: I32Ptr, ai: I32Ptr, av: StPtr, bp: I32Ptr, bi: I32Ptr, bv: StPtr, at: I32Ptr,
                       count: I32Ptr, keys: I32Ptr, sums: StPtr, ci: I32Ptr, cv: StPtr):
    """Unit u of the launch CELL."""
    var r = a.first + u
    comptime if CELL == AL_BOUND:
        var most = 0
        for e in range(Int(ap[unsafe_offset=r]), Int(ap[unsafe_offset=r + 1])):
            most += Int(bp[unsafe_offset=Int(ai[unsafe_offset=e]) + 1] - bp[unsafe_offset=Int(ai[unsafe_offset=e])])
        count[unsafe_offset=u] = Int32(min(most, a.cols))
    elif CELL == AL_ROW:
        var first = Int(at[unsafe_offset=u])
        count[unsafe_offset=u] = Int32(_row(r, a.cols, Int(at[unsafe_offset=u + 1]) - first, ap, ai, av, bp, bi, bv, keys.unsafe_offset(first), sums.unsafe_offset(first)))
    elif CELL == AL_PACK:
        # bp: where the entries of each row of the launch go
        var first = Int(at[unsafe_offset=u])
        var dst = Int(bp[unsafe_offset=u])
        for e in range(Int(count[unsafe_offset=u])):
            ci[unsafe_offset=dst + e] = keys[unsafe_offset=first + e]
            cv[unsafe_offset=dst + e] = sums[unsafe_offset=first + e]
    elif CELL == AL_COUNT:
        count[unsafe_offset=u] = Int32(_sum[False](r, a, ap, ai, av, bp, bi, bv, 0, ci, cv))
    elif CELL == AL_FILL:
        _ = _sum[True](r, a, ap, ai, av, bp, bi, bv, Int(at[unsafe_offset=u]), ci, cv)
    elif CELL == AL_NORM:
        var total = D64_ZERO
        for e in range(Int(ap[unsafe_offset=r]), Int(ap[unsafe_offset=r + 1])):
            total = dadd(total, dabs(av[unsafe_offset=e]))
        sums[unsafe_offset=u] = total
    elif CELL == AL_MOVE:
        ci[unsafe_offset=u] = ai[unsafe_offset=u]
        cv[unsafe_offset=u] = av[unsafe_offset=u]
    elif CELL == AL_BAND:
        var own = D64_ZERO
        var before = D64_ZERO
        for e in range(Int(ap[unsafe_offset=r]), Int(ap[unsafe_offset=r + 1])):
            if Int(ai[unsafe_offset=e]) == r:
                own = av[unsafe_offset=e]
            elif Int(ai[unsafe_offset=e]) == r - 1:
                before = av[unsafe_offset=e]
        sums[unsafe_offset=2 * u] = own
        sums[unsafe_offset=2 * u + 1] = before
    elif CELL == AL_CORNERS:
        # row r of X^T, X = exp(alpha A) with A upper triangular; sums: AL_BAND's words of A^T
        for e in range(Int(ap[unsafe_offset=r]), Int(ap[unsafe_offset=r + 1])):
            if Int(ai[unsafe_offset=e]) == r:
                cv[unsafe_offset=e] = dexp(dmul(a.alpha, sums[unsafe_offset=2 * r]))
            elif Int(ai[unsafe_offset=e]) == r - 1:
                cv[unsafe_offset=e] = _corner(dmul(a.alpha, sums[unsafe_offset=2 * r - 2]), dmul(a.alpha, sums[unsafe_offset=2 * r]),
                                dmul(a.alpha, sums[unsafe_offset=2 * r + 1]))
