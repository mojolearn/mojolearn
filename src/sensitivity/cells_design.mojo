# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF design.optimality AND design.select (sensitivity/design_words.mojo lists the steps SC_DS_*;
sensitivity/cells.mojo `sens_cell` is the one door).

A CRITERION of a Fisher matrix F (`design_score`, larger is better): log det F, by Cholesky's pivots; - trace F^-1, by the columns of the
inverse factor; the smallest eigenvalue, by Jacobi's rotations. Of a matrix without an inverse the first two are minus infinity. What counts
as such is a pivot within `floor` of its own diagonal number, which no unit of a parameter changes.

A SELECTION. Each candidate has a matrix A_c = J_c'J_c of its own. The set's matrix is the prior's plus the sum of its candidates', plus a
ridge, a 1e-8 of the candidates' mean diagonal: with fewer observations than parameters every set is singular, and with the ridge the one
that sees more directions, and sees them better, still has the better criterion (for log det these are the picks of a QR factorization with
column pivoting). Nothing of the ridge is in an answer.
  a pick      every candidate scored beside the set so far, in one launch; the best of them, the first of equals, is taken
  a round     for each of the k places the set without that place's candidate (SC_DS_BASES), all k N exchanges scored in one launch, the
              best of them made where it raises the criterion by more than a 1e-9 of it. The criterion rises each time, so rounds end
Every base is summed afresh from the candidates that stand, so no rounding gathers.

The small matrices are one thread's. No state, no allocation, no launch."""
from cholesky.chol_cell import chol_forward_d64, chol_rest_d64
from cholesky.trsm_cell import trsm_pivot_d64
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, disnan, dlog, dlt, dmin, dmul, dneg, dsqrt, dw,
)
from core.words_up import TailsP
from manifoldopt.small_factors import sm_eigen
from sensitivity.cells_identify import _both
from sensitivity.cells_order import _n
from sensitivity.design_words import (
    DC_A, DC_D, DC_E, DP_AGAIN, DP_D, DP_FIRST, DP_K, DP_N, DP_PLACES_APART, SC_DS_BASES, SC_DS_BEST, SC_DS_CLEAR, SC_DS_OPTIMAL, SC_DS_SCORE,
    SC_DS_START, SC_DS_SWAP, SC_DS_TAKE, SC_DS_TOTAL, SC_DS_TURN, ds_counts, ds_scratch,
)
from sensitivity.words import SENS_BLOCK

comptime _RIDGE = dw(1e-8)
comptime _GAIN = dw(1e-9)
comptime _SINGULAR = D64(0x3CD0000000000000)  # 2^-50


@always_inline
def design_score[KIND: Int](w: TailsP, at: Int, d: Int, floor: D64) -> D64:
    """The criterion KIND of the d x d matrix whose lower triangle stands at w[at], which it writes over; d x d words of work behind it."""
    comptime if KIND == DC_E:
        for row in range(d):  # small-loop(the upper triangle)
            for column in range(row):
                w[unsafe_offset=at + column * d + row] = w[unsafe_offset=at + row * d + column]
        sm_eigen(w, at, at + d * d, d)
        var least = w[unsafe_offset=at]
        for j in range(1, d):  # small-loop(the eigenvalues)
            least = dmin(least, w[unsafe_offset=at + j * d + j])
        return least
    else:
        var total = D64_ZERO
        for j in range(d):  # small-loop(the columns of the factor)
            var row = at + j * d
            var own = w[unsafe_offset=row + j]
            var pivot = chol_rest_d64(w, row, row, j, own)
            if not dgt(pivot, dmul(floor, own)) or not dgt(pivot, D64_ZERO):
                return D64_NEG_INF
            comptime if KIND == DC_D:
                total = dadd(total, dlog(pivot))
            var root = dsqrt(pivot)
            w[unsafe_offset=row + j] = root
            for i in range(j + 1, d):  # small-loop(the rows below)
                var below = at + i * d
                w[unsafe_offset=below + j] = trsm_pivot_d64(chol_rest_d64(w, below, row, j, w[unsafe_offset=below + j]), root)
        comptime if KIND == DC_A:
            var x = at + d * d
            for j in range(d):  # small-loop(the columns of the inverse factor, whose squares add up to the trace)
                for i in range(d):  # small-loop(a unit vector)
                    w[unsafe_offset=x + i] = D64_ONE if i == j else D64_ZERO
                chol_forward_d64(w, at, d, w, x, 1, x, 1)
                for i in range(j, d):  # small-loop(the column)
                    total = dadd(total, dmul(w[unsafe_offset=x + i], w[unsafe_offset=x + i]))
            return dneg(total)
        else:
            return total


@always_inline
def _summed(a: TailsP, b: TailsP, at: Int, w: TailsP, to: Int, d: Int) -> Bool:
    """The lower triangles at a[0] and b[at] added into w[to]; whether every number is finite."""
    var finite = True
    for row in range(d):  # small-loop(the matrix)
        for column in range(row + 1):
            var k = row * d + column
            var x = dadd(a[unsafe_offset=k], b[unsafe_offset=at + k])
            finite = finite and dlt(dabs(x), D64_INF)
            w[unsafe_offset=to + k] = x
    return finite


@always_inline
def _start[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The matrix every set begins with: the prior b, and on the diagonal the ridge, from the candidates' own numbers there. A candidate
    whose derivatives are not finite is passed over; a parameter no candidate moves has the ridge 1."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var row = i // d
    var column = i - row * d
    var made = D64_ZERO
    if column > row:
        d0[unsafe_offset=i] = made
        return
    if row == column:
        for c in range(n):  # the candidates
            var x = a[unsafe_offset=c * d * d + i]
            if dlt(x, D64_INF):
                made = dadd(made, x)
        made = dmul(_RIDGE, ddiv(made, dfrom_int(n))) if dgt(made, D64_ZERO) else D64_ONE
    comptime if KIND == 1:
        made = dadd(made, _both(b, d, row, column))
    d0[unsafe_offset=i] = made


@always_inline
def _score[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Candidate by base: the criterion of the base and the candidate's matrix; no number for one that may not be taken, which the best
    passes over, and minus infinity where the matrix is not finite."""
    var n = _n(p, DP_N)
    var d = _n(p, DP_D)
    var k = _n(p, DP_K)
    var unit = _n(p, DP_FIRST) + u
    var place = unit // n
    var candidate = unit - place * n
    var barred = _n(p, DP_AGAIN) == 0 and c[unsafe_offset=k + candidate] != UInt64(0)
    if _n(p, DP_PLACES_APART) != 0 and Int(c[unsafe_offset=place]) == candidate:
        barred = True
    var made = D64_NAN
    if not barred:
        var at = u * ds_scratch(d)
        made = D64_NEG_INF
        if _summed(a.unsafe_offset(place * d * d), b, candidate * d * d, d1, at, d):
            made = design_score[KIND](d1, at, d, D64_ZERO)
    d0[unsafe_offset=unit] = made


@always_inline
def _best(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Block i's best score, and its unit plus 1: the first of equals; 0 where there is none."""
    var best = D64_NEG_INF
    var place = 0
    for u in range(i * SENS_BLOCK, min(_n(p, 0), (i + 1) * SENS_BLOCK)):  # the block's scores
        var x = a[unsafe_offset=u]
        if not disnan(x) and (place == 0 or dgt(x, best)):
            best = x
            place = u + 1
    d0[unsafe_offset=2 * i] = best
    d0[unsafe_offset=2 * i + 1] = UInt64(place)


@always_inline
def _best_of(a: TailsP, blocks: Int, mut best: D64) -> Int:
    """The unit of the best of the blocks, -1 for none."""
    var place = 0
    best = D64_NEG_INF
    for i in range(blocks):  # the blocks
        var own = Int(a[unsafe_offset=2 * i + 1])
        if own > 0 and (place == 0 or dgt(a[unsafe_offset=2 * i], best)):
            best = a[unsafe_offset=2 * i]
            place = own
    return place - 1


@always_inline
def _take(p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """The best candidate into the next place of the state d0, and its matrix into the base d1."""
    var k = _n(p, 1)
    var n = _n(p, 2)
    var d = _n(p, 3)
    var counts = ds_counts(k, n)
    var best = D64_ZERO
    var candidate = max(_best_of(a, _n(p, 0), best), 0)
    var filled = Int(d0[unsafe_offset=counts])
    d0[unsafe_offset=filled] = UInt64(candidate)
    d0[unsafe_offset=k + candidate] += UInt64(1)
    d0[unsafe_offset=counts] = UInt64(filled + 1)
    for i in range(d * d):  # small-loop(the matrix)
        d1[unsafe_offset=i] = dadd(d1[unsafe_offset=i], b[unsafe_offset=candidate * d * d + i])


@always_inline
def _standing(state: TailsP, info: TailsP, k: Int, d: Int, entry: Int, without: Int) -> D64:
    """An entry of the sum of the matrices of the candidates that stand, but for the place `without`."""
    var total = D64_ZERO
    for s in range(k):  # the places
        if s != without:
            total = dadd(total, info[unsafe_offset=Int(state[unsafe_offset=s]) * d * d + entry])
    return total


@always_inline
def _swap[KIND: Int](p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """The best exchange made, if it raises the criterion of the set that stands."""
    var k = _n(p, 1)
    var n = _n(p, 2)
    var d = _n(p, 3)
    var counts = ds_counts(k, n)
    for i in range(d * d):  # small-loop(the matrix)
        d1[unsafe_offset=i] = dadd(c[unsafe_offset=i], _standing(d0, b, k, d, i, -1))
    var now = design_score[KIND](d1, 0, d, D64_ZERO)
    var best = D64_ZERO
    var unit = _best_of(a, _n(p, 0), best)
    var bound = now
    if dgt(now, D64_NEG_INF):
        bound = dadd(now, _GAIN if KIND == DC_D else dmul(_GAIN, dabs(now)))
    # (a set whose own matrix is not finite gives way to any that is)
    var rises = unit >= 0 and (dgt(best, bound) or (disnan(now) and dgt(best, D64_NEG_INF)))
    if rises:
        var place = unit // n
        var candidate = unit - place * n
        d0[unsafe_offset=k + Int(d0[unsafe_offset=place])] -= UInt64(1)
        d0[unsafe_offset=k + candidate] += UInt64(1)
        d0[unsafe_offset=place] = UInt64(candidate)
        d0[unsafe_offset=counts + 1] += UInt64(1)
    d0[unsafe_offset=counts + 2] = UInt64(0) if rises else UInt64(1)
    d0[unsafe_offset=counts + 3] = D64_ONE if rises else D64_ZERO


@always_inline
def _total[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """An entry of the answer's matrix, both triangles: the prior and the candidates that stand."""
    var d = _n(p, 1)
    var row = i // d
    var column = i - row * d
    var made = _standing(c, a, _n(p, 0), d, max(row, column) * d + min(row, column), -1)
    comptime if KIND == 1:
        made = dadd(made, _both(b, d, max(row, column), min(row, column)))
    d0[unsafe_offset=i] = made


@always_inline
def _optimal[KIND: Int](m: Int, p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """The criterion of matrix m of a stack, in its own sense: the trace is a cost."""
    var d = _n(p, 0)
    var own = a.unsafe_offset(m * d * d)
    var at = m * ds_scratch(d)
    var finite = True
    for row in range(d):  # small-loop(the matrix)
        for column in range(row + 1):
            var x = _both(own, d, row, column)
            finite = finite and dlt(dabs(x), D64_INF)
            d1[unsafe_offset=at + row * d + column] = x
    var made = D64_NAN
    if finite:
        made = design_score[KIND](d1, at, d, dmul(dfrom_int(d), _SINGULAR))
        comptime if KIND == DC_A:
            made = dneg(made)
    d0[unsafe_offset=m] = made


@always_inline
def sens_cell_design[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step SC_DS_*."""
    comptime if CELL == SC_DS_TURN:
        # the rows (before, candidate, after) as (candidate, before, after): a candidate's observations side by side
        var n = _n(p, 1)
        var after = _n(p, 2)
        var d = _n(p, 3)
        var each = _n(p, 0) * after
        var row = i // d
        var candidate = row // each
        var rest = row - candidate * each
        var before = rest // after
        d0[unsafe_offset=i] = a[unsafe_offset=((before * n + candidate) * after + rest - before * after) * d + i - row * d]
    elif CELL == SC_DS_START:
        _start[KIND](i, p, a, b, d0)
    elif CELL == SC_DS_BASES:
        var d = _n(p, 1)
        var place = i // (d * d)
        var entry = i - place * d * d
        d0[unsafe_offset=i] = dadd(c[unsafe_offset=entry], _standing(a, b, _n(p, 0), d, entry, place))
    elif CELL == SC_DS_SCORE:
        _score[KIND](i, p, a, b, c, d0, d1)
    elif CELL == SC_DS_CLEAR:
        d0[unsafe_offset=i] = UInt64(0)
    elif CELL == SC_DS_BEST:
        _best(i, p, a, d0)
    elif CELL == SC_DS_TAKE:
        _take(p, a, b, d0, d1)
    elif CELL == SC_DS_SWAP:
        _swap[KIND](p, a, b, c, d0, d1)
    elif CELL == SC_DS_TOTAL:
        _total[KIND](i, p, a, b, c, d0)
    else:
        comptime assert CELL == SC_DS_OPTIMAL, "sensitivity/cells_design.mojo: unknown step"
        _optimal[KIND](i, p, a, d0, d1)
