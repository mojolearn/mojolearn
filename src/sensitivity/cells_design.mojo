# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF design.optimality AND design.select (sensitivity/design_words.mojo lists the steps SC_DS_*;
sensitivity/cells.mojo `sens_cell` is the one door).

A CRITERION of a Fisher matrix F (`design_score`, larger is better): log det F, by Cholesky's pivots; - trace F^-1, by the columns of the
inverse factor; the smallest eigenvalue, by Jacobi's rotations. Of a matrix without an inverse the first two are minus infinity. What counts
as such is a pivot within `floor` of its own diagonal number, which no unit of a parameter changes.

A SELECTION. A candidate is its r rows J_c of d derivatives, and its matrix J_c'J_c is made where it is read (`_entry`); one of more rows
than parameters is its d x d matrix instead, the smaller of the two, so N candidates hold N d min(r, d) numbers. The set's matrix is the
prior's plus the sum of its candidates', plus a ridge, a share of the candidates' mean diagonal: with fewer observations than parameters
every set is singular, and with the ridge the one that sees more directions, and sees them better, still has the better criterion (for log
det these are the picks of a QR factorization with column pivoting). Nothing of the ridge is in an answer.
  a pick      every candidate scored beside the set so far, in one launch; the best of them is taken
  a round     for each of the k places the set without that place's candidate (SC_DS_BASES, SC_DS_FACTOR), all k N exchanges scored in one
              launch, the best of them made where it raises the criterion by more than tol
Every base of a round is summed afresh from the candidates that stand, so no rounding gathers.

A CANDIDATE BESIDE A BASE B (`_beside`). With B = L L', V = L^-1 J' and G = 1 + V'V, r x r: log det (B + J'J) = log det B + log det G (the
matrix determinant lemma), and trace (B + J'J)^-1 = trace B^-1 - |C^-1 J B^-1|^2, G = C C' (Woodbury): r rows in the place of a d x d factor. The first keeps its digits where B is
nearly singular: both parts hold the same rounding of L with opposite signs. The second is a difference of two large numbers there, so where
less than a 16th of trace B^-1 is left the matrix B + J'J itself is factored.

EQUALS. Two scores within tol of each other count as equal, and the first unit is taken: of candidates that are as good as each other the
one of the lowest number, on every column. tol is of the criterion itself for log det, and a share of it for the other two.

ROUNDS END. What an exchange must raise is the criterion of the set that stands, taken by one function of the k places (`_stands`) before and
after it, not the score it was chosen by: it rises with every exchange, so no set stands twice.

The small matrices are one thread's. No state, no allocation, no launch."""
from cholesky.chol_cell import chol_backward_d64, chol_forward_d64, chol_rest_d64
from cholesky.trsm_cell import trsm_pivot_d64
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, disnan, dlog, dlt, dmax, dmin, dmul, dneg,
    dsqrt, dsub, dw,
)
from core.words_up import TailsP
from manifoldopt.small_factors import sm_eigen
from sensitivity.cells_identify import _both
from sensitivity.cells_order import _n
from sensitivity.design_words import (
    DC_A, DC_D, DC_E, DP_AGAIN, DP_D, DP_FIRST, DP_K, DP_N, DP_PLACES_APART, DP_R, DT_BLOCKS, DT_D, DT_K, DT_N, DT_R, DT_TOL, DT_UNITS,
    SC_DS_BASES, SC_DS_BEST, SC_DS_CLEAR, SC_DS_DIAGONAL, SC_DS_FACTOR, SC_DS_OPTIMAL, SC_DS_SCORE, SC_DS_STAND, SC_DS_START, SC_DS_SWAP,
    SC_DS_TAKE, SC_DS_TOTAL, SC_DS_TURN, ds_base, ds_counts, ds_scratch, ds_score_scratch,
)
from sensitivity.words import SENS_BLOCK

comptime _SINGULAR = D64(0x3CD0000000000000)  # 2^-50
comptime _LEFT = dw(0.0625)


@always_inline
def design_score[KIND: Int, HELD: Bool = False](w: TailsP, at: Int, d: Int, floor: D64) -> D64:
    """The criterion KIND of the d x d matrix whose lower triangle stands at w[at], which it writes over; the trace has d words of work
    behind it, the smallest eigenvalue d x d. HELD: a pivot under `floor` of its diagonal number is that, a change of the matrix by no more
    than its own rounding, so that every finite matrix without a negative direction has a factor."""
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
            comptime if HELD:
                pivot = dmax(pivot, dmul(floor, own))
            else:
                if not dgt(pivot, dmul(floor, own)):
                    return D64_NEG_INF
            if not dgt(pivot, D64_ZERO) or not dlt(pivot, D64_INF):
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
def _entry(info: TailsP, c: Int, r: Int, d: Int, row: Int, column: Int) -> D64:
    """An entry on or below the diagonal of candidate c's matrix: of its r rows, or (r 0) as it stands."""
    if r == 0:
        return info[unsafe_offset=(c * d + row) * d + column]
    var total = D64_ZERO
    var at = c * r * d
    for u in range(r):  # small-loop(a candidate's rows, no more than the parameters)
        total = dadd(total, dmul(info[unsafe_offset=at + u * d + row], info[unsafe_offset=at + u * d + column]))
    return total


@always_inline
def _standing(state: TailsP, info: TailsP, k: Int, d: Int, r: Int, row: Int, column: Int, without: Int) -> D64:
    """An entry of the sum of the matrices of the candidates that stand, but for the place `without`."""
    var total = D64_ZERO
    for s in range(k):  # the places
        if s != without:
            total = dadd(total, _entry(info, Int(state[unsafe_offset=s]), r, d, row, column))
    return total


@always_inline
def _start[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The matrix every set begins with: the prior b, and on the diagonal the ridge, from the candidates' sums a there. A parameter no
    candidate moves has the ridge 1."""
    var d = _n(p, 1)
    var row = i // d
    var column = i - row * d
    var made = D64_ZERO
    if column > row:
        d0[unsafe_offset=i] = made
        return
    if row == column:
        var whole = a[unsafe_offset=row]
        made = dmul(p[unsafe_offset=2], ddiv(whole, dfrom_int(_n(p, 0)))) if dgt(whole, D64_ZERO) else D64_ONE
    comptime if KIND == 1:
        made = dadd(made, _both(b, d, row, column))
    d0[unsafe_offset=i] = made


@always_inline
def _diagonal(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Block i of the sum over the candidates of a number on the diagonal; one whose derivatives are not finite is passed over."""
    var d = _n(p, 1)
    var nb = _n(p, 3)
    var j = i // nb
    var block = i - j * nb
    var total = D64_ZERO
    for c in range(block * SENS_BLOCK, min(_n(p, 0), (block + 1) * SENS_BLOCK)):  # the block's candidates
        var x = _entry(a, c, _n(p, 2), d, j, j)
        if dlt(x, D64_INF):
            total = dadd(total, x)
    d0[unsafe_offset=i] = total


@always_inline
def _factored[KIND: Int](w: TailsP, at: Int, d: Int):
    """A base, whose matrix stands at w[at]: its factor behind that, and then its criterion, which the scores beside it read. The smallest
    eigenvalue is read off the matrix itself."""
    comptime if KIND != DC_E:
        for row in range(d):  # small-loop(the matrix)
            for column in range(row + 1):
                w[unsafe_offset=at + d * d + row * d + column] = w[unsafe_offset=at + row * d + column]
        var made = design_score[KIND, True](w, at + d * d, d, _SINGULAR)
        w[unsafe_offset=at + 2 * d * d] = made


@always_inline
def _beside[KIND: Int](a: TailsP, base: Int, b: TailsP, candidate: Int, r: Int, d: Int, w: TailsP, at: Int, mut settled: Bool) -> D64:
    """The criterion of a base and a candidate of r rows (module note A CANDIDATE BESIDE A BASE). `settled` False: by the matrix itself."""
    var factor = base + d * d
    var whole = a[unsafe_offset=base + 2 * d * d]
    settled = dgt(whole, D64_NEG_INF)
    if not settled:
        return D64_NEG_INF
    for u in range(r):  # small-loop(the candidate's rows)
        chol_forward_d64(a, factor, d, b, (candidate * r + u) * d, 1, w, at + u * d, 1)
    var g = at + r * d
    for u in range(r):  # small-loop(the candidate's rows)
        for v in range(u + 1):  # small-loop(those up to it)
            var x = D64_ONE if u == v else D64_ZERO
            for j in range(d):  # small-loop(the parameters)
                x = dadd(x, dmul(w[unsafe_offset=at + u * d + j], w[unsafe_offset=at + v * d + j]))
            if not dlt(dabs(x), D64_INF):
                return D64_NEG_INF
            w[unsafe_offset=g + u * r + v] = x
    var more = design_score[DC_D](w, g, r, D64_ZERO)
    comptime if KIND == DC_D:
        return dadd(whole, more)
    else:
        for u in range(r):  # small-loop(the candidate's rows)
            chol_backward_d64(a, factor, d, w, at + u * d, 1, at + u * d, 1)
        var fall = D64_ZERO
        for j in range(d):  # small-loop(the parameters)
            chol_forward_d64(w, g, r, w, at + j, d, at + j, d)
            for u in range(r):  # small-loop(the candidate's rows)
                fall = dadd(fall, dmul(w[unsafe_offset=at + u * d + j], w[unsafe_offset=at + u * d + j]))
        var left = dadd(whole, fall)  # (both are costs, whose sign is turned)
        settled = dgt(dneg(left), dmul(_LEFT, dneg(whole)))
        return left


@always_inline
def _score[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Candidate by base: the criterion of the base and the candidate's matrix; no number for one that may not be taken, which the best
    passes over, and minus infinity where the matrix is not finite."""
    var n = _n(p, DP_N)
    var d = _n(p, DP_D)
    var k = _n(p, DP_K)
    var r = _n(p, DP_R)
    var unit = _n(p, DP_FIRST) + u
    var place = unit // n
    var candidate = unit - place * n
    var barred = _n(p, DP_AGAIN) == 0 and c[unsafe_offset=k + candidate] != UInt64(0)
    if _n(p, DP_PLACES_APART) != 0 and Int(c[unsafe_offset=place]) == candidate:
        barred = True
    var made = D64_NAN
    if not barred:
        var at = u * ds_score_scratch(KIND, r, d)
        var base = place * ds_base(d)
        var settled = False
        comptime if KIND != DC_E:
            if r > 0:
                made = _beside[KIND](a, base, b, candidate, r, d, d1, at, settled)
        # (log det is settled but where the base is not finite or has a negative direction, and is minus infinity there)
        if not settled and (KIND != DC_D or r == 0):
            made = D64_NEG_INF
            var finite = True
            for row in range(d):  # small-loop(the matrix)
                for column in range(row + 1):
                    var x = dadd(a[unsafe_offset=base + row * d + column], _entry(b, candidate, r, d, row, column))
                    finite = finite and dlt(dabs(x), D64_INF)
                    d1[unsafe_offset=at + row * d + column] = x
            if finite:
                made = design_score[KIND](d1, at, d, D64_ZERO)
    d0[unsafe_offset=unit] = made


@always_inline
def _best(i: Int, p: TailsP, d0: TailsP):
    """Block i's best score, behind all the scores; no number where there is none."""
    var units = _n(p, 0)
    var best = D64_NAN
    for u in range(i * SENS_BLOCK, min(units, (i + 1) * SENS_BLOCK)):  # the block's scores
        var x = d0[unsafe_offset=u]
        if not disnan(x) and (disnan(best) or dgt(x, best)):
            best = x
    d0[unsafe_offset=units + i] = best


@always_inline
def _within[KIND: Int](x: D64, tol: D64) -> D64:
    """What tol is at the criterion x."""
    return tol if KIND == DC_D else dmul(tol, dabs(x))


@always_inline
def _best_of[KIND: Int](p: TailsP, a: TailsP, least_of_all: D64) -> Int:
    """The first unit whose score is the best one's equal (module note EQUALS) and not under `least_of_all`; -1 for none."""
    var units = _n(p, DT_UNITS)
    var blocks = _n(p, DT_BLOCKS)
    var best = D64_NAN
    for i in range(blocks):  # the blocks
        var x = a[unsafe_offset=units + i]
        if not disnan(x) and (disnan(best) or dgt(x, best)):
            best = x
    if disnan(best) or dlt(best, least_of_all):
        return -1
    var least = best
    if dgt(best, D64_NEG_INF):
        least = dmax(dsub(best, _within[KIND](best, p[unsafe_offset=DT_TOL])), least_of_all)
    for i in range(blocks):  # the blocks, up to the first that holds one
        var x = a[unsafe_offset=units + i]
        if disnan(x) or dlt(x, least):
            continue
        for u in range(i * SENS_BLOCK, min(units, (i + 1) * SENS_BLOCK)):  # that block's scores
            var own = a[unsafe_offset=u]
            if not disnan(own) and not dlt(own, least):
                return u
    return -1


@always_inline
def _take[KIND: Int](p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """The best candidate into the next place of the state d0, and its matrix into the base d1."""
    var k = _n(p, DT_K)
    var d = _n(p, DT_D)
    var counts = ds_counts(k, _n(p, DT_N))
    var candidate = max(_best_of[KIND](p, a, D64_NEG_INF), 0)
    var filled = Int(d0[unsafe_offset=counts])
    d0[unsafe_offset=filled] = UInt64(candidate)
    d0[unsafe_offset=k + candidate] += UInt64(1)
    d0[unsafe_offset=counts] = UInt64(filled + 1)
    for row in range(d):  # small-loop(the matrix)
        for column in range(row + 1):
            var at = row * d + column
            d1[unsafe_offset=at] = dadd(d1[unsafe_offset=at], _entry(b, candidate, _n(p, DT_R), d, row, column))
    _factored[KIND](d1, 0, d)


@always_inline
def _stands[KIND: Int](p: TailsP, state: TailsP, info: TailsP, start: TailsP, w: TailsP) -> D64:
    """The criterion of the set that stands, a function of its k places alone; minus infinity where its matrix is not finite."""
    var d = _n(p, DT_D)
    for row in range(d):  # small-loop(the matrix)
        for column in range(row + 1):
            var at = row * d + column
            var x = dadd(start[unsafe_offset=at], _standing(state, info, _n(p, DT_K), d, _n(p, DT_R), row, column, -1))
            if not dlt(dabs(x), D64_INF):
                return D64_NEG_INF
            w[unsafe_offset=at] = x
    return design_score[KIND](w, 0, d, D64_ZERO)


@always_inline
def _swap[KIND: Int](p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """The best exchange made, if it raises the criterion of the set that stands (module note ROUNDS END)."""
    var k = _n(p, DT_K)
    var n = _n(p, DT_N)
    var counts = ds_counts(k, n)
    var now = d0[unsafe_offset=counts + 4]
    var bound = now
    if dgt(now, D64_NEG_INF):
        bound = dadd(now, _within[KIND](now, p[unsafe_offset=DT_TOL]))
    var unit = _best_of[KIND](p, a, bound)
    var rises = False
    if unit >= 0:
        var place = unit // n
        var candidate = unit - place * n
        var before = d0[unsafe_offset=place]
        d0[unsafe_offset=place] = UInt64(candidate)
        var then = _stands[KIND](p, d0, b, c, d1)
        rises = dgt(then, bound)
        if rises:
            d0[unsafe_offset=k + Int(before)] -= UInt64(1)
            d0[unsafe_offset=k + candidate] += UInt64(1)
            d0[unsafe_offset=counts + 1] += UInt64(1)
            d0[unsafe_offset=counts + 4] = then
        else:
            d0[unsafe_offset=place] = before
    d0[unsafe_offset=counts + 2] = UInt64(0) if rises else UInt64(1)
    d0[unsafe_offset=counts + 3] = D64_ONE if rises else D64_ZERO


@always_inline
def _total[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """An entry of the answer's matrix, both triangles: the prior and the candidates that stand."""
    var d = _n(p, 1)
    var row = i // d
    var column = i - row * d
    var made = _standing(c, a, _n(p, 0), d, _n(p, 2), max(row, column), min(row, column), -1)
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
    elif CELL == SC_DS_DIAGONAL:
        _diagonal(i, p, a, d0)
    elif CELL == SC_DS_BASES:
        var d = _n(p, 1)
        var place = i // (d * d)
        var entry = i - place * d * d
        var row = entry // d
        var column = entry - row * d
        var made = D64_ZERO
        if column <= row:
            made = dadd(c[unsafe_offset=entry], _standing(a, b, _n(p, 0), d, _n(p, 2), row, column, place))
        d0[unsafe_offset=place * ds_base(d) + entry] = made
    elif CELL == SC_DS_FACTOR:
        _factored[KIND](d0, i * ds_base(_n(p, 0)), _n(p, 0))
    elif CELL == SC_DS_SCORE:
        _score[KIND](i, p, a, b, c, d0, d1)
    elif CELL == SC_DS_CLEAR:
        d0[unsafe_offset=i] = UInt64(0)
    elif CELL == SC_DS_BEST:
        _best(i, p, d0)
    elif CELL == SC_DS_TAKE:
        _take[KIND](p, a, b, d0, d1)
    elif CELL == SC_DS_STAND:
        d0[unsafe_offset=ds_counts(_n(p, DT_K), _n(p, DT_N)) + 4] = _stands[KIND](p, d0, b, c, d1)
    elif CELL == SC_DS_SWAP:
        _swap[KIND](p, a, b, c, d0, d1)
    elif CELL == SC_DS_TOTAL:
        _total[KIND](i, p, a, b, c, d0)
    else:
        comptime assert CELL == SC_DS_OPTIMAL, "sensitivity/cells_design.mojo: unknown step"
        _optimal[KIND](i, p, a, d0, d1)
