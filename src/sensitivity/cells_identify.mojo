# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF fisher_information, sensitivity_rank, parameter_correlation AND confidence_region (sensitivity/words.mojo lists
the steps SC_ID_*; sensitivity/cells.mojo `sens_cell` is the one door).

With J the derivatives of N observations in d parameters, each row over its observation's standard deviation:

  the Fisher matrix    F = J'J, a sum over the observations in blocks (SC_ID_GRAM, then SC_FOLD)
  the singular values  of J itself, so that one 1e-8 of the largest is told from 0, which its square in F is not: J is cut into leaves of a
                       few rows, each leaf's QR is one unit, and the triangles are joined two by two (SC_ID_LEAF, SC_ID_JOIN); the last one
                       has J's singular values, by one-sided Jacobi rotations (SC_ID_SINGULAR)
  the covariance       F^-1, by the eigenvalues of F scaled to a diagonal of ones, so that no unit of a parameter enters. A DIRECTION WHOSE
                       EIGENVALUE IS WITHIN rtol^2 OF 0 is one the observations do not see. What is answered then is the limit of
                       (F + e)^-1 as e goes to 0: a parameter with a share of such a direction has an infinite standard error, two
                       of them the correlation of their shares, and one of them with a parameter that has none, 0

A matrix that holds a number that is not finite has no answer but one: every number of it is none, and the rank is -1.
A rank is a whole number, an int64 word (core/cell_call.mojo `asked`), never a float64 one.

The small matrices are one thread's (manifoldopt/small_factors.mojo): a model's parameters. No state, no allocation, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, dlt, dmax, dmul, dneg, dsqrt, dsub, dw,
)
from core.words_up import TailsP
from manifoldopt.small_factors import sm_columns, sm_eigen, sm_qr
from sensitivity.cells_order import _n
from sensitivity.words import (
    ID_NO_WHOLE, SC_ID_AXES, SC_ID_BESIDE, SC_ID_COVARIANCE, SC_ID_GRAM, SC_ID_JOIN, SC_ID_LEAF, SC_ID_MIRROR, SC_ID_SINGULAR, SC_ID_WHITEN, SENS_BLOCK,
    id_lines,
)

comptime _NEARLY = dw(0.999999)


@always_inline
def _whiten(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Observation r's derivative in parameter j, over sigma and times the parameter's scale. a has the parameters along one axis, with
    `after` places behind it; an observation is a place along all the others, in their order."""
    var d = _n(p, 0)
    var after = _n(p, 1)
    var r = i // d
    var j = i - r * d
    var block = r // after
    var made = a[unsafe_offset=(block * d + j) * after + r - block * after]
    var many = _n(p, 2)
    if many > 0:
        made = ddiv(made, b[unsafe_offset=r if many > 1 else 0])
    if _n(p, 3) != 0:
        made = dmul(made, c[unsafe_offset=j])
    d0[unsafe_offset=i] = made


@always_inline
def _gram[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """A block of an entry of J'J on or below the diagonal (0 above it), and with KIND 1 behind them of J'r and of r'r, problem by problem."""
    var m = _n(p, 0)
    var d = _n(p, 1)
    var nb = _n(p, 2)
    var lines = id_lines(d) if KIND == 1 else d * d
    var entry = i // nb
    var block = i - entry * nb
    var problem = entry // lines
    var line = entry - problem * lines
    var own = a.unsafe_offset(problem * m * d)
    var first = block * SENS_BLOCK
    var past = min(m, first + SENS_BLOCK)
    var total = D64_ZERO
    if line < d * d:
        var row = line // d
        var column = line - row * d
        if column <= row:
            for k in range(first, past):  # the block's rows
                total = dadd(total, dmul(own[unsafe_offset=k * d + row], own[unsafe_offset=k * d + column]))
    else:
        comptime if KIND == 1:
            var rest = b.unsafe_offset(problem * m)
            var j = line - d * d
            for k in range(first, past):  # the block's rows
                var r = rest[unsafe_offset=k]
                total = dadd(total, dmul(own[unsafe_offset=k * d + j] if j < d else r, r))
    d0[unsafe_offset=i] = total


@always_inline
def _signed(w: TailsP, at: Int, step: Int, d: Int) -> Bool:
    """Whether the vector of d numbers `step` apart is to be turned, so that its largest number is above 0: the first of those within a
    millionth of the largest, since which of two equals the rounding left the larger says nothing."""
    var largest = D64_ZERO
    for k in range(d):  # small-loop(the parameters)
        largest = dmax(largest, dabs(w[unsafe_offset=at + k * step]))
    var near = dmul(largest, _NEARLY)
    for k in range(d):  # small-loop(the parameters)
        var x = w[unsafe_offset=at + k * step]
        if not dlt(dabs(x), near):
            return dlt(x, D64_ZERO)
    return False


@always_inline
def _put_row(w: TailsP, at: Int, j: Int, d: Int, dst: TailsP, to: Int):
    """Column j of the d x d matrix at w[at] as the d numbers from dst[to] on, its sign settled."""
    var down = _signed(w, at + j, d, d)
    for k in range(d):  # small-loop(the parameters)
        var x = w[unsafe_offset=at + k * d + j]
        dst[unsafe_offset=to + k] = dneg(x) if down else x


@always_inline
def _singular(p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """d0: the singular values, the largest first; the right singular vectors, a row each; each parameter's share of those past the rank,
    the sum of the squares of its numbers there; the rank, an int64 word."""
    var d = _n(p, 0)
    var at = _n(p, 2)
    for k in range(d * d):  # small-loop(one small matrix)
        d1[unsafe_offset=k] = a[unsafe_offset=at + k]
    sm_columns(d1, 0, d * d, d, d)
    var sizes = d0.unsafe_offset(d + d * d)  # (the lengths stand where the shares go, until they are in order)
    var largest = D64_ZERO
    var finite = True
    for j in range(d):  # small-loop(the columns)
        var square = D64_ZERO
        for k in range(d):  # small-loop(a column)
            var x = d1[unsafe_offset=k * d + j]
            square = dadd(square, dmul(x, x))
        var size = dsqrt(square)
        sizes[unsafe_offset=j] = size
        largest = dmax(largest, size)
        finite = finite and dlt(size, D64_INF)
    if not finite:  # (what is no number has no place in the order below, and would leave places unwritten)
        for k in range(d + d * d + d):  # small-loop(the answers)
            d0[unsafe_offset=k] = D64_NAN
        sizes[unsafe_offset=d] = ID_NO_WHOLE
        return
    var least = dmul(p[unsafe_offset=1], largest)
    var rank = 0
    for j in range(d):  # small-loop(the columns)
        var size = sizes[unsafe_offset=j]
        var place = 0
        for k in range(d):  # small-loop(the columns before it in order)
            var other = sizes[unsafe_offset=k]
            if dgt(other, size) or (deq(other, size) and k < j):
                place += 1
        d0[unsafe_offset=place] = size
        _put_row(d1, d * d, j, d, d0, d + place * d)
        if dgt(size, least):
            rank += 1
    for j in range(d):  # small-loop(the parameters)
        var share = D64_ZERO
        for k in range(rank, d):  # small-loop(the directions past the rank)
            var x = d0[unsafe_offset=d + k * d + j]
            share = dadd(share, dmul(x, x))
        sizes[unsafe_offset=j] = share
    sizes[unsafe_offset=d] = UInt64(rank)


@always_inline
def _both(f: TailsP, d: Int, row: Int, column: Int) -> D64:
    """The entry of a matrix a caller gave, which is symmetric but for its rounding: the mean of the two that mirror each other, so that the
    gradient in the matrix is the symmetric one."""
    if row == column:
        return f[unsafe_offset=row * d + row]
    return dmul(D64_HALF, dadd(f[unsafe_offset=row * d + column], f[unsafe_offset=column * d + row]))


@always_inline
def _covariance[GIVEN: Bool](d: Int, tol: D64, f: TailsP, d0: TailsP, d1: TailsP):
    """The module note's covariance of the matrix f: a caller's (`_both`), or sums of SC_ID_GRAM, whose lower triangle alone is filled.
    sensitivity/words.mojo `id_answers` says what stands in d0."""
    var made = 2 * d * d
    var finite = True
    for k in range(d):  # small-loop(the parameters)
        var own = f[unsafe_offset=k * d + k]
        d0[unsafe_offset=made + k] = ddiv(D64_ONE, dsqrt(own)) if dgt(own, D64_ZERO) else D64_ONE
    for row in range(d):  # small-loop(the scaled matrix)
        for column in range(row + 1):  # small-loop(its lower triangle, and the mirror)
            var x = _both(f, d, row, column) if GIVEN else f[unsafe_offset=row * d + column]
            finite = finite and dlt(dabs(x), D64_INF)
            x = dmul(dmul(x, d0[unsafe_offset=made + row]), d0[unsafe_offset=made + column])
            d1[unsafe_offset=row * d + column] = x
            d1[unsafe_offset=column * d + row] = x
    sm_eigen(d1, 0, d * d, d)
    var largest = D64_ZERO
    for j in range(d):  # small-loop(the eigenvalues)
        largest = dmax(largest, d1[unsafe_offset=j * d + j])
    var least = dmul(tol, largest)
    var rank = 0
    for j in range(d):  # small-loop(the eigenvalues)
        if dgt(d1[unsafe_offset=j * d + j], least):
            rank += 1
    for row in range(d):  # small-loop(the parameters)
        for column in range(row + 1):  # small-loop(those up to it)
            var seen = D64_ZERO
            var unseen = D64_ZERO
            for j in range(d):  # small-loop(the directions)
                var both = dmul(d1[unsafe_offset=d * d + row * d + j], d1[unsafe_offset=d * d + column * d + j])
                var size = d1[unsafe_offset=j * d + j]
                if dgt(size, least):
                    seen = dadd(seen, ddiv(both, size))
                else:
                    unseen = dadd(unseen, both)
            d0[unsafe_offset=row * d + column] = seen  # (both parts stand below the diagonals until the next loop has read them)
            d0[unsafe_offset=d * d + row * d + column] = unseen
    var shares = made + d
    for k in range(d):  # small-loop(the parameters)
        d0[unsafe_offset=shares + k] = d0[unsafe_offset=d * d + k * d + k]
    for k in range(d):  # small-loop(each parameter's own number of the scaled covariance, kept on the work's diagonal)
        d1[unsafe_offset=k * d + k] = d0[unsafe_offset=k * d + k]
    for row in range(d):  # small-loop(the parameters)
        var open_row = dgt(d0[unsafe_offset=shares + row], tol)
        for column in range(row + 1):  # small-loop(those up to it)
            var open_column = dgt(d0[unsafe_offset=shares + column], tol)
            var seen = d0[unsafe_offset=row * d + column]
            var unseen = d0[unsafe_offset=d * d + row * d + column]
            var covariance = dmul(dmul(seen, d0[unsafe_offset=made + row]), d0[unsafe_offset=made + column])
            var correlation = D64_ZERO
            if open_row and open_column:
                correlation = ddiv(unseen, dsqrt(dmul(d0[unsafe_offset=shares + row], d0[unsafe_offset=shares + column])))
                if dgt(dabs(unseen), tol):
                    covariance = D64_INF if dgt(unseen, D64_ZERO) else D64_NEG_INF
            elif not open_row and not open_column:
                correlation = ddiv(seen, dsqrt(dmul(d1[unsafe_offset=row * d + row], d1[unsafe_offset=column * d + column])))
            if row == column:
                correlation = D64_ONE
            if not finite:
                covariance = D64_NAN
                correlation = D64_NAN
            d0[unsafe_offset=row * d + column] = covariance
            d0[unsafe_offset=column * d + row] = covariance
            d0[unsafe_offset=d * d + row * d + column] = correlation
            d0[unsafe_offset=d * d + column * d + row] = correlation
    for k in range(d):  # small-loop(the parameters)
        d0[unsafe_offset=made + k] = dsqrt(d0[unsafe_offset=k * d + k])
        if not finite:
            d0[unsafe_offset=shares + k] = D64_NAN
    d0[unsafe_offset=shares + d] = UInt64(rank) if finite else ID_NO_WHOLE


@always_inline
def _axes(p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """The half axes of the region (t - x)' F (t - x) <= q, the longest first: their directions, a row each, and then their lengths."""
    var d = _n(p, 0)
    var finite = True
    for row in range(d):  # small-loop(the matrix)
        for column in range(d):
            var x = _both(a, d, row, column)
            finite = finite and dlt(dabs(x), D64_INF)
            d1[unsafe_offset=row * d + column] = x
    if not finite:
        for k in range(d * d + d):  # small-loop(the answers)
            d0[unsafe_offset=k] = D64_NAN
        return
    sm_eigen(d1, 0, d * d, d)
    var largest = D64_ZERO
    for j in range(d):  # small-loop(the eigenvalues)
        largest = dmax(largest, d1[unsafe_offset=j * d + j])
    var least = dmul(p[unsafe_offset=1], largest)
    for j in range(d):  # small-loop(the eigenvalues)
        var size = d1[unsafe_offset=j * d + j]
        var place = 0
        for k in range(d):  # small-loop(those of longer axes)
            var other = d1[unsafe_offset=k * d + k]
            if dlt(other, size) or (deq(other, size) and k < j):
                place += 1
        _put_row(d1, d * d, j, d, d0, place * d)
        d0[unsafe_offset=d * d + place] = dsqrt(ddiv(p[unsafe_offset=2], size)) if dgt(size, least) else D64_INF


@always_inline
def sens_cell_identify[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step SC_ID_*."""
    comptime if CELL == SC_ID_WHITEN:
        _whiten(i, p, a, b, c, d0)
    elif CELL == SC_ID_GRAM:
        _gram[KIND](i, p, a, b, d0)
    elif CELL == SC_ID_MIRROR:
        var d = _n(p, 0)
        var row = i // d
        var column = i - row * d
        d0[unsafe_offset=i] = a[unsafe_offset=max(row, column) * d + min(row, column)]
    elif CELL == SC_ID_LEAF:
        var d = _n(p, 1)
        var leaf = _n(p, 2)
        var at = i * leaf * d
        sm_qr(d0, at, at, _n(p, 3) + i * d * d, min(leaf, _n(p, 0) - i * leaf), d)
    elif CELL == SC_ID_JOIN:
        var d = _n(p, 0)
        var at = _n(p, 2) + 2 * i * d * d  # (the two triangles lie one behind the other: 2 d rows)
        sm_qr(d0, at, at, _n(p, 3) + i * d * d, min(2, _n(p, 1) - 2 * i) * d, d)
    elif CELL == SC_ID_SINGULAR:
        _singular(p, a, d0, d1)
    elif CELL == SC_ID_COVARIANCE:
        _covariance[KIND == 1](_n(p, 0), p[unsafe_offset=1], a, d0, d1)
    elif CELL == SC_ID_AXES:
        _axes(p, a, d0, d1)
    else:
        comptime assert CELL == SC_ID_BESIDE, "sensitivity/cells_identify.mojo: unknown step"
        var part = dmul(p[unsafe_offset=0], b[unsafe_offset=i])
        d0[unsafe_offset=i] = dsub(a[unsafe_offset=i], part) if KIND == 0 else dadd(a[unsafe_offset=i], part)
