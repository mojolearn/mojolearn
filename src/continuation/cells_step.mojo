# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW A PROBLEM MOVES, one unit of each step (continuation/words.mojo). Between two of these steps the problem's system is made again at its point now, so
every problem of a call takes its own way, and a launch serves all of them.

THE CORRECTION (H. B. Keller, 1977: pseudo-arclength). The unknowns y are corrected by Newton's method on the E equations and one more, d . (y - Z) = 0, Z
the predicted point: for arclength d is the line of the prediction, for natural steps the parameter's own axis, so that it stands where it was put. The
matrix [G_y; d'] is regular at a fold, where G_u is not.

THE TANGENT solves [G_y; d'] t = (0, 1), made a unit, turned the way the branch goes. THE SIGN that is kept with a point is that of
det [G_y; t']: with z the solution before it is scaled, det [G_y; t'] = det [G_y; d'] (t . z), t a multiple of z. It changes at a branch point and not at
a fold.

THE STEP is doubled where three corrections or fewer were enough, halved where six or more were needed and where the correction fails. A branch that
passes an end of the parameter's range ends on it: one more point, its parameter held there.

A FOUND POINT'S PLACE. Between two points of a branch a test changes its sign: the tangent's last number at a fold, det [G_y; d'] at a branch point,
det (M + I) where an orbit doubles its period, M its monodromy matrix. The curve is cut by planes across the chord; the false position of the test (the
Illinois rule, every fourth cut a bisection) says where the next cut lies, and a cut is corrected like a point of the branch.

THE DEFINING SYSTEM of a fold or a Hopf point is square: Newton's method alone (CT_NEWTON).

No state, no allocation, no launch."""
from continuation.cells_system import ct_dot, ct_half, ct_norm
from continuation.small_lu import lu_made, lu_size, lu_solved, lu_unit
from continuation.words import (
    CB_BOUND, CB_LEAST, CB_POINTS, CB_START, CE_BRANCH, CE_DOUBLE, CE_FOLD, CE_HOPF, CH_DIRECTION, CH_E, CH_FREE, CH_HIGH, CH_K, CH_LARGE, CH_LEAST,
    CH_LOW, CH_M, CH_MOST, CH_N, CH_NATURAL, CH_NEV, CH_NEWTON, CH_POINTS, CH_PY, CH_ROWS, CH_SECANT, CH_STEP, CH_TOL, CH_W, CH_Y, CP_DONE, CP_GIVEN, CP_LAND, CP_RUN,
    CP_START, CS_AT, CS_CODE, CS_COUNT, CS_ERROR, CS_FOUND, CS_FROM, CS_ITER, CS_PHASE, CS_SCALE, CS_SIDE, CS_STATUS, CS_STEP, CS_TEST_FROM,
    CS_TEST_TO, CS_TO, CS_TRIES, CS_WORDS, CtRow, ct_n, ct_point, ct_system,
)
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dgt, dle, dlt, dmax, dmin, dmul, dneg, dsub, dw,
)
from core.words_up import TailsP

#: a cut across a chord is made this often at most
comptime _CUTS = 60
comptime _TEN = dw(10.0)
#: how near a cut comes to a point of a large state along the branch: J is singular at a fold, and its solves are float32's, 6e-8 / 1e-4 there
comptime _NEAR = dw(1e-4)
comptime _TWO_PI = dw(6.283185307179586)


@always_inline
def _axis(row: TailsP, l: CtRow):
    """d: the parameter's own axis."""
    lu_unit(row, l.d, l.size, l.size - 1)


@always_inline
def _copied(row: TailsP, src: Int, dst: Int, count: Int):
    for i in range(count):  # small-loop(one vector)
        row[unsafe_offset=dst + i] = row[unsafe_offset=src + i]


@always_inline
def ct_rows_in[KIND: Int](u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Number u of the rows of an argument into the problems' own: p the numbers a row, whether the argument has a row a problem, a problem's width,
    and the place in it. KIND 1: a period as the frequency."""
    var wide = ct_n(p, 0)
    var problem = u // wide
    var j = u - problem * wide
    var value = a[unsafe_offset=(problem * wide if ct_n(p, 1) != 0 else 0) + j]
    comptime if KIND == 1:
        value = ddiv(_TWO_PI, value)
    d0[unsafe_offset=problem * ct_n(p, 2) + ct_n(p, 3) + j] = value


@always_inline
def ct_begin[GIVEN: Bool](u: Int, p: TailsP, d0: TailsP):
    """Problem u before its first correction: u, args and, `GIVEN`, the tangent stand in its row."""
    var l = CtRow(p)
    var row = d0.unsafe_offset(u * l.width)
    var n = ct_n(p, CH_N)
    var moving = n + ct_n(p, CH_W)
    for j in range(ct_n(p, CH_PY)):  # small-loop(the parameters that move)
        row[unsafe_offset=l.y + moving + j] = row[unsafe_offset=l.q + ct_n(p, CH_FREE + j)]
    _copied(row, l.y, l.x, l.size)
    _copied(row, l.y, l.z, l.size)
    for k in range(CS_WORDS):  # small-loop(a row's numbers)
        row[unsafe_offset=l.s + k] = UInt64(0)
    row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_START)
    row[unsafe_offset=l.s + CS_STEP] = p[unsafe_offset=CH_STEP]
    row[unsafe_offset=l.s + CS_TO] = D64_INF
    _axis(row, l)
    comptime if GIVEN:
        if ct_n(p, CH_W) != 0:  # (the caller gives the states and the parameter: the period stands)
            row[unsafe_offset=l.t + n + 1] = row[unsafe_offset=l.t + n]
            row[unsafe_offset=l.t + n] = D64_ZERO
        var size = ct_norm(row, l.t, l.size)
        for i in range(l.size):  # small-loop(the unknowns)
            row[unsafe_offset=l.t + i] = ddiv(row[unsafe_offset=l.t + i], size)
        row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_GIVEN)


@always_inline
def _corrected[SOLVED: Bool](p: TailsP, row: TailsP, l: CtRow, g: TailsP, b: TailsP, mut error: D64) -> Int:
    """One Newton step of the bordered system: y moves, `error` its largest relative part. The sign of the determinant; 0: no step, y as it was.
    `SOLVED`: the step and the tangent were made by another solver (b), and the sign is not known: 2."""
    var size = l.size
    var sign = 2
    comptime if SOLVED:
        for i in range(size):  # small-loop(the unknowns)
            row[unsafe_offset=l.r + i] = b[unsafe_offset=i]
            row[unsafe_offset=l.v + i] = b[unsafe_offset=size + i]
    else:
        var wide = ct_n(p, CH_M)
        var equations = size - 1
        for i in range(equations):  # small-loop(the equations)
            for j in range(size):  # small-loop(the unknowns)
                row[unsafe_offset=l.a + i * size + j] = g[unsafe_offset=i * wide + j]
            row[unsafe_offset=l.r + i] = dneg(g[unsafe_offset=equations * wide + i])
        var beside = D64_ZERO
        for j in range(size):  # small-loop(the unknowns)
            row[unsafe_offset=l.a + equations * size + j] = row[unsafe_offset=l.d + j]
            beside = dadd(beside, dmul(row[unsafe_offset=l.d + j], dsub(row[unsafe_offset=l.y + j], row[unsafe_offset=l.z + j])))
        row[unsafe_offset=l.r + equations] = dneg(beside)
        sign = lu_made(row, l.a, l.piv, size)
        if sign == 0:
            return 0
        lu_solved(row, l.a, l.piv, size, l.r)
    var most = D64_ZERO
    for i in range(size):  # small-loop(the unknowns)
        var part = ddiv(dabs(row[unsafe_offset=l.r + i]), dadd(D64_ONE, dabs(row[unsafe_offset=l.y + i])))
        if not dlt(part, D64_INF):
            return 0
        most = dmax(most, part)
    for i in range(size):  # small-loop(the unknowns)
        row[unsafe_offset=l.y + i] = dadd(row[unsafe_offset=l.y + i], row[unsafe_offset=l.r + i])
    error = most
    return sign


@always_inline
def _verdict(p: TailsP, row: TailsP, l: CtRow, error: D64) -> Int:
    """After a step: 1 converged, 0 another one, -1 it does not converge."""
    var s = l.s
    var steps = ct_n(row, s + CS_ITER) + 1
    var before = row[unsafe_offset=s + CS_ERROR]
    row[unsafe_offset=s + CS_ITER] = UInt64(steps)
    row[unsafe_offset=s + CS_ERROR] = error
    if dle(error, p[unsafe_offset=CH_TOL]):
        return 1
    if steps >= ct_n(p, CH_NEWTON) or (steps > 1 and dgt(error, dmul(D64_TWO, before))):
        return -1
    return 0


@always_inline
def _predicted(p: TailsP, row: TailsP, l: CtRow):
    """The next point before its correction: a step along d, or of natural steps along the tangent as far as the parameter moves by a step."""
    var s = l.s
    row[unsafe_offset=s + CS_ITER] = UInt64(0)
    var far = row[unsafe_offset=s + CS_STEP]
    var line = l.d
    if ct_n(p, CH_NATURAL) != 0:
        line = l.t
        far = ddiv(dmul(p[unsafe_offset=CH_DIRECTION], far), row[unsafe_offset=l.t + l.size - 1])
        if not dlt(dabs(far), D64_INF):  # (the branch stands across the parameter)
            row[unsafe_offset=s + CS_STATUS] = UInt64(CB_LEAST)
            row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
            return
    for i in range(l.size):  # small-loop(the unknowns)
        var at = dadd(row[unsafe_offset=l.x + i], dmul(far, row[unsafe_offset=line + i]))
        row[unsafe_offset=l.y + i] = at
        row[unsafe_offset=l.z + i] = at


@always_inline
def _ended(row: TailsP, l: CtRow, why: Int):
    row[unsafe_offset=l.s + CS_STATUS] = UInt64(why)
    row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_DONE)


@always_inline
def _kept(p: TailsP, row: TailsP, l: CtRow, g: TailsP, track: TailsP, sign: D64) -> Int:
    """y and t, the point's matrix and sign into the branch's next place. How many points it has."""
    var count = ct_n(row, l.s + CS_COUNT)
    var to = track.unsafe_offset(count * ct_point(p))
    for i in range(l.size):  # small-loop(the unknowns)
        to[unsafe_offset=i] = row[unsafe_offset=l.y + i]
        to[unsafe_offset=l.size + i] = row[unsafe_offset=l.t + i]
        row[unsafe_offset=l.x + i] = row[unsafe_offset=l.y + i]
    var numbers = ct_n(p, CH_E) * ct_n(p, CH_M)
    for i in range(numbers):  # small-loop(the matrix)
        to[unsafe_offset=2 * l.size + i] = g[unsafe_offset=i]
    to[unsafe_offset=2 * l.size + numbers] = sign
    row[unsafe_offset=l.s + CS_COUNT] = UInt64(count + 1)
    return count + 1


@always_inline
def ct_step[SOLVED: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """a: the systems; b: `SOLVED`'s steps and tangents; d0: the branches' rows; d1: their points."""
    var l = CtRow(p)
    var s = l.s
    var row = d0.unsafe_offset(u * l.width)
    var phase = ct_n(row, s + CS_PHASE)
    if phase == CP_DONE:
        return
    var g = a.unsafe_offset(u * ct_system(p))
    var track = d1.unsafe_offset(u * ct_n(p, CH_POINTS) * ct_point(p))
    var last = l.size - 1
    if phase == CP_GIVEN:
        _ = _kept(p, row, l, g, track, D64_ZERO)
        if ct_n(p, CH_POINTS) == 1:
            _ended(row, l, CB_POINTS)
            return
        if ct_n(p, CH_NATURAL) == 0:
            _copied(row, l.t, l.d, l.size)
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_RUN)
        _predicted(p, row, l)
        return
    var error = D64_INF
    var sign = _corrected[SOLVED](p, row, l, g, b, error)
    var verdict = -1 if sign == 0 else _verdict(p, row, l, error)
    if verdict == 0:
        return
    if verdict < 0:
        if phase == CP_START:
            _ended(row, l, CB_START)
            return
        var shorter = dmul(D64_HALF, row[unsafe_offset=s + CS_STEP])
        if phase == CP_LAND or dlt(shorter, p[unsafe_offset=CH_LEAST]):
            _ended(row, l, CB_LEAST)
            return
        row[unsafe_offset=s + CS_STEP] = shorter
        _predicted(p, row, l)
        return
    # the point stands. An end of the parameter passed: one more correction on it
    var value = row[unsafe_offset=l.y + last]
    var low = p[unsafe_offset=CH_LOW]
    var high = p[unsafe_offset=CH_HIGH]
    if phase != CP_LAND and (dlt(value, low) or dgt(value, high)):
        if phase == CP_START:
            _ended(row, l, CB_START)
            return
        var end = low if dlt(value, low) else high
        var from_ = row[unsafe_offset=l.x + last]
        var share = ddiv(dsub(end, from_), dsub(value, from_))
        if not dgt(share, D64_ZERO):  # (the point before stands on the end already)
            _ended(row, l, CB_BOUND)
            return
        for i in range(l.size):  # small-loop(the unknowns)
            var at = dadd(row[unsafe_offset=l.x + i], dmul(share, dsub(row[unsafe_offset=l.y + i], row[unsafe_offset=l.x + i])))
            row[unsafe_offset=l.y + i] = at
            row[unsafe_offset=l.z + i] = at
        row[unsafe_offset=l.y + last] = end
        row[unsafe_offset=l.z + last] = end
        _axis(row, l)
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_LAND)
        row[unsafe_offset=s + CS_ITER] = UInt64(0)
        return
    # the tangent
    comptime if not SOLVED:
        lu_unit(row, l.v, l.size, last)
        lu_solved(row, l.a, l.piv, l.size, l.v)
    var size = ct_norm(row, l.v, l.size)
    var ahead: D64
    if phase == CP_START:
        ahead = dmul(p[unsafe_offset=CH_DIRECTION], row[unsafe_offset=l.v + last])
    else:
        ahead = ct_dot(row, l.v, row, l.t, l.size)
    if dlt(ahead, D64_ZERO):
        size = dneg(size)
        sign = -sign if sign != 2 else 2
    var far = D64_ZERO  # (of the secant)
    for i in range(l.size):  # small-loop(the unknowns)
        row[unsafe_offset=l.t + i] = ddiv(row[unsafe_offset=l.v + i], size)
        var part = dsub(row[unsafe_offset=l.y + i], row[unsafe_offset=l.x + i])
        row[unsafe_offset=l.r + i] = part
        far = dadd(far, dmul(part, part))
    var count = _kept(p, row, l, g, track, D64_ZERO if sign == 2 else dfrom_int(sign))
    if phase == CP_LAND:
        _ended(row, l, CB_BOUND)
        return
    if count == ct_n(p, CH_POINTS):
        _ended(row, l, CB_POINTS)
        return
    if phase == CP_RUN:
        var steps = ct_n(row, s + CS_ITER)
        var step = row[unsafe_offset=s + CS_STEP]
        if steps <= 3:
            step = dmin(dmul(D64_TWO, step), p[unsafe_offset=CH_MOST])
        elif steps >= 6:
            step = dmax(dmul(D64_HALF, step), p[unsafe_offset=CH_LEAST])
        row[unsafe_offset=s + CS_STEP] = step
    if ct_n(p, CH_NATURAL) == 0:
        _copied(row, l.t, l.d, l.size)
        if ct_n(p, CH_SECANT) != 0 and phase == CP_RUN:
            var length = ct_norm(row, l.r, l.size)
            for i in range(l.size):  # small-loop(the unknowns)
                row[unsafe_offset=l.d + i] = ddiv(row[unsafe_offset=l.r + i], length)
    row[unsafe_offset=s + CS_PHASE] = UInt64(CP_RUN)
    _predicted(p, row, l)


@always_inline
def ct_left(p: TailsP, a: TailsP, d0: TailsP):
    """How many problems go on."""
    var l = CtRow(p)
    var left = 0
    for u in range(ct_n(p, CH_ROWS)):  # small-loop(the problems of a call: one word each)
        if ct_n(a, u * l.width + l.s + CS_PHASE) != CP_DONE:
            left += 1
    d0[unsafe_offset=0] = dfrom_int(left)


# ---------------------------------------------------------------- the place of a found point


@always_inline
def _doubling(row: TailsP, l: CtRow, n: Int, g: TailsP, wide: Int, mut size: D64) -> Int:
    """det (M + I)'s sign and the logarithm of its size, from the matrix whose first n x n numbers are M - I."""
    for i in range(n):  # small-loop(the states)
        for j in range(n):  # small-loop(the states)
            var x = g[unsafe_offset=i * wide + j]
            row[unsafe_offset=l.block + i * n + j] = dadd(x, D64_TWO) if i == j else x
    var sign = lu_made(row, l.block, l.turns, n)
    if sign != 0:
        size = lu_size(row, l.block, n)
    return sign


@always_inline
def _branching(row: TailsP, l: CtRow, g: TailsP, wide: Int, mut size: D64) -> Int:
    """det [G_y; d']'s, of a point that is kept."""
    for i in range(l.size - 1):  # small-loop(the equations)
        for j in range(l.size):  # small-loop(the unknowns)
            row[unsafe_offset=l.a + i * l.size + j] = g[unsafe_offset=i * wide + j]
    _copied(row, l.d, l.a + (l.size - 1) * l.size, l.size)
    var sign = lu_made(row, l.a, l.piv, l.size)
    if sign != 0:
        size = lu_size(row, l.a, l.size)
    return sign


@always_inline
def _signed(sign: Int, size: D64, scale: D64) -> D64:
    if sign == 0:
        return D64_ZERO
    var value = dexp(dsub(size, scale))
    return value if sign > 0 else dneg(value)


@always_inline
def _cut_at(row: TailsP, l: CtRow, at: D64):
    """The next cut, and its point on the chord."""
    row[unsafe_offset=l.s + CS_AT] = at
    row[unsafe_offset=l.s + CS_ITER] = UInt64(0)
    for i in range(l.size):  # small-loop(the unknowns)
        var x = dadd(row[unsafe_offset=l.x + i], dmul(at, row[unsafe_offset=l.d + i]))
        row[unsafe_offset=l.y + i] = x
        row[unsafe_offset=l.z + i] = x


@always_inline
def _false_position(row: TailsP, l: CtRow) -> D64:
    var s = l.s
    var low = row[unsafe_offset=s + CS_FROM]
    var high = row[unsafe_offset=s + CS_TO]
    var middle = dmul(D64_HALF, dadd(low, high))
    if ct_n(row, s + CS_TRIES) % 4 == 3:
        return middle
    var one = row[unsafe_offset=s + CS_TEST_FROM]
    var two = row[unsafe_offset=s + CS_TEST_TO]
    var at = ddiv(dsub(dmul(low, two), dmul(high, one)), dsub(two, one))
    return at if dgt(at, low) and dlt(at, high) else middle


@always_inline
def ct_bracket(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """a: the points; b: the branches' rows; c: the found points, four words each: the branch, the interval, what it is, a place; d1: of a large state
    the eigenvalues, read: the test of its Hopf point is the real part of the pair beside the axis."""
    var l = CtRow(p)
    var s = l.s
    var n = ct_n(p, CH_N)
    var row = d0.unsafe_offset(u * l.width)
    var branch = ct_n(c, 4 * u)
    var code = ct_n(c, 4 * u + 2)
    var wide = ct_point(p)
    var one = a.unsafe_offset((branch * ct_n(p, CH_POINTS) + ct_n(c, 4 * u + 1)) * wide)
    var two = one.unsafe_offset(wide)
    for j in range(ct_n(p, CH_K)):  # small-loop(args)
        row[unsafe_offset=l.q + j] = b[unsafe_offset=branch * l.width + l.q + j]
    for i in range(l.size):  # small-loop(the unknowns)
        row[unsafe_offset=l.x + i] = one[unsafe_offset=i]
        row[unsafe_offset=l.t + i] = one[unsafe_offset=l.size + i]
        row[unsafe_offset=l.d + i] = dsub(two[unsafe_offset=i], one[unsafe_offset=i])
    var length = ct_norm(row, l.d, l.size)
    for i in range(l.size):  # small-loop(the unknowns)
        row[unsafe_offset=l.d + i] = ddiv(row[unsafe_offset=l.d + i], length)
    for k in range(CS_WORDS):  # small-loop(a row's numbers)
        row[unsafe_offset=s + k] = UInt64(0)
    row[unsafe_offset=s + CS_CODE] = UInt64(code)
    row[unsafe_offset=s + CS_TO] = length
    var first = D64_ZERO
    var second = D64_ZERO
    if code == CE_FOLD:
        first = one[unsafe_offset=2 * l.size - 1]
        second = two[unsafe_offset=2 * l.size - 1]
    elif code == CE_BRANCH or code == CE_DOUBLE:
        var columns = ct_n(p, CH_M)
        var size = D64_ZERO
        var scale = D64_ZERO
        var sign: Int
        var other: Int
        if code == CE_BRANCH:
            sign = _branching(row, l, one.unsafe_offset(2 * l.size), columns, scale)
            other = _branching(row, l, two.unsafe_offset(2 * l.size), columns, size)
        else:
            sign = _doubling(row, l, n, one.unsafe_offset(2 * l.size), columns, scale)
            other = _doubling(row, l, n, two.unsafe_offset(2 * l.size), columns, size)
        first = dfrom_int(sign)
        second = _signed(other, size, scale)
        row[unsafe_offset=s + CS_SCALE] = scale
    elif ct_n(p, CH_LARGE) != 0:
        var many = ct_n(p, CH_NEV)
        var at = (branch * ct_n(p, CH_POINTS) + ct_n(c, 4 * u + 1)) * many
        var turn = D64_ZERO
        if not (ct_pair(d1, at, many, first, turn) and ct_pair(d1, at + many, many, second, turn)):
            second = first
        row[unsafe_offset=s + CS_SCALE] = turn
    row[unsafe_offset=s + CS_TEST_FROM] = first
    row[unsafe_offset=s + CS_TEST_TO] = second
    if not dlt(dmul(first, second), D64_ZERO):  # (no test to follow: the middle stands for the place)
        _cut_at(row, l, dmul(D64_HALF, length))
        return
    row[unsafe_offset=s + CS_PHASE] = UInt64(CP_RUN)
    _cut_at(row, l, _false_position(row, l))


@always_inline
def _small(p: TailsP, g: TailsP) -> Bool:
    """Whether the equations hold where their matrix is singular: the cut met the point itself."""
    var equations = ct_n(p, CH_E)
    var values = equations * ct_n(p, CH_M)
    for i in range(equations):  # small-loop(the equations)
        if not dle(dabs(g[unsafe_offset=values + i]), p[unsafe_offset=CH_TOL]):
            return False
    return True


@always_inline
def ct_locate[SOLVED: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """a: the systems; b: `SOLVED`'s steps; c: with them, for a Hopf point, the eigenvalues where the correction began, which are those at its end
    when it is within tol; d0: the found points' rows."""
    var l = CtRow(p)
    var s = l.s
    var row = d0.unsafe_offset(u * l.width)
    if ct_n(row, s + CS_PHASE) == CP_DONE:
        return
    var g = a.unsafe_offset(u * ct_system(p))
    var error = D64_INF
    var sign = _corrected[SOLVED](p, row, l, g, b, error)
    comptime if not SOLVED:
        if sign == 0 and _small(p, g):
            row[unsafe_offset=s + CS_FOUND] = UInt64(1)
            row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
            return
    var verdict = -1 if sign == 0 else _verdict(p, row, l, error)
    if verdict == 0:
        return
    var tries = ct_n(row, s + CS_TRIES) + 1
    row[unsafe_offset=s + CS_TRIES] = UInt64(tries)
    if verdict < 0:  # (towards the end that is known to stand)
        if tries >= _CUTS:
            row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
            return
        _cut_at(row, l, dmul(D64_HALF, dadd(row[unsafe_offset=s + CS_FROM], row[unsafe_offset=s + CS_AT])))
        return
    var code = ct_n(row, s + CS_CODE)
    comptime if not SOLVED:
        lu_unit(row, l.v, l.size, l.size - 1)
        lu_solved(row, l.a, l.piv, l.size, l.v)
    var length = ct_norm(row, l.v, l.size)
    var test = ddiv(row[unsafe_offset=l.v + l.size - 1], length)
    comptime if SOLVED:
        if code == CE_HOPF:
            var turn = D64_ZERO
            test = D64_ZERO  # (no pair is left: the two are real from here on, and the place is as near as the eigenvalues say)
            if ct_pair(c, 0, ct_n(p, CH_NEV), test, turn):
                row[unsafe_offset=s + CS_SCALE] = turn
    else:
        if code == CE_BRANCH:
            test = _signed(sign, lu_size(row, l.a, l.size), row[unsafe_offset=s + CS_SCALE])
        elif code == CE_DOUBLE:
            var size = D64_ZERO
            var other = _doubling(row, l, ct_n(p, CH_N), g, ct_n(p, CH_M), size)
            test = _signed(other, size, row[unsafe_offset=s + CS_SCALE])
    var at = row[unsafe_offset=s + CS_AT]
    var side = ct_n(row, s + CS_SIDE)
    var near = dmul(dmul(_TEN, p[unsafe_offset=CH_TOL]), dadd(D64_ONE, dabs(at)))
    comptime if SOLVED:
        near = dmul(_NEAR, dadd(D64_ONE, dabs(at)))
    if deq(test, D64_ZERO):
        row[unsafe_offset=s + CS_FOUND] = UInt64(1)
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
        return
    if dgt(dmul(test, row[unsafe_offset=s + CS_TEST_FROM]), D64_ZERO):
        row[unsafe_offset=s + CS_FROM] = at
        row[unsafe_offset=s + CS_TEST_FROM] = test
        if side == 1:
            row[unsafe_offset=s + CS_TEST_TO] = dmul(D64_HALF, row[unsafe_offset=s + CS_TEST_TO])
        row[unsafe_offset=s + CS_SIDE] = UInt64(1)
    else:
        row[unsafe_offset=s + CS_TO] = at
        row[unsafe_offset=s + CS_TEST_TO] = test
        if side == 2:
            row[unsafe_offset=s + CS_TEST_FROM] = dmul(D64_HALF, row[unsafe_offset=s + CS_TEST_FROM])
        row[unsafe_offset=s + CS_SIDE] = UInt64(2)
    var next = _false_position(row, l)
    var moved = dsub(next, at)
    if dle(dabs(moved), near) or dle(dsub(row[unsafe_offset=s + CS_TO], row[unsafe_offset=s + CS_FROM]), near):
        row[unsafe_offset=s + CS_FOUND] = UInt64(1)
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
        return
    if tries >= _CUTS:
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
        return
    if not dlt(length, _TEN):  # (near a branch point the line may lean along the other branch)
        _cut_at(row, l, next)
        return
    row[unsafe_offset=s + CS_AT] = next
    row[unsafe_offset=s + CS_ITER] = UInt64(0)
    for i in range(l.size):  # small-loop(the unknowns: v . d is 1)
        var x = dadd(row[unsafe_offset=l.y + i], dmul(moved, row[unsafe_offset=l.v + i]))
        row[unsafe_offset=l.y + i] = x
        row[unsafe_offset=l.z + i] = x


# ---------------------------------------------------------------- the defining system


@always_inline
def ct_pair(b: TailsP, at: Int, n: Int, mut re: D64, mut im: D64) -> Bool:
    """Of the n eigenvalues at b[at ..], one word each, the one above the real line that is nearest to the imaginary axis."""
    var found = False
    for i in range(n):  # small-loop(the eigenvalues)
        var x = ct_half(b, 2 * (at + i))
        var y = ct_half(b, 2 * (at + i) + 1)
        if dgt(y, D64_ZERO) and (not found or dlt(dabs(x), dabs(re))):
            re = x
            im = y
            found = True
    return found


@always_inline
def ct_refine(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """p: of the defining system. a: the found points' rows, of a branch of equilibria; b: the eigenvalues of every point; c as CT_BRACKET's, its
    fourth word the place among those rows."""
    var n = ct_n(p, CH_N)
    var k = ct_n(p, CH_K)
    var l = CtRow(p)
    var from_ = CtRow(n, k, n + 1)
    var row = d0.unsafe_offset(u * l.width)
    var src = a.unsafe_offset(ct_n(c, 4 * u + 3) * from_.width)
    var length = src[unsafe_offset=from_.s + CS_TO]
    var line = from_.y
    for i in range(n):  # small-loop(the states)
        row[unsafe_offset=l.y + i] = src[unsafe_offset=line + i]
    row[unsafe_offset=l.y + l.size - 1] = src[unsafe_offset=line + n]
    if ct_n(p, CH_W) != 0:  # (where the line between the two real parts is 0)
        var first = (ct_n(c, 4 * u) * ct_n(p, CH_POINTS) + ct_n(c, 4 * u + 1)) * n
        var re = D64_ZERO
        var im = D64_ZERO
        var re_to = D64_ZERO
        var im_to = D64_ZERO
        var one = ct_pair(b, first, n, re, im)
        var two = ct_pair(b, first + n, n, re_to, im_to)
        if not one:
            re = re_to
            im = im_to
        if not two:
            re_to = re
            im_to = im
        var share = ddiv(re, dsub(re, re_to))
        if not (dgt(share, D64_ZERO) and dlt(share, D64_ONE)):
            share = D64_HALF
        for i in range(n + 1):  # small-loop(the states and the parameter)
            var x = dadd(src[unsafe_offset=from_.x + i], dmul(dmul(share, length), src[unsafe_offset=from_.d + i]))
            row[unsafe_offset=(l.y + i) if i < n else (l.y + n + 1)] = x
        row[unsafe_offset=l.y + n] = dadd(im, dmul(share, dsub(im_to, im)))
    for j in range(k):  # small-loop(args)
        row[unsafe_offset=l.q + j] = src[unsafe_offset=from_.q + j]
    for i in range(CS_WORDS):  # small-loop(a row's numbers)
        row[unsafe_offset=l.s + i] = UInt64(0)
    _copied(row, l.y, l.x, l.size)
    _copied(row, l.y, l.z, l.size)
    # (a solution farther away than the two points of the branch are is another one's)
    var whole = D64_ZERO
    for i in range(n + 1):  # small-loop(the states and the parameter)
        var two = dsub(src[unsafe_offset=from_.y + i], src[unsafe_offset=from_.x + i])
        whole = dadd(whole, dabs(two))
    row[unsafe_offset=l.s + CS_TO] = dmul(D64_TWO, dadd(dmax(length, whole), p[unsafe_offset=CH_TOL]))
    row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_RUN)


@always_inline
def ct_newton(u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """a: the systems, as many equations as unknowns; d0: the problems' rows. The last system made is that of a point whose step was within tol."""
    var l = CtRow(p)
    var s = l.s
    var row = d0.unsafe_offset(u * l.width)
    if ct_n(row, s + CS_PHASE) == CP_DONE:
        return
    var g = a.unsafe_offset(u * ct_system(p))
    var size = l.size
    var wide = ct_n(p, CH_M)
    for i in range(size):  # small-loop(the equations)
        for j in range(size):  # small-loop(the unknowns)
            row[unsafe_offset=l.a + i * size + j] = g[unsafe_offset=i * wide + j]
        row[unsafe_offset=l.r + i] = dneg(g[unsafe_offset=size * wide + i])
    var steps = ct_n(row, s + CS_ITER) + 1
    row[unsafe_offset=s + CS_ITER] = UInt64(steps)
    if lu_made(row, l.a, l.piv, size) == 0:
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
        return
    lu_solved(row, l.a, l.piv, size, l.r)
    var most = D64_ZERO
    var away = D64_ZERO
    for i in range(size):  # small-loop(the unknowns)
        var x = dadd(row[unsafe_offset=l.y + i], row[unsafe_offset=l.r + i])
        var part = ddiv(dabs(row[unsafe_offset=l.r + i]), dadd(D64_ONE, dabs(x)))
        if not dlt(part, D64_INF):
            row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
            return
        most = dmax(most, part)
        row[unsafe_offset=l.y + i] = x
        if i < ct_n(p, CH_N) or i == size - 1:
            away = dmax(away, dabs(dsub(x, row[unsafe_offset=l.x + i])))
    row[unsafe_offset=s + CS_ERROR] = most
    if dle(most, p[unsafe_offset=CH_TOL]):
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
        # (a frequency of 0 is no Hopf point: two real eigenvalues of opposite sign, or a double 0)
        var turns = ct_n(p, CH_W) == 0 or dgt(row[unsafe_offset=l.y + ct_n(p, CH_N)], dmul(_TEN, p[unsafe_offset=CH_TOL]))
        if turns and dle(away, row[unsafe_offset=s + CS_TO]):
            row[unsafe_offset=s + CS_FOUND] = UInt64(1)
    elif steps >= 4 * ct_n(p, CH_NEWTON):
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
