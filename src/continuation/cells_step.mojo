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

WHAT IS DECIDED AND WHAT IS MOVED ARE APART. `ct_stands`, `ct_goes_on`, `ct_cut_stands` and `ct_cut_next` read a few numbers and say in a `CtMove` how the
problem's vectors move; `ct_moved` moves number i of them. A small problem's thread does all of it one after another (`ct_step`, `ct_locate`); of a large
state one thread decides and a thread a number moves (continuation/cells_large.mojo). One body for both.

No state, no allocation, no launch."""
from continuation.cells_system import ct_dot
from continuation.small_lu import lu_made, lu_size, lu_solved, lu_unit
from continuation.words import (
    CB_BOUND, CB_LEAST, CB_POINTS, CB_START, CE_BRANCH, CE_DOUBLE, CE_FOLD, CH_DIRECTION, CH_E, CH_FREE, CH_HIGH, CH_K, CH_LEAST, CH_LOW, CH_M,
    CH_MOST, CH_N, CH_NATURAL, CH_NEAR, CH_NEWTON, CH_POINTS, CH_PY, CH_ROWS, CH_SECANT, CH_STEP, CH_TOL, CH_W, CP_DONE, CP_GIVEN, CP_LAND, CP_RUN,
    CP_START, CS_AT, CS_CODE, CS_COUNT, CS_ERROR, CS_FOUND, CS_FROM, CS_ITER, CS_PHASE, CS_SCALE, CS_SIDE, CS_SPAN, CS_STATUS, CS_STEP, CS_TEST_FROM,
    CS_TEST_TO, CS_TO, CS_TRIES, CS_WHAT, CS_WORDS, CT_RUN, CtRow, ct_n, ct_point, ct_runs, ct_system,
)
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dgt, dle, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dw,
)
from core.words_up import TailsP

#: a cut across a chord is made this often at most
comptime _CUTS = 60
comptime _TEN = dw(10.0)
comptime _TWO_PI = dw(6.283185307179586)

# ---- what a problem's vectors do (`CtMove.what`), in this order
comptime MV_CORRECT = 1  # y takes the correction
comptime MV_LAND = 2     # y goes back along the step to an end of the parameter, which d holds from here on
comptime MV_KEEP = 4     # y is a point of the branch, with its tangent
comptime MV_TAKEN = 8    # (the tangent is the one that stands there)
comptime MV_TANGENT = 16  # the next line is the tangent
comptime MV_SECANT = 32  # or the line through the last two points
comptime MV_AHEAD = 64   # y and the plane go to `far` from the last point along that line
comptime MV_ALONG = 128  # (along the tangent, whatever the line)
comptime MV_SHIFT = 256  # y and the plane go on from y by `far` of the unscaled tangent


struct CtMove(ImplicitlyCopyable, Movable):
    """How a problem's vectors move, seven numbers."""
    var what: Int
    var far: D64
    var share: D64
    var end: D64
    var span: D64    # the tangent's length before it is scaled, below 0 where it is turned
    var length: D64  # the secant's
    var place: Int   # the point's among the branch's

    @always_inline
    def __init__(out self):
        self.what = 0
        self.far = D64_ZERO
        self.share = D64_ZERO
        self.end = D64_ZERO
        self.span = D64_ONE
        self.length = D64_ONE
        self.place = 0

    @always_inline
    def __init__(out self, row: TailsP, s: Int):
        """As `put` laid it."""
        self.what = ct_n(row, s + CS_WHAT)
        self.far = row[unsafe_offset=s + CS_WHAT + 1]
        self.share = row[unsafe_offset=s + CS_WHAT + 2]
        self.end = row[unsafe_offset=s + CS_WHAT + 3]
        self.span = row[unsafe_offset=s + CS_WHAT + 4]
        self.length = row[unsafe_offset=s + CS_WHAT + 5]
        self.place = ct_n(row, s + CS_WHAT + 6)

    @always_inline
    def put(self, row: TailsP, s: Int):
        """Into the problem's own numbers."""
        row[unsafe_offset=s + CS_WHAT] = UInt64(self.what)
        row[unsafe_offset=s + CS_WHAT + 1] = self.far
        row[unsafe_offset=s + CS_WHAT + 2] = self.share
        row[unsafe_offset=s + CS_WHAT + 3] = self.end
        row[unsafe_offset=s + CS_WHAT + 4] = self.span
        row[unsafe_offset=s + CS_WHAT + 5] = self.length
        row[unsafe_offset=s + CS_WHAT + 6] = UInt64(self.place)


@always_inline
def ct_moved(i: Int, row: TailsP, l: CtRow, m: CtMove, steps: TailsP, r: Int, v: Int, track: TailsP, wide: Int):
    """Number i of the problem's vectors. steps: the correction from r on and the unscaled tangent from v on; track: the branch's points, `wide` words
    each."""
    if m.what == 0:
        return
    var y = row[unsafe_offset=l.y + i]
    if m.what & MV_CORRECT != 0:
        y = dadd(y, steps[unsafe_offset=r + i])
    if m.what & MV_LAND != 0:
        var x = row[unsafe_offset=l.x + i]
        y = m.end if i == l.size - 1 else dadd(x, dmul(m.share, dsub(y, x)))
        row[unsafe_offset=l.z + i] = y
        row[unsafe_offset=l.d + i] = D64_ONE if i == l.size - 1 else D64_ZERO
    if m.what & MV_KEEP != 0:
        var x = row[unsafe_offset=l.x + i]
        if m.what & MV_TAKEN == 0:
            row[unsafe_offset=l.t + i] = ddiv(steps[unsafe_offset=v + i], m.span)
        track[unsafe_offset=m.place * wide + i] = y
        track[unsafe_offset=m.place * wide + l.size + i] = row[unsafe_offset=l.t + i]
        row[unsafe_offset=l.x + i] = y
        if m.what & MV_TANGENT != 0:
            row[unsafe_offset=l.d + i] = row[unsafe_offset=l.t + i]
        if m.what & MV_SECANT != 0:
            row[unsafe_offset=l.d + i] = ddiv(dsub(y, x), m.length)
    if m.what & MV_AHEAD != 0:
        var line = row[unsafe_offset=(l.t if m.what & MV_ALONG != 0 else l.d) + i]
        y = dadd(row[unsafe_offset=l.x + i], dmul(m.far, line))
        row[unsafe_offset=l.z + i] = y
    if m.what & MV_SHIFT != 0:
        y = dadd(y, dmul(m.far, steps[unsafe_offset=v + i]))
        row[unsafe_offset=l.z + i] = y
    row[unsafe_offset=l.y + i] = y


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
def ct_squares(u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Run u of the squares of the tangents that the rows a are given, n + 1 numbers each, as many runs as `ct_runs` says a branch."""
    var l = CtRow(p)
    var runs = ct_runs(l.size)
    var problem = u // runs
    var first = (u - problem * runs) * CT_RUN
    var at = problem * l.width + l.t + first
    d0[unsafe_offset=u] = ct_dot(a, at, a, at, min(CT_RUN, ct_n(p, CH_N) + 1 - first))


@always_inline
def ct_begin[GIVEN: Bool](u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Problem u before its first correction: u, args and, `GIVEN`, the tangent stand in its row; a: the runs of that one's squares."""
    var l = CtRow(p)
    var row = d0.unsafe_offset(u * l.width)
    var n = ct_n(p, CH_N)
    var moving = n + ct_n(p, CH_W)
    for j in range(ct_n(p, CH_PY)):  # small-loop(the parameters that move)
        row[unsafe_offset=l.y + moving + j] = row[unsafe_offset=l.q + ct_n(p, CH_FREE + j)]
    for k in range(CS_WORDS):  # small-loop(a row's numbers)
        row[unsafe_offset=l.s + k] = UInt64(0)
    row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_START)
    row[unsafe_offset=l.s + CS_STEP] = p[unsafe_offset=CH_STEP]
    row[unsafe_offset=l.s + CS_TO] = D64_INF
    comptime if GIVEN:
        var runs = ct_runs(l.size)
        var square = D64_ZERO
        for k in range(runs):  # small-loop(the runs of one branch's sum)
            square = dadd(square, a[unsafe_offset=u * runs + k])
        row[unsafe_offset=l.s + CS_SPAN] = dsqrt(square)
        if ct_n(p, CH_W) != 0:  # (the caller gives the states and the parameter: the period stands)
            row[unsafe_offset=l.t + n + 1] = row[unsafe_offset=l.t + n]
            row[unsafe_offset=l.t + n] = D64_ZERO
        row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_GIVEN)


@always_inline
def ct_begin_at[GIVEN: Bool](u: Int, p: TailsP, d0: TailsP):
    """Number u of the branches' vectors then: the point stands for the last one and for the predicted one, and the line is the parameter's own axis."""
    var l = CtRow(p)
    var problem = u // l.size
    var i = u - problem * l.size
    var row = d0.unsafe_offset(problem * l.width)
    row[unsafe_offset=l.x + i] = row[unsafe_offset=l.y + i]
    row[unsafe_offset=l.z + i] = row[unsafe_offset=l.y + i]
    row[unsafe_offset=l.d + i] = D64_ONE if i == l.size - 1 else D64_ZERO
    comptime if GIVEN:
        row[unsafe_offset=l.t + i] = ddiv(row[unsafe_offset=l.t + i], row[unsafe_offset=l.s + CS_SPAN])


# ---------------------------------------------------------------- what follows from a correction


@always_inline
def ct_part(r: D64, y: D64) -> D64:
    """How far a step moves the unknown y, of 1 and its size; infinite where the step is no number."""
    var part = ddiv(dabs(r), dadd(D64_ONE, dabs(y)))
    return part if dlt(part, D64_INF) else D64_INF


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
def _ended(row: TailsP, l: CtRow, why: Int):
    row[unsafe_offset=l.s + CS_STATUS] = UInt64(why)
    row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_DONE)


@always_inline
def _predicted(p: TailsP, row: TailsP, l: CtRow, lean: D64, mut m: CtMove):
    """The next point before its correction: a step along d, or of natural steps along the tangent, whose last number is `lean`, as far as the parameter
    moves by a step."""
    var s = l.s
    row[unsafe_offset=s + CS_ITER] = UInt64(0)
    m.far = row[unsafe_offset=s + CS_STEP]
    if ct_n(p, CH_NATURAL) != 0:
        m.far = ddiv(dmul(p[unsafe_offset=CH_DIRECTION], m.far), lean)
        if not dlt(dabs(m.far), D64_INF):  # (the branch stands across the parameter)
            _ended(row, l, CB_LEAST)
            return
        m.what |= MV_ALONG
    m.what |= MV_AHEAD


@always_inline
def ct_stands(p: TailsP, row: TailsP, l: CtRow, phase: Int, sign: Int, error: D64, value: D64, mut m: CtMove) -> Bool:
    """What a correction says before its tangent is known: `sign` 0: there was none; `error` its largest relative part; `value` the parameter after it.
    True: the point stands, and its tangent is asked (`ct_goes_on`)."""
    var s = l.s
    if sign != 0:
        m.what = MV_CORRECT
    var verdict = -1 if sign == 0 else _verdict(p, row, l, error)
    if verdict == 0:
        return False
    if verdict < 0:
        if phase == CP_START:
            _ended(row, l, CB_START)
            return False
        var shorter = dmul(D64_HALF, row[unsafe_offset=s + CS_STEP])
        if phase == CP_LAND or dlt(shorter, p[unsafe_offset=CH_LEAST]):
            _ended(row, l, CB_LEAST)
            return False
        row[unsafe_offset=s + CS_STEP] = shorter
        _predicted(p, row, l, row[unsafe_offset=l.t + l.size - 1], m)
        return False
    # the point stands. An end of the parameter passed: one more correction on it
    var low = p[unsafe_offset=CH_LOW]
    if phase != CP_LAND and (dlt(value, low) or dgt(value, p[unsafe_offset=CH_HIGH])):
        if phase == CP_START:
            _ended(row, l, CB_START)
            return False
        m.end = low if dlt(value, low) else p[unsafe_offset=CH_HIGH]
        var from_ = row[unsafe_offset=l.x + l.size - 1]
        m.share = ddiv(dsub(m.end, from_), dsub(value, from_))
        if not dgt(m.share, D64_ZERO):  # (the point before stands on the end already)
            _ended(row, l, CB_BOUND)
            return False
        m.what |= MV_LAND
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_LAND)
        row[unsafe_offset=s + CS_ITER] = UInt64(0)
        return False
    return True


@always_inline
def ct_turned(p: TailsP, phase: Int, square: D64, along: D64, last: D64, mut sign: Int, mut m: CtMove):
    """The tangent's length, and its side: `square` its own, `along` its product with the last point's tangent, `last` its last number. 2: a sign that
    is not known."""
    m.span = dsqrt(square)
    var ahead = dmul(p[unsafe_offset=CH_DIRECTION], last) if phase == CP_START else along
    if dlt(ahead, D64_ZERO):
        m.span = dneg(m.span)
        sign = -sign if sign != 2 else 2


@always_inline
def ct_goes_on(p: TailsP, row: TailsP, l: CtRow, phase: Int, sign: Int, lean: D64, secant: D64, track: TailsP, mut m: CtMove):
    """The point is kept, and the next one predicted. lean: the last number of its tangent; secant: the square of the way from the last point."""
    var s = l.s
    var count = ct_n(row, s + CS_COUNT)
    var wide = ct_point(p)
    m.what |= MV_KEEP
    m.place = count
    track[unsafe_offset=count * wide + wide - 1] = D64_ZERO if sign == 2 else dfrom_int(sign)
    row[unsafe_offset=s + CS_COUNT] = UInt64(count + 1)
    if phase == CP_LAND:
        _ended(row, l, CB_BOUND)
        return
    if count + 1 == ct_n(p, CH_POINTS):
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
        if ct_n(p, CH_SECANT) != 0 and phase == CP_RUN:
            m.what |= MV_SECANT
            m.length = dsqrt(secant)
        else:
            m.what |= MV_TANGENT
    row[unsafe_offset=s + CS_PHASE] = UInt64(CP_RUN)
    _predicted(p, row, l, lean, m)


# ---------------------------------------------------------------- a small problem's thread


@always_inline
def _solved_step(p: TailsP, row: TailsP, l: CtRow, g: TailsP, mut error: D64) -> Int:
    """The Newton step of the bordered system into r, `error` its largest relative part. The sign of the determinant; 0: no step."""
    var size = l.size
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
    var sign = lu_made(row, l.a, l.piv, size)
    if sign == 0:
        return 0
    lu_solved(row, l.a, l.piv, size, l.r)
    error = D64_ZERO
    for i in range(size):  # small-loop(the unknowns)
        error = dmax(error, ct_part(row[unsafe_offset=l.r + i], row[unsafe_offset=l.y + i]))
    return sign if dlt(error, D64_INF) else 0


@always_inline
def _solved_tangent(row: TailsP, l: CtRow):
    """The tangent, not scaled, into v."""
    lu_unit(row, l.v, l.size, l.size - 1)
    lu_solved(row, l.a, l.piv, l.size, l.v)


@always_inline
def ct_step(u: Int, p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """a: the systems; d0: the branches' rows; d1: their points."""
    var l = CtRow(p)
    var row = d0.unsafe_offset(u * l.width)
    var phase = ct_n(row, l.s + CS_PHASE)
    if phase == CP_DONE:
        return
    var g = a.unsafe_offset(u * ct_system(p))
    var wide = ct_point(p)
    var track = d1.unsafe_offset(u * ct_n(p, CH_POINTS) * wide)
    var last = l.size - 1
    var m = CtMove()
    if phase == CP_GIVEN:
        m.what = MV_TAKEN
        ct_goes_on(p, row, l, phase, 2, row[unsafe_offset=l.t + last], D64_ZERO, track, m)
    else:
        var error = D64_INF
        var sign = _solved_step(p, row, l, g, error)
        if ct_stands(p, row, l, phase, sign, error, dadd(row[unsafe_offset=l.y + last], row[unsafe_offset=l.r + last]), m):
            _solved_tangent(row, l)
            ct_turned(p, phase, ct_dot(row, l.v, row, l.v, l.size), ct_dot(row, l.v, row, l.t, l.size), row[unsafe_offset=l.v + last], sign, m)
            var secant = D64_ZERO
            if ct_n(p, CH_SECANT) != 0:
                for i in range(l.size):  # small-loop(the unknowns)
                    var way = dsub(dadd(row[unsafe_offset=l.y + i], row[unsafe_offset=l.r + i]), row[unsafe_offset=l.x + i])
                    secant = dadd(secant, dmul(way, way))
            ct_goes_on(p, row, l, phase, sign, ddiv(row[unsafe_offset=l.v + last], m.span), secant, track, m)
    for i in range(l.size):  # small-loop(the unknowns)
        ct_moved(i, row, l, m, row, l.r, l.v, track, wide)
    if m.what & MV_KEEP != 0:
        var to = m.place * wide + 2 * l.size
        for i in range(ct_n(p, CH_E) * ct_n(p, CH_M)):  # small-loop(the matrix)
            track[unsafe_offset=to + i] = g[unsafe_offset=i]


@always_inline
def ct_left(u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """How many of the problems CT_RUN u .. go on."""
    var l = CtRow(p)
    var left = 0
    for k in range(u * CT_RUN, min((u + 1) * CT_RUN, ct_n(p, CH_ROWS))):  # small-loop(a run of the problems of a call: one word each)
        if ct_n(a, k * l.width + l.s + CS_PHASE) != CP_DONE:
            left += 1
    d0[unsafe_offset=u] = dfrom_int(left)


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
    for j in range(l.size):  # small-loop(the unknowns)
        row[unsafe_offset=l.a + (l.size - 1) * l.size + j] = row[unsafe_offset=l.d + j]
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
def _cut_at(row: TailsP, l: CtRow, at: D64, mut m: CtMove):
    """The next cut, and its point on the chord."""
    row[unsafe_offset=l.s + CS_AT] = at
    row[unsafe_offset=l.s + CS_ITER] = UInt64(0)
    m.what |= MV_AHEAD
    m.far = at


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
def ct_line(i: Int, row: TailsP, l: CtRow, one: TailsP, two: TailsP, length: D64):
    """Number i of a cut's vectors: the interval's first point, its tangent, and the chord's unit line to the second one."""
    row[unsafe_offset=l.x + i] = one[unsafe_offset=i]
    row[unsafe_offset=l.t + i] = one[unsafe_offset=l.size + i]
    row[unsafe_offset=l.d + i] = ddiv(dsub(two[unsafe_offset=i], one[unsafe_offset=i]), length)


@always_inline
def ct_cut_begins(p: TailsP, row: TailsP, l: CtRow, b: TailsP, c: TailsP, u: Int, length: D64, first: D64, second: D64, scale: D64, mut m: CtMove):
    """Found point u's own numbers and its first cut: first and second the test at the interval's ends. b: the branches' rows; c: the found points."""
    var s = l.s
    for j in range(ct_n(p, CH_K)):  # small-loop(args)
        row[unsafe_offset=l.q + j] = b[unsafe_offset=ct_n(c, 4 * u) * l.width + l.q + j]
    for k in range(CS_WORDS):  # small-loop(a row's numbers)
        row[unsafe_offset=s + k] = UInt64(0)
    row[unsafe_offset=s + CS_CODE] = UInt64(ct_n(c, 4 * u + 2))
    row[unsafe_offset=s + CS_TO] = length
    row[unsafe_offset=s + CS_SCALE] = scale
    row[unsafe_offset=s + CS_TEST_FROM] = first
    row[unsafe_offset=s + CS_TEST_TO] = second
    if not dlt(dmul(first, second), D64_ZERO):  # (no test to follow: the middle stands for the place)
        _cut_at(row, l, dmul(D64_HALF, length), m)
        return
    row[unsafe_offset=s + CS_PHASE] = UInt64(CP_RUN)
    _cut_at(row, l, _false_position(row, l), m)


@always_inline
def ct_interval(p: TailsP, a: TailsP, c: TailsP, u: Int) -> TailsP:
    """The first of the two points between which found point u lies; the other one is the next of the points a."""
    return a.unsafe_offset((ct_n(c, 4 * u) * ct_n(p, CH_POINTS) + ct_n(c, 4 * u + 1)) * ct_point(p))


@always_inline
def ct_bracket(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """a: the points; b: the branches' rows; c: the found points, four words each: the branch, the interval, what it is, a place."""
    var l = CtRow(p)
    var row = d0.unsafe_offset(u * l.width)
    var code = ct_n(c, 4 * u + 2)
    var one = ct_interval(p, a, c, u)
    var two = one.unsafe_offset(ct_point(p))
    var square = D64_ZERO
    for i in range(l.size):  # small-loop(the unknowns)
        var way = dsub(two[unsafe_offset=i], one[unsafe_offset=i])
        square = dadd(square, dmul(way, way))
    var length = dsqrt(square)
    for i in range(l.size):  # small-loop(the unknowns)
        ct_line(i, row, l, one, two, length)
    var first = D64_ZERO
    var second = D64_ZERO
    var scale = D64_ZERO
    if code == CE_FOLD:
        first = one[unsafe_offset=2 * l.size - 1]
        second = two[unsafe_offset=2 * l.size - 1]
    elif code == CE_BRANCH or code == CE_DOUBLE:
        var columns = ct_n(p, CH_M)
        var size = D64_ZERO
        var sign: Int
        var other: Int
        if code == CE_BRANCH:
            sign = _branching(row, l, one.unsafe_offset(2 * l.size), columns, scale)
            other = _branching(row, l, two.unsafe_offset(2 * l.size), columns, size)
        else:
            sign = _doubling(row, l, ct_n(p, CH_N), one.unsafe_offset(2 * l.size), columns, scale)
            other = _doubling(row, l, ct_n(p, CH_N), two.unsafe_offset(2 * l.size), columns, size)
        first = dfrom_int(sign)
        second = _signed(other, size, scale)
    var m = CtMove()
    ct_cut_begins(p, row, l, b, c, u, length, first, second, scale, m)
    for i in range(l.size):  # small-loop(the unknowns)
        ct_moved(i, row, l, m, row, l.r, l.v, row, 0)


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
def ct_cut_found(row: TailsP, l: CtRow):
    row[unsafe_offset=l.s + CS_FOUND] = UInt64(1)
    row[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_DONE)


@always_inline
def ct_cut_stands(p: TailsP, row: TailsP, l: CtRow, sign: Int, error: D64, mut m: CtMove) -> Bool:
    """What the correction of a cut says; True: the cut stands, and its test is asked (`ct_cut_next`)."""
    var s = l.s
    if sign != 0:
        m.what = MV_CORRECT
    var verdict = -1 if sign == 0 else _verdict(p, row, l, error)
    if verdict == 0:
        return False
    var tries = ct_n(row, s + CS_TRIES) + 1
    row[unsafe_offset=s + CS_TRIES] = UInt64(tries)
    if verdict > 0:
        return True
    if tries >= _CUTS:
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
    else:  # (towards the end that is known to stand)
        _cut_at(row, l, dmul(D64_HALF, dadd(row[unsafe_offset=s + CS_FROM], row[unsafe_offset=s + CS_AT])), m)
    return False


@always_inline
def ct_cut_next(p: TailsP, row: TailsP, l: CtRow, test: D64, length: D64, mut m: CtMove):
    """The interval cut by the sign of `test` at the cut that stands, and the next cut; length: of its unscaled tangent v, v . d = 1."""
    var s = l.s
    var at = row[unsafe_offset=s + CS_AT]
    var side = ct_n(row, s + CS_SIDE)
    var near = dmul(p[unsafe_offset=CH_NEAR], dadd(D64_ONE, dabs(at)))
    if deq(test, D64_ZERO):
        ct_cut_found(row, l)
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
        ct_cut_found(row, l)
        return
    if ct_n(row, s + CS_TRIES) >= _CUTS:
        row[unsafe_offset=s + CS_PHASE] = UInt64(CP_DONE)
        return
    _cut_at(row, l, next, m)
    if dlt(length, _TEN):  # (near a branch point the line may lean along the other branch: there the cut starts on the chord)
        m.what = (m.what & ~MV_AHEAD) | MV_SHIFT
        m.far = moved


@always_inline
def ct_locate(u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """a: the systems; d0: the found points' rows."""
    var l = CtRow(p)
    var s = l.s
    var row = d0.unsafe_offset(u * l.width)
    if ct_n(row, s + CS_PHASE) == CP_DONE:
        return
    var g = a.unsafe_offset(u * ct_system(p))
    var error = D64_INF
    var sign = _solved_step(p, row, l, g, error)
    if sign == 0 and _small(p, g):
        ct_cut_found(row, l)
        return
    var m = CtMove()
    if ct_cut_stands(p, row, l, sign, error, m):
        _solved_tangent(row, l)
        var code = ct_n(row, s + CS_CODE)
        var length = dsqrt(ct_dot(row, l.v, row, l.v, l.size))
        var test = ddiv(row[unsafe_offset=l.v + l.size - 1], length)
        if code == CE_BRANCH:
            test = _signed(sign, lu_size(row, l.a, l.size), row[unsafe_offset=s + CS_SCALE])
        elif code == CE_DOUBLE:
            var size = D64_ZERO
            var other = _doubling(row, l, ct_n(p, CH_N), g, ct_n(p, CH_M), size)
            test = _signed(other, size, row[unsafe_offset=s + CS_SCALE])
        ct_cut_next(p, row, l, test, length, m)
    for i in range(l.size):  # small-loop(the unknowns)
        ct_moved(i, row, l, m, row, l.r, l.v, row, 0)


# ---------------------------------------------------------------- the defining system


@always_inline
def ct_pair(b: TailsP, at: Int, n: Int, mut re: D64, mut im: D64) -> Bool:
    """Of the n eigenvalues from number `at` of b on, two float64 each, the one above the real line that is nearest to the imaginary axis."""
    var found = False
    for i in range(n):  # small-loop(the eigenvalues)
        var x = b[unsafe_offset=2 * (at + i)]
        var y = b[unsafe_offset=2 * (at + i) + 1]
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
    for i in range(l.size):  # small-loop(the unknowns)
        row[unsafe_offset=l.x + i] = row[unsafe_offset=l.y + i]
        row[unsafe_offset=l.z + i] = row[unsafe_offset=l.y + i]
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
        var part = ct_part(row[unsafe_offset=l.r + i], x)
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
