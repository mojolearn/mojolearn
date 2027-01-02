# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT IS SAID OF THE POINTS OF A BRANCH: their stability and what lies between one and the next; and the answers' words. One unit of each step
(continuation/words.mojo); the numbers of a bifurcation are continuation/cells_form.mojo's.

STABILITY. An equilibrium's eigenvalues are those of J, an orbit's multipliers those of its monodromy matrix M; linalg.eigvals makes them, of all the
points in one call (CT_STACK lays the matrices out). A direction is unstable where the real part, or for an orbit the size less 1, is above a bound b,
stable where it is below -b, and UNDECIDED between: there the number's own error has as much to say as the number. Two errors: the matrix A is that of a
point known to tol, of 1 and its size, and so within about tol (1 + |A|) of the true one, |A| the root of its squares' sum (an orbit's tol is 4 rtol at
the least, what its integration is good to: continuation/ask.mojo); and the eigenvalues that float64 rotations answer are those of a matrix within
n eps |A| of A, eps = 2^-52 (lane S10e; of a large state sparse.linalg.eigs answers, in float32: continuation/large.mojo). So b = tol_stability + tol + (n eps + tol) |A|. An eigenvalue whose vectors lean on each other moves by more:
tol_stability is for what the caller knows of that.

AN ORBIT'S OWN MULTIPLIER is 1 and says nothing. It is known by its direction, not by its value: M F = F with F = f(u), the orbit's velocity at the point,
which is the derivative of the return in the period. With q = F / |F| and P = I - q q', P M P has the other multipliers of M, as they act across the
orbit, and a 0 in the place of its own; that matrix is laid out. Its own one is answered as q' M q. A point whose whole way |F| T is within the
correction's tolerance is an equilibrium from which orbits are born: no direction is its own there, and M is laid out whole.

BETWEEN TWO POINTS. The sign of the bordered determinant changes: a branch point. Else the tangent's last number does: a fold. The unstable directions
change by two more than that one explains, AND the complex pairs do, in their number or in how many are unstable: a Hopf point; two real eigenvalues
that pass 0 beside a pair that stands still are none. Of orbits the count of multipliers below -1 changes by an odd number: the period doubles.

No state, no allocation, no launch."""
from continuation.cells_step import ct_pair
from continuation.words import (
    CE_BRANCH, CE_DOUBLE, CE_FOLD, CE_HOPF, CH_M, CH_N, CH_NEV, CH_POINTS, CH_ROUND, CH_ROWS, CH_STABLE, CH_TOL, CH_Y, CS_COUNT, CtRow, ct_n, ct_point,
    ct_system,
)
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsqrt, dsub, dw,
)
from core.words_up import TailsP

comptime _TWO_PI = dw(6.283185307179586)

#: where CT_STACK reads, and what it lays out
comptime STACK_STATES = 0  # the points of branches of equilibria
comptime STACK_ORBITS = 1  # of orbits: M across its own motion
comptime STACK_SYSTEMS = 2  # the systems themselves: J at each problem's point


@always_inline
def _there(p: TailsP, rows: TailsP, point: Int) -> Bool:
    """Whether the branch has that place: `point` counts the places of all branches, CH_POINTS each."""
    var points = ct_n(p, CH_POINTS)
    var branch = point // points
    var l = CtRow(p)
    return branch < ct_n(p, CH_ROWS) and point - branch * points < ct_n(rows, branch * l.width + l.s + CS_COUNT)


@always_inline
def ct_flow_width(n: Int) -> Int:
    """The numbers of CT_FLOW a point: q; q' D and D q, D = M - I; and q' D q."""
    return 3 * n + 1


@always_inline
def _entry[KIND: Int](e: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP) -> D64:
    """Number e of the stack; 0 where there is no point, or no finite number."""
    var n = ct_n(p, CH_N)
    var point = e // (n * n)
    var place = e - point * n * n
    var i = place // n
    var j = place - i * n
    var wide = ct_n(p, CH_M)
    var value = D64_ZERO
    comptime if KIND == STACK_SYSTEMS:
        if point < ct_n(p, CH_ROWS):
            value = a[unsafe_offset=point * ct_system(p) + i * wide + j]
    else:
        if _there(p, b, point):
            value = a[unsafe_offset=point * ct_point(p) + 2 * ct_n(p, CH_Y) + i * wide + j]
            comptime if KIND == STACK_ORBITS:  # P (I + D) P = I + D - q (q' D) - (D q) q' + (q' D q - 1) q q'
                var q = c.unsafe_offset(point * ct_flow_width(n))
                value = dsub(value, dmul(q[unsafe_offset=i], q[unsafe_offset=n + j]))
                value = dsub(value, dmul(q[unsafe_offset=2 * n + i], q[unsafe_offset=j]))
                value = dadd(value, dmul(dsub(q[unsafe_offset=3 * n], D64_ONE), dmul(q[unsafe_offset=i], q[unsafe_offset=j])))
                if i == j:
                    value = dadd(value, D64_ONE)
    return value if dlt(dabs(value), D64_INF) else D64_ZERO


@always_inline
def ct_stack[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """a: the points, or the systems; b: the branches' rows; c: of orbits CT_FLOW's."""
    d0[unsafe_offset=u] = _entry[KIND](u, p, a, b, c)


@always_inline
def ct_bound_of(p: TailsP, square: D64) -> D64:
    """b of a matrix whose squares add to `square`."""
    return dadd(p[unsafe_offset=CH_STABLE], dmul(p[unsafe_offset=CH_ROUND], dsqrt(square)))


@always_inline
def ct_bound(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """a: the points of branches of equilibria; b: the rows."""
    d0[unsafe_offset=u] = D64_ZERO
    if not _there(p, b, u):
        return
    var n = ct_n(p, CH_N)
    var wide = ct_n(p, CH_M)
    var j_at = a.unsafe_offset(u * ct_point(p) + 2 * ct_n(p, CH_Y))
    var square = D64_ZERO
    for i in range(n):  # small-loop(the states)
        for j in range(n):  # small-loop(the states)
            square = dadd(square, dmul(j_at[unsafe_offset=i * wide + j], j_at[unsafe_offset=i * wide + j]))
    d0[unsafe_offset=u] = ct_bound_of(p, square)


@always_inline
def ct_flow(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """a: the points of orbits; b: the rows; d0: `ct_flow_width` numbers a point; d1: its bound."""
    var n = ct_n(p, CH_N)
    var q = d0.unsafe_offset(u * ct_flow_width(n))
    for i in range(ct_flow_width(n)):  # small-loop(a row)
        q[unsafe_offset=i] = D64_ZERO
    d1[unsafe_offset=u] = D64_ZERO
    if not _there(p, b, u):
        return
    var wide = ct_n(p, CH_M)
    var at = a.unsafe_offset(u * ct_point(p))
    var less = at.unsafe_offset(2 * ct_n(p, CH_Y))
    var square = D64_ZERO
    var speed = D64_ZERO
    var away = D64_ZERO
    for i in range(n):  # small-loop(the states; column n is the period's: f at the point)
        for j in range(n):  # small-loop(the states)
            var x = less[unsafe_offset=i * wide + j]
            if i == j:
                x = dadd(x, D64_ONE)
            square = dadd(square, dmul(x, x))
        speed = dadd(speed, dmul(less[unsafe_offset=i * wide + n], less[unsafe_offset=i * wide + n]))
        away = dadd(away, dmul(at[unsafe_offset=i], at[unsafe_offset=i]))
    d1[unsafe_offset=u] = ct_bound_of(p, square)
    speed = dsqrt(speed)
    if not dgt(dmul(speed, at[unsafe_offset=n]), dmul(p[unsafe_offset=CH_TOL], dadd(D64_ONE, dsqrt(away)))):
        return
    for i in range(n):  # small-loop(the states)
        q[unsafe_offset=i] = ddiv(less[unsafe_offset=i * wide + n], speed)
    for i in range(n):  # small-loop(the states)
        for j in range(n):  # small-loop(the states)
            var x = less[unsafe_offset=i * wide + j]
            q[unsafe_offset=n + j] = dadd(q[unsafe_offset=n + j], dmul(q[unsafe_offset=i], x))
            q[unsafe_offset=2 * n + i] = dadd(q[unsafe_offset=2 * n + i], dmul(x, q[unsafe_offset=j]))
    for i in range(n):  # small-loop(the states)
        q[unsafe_offset=3 * n] = dadd(q[unsafe_offset=3 * n], dmul(q[unsafe_offset=i], q[unsafe_offset=2 * n + i]))


struct CtCensus(ImplicitlyCopyable, Movable):
    """The eigenvalues of a point, counted."""
    var known: Bool
    var unstable: Int
    var undecided: Int
    var turned: Int     # of an orbit's unstable ones the real ones below -1
    var pairs: Int      # of an equilibrium's the complex pairs, and the unstable ones of them
    var unstable_pairs: Int

    @always_inline
    def __init__(out self):
        self.known = True
        self.unstable = 0
        self.undecided = 0
        self.turned = 0
        self.pairs = 0
        self.unstable_pairs = 0


@always_inline
def ct_census[ORBIT: Bool](p: TailsP, b: TailsP, point: Int, bound: D64) -> CtCensus:
    """b: the eigenvalues. Not known: they did not converge."""
    var n = ct_n(p, CH_NEV)
    var found = CtCensus()
    for i in range(n):  # small-loop(the eigenvalues)
        var x = b[unsafe_offset=2 * (point * n + i)]
        var y = b[unsafe_offset=2 * (point * n + i) + 1]
        if not deq(x, x):
            found.known = False
            return found
        var past = x
        comptime if ORBIT:
            past = dsub(dsqrt(dadd(dmul(x, x), dmul(y, y))), D64_ONE)
        var over = dgt(past, bound)
        if over:
            found.unstable += 1
        elif not dlt(past, dneg(bound)):
            found.undecided += 1
        comptime if ORBIT:
            if over and deq(y, D64_ZERO) and dlt(x, D64_ZERO):
                found.turned += 1
        else:
            if dgt(y, D64_ZERO):
                found.pairs += 1
                if over:
                    found.unstable_pairs += 1
    return found


@always_inline
def ct_count[ORBIT: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """a: the points' bounds; b: the eigenvalues; c: the branches' rows. -1 where the branch has no such point, or no eigenvalues there."""
    d0[unsafe_offset=u] = ~UInt64(0)
    d1[unsafe_offset=u] = ~UInt64(0)
    if _there(p, c, u):
        var found = ct_census[ORBIT](p, b, u, a[unsafe_offset=u])
        if found.known:
            d0[unsafe_offset=u] = UInt64(found.unstable)
            d1[unsafe_offset=u] = UInt64(found.undecided)


@always_inline
def ct_event[ORBIT: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Interval u mod (points - 1) of branch u // (points - 1). a: the points; b: the eigenvalues; c: the branches' rows; d1: the points' bounds, read."""
    var l = CtRow(p)
    var points = ct_n(p, CH_POINTS)
    var branch = u // (points - 1)
    var place = u - branch * (points - 1)
    d0[unsafe_offset=u] = D64_ZERO
    if place + 1 >= ct_n(c, branch * l.width + l.s + CS_COUNT):
        return
    var wide = ct_point(p)
    var point = branch * points + place
    var one = a.unsafe_offset(point * wide)
    var two = one.unsafe_offset(wide)
    var found = 0
    if dlt(dmul(one[unsafe_offset=wide - 1], two[unsafe_offset=wide - 1]), D64_ZERO):
        found = CE_BRANCH
    elif dlt(dmul(one[unsafe_offset=2 * l.size - 1], two[unsafe_offset=2 * l.size - 1]), D64_ZERO):
        found = CE_FOLD
    var now = ct_census[ORBIT](p, b, point, d1[unsafe_offset=point])
    var then = ct_census[ORBIT](p, b, point + 1, d1[unsafe_offset=point + 1])
    if now.known and then.known:
        comptime if ORBIT:
            if (now.turned + then.turned) % 2 == 1:
                found += CE_DOUBLE
        else:
            var jump = now.unstable - then.unstable if now.unstable > then.unstable else then.unstable - now.unstable
            var turning = now.pairs != then.pairs or now.unstable_pairs != then.unstable_pairs
            if jump - (1 if found != 0 else 0) >= 2 and turning:
                found += CE_HOPF
    d0[unsafe_offset=u] = dfrom_int(found)


@always_inline
def ct_part_of[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Number u of an answer of c[1] numbers a point, out of the points from place c[0] on; no number past a branch's own points. KIND 1: a
    frequency as its period."""
    var wide = ct_n(c, 1)
    var point = u // wide
    if not _there(p, b, point):
        d0[unsafe_offset=u] = D64_NAN
        return
    var value = a[unsafe_offset=point * ct_point(p) + ct_n(c, 0) + u - point * wide]
    comptime if KIND == 1:
        value = ddiv(_TWO_PI, value)
    d0[unsafe_offset=u] = value


@always_inline
def ct_spectrum[ORBIT: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Eigenvalue u: its two parts as float64 numbers. a: the eigenvalues; b: the branches' rows; c: of orbits CT_FLOW's, whose own multiplier stands in
    the place of the 0 that the matrix has for it, the least of all."""
    var n = ct_n(p, CH_NEV)
    var point = u // n
    d0[unsafe_offset=u] = D64_NAN
    d1[unsafe_offset=u] = D64_NAN
    if not _there(p, b, point):
        return
    d0[unsafe_offset=u] = a[unsafe_offset=2 * u]
    d1[unsafe_offset=u] = a[unsafe_offset=2 * u + 1]
    comptime if ORBIT:
        var q = c.unsafe_offset(point * ct_flow_width(n))
        var own = -1
        var least = D64_INF
        var moves = False
        for i in range(n):  # small-loop(the multipliers)
            var x = a[unsafe_offset=2 * (point * n + i)]
            var y = a[unsafe_offset=2 * (point * n + i) + 1]
            var size = dadd(dmul(x, x), dmul(y, y))
            if dlt(size, least):
                least = size
                own = i
            moves = moves or not deq(q[unsafe_offset=i], D64_ZERO)
        if moves and own == u - point * n:
            d0[unsafe_offset=u] = dadd(D64_ONE, q[unsafe_offset=3 * n])
            d1[unsafe_offset=u] = D64_ZERO


@always_inline
def ct_take[KIND: Int](u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Number u of an answer: runs of p[2] numbers, the first at p[0], p[1] apart. KIND 1: a frequency as its period."""
    var wide = ct_n(p, 2)
    var run = u // wide
    var value = a[unsafe_offset=ct_n(p, 0) + run * ct_n(p, 1) + u - run * wide]
    comptime if KIND == 1:
        value = ddiv(_TWO_PI, value)
    d0[unsafe_offset=u] = value


@always_inline
def ct_guess(u: Int, p: TailsP, b: TailsP, d0: TailsP):
    """The frequency a Hopf point is searched from: the pair of J's eigenvalues nearest to the axis; no number where all are real."""
    var l = CtRow(p)
    var n = ct_n(p, CH_N)
    var re = D64_ZERO
    var im = D64_NAN
    _ = ct_pair(b, u * n, n, re, im)
    d0[unsafe_offset=u * l.width + l.y + n] = im
