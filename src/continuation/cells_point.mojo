# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT IS SAID OF THE POINTS OF A BRANCH: their stability and what lies between one and the next; and the answers' words. One unit of each step
(continuation/words.mojo); the numbers of a bifurcation are continuation/cells_form.mojo's.

STABILITY. An equilibrium's eigenvalues are those of J, an orbit's multipliers those of its monodromy matrix M; linalg.eigvals makes them, of all the
points in one call (CT_STACK lays the matrices out). A direction is unstable where the real part, or for an orbit the size less 1, is above
`stability_tol`; of an orbit's multipliers the one nearest to 1, its own motion's, is left out.

BETWEEN TWO POINTS. The sign of the bordered determinant changes: a branch point. Else the tangent's last number does: a fold. The unstable directions
change by two more than that one explains, a complex pair beside the axis: a Hopf point. Of orbits the count of multipliers below -1 changes by an odd
number: the period doubles.

No state, no allocation, no launch."""
from continuation.cells_step import ct_pair
from continuation.cells_system import ct_given, ct_half, ct_halves
from continuation.words import (
    CE_BRANCH, CE_DOUBLE, CE_FOLD, CE_HOPF, CH_FREE, CH_K, CH_M, CH_N, CH_NEV, CH_POINTS, CH_ROWS, CH_STABLE, CH_Y, CS_COUNT, CtRow, ct_n, ct_point, ct_system,
)
from core.d64_words import D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsub, dw
from core.words_up import TailsP
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_load_inputs, um_ref
from usermodel.words import UH_OUT, UH_SLOTS

comptime _TWO_PI = dw(6.283185307179586)

#: where CT_STACK reads, and what it lays out
comptime STACK_STATES = 0  # the points of branches of equilibria
comptime STACK_ORBITS = 1  # of orbits: M
comptime STACK_SYSTEMS = 2  # the systems themselves: J at each problem's point


@always_inline
def _entry[KIND: Int](e: Int, p: TailsP, a: TailsP, b: TailsP) -> D64:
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
        var points = ct_n(p, CH_POINTS)
        var branch = point // points
        var l = CtRow(p)
        if branch < ct_n(p, CH_ROWS) and point - branch * points < ct_n(b, branch * l.width + l.s + CS_COUNT):
            value = a[unsafe_offset=point * ct_point(p) + 2 * ct_n(p, CH_Y) + i * wide + j]
            comptime if KIND == STACK_ORBITS:
                if i == j:
                    value = dadd(value, D64_ONE)
    return value if dlt(dabs(value), D64_INF) else D64_ZERO


@always_inline
def ct_stack[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """a: the points, or the systems; b: the branches' rows."""
    d0[unsafe_offset=u] = ct_halves(_entry[KIND](2 * u, p, a, b), _entry[KIND](2 * u + 1, p, a, b))


@always_inline
def _unstable[ORBIT: Bool](p: TailsP, b: TailsP, point: Int, mut turned: Int) -> Int:
    """Of the eigenvalues of a point how many are past the axis; `turned`: how many of an orbit's are real and below -1."""
    var n = ct_n(p, CH_NEV)
    var tol = p[unsafe_offset=CH_STABLE]
    var count = 0
    turned = 0
    comptime if ORBIT:
        var own = 0
        var least = D64_INF
        for i in range(n):  # small-loop(the multipliers)
            var x = dsub(ct_half(b, 2 * (point * n + i)), D64_ONE)
            var y = ct_half(b, 2 * (point * n + i) + 1)
            var away = dadd(dmul(x, x), dmul(y, y))
            if dlt(away, least):
                least = away
                own = i
        var edge = dadd(D64_ONE, tol)
        for i in range(n):  # small-loop(the multipliers)
            var x = ct_half(b, 2 * (point * n + i))
            var y = ct_half(b, 2 * (point * n + i) + 1)
            if i != own and dgt(dadd(dmul(x, x), dmul(y, y)), dmul(edge, edge)):
                count += 1
                if deq(y, D64_ZERO) and dlt(x, D64_ZERO):
                    turned += 1
    else:
        for i in range(n):  # small-loop(the eigenvalues)
            if dgt(ct_half(b, 2 * (point * n + i)), tol):
                count += 1
    return count


@always_inline
def ct_count[ORBIT: Bool](u: Int, p: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """b: the eigenvalues; c: the branches' rows. -1 where the branch has no such point."""
    var l = CtRow(p)
    var points = ct_n(p, CH_POINTS)
    var branch = u // points
    var turned = 0
    if u - branch * points < ct_n(c, branch * l.width + l.s + CS_COUNT):
        d0[unsafe_offset=u] = UInt64(_unstable[ORBIT](p, b, u, turned))
    else:
        d0[unsafe_offset=u] = ~UInt64(0)


@always_inline
def ct_event[ORBIT: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Interval u mod (points - 1) of branch u // (points - 1). a: the points; b: the eigenvalues; c: the branches' rows."""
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
    var turned = 0
    var turned_then = 0
    var now = _unstable[ORBIT](p, b, point, turned)
    var then = _unstable[ORBIT](p, b, point + 1, turned_then)
    comptime if ORBIT:
        if (turned + turned_then) % 2 == 1:
            found += CE_DOUBLE
    else:
        var jump = now - then if now > then else then - now
        if jump - (1 if found != 0 else 0) >= 2:
            var n = ct_n(p, CH_NEV)
            var re = D64_ZERO
            var im = D64_ZERO
            if ct_pair(b, point * n, n, re, im) or ct_pair(b, (point + 1) * n, n, re, im):
                found += CE_HOPF
    d0[unsafe_offset=u] = dfrom_int(found)


@always_inline
def ct_part[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Number u of an answer of c[1] numbers a point, out of the points from place c[0] on; no number past a branch's own points. KIND 1: a
    frequency as its period."""
    var l = CtRow(p)
    var wide = ct_n(c, 1)
    var point = u // wide
    var points = ct_n(p, CH_POINTS)
    var branch = point // points
    if point - branch * points >= ct_n(b, branch * l.width + l.s + CS_COUNT):
        d0[unsafe_offset=u] = D64_NAN
        return
    var value = a[unsafe_offset=point * ct_point(p) + ct_n(c, 0) + u - point * wide]
    comptime if KIND == 1:
        value = ddiv(_TWO_PI, value)
    d0[unsafe_offset=u] = value


@always_inline
def ct_spectrum(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """Eigenvalue u: its two parts as float64 numbers. a: the eigenvalues; b: the branches' rows."""
    var l = CtRow(p)
    var point = u // ct_n(p, CH_NEV)
    var points = ct_n(p, CH_POINTS)
    var branch = point // points
    var there = point - branch * points < ct_n(b, branch * l.width + l.s + CS_COUNT)
    d0[unsafe_offset=u] = ct_half(a, 2 * u) if there else D64_NAN
    d1[unsafe_offset=u] = ct_half(a, 2 * u + 1) if there else D64_NAN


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


# ---------------------------------------------------------------- one branch of a large state (continuation/large.mojo)


@always_inline
def ct_large(p: TailsP, a: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """f at the problem's point and its slope in the parameter, n numbers each."""
    var n = ct_n(p, CH_N)
    var l = CtRow(p)
    var slots = um_header[DType.uint64](c, UH_SLOTS)
    var flat = 2 * slots
    ct_given(p, a, l, l.y, d1, flat)
    um_load_inputs[DType.uint64](c, d1, d1.unsafe_offset(flat))
    um_forward[DType.uint64](c, d1)
    var values = um_ref[DType.uint64](c, d1, um_header[DType.uint64](c, UH_OUT))
    for i in range(n):  # small-loop(the states)
        d0[unsafe_offset=i] = values[unsafe_offset=i]
    um_jacobian_column[DType.uint64](c, d1, d1.unsafe_offset(slots), 1 + n + ct_n(p, CH_FREE), d0.unsafe_offset(n))


@always_inline
def ct_narrow[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Word u of an array as float32, two a word. KIND 0: p[0] numbers of a from place p[1] on. Else the state and args as the operator of J takes
    them, the parameter in its place, p the run's numbers and b the problem's row: KIND 1 at its point now, KIND 2 at point c[0] of the branch a."""
    var x = D64_ZERO
    var y = D64_ZERO
    comptime if KIND == 0:
        x = a[unsafe_offset=ct_n(p, 1) + 2 * u]
        if 2 * u + 1 < ct_n(p, 0):
            y = a[unsafe_offset=ct_n(p, 1) + 2 * u + 1]
    elif KIND == 1:
        x = _of_state(2 * u, p, b, CtRow(p).y, b)
        y = _of_state(2 * u + 1, p, b, CtRow(p).y, b)
    else:
        x = _of_state(2 * u, p, a, ct_n(c, 0) * ct_point(p), b)
        y = _of_state(2 * u + 1, p, a, ct_n(c, 0) * ct_point(p), b)
    d0[unsafe_offset=u] = ct_halves(x, y)


@always_inline
def _of_state(i: Int, p: TailsP, a: TailsP, at: Int, b: TailsP) -> D64:
    """Number i of (the state, args): the unknowns at a[at ..], the numbers of args that stand in the row b."""
    var n = ct_n(p, CH_N)
    if i < n:
        return a[unsafe_offset=at + i]
    if i - n == ct_n(p, CH_FREE):
        return a[unsafe_offset=at + n]
    return b[unsafe_offset=CtRow(p).q + i - n] if i - n < ct_n(p, CH_K) else D64_ZERO


@always_inline
def ct_join(p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """The bordered system by blocks: with J x = f (b) and J y = f_p (c), both float32, the step is (- x - s y, s) and the tangent (- y, 1) over
    d . (- y, 1), where s puts the point on the plane of the constraint. a: the problem's row."""
    var n = ct_n(p, CH_N)
    var l = CtRow(p)
    var beside = D64_ZERO
    var through = D64_ZERO
    var lean = a[unsafe_offset=l.d + n]
    for i in range(n):  # small-loop(the states)
        var d = a[unsafe_offset=l.d + i]
        beside = dadd(beside, dmul(d, dsub(a[unsafe_offset=l.y + i], a[unsafe_offset=l.z + i])))
        through = dadd(through, dmul(d, ct_half(b, i)))
        lean = dsub(lean, dmul(d, ct_half(c, i)))
    beside = dadd(beside, dmul(a[unsafe_offset=l.d + n], dsub(a[unsafe_offset=l.y + n], a[unsafe_offset=l.z + n])))
    var step = ddiv(dsub(through, beside), lean)
    for i in range(n):  # small-loop(the states)
        d0[unsafe_offset=i] = dneg(dadd(ct_half(b, i), dmul(step, ct_half(c, i))))
        d0[unsafe_offset=n + 1 + i] = dneg(ddiv(ct_half(c, i), lean))
    d0[unsafe_offset=n] = step
    d0[unsafe_offset=2 * n + 1] = ddiv(D64_ONE, lean)
