# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE BRANCH OF A LARGE STATE, A THREAD A NUMBER OF IT: the steps of continuation/large.mojo. What follows from a correction and how a vector moves are
continuation/cells_step.mojo's own bodies; here they are fed by sums over the state, each cut in runs of CT_RUN numbers, a thread a run, whose sums one
thread adds in order. How a sum is cut depends on how many numbers it has, so its value is the same on every column.

f AND ITS SLOPES are the stages of f's program in 64-bit words (usermodel/stages.mojo), a thread an element of what a stage writes: the element of the
value (usermodel/eval.mojo `um_forward_element`) and of its tangent (usermodel/tangent_element.mojo). The program's inputs are its first slots, in order.

THE BORDERED SYSTEM BY BLOCKS: with J x = f and J y = f_p, both float32, the step is (- x - s y, s) and the tangent (- y, 1) over d . (- y, 1), where s
puts the point on the plane of the constraint.

HOW LARGE J IS, for the bound of an eigenvalue (continuation/cells_point.mojo STABILITY), is read off one product with it: for a vector z of signs 1 and
-1 drawn from the numbers' places, |J z|^2 has the mean |J|^2 over the draws, and |J z| / sqrt(n) is what a row of J measures on the average.

No state, no allocation, no launch."""
from continuation.cells_point import ct_bound_of
from continuation.cells_step import (
    MV_TAKEN, CtMove, ct_cut_begins, ct_cut_next, ct_cut_stands, ct_goes_on, ct_interval, ct_line, ct_moved, ct_pair, ct_part, ct_stands, ct_turned,
)
from continuation.cells_system import ct_half, ct_halves
from continuation.words import (
    CE_FOLD, CE_HOPF, CH_FREE, CH_K, CH_N, CH_NEV, CP_ASK, CP_DONE, CP_GIVEN, CP_RUN, CS_CODE, CS_PHASE, CS_SCALE, CS_TO, CT_RUN, CtRow, ct_n,
    ct_point, ct_runs,
)
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_int, dlt, dmax, dmul, dneg, dsqrt, dsub
from core.splitmix64 import splitmix64
from core.words_up import TailsP
from usermodel.eval import _reduce_one, um_forward_element, um_header, um_ref, um_sum_terms
from usermodel.stages import UM_RUN
from usermodel.tangent_element import um_tangent_element, um_tangent_terms
from usermodel.words import UH_OUT

# ---- what CT_LOAD lays into the program's inputs
comptime LOAD_NOW = 0    # the problem's point now, of the row b
comptime LOAD_POINT = 1  # point c[0] of the branch a, whose row is b
comptime LOAD_SLOPE = 2  # the direction of the parameter
comptime LOAD_SIGNS = 3  # a direction of the states, of signs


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
def ct_load[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Input u of f: t, the state, args."""
    var n = ct_n(p, CH_N)
    var value = D64_ZERO
    comptime if KIND == LOAD_SLOPE:
        value = D64_ONE if u == 1 + n + ct_n(p, CH_FREE) else D64_ZERO
    elif KIND == LOAD_SIGNS:
        if u >= 1 and u <= n:
            value = D64_ONE if splitmix64(UInt64(u)) >> UInt64(63) == UInt64(0) else dneg(D64_ONE)
    elif KIND == LOAD_POINT:
        value = _of_state(u - 1, p, a, ct_n(c, 0) * ct_point(p), b) if u > 0 else D64_ZERO
    else:
        comptime assert KIND == LOAD_NOW, "continuation/cells_large.mojo: unknown inputs"
        value = _of_state(u - 1, p, b, CtRow(p).y, b) if u > 0 else D64_ZERO
    d0[unsafe_offset=u] = value


@always_inline
def ct_stage[TANGENT: Bool](u: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP):
    """Element u of each of the p[1] instructions from p[0] on: each reads this thread's own elements of the ones before. c: the plan; a: the values, for a
    tangent; d0: the values, or the tangents."""
    for s in range(ct_n(p, 0), ct_n(p, 0) + ct_n(p, 1)):  # small-loop(a stage's instructions)
        comptime if TANGENT:
            um_tangent_element[DType.uint64](c, a, d0, s, u)
        else:
            um_forward_element[DType.uint64](c, d0, s, u)


@always_inline
def ct_terms[TANGENT: Bool](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Run u mod p[1] of the p[2] terms of element u / p[1] of instruction p[0]. a: the values; b: the tangents."""
    var runs = ct_n(p, 1)
    var e = u // runs
    var first = (u - e * runs) * UM_RUN
    var count = min(UM_RUN, ct_n(p, 2) - first)
    comptime if TANGENT:
        d0[unsafe_offset=u] = um_tangent_terms[DType.uint64](c, a, b, ct_n(p, 0), e, first, count)
    else:
        d0[unsafe_offset=u] = um_sum_terms[DType.uint64](c, a, ct_n(p, 0), e, first, count)


@always_inline
def ct_meet(u: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Run u mod p[1] of the p[2] sums that element u / p[1] has from a[p[0]] on, into d0 from p[3] on."""
    var runs = ct_n(p, 1)
    var terms = ct_n(p, 2)
    var e = u // runs
    var first = (u - e * runs) * UM_RUN
    d0[unsafe_offset=ct_n(p, 3) + u] = _reduce_one[DType.uint64](a, ct_n(p, 0) + e * terms + first, 1, min(UM_RUN, terms - first))


@always_inline
def _answered[TANGENT: Bool](i: Int, a: TailsP, c: TailsP) -> D64:
    """Number i of f, a the values, or of its slope, a the tangents: a constant's is 0."""
    var at = um_header[DType.uint64](c, UH_OUT)
    comptime if TANGENT:
        return a[unsafe_offset=at + i] if at >= 0 else D64_ZERO
    else:
        return um_ref[DType.uint64](c, a, at)[unsafe_offset=i]


@always_inline
def ct_answer[TANGENT: Bool](u: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP):
    var n = ct_n(p, CH_N)
    var low = _answered[TANGENT](2 * u, a, c)
    var high = _answered[TANGENT](2 * u + 1, a, c) if 2 * u + 1 < n else D64_ZERO
    d0[unsafe_offset=u] = ct_halves(low, high)


@always_inline
def ct_narrow[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Word u of (the state, args) as the operator of J takes them: LOAD_NOW or LOAD_POINT."""
    comptime if KIND == LOAD_POINT:
        var at = ct_n(c, 0) * ct_point(p)
        d0[unsafe_offset=u] = ct_halves(_of_state(2 * u, p, a, at, b), _of_state(2 * u + 1, p, a, at, b))
    else:
        comptime assert KIND == LOAD_NOW, "continuation/cells_large.mojo: unknown point"
        var at = CtRow(p).y
        d0[unsafe_offset=u] = ct_halves(_of_state(2 * u, p, b, at, b), _of_state(2 * u + 1, p, b, at, b))


# ---------------------------------------------------------------- the bordered system


@always_inline
def ct_join_sums(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Run u of d . (y - z), and over the states of d . x and d . y: three numbers a run. a: the problem's row; b: x; c: y."""
    var n = ct_n(p, CH_N)
    var l = CtRow(p)
    var beside = D64_ZERO
    var through = D64_ZERO
    var lean = D64_ZERO
    for i in range(u * CT_RUN, min((u + 1) * CT_RUN, n + 1)):  # small-loop(a run)
        var d = a[unsafe_offset=l.d + i]
        beside = dadd(beside, dmul(d, dsub(a[unsafe_offset=l.y + i], a[unsafe_offset=l.z + i])))
        if i < n:
            through = dadd(through, dmul(d, ct_half(b, i)))
            lean = dadd(lean, dmul(d, ct_half(c, i)))
    d0[unsafe_offset=3 * u] = beside
    d0[unsafe_offset=3 * u + 1] = through
    d0[unsafe_offset=3 * u + 2] = lean


@always_inline
def ct_join_meet(p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """s and d . (- y, 1) behind the two vectors d0. a: the problem's row; b: the runs."""
    var n = ct_n(p, CH_N)
    var beside = D64_ZERO
    var through = D64_ZERO
    var lean = D64_ZERO
    for k in range(ct_runs(n + 1)):  # small-loop(the runs)
        beside = dadd(beside, b[unsafe_offset=3 * k])
        through = dadd(through, b[unsafe_offset=3 * k + 1])
        lean = dadd(lean, b[unsafe_offset=3 * k + 2])
    lean = dsub(a[unsafe_offset=CtRow(p).d + n], lean)
    d0[unsafe_offset=2 * n + 2] = ddiv(dsub(through, beside), lean)
    d0[unsafe_offset=2 * n + 3] = lean


@always_inline
def ct_join(i: Int, p: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Number i of the step and of the tangent. b: x; c: y; d0: the two vectors, and what CT_JOIN_MEET left behind them."""
    var n = ct_n(p, CH_N)
    var step = d0[unsafe_offset=2 * n + 2]
    var lean = d0[unsafe_offset=2 * n + 3]
    if i == n:
        d0[unsafe_offset=n] = step
        d0[unsafe_offset=2 * n + 1] = ddiv(D64_ONE, lean)
        return
    d0[unsafe_offset=i] = dneg(dadd(ct_half(b, i), dmul(step, ct_half(c, i))))
    d0[unsafe_offset=n + 1 + i] = dneg(ddiv(ct_half(c, i), lean))


# ---------------------------------------------------------------- what follows from a correction


@always_inline
def ct_seen(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Run u of four numbers: the largest relative part of the step, the tangent's square, its product with the last point's, and the square of the way
    from the last point. a: the problem's row; b: the step, then the tangent."""
    var l = CtRow(p)
    var most = D64_ZERO
    var square = D64_ZERO
    var along = D64_ZERO
    var secant = D64_ZERO
    for i in range(u * CT_RUN, min((u + 1) * CT_RUN, l.size)):  # small-loop(a run)
        var r = b[unsafe_offset=i]
        var v = b[unsafe_offset=l.size + i]
        var y = a[unsafe_offset=l.y + i]
        var way = dsub(dadd(y, r), a[unsafe_offset=l.x + i])
        most = dmax(most, ct_part(r, y))
        square = dadd(square, dmul(v, v))
        along = dadd(along, dmul(v, a[unsafe_offset=l.t + i]))
        secant = dadd(secant, dmul(way, way))
    d0[unsafe_offset=4 * u] = most
    d0[unsafe_offset=4 * u + 1] = square
    d0[unsafe_offset=4 * u + 2] = along
    d0[unsafe_offset=4 * u + 3] = secant


@always_inline
def ct_decide[CUT: Bool](p: TailsP, a: TailsP, b: TailsP, d0: TailsP, d1: TailsP):
    """How the problem's vectors move, into its own numbers. a: the runs; b: the step, then the tangent; d0: the row; d1: the branch's points."""
    var l = CtRow(p)
    var phase = ct_n(d0, l.s + CS_PHASE)
    var m = CtMove()
    if phase == CP_DONE:
        m.put(d0, l.s)
        return
    var most = D64_ZERO
    var square = D64_ZERO
    var along = D64_ZERO
    var secant = D64_ZERO
    for k in range(ct_runs(l.size)):  # small-loop(the runs)
        most = dmax(most, a[unsafe_offset=4 * k])
        square = dadd(square, a[unsafe_offset=4 * k + 1])
        along = dadd(along, a[unsafe_offset=4 * k + 2])
        secant = dadd(secant, a[unsafe_offset=4 * k + 3])
    var last = l.size - 1
    var lean = b[unsafe_offset=l.size + last]
    var sign = 2 if dlt(most, D64_INF) else 0
    comptime if CUT:
        if ct_cut_stands(p, d0, l, sign, most, m):
            var length = dsqrt(square)
            m.span = length  # (which CT_TEST reads)
            if ct_n(d0, l.s + CS_CODE) == CE_HOPF:
                d0[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_ASK)
            else:
                ct_cut_next(p, d0, l, ddiv(lean, length), length, m)
    else:
        if phase == CP_GIVEN:
            m.what = MV_TAKEN
            ct_goes_on(p, d0, l, phase, 2, d0[unsafe_offset=l.t + last], D64_ZERO, d1, m)
        elif ct_stands(p, d0, l, phase, sign, most, dadd(d0[unsafe_offset=l.y + last], b[unsafe_offset=last]), m):
            ct_turned(p, phase, square, along, lean, sign, m)
            ct_goes_on(p, d0, l, phase, sign, ddiv(lean, m.span), secant, d1, m)
    m.put(d0, l.s)


@always_inline
def ct_move(i: Int, p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """a: the step, then the tangent; d0: the row; d1: the branch's points."""
    var l = CtRow(p)
    ct_moved(i, d0, l, CtMove(d0, l.s), a, 0, l.size, d1, ct_point(p))


@always_inline
def ct_test(p: TailsP, a: TailsP, d0: TailsP):
    """A cut that stands, of a Hopf point: a its eigenvalues. Where they show no pair, or did not converge, its place is not known any nearer."""
    var l = CtRow(p)
    var length = CtMove(d0, l.s).span
    var m = CtMove()
    var re = D64_ZERO
    var im = D64_ZERO
    if ct_pair(a, 0, ct_n(p, CH_NEV), re, im):
        d0[unsafe_offset=l.s + CS_SCALE] = im
        d0[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_RUN)
        ct_cut_next(p, d0, l, re, length, m)
    else:
        d0[unsafe_offset=l.s + CS_PHASE] = UInt64(CP_DONE)
    m.put(d0, l.s)


# ---------------------------------------------------------------- a cut's start


@always_inline
def ct_chord(u: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP):
    """Run u of the chord's square. a: the points; c: the found point."""
    var one = ct_interval(p, a, c, 0)
    var two = one.unsafe_offset(ct_point(p))
    var square = D64_ZERO
    for i in range(u * CT_RUN, min((u + 1) * CT_RUN, CtRow(p).size)):  # small-loop(a run)
        var way = dsub(two[unsafe_offset=i], one[unsafe_offset=i])
        square = dadd(square, dmul(way, way))
    d0[unsafe_offset=u] = square


@always_inline
def ct_chord_met(p: TailsP, a: TailsP, d0: TailsP):
    """a: the runs; d0: the cut's row."""
    var l = CtRow(p)
    var square = D64_ZERO
    for k in range(ct_runs(l.size)):  # small-loop(the runs)
        square = dadd(square, a[unsafe_offset=k])
    d0[unsafe_offset=l.s + CS_TO] = dsqrt(square)


@always_inline
def ct_bracket_large(p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """a: the points; b: the branch's row; c: the found point; d0: the cut's row, whose CS_TO holds the chord's length; d1: the eigenvalues, read: the
    test of a Hopf point is the real part of the pair beside the axis."""
    var l = CtRow(p)
    var one = ct_interval(p, a, c, 0)
    var first = D64_ZERO
    var second = D64_ZERO
    var turn = D64_ZERO
    if ct_n(c, 2) == CE_FOLD:
        first = one[unsafe_offset=2 * l.size - 1]
        second = one[unsafe_offset=ct_point(p) + 2 * l.size - 1]
    else:
        var many = ct_n(p, CH_NEV)
        var at = ct_n(c, 1) * many
        if not (ct_pair(d1, at, many, first, turn) and ct_pair(d1, at + many, many, second, turn)):
            second = first
    var m = CtMove()
    ct_cut_begins(p, d0, l, b, c, 0, d0[unsafe_offset=l.s + CS_TO], first, second, turn, m)
    m.put(d0, l.s)


@always_inline
def ct_cut_line(i: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP):
    """Number i of the cut's vectors, and its first place. a: the points; c: the found point."""
    var l = CtRow(p)
    var one = ct_interval(p, a, c, 0)
    ct_line(i, d0, l, one, one.unsafe_offset(ct_point(p)), d0[unsafe_offset=l.s + CS_TO])
    ct_moved(i, d0, l, CtMove(d0, l.s), d0, 0, 0, d0, 0)


# ---------------------------------------------------------------- how large J is


@always_inline
def ct_slope(u: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP):
    """Run u of the squares of f's slope. a: the tangents; c: the plan."""
    var square = D64_ZERO
    for i in range(u * CT_RUN, min((u + 1) * CT_RUN, ct_n(p, CH_N))):  # small-loop(a run)
        var x = _answered[True](i, a, c)
        square = dadd(square, dmul(x, x))
    d0[unsafe_offset=u] = square


@always_inline
def ct_limit(p: TailsP, a: TailsP, c: TailsP, d0: TailsP):
    """Point c[0]'s bound. a: the runs."""
    var n = ct_n(p, CH_N)
    var square = D64_ZERO
    for k in range(ct_runs(n)):  # small-loop(the runs)
        square = dadd(square, a[unsafe_offset=k])
    d0[unsafe_offset=ct_n(c, 0)] = ct_bound_of(p, ddiv(square, dfrom_int(n)))
