# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GROMOV-WASSERSTEIN: the plan T between two spaces, each known by its own matrix of distances C1, C2, that least distorts them,

    E(T) = sum L(C1_ik, C2_jl) T_ij T_kl,        L(a, b) = f1(a) + f2(b) - h1(a) h2(b),

with (Peyre, Cuturi, Solomon 2016) f1 = a^2, f2 = b^2, h1 = a, h2 = 2 b for 'square_loss' and f1 = a log a - a, f2 = b, h1 = a,
h2 = log b for 'kl_loss'. So E(T) = <c - Y(T), T>, c = f1 p + (f2 q)' and Y(T) = h1 T h2': two matrix products, not a sum over
four indices.

THE EXACT PLAN is a conditional gradient (Vayer et al. 2018, as POT's): the gradient's own transport problem (ot/exact.mojo) gives a
vertex, and the step to it is the exact minimum of a quadratic. Y is linear, so a step moves it by the direction's own and no
product is made twice.
THE ENTROPIC PLAN is the fixed point T = sinkhorn(p, q, grad E(T), epsilon) (solver 'PGD'), or with the last plan as the reference
('PPA'); each run begins from the last one's scalings, in the logarithms' domain.

Both find a stationary plan, not the least of all: from the plan p q' unless the caller gives one.

CARE: a wait an outer step. No state."""
from ot.exact import transport_plan
from ot.run import OtRun, host_plus
from ot.scaling import SM_LOG, ScalingAsk, plan_of, scaled
from ot.words import (
    OK_OUTER, OK_PRODUCT, OK_WITH, OM_LOG, OM_SQUARE, OM_XLOGX, OW_ADD, OW_AXPY, OW_MUL, OW_OFF, OW_ONE, OW_SUB,
)

#: the losses (the schema's codes)
comptime GL_SQUARE = 0
comptime GL_KL = 1
comptime _FIRST_STEP = 0.99  # Armijo's search: the part of the way it tries first (POT's line_search_armijo alpha0)


struct GromovSpace(ImplicitlyCopyable, Movable):
    """A problem's matrices in the arena (module note), and their transposes where one is not symmetric (else the same words)."""
    var m: Int
    var n: Int
    var p: Int
    var q: Int
    var h1: Int
    var h2: Int
    var h1_turned: Int
    var h2_turned: Int
    var plain: Int        # c
    var plain_turned: Int  # c of the transposes
    var own: Int          # f1' p and f2' q: what a weight's own terms add to its dual
    var other: Int
    var symmetric: Bool

    def __init__(out self, m: Int, n: Int, p: Int, q: Int):
        self.m = m
        self.n = n
        self.p = p
        self.q = q
        self.h1 = 0
        self.h2 = 0
        self.h1_turned = 0
        self.h2_turned = 0
        self.plain = 0
        self.plain_turned = 0
        self.own = 0
        self.other = 0
        self.symmetric = True


def _symmetric(mut r: OtRun, c: Int, n: Int) raises -> Bool:
    """Whether a matrix is its transpose to 1e-10 of its greatest number."""
    var room = r.mark()
    var turned = r.turned(c, n, n)
    var off = r.joined[OW_SUB](c, turned, n * n)
    var most_off = r.greatest(off, n * n)
    var most = r.greatest(c, n * n)
    var gap = r.read(most_off, 1)[0]
    var size = r.read(most, 1)[0]
    r.back(room)
    return gap <= 1e-10 * size


def _plain(mut r: OtRun, f1: Int, f2: Int, space: GromovSpace) raises -> Tuple[Int, Int, Int]:
    """(f1 p + (f2 q)', f1 p, f2 q)."""
    var rows = r.product(f1, space.p, space.m, 1, space.m)
    var columns = r.product(f2, space.q, space.n, 1, space.n)
    var to = r.m.take_words(space.m * space.n)
    r.step[OK_OUTER, 1](space.m * space.n, space.m * space.n, rows, columns, to, space.n)
    return (to, rows, columns)


def gromov_space(mut r: OtRun, c1: Int, c2: Int, p: Int, q: Int, m: Int, n: Int, loss: Int, symmetric: Int) raises -> GromovSpace:
    """The problem's matrices. `symmetric`: 1 and 0 as the caller says, -1 looked at."""
    var space = GromovSpace(m, n, p, q)
    var f1: Int
    var f2: Int
    space.h1 = c1
    if loss == GL_KL:
        f1 = r.mapped[OM_XLOGX](c1, m * m)
        f2 = c2
        # (POT's own guard of a distance of 0, whose logarithm is none)
        var least = r.number(1e-15)
        var above = r.joined[OW_ADD + OW_ONE](c2, least, n * n)
        space.h2 = r.mapped[OM_LOG](above, n * n)
    else:
        f1 = r.mapped[OM_SQUARE](c1, m * m)
        f2 = r.mapped[OM_SQUARE](c2, n * n)
        var two = r.number(2.0)
        space.h2 = r.joined[OW_MUL + OW_ONE](c2, two, n * n)
    space.symmetric = symmetric == 1
    if symmetric < 0:
        space.symmetric = _symmetric(r, c1, m) and _symmetric(r, c2, n)
    var plain = _plain(r, f1, f2, space)
    space.plain = plain[0]
    space.h1_turned = space.h1
    space.h2_turned = space.h2
    space.plain_turned = space.plain
    space.own = plain[1]
    space.other = plain[2]
    if not space.symmetric:
        space.h1_turned = r.turned(space.h1, m, m)
        space.h2_turned = r.turned(space.h2, n, n)
        var f1_turned = r.turned(f1, m, m)
        var f2_turned = r.turned(f2, n, n)
        var other = _plain(r, f1_turned, f2_turned, space)
        space.plain_turned = other[0]
        space.own = other[1]
        space.other = other[2]
    return space


def _crossed(mut r: OtRun, h1: Int, h2: Int, plan: Int, m: Int, n: Int, to: Int) raises:
    """h1 T h2', to word `to`."""
    var room = r.mark()
    var turned = r.turned(plan, m, n)
    var half = r.product(h1, turned, m, n, m)
    r.step[OK_PRODUCT](m * n, 2 * m * n * n, half, h2, to, m, n, n)
    r.back(room)


struct _Cross(ImplicitlyCopyable, Movable):
    """Y of a plan, and Y of the transposed matrices (the same words for symmetric ones)."""
    var one: Int
    var two: Int

    def __init__(out self, one: Int, two: Int):
        self.one = one
        self.two = two


def _cross_room(mut r: OtRun, space: GromovSpace) raises -> _Cross:
    var one = r.m.take_words(space.m * space.n)
    var two = one
    if not space.symmetric:
        two = r.m.take_words(space.m * space.n)
    return _Cross(one, two)


def _cross(mut r: OtRun, space: GromovSpace, plan: Int, y: _Cross) raises:
    _crossed(r, space.h1, space.h2, plan, space.m, space.n, y.one)
    if not space.symmetric:
        _crossed(r, space.h1_turned, space.h2_turned, plan, space.m, space.n, y.two)


def _value(mut r: OtRun, space: GromovSpace, plan: Int, y: _Cross) raises -> Float64:
    """E of a plan. Waits."""
    var room = r.mark()
    var rest = r.joined[OW_SUB](space.plain, y.one, space.m * space.n)
    var sum = r.inner(rest, plan, space.m * space.n)
    var value = r.read(sum, 1)[0]
    r.back(room)
    return value


def _slope(mut r: OtRun, space: GromovSpace, y: _Cross, to: Int, whole: Bool) raises:
    """The gradient of E at the plan of `y`; not `whole`: less c, which moves no plan of these weights (the smaller numbers)."""
    var cells = space.m * space.n
    var room = r.mark()
    var first = r.joined[OW_SUB](space.plain, y.one, cells)
    r.step[OK_WITH, OW_SUB](cells, cells, first, y.two, to)
    if whole:
        r.step[OK_WITH, OW_ADD](cells, cells, to, space.plain_turned, to)
    r.back(room)


struct GromovPlan(ImplicitlyCopyable, Movable):
    """A plan, its value and, where they were asked, the duals of the two weights."""
    var plan: Int
    var value: Float64
    var u: Int
    var v: Int
    var niter: Int
    var settled: Bool

    def __init__(out self, plan: Int, value: Float64, niter: Int, settled: Bool):
        self.plan = plan
        self.value = value
        self.u = -1
        self.v = -1
        self.niter = niter
        self.settled = settled


def _started(mut r: OtRun, space: GromovSpace, start: Int) raises -> Int:
    """A plan of its own room to begin from: the caller's, or p q'."""
    var cells = space.m * space.n
    var plan = r.m.take_words(cells)
    if start >= 0:
        r.copied(start, plan, cells)
    else:
        r.step[OK_OUTER](cells, cells, space.p, space.q, plan, space.n)
    return plan


def gromov_exact(mut r: OtRun, space: GromovSpace, start: Int, most: Int, tol_rel: Float64, tol_abs: Float64, pivots: Int,
                 duals: Bool, armijo: Bool) raises -> GromovPlan:
    """The conditional gradient (module note). `armijo`: the search's first step, _FIRST_STEP, wherever it lowers E by 1e-4 of what
    the slope promises of it (the sufficient decrease), else the minimum of the parabola, which is what its interpolation finds of a
    quadratic."""
    var cells = space.m * space.n
    var plan = _started(r, space, start)
    var y = _cross_room(r, space)
    var moved = _cross_room(r, space)
    var slope = r.m.take_words(cells)
    var u = r.m.take_words(space.m)
    var v = r.m.take_words(space.n)
    _cross(r, space, plan, y)
    var value = _value(r, space, plan, y)
    var room = r.mark()
    var it = 0
    var settled = False
    while it < most and not settled:  # driver-loop: over the outer steps
        it += 1
        r.back(room)
        _slope(r, space, y, slope, False)
        var vertex = transport_plan(r, space.p, space.q, slope, space.m, space.n, pivots)
        var direction = r.joined[OW_SUB](vertex.plan, plan, cells)
        _cross(r, space, direction, moved)
        # E(T + t D) = E(T) + t b + t^2 a
        var each = r.m.take_words(2 * cells)  # (the two sums are one fold of two lists: one wait)
        r.step[OK_WITH, OW_MUL](cells, cells, slope, direction, each)
        r.step[OK_WITH, OW_MUL](cells, cells, moved.one, direction, each + cells)
        var both = r.folded(each, cells, 2)
        var sums = r.read(both, 2)
        var b = sums[0]
        var a = -sums[1]
        var t = 0.0
        if armijo and _FIRST_STEP * a + b <= 1e-4 * b:
            t = _FIRST_STEP
        elif a > 0.0:
            t = min(1.0, max(0.0, -b / (a + a)))
        elif a + b < 0.0:
            t = 1.0
        if t > 0.0:
            var by = r.number(t)
            r.step[OK_WITH, OW_AXPY](cells, 2 * cells, plan, direction, plan, by)
            r.step[OK_WITH, OW_AXPY](cells, 2 * cells, y.one, moved.one, y.one, by)
            if not space.symmetric:
                r.step[OK_WITH, OW_AXPY](cells, 2 * cells, y.two, moved.two, y.two, by)
        var change = host_plus(0.0, t, host_plus(b, t, a))
        value += change
        settled = abs(change) < tol_abs or abs(change) < tol_rel * abs(value) or t == 0.0
    r.back(room)
    var made = GromovPlan(plan, _value(r, space, plan, y), it, settled)
    if duals:
        # the duals of the last plan's own linear problem, with what the weights' own terms add
        _slope(r, space, y, slope, False)
        var vertex = transport_plan(r, space.p, space.q, slope, space.m, space.n, pivots)
        var first = r.joined[OW_ADD](vertex.u, space.own, space.m)
        r.copied(first, u, space.m)
        var second = r.joined[OW_ADD](vertex.v, space.other, space.n)
        r.copied(second, v, space.n)
        made.u = u
        made.v = v
        r.back(room)
    return made


def gromov_entropic(mut r: OtRun, space: GromovSpace, start: Int, epsilon: Float64, most: Int, tol: Float64, proximal: Bool,
                    inner: Int, stop: Float64) raises -> GromovPlan:
    """The entropic plan (module note); it settles where a step moves the plan by less than `tol`, the root of the sum of squares."""
    var cells = space.m * space.n
    var plan = _started(r, space, start)
    var y = _cross_room(r, space)
    var slope = r.m.take_words(cells)
    var log_u = r.m.take_words(space.m)
    var log_v = r.m.take_words(space.n)
    _cross(r, space, plan, y)
    var ask = ScalingAsk(space.m, space.n, space.p, space.q, slope, epsilon, SM_LOG, inner, stop)
    ask.log_a = r.mapped[OM_LOG](space.p, space.m)
    ask.log_b = r.mapped[OM_LOG](space.q, space.n)
    if proximal:
        ask.reference = 2
        ask.reference_at = plan
    var room = r.mark()
    var it = 0
    var settled = False
    while it < most and not settled:  # driver-loop: over the outer steps
        r.back(room)
        _slope(r, space, y, slope, True)
        if it > 0:
            ask.start_f = log_u
            ask.start_g = log_v
        it += 1
        var made = scaled(r, ask)
        if made.none():
            break
        var next = plan_of(r, made)
        var off = r.joined[OW_OFF](next, plan, cells)
        var sum = r.folded(off, cells)
        settled = r.read(sum, 1)[0] <= tol * tol
        r.copied(next, plan, cells)
        r.copied(made.log_u, log_u, space.m)
        r.copied(made.log_v, log_v, space.n)
        _cross(r, space, plan, y)
    r.back(room)
    return GromovPlan(plan, _value(r, space, plan, y), it, settled)
