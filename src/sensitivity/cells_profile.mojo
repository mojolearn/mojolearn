# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF profile_likelihood AND identifiability (sensitivity/words.mojo lists the steps SC_PL_* and their words PW_*;
sensitivity/cells.mojo `sens_cell` is the one door).

THE PROBLEMS. K parameters of d are profiled at G numbers each: problem k G + g holds parameter which[k] at grid[k, g] and minimizes the sum
of the squared residuals over the others; one more, the last, holds none: the fit that the rises are measured from. Every problem is one
unit, and all of them take a round together: the model and its Jacobian at every problem's next point (sensitivity/evaluate.mojo), the
normal equations (SC_ID_GRAM), SC_PL_JUDGE, SC_PL_PROPOSE.

THE METHOD is Levenberg's and Marquardt's: (H + e diag H) s = - J'r over the numbers that are free, H = J'J; a step that lowers the sum is
taken and e falls by Nielsen's rule, another is not and e grows by 2, 4, 8, .. A number at a bound that the sum would push past it is held.

THE WARM STARTS, none of which makes one problem wait for another:
  PL_ALONG   the linear answer at the fit: with parameter k moved by t, the others move by - (H_oo)^-1 (J'r + t H_ok). Of a linear model it
             is the optimum
  PL_PLAIN   x itself with parameter k moved; the better of the two is where the steps begin
  PL_BESIDE  now and then, the numbers the neighbour on the side of the grid's middle stands at: where they lower the sum they are taken, so
             that a better valley travels outward along the grid while every problem goes on by itself
A unit writes its own words alone; the words of a neighbour's point are read in a launch that writes none of them. So a problem's answer is
that of its own parameter's grid: the same words however many other parameters are profiled beside it, and however the units are spread.

A DEVIATION THAT IS NOT KNOWN (PW_KNOWN 0) is fitted with the rest: of M residuals of the sum S it is (S / M)^1/2, the maximum of the
likelihood. Minus twice its logarithm is then M log S, whose curvature at the fit is that of S over S / M: so the standard errors of the
curvature are `_deviation` times those of residuals in units of their deviation, in the width of a grid and in the report alike.

No state, no allocation, no launch."""
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dle, dlog, dlt, dmax, dmin, dmul,
    dneg, dsqrt, dsub, dw,
)
from core.words_up import TailsP
from sensitivity.cells_order import _n
from sensitivity.words import (
    ID_NO_WHOLE, PL_ALONG,PL_BESIDE, PL_PLAIN, PL_STEP, PS_FALL, PS_GRADIENT, PS_NONE, PS_RUNS, PS_STEP, PW_D, PW_G, PW_K, PW_KNOWN, PW_M, PW_REACH,
    PW_RISE, PW_TOL, PW_WHICH, SC_PL_END, SC_PL_GRID, SC_PL_JUDGE, SC_PL_LEFT, SC_PL_POINT, SC_PL_PROPOSE, SC_PL_REPORT, SC_PL_RISE,
    SC_PL_SLOPE, SC_PL_STATUS, SENS_BLOCK, id_lines, pl_state,
)

comptime _DAMP = dw(0.001)
#: the least damping: of a linear model each step leaves this share of the distance
comptime _LEAST_DAMP = dw(1e-12)
comptime _TEN = dw(10.0)
comptime _THIRD = dw(0.3333333333333333)
#: a fall of this share of the sum is its rounding
comptime _SEEN = dw(8.881784197001252e-16)
#: how far a grid goes where the caller does not say, in half widths of the interval that the curvature at the fit gives: that interval, which
#: is the profile's own of a linear model, and half of it more, within which a profile whose curvature falls to (1 / 1.5)^2 of the fit's passes
comptime _WIDE = dw(1.5)
#: the trials of a factorization whose pivots fail, the damping ten times larger each
comptime _TRIALS = 16


struct _Own(ImplicitlyCopyable, Movable):
    """Where the words of a problem stand among its own."""
    var d: Int
    var cost: Int
    var x: Int
    var matrix: Int
    var step: Int
    var damp: Int
    var grow: Int
    var hoped: Int
    var why: Int

    @always_inline
    def __init__(out self, d: Int):
        self.d = d
        self.cost = id_lines(d) - 1
        self.x = id_lines(d)
        self.matrix = self.x + d
        self.step = self.matrix + d * d
        self.damp = self.step + d
        self.grow = self.damp + 1
        self.hoped = self.grow + 1  # (the fall the model of the step hopes for; below 0: the point is no step)
        self.why = self.hoped + 1


@always_inline
def _held(p: TailsP, b: Int) -> Int:
    """The parameter problem b holds, -1 for the last problem's none."""
    var k = b // _n(p, PW_G)
    return _n(p, PW_WHICH + k) if k < _n(p, PW_K) else -1


@always_inline
def _within(c: TailsP, d: Int, j: Int, x: D64) -> D64:
    """Parameter j's number within its bounds; no number where the lower is not at most the upper."""
    var low = c[unsafe_offset=j]
    var high = c[unsafe_offset=d + j]
    return dmin(dmax(x, low), high) if dle(low, high) else D64_NAN


@always_inline
def _solved(own: _Own, held: Int, sums: TailsP, x: TailsP, c: TailsP, moved: D64, w: TailsP) -> D64:
    """The damped step of the numbers that are free into w[own.step ..], and the fall it hopes for. `sums` the normal equations at x; `moved`
    what the held parameter moves by at the same time. A pivot that fails asks for ten times the damping."""
    var d = own.d
    var s = own.step
    var damp = w[unsafe_offset=own.damp]
    for _ in range(_TRIALS):  # small-loop(one, but of a matrix without a factor)
        for i in range(d):  # small-loop(the parameters)
            var side = dneg(sums[unsafe_offset=d * d + i])
            if held >= 0:
                side = dsub(side, dmul(moved, sums[unsafe_offset=max(i, held) * d + min(i, held)]))
            var free = i != held
            if free and deq(x[unsafe_offset=i], c[unsafe_offset=i]) and dlt(side, D64_ZERO):
                free = False
            if free and deq(x[unsafe_offset=i], c[unsafe_offset=d + i]) and dgt(side, D64_ZERO):
                free = False
            # (a number that is not free has a row of its own: 1 on the diagonal, 0 beside it and on the right)
            w[unsafe_offset=s + i] = side if free else D64_ZERO
            var size = sums[unsafe_offset=i * d + i]
            for j in range(i):  # small-loop(those before)
                w[unsafe_offset=own.matrix + i * d + j] = sums[unsafe_offset=i * d + j] if free else D64_ZERO
            if not free:
                size = D64_ZERO
                for j in range(i + 1, d):  # (marked: cleared below, once the rows behind are written)
                    w[unsafe_offset=own.matrix + i * d + j] = D64_ONE
            else:
                for j in range(i + 1, d):
                    w[unsafe_offset=own.matrix + i * d + j] = D64_ZERO
            w[unsafe_offset=own.matrix + i * d + i] = dadd(size, dmul(damp, size)) if dgt(size, D64_ZERO) else D64_ONE
        for i in range(d):  # small-loop(the columns of those that are not free)
            for j in range(i + 1, d):
                if deq(w[unsafe_offset=own.matrix + i * d + j], D64_ONE):
                    w[unsafe_offset=own.matrix + j * d + i] = D64_ZERO
        if chol_factor_d64(w, own.matrix, own.matrix, d) == 0:
            break
        damp = dmul(damp, _TEN)
    w[unsafe_offset=own.damp] = damp
    chol_forward_d64(w, own.matrix, d, w, s, 1, s, 1)
    chol_backward_d64(w, own.matrix, d, w, s, 1, s, 1)
    var hoped = D64_ZERO
    for i in range(d):  # small-loop(the parameters: s'(e D s - J'r))
        var step = w[unsafe_offset=s + i]
        var turned = dsub(dmul(dmul(damp, sums[unsafe_offset=i * d + i]), step), sums[unsafe_offset=d * d + i])
        hoped = dadd(hoped, dmul(step, turned))
    return dmax(hoped, D64_ZERO)  # (never below 0, which marks a point that is no step)


@always_inline
def _deviation(p: TailsP, cost: D64) -> D64:
    """The residuals' standard deviation: 1 where they are in units of it, else the one fitted to their sum of squares (module note)."""
    if _n(p, PW_KNOWN) != 0:
        return D64_ONE
    return dsqrt(ddiv(cost, dfrom_int(_n(p, PW_M))))


@always_inline
def _grid(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Point g of parameter which[k]: x in the middle, and to each side as far as the share PW_REACH of x's size says; where none is asked,
    _WIDE times the interval the curvature at x gives (a: the answers of SC_ID_COVARIANCE), or, of a parameter to which it gives none, half
    of x's size, which keeps its sign. Never past a bound."""
    var d = _n(p, PW_D)
    var many = _n(p, PW_G)
    var k = u // many
    var g = u - k * many
    var j = _n(p, PW_WHICH + k)
    var x = b[unsafe_offset=j]
    var middle = many // 2
    if g == middle:
        d0[unsafe_offset=u] = _within(c, d, j, x)
        return
    var size = dabs(x)
    if not dgt(size, D64_ZERO):
        size = D64_ONE
    var far = dmul(p[unsafe_offset=PW_REACH], size)
    if not dgt(far, D64_ZERO):  # (none asked)
        var error = dmul(a[unsafe_offset=2 * d * d + j], _deviation(p, b[unsafe_offset=d + id_lines(d) - 1]))
        far = dmul(dmul(_WIDE, dsqrt(p[unsafe_offset=PW_RISE])), error)
        if not dgt(far, D64_ZERO) or not dlt(far, D64_INF):
            far = dmul(D64_HALF, size)
    var up = g > middle
    far = dmin(far, dsub(c[unsafe_offset=d + j], x) if up else dsub(x, c[unsafe_offset=j]))
    var part = dmul(far, ddiv(dfrom_int(g - middle if up else middle - g), dfrom_int(middle)))
    d0[unsafe_offset=u] = _within(c, d, j, dadd(x, part) if up else dsub(x, part))


@always_inline
def _propose[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Problem u's next point into its row of d1. a: the grid; b: x, then the normal equations there; c: the bounds."""
    var d = _n(p, PW_D)
    var own = _Own(d)
    var w = d0.unsafe_offset(u * pl_state(d))
    var to = d1.unsafe_offset(u * d)
    var held = _held(p, u)
    comptime if KIND == PL_ALONG:
        w[unsafe_offset=own.cost] = D64_INF
        w[unsafe_offset=own.damp] = _LEAST_DAMP
        w[unsafe_offset=own.why] = UInt64(PS_RUNS)
        var moved = D64_ZERO
        if held >= 0:
            moved = dsub(a[unsafe_offset=u], b[unsafe_offset=held])
        var hoped = _solved(own, held, b.unsafe_offset(d), b, c, moved, w)
        for j in range(d):  # small-loop(the parameters)
            var x = _within(c, d, j, dadd(b[unsafe_offset=j], w[unsafe_offset=own.step + j]))
            to[unsafe_offset=j] = a[unsafe_offset=u] if j == held else x
            w[unsafe_offset=own.x + j] = to[unsafe_offset=j]
        _ = hoped  # (this point is judged by its sum alone)
        w[unsafe_offset=own.damp] = _DAMP
        w[unsafe_offset=own.grow] = D64_TWO
        w[unsafe_offset=own.hoped] = dneg(D64_ONE)
    elif KIND == PL_PLAIN:
        for j in range(d):  # small-loop(the parameters)
            to[unsafe_offset=j] = a[unsafe_offset=u] if j == held else _within(c, d, j, b[unsafe_offset=j])
        w[unsafe_offset=own.hoped] = dneg(D64_ONE)
    elif KIND == PL_BESIDE:
        w[unsafe_offset=own.hoped] = dneg(D64_ONE)
        var from_ = u
        if held >= 0:
            var many = _n(p, PW_G)
            var g = u % many
            var middle = many // 2
            from_ = _n(p, PW_K) * many  # (the middle one's neighbour is the fit)
            if g != middle:
                from_ = u - 1 if g > middle else u + 1
        var beside = d0.unsafe_offset(from_ * pl_state(d) + own.x)
        for j in range(d):  # small-loop(the parameters)
            to[unsafe_offset=j] = a[unsafe_offset=u] if j == held else beside[unsafe_offset=j]
    else:
        comptime assert KIND == PL_STEP, "sensitivity/cells_profile.mojo: unknown point"
        var cost = w[unsafe_offset=own.cost]
        var tol = p[unsafe_offset=PW_TOL]
        for j in range(d):  # small-loop(the parameters: the point itself, unless a step is made)
            to[unsafe_offset=j] = w[unsafe_offset=own.x + j]
        w[unsafe_offset=own.hoped] = D64_ZERO
        if w[unsafe_offset=own.why] != UInt64(PS_RUNS):
            return
        if not dlt(cost, D64_INF):
            w[unsafe_offset=own.why] = UInt64(PS_NONE)
            return
        var hoped = _solved(own, held, w, w.unsafe_offset(own.x), c, D64_ZERO, w)
        var level = True
        var still = True
        for j in range(d):  # small-loop(the parameters)
            var step = w[unsafe_offset=own.step + j]
            if deq(step, D64_ZERO):
                continue  # (not free, or a parameter that moves no residual)
            var x = w[unsafe_offset=own.x + j]
            var slope = w[unsafe_offset=d * d + j]
            # the cosine between the residuals and the parameter's column
            level = level and dle(dmul(slope, slope), dmul(dmul(dmul(tol, tol), w[unsafe_offset=j * d + j]), cost))
            still = still and dle(dabs(step), dmul(tol, dadd(dabs(x), tol)))
        if level or still:
            w[unsafe_offset=own.why] = UInt64(PS_GRADIENT if level else PS_STEP)
            return
        for j in range(d):  # small-loop(the parameters)
            if j != held:
                to[unsafe_offset=j] = _within(c, d, j, dadd(w[unsafe_offset=own.x + j], w[unsafe_offset=own.step + j]))
        w[unsafe_offset=own.hoped] = hoped


@always_inline
def _judge(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Whether problem u takes its point. a: the normal equations there; b: the points."""
    var d = _n(p, PW_D)
    var own = _Own(d)
    var lines = id_lines(d)
    var sums = a.unsafe_offset(u * lines)
    var w = d0.unsafe_offset(u * pl_state(d))
    var cost = w[unsafe_offset=own.cost]
    var new = sums[unsafe_offset=own.cost]
    var hoped = w[unsafe_offset=own.hoped]
    var tol = p[unsafe_offset=PW_TOL]
    var finite = dlt(new, D64_INF)
    for j in range(d):  # small-loop(the parameters)
        finite = finite and dlt(dabs(sums[unsafe_offset=d * d + j]), D64_INF) and dlt(sums[unsafe_offset=j * d + j], D64_INF)
    var runs = w[unsafe_offset=own.why] == UInt64(PS_RUNS)
    var fall = dsub(cost, new)
    var taken = False
    if dlt(hoped, D64_ZERO):  # a start, or the neighbour's numbers
        taken = finite and dlt(new, cost)
        if taken and not runs and dlt(cost, D64_INF):  # (a problem that had ended begins again for a fall it can see)
            taken = dgt(fall, dmul(tol, cost))
        if taken:
            w[unsafe_offset=own.why] = UInt64(PS_RUNS)
            w[unsafe_offset=own.damp] = _DAMP
            w[unsafe_offset=own.grow] = D64_TWO
    elif runs:
        taken = finite and dgt(fall, D64_ZERO)
        if taken:
            var turned = dsub(dmul(D64_TWO, ddiv(fall, hoped)), D64_ONE) if dgt(hoped, D64_ZERO) else D64_ONE
            var less = dsub(D64_ONE, dmul(dmul(turned, turned), turned))
            w[unsafe_offset=own.damp] = dmax(dmul(w[unsafe_offset=own.damp], dmin(dmax(less, _THIRD), D64_TWO)), _LEAST_DAMP)
            w[unsafe_offset=own.grow] = D64_TWO
            if dle(fall, dmul(tol, cost)) and dle(hoped, dmul(tol, cost)):
                w[unsafe_offset=own.why] = UInt64(PS_FALL)
        else:
            w[unsafe_offset=own.damp] = dmul(w[unsafe_offset=own.damp], w[unsafe_offset=own.grow])
            w[unsafe_offset=own.grow] = dmul(w[unsafe_offset=own.grow], D64_TWO)
            if dle(hoped, dmul(_SEEN, cost)):
                w[unsafe_offset=own.why] = UInt64(PS_FALL)
    if taken:
        for k in range(lines):  # small-loop(the normal equations)
            w[unsafe_offset=k] = sums[unsafe_offset=k]
        for j in range(d):  # small-loop(the parameters)
            w[unsafe_offset=own.x + j] = b[unsafe_offset=u * d + j]


@always_inline
def _rise(u: Int, p: TailsP, a: TailsP) -> D64:
    """Minus twice the logarithm of problem u's likelihood over the fit's: the rise of the sum where the residuals are in units of their
    standard deviation, M log of the ratio of the sums where that deviation is fitted too. No number where the problem has none."""
    var d = _n(p, PW_D)
    var wide = pl_state(d)
    var at = id_lines(d) - 1
    var own = a[unsafe_offset=u * wide + at]
    var fit = a[unsafe_offset=_n(p, PW_K) * _n(p, PW_G) * wide + at]
    if not dlt(own, D64_INF) or not dlt(fit, D64_INF):
        return D64_NAN
    if _n(p, PW_KNOWN) != 0:
        return dsub(own, fit)
    if deq(own, fit):
        return D64_ZERO
    return dmul(dfrom_int(_n(p, PW_M)), dlog(ddiv(own, fit)))


@always_inline
def _slope(u: Int, p: TailsP, a: TailsP) -> D64:
    """The slope of `_rise` in the number problem u holds: where the others are at their optimum only the held one moves the sum, by 2 J'r."""
    var d = _n(p, PW_D)
    var w = a.unsafe_offset(u * pl_state(d))
    var cost = w[unsafe_offset=id_lines(d) - 1]
    if not dlt(cost, D64_INF):
        return D64_NAN
    var made = dmul(D64_TWO, w[unsafe_offset=d * d + _held(p, u)])
    if _n(p, PW_KNOWN) == 0:
        made = dmul(made, ddiv(dfrom_int(_n(p, PW_M)), cost))
    return made


@always_inline
def _end[UPPER: Bool](k: Int, p: TailsP, a: TailsP, b: TailsP) -> D64:
    """Where the rise a of parameter which[k] passes PW_RISE on one side of its least point, along the grid b: between two points its root
    is taken as a line, which that of a linear model is. Infinite where it does not pass as far as the grid goes, which ends before a point
    at which the model has no finite numbers; no number where no point has any, where the whole grid stands above PW_RISE, so that the
    interval is not on it, or where the grid falls."""
    var many = _n(p, PW_G)
    var rise = a.unsafe_offset(k * many)
    var grid = b.unsafe_offset(k * many)
    var least = -1
    for g in range(many):  # small-loop(the points of a profile)
        if g > 0 and not dle(grid[unsafe_offset=g - 1], grid[unsafe_offset=g]):
            return D64_NAN
        if dlt(dabs(rise[unsafe_offset=g]), D64_INF) and (least < 0 or dlt(rise[unsafe_offset=g], rise[unsafe_offset=least])):
            least = g
    if least < 0:
        return D64_NAN
    var level = dsqrt(p[unsafe_offset=PW_RISE])
    var here = dsqrt(dmax(rise[unsafe_offset=least], D64_ZERO))
    if dgt(here, level):
        return D64_NAN
    var g = least
    while (g + 1 < many) if UPPER else (g > 0):  # small-loop(the points on that side)
        var next = g + 1 if UPPER else g - 1
        var height = rise[unsafe_offset=next]
        if not dle(height, D64_INF):
            break
        var there = dsqrt(dmax(height, D64_ZERO))
        if dgt(there, level):
            var share = ddiv(dsub(level, here), dsub(there, here))
            return dadd(grid[unsafe_offset=g], dmul(share, dsub(grid[unsafe_offset=next], grid[unsafe_offset=g])))
        here = there
        g = next
    return D64_INF if UPPER else D64_NEG_INF


#: the numbers SC_PL_REPORT answers a parameter: its share of the directions the residuals do not see, its standard error, the ends of its
#: interval, the parameter it moves with most and their correlation, its column's square
comptime PL_REPORTS = 7


@always_inline
def _report(j: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """a: the answers of SC_ID_COVARIANCE; b: the lower ends, then the upper ones; c: x, then the normal equations there. d1: the
    parameter it moves with most once more, as an int64 word."""
    var d = _n(p, PW_D)
    var to = d0.unsafe_offset(j * PL_REPORTS)
    to[unsafe_offset=0] = a[unsafe_offset=2 * d * d + d + j]
    var error = a[unsafe_offset=2 * d * d + j]
    if dlt(error, D64_INF):  # (an infinite one stays so, whatever the deviation)
        error = dmul(error, _deviation(p, c[unsafe_offset=d + id_lines(d) - 1]))
    to[unsafe_offset=1] = error
    to[unsafe_offset=2] = b[unsafe_offset=j]
    to[unsafe_offset=3] = b[unsafe_offset=d + j]
    var partner = -1
    var most = D64_ZERO
    for k in range(d):  # small-loop(the other parameters)
        var both = a[unsafe_offset=d * d + j * d + k]
        if k != j and (partner < 0 or dgt(dabs(both), dabs(most))):
            partner = k
            most = both
    to[unsafe_offset=4] = dfrom_int(partner)
    d1[unsafe_offset=j] = UInt64(partner) if partner >= 0 else ID_NO_WHOLE
    to[unsafe_offset=5] = most
    to[unsafe_offset=6] = c[unsafe_offset=d + j * d + j]


@always_inline
def sens_cell_profile[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step SC_PL_*."""
    comptime if CELL == SC_PL_GRID:
        _grid(i, p, a, b, c, d0)
    elif CELL == SC_PL_PROPOSE:
        _propose[KIND](i, p, a, b, c, d0, d1)
    elif CELL == SC_PL_JUDGE:
        _judge(i, p, a, b, d0)
    elif CELL == SC_PL_LEFT:  # (how many problems of block i go on)
        var d = _n(p, PW_D)
        var why = _Own(d).why
        var left = 0
        for u in range(i * SENS_BLOCK, min((i + 1) * SENS_BLOCK, _n(p, PW_K) * _n(p, PW_G) + 1)):  # the block's problems
            if a[unsafe_offset=u * pl_state(d) + why] == UInt64(PS_RUNS):
                left += 1
        d0[unsafe_offset=i] = dfrom_int(left)
    elif CELL == SC_PL_RISE:
        d0[unsafe_offset=i] = _rise(i, p, a)
    elif CELL == SC_PL_SLOPE:
        d0[unsafe_offset=i] = _slope(i, p, a)
    elif CELL == SC_PL_POINT:
        var d = _n(p, PW_D)
        var u = i // d
        d0[unsafe_offset=i] = a[unsafe_offset=u * pl_state(d) + id_lines(d) + i - u * d]
    elif CELL == SC_PL_STATUS:  # (an int64 word)
        var d = _n(p, PW_D)
        var why = a[unsafe_offset=i * pl_state(d) + _Own(d).why]
        d0[unsafe_offset=i] = ID_NO_WHOLE if why == UInt64(PS_NONE) else why
    elif CELL == SC_PL_END:
        d0[unsafe_offset=i] = _end[KIND == 1](i, p, a, b)
    else:
        comptime assert CELL == SC_PL_REPORT, "sensitivity/cells_profile.mojo: unknown step"
        _report(i, p, a, b, c, d0, d1)
