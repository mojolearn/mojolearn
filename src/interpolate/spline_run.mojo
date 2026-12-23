# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FITS OF B-SPLINES (lane w764): a spline through data (the collocation equations, solved by linalg.solve_banded's LU),
a least-squares spline (the normal equations, solved by solveh_banded's Cholesky) and the smoothing by knots that splrep
and UnivariateSpline document. Each works on words a run holds (interpolate/run.mojo) and leaves its coefficients there.

THE KNOTS OF A SMOOTHING SPLINE, THE RULE. scipy documents what the fit is: the smoothest spline, in the sum of the squared
jumps of its k-th derivative, whose weighted residual sum of squares fp meets s, on a set of knots found by adding knots
where the fit is worst. FITPACK's order of adding them is not a part of that. Here: begin with none. While the
least-squares spline has fp > s, every interval between two knots whose own part of fp is above s over the number of
intervals, and that has a data site strictly inside, gets a knot at the middle one of those sites. When no interval can
be cut, or the knots number those of the interpolating spline, the interpolating spline is the answer (fp 0). Then, on
those knots, the weight 1 / p of the jumps is raised until fp is s within a thousandth of it (scipy's own tolerance), by
halving in the logarithm of p. Every step is a fixed function of the data, so every device and run gives one answer.

No state."""
from core.d64_words import ddiv, dexp, dlog, dmul, dv, dw
from interpolate.run import InterpRun
from interpolate.words import (
    IC_BASIS, IC_COLLOCATION, IC_JUMP, IC_LINES, IC_NORMAL, IC_NORMAL_JOIN, IC_RESIDUAL, IP_RUN, InterpArgs,
)

#: The rounds of knots, and the widenings and halvings of the search for p: each ends the search where it stands.
comptime _KNOT_ROUNDS = 64
comptime _P_WIDENINGS = 40
comptime _P_HALVINGS = 60


def not_a_knot(x: List[Float64], k: Int, low: Float64, high: Float64) -> List[Float64]:
    """The knots of the spline of degree k >= 1 through data at x with no other condition: the data sites (odd k) or their
    middles (even k) without the first and last few, and the ends low and high k + 1 times."""
    var n = len(x)
    var t = List[Float64](length=k + 1, fill=low)
    if k % 2 == 1:
        var cut = (k + 1) // 2
        for i in range(cut, n - cut):  # admission: the knots
            t.append(x[i])
    else:
        var cut = k // 2
        for i in range(cut, n - 1 - cut):  # admission: the knots
            t.append((x[i] + x[i + 1]) / 2.0)
    for i in range(k + 1):  # small-loop(the end's knots)
        t.append(high)
    return t^


def end_knots(x: List[Float64], k: Int) -> List[Float64]:
    """Every data site a knot, the ends k + 1 times (scipy's _augknt): for conditions at the ends."""
    var t = List[Float64](length=k, fill=x[0])
    t.extend(x.copy())
    for i in range(k):  # small-loop(the end's knots)
        t.append(x[len(x) - 1])
    return t^


def spline_through[DEVICE: Bool](mut run: InterpRun[DEVICE], x_at: Int, t_at: Int, y_at: Int, c_at: Int, k: Int, n: Int,
                                 before: Int, after: Int, left: Int = 0, right: Int = 0, orders_at: Int = 0,
                                 left_at: Int = 0, right_at: Int = 0) raises -> Bool:
    """The coefficients at c_at, (before, n + left + right, after), of the splines through the values (before, n, after) at
    y_at, over the knots at t_at, with `left` derivatives given at the first site and `right` at the last (their orders at
    orders_at, their values at left_at and right_at, each (count, curves)); c_at below 0: they stay the lines of the run's
    y. False: the equations are singular. Waits."""
    var order = n + left + right
    var curves = before * after
    run.system((3 * k + 1) * order, curves * order)
    run.run[IC_COLLOCATION](order, 6 * (k + 1) * (k + 1), InterpArgs(t_at, x_at, 0, 0, order, k, left, n, orders_at))
    run.run[IC_LINES](curves * order, 2, InterpArgs(0, y_at, 0, 0, n, order, left, left_at, right_at, after, curves, 0))
    if not run.solve_general(1, order, k, k, curves):
        return False
    if c_at >= 0:
        run.run[IC_LINES](curves * order, 2, InterpArgs(0, y_at, 0, c_at, n, order, left, left_at, right_at, after, curves, 1))
    return True


def _runs(total: Int, parts: Int) -> Int:
    """The runs a sum is cut into so that the usual one of `parts` sums over `total` terms has at most IP_RUN a run."""
    return min(max((total + parts * IP_RUN - 1) // (parts * IP_RUN), 1), 1024)


struct LeastSquares(Copyable, Movable):
    """Where a least-squares fit's words are: the m sites, the values (before, m, after), the weights, the knots, the table
    of B-splines, the jumps, the penalty's weight and the runs of the sums; and the most words it needs."""
    var m: Int
    var k: Int
    var before: Int
    var after: Int
    var x_at: Int
    var y_at: Int
    var w_at: Int
    var t_at: Int
    var table_at: Int
    var jumps_at: Int
    var weight_at: Int
    var runs_at: Int
    var end: Int

    def __init__(out self, m: Int, k: Int, before: Int, after: Int, most: Int):
        """Room for fits of up to `most` coefficients."""
        var curves = before * after
        self.m = m
        self.k = k
        self.before = before
        self.after = after
        self.x_at = 0
        self.y_at = m
        self.w_at = self.y_at + m * curves
        self.t_at = self.w_at + m
        self.table_at = self.t_at + most + k + 1
        self.jumps_at = self.table_at + m * (k + 2)
        self.weight_at = self.jumps_at + most * (k + 2)
        self.runs_at = self.weight_at + 1
        # (n R <= n + m (k + 1) / IP_RUN + 1 for every n; then the residuals' runs, intervals + m / IP_RUN + 1 at most)
        self.end = self.runs_at + (k + 1 + curves) * (most + m * (k + 1) // IP_RUN + 1) + most + m // IP_RUN + 1

    def table[DEVICE: Bool](self, run: InterpRun[DEVICE], n: Int) raises:
        """The B-splines at the sites, for the n coefficients of the knots now at t_at."""
        run.run[IC_BASIS](self.m, 6 * (self.k + 1) * (self.k + 1),
                          InterpArgs(self.t_at, self.x_at, self.table_at, self.w_at, n, self.k))
        var parts = _runs(self.m * (self.k + 1), n)
        var entries = (self.k + 1 + self.before * self.after) * n
        run.run[IC_NORMAL](entries * parts, 4 * IP_RUN,
                           InterpArgs(0, self.y_at, self.table_at, self.w_at, n, self.k, self.m, parts, self.runs_at,
                                      self.after))

    def solve[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int, knots: Int) raises -> Bool:
        """The coefficients as the lines of y: the least-squares ones, or (knots > 0) with the word weight_at times the
        squared jumps at that many interior knots. Waits."""
        var curves = self.before * self.after
        var wide = self.k + 1 if knots > 0 else self.k
        run.system((wide + 1) * n, curves * n)
        run.run[IC_NORMAL_JOIN]((wide + 1 + curves) * n, 8 + 2 * self.k,
                                InterpArgs(0, 0, self.runs_at, self.jumps_at, n, self.k, wide,
                                           _runs(self.m * (self.k + 1), n), knots, self.weight_at))
        return run.solve_definite(1, n, wide, curves)

    def residuals[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int) raises -> List[Float64]:
        """The part of fp of each interval between two knots (one curve). Waits."""
        var intervals = n - self.k
        var parts = _runs(self.m, intervals)
        var at = self.runs_at + (self.k + 2) * n * _runs(self.m * (self.k + 1), n)
        run.run[IC_RESIDUAL](intervals * parts, 4 * IP_RUN,
                             InterpArgs(0, self.y_at, self.table_at, self.w_at, n, self.k, self.m, parts, at))
        var found = run.values(at, intervals * parts)
        var sums = List[Float64](length=intervals, fill=0.0)
        for g in range(intervals):  # small-loop(the runs' sums of each interval, in order)
            for r in range(parts):
                sums[g] += found[g * parts + r]
        return sums^


def _sum(parts: List[Float64]) -> Float64:
    var total = 0.0
    for g in range(len(parts)):  # small-loop(one number an interval)
        total += parts[g]
    return total


struct SmoothFit(Movable):
    """A smoothing by knots: the knots, and where its coefficients are; interpolates: the knots are those of the spline
    through the data, which the caller then fits; made: the equations could be solved."""
    var t: List[Float64]
    var residual: Float64
    var interpolates: Bool
    var made: Bool

    def __init__(out self, var t: List[Float64]):
        self.t = t^
        self.residual = 0.0
        self.interpolates = False
        self.made = True


def _more_knots(x: List[Float64], k: Int, t: List[Float64], parts: List[Float64], s: Float64) -> List[Float64]:
    """The knots after one round of the rule (module note); as many as before where no interval can be cut."""
    var intervals = len(parts)
    var share = s / Float64(intervals)
    var made = List[Float64](length=k + 1, fill=t[0])
    var site = 0
    var m = len(x)
    for g in range(intervals):  # small-loop(the intervals)
        var low = t[k + g]
        var high = t[k + g + 1]
        while site < m and not (x[site] > low):
            site += 1
        var first = site
        while site < m and x[site] < high:  # the sites strictly inside
            site += 1
        if g > 0:
            made.append(low)
        if parts[g] > share and site > first:
            made.append(x[(first + site - 1) // 2])
    for i in range(k + 1):  # small-loop(the end's knots)
        made.append(t[len(t) - 1])
    return made^


def smooth_by_knots[DEVICE: Bool](mut run: InterpRun[DEVICE], fit: LeastSquares, x: List[Float64], low: Float64,
                                  high: Float64, s: Float64) raises -> SmoothFit:
    """The smoothing spline of the module note for one curve, its coefficients line 0 of the run's y."""
    var k = fit.k
    var t = List[Float64](length=k + 1, fill=low)
    t.extend(List[Float64](length=k + 1, fill=high))
    var done = SmoothFit(t^)
    var fp = 0.0
    var rounds = 0
    while True:  # the rounds of knots: _KNOT_ROUNDS at most, each but the last with more knots
        var n = len(done.t) - k - 1
        if n >= fit.m or rounds == _KNOT_ROUNDS:
            done.interpolates = True
            return done^
        run.put(fit.t_at, done.t.copy())
        fit.table(run, n)
        if not fit.solve(run, n, 0):
            done.interpolates = True
            return done^
        var parts = fit.residuals(run, n)
        fp = _sum(parts)
        if fp <= s:
            break
        var more = _more_knots(x, k, done.t, parts, s)
        if len(more) == len(done.t):
            done.interpolates = True
            return done^
        done.t = more^
        rounds += 1
    done.residual = fp
    var n = len(done.t) - k - 1
    var knots = n - k - 1
    if knots == 0 or abs(fp - s) <= dv(dmul(dw(0.001), dw(s))):
        return done^
    run.run[IC_JUMP](knots, 12 * (k + 1) * (k + 1), InterpArgs(fit.t_at, 0, fit.jumps_at, 0, n, k))
    # fp rises with the jumps' weight: a weight that is too light and one that is too heavy, then halving between them
    var light = 0.0
    var heavy = 0.0
    var weight = 1.0
    for step in range(_P_WIDENINGS + _P_HALVINGS):  # driver-loop: over the weights tried
        run.put(fit.weight_at, List[Float64](length=1, fill=weight))
        if not fit.solve(run, n, knots):
            done.made = False
            return done^
        fp = _sum(fit.residuals(run, n))
        done.residual = fp
        if abs(fp - s) <= dv(dmul(dw(0.001), dw(s))):
            return done^
        if fp < s:
            light = weight
        else:
            heavy = weight
        if light == 0.0:
            if step >= _P_WIDENINGS:
                return done^
            weight = weight / 1024.0
        elif heavy == 0.0:
            if step >= _P_WIDENINGS:
                return done^
            weight = weight * 1024.0
        else:
            var middle = dv(dexp(ddiv(dw(dv(dlog(dw(light))) + dv(dlog(dw(heavy)))), dw(2.0))))
            if not (middle > light) or not (middle < heavy):
                return done^
            weight = middle
    return done^
