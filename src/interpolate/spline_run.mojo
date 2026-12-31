# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FITS OF B-SPLINES (lane w764): a spline through data (the collocation equations, solved by linalg.solve_banded's LU),
a least-squares spline (by the QR of its observation matrix, or the normal equations and solveh_banded's Cholesky), a
periodic spline through data and the smoothing by knots that splrep and UnivariateSpline document. Each works on words a
run holds (interpolate/run.mojo) and leaves its coefficients there.

THE KNOTS OF A SMOOTHING SPLINE, THE RULE. scipy documents what the fit is: the smoothest spline, in the sum of the squared
jumps of its k-th derivative, whose weighted residual sum of squares fp meets s, on a set of knots found by adding knots
where the fit is worst. FITPACK's order of adding them is not a part of that. Here: begin with none. While the
least-squares spline has fp > s, every interval between two knots whose own part of fp is above s over the number of
intervals, and that has a data site strictly inside, gets a knot at the middle one of those sites. When no interval can
be cut, or the knots number those of the interpolating spline, the interpolating spline is the answer (fp 0). Then, on
those knots, the weight 1 / p of the jumps is raised until fp is s within a thousandth of it (scipy's own tolerance), by
halving in the logarithm of p. For another s of the same data the search goes on from the knots there are, as FITPACK's
(`held`), so a spline through the data that is asked for less keeps all its knots. Every step is a fixed function of the data, so every device and run gives one answer.

No state."""
from core.d64_words import ddiv, dexp, dlog, dmul, dv, dw
from interpolate.places import knots_of
from interpolate.run import InterpRun
from interpolate.words import (
    KNOTS_BETWEEN, KNOTS_ENDS, KNOTS_RING, KNOTS_SITES,
    IC_BASIS, IC_COLLOCATION, IC_JUMP, IC_LINES, IC_NORMAL, IC_NORMAL_JOIN, IC_QR_CHAIN, IC_QR_RUN, IC_QR_SIDE,
    IC_PATCH_ADD, IC_QR_TURN, IC_RESIDUAL, IC_SITE_REST, IC_SITES_DETERMINE, IC_SITES_HEAVY, IC_SITES_MOST, IC_SITES_OWN, IC_SITES_REACH, IC_WRAP_JOIN,
    IC_WRAP_ROW, IC_WRAP_SMALL, IP_RUN, InterpArgs,
)

#: The steps of `LeastSquares.refine`: each leaves of an error the part eps times the squared condition number.
comptime _REFINED = 2
#: The rounds of knots, and the widenings and halvings of the search for p: each ends the search where it stands.
comptime _KNOT_ROUNDS = 64
comptime _P_WIDENINGS = 40
comptime _P_HALVINGS = 60
#: The triangles of the QR's chain that one launch takes (a launch stays short of a display GPU's time limit).
comptime _QR_STEPS = 1024


def not_a_knot(x: List[Float64], k: Int, low: Float64, high: Float64) -> List[Float64]:
    """The knots of the spline of degree k >= 1 through data at x with no other condition: the data sites (odd k) or their
    middles (even k) without the first and last few, and the ends low and high k + 1 times."""
    return knots_of(x, k, KNOTS_BETWEEN, low, high)


def through_knots(x: List[Float64], k: Int, low: Float64, high: Float64) -> List[Float64]:
    """`not_a_knot`'s for any degree: of degree 0 the sites themselves, the first moved to low, and high."""
    return knots_of(x, k, KNOTS_BETWEEN if k > 0 else KNOTS_SITES, low, high)


def end_knots(x: List[Float64], k: Int) -> List[Float64]:
    """Every data site a knot, the ends k + 1 times (scipy's _augknt): for conditions at the ends."""
    return knots_of(x, k, KNOTS_ENDS, x[0], x[len(x) - 1])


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
    run.run_spline[IC_COLLOCATION](order, 6 * (k + 1) * (k + 1),
                                   InterpArgs(t_at, x_at, 0, 0, order, k, left, n, orders_at), k)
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
    #: `refine`'s: what the splines leave of the data, laid as they are, and the coefficients, a line a curve
    var rest_at: Int
    var coefs_at: Int
    var end: Int

    def __init__(out self, m: Int, k: Int, before: Int, after: Int, most: Int, refines: Bool = True):
        """Room for fits of up to `most` coefficients, and (refines) for `refine`."""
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
        self.rest_at = self.runs_at + (k + 1 + curves) * (most + m * (k + 1) // IP_RUN + 1) + most + m // IP_RUN + 1
        self.coefs_at = self.rest_at + (m * curves if refines else 0)
        self.end = self.coefs_at + (most * curves if refines else 0)

    def shift(mut self, by: Int):
        """All its words `by` places on: behind another fit's in one run."""
        self.x_at += by
        self.y_at += by
        self.w_at += by
        self.t_at += by
        self.table_at += by
        self.jumps_at += by
        self.weight_at += by
        self.runs_at += by
        self.rest_at += by
        self.coefs_at += by
        self.end += by

    def table[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int) raises:
        """The B-splines at the sites, for the n coefficients of the knots now at t_at."""
        run.run_spline[IC_BASIS](self.m, 6 * (self.k + 1) * (self.k + 1),
                                 InterpArgs(self.t_at, self.x_at, self.table_at, self.w_at, n, self.k), self.k)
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

    def refine[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int, knots: Int) raises:
        """The lines of y that `solve`, with the same n and knots, has just made, right to the digits a QR of the observation
        matrix would keep (Bjorck's corrected equations): the normal equations square its condition number, so sites in
        clumps, or a heavy weight of the jumps, cost the coefficients twice the digits. _REFINED steps, each the same factor
        on what the coefficients leave of the data themselves. The data's products are not the data's own any more after
        it: `table` before another `solve`. Lane w831."""
        var curves = self.before * self.after
        var wide = self.k + 1 if knots > 0 else self.k
        var parts = _runs(self.m * (self.k + 1), n)
        for _ in range(_REFINED):  # driver-loop: over the steps
            run.run[IC_LINES](curves * n, 2, InterpArgs(0, 0, 0, self.coefs_at, 0, n, 0, 0, 0, 1, 1, 1))
            run.run[IC_SITE_REST](self.m * curves, 4 * (self.k + 1),
                                  InterpArgs(0, self.y_at, self.table_at, self.w_at, n, self.k, self.m, 1, self.rest_at,
                                             self.after, self.coefs_at, n))
            run.run[IC_NORMAL](curves * n * parts, 4 * IP_RUN,
                               InterpArgs(0, self.rest_at, self.table_at, self.w_at, n, self.k, self.m, parts, self.runs_at,
                                          self.after, self.k + 1))
            run.run[IC_NORMAL_JOIN](curves * n, 8 + 2 * (self.k + 2) * (self.k + 2),
                                    InterpArgs(self.coefs_at, 0, self.runs_at, self.jumps_at, n, self.k, wide, parts, knots,
                                               self.weight_at, wide + 1))
            run.solve_again(n, wide, curves)
            run.run[IC_PATCH_ADD](curves * n, 2, InterpArgs(0, 0, 0, 0, 0, self.coefs_at))
            run.run[IC_LINES](curves * n, 2, InterpArgs(0, self.coefs_at, 0, 0, n, n, 0, 0, 0, 1, 1, 0))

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


# ---------------------------------------------------------------- least squares by QR


def _holds(t: List[Float64], k: Int, j: Int, x: Float64) -> Bool:
    """Whether B-spline j of degree k is not zero at x (at an end of the knots' interval, where the end's repeated knots
    make it 1, too)."""
    var left = t[j]
    var right = t[j + k + 1]
    if not (left < right):
        return False
    var last = x == t[len(t) - k - 1]  # (the interval's right end counts to its last piece)
    return (left < x and x < right) or (x == left and t[j + k] == x) or (last and x == right and t[j + 1] == x)


def sites_determine(x: List[Float64], w: List[Float64], t: List[Float64], k: Int) -> Bool:
    """Schoenberg and Whitney's condition: a data site of its own, of a weight above 0, for every B-spline over the knots t,
    the sites in the B-splines' order. Both ends of the B-splines' intervals ascend, so the first site that serves is the
    one to take. One pass over the sites and the knots, once a fit."""
    var site = 0
    for j in range(len(t) - k - 1):  # admission: the knots
        while site < len(x) and not (w[site] > 0.0 and _holds(t, k, j, x[site])):
            site += 1
        if site == len(x):
            return False
        site += 1
    return True


def sites_there_words(m: Int, n: Int) -> Int:
    """The words `sites_there` takes: the sites' counts by run twice, the B-splines' numbers, their greatest by run twice, a flag a
    run."""
    return 2 * ((m + IP_RUN - 1) // IP_RUN + 1) + 2 * n + 3 * ((n + IP_RUN - 1) // IP_RUN)


def _reached[DEVICE: Bool](run: InterpRun[DEVICE], at: Int, other: Int, count: Int, greatest: Bool) raises -> Int:
    """Where each of the `count` words at `at` stands for all up to it, added up or the greatest: there or at `other`, a launch a
    doubling of the reach."""
    var src = at
    var to = other
    var reach = 1
    while reach < count:  # driver-loop: over the doublings of the reach
        run.run[IC_SITES_REACH](count, 2, InterpArgs(src, to, 0, 0, reach, 1 if greatest else 0))
        swap(src, to)
        reach *= 2
    return src


def sites_there[DEVICE: Bool](mut run: InterpRun[DEVICE], fit: LeastSquares, n: Int, at: Int) raises -> Bool:
    """`sites_determine` of the sites, the weights and the knots now in the run (interpolate/knot_cells.mojo), whose
    `sites_there_words` words begin at `at`: a number a run of B-splines comes home. Waits."""
    var runs = (fit.m + IP_RUN - 1) // IP_RUN + 1  # (and the place behind the last)
    var parts = (n + IP_RUN - 1) // IP_RUN
    var own_at = at + 2 * runs
    var most_at = own_at + 2 * n
    var held_at = most_at + 2 * parts
    run.run[IC_SITES_HEAVY](runs, IP_RUN, InterpArgs(fit.w_at, at, 0, 0, fit.m))
    var before = _reached(run, at, at + runs, runs, False)
    run.run[IC_SITES_OWN](n, 2 * IP_RUN, InterpArgs(fit.x_at, fit.w_at, fit.t_at, before, fit.m, fit.k, n, own_at))
    run.run[IC_SITES_MOST](parts, IP_RUN, InterpArgs(own_at, most_at, 0, 0, n))
    var most = _reached(run, most_at, most_at + parts, parts, True)
    run.run[IC_SITES_DETERMINE](parts, 2 * IP_RUN, InterpArgs(own_at, held_at, most, 0, n))
    var held = run.values(held_at, parts)
    for r in range(parts):  # driver-loop: over the runs of B-splines
        if held[r] == 0.0:
            return False
    return True


def qr_words(fit: LeastSquares, n: Int) -> Int:
    """The words `qr_solve` takes for a fit of n coefficients."""
    var wide = fit.k + 1
    var units = (n - fit.k) * _runs(fit.m, n - fit.k)
    return 2 * fit.m * wide + units * wide * (3 * wide + fit.before * fit.after)


def qr_solve[DEVICE: Bool](mut run: InterpRun[DEVICE], fit: LeastSquares, n: Int, at: Int) raises -> Bool:
    """The least-squares coefficients on the knots now at t_at as the lines of y, by the QR of the weighted table of
    B-splines (interpolate/spline_solve_cells.mojo THE QR), whose `qr_words` words begin at `at`; the table stays for
    `LeastSquares.residuals`. False: a B-spline has no site. Waits."""
    var k = fit.k
    var wide = k + 1
    var curves = fit.before * fit.after
    var runs = _runs(fit.m, n - k)
    var units = (n - k) * runs
    var turns_at = at
    var triangles_at = turns_at + 2 * fit.m * wide
    var sides_at = triangles_at + units * wide * wide
    var chain_at = sides_at + units * wide * curves
    run.run_spline[IC_BASIS](fit.m, 6 * wide * wide, InterpArgs(fit.t_at, fit.x_at, fit.table_at, fit.w_at, n, k), k)
    run.run_spline[IC_QR_RUN](units, 4 * wide * wide * IP_RUN,
                              InterpArgs(turns_at, 0, fit.table_at, 0, n, k, fit.m, runs, triangles_at), k)
    run.run_spline[IC_QR_SIDE](units * curves, 4 * wide * IP_RUN,
                               InterpArgs(turns_at, fit.y_at, fit.table_at, fit.w_at, n, k, fit.m, runs, sides_at,
                                          fit.after, units), k)
    run.system(wide * n, curves * n)
    for first in range(0, units, _QR_STEPS):  # driver-loop: over the launches of the chain
        var last = min(first + _QR_STEPS, units)
        run.run_spline[IC_QR_CHAIN](1, 4 * wide * wide * wide * (last - first),
                                    InterpArgs(0, 0, triangles_at, chain_at, n, k, 0, runs, 0, 0, first, last), k)
        run.run[IC_QR_TURN](curves, 4 * wide * wide * (last - first),
                            InterpArgs(0, 0, sides_at, chain_at, n, k, units, runs, 0, 0, first, last))
    return run.solve_general(1, n, 0, k, curves)


# ---------------------------------------------------------------- the periodic spline


def circle_knots(x: List[Float64], k: Int) -> List[Float64]:
    """The n + 2 k knots of a periodic spline through data at the n >= 2 places x: the places (odd k) or, inside, their
    middles (even k), and k more a side, a period away from the ones at the other end (scipy's _periodic_knots)."""
    return knots_of(x, k, KNOTS_RING, x[0], x[len(x) - 1])


def circle_words(n: Int, k: Int, curves: Int) -> Int:
    """The words `spline_around` keeps between its two systems."""
    return (n - 1) * (curves + k // 2)


def spline_around[DEVICE: Bool](mut run: InterpRun[DEVICE], x_at: Int, t_at: Int, y_at: Int, kept_at: Int, c_at: Int, k: Int,
                                n: Int, before: Int, after: Int) raises -> Bool:
    """The n + k - 1 coefficients at c_at, their axis in front, of the periodic splines of degree k >= 2 through the values
    (before, n, after) at y_at, the last of which is the first one again and is not read, over `circle_knots` at t_at;
    `circle_words` words from kept_at on (interpolate/spline_solve_cells.mojo THE PERIODIC SPLINE). False: singular.
    Waits."""
    var order = n - 1
    var half = k // 2
    var taken = min(half, order)
    var kept = order - taken
    var curves = before * after
    var words = InterpArgs(t_at, x_at, kept_at, y_at, order, k, kept, 0, 0, after, curves)
    if kept > 0:
        run.system((3 * half + 1) * kept, (curves + taken) * kept)
        run.run_spline[IC_WRAP_ROW](kept, 6 * (k + 1) * (k + 1), words, k)
        run.run[IC_LINES](curves * kept, 2, InterpArgs(0, y_at, 0, 0, n, kept, 0, 0, 0, after, curves, 0))
        if not run.solve_general(1, kept, half, half, curves + taken):
            return False
        run.run[IC_LINES]((curves + taken) * kept, 2,
                          InterpArgs(0, 0, 0, kept_at, 0, kept, 0, 0, 0, curves + taken, curves + taken, 1))
    run.system(taken * taken, curves * taken)
    run.run_spline[IC_WRAP_SMALL](taken * (taken + curves), 8 * (k + 1) * (k + 1), words, k)
    if not run.solve_full(1, taken, curves):
        return False
    run.run[IC_WRAP_JOIN]((order + k) * curves, 2 + 2 * taken,
                          InterpArgs(0, 0, kept_at, c_at, order, k, kept, 0, 0, 0, curves))
    return True


# ---------------------------------------------------------------- smoothing by knots


def _sum(parts: List[Float64]) -> Float64:
    var total = 0.0
    for g in range(len(parts)):  # small-loop(one number an interval)
        total += parts[g]
    return total


def close_to(s: Float64) -> Float64:
    """How near to s the sum of the squared residuals must come: a thousandth of it (scipy's own tolerance)."""
    return dv(dmul(dw(0.001), dw(s)))


struct WeightSearch(Movable):
    """The search for the weight of the squared jumps that makes the residual fp the s asked for. fp rises with the weight:
    a weight that is too light and one that is too heavy are found by steps of 1024 from 1, then halving between them in the
    logarithm."""
    var light: Float64
    var heavy: Float64
    #: the weight to try
    var weight: Float64
    #: the steps of 1024 taken, the halvings, and the most of these: the residual changes at most as the weight's square, so
    #: once ln 1024 / 2^h is below 1/1000 (h = 13) the interval holds a weight whose fp is s within a thousandth
    var widened: Int
    var halved: Int
    var most: Int

    def __init__(out self, most: Int = _P_HALVINGS):
        self.light = 0.0
        self.heavy = 0.0
        self.weight = 1.0
        self.widened = 0
        self.halved = 0
        self.most = most

    def goes_on(mut self, fp: Float64, s: Float64) -> Bool:
        """Whether another weight is to be tried after `weight` left fp: it is then the new `weight`."""
        if abs(fp - s) <= close_to(s):
            return False
        if fp < s:
            self.light = self.weight
        else:
            self.heavy = self.weight
        if self.light == 0.0 or self.heavy == 0.0:
            if self.widened >= _P_WIDENINGS:
                return False
            self.widened += 1
            self.weight = self.weight / 1024.0 if self.light == 0.0 else self.weight * 1024.0
        else:
            if self.halved >= self.most:
                return False
            self.halved += 1
            var middle = dv(dexp(ddiv(dw(dv(dlog(dw(self.light))) + dv(dlog(dw(self.heavy)))), dw(2.0))))
            if not (middle > self.light) or not (middle < self.heavy):
                return False
            self.weight = middle
        return True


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
                                  high: Float64, s: Float64, var held: List[Float64]) raises -> SmoothFit:
    """The smoothing spline of the module note for one curve, its coefficients line 0 of the run's y. held: the knots of the
    last fit of the same data, whole, from which the search goes on where the spline without any passes s by (FITPACK's
    curfit with iopt = 1)."""
    var k = fit.k
    var t = List[Float64](length=k + 1, fill=low)
    t.extend(List[Float64](length=k + 1, fill=high))
    var done = SmoothFit(t^)
    var fp = 0.0
    var rounds = 0
    var resumed = False  # (the held knots may be the interpolating spline's: that many are fitted, not ended on)
    while True:  # the rounds of knots: _KNOT_ROUNDS at most, each but the last with more knots
        var n = len(done.t) - k - 1
        if (n >= fit.m and not resumed) or rounds == _KNOT_ROUNDS:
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
        if len(held) > len(done.t):  # (once: the first round has no knots, and `held` is taken)
            done.t = held.copy()
            held.clear()
            resumed = True
            rounds += 1
            continue
        resumed = False
        if n >= fit.m:
            done.interpolates = True
            return done^
        var more = _more_knots(x, k, done.t, parts, s)
        if len(more) == len(done.t):
            done.interpolates = True
            return done^
        done.t = more^
        rounds += 1
    done.residual = fp
    var n = len(done.t) - k - 1
    var knots = n - k - 1
    if knots == 0 or abs(fp - s) <= close_to(s):
        fit.refine(run, n, 0)
        done.residual = _sum(fit.residuals(run, n))
        return done^
    run.run_spline[IC_JUMP](knots, 12 * (k + 1) * (k + 1), InterpArgs(fit.t_at, 0, fit.jumps_at, 0, n, k), k)
    var search = WeightSearch()
    var going = True
    while going:  # driver-loop: over the weights tried
        run.put(fit.weight_at, List[Float64](length=1, fill=search.weight))
        if not fit.solve(run, n, knots):
            done.made = False
            return done^
        done.residual = _sum(fit.residuals(run, n))
        going = search.goes_on(done.residual, s)
    fit.refine(run, n, knots)
    done.residual = _sum(fit.residuals(run, n))
    return done^
