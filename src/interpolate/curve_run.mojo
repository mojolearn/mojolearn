# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KNOTS ADDED ONE BY ONE, AND THE SMOOTHING OF SEVERAL CURVES ON THEM (lane w806, 2026-12-23): generate_knots, make_splrep and
make_splprep above s = 0, splprep, and splrep's periodic smoothing. The rule of the knots is scipy's own (_fitpack_repro.py
`_generate_knots_impl` and `add_knot`, which states FITPACK's fpcurf, fppara and fpperi in Python).

THE RULE. m sites x, D curves, s, acc = s / 1000. Begin with no knot inside. (Periodic: first the constant; where that leaves
more than s, one knot at site (m + 1) // 2.) A round fits the least-squares spline, whose residual at a site is the squared
weighted distance summed over the curves, and fp the sum of them all. fp below s + acc ends the search. Else `plus` knots
are added: 1 in the first round, then from the last round's p knots, which lowered fp by d,
    plus = min(2 p, max(int(p (fp - s) / d), p // 2, 1)),        (2 p for the inner term where d <= acc)
each one at the middle site (of an even number the later one) of the knot interval with the largest sum of residuals among
those with a site strictly inside, a site on a knot counting half to either side, and the residuals are made anew after
each. With as many knots as the spline through the data has, its knots are taken; at `nest` knots the search ends.

Then, on those knots, the weight of the squared jumps of the k-th derivative is raised until fp is s within acc
(interpolate/spline_run.mojo `WeightSearch`).

SERIAL BY NATURE: a knot's place is known only once the fit on the knots before it is made. Each fit is launches over the
sites and the coefficients. No state."""
from interpolate.admit import Held, InterpArray
from interpolate.run import InterpRun
from interpolate.spline_run import (
    LeastSquares, WeightSearch, _REFINED, _runs, circle_knots, circle_words, close_to, not_a_knot, spline_around, spline_through,
    through_knots,
)
from interpolate.words import (
    IC_JUMP, IC_LINES, IC_NORMAL, IC_RING_ROW, IC_RING_SMALL, IC_SITE_MISS, IC_SITE_REST, IC_WRAP_JOIN, IP_RUN, InterpArgs,
)


def middle_site(x: List[Float64], t: List[Float64], k: Int, misses: List[Float64]) -> Int:
    """The site that the rule makes a knot: -1 where no interval has a site strictly inside."""
    var best = -1
    var most = -1.0
    var site = 0
    var m = len(x)
    for g in range(k, len(t) - k - 1):  # small-loop(the knot intervals; one pass over the sites in all)
        var low = t[g]
        var high = t[g + 1]
        while site < m and x[site] < low:
            site += 1
        var sum = 0.0
        var i = site
        if i < m and x[i] == low:  # (an inner knot's site belongs to both its intervals)
            sum = misses[i] if g == k else misses[i] / 2.0
            i += 1
        var first = i
        while i < m and x[i] < high:
            sum += misses[i]
            i += 1
        if i < m and x[i] == high:
            sum += misses[i] if g == len(t) - k - 2 else misses[i] / 2.0
        if i > first and sum > most:
            most = sum
            best = first + (i - first) // 2
        site = i
    return best


def with_knot(t: List[Float64], value: Float64) -> List[Float64]:
    """The knots with one more, in its place."""
    var made = List[Float64](capacity=len(t) + 1)
    var placed = False
    for i in range(len(t)):  # small-loop(the knots)
        if not placed and t[i] > value:
            made.append(value)
            placed = True
        made.append(t[i])
    if not placed:
        made.append(value)
    return made^


def close_ring(mut t: List[Float64], k: Int, low: Float64, high: Float64):
    """The k knots beyond each end of a periodic spline's, a period away from the ones at the other end."""
    var n = len(t)
    var period = high - low
    t[k] = low
    t[n - k - 1] = high
    for j in range(1, k + 1):  # small-loop(the degree)
        t[k - j] = t[n - k - 1 - j] - period
        t[n - k - 1 + j] = t[k + j] + period


def knots_to_add(plus: Int, over: Float64, fell: Float64, acc: Float64) -> Int:
    """How many knots a round adds after one that added `plus` and lowered fp by `fell`; `over` is fp - s."""
    var wanted = 2 * plus
    if fell > acc:
        wanted = min(wanted, max(Int(min(Float64(plus) * over / fell, 1073741824.0)), plus // 2, 1))
    return wanted


struct CurveFit(Movable):
    """The words of the fits of D curves over m sites, the values (m, D): the open spline's are a LeastSquares'; a periodic
    one's last site is not a datum of its own (it is the first one again) and is not read."""
    var fit: LeastSquares
    var periodic: Bool
    var low: Float64
    var high: Float64
    #: the coefficients (n, D) of the last fit, the residual of each site, a periodic system's solved words, and the end
    var c_at: Int
    var misses_at: Int
    var solved_at: Int
    var end: Int

    def __init__(out self, m: Int, k: Int, curves: Int, periodic: Bool, low: Float64, high: Float64):
        # (a periodic spline through m sites has m + k - 1 coefficients, an open one m; one round may add past that)
        self.fit = LeastSquares(m - 1 if periodic else m, k, 1, curves, m + k + 1)
        self.periodic = periodic
        self.low = low
        self.high = high
        self.c_at = self.fit.end
        self.misses_at = self.c_at + (m + k + 1) * curves
        self.solved_at = self.misses_at + m
        self.end = self.solved_at + ((m + k + 1) * (curves + k + 1) if periodic else 0)

    def _ring[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int, step: Bool = False) raises -> Bool:
        """The coefficients of the periodic spline of n - k unknowns at c_at (interpolate/curve_cells.mojo); `step`: what they
        lack is added to those there, the data's products being those of what they leave (`refine`). Waits."""
        var k = self.fit.k
        var curves = self.fit.after
        var ring = n - k
        var wide = k + 1
        var taken = wide if ring > 2 * wide else ring
        var kept = ring - taken
        var words = InterpArgs(self.fit.jumps_at, self.c_at, self.solved_at, 1 if step else 0, ring, k, kept,
                               _runs(self.fit.m * wide, n), self.fit.runs_at, self.fit.weight_at, curves)
        var work = 8 * wide * wide
        if kept > 0:
            run.system((wide + 1) * kept, (curves + taken) * kept)
            run.run[IC_RING_ROW]((wide + 1 + curves + taken) * kept, work, words)
            if not run.solve_definite(1, kept, wide, curves + taken):
                return False
            run.run[IC_LINES]((curves + taken) * kept, 2,
                              InterpArgs(0, 0, 0, self.solved_at, 0, kept, 0, 0, 0, curves + taken, curves + taken, 1))
        run.system(taken * taken, curves * taken)
        run.run[IC_RING_SMALL](taken * (taken + curves), 2 * wide * work, words)
        if not run.solve_full(1, taken, curves):
            return False
        run.run[IC_WRAP_JOIN](n * curves, 2 + 2 * taken,
                              InterpArgs(0, 0, self.solved_at, self.c_at, ring, 0, kept, 1 if step else 0, 0, 0, curves))
        return True

    def refine[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int, weighed: Bool) raises -> Bool:
        """The coefficients at c_at of the last `solve` (`weighed`: of a weight above 0) nearer by the steps of
        `LeastSquares.refine`; `lay` before another solve. False: singular, as the solve before was not. Waits."""
        var curves = self.fit.after
        if not self.periodic:
            self.fit.refine(run, n, n - self.fit.k - 1 if weighed else 0)
            run.run[IC_LINES](curves * n, 2, InterpArgs(0, 0, 0, self.c_at, 0, n, 0, 0, 0, curves, curves, 1))
            return True
        var parts = _runs(self.fit.m * (self.fit.k + 1), n)
        for _ in range(_REFINED):  # driver-loop: over the steps
            run.run[IC_SITE_REST](self.fit.m * curves, 4 * (self.fit.k + 1),
                                  InterpArgs(0, self.fit.y_at, self.fit.table_at, self.fit.w_at, n, self.fit.k, self.fit.m,
                                             curves, self.fit.rest_at, curves, self.c_at, 1))
            run.run[IC_NORMAL](curves * n * parts, 4 * IP_RUN,
                               InterpArgs(0, self.fit.rest_at, self.fit.table_at, self.fit.w_at, n, self.fit.k, self.fit.m,
                                          parts, self.fit.runs_at, curves, self.fit.k + 1))
            if not self._ring(run, n, True):
                return False
        return True

    def lay[DEVICE: Bool](self, mut run: InterpRun[DEVICE], t: List[Float64], jumps: Bool) raises:
        """The table and the products of a fit on the knots t; `jumps`: and the jumps of its k-th derivative."""
        var k = self.fit.k
        var n = len(t) - k - 1
        run.put(self.fit.t_at, t.copy())
        self.fit.table(run, n)
        if not jumps or n == k + 1:  # (one piece has no knot inside)
            return
        run.run_spline[IC_JUMP](n - k - 1, 12 * (k + 1) * (k + 1), InterpArgs(self.fit.t_at, 0, self.fit.jumps_at, 0, n, k), k)

    def solve[DEVICE: Bool](self, mut run: InterpRun[DEVICE], n: Int, weight: Float64) raises -> Bool:
        """The coefficients (n, D) at c_at of the least-squares spline, or (weight > 0) of the one that weighs the squared
        jumps with it, on the knots of the last `lay`. Waits."""
        run.put(self.fit.weight_at, List[Float64](length=1, fill=weight))
        if self.periodic:
            return self._ring(run, n)
        if not self.fit.solve(run, n, n - self.fit.k - 1 if weight > 0.0 else 0):
            return False
        var curves = self.fit.after
        run.run[IC_LINES](curves * n, 2, InterpArgs(0, 0, 0, self.c_at, 0, n, 0, 0, 0, curves, curves, 1))
        return True

    def misses[DEVICE: Bool](self, mut run: InterpRun[DEVICE]) raises -> List[Float64]:
        """Each site's residual of the fit at c_at (0 for a periodic one's last site). Waits."""
        var curves = self.fit.after
        run.run[IC_SITE_MISS](self.fit.m, 4 * curves * (self.fit.k + 1),
                              InterpArgs(0, self.fit.y_at, self.fit.table_at, self.fit.w_at, 0, self.fit.k, 0, 0,
                                         self.misses_at, self.c_at, curves))
        var found = run.values(self.misses_at, self.fit.m)
        if self.periodic:
            found.append(0.0)
        return found^

    def through(self, x: List[Float64]) -> List[Float64]:
        """The knots of the spline through the data."""
        return circle_knots(x, self.fit.k) if self.periodic else not_a_knot(x, self.fit.k, self.low, self.high)


def _total(parts: List[Float64]) -> Float64:
    var sum = 0.0
    for i in range(len(parts)):  # small-loop(one number a site)
        sum += parts[i]
    return sum


def _least[DEVICE: Bool](mut run: InterpRun[DEVICE], curve: CurveFit, t: List[Float64],
                         mut fp: Float64) raises -> List[Float64]:
    """The residuals of the least-squares spline on t, none where its equations are singular."""
    curve.lay(run, t, False)
    if not curve.solve(run, len(t) - curve.fit.k - 1, 0.0):
        return List[Float64]()
    var found = curve.misses(run)
    fp = _total(found)
    return found^


def grow_knots[DEVICE: Bool](mut run: InterpRun[DEVICE], curve: CurveFit, x: List[Float64], s: Float64, nest: Int,
                             var start: List[Float64]) raises -> List[List[Float64]]:
    """The knots of every round of the rule (module note), the last ones the answer. start: knots to go on from (splprep's
    task 1), which count as one round's; none: from the beginning."""
    var k = curve.fit.k
    var m = len(x)
    var acc = close_to(s)
    var made = List[List[Float64]]()
    var least = 2 * (k + 1)
    var most = m + 2 * k if curve.periodic else m + k + 1
    var fp = 0.0
    var plus = 1
    var measured = False  # whether fp is that of the round before
    var t = List[Float64](length=k + 1, fill=curve.low)
    t.extend(List[Float64](length=k + 1, fill=curve.high))
    if len(start) > 0:
        t = start^
    elif curve.periodic:
        close_ring(t, k, curve.low, curve.high)
        _ = _least(run, curve, t, fp)
        if fp - s < acc or most == least:
            made.append(t^)
            return made^
        measured = True
        t = with_knot(t, x[(m + 1) // 2 - 1])
        close_ring(t, k, curve.low, curve.high)
    for turn in range(most):  # the rounds: each but the last adds a knot
        made.append(t.copy())
        var before = fp
        var misses = _least(run, curve, t, fp)
        if len(misses) == 0:  # (a knot interval without a site of its own: the data's own knots serve)
            made.append(curve.through(x))
            return made^
        if fp - s < acc:
            return made^
        if len(t) == least:
            plus = 1
        elif measured:
            plus = knots_to_add(plus, fp - s, before - fp, acc)
        measured = True
        for j in range(plus):  # small-loop(the round's knots)
            var site = middle_site(x, t, k, misses)
            if site < 0:
                if j == 0:
                    return made^
                break
            t = with_knot(t, x[site])
            if curve.periodic:
                close_ring(t, k, curve.low, curve.high)
            if len(t) >= most:
                made.append(curve.through(x))
                return made^
            if len(t) >= nest:
                made.append(t^)
                return made^
            if j < plus - 1:
                var anew = 0.0
                misses = _least(run, curve, t, anew)
                if len(misses) == 0:
                    made.append(curve.through(x))
                    return made^
    return made^


def smooth_curves[DEVICE: Bool](mut run: InterpRun[DEVICE], curve: CurveFit, t: List[Float64], s: Float64,
                                mut fp: Float64) raises -> Bool:
    """The smoothest splines on the knots t whose residuals add up to s within acc, at the curves' c_at, and fp; the
    least-squares ones where t has no knot inside or even they leave s or more. False: singular. Waits."""
    var k = curve.fit.k
    var n = len(t) - k - 1
    var inside = len(t) > 2 * (k + 1)
    curve.lay(run, t, inside)
    if not curve.solve(run, n, 0.0):
        return False
    fp = _total(curve.misses(run))
    if not inside or fp >= s - close_to(s):
        if not curve.refine(run, n, False):
            return False
        fp = _total(curve.misses(run))
        return True
    var search = WeightSearch()
    var going = True
    while going:  # driver-loop: over the weights tried
        if not curve.solve(run, n, search.weight):
            return False
        fp = _total(curve.misses(run))
        going = search.goes_on(fp, s)
    if not curve.refine(run, n, True):
        return False
    fp = _total(curve.misses(run))
    return True


struct CurveJob(Movable):
    """What is asked of `curves_on_knots`: the sites, the values (m, D) where they lie (their owner names them after the run),
    the weights, the degree, s, the interval, the most
    knots, whether the spline is periodic; `given` every knot of the spline, none to be added, or (given_last) the knots an
    earlier fit ended on."""
    var x: List[Float64]
    var values: InterpArray
    var w: List[Float64]
    var curves: Int
    var k: Int
    var s: Float64
    var low: Float64
    var high: Float64
    var nest: Int
    var periodic: Bool
    var given: List[Float64]
    var given_last: Bool

    def __init__(out self, var x: List[Float64], var values: InterpArray, var w: List[Float64], k: Int, s: Float64,
                 low: Float64, high: Float64, periodic: Bool):
        self.curves = values.count() // max(len(x), 1)
        self.k = k
        self.s = s
        self.low = low
        self.high = high
        self.nest = len(x) + 2 * k + 3  # (above the knots of the spline through the data: no limit)
        self.periodic = periodic
        self.given = List[Float64]()
        self.given_last = False
        self.x = x^
        self.values = values^
        self.w = w^

    def fit(self) -> CurveFit:
        """Where the words of its fits are."""
        return CurveFit(len(self.x), self.k, self.curves, self.periodic, self.low, self.high)

    def loaded[DEVICE: Bool](self, curve: CurveFit) raises -> InterpRun[DEVICE]:
        """The run of its fits with the data."""
        var m = curve.fit.m
        var run = InterpRun[DEVICE](curve.end)
        run.put(curve.fit.x_at, _first(self.x, m))
        run.load(curve.fit.y_at, self.values.address, m * self.curves, self.values.lent)
        run.put(curve.fit.w_at, _first(self.w, m))
        return run^


def _first(values: List[Float64], count: Int) -> List[Float64]:
    """The first `count` numbers, copied once for the run that keeps them."""
    var made = List[Float64](capacity=count)
    made.extend(Span(values)[0:count])
    return made^


struct CurveAnswer[DEVICE: Bool](Movable):
    """The knots, the coefficients (n, D) where they were made, the residual, and whether the equations could be solved."""
    var t: List[Float64]
    var c: Held[Self.DEVICE]
    var fp: Float64
    var made: Bool

    def __init__(out self):
        self.t = List[Float64]()
        self.c = Held[Self.DEVICE]()
        self.fp = 0.0
        self.made = False


def curves_through[DEVICE: Bool](x: List[Float64], values: InterpArray, k: Int, periodic: Bool, low: Float64,
                                 high: Float64) raises -> CurveAnswer[DEVICE]:
    """The splines through the values (m, D) at the sites x, make_interp_spline's with bc_type None or 'periodic' (one of
    degree 1 or 0 has no condition at its ends), on the interval [low, high] around the sites (a closed one's is theirs)."""
    var m = len(x)
    var curves = values.count() // m
    var ring = periodic and k >= 2
    var answer = CurveAnswer[DEVICE]()
    if k == 0:  # each value from its site to the next one
        answer.t = through_knots(x, k, low, high)
        answer.made = True
        if not values.lent:
            answer.c = Held[DEVICE](values.numbers())
            return answer^
        var same = InterpRun[DEVICE](m * curves)
        same.load(0, values.address, m * curves, True)
        same.finish()
        answer.c = Held[DEVICE](same^, 0, m * curves)
        return answer^
    answer.t = circle_knots(x, k) if ring else through_knots(x, k, low, high)
    var n = len(answer.t) - k - 1
    var t_at = m
    var y_at = t_at + len(answer.t)
    var kept_at = y_at + m * curves
    var c_at = kept_at + (circle_words(m, k, curves) if ring else 0)
    var run = InterpRun[DEVICE](c_at + n * curves)
    run.put(0, x.copy())
    run.put(t_at, answer.t.copy())
    run.load(y_at, values.address, m * curves, values.lent)
    if ring:
        answer.made = spline_around(run, 0, t_at, y_at, kept_at, c_at, k, m, 1, curves)
    else:
        answer.made = spline_through(run, 0, t_at, y_at, c_at, k, m, 1, curves)
    run.finish()
    answer.c = Held[DEVICE](run^, c_at, n * curves)
    return answer^


def knots_of_rounds[DEVICE: Bool](job: CurveJob) raises -> List[List[Float64]]:
    """generate_knots' answer: the knots of every round."""
    var curve = job.fit()
    var run = job.loaded[DEVICE](curve)
    var made = grow_knots(run, curve, job.x, job.s, job.nest, List[Float64]())
    run.finish()
    return made^


def curves_on_knots[DEVICE: Bool](job: CurveJob) raises -> CurveAnswer[DEVICE]:
    """The smoothing splines of the module note."""
    var curve = job.fit()
    var run = job.loaded[DEVICE](curve)
    var answer = CurveAnswer[DEVICE]()
    var none = 2 * (job.k + 1)
    if job.s > 0.0 and len(job.given) > none:
        # one polynomial (of a closed curve a constant) that leaves s or less is the smoothest of all, whatever the knots
        # (FITPACK's answer too); without knots given the rounds begin with it
        var plain = List[Float64](length=job.k + 1, fill=job.low)
        plain.extend(List[Float64](length=job.k + 1, fill=job.high))
        if job.periodic:
            close_ring(plain, job.k, job.low, job.high)
        var left = 0.0
        if (len(_least(run, curve, plain, left)) > 0 and left - job.s < close_to(job.s)
                and curve.refine(run, len(plain) - job.k - 1, False)):
            run.finish()
            answer.c = Held[DEVICE](run^, curve.c_at, (job.k + 1) * job.curves)
            answer.t = plain^
            answer.fp = left
            answer.made = True
            return answer^
    if len(job.given) > 0 and not job.given_last:
        answer.t = job.given.copy()
    else:
        var rounds = grow_knots(run, curve, job.x, job.s, job.nest, job.given.copy())
        answer.t = rounds.pop()
    var fp = 0.0
    answer.made = smooth_curves(run, curve, answer.t, job.s, fp)
    answer.fp = fp
    run.finish()
    answer.c = Held[DEVICE](run^, curve.c_at, (len(answer.t) - job.k - 1) * job.curves)
    return answer^
