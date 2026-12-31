# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FITS OF SURFACES (lane w806, 2026-12-23): tensor products of B-splines by least squares, on given knots and on knots
added until the surface is near enough, and smoothed on them: bisplrep, SmoothBivariateSpline, LSQBivariateSpline and the
three classes on the sphere through scattered points (interpolate/surface_cells.mojo), RectBivariateSpline on a grid.

THE EQUATIONS OF SCATTERED POINTS may be singular (a patch without a point): the answer is then the least-squares surface
of the least coefficients. It is found from the regular equations M + d I, d a part max(eps^2, 2^-40) of the points' mean
squared weight a patch, by steps c += (M + d I)^-1 (b - M c), each from the data's own distances: a direction the data
determine is right to rounding after _STEPS of them, one they do not determine stays 0. So eps, FITPACK's threshold of the
rank, counts from 1e-6 on: below it the squares of the products have no digits left to tell.

THE KNOTS OF SCATTERED POINTS, one a round. FITPACK's surfit (Dierckx, IMA J. Numer. Anal. 1, 1981) is known here from its
description, not from its output; the rule, as it is computed: begin with the polynomial. While the least-squares surface
leaves fp > s + s / 1000, let f(g) be the sum of the squared weighted distances of the points between two neighbouring
knots of an axis; take the interval with the largest f over both axes, those of an axis that has its most knots left out,
the first of equal ones; the knot is the points' mean place weighted by those squares. A knot more than ten times nearer
to one end of its interval than to the other is not added, and the next largest interval is taken. The search ends without
reaching s where no axis may have more (nxest, nyest), no interval is left, or there are more coefficients than points.

THE KNOTS OF A GRID, by rows and columns: interpolate/curve_run.mojo's rule for each axis on the sums of its rows' squared
distances, a round adding to one axis: the one asking for fewer knots, and, where they ask for as many, the other one than
the last round's.

THE SMOOTHING. |J|^2 of both axes (each jump of the k-th derivative times (L / G)^k / k! for G intervals over the length L,
FITPACK's scale, so that neither axis's unit decides) times a weight that is raised until fp is s within s / 1000
(interpolate/spline_run.mojo `WeightSearch`). On a grid the coefficients are the smoothing along one axis of the smoothing
along the other: two of the one-dimensional fits, each over all the lines of the other axis at once.

SERIAL BY NATURE: where a knot goes is known only once the fit before it is made. OF POINTS LENT ON THE DEVICE (lane w1281) every
array is read there, and three words a run of each patch's points come home a round, which the next knot is chosen by. No state."""
from core.d64_words import ddiv, dmul, dv, dw
from interpolate.admit import Held, InterpArray, ip_ranges_of
from interpolate.curve_run import close_ring, knots_to_add, middle_site, with_knot
from interpolate.places import FitKnots, Places, knots_laid
from interpolate.run import InterpRun
from interpolate.spline_run import LeastSquares, WeightSearch, _runs, circle_words, close_to, not_a_knot, spline_around
from interpolate.surface_cells import POLE_SMOOTH, POLE_VALUE
from interpolate.words import (
    KNOTS_RING, IC_AROUND, IC_WAVE, IC_BALL_ADD, IC_BALL_BAND, IC_BALL_HALF, IC_BALL_SIDE, IC_FOLD, IC_GRID_MISS, IC_JUMP, IC_LINES, IC_MEAN_PART, IC_PATCH_ADD,
    IC_PATCH_BAND, IC_PATCH_MISS, IC_PATCH_REST, IC_PATCH_RUN, IC_PATCH_SIDE, IC_PATCH_SPREAD, IC_PATCH_TABLE, IC_TAKE, IP_RUN,
    InterpArgs, PATCH_HEAD,
)

#: The steps of a solve (module note).
comptime _STEPS = 6
#: 2^30: the weight, times the data's, at which a jump counts for all: what is left of one is 1e-9 of it, and the steps of
#: the solve still find the rest to rounding.
comptime _STIFF = Float64(1073741824.0)
#: 2^-40
comptime _LEAST_PART = Float64(9.094947017729282e-13)


struct Ball(Copyable, Movable):
    """The conditions of a function on a sphere: at each pole the kind (POLE_*) and a value it must take."""
    var on: Bool
    var low: Int
    var high: Int
    var low_fixed: Bool
    var high_fixed: Bool
    var low_value: Float64
    var high_value: Float64

    def __init__(out self, on: Bool):
        self.on = on
        self.low = POLE_SMOOTH
        self.high = POLE_SMOOTH
        self.low_fixed = False
        self.high_fixed = False
        self.low_value = 0.0
        self.high_value = 0.0


struct Column(Copyable, Movable, Sized):
    """A number a point (lane w1281): a host list, or where a session lends them on the device, or 1 for every point."""
    var words: List[Float64]
    var address: Int
    var n: Int
    var lent: Bool
    #: the least and the greatest (0 and 0 for none, and for a host list of a function's own)
    var low: Float64
    var high: Float64

    def __init__(out self, var words: List[Float64]):
        """A function's own numbers."""
        self.address = 0
        self.n = len(words)
        self.lent = False
        self.low = 0.0
        self.high = 0.0
        self.words = words^

    def __init__(out self, array: InterpArray) raises:
        """The finite numbers of an array of the call: of a lent one two a block come home."""
        self.address = array.address
        self.n = array.count()
        self.lent = array.lent and self.n > 0
        self.low = 0.0
        self.high = 0.0
        self.words = List[Float64]()
        if self.n > 0:
            var low = List[Float64]()
            var high = List[Float64]()
            ip_ranges_of(array, self.n, 1, low, high)
            self.low = low[0]
            self.high = high[0]
        if not self.lent:
            self.words = array.numbers()

    @staticmethod
    def of_run(address: Int, n: Int) -> Column:
        """The n words of another run at `address`, in that run's own memory; it is named after the last launch that reads them."""
        var made = Column(List[Float64]())
        made.address = address
        made.n = n
        made.lent = True
        return made^

    @staticmethod
    def ones(n: Int, there: Bool) -> Column:
        """1 for each of n points; `there`: they are wanted on the device, where no list goes."""
        var made = Column(List[Float64](length=0 if there else n, fill=1.0))
        made.n = n
        made.low = 1.0
        made.high = 1.0
        return made^

    def __len__(self) -> Int:
        return self.n

    def lay[DEVICE: Bool](self, mut run: InterpRun[DEVICE], at: Int) raises:
        """The numbers to the words of the run from `at` on."""
        if self.lent:
            run.load(at, self.address, self.n, True)
        elif len(self.words) == self.n:
            run.put(at, self.words.copy())
        else:
            run.fill(at, self.n, 1.0)


struct Points(Copyable, Movable):
    """m scattered points: their outer and inner coordinates, the data and the weights."""
    var x: Column
    var y: Column
    var z: List[Float64]
    #: the data where a session lends them on the device (lane w912): `z` is then empty
    var there: InterpArray
    var w: Column
    #: whether one of the four was lent: the coefficients then stay on the device
    var stays: Bool

    def __init__(out self, var x: Column, var y: Column, z: InterpArray, var w: Column) raises:
        """The data an array of the call, on the side it is on."""
        self.stays = x.lent or y.lent or z.lent or w.lent
        self.x = x^
        self.y = y^
        self.z = List[Float64]()
        self.there = InterpArray()
        self.w = w^
        if z.lent:
            self.there = z.copy()
        else:
            self.z = z.numbers()

    def lay_data[DEVICE: Bool](self, mut run: InterpRun[DEVICE], at: Int) raises:
        """The data to the words of the run from `at` on."""
        if self.there.lent:
            run.load(at, self.there.address, len(self.x), True)
        else:
            run.put(at, self.z.copy())


struct Spread(Movable):
    """The squared distances of a surface: all of them, and those of each interval of both axes, plain and times the place."""
    var fp: Float64
    var over: List[Float64]
    var over_place: List[Float64]
    var across: List[Float64]
    var across_place: List[Float64]

    def __init__(out self, gx: Int, gy: Int):
        self.fp = 0.0
        self.over = List[Float64](length=gx, fill=0.0)
        self.over_place = List[Float64](length=gx, fill=0.0)
        self.across = List[Float64](length=gy, fill=0.0)
        self.across_place = List[Float64](length=gy, fill=0.0)


def _jump_scale(t: List[Float64], k: Int) -> Float64:
    """The square of (L / G)^k / k! for the G intervals of the knots t over the length L."""
    var n = len(t) - k - 1
    var each = ddiv(dw(t[n] - t[k]), dw(Float64(n - k)))
    var scale = dw(1.0)
    for e in range(k):  # small-loop(the degree)
        scale = dmul(scale, ddiv(each, dw(Float64(e + 1))))
    return dv(dmul(scale, scale))


def _whole_words(values: List[Int]) -> List[Float64]:
    """Integers as a head's words."""
    var words = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(the head)
        words.append(dv(UInt64(values[i])))
    return words^


struct SurfaceFit[DEVICE: Bool](Movable):
    """The fits of one set of points: the data go up once for as many coefficients as the room holds, and again only when the
    knots outgrow it."""
    var points: Points
    var ball: Ball
    var kx: Int
    var ky: Int
    var run: InterpRun[Self.DEVICE]
    #: the room: the most coefficients along each axis
    var most_x: Int
    var most_y: Int
    #: the knots, the coefficients along each axis (a ring's with one more, PatchGeo.ny), the intervals, the runs
    var tx: List[Float64]
    var ty: List[Float64]
    var nx: Int
    var ny: Int
    var gx: Int
    var gy: Int
    var runs: Int
    var unknowns: Int
    #: the points' squared weights added up (0 before the first `lay`); what is added to the diagonal, times the patches (before the
    #: first `lay` its share of the mass)
    var mass: Float64
    var part: Float64
    #: where the words are
    var table_at: Int
    var keys_at: Int
    var miss_at: Int
    var tx_at: Int
    var ty_at: Int
    var jx_at: Int
    var jy_at: Int
    var lam_at: Int
    var head_at: Int
    var c_at: Int
    var rest_at: Int
    var waves_at: Int
    var spread_at: Int
    var side_at: Int
    var runs_at: Int
    var half_at: Int

    def __init__(out self, var points: Points, var ball: Ball, kx: Int, ky: Int, eps: Float64) raises:
        self.kx = kx
        self.ky = ky
        self.run = InterpRun[Self.DEVICE](1)
        self.most_x = 0
        self.most_y = 0
        self.tx = List[Float64]()
        self.ty = List[Float64]()
        self.nx = 0
        self.ny = 0
        self.gx = 0
        self.gy = 0
        self.runs = 1
        self.unknowns = 0
        self.mass = 0.0  # (`_open` adds the weights up, once they are laid)
        self.part = max(dv(dmul(dw(eps), dw(eps))), _LEAST_PART)
        self.points = points^
        self.ball = ball^
        self.table_at = 0
        self.keys_at = 0
        self.miss_at = 0
        self.tx_at = 0
        self.ty_at = 0
        self.jx_at = 0
        self.jy_at = 0
        self.lam_at = 0
        self.head_at = 0
        self.c_at = 0
        self.rest_at = 0
        self.waves_at = 0
        self.spread_at = 0
        self.side_at = 0
        self.runs_at = 0
        self.half_at = 0

    def _open(mut self, nx: Int, ny: Int) raises:
        """Room for nx x ny coefficients, the data in it."""
        var m = len(self.points.x)
        var wide = (self.kx + 1) * (self.ky + 1)
        self.most_x = nx
        self.most_y = ny
        self.table_at = 4 * m
        self.keys_at = self.table_at + m * (self.kx + self.ky + 4)
        self.miss_at = self.keys_at + m
        self.tx_at = self.miss_at + m
        self.ty_at = self.tx_at + nx + self.kx + 1
        self.jx_at = self.ty_at + ny + self.ky + 1
        self.jy_at = self.jx_at + nx * (self.kx + 2)
        self.lam_at = self.jy_at + ny * (self.ky + 2)
        self.head_at = self.lam_at + 3
        self.c_at = self.head_at + PATCH_HEAD
        self.rest_at = self.c_at + nx * ny
        self.waves_at = self.rest_at + nx * ny
        self.spread_at = self.waves_at + 2 * ny
        # (P R <= P + m / IP_RUN + 1 for every number P of patches)
        var units = nx * ny + m // IP_RUN + 1
        self.side_at = self.spread_at + 3 * units
        self.runs_at = self.side_at + units * wide
        self.half_at = self.runs_at + units * wide * wide
        var end = self.half_at + (nx * ny * (nx * ny + 6) if self.ball.on else 0)
        self.run.finish()
        self.run = InterpRun[Self.DEVICE](end)
        self.points.x.lay(self.run, 0)
        self.points.y.lay(self.run, m)
        self.points.lay_data(self.run, 2 * m)
        self.points.w.lay(self.run, 3 * m)
        if self.mass == 0.0:
            self._weigh(m)

    def _weigh(mut self, m: Int) raises:
        """The mass of the weights now in the run, by blocks of IP_RUN points whose sums are then added in order; and the part."""
        if self.points.w.low == 1.0 and self.points.w.high == 1.0:
            self.mass = Float64(m)  # (every weight is 1)
        else:
            var blocks = (m + IP_RUN - 1) // IP_RUN
            self.run.run[IC_MEAN_PART](blocks, 4 * IP_RUN, InterpArgs(2 * m, 3 * m, self.spread_at, 0, m))
            var sums = self.run.values(self.spread_at, 2 * blocks)
            for b in range(blocks):  # small-loop(two words a block)
                self.mass += sums[2 * b + 1]
        self.part = dv(dmul(dw(self.mass), dw(self.part)))

    def lay(mut self, tx: List[Float64], ty: List[Float64], jumps: Bool) raises:
        """The patches' products on these knots, `jumps`: and the jumps of the derivatives."""
        self.tx = tx.copy()
        self.ty = ty.copy()
        self._sized(len(tx), len(ty))
        self.run.put(self.tx_at, tx.copy())
        self.run.put(self.ty_at, ty.copy())
        var last = len(ty) - self.ky - 1
        var inside = List[Float64]()
        if self.ball.on:
            for j in range(self.ky + 1, last):  # small-loop(a ring's knots inside)
                inside.append(ty[j])
        self._products(jumps, FitKnots(Places(inside^), self.ky + 1, ty[self.ky], ty[last], True))

    def lay_given(mut self, over: FitKnots, across: FitKnots) raises:
        """`lay` without the jumps, on a caller's knots where they lie (interpolate/places.mojo `FitKnots`; a sphere's `across` is a
        ring)."""
        self._sized(over.n, across.n)
        over.lay(self.run, self.tx_at)
        across.lay(self.run, self.ty_at, self.waves_at)
        self._products(False, across)

    def _sized(mut self, count_x: Int, count_y: Int) raises:
        """The sizes that so many knots call for, and room for them."""
        self.nx = count_x - self.kx - 1
        var real = count_y - self.ky - 1
        self.ny = real + 1 if self.ball.on else real
        self.gx = self.nx - self.kx
        self.gy = real - self.ky
        self.runs = _runs(len(self.points.x), self.gx * self.gy)
        if self.nx > self.most_x or self.ny > self.most_y:  # (half as many again, so that the data go up a few times)
            self._open(max(self.nx + self.nx // 2, self.most_x), max(self.ny + self.ny // 2, self.most_y))

    def _products(mut self, jumps: Bool, ring: FitKnots) raises:
        """The patches' products on the knots now in the run; ring: a sphere's longitudes, which its conditions are made of."""
        var m = len(self.points.x)
        var head: List[Int] = [self.nx, self.ny, self.kx, self.ky, self.runs, self.runs_at, self.side_at, self.jx_at,
                               self.jy_at, self.lam_at, self.gy if self.ball.on else self.ny,
                               self.gy if self.ball.on else self.gy - 1, self.gy]
        self.unknowns = self.nx * self.ny
        if self.ball.on:
            self._conditions(head, ring)
        while len(head) < PATCH_HEAD:  # small-loop(the head)
            head.append(0)
        self.run.put(self.head_at, _whole_words(head))
        var wide = (self.kx + 1) * (self.ky + 1)
        self.run.run[IC_PATCH_TABLE](m, 12 * (self.kx + 1) * (self.kx + 1) + 12 * (self.ky + 1) * (self.ky + 1),
                                     InterpArgs(self.head_at, self.tx_at, self.ty_at, 0, m, self.table_at, self.keys_at, 3 * m))
        self.run.sort_places(self.keys_at, m)
        self.run.run[IC_PATCH_RUN](self.gx * self.gy * self.runs * wide, 4 * wide * min(m, IP_RUN),
                                   InterpArgs(self.head_at, self.keys_at, self.table_at, 0, m))
        if not jumps:
            return
        self.run.run[IC_JUMP](self.gx - 1, 12 * (self.kx + 1) * (self.kx + 1),
                              InterpArgs(self.tx_at, 0, self.jx_at, 0, self.nx, self.kx))
        self.run.run[IC_JUMP](head[11], 12 * (self.ky + 1) * (self.ky + 1),
                              InterpArgs(self.ty_at, 0, self.jy_at, 0, self.ny, self.ky))

    def _conditions(mut self, mut head: List[Int], knots: FitKnots) raises:
        """The unknowns under the poles' conditions, and the coefficients of the longitude's cosine and sine: the periodic cubic
        splines that take their values at the knots, made on the column."""
        var ring = self.gy
        head.append(self.ball.low)
        head.append(self.ball.high)
        var count = 0
        var numbers = List[Int]()
        for e in range(2):  # small-loop(the two poles)
            var kind = self.ball.low if e == 0 else self.ball.high
            var fixed = self.ball.low_fixed if e == 0 else self.ball.high_fixed
            numbers.append(0 if fixed else count + 1)
            count += 0 if fixed else 1
            numbers.append(count)
            count += ring if kind == POLE_VALUE else (2 if kind == POLE_SMOOTH else 0)
        numbers.append(count)
        count += (self.nx - 4) * ring
        self.unknowns = count
        head.extend(numbers^)
        head.append(ring)
        head.append(count)
        head.append(self.waves_at)
        head.append(self.half_at)
        var places = ring + 1
        var t_at = places
        var values_at = t_at + places + 2 * self.ky
        var kept_at = values_at + 2 * places
        var made_at = kept_at + circle_words(places, self.ky, 2)
        var waves = InterpRun[Self.DEVICE](made_at + 2 * (places + self.ky - 1))
        knots.lay_line(waves, 0)
        knots_laid(waves, 0, places, t_at, self.ky, KNOTS_RING)
        waves.run[IC_WAVE](places, 60, InterpArgs(0, values_at, 0, 0, places))
        if not spline_around(waves, 0, t_at, values_at, kept_at, made_at, self.ky, places, 1, 2):
            raise Error("LinAlgError: the longitude's knots do not determine a periodic spline")
        # (by way of `rest_at`, 2 ring words of its nx ny, which no step reads before it writes them)
        self.run.load(self.rest_at, waves.address(made_at), 2 * ring, Self.DEVICE)
        self.run.run[IC_AROUND](2 * self.ny, 1, InterpArgs(self.rest_at, self.waves_at, 0, 0, ring, self.ny))
        self.run.finish()
        waves.finish()  # (its words were read by the copy above)

    def solve(mut self, weight: Float64) raises -> Bool:
        """The coefficients at c_at of the least-squares surface, or (weight > 0) of the one that weighs the jumps with it (`lay`
        with `jumps`), and the points' distances at miss_at. False: the equations could not be solved."""
        var m = len(self.points.x)
        var size = self.nx * self.ny
        var ball = self.ball.on
        var order = self.unknowns
        var words: List[Float64] = [0.0, 0.0, self.part / Float64(self.gx * self.gy)]
        if weight > 0.0:
            words[0] = dv(dmul(dw(weight), dw(_jump_scale(self.tx, self.kx))))
            words[1] = dv(dmul(dw(weight), dw(_jump_scale(self.ty, self.ky))))
        self.run.put(self.lam_at, words^)
        var wide = (self.kx + 1) * (self.ky + 1)
        var band: Int
        if ball:
            band = order - 1
            self.run.run[IC_BALL_HALF](size, 4 * (2 * self.kx + 3) * (2 * self.ky + 3) * wide, InterpArgs(self.head_at))
            self.run.system(order * order, order)
            self.run.run[IC_BALL_BAND](order * order, 8 * self.ny, InterpArgs(self.head_at))
        else:
            band = min((self.kx + 1 if weight > 0.0 else self.kx) * self.ny + self.ky, order - 1)
            self.run.system((band + 1) * order, order)
            self.run.run[IC_PATCH_BAND]((band + 1) * order, 4 * wide, InterpArgs(self.head_at))
        var start = List[Float64](length=size, fill=0.0)
        if ball:  # (the poles' given values: the steps add nothing there)
            for j in range(self.ny):  # small-loop(two rows of coefficients a pole)
                if self.ball.low_fixed:
                    start[j] = self.ball.low_value
                    if self.ball.low != POLE_VALUE:
                        start[self.ny + j] = self.ball.low_value
                if self.ball.high_fixed:
                    start[size - self.ny + j] = self.ball.high_value
                    if self.ball.high != POLE_VALUE:
                        start[size - 2 * self.ny + j] = self.ball.high_value
        self.run.put(self.c_at, start^)
        var miss = InterpArgs(self.head_at, 2 * m, self.table_at, self.miss_at, m, self.c_at, 0, 3 * m)
        for step in range(_STEPS):  # driver-loop: over the steps of the solve
            self.run.run[IC_PATCH_MISS](m, 4 * wide, miss)
            self.run.run[IC_PATCH_SIDE](self.gx * self.gy * self.runs * wide, 6 * min(m, IP_RUN),
                                        InterpArgs(self.head_at, self.keys_at, self.table_at, self.miss_at, m))
            self.run.run[IC_PATCH_REST](size, 4 * wide + 40, InterpArgs(self.head_at, self.rest_at, 0, 0, 0, self.c_at))
            if ball:
                self.run.run[IC_BALL_SIDE](order, 4 * self.ny, InterpArgs(self.head_at, self.rest_at))
            else:
                self.run.run[IC_LINES](order, 2, InterpArgs(0, self.rest_at, 0, 0, order, order, 0, 0, 0, 1, 1, 0))
            if step > 0:
                self.run.solve_again(order, band, 1)
            elif not self.run.solve_definite(1, order, band, 1):
                return False
            if ball:
                self.run.run[IC_BALL_ADD](size, 8, InterpArgs(self.head_at, 0, 0, 0, 0, self.c_at))
            else:
                self.run.run[IC_PATCH_ADD](size, 2, InterpArgs(self.head_at, 0, 0, 0, 0, self.c_at))
        self.run.run[IC_PATCH_MISS](m, 4 * wide, miss)
        return True

    def spread(mut self) raises -> Spread:
        """The squared distances of the last `solve`. Waits."""
        var m = len(self.points.x)
        var units = self.gx * self.gy * self.runs
        self.run.run[IC_PATCH_SPREAD](units, 8 * min(m, IP_RUN),
                                      InterpArgs(self.head_at, self.keys_at, 0, self.miss_at, m, 0, m, self.spread_at))
        var found = self.run.values(self.spread_at, 3 * units)
        var made = Spread(self.gx, self.gy)
        for u in range(units):  # small-loop(three words a run of a patch's points, in order)
            var patch = u // self.runs
            var i = patch // self.gy
            var j = patch - i * self.gy
            made.fp += found[3 * u]
            made.over[i] += found[3 * u]
            made.over_place[i] += found[3 * u + 1]
            made.across[j] += found[3 * u]
            made.across_place[j] += found[3 * u + 2]
        return made^

    def coefficients(mut self) raises -> Held[Self.DEVICE]:
        """The coefficients that the knots call for, (nx, len(ty) - ky - 1), after `spread`, whose wait was the last solve's: with
        the run that made them, the end of the fits, whose words go along; of data on the host they come home here, where their
        field is. A ring's rows lose the one coefficient more, by one pass at home or by one launch."""
        var at = self.c_at
        var count = self.nx * self.ny
        var kept = self.ny - 1
        if not self.points.stays:
            var held = self.run.values(self.c_at, count)
            if not self.ball.on:
                return Held[Self.DEVICE](held^)
            var made = List[Float64](capacity=self.nx * kept)
            for i in range(self.nx):  # PACK: a ring's rows
                for j in range(kept):
                    made.append(held[i * self.ny + j])
            return Held[Self.DEVICE](made^)
        if self.ball.on:
            var places = List[Int32](capacity=kept)
            for j in range(kept):  # admission: the coefficients' numbers
                places.append(Int32(j))
            self.run.lay_places(places^)
            count = self.nx * kept
            at = self.rest_at  # where the last step's words were
            self.run.run[IC_TAKE](count, 1, InterpArgs(self.c_at, at, 0, 0, self.ny, kept, 0, 0, 0, 1))
            self.run.finish()
        var run = InterpRun[Self.DEVICE](1)
        swap(run, self.run)
        return Held[Self.DEVICE](run^, at, count)


struct Surface[DEVICE: Bool](Movable):
    """The knots, the coefficients (nx, ny) row by row where they were made, the residual, and FITPACK's flag: 0 s was reached, 1 at the most
    knots, 3 after the most weights, 4 with more coefficients than points, 5 where no interval is left for a knot, -1 not solved."""
    var tx: List[Float64]
    var ty: List[Float64]
    #: a caller's own knots, both axes', in the place of tx and ty; else none
    var given: List[FitKnots]
    var c: Held[Self.DEVICE]
    var fp: Float64
    var flag: Int

    def __init__(out self, var tx: List[Float64], var ty: List[Float64]):
        self.tx = tx^
        self.ty = ty^
        self.given = List[FitKnots]()
        self.c = Held[Self.DEVICE]()
        self.fp = 0.0
        self.flag = 0


def _next_knot(mut found: Spread, tx: List[Float64], ty: List[Float64], kx: Int, ky: Int, more_x: Bool, more_y: Bool,
               mut value: Float64) -> Int:
    """The rule's next knot: 1 it belongs to the outer axis, 2 to the inner one, 0 there is none."""
    while True:  # each turn but the last takes one interval out
        var most = 0.0
        var best = -1
        var outer = True
        if more_x:
            for g in range(len(found.over)):  # small-loop(the intervals)
                if found.over[g] > most:
                    most = found.over[g]
                    best = g
        if more_y:
            for g in range(len(found.across)):  # small-loop(the intervals)
                if found.across[g] > most:
                    most = found.across[g]
                    best = g
                    outer = False
        if best < 0:
            break
        value = dv(ddiv(dw(found.over_place[best] if outer else found.across_place[best]), dw(most)))
        var low = tx[kx + best] if outer else ty[ky + best]
        var high = tx[kx + best + 1] if outer else ty[ky + best + 1]
        if value > low and value < high and high - value <= 10.0 * (value - low) and value - low <= 10.0 * (high - value):
            return 1 if outer else 2
        if outer:
            found.over[best] = 0.0
        else:
            found.across[best] = 0.0
    return 0


def _without_jumps[DEVICE: Bool](mut fit: SurfaceFit[DEVICE], var tx: List[Float64],
                                 var ty: List[Float64]) raises -> Surface[DEVICE]:
    """The least-squares surface among those without a jump, what every weight of the jumps leaves at last: in the plane one
    polynomial, on the ends' knots alone; on a sphere, on the knots its search begins with (one longitude inside), a cubic
    of the angle from the pole, found with the jumps weighed _STIFF times the data. Its coefficients stay the fit's: a caller
    that takes it asks for them."""
    var made = Surface[DEVICE](tx^, ty^)
    fit.lay(made.tx, made.ty, fit.ball.on)
    if not fit.solve(dv(dmul(dw(_STIFF), dw(fit.mass))) if fit.ball.on else 0.0):
        made.flag = -1
        return made^
    made.fp = fit.spread().fp
    return made^


def smooth_surface[DEVICE: Bool](mut fit: SurfaceFit[DEVICE], var tx: List[Float64], var ty: List[Float64], s: Float64,
                                 most_tx: Int, most_ty: Int) raises -> Surface[DEVICE]:
    """The smoothing surface of the module note, the search for knots begun with these. most_tx and most_ty: the most knots of
    each axis, the ends' among them. A surface without a jump that leaves s or less is the smoothest of all: the answer."""
    var kx = fit.kx
    var ky = fit.ky
    var made = Surface[DEVICE](tx^, ty^)
    var acc = close_to(s)
    var begun_x = made.tx.copy()
    var begun_y = made.ty.copy()
    if not fit.ball.on and s > 0.0 and (len(begun_x) > 2 * (kx + 1) or len(begun_y) > 2 * (ky + 1)):
        var plain_x = List[Float64](length=kx + 1, fill=begun_x[0])
        plain_x.extend(List[Float64](length=kx + 1, fill=begun_x[len(begun_x) - 1]))
        var plain_y = List[Float64](length=ky + 1, fill=begun_y[0])
        plain_y.extend(List[Float64](length=ky + 1, fill=begun_y[len(begun_y) - 1]))
        var plain = _without_jumps(fit, plain_x^, plain_y^)
        if plain.flag == 0 and plain.fp - s < acc:
            plain.c = fit.coefficients()
            return plain^
    for _ in range(most_tx + most_ty + 1):  # the rounds: each but the last adds a knot
        fit.lay(made.tx, made.ty, False)
        if not fit.solve(0.0):
            made.flag = -1
            return made^
        var found = fit.spread()
        made.fp = found.fp
        if made.fp - s < acc or made.fp == 0.0:  # (met exactly: s = 0 too)
            break
        if fit.unknowns > len(fit.points.x):
            made.flag = 4
            break
        var more_x = len(made.tx) < most_tx
        var more_y = len(made.ty) < most_ty
        if not more_x and not more_y:
            made.flag = 1
            break
        var value = 0.0
        var axis = _next_knot(found, made.tx, made.ty, kx, ky, more_x, more_y, value)
        if axis == 0:
            made.flag = 5
            break
        if axis == 1:
            made.tx = with_knot(made.tx, value)
        else:
            made.ty = with_knot(made.ty, value)
            if fit.ball.on:
                var low = made.ty[ky]
                var high = made.ty[len(made.ty) - ky - 1]
                close_ring(made.ty, ky, low, high)
    if made.flag != 0 or made.fp >= s - acc or (fit.gx == 1 and fit.gy == 1):
        made.c = fit.coefficients()
        return made^
    if fit.ball.on:
        var plain = _without_jumps(fit, begun_x^, begun_y^)
        if plain.flag == 0 and plain.fp - s < acc:
            plain.c = fit.coefficients()
            return plain^
    fit.lay(made.tx, made.ty, True)
    var search = WeightSearch()
    var going = True
    while going:  # driver-loop: over the weights tried
        if not fit.solve(search.weight):
            made.flag = -1
            return made^
        made.fp = fit.spread().fp
        going = search.goes_on(made.fp, s)
    if abs(made.fp - s) > acc:
        made.flag = 3
    made.c = fit.coefficients()
    return made^


def least_surface[DEVICE: Bool](var points: Points, var ball: Ball, var over: FitKnots, var across: FitKnots, kx: Int,
                                ky: Int, eps: Float64) raises -> Surface[DEVICE]:
    """The least-squares surface on given knots, read where they lie. The equations are a band of the outer degree times the inner
    coefficients: the axis with fewer of them is the inner one."""
    var nx = over.n - kx - 1
    var ny = across.n - ky - 1
    var made = Surface[DEVICE](List[Float64](), List[Float64]())
    points.stays = points.stays or over.given.lent or across.given.lent
    made.given.append(over^)
    made.given.append(across^)
    var lent = points.stays
    if ny > nx and not ball.on:
        swap(points.x, points.y)
        var other = SurfaceFit[DEVICE](points^, ball^, ky, kx, eps)
        other.lay_given(made.given[1], made.given[0])
        if not other.solve(0.0):
            made.flag = -1
            return made^
        made.fp = other.spread().fp
        made.c = other.coefficients()
        made.c.turn(ny, nx, lent)  # the axes as they were given
        return made^
    var fit = SurfaceFit[DEVICE](points^, ball^, kx, ky, eps)
    fit.lay_given(made.given[0], made.given[1])
    if not fit.solve(0.0):
        made.flag = -1
        return made^
    made.fp = fit.spread().fp
    made.c = fit.coefficients()
    return made^


# ---------------------------------------------------------------- a grid


struct GridFit[DEVICE: Bool](Movable):
    """The fits of the data (mx, my) of a grid: along the outer axis every column of the data at once, then along the inner one
    every row of those coefficients (interpolate/spline_run.mojo `LeastSquares`, two of them over one run's words)."""
    var over: LeastSquares
    var across: LeastSquares
    var run: InterpRun[Self.DEVICE]
    var nx: Int
    var ny: Int
    var z_at: Int
    var c_at: Int
    var miss_at: Int
    var fold_at: Int
    var scale_x: Float64
    var scale_y: Float64

    def __init__(out self, x: List[Float64], y: List[Float64], z: InterpArray, kx: Int, ky: Int) raises:
        var mx = len(x)
        var my = len(y)
        self.over = LeastSquares(mx, kx, 1, my, mx)
        # (the rows of the second fit are the first one's coefficients, mx at most)
        self.across = LeastSquares(my, ky, mx, 1, my)
        self.across.shift(self.over.end)
        self.z_at = self.over.y_at
        self.c_at = self.across.end
        self.miss_at = self.c_at + mx * my
        self.fold_at = self.miss_at + mx * my
        self.nx = 0
        self.ny = 0
        self.scale_x = 0.0
        self.scale_y = 0.0
        self.run = InterpRun[Self.DEVICE](self.fold_at + 2 * (mx + my) + 2 * mx * my // IP_RUN + 2)
        self.run.put(self.over.x_at, x.copy())
        self.run.load(self.z_at, z.address, mx * my, z.lent)
        self.run.put(self.over.w_at, List[Float64](length=mx, fill=1.0))
        self.run.put(self.across.x_at, y.copy())
        self.run.put(self.across.w_at, List[Float64](length=my, fill=1.0))

    def lay(mut self, tx: List[Float64], ty: List[Float64], jumps: Bool) raises:
        """The tables and products of the fit on these knots, `jumps`: and the jumps of the derivatives."""
        var kx = self.over.k
        var ky = self.across.k
        self.nx = len(tx) - kx - 1
        self.ny = len(ty) - ky - 1
        self.across.before = self.nx
        self.run.put(self.over.t_at, tx.copy())
        self.run.put(self.across.t_at, ty.copy())
        self.over.table(self.run, self.nx)
        self.scale_x = _jump_scale(tx, kx)
        self.scale_y = _jump_scale(ty, ky)
        if jumps:
            self.run.run[IC_JUMP](self.nx - kx - 1, 12 * (kx + 1) * (kx + 1),
                                  InterpArgs(self.over.t_at, 0, self.over.jumps_at, 0, self.nx, kx))
            self.run.run[IC_JUMP](self.ny - ky - 1, 12 * (ky + 1) * (ky + 1),
                                  InterpArgs(self.across.t_at, 0, self.across.jumps_at, 0, self.ny, ky))

    def solve(mut self, weight: Float64, last: Bool = False) raises -> Bool:
        """The coefficients (nx, ny) at c_at, the jumps of both axes weighed with `weight`, and the data's squared distances at
        miss_at. last: each axis's fit is refined (interpolate/spline_run.mojo `LeastSquares.refine`), `lay` before another
        solve. False: the equations are singular."""
        var kx = self.over.k
        var ky = self.across.k
        var mx = self.over.m
        var my = self.across.m
        self.run.put(self.over.weight_at, List[Float64](length=1, fill=dv(dmul(dw(weight), dw(self.scale_x)))))
        self.run.put(self.across.weight_at, List[Float64](length=1, fill=dv(dmul(dw(weight), dw(self.scale_y)))))
        if not self.over.solve(self.run, self.nx, self.nx - kx - 1 if weight > 0.0 else 0):
            return False
        if last:
            self.over.refine(self.run, self.nx, self.nx - kx - 1 if weight > 0.0 else 0)
        # the solutions, a line a column of the data, as the rows (nx, my) that the second fit reads
        self.run.run[IC_LINES](my * self.nx, 2,
                               InterpArgs(0, 0, 0, self.across.y_at, 0, self.nx, 0, 0, 0, my, my, 1))
        self.across.table(self.run, self.ny)
        if not self.across.solve(self.run, self.ny, self.ny - ky - 1 if weight > 0.0 else 0):
            return False
        if last:
            self.across.refine(self.run, self.ny, self.ny - ky - 1 if weight > 0.0 else 0)
        self.run.run[IC_LINES](self.nx * self.ny, 2,
                               InterpArgs(0, 0, 0, self.c_at, 0, self.ny, 0, 0, 0, 1, self.nx, 1))
        self.run.run[IC_GRID_MISS](mx * my, 4 * (kx + 1) * (ky + 1),
                                   InterpArgs(self.z_at, self.over.table_at, self.across.table_at, self.miss_at, mx, my, kx, ky,
                                              self.c_at, self.ny))
        return True

    def sums(mut self, rows: Bool) raises -> List[Float64]:
        """The squared distances of each row of the data added up, or of each column. Waits."""
        var lines = self.over.m if rows else self.across.m
        var terms = self.across.m if rows else self.over.m
        var runs = (terms + IP_RUN - 1) // IP_RUN
        self.run.run[IC_FOLD](lines * runs, 2 * min(terms, IP_RUN),
                              InterpArgs(self.miss_at, self.fold_at, 0, 0, terms, self.across.m if rows else 1,
                                         1 if rows else self.across.m, runs))
        var found = self.run.values(self.fold_at, lines * runs)
        var made = List[Float64](length=lines, fill=0.0)
        for i in range(lines):  # small-loop(the runs' sums of each line, in order)
            for r in range(runs):
                made[i] += found[i * runs + r]
        return made^


def _all(parts: List[Float64]) -> Float64:
    var total = 0.0
    for i in range(len(parts)):  # small-loop(one number a line)
        total += parts[i]
    return total


def _axis_grown(t: List[Float64], x: List[Float64], k: Int, misses: List[Float64], count: Int) -> List[Float64]:
    """The knots of an axis with up to `count` more (interpolate/curve_run.mojo's rule on the lines' squared distances), or
    those of the interpolating spline where they would be as many."""
    var made = t.copy()
    for _ in range(count):  # small-loop(the round's knots)
        var site = middle_site(x, made, k, misses)
        if site < 0:
            break
        made = with_knot(made, x[site])
        if len(made) >= len(x) + k + 1:
            return not_a_knot(x, k, t[0], t[len(t) - 1])
    return made^


def smooth_grid[DEVICE: Bool](x: List[Float64], y: List[Float64], z: InterpArray, kx: Int, ky: Int, s: Float64,
                              var tx: List[Float64], var ty: List[Float64], most: Int) raises -> Surface[DEVICE]:
    """The smoothing surface of a grid's data for s > 0, begun with the knots of one polynomial; `most` the halvings of the weight's
    interval."""
    var fit = GridFit[DEVICE](x, y, z, kx, ky)
    var made = Surface[DEVICE](tx^, ty^)
    var acc = close_to(s)
    var most_tx = len(x) + kx + 1
    var most_ty = len(y) + ky + 1
    var plus_x = 0
    var plus_y = 0
    var fell_x = 0.0  # what the last knots of each axis took off fp
    var fell_y = 0.0
    var last = 0  # -1 the outer axis had the last ones, 1 the inner one
    var before = 0.0
    for _ in range(most_tx + most_ty + 1):  # the rounds: each but the last adds a knot
        fit.lay(made.tx, made.ty, False)
        if not fit.solve(0.0):
            made.flag = -1
            return made^
        var rows = fit.sums(True)
        made.fp = _all(rows)
        var over = made.fp - s
        if over < acc:
            break
        if last < 0:
            fell_x = before - made.fp
        elif last > 0:
            fell_y = before - made.fp
        before = made.fp
        var more_x = len(made.tx) < most_tx
        var more_y = len(made.ty) < most_ty
        var want_x = 1 if plus_x == 0 else knots_to_add(plus_x, over, fell_x, acc)
        var want_y = 1 if plus_y == 0 else knots_to_add(plus_y, over, fell_y, acc)
        var grown = False
        for turn in range(2):  # small-loop(the axis whose turn it is, then the other one)
            var outer = (want_x < want_y or (want_x == want_y and last >= 0)) == (turn == 0)
            if outer and more_x and not grown:
                var knots = _axis_grown(made.tx, x, kx, rows, want_x)
                if len(knots) > len(made.tx):
                    grown = True
                    plus_x = want_x
                    last = -1
                    made.tx = knots^
            elif not outer and more_y and not grown:
                var knots = _axis_grown(made.ty, y, ky, fit.sums(False), want_y)
                if len(knots) > len(made.ty):
                    grown = True
                    plus_y = want_y
                    last = 1
                    made.ty = knots^
        if not grown:
            made.flag = 5
            break
    var weight = 0.0
    if made.flag == 0 and made.fp < s - acc and (fit.nx > kx + 1 or fit.ny > ky + 1):
        fit.lay(made.tx, made.ty, True)
        var search = WeightSearch(most)
        var going = True
        while going:  # driver-loop: over the weights tried
            weight = search.weight
            if not fit.solve(weight):
                made.flag = -1
                return made^
            made.fp = _all(fit.sums(True))
            going = search.goes_on(made.fp, s)
        if abs(made.fp - s) > acc:
            made.flag = 3
    if not fit.solve(weight, True):  # (the answer's own solve, refined)
        made.flag = -1
        return made^
    made.fp = _all(fit.sums(True))
    if not z.lent:
        made.c = Held[DEVICE](fit.run.values(fit.c_at, fit.nx * fit.ny))
        return made^
    var run = InterpRun[DEVICE](1)  # (the fit is done, `sums` waited: its words go along with the answer)
    swap(run, fit.run)
    made.c = Held[DEVICE](run^, fit.c_at, fit.nx * fit.ny)
    return made^
