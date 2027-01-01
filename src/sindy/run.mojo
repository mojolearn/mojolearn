# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER of an identification, written against a column (optimize/word_column.mojo): the derivative along an axis (`SindyAlong`), the samples of a call
with their features and targets (`SindyRun`), a regression from the normal matrix (`SindyRegression`), and each one's way back. Everything
of the samples' size is a launch of sindy/cells.mojo; everything of a regression one of sindy/regress.mojo. The driver reads a few
counts.

A run lays out its places first, then the column is made, then its steps are asked: nothing is allocated between two launches but a launch
range's first scratch. State: none."""
from core.d64_words import dv, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from sindy.asked import periodic_slope, savgol_table, spline_slopes
from sindy.library import SindyLibrary, SindyTable
from sindy.regress import regress_slots, ssr_steps
from sindy.trend import SindyTrend
from sindy.weak import SindyWeak
from sindy.words import (
    DF_TREND,
    MIOSR_SLICE, MS_LEN, OP_MIOSR, SC_ALLOT, SC_MIOSR,
    DF_FINITE, DF_SMOOTHED, DF_SPECTRAL, DF_SPLINE, OP_CONSTRAINED, OP_FROLS, OP_SR3, OP_SSR, RH_ALLOWED, RH_CONDITION, RH_FIRST, RH_KIND, RH_LEN,
    RH_MAX_ITER, RH_NORMALIZE, RH_P, RH_Q, RH_ROWS, RH_RULE, RH_SECOND, RH_START, RH_TOL, RH_UNBIAS, SC_ADJOINT, SC_APPLY, SC_APPLY_BACK, SC_BAND,
    SC_CENTRE, SC_COLUMN, SC_CONDITION, SC_CONSTRAINED, SC_CONSTRAINED_ADJOINT, SC_COUNT, SC_DRAW, SC_FEATURES, SC_FEATURE_PULL, SC_FINITE,
    SC_FROLS, SC_GRAM, SC_GRAM_SUM, SC_KEEP, SC_NEXT, SC_PICK, SC_PLACES, SC_PRODUCT, SC_PULL_ROWS, SC_SCORE, SC_SCORE_END, SC_SCORE_PULL,
    SC_SHARE, SC_SR3, SC_SSR, SC_STLSQ, SC_TURN, SINDY_WAVE_WORDS, WN_LEN, sindy_run_length, sindy_runs,
)


struct SindyPlaces(Movable):
    """Where the next part of a column stands. The word 0 is no part's, so a place 0 says there is none."""

    var at: Int

    def __init__(out self):
        self.at = 1

    def part(mut self, words: Int) -> Int:
        var place = self.at
        self.at += max(words, 1)
        return place


# ---------------------------------------------------------------- the derivative along an axis


struct SindyDerivative(ImplicitlyCopyable, Movable):
    """A differentiation method as its object holds it."""

    var kind: Int        # DF_*
    var order: Int
    var d: Int
    var axis: Int
    var drop: Bool
    var periodic: Bool
    var window: Int
    var degree: Int         # a smoothing window's; a trend filter's order
    var smoothing: Float64  # a spline's, whose degree is `order`; a trend filter's alpha

    def __init__(out self, kind: Int, order: Int, d: Int, axis: Int):
        self.kind = kind
        self.order = order
        self.d = d
        self.axis = axis
        self.drop = False
        self.periodic = False
        self.window = 0
        self.degree = 0
        self.smoothing = 0.0

    def smooths(self) -> Bool:
        """Whether the features are taken from other samples than the caller's."""
        return self.kind == DF_SMOOTHED or self.kind == DF_SPLINE or self.kind == DF_TREND

    def size(self) -> Int:
        """The samples around one that its difference takes."""
        return 2 * ((self.d + 1) // 2) - 1 + self.order

    def boundary(self) -> Int:
        """And those at an end of a trajectory."""
        return self.d + self.order

    def least(self) -> Int:
        """The samples a trajectory must have."""
        if self.kind == DF_SPECTRAL:
            return 2
        if self.kind == DF_SPLINE:
            return self.order + 1
        if self.kind == DF_TREND:
            return self.degree + 3
        var some = self.size() if self.periodic else max(self.size(), self.boundary())
        return max(some, self.window) if self.kind == DF_SMOOTHED else some


@fieldwise_init
struct SindyBand(ImplicitlyCopyable, Movable):
    """A band: the places of its axis, of its trajectories, of its windows and of its weights; the samples of the axis and the numbers behind
    each; and what makes it (sindy/cells.mojo SC_BAND; of a smoothing one `boundary` is where the table of its weights stands)."""

    var coords: Int
    var spans: Int
    var windows: Int
    var weights: Int
    var n: Int
    var inner: Int
    var size: Int
    var boundary: Int
    var order: Int
    var circle: Bool
    var smooth: Bool

    def width(self) -> Int:
        return self.size if self.smooth else max(self.size, self.boundary)

    def make[C: WordColumn](self, mut c: C) raises:
        """The windows and the weights."""
        var m = self.width()
        var slots = 0 if self.smooth else m * (self.order + 2)
        var work = m if self.smooth else 12 * m * m * (self.order + 1)
        c.run[SC_BAND](self.n, slots, 0, work, QuadArgs(self.coords, self.spans, self.weights, self.windows, self.size, self.boundary, self.order,
                                                    1 if self.circle else 0, m, 1 if self.smooth else 0))

    def apply[C: WordColumn](self, mut c: C, src: Int, dst: Int, count: Int, back: Bool) raises:
        """The field at `src` through the band, or through its transposed product, into `dst`."""
        var a = QuadArgs(src, dst, self.weights, self.windows, self.width(), self.n, self.inner, 1 if self.circle else 0)
        if back:
            c.run[SC_APPLY_BACK](count, 0, 0, 8 * self.width(), a)
        else:
            c.run[SC_APPLY](count, 0, 0, 3 * self.width(), a)


struct SindyAlong(Movable):
    """A differentiation method along one axis of fields of `count` numbers."""

    var method: SindyDerivative
    var band: SindyBand
    var smoother: SindyBand
    var trend: SindyTrend
    var lines: Int     # of a derivative asked of another family: the field, and then the answers, an axis a row, where it is not one already
    var slopes: Int     # a spline's: its derivative, made with its values
    var period: Float64
    var count: Int

    def __init__(out self, method: SindyDerivative, n: Int, inner: Int, count: Int, coords: Int, spans: Int, mut places: SindyPlaces):
        self.method = method
        self.count = count
        self.lines = 0
        self.slopes = 0
        self.period = 0.0
        self.band = SindyBand(coords, spans, 0, 0, n, inner, method.size(), method.boundary(), method.d, method.periodic, False)
        self.smoother = SindyBand(coords, spans, 0, 0, n, inner, method.window, 0, 0, False, True)
        self.trend = SindyTrend(method.degree, method.smoothing, n, inner, count, coords, spans)
        if method.kind == DF_SPECTRAL:
            if inner > 1:
                self.lines = places.part(2 * count)
            return
        if method.kind == DF_SPLINE:
            self.slopes = places.part(count)
            if inner > 1:
                self.lines = places.part(3 * count)
            return
        self.band.windows = places.part(n * WN_LEN)
        self.band.weights = places.part(n * self.band.width())
        if method.kind == DF_SMOOTHED:
            self.smoother.windows = places.part(n * WN_LEN)
            self.smoother.weights = places.part(n * self.smoother.width())
            self.smoother.boundary = places.part(method.window * method.window)
        if method.kind == DF_TREND:
            var first = places.at
            _ = places.part(self.trend.words(first))

    def make[C: WordColumn](mut self, mut c: C, step: Float64) raises:
        """Its weights, or its period. `step`: the axis' equal steps where the call gave a number for them, else 0: read from the places."""
        if self.method.kind == DF_SPECTRAL:
            var each = step
            if each == 0.0:
                var two = c.take(self.band.coords, 2)
                each = dv(two[1]) - dv(two[0])
            self.period = Float64(self.band.n) * each
            return
        if self.method.kind == DF_SPLINE:
            return
        self.band.make(c)
        if self.method.kind == DF_SMOOTHED:
            c.put(self.smoother.boundary, savgol_table(self.method.window, self.method.degree))
            self.smoother.make(c)
        if self.method.kind == DF_TREND:
            self.trend.make(c)

    def smooth[C: WordColumn](self, mut c: C, src: Int, dst: Int, back: Bool, starts: List[Int]) raises:
        """The field at `src` smoothed, or (`back`) the transposed product, which a spline has not (sindy/sindy_entry.mojo `_linear`), and which a
        trend filter has at the field it smoothed last on this column. `starts`: where the trajectories begin, then the end."""
        if self.method.kind == DF_TREND:
            if back:
                self.trend.back(c, src, dst)
            else:
                self.trend.smooth(c, src, dst)
            return
        if self.method.kind != DF_SPLINE:
            self.smoother.apply(c, src, dst, self.count, back)
            return
        var n = self.band.n
        var inner = self.band.inner
        if inner == 1:
            spline_slopes(c, src, dst, self.slopes, self.count // n, n, starts, self.band.coords, self.method.order, self.method.smoothing,
                          self.method.periodic)
            return
        var values = self.lines + self.count
        c.run[SC_TURN](self.count, 0, 0, 4, QuadArgs(src, self.lines, n, inner))
        spline_slopes(c, self.lines, values, values + self.count, self.count // n, n, starts, self.band.coords, self.method.order,
                      self.method.smoothing, self.method.periodic)
        c.run[SC_TURN](self.count, 0, 0, 4, QuadArgs(values, dst, inner, n))
        c.run[SC_TURN](self.count, 0, 0, 4, QuadArgs(values + self.count, self.slopes, inner, n))

    def slope[C: WordColumn](self, mut c: C, src: Int, dst: Int, back: Bool) raises:
        """The derivative of the field at `src` (already smoothed where the method smooths), or the transposed product of it."""
        if self.method.kind == DF_SPLINE:
            c.run[SC_COLUMN](self.count, 0, 0, 4, QuadArgs(self.slopes, dst, 1, 1, 0, 0, 1))
            return
        if self.method.kind != DF_SPECTRAL:
            self.band.apply(c, src, dst, self.count, back)
            return
        var n = self.band.n
        var inner = self.band.inner
        var period = -self.period if back else self.period
        if inner == 1:
            periodic_slope(c, src, dst, self.count // n, n, self.method.d, period)
            return
        c.run[SC_TURN](self.count, 0, 0, 4, QuadArgs(src, self.lines, n, inner))
        periodic_slope(c, self.lines, self.lines + self.count, self.count // n, n, self.method.d, period)
        c.run[SC_TURN](self.count, 0, 0, 4, QuadArgs(self.lines + self.count, dst, inner, n))


# ---------------------------------------------------------------- the samples


struct SindyData(Movable):
    """The arrays of a call, read and checked (sindy/admit.mojo): addresses, 0 where not given, and whether each lies on the device."""

    var dims: List[Int]       # x's: its samples' axes, time the last of them, then the state
    var states: Int
    var samples: Int
    var times: Int            # the samples along time
    var starts: List[Int]     # where each trajectory begins, then the end
    var x_at: Int
    var x_there: Bool
    var t_at: Int
    var t_wide: Bool
    var t_there: Bool
    var step: Float64         # equal steps, where t is no array
    var slope_at: Int
    var slope_there: Bool
    var controls: Int
    var u_at: Int
    var u_there: Bool
    var discrete: Bool

    def __init__(out self):
        self.dims = List[Int]()
        self.states = 0
        self.samples = 0
        self.times = 0
        self.starts = List[Int]()
        self.x_at = 0
        self.x_there = False
        self.t_at = 0
        self.t_wide = False
        self.t_there = False
        self.step = 1.0
        self.slope_at = 0
        self.slope_there = False
        self.controls = 0
        self.u_at = 0
        self.u_there = False
        self.discrete = False

    def there(self) -> Bool:
        """Whether an array was lent on the device: the answers then stay there."""
        return self.x_there or self.t_there or self.slope_there or self.u_there


struct SindyRun(Movable):
    """The samples of one call on a column: the state x, the state the features see (`seen`: the smoothed one of a method that smooths, where
    the targets are its derivative), the table of inputs z, the features theta, the targets y, and which samples count (`keep`, 0: all)."""

    var data: SindyData
    var table: SindyTable
    var places: SindyPlaces
    var derived: Bool     # the targets are the method's derivative
    var p: Int
    var wide: Int
    var spans: Int
    var coords: Int
    var step_at: Int
    var table_at: Int
    var x: Int
    var seen: Int
    var u: Int
    var z: Int
    var theta: Int
    var y: Int
    var keep: Int
    var along: SindyAlong
    # of a weak library (sindy/weak.mojo), whose rows are boxes: the boxes, and the samples' own features and targets, and the gradients in them
    var rows: Int
    var weak: SindyWeak
    var theta_samples: Int
    var y_samples: Int
    var theta_samples_bar: Int
    var y_samples_bar: Int
    # a PDELibrary's: a band for each axis and order it needs, each multi-index' own (`bands`: numbers among them), and two fields
    var orders: List[List[Int]]
    var grids: List[List[Float64]]
    var spatial: List[SindyBand]
    var bands: List[List[Int]]
    var field: Int
    var other: Int
    # the way back
    var z_bar: Int
    var x_bar: Int
    var u_bar: Int
    var seen_bar: Int

    def __init__(out self, var data: SindyData, lib: SindyLibrary, method: SindyDerivative, targets: Bool, pulls: Bool) raises:
        self.table = SindyTable(lib)
        var places = SindyPlaces()
        var n = data.samples
        var d = data.states
        self.p = self.table.features
        self.wide = lib.inputs()
        var weak = len(lib.weak) > 0
        self.rows = lib.weak[0].count if weak else n
        self.derived = targets and not data.discrete and data.slope_at == 0 and not weak
        var smooths = self.derived and method.smooths()
        self.spans = places.part(len(data.starts) + 1)
        self.coords = places.part(data.times)
        self.step_at = places.part(1)
        self.table_at = places.part(len(self.table.words))
        self.x = places.part(n * d)
        self.seen = places.part(n * d) if smooths else self.x
        self.u = places.part(n * data.controls) if data.controls > 0 else 0
        self.z = places.part(n * self.wide) if self.wide > d else self.seen
        self.theta = places.part(self.rows * self.p)
        self.y = places.part(self.rows * d) if targets else 0
        self.theta_samples = self.theta
        self.y_samples = self.y
        self.theta_samples_bar = 0
        self.y_samples_bar = 0
        if weak:
            self.theta_samples = places.part(n * self.p)
            self.y_samples = places.part(n * d) if targets and data.slope_at != 0 else self.x
            self.weak = SindyWeak(lib.weak[0], lib.grids, lib.orders, lib.kinds, d, data.slope_at != 0, places.at)
            _ = places.part(self.weak.words())
            if pulls:
                self.theta_samples_bar = places.part(n * self.p)
                self.y_samples_bar = places.part(n * d) if targets and data.slope_at != 0 else 0
        else:
            self.weak = SindyWeak()
        self.keep = places.part(n) if targets and (data.discrete or (self.derived and method.drop)) else 0
        if self.derived:
            self.along = SindyAlong(method, data.times, d, n * d, self.coords, self.spans, places)
        else:
            var unused = SindyPlaces()
            self.along = SindyAlong(method, 1, 1, 1, 0, 0, unused)
        self.orders = lib.orders.copy() if lib.differences else List[List[Int]]()
        self.grids = lib.grids.copy()
        self.spatial = List[SindyBand]()
        self.bands = List[List[Int]]()
        self.field = 0
        self.other = 0
        if len(self.orders) > 0:
            self.field = places.part(n * d)
            self.other = places.part(n * d)
            var known = List[List[Int]]()  # [axis, order] of each band
            for a in range(len(self.orders)):  # small-loop(the multi-indices)
                var mine = List[Int]()
                for axis in range(len(self.grids)):  # small-loop(the axes)
                    var order = self.orders[a][axis]
                    if order == 0:
                        continue
                    var which = -1
                    for k in range(len(known)):  # small-loop(the bands there are)
                        if known[k][0] == axis and known[k][1] == order:
                            which = k
                    if which < 0:
                        which = len(known)
                        known.append([axis, order])
                        var size = data.dims[axis]
                        var inner = 1
                        for e in range(axis + 1, len(data.dims)):  # small-loop(the axes behind)
                            inner *= data.dims[e]
                        var one = SindyDerivative(DF_FINITE, 2, order, axis)
                        var band = SindyBand(places.part(size), places.part(3), places.part(size * WN_LEN), 0, size, inner,
                                             one.size(), one.boundary(), order, False, False)
                        band.weights = places.part(size * band.width())
                        self.spatial.append(band)
                    mine.append(which)
                self.bands.append(mine^)
        self.z_bar = 0
        self.x_bar = 0
        self.u_bar = 0
        self.seen_bar = 0
        if pulls:
            self.z_bar = places.part(n * self.wide)
            self.seen_bar = places.part(n * d) if self.wide > d else self.z_bar
            self.x_bar = places.part(n * d) if smooths else self.seen_bar
            self.u_bar = places.part(n * data.controls) if data.controls > 0 else 0
            if self.field == 0:
                self.field = places.part(n * d)
                self.other = places.part(n * d)
        self.places = places^
        self.data = data^

    def features[C: WordColumn](mut self, mut c: C) raises:
        """The table of inputs and the features of every sample."""
        if self.derived:
            place_axis(c, self.data, self.coords, self.step_at)
            c.put(self.spans, spans_words(self.data.starts))
            self.along.make(c, 0.0 if self.data.t_at != 0 else self.data.step)
        ref g = self.data
        var n = g.samples
        var d = g.states
        if g.discrete:
            c.put(self.spans, spans_words(g.starts))
        c.put(self.table_at, self.table.words.copy())
        c.load(self.x, g.x_at, n * d, False, g.x_there)
        if self.derived:
            if self.seen != self.x:
                self.along.smooth(c, self.x, self.seen, False, g.starts)
        if self.z != self.seen:
            self._column(c, self.seen, d, 0, self.z, self.wide, 0, d, False)
        if self.u != 0:
            c.load(self.u, g.u_at, n * g.controls, False, g.u_there)
            self._column(c, self.u, g.controls, 0, self.z, self.wide, d, g.controls, False)
        for k in range(len(self.spatial)):  # driver-loop: over the bands of the spatial derivatives
            var band = self.spatial[k]
            var axis = 0
            for a in range(len(self.bands)):  # small-loop(the multi-indices)
                var at = 0
                for e in range(len(self.grids)):  # small-loop(the axes)
                    if self.orders[a][e] > 0:
                        if self.bands[a][at] == k:
                            axis = e
                        at += 1
            var line = List[UInt64](capacity=band.n)
            for e in range(band.n):  # admission: an axis' places
                line.append(dw(self.grids[axis][e]))
            c.put(band.coords, line^)
            c.put(band.spans, spans_words([0, band.n]))
            band.make(c)
        for a in range(len(self.bands)):  # driver-loop: over the spatial derivatives
            var src = self.seen
            for e in range(len(self.bands[a])):  # driver-loop: over its axes
                var dst = self.other if src == self.field else self.field
                self.spatial[self.bands[a][e]].apply(c, src, dst, n * d, False)
                src = dst
            self._column(c, src, d, 0, self.z, self.wide, d + g.controls + a * d, d, False)
        c.run[SC_FEATURES](n, self.table.outputs + self.table.slots, 0, 8 + 3 * self.table.work, QuadArgs(self.z, self.theta_samples, self.table_at))
        if self.theta_samples != self.theta:
            self.weak.make(c)
            self.weak.gather(c, self.theta_samples, self.theta, False)

    def _column[C: WordColumn](self, mut c: C, src: Int, of: Int, first: Int, dst: Int, wide: Int, at: Int, many: Int, added: Bool) raises:
        """`many` columns from column `first` of the table at `src` (`of` columns) to column `at` of the one at `dst` (`wide`)."""
        c.run[SC_COLUMN](self.data.samples * many, 0, 0, 4, QuadArgs(src, dst, of, wide, at, first, many, 1 if added else 0))

    def targets[C: WordColumn](self,mut c: C) raises:
        """The targets, and which samples count. After `features`."""
        ref g = self.data
        var n = g.samples
        if g.discrete:
            c.run[SC_NEXT](n, 0, 0, 4 * g.states + len(g.starts), QuadArgs(self.x, self.y, self.keep, g.states, self.spans))
            return
        if g.slope_at != 0:
            c.load(self.y_samples, g.slope_at, n * g.states, False, g.slope_there)
        if self.theta_samples != self.theta:
            self.weak.gather(c, self.y_samples, self.y, True)
            return
        if g.slope_at != 0:
            return
        self.along.slope(c, self.seen, self.y, False)
        if self.keep != 0:
            c.run[SC_KEEP](n, 0, 0, 4, QuadArgs(0, self.keep, 0, self.along.band.windows, 0, g.times, 1))

    def pulled[C: WordColumn](self,mut c: C, theta_bar: Int, y_bar: Int) raises:
        """From the gradient in the features and (0: none) in the targets, the gradients in x (`x_bar`) and in the controls (`u_bar`); that in
        a given x_dot is `y_bar` itself."""
        ref g = self.data
        var n = g.samples
        var d = g.states
        var weak = self.theta_samples != self.theta
        if weak:
            self.weak.spread(c, theta_bar, self.theta_samples_bar, False, False)
        c.run[SC_FEATURE_PULL](n, 2 * self.table.outputs + self.table.slots + self.table.factors, 0, 8 + 12 * self.table.work,
                               QuadArgs(self.z, self.theta_samples_bar if weak else theta_bar, self.table_at, self.z_bar))
        if self.seen_bar != self.z_bar:
            self._column(c, self.z_bar, self.wide, 0, self.seen_bar, d, 0, d, False)
        if self.u_bar != 0:
            self._column(c, self.z_bar, self.wide, d, self.u_bar, g.controls, 0, g.controls, False)
        for a in range(len(self.bands)):  # driver-loop: over the spatial derivatives
            var src = self.field
            self._column(c, self.z_bar, self.wide, d + g.controls + a * d, src, d, 0, d, False)
            for back in range(len(self.bands[a])):  # driver-loop: over its axes, the last first
                var dst = self.other if src == self.field else self.field
                self.spatial[self.bands[a][len(self.bands[a]) - 1 - back]].apply(c, src, dst, n * d, True)
                src = dst
            self._column(c, src, d, 0, self.seen_bar, d, 0, d, True)
        if y_bar != 0 and g.discrete:  # (a sample's target is the next one's state; of a trajectory's last one the gradient is 0)
            c.run[SC_COLUMN]((n - 1) * d, 0, 0, 4, QuadArgs(y_bar, self.seen_bar + d, d, d, 0, 0, d, 1))
        elif y_bar != 0 and weak:
            if self.y_samples_bar != 0:
                self.weak.spread(c, y_bar, self.y_samples_bar, True, False)
            else:
                self.weak.spread(c, y_bar, self.seen_bar, True, True)
        elif y_bar != 0 and self.derived:
            self.along.slope(c, y_bar, self.field, True)
            self._column(c, self.field, d, 0, self.seen_bar, d, 0, d, True)
        if self.x_bar != self.seen_bar:
            self.along.smooth(c, self.seen_bar, self.x_bar, True, g.starts)


def spans_words(starts: List[Int]) -> List[UInt64]:
    """The trajectories as a column reads them: their count, where each begins, the end."""
    var words: List[UInt64] = [UInt64(len(starts) - 1)]
    for k in range(len(starts)):  # small-loop(the trajectories)
        words.append(UInt64(starts[k]))
    return words^


def place_axis[C: WordColumn](mut c: C, g: SindyData, coords: Int, step_at: Int) raises:
    """The times of the samples."""
    if g.t_at != 0:
        c.load(coords, g.t_at, g.times, g.t_wide, g.t_there)
        return
    var one: List[UInt64] = [dw(g.step)]
    c.put(step_at, one^)
    c.run[SC_PLACES](g.times, 0, 0, 4, QuadArgs(coords, step_at))


# ---------------------------------------------------------------- the regression


struct SindyRule(Movable):
    """An optimizer as its object holds it (sindy/words.mojo OP_*, OF_*)."""

    var code: Int
    var first: Float64
    var second: Float64
    var tol: Float64
    var max_iter: Int
    var normalize: Bool
    var unbias: Bool
    var kind: Int
    var rows: Int
    var cols: Int
    var by_feature: Bool
    var constraint: List[Float64]   # its rows, then the right sides
    var models: Int
    var subset: Int
    var drop: Int
    var replace: Bool
    var bagging: Bool
    var mean: Bool
    var seed: Int

    def __init__(out self, code: Int):
        self.code = code
        self.first = 0.0
        self.second = 0.0
        self.tol = 0.0
        self.max_iter = 0
        self.normalize = False
        self.unbias = False
        self.kind = 0
        self.rows = 0
        self.cols = 0
        self.by_feature = False
        self.constraint = List[Float64]()
        self.models = 0
        self.subset = 0
        self.drop = 0
        self.replace = True
        self.bagging = False
        self.mean = False
        self.seed = 0

    def cell(self) -> Int:
        if self.code == OP_SR3:
            return SC_SR3
        if self.code == OP_SSR:
            return SC_SSR
        if self.code == OP_FROLS:
            return SC_FROLS
        if self.code == OP_MIOSR:
            return SC_MIOSR
        return SC_CONSTRAINED if self.code == OP_CONSTRAINED else SC_STLSQ


struct SindyRegression(Movable):
    """One regression of q targets on p features: the places of its parts. The normal matrix is of the features and the targets side by
    side, so it holds the targets' own products too."""

    var rule: SindyRule
    var n: Int
    var p: Int
    var q: Int
    var side: Int
    var many: Int       # the samples of one model
    var models: Int     # at least 1
    var parts: Int
    var gram: Int
    var head: Int
    var drawn: Int
    var seed_at: Int
    var allowed: Int
    var start: Int
    var rows_at: Int
    var each: Int       # the models' coefficients
    var coef: Int
    var turns: Int
    var found: Int
    var steps: Int      # SSR's, or MIOSR's (a count of features each): the models it makes of each target, their costs, their coefficients
    var costs: Int
    var rows: Int
    var state: Int      # MIOSR's: what each target's search stands at, and whether it goes on
    var open: Int
    var bar: Int        # the way back: what reached the coefficients, l, u, the gradients in the features and in the targets
    var l: Int
    var u: Int
    var own: Int        # of features scaled to length 1: what their lengths add (sindy/regress.mojo `_adjoint`)
    var theta_bar: Int
    var y_bar: Int
    var bars: Int       # an ensemble's: what reached each model's coefficients, how often each sample was drawn, one model's gradients
    var counts: Int
    var theta_part: Int
    var y_part: Int
    var wave: Int       # the models of an ensemble that are drawn, and whose matrices are made, at once

    def __init__(out self, var rule: SindyRule, n: Int, p: Int, q: Int, started: Bool, pulls: Bool, mut places: SindyPlaces):
        self.n = n
        self.p = p
        self.q = q
        self.side = p + q
        self.models = max(rule.models, 1)
        self.many = rule.subset if rule.models > 0 and rule.bagging and rule.subset > 0 else n
        var square = self.side * self.side
        var draws = rule.models > 0 and rule.bagging
        self.wave = max(1, min(self.models, SINDY_WAVE_WORDS // (self.many + sindy_runs(self.many) * square))) if draws else 1
        self.parts = places.part(max(sindy_runs(n), self.wave * sindy_runs(self.many)) * square)
        self.gram = places.part(self.models * square)
        self.head = places.part(RH_LEN)
        self.drawn = places.part(self.wave * self.many) if draws else 0
        self.seed_at = places.part(1)
        self.allowed = places.part(self.models * p) if rule.models > 0 and rule.drop > 0 else 0
        self.start = places.part(p * q) if started else 0
        self.rows_at = places.part(len(rule.constraint)) if rule.rows > 0 else 0
        self.coef = places.part(p * q)
        self.each = places.part(self.models * p * q) if rule.models > 0 else self.coef
        self.turns = places.part(self.models * q)
        self.found = places.part(max(sindy_runs(n), sindy_runs(self.models * square)))
        self.steps = ssr_steps(p, rule.max_iter) if rule.code == OP_SSR else (min(rule.max_iter, p) + 1 if rule.code == OP_MIOSR else 0)
        self.state = places.part(self.models * q * (MS_LEN + 2 * p)) if rule.code == OP_MIOSR else 0
        self.open = places.part(self.models * q) if rule.code == OP_MIOSR else 0
        self.costs = places.part(self.models * q * self.steps) if self.steps > 0 else 0
        self.rows = places.part(self.models * q * self.steps * p) if self.steps > 0 else 0
        self.bar = 0
        self.l = 0
        self.u = 0
        self.own = 0
        self.theta_bar = 0
        self.y_bar = 0
        self.bars = 0
        self.counts = 0
        self.theta_part = 0
        self.y_part = 0
        if pulls:
            var each = self.models * p * q
            self.bar = places.part(p * q)
            self.bars = places.part(each) if rule.models > 0 else self.bar
            self.l = places.part(each)
            self.u = places.part(each)
            self.own = places.part(each) if rule.normalize and not rule.unbias else 0
            self.theta_bar = places.part(n * p)
            self.y_bar = places.part(n * q)
            self.counts = places.part(n) if self.drawn != 0 else 0
            if self.models > 1:
                self.theta_part = places.part(n * p)
                self.y_part = places.part(n * q)
        self.rule = rule^

    def _numbers(self) -> List[UInt64]:
        var h = List[UInt64](length=RH_LEN, fill=UInt64(0))
        h[RH_P] = UInt64(self.p)
        h[RH_Q] = UInt64(self.q)
        h[RH_FIRST] = dw(self.rule.first)
        h[RH_SECOND] = dw(self.rule.second)
        # (each target of SR3 ends its turns by itself, at its share of tol: together they have then moved less than tol)
        h[RH_TOL] = dw(self.rule.tol / Float64(self.q) if self.rule.code == OP_SR3 else self.rule.tol)
        h[RH_MAX_ITER] = UInt64(self.rule.max_iter)
        h[RH_NORMALIZE] = UInt64(1 if self.rule.normalize else 0)
        h[RH_UNBIAS] = UInt64(1 if self.rule.unbias else 0)
        h[RH_KIND] = UInt64(self.rule.kind)
        h[RH_ROWS] = UInt64(self.rule.rows)
        h[RH_RULE] = UInt64(self.rows_at)
        h[RH_START] = UInt64(self.start)
        h[RH_CONDITION] = dw(1.0)
        h[RH_ALLOWED] = UInt64(self.allowed)
        return h^

    def matrix[C: WordColumn](self, mut c: C, theta: Int, y: Int, keep: Int, drawn: Int, dst: Int, models: Int = 1) raises:
        """The normal matrix of the samples, or of the drawn ones of `models` models, one behind another, into `dst`."""
        var many = self.many if drawn != 0 else self.n
        var runs = sindy_runs(many)
        c.run[SC_GRAM](models * runs * self.side, 0, 0, 2 * sindy_run_length(many) * self.side,
                       QuadArgs(theta, y, self.parts, self.p, self.q, many, keep, drawn, runs if drawn != 0 else 0))
        c.run[SC_GRAM_SUM](models * self.side * self.side, 0, 0, runs, QuadArgs(self.parts, dst, self.side, runs))

    def _settle[C: WordColumn](self, mut c: C, masks: List[UInt64]) raises:
        """The regression's numbers, its constraints and its models' masks of features on the column."""
        c.put(self.head, self._numbers())
        if self.rows_at != 0:
            var rows = List[UInt64](capacity=len(self.rule.constraint))
            for k in range(len(self.rule.constraint)):  # admission: the constraints' numbers (MIOSR's are counts)
                rows.append(UInt64(Int(self.rule.constraint[k])) if self.rule.code == OP_MIOSR else dw(self.rule.constraint[k]))
            c.put(self.rows_at, rows^)
        if self.allowed != 0:
            c.put(self.allowed, masks.copy())
        if self.drawn != 0:
            var one: List[UInt64] = [UInt64(self.rule.seed)]
            c.put(self.seed_at, one^)

    def _draw[C: WordColumn](self, mut c: C, model: Int, models: Int = 1) raises:
        """The samples of `models` models from `model` on, of an ensemble that draws them, one model's behind another's."""
        c.run[SC_DRAW](models * self.many, 0, 0, 60, QuadArgs(self.drawn, model, self.n, 1 if self.rule.replace else 0, self.seed_at, self.many))

    def solve[C: WordColumn](self, mut c: C, theta: Int, y: Int, keep: Int, masks: List[UInt64], where: String) raises:
        """The coefficients at `coef`, a target after another; the turns each took at `turns`."""
        self._settle(c, masks)
        var cell = self.rule.cell()
        var slots = regress_slots(cell, self.p, self.q, self.rule.rows)
        if keep != 0:
            var count = self._count(c, keep, self.n, True)
            if count == 0:
                raise Error("ValueError: " + where + ": no sample is left to fit: every trajectory needs a sample whose target can be taken")
        var priced = (cell == SC_SSR or cell == SC_FROLS) and self.rule.first > 0.0
        if priced:
            self.matrix(c, theta, y, keep, 0, self.gram)
            c.run[SC_CONDITION](1, slots, 0, 40 * self.p * self.p * self.p, QuadArgs(self.gram, self.head, self.head + RH_CONDITION))
        var square = self.side * self.side
        if self.drawn != 0:
            for m in range(0, self.models, self.wave):  # driver-loop: over the runs of models whose draws are held at once
                var count = min(self.wave, self.models - m)
                self._draw(c, m, count)
                self.matrix(c, theta, y, keep, self.drawn, self.gram + m * square, count)
        else:
            if not priced:  # (else it is the one made above)
                self.matrix(c, theta, y, keep, 0, self.gram)
            if self.models > 1:  # (every model has all the samples: one matrix, copied behind itself)
                c.run[SC_COLUMN]((self.models - 1) * square, 0, 0, 4, QuadArgs(self.gram, self.gram + square, 0, square, 0, 0, square))
        if self._count(c, self.gram, self.models * square, False) != 0:  # (every model's: a sample may be drawn by one alone)
            raise Error("ValueError: " + where + ": the samples, their derivatives or their features hold a NaN or an infinity, or t is not in "
                        + "strictly increasing order")
        var a = QuadArgs(self.gram, self.head, self.each, self.turns)
        var units = self.models * self.q
        var cube = self.p * self.p * self.p
        if cell == SC_STLSQ:
            c.run[SC_STLSQ](units, slots, 0, 4 * cube, a)
        elif cell == SC_SR3:
            c.run[SC_SR3](units, slots, 0, 2 * cube + 4 * self.p * self.p * self.rule.max_iter, a)
        elif cell == SC_SSR:
            c.run[SC_SSR](units, slots, 0, 4 * cube * (self.p if self.rule.kind == 1 else 1),
                          QuadArgs(self.gram, self.head, self.each, self.turns, self.costs, self.rows, self.steps))
            c.run[SC_PICK](units, slots, 0, self.steps * self.q + 2 * self.p + 2 * cube, QuadArgs(self.gram, self.head, self.each, self.costs, self.rows, self.steps))
        elif cell == SC_FROLS:
            c.run[SC_FROLS](units, slots, 0, 4 * cube, a)
        elif cell == SC_MIOSR:
            var made = 0
            while True:  # driver-loop: over the slices of the targets' searches
                var slice = min(MIOSR_SLICE, Int(self.rule.tol) - made)  # (no more than max_nodes, at least 1)
                c.run[SC_MIOSR](units, slots, 0, cube * slice, QuadArgs(self.gram, self.head, 1 if made == 0 else 0, self.turns, self.costs,
                                                                        self.rows, self.steps, self.state, slice, self.open))
                made += slice
                if self._count(c, self.open, units, True) == 0:
                    break
                if Float64(made) >= self.rule.tol:
                    raise Error("RuntimeError: " + where + ": MIOSR's search of " + String(self.p) + " features did not end in max_nodes="
                                + String(Int(self.rule.tol)) + " steps, so the best it has found is not known to be the best: raise max_nodes, ask "
                                + "for fewer coefficients, or offer fewer features")
            c.run[SC_ALLOT](self.models, (2 * self.q + 1) * (min(self.rule.max_iter, self.p * self.q) + 1), 0,
                            self.q * self.steps * (min(self.rule.max_iter, self.p * self.q) + 1),
                            QuadArgs(0, self.head, self.each, self.costs, self.rows, self.steps, self.rows_at))
        else:
            c.run[SC_CONSTRAINED](1, slots, 0, cube + 4 * self.rule.max_iter * self.p * self.p * self.q, a)
        if self.each != self.coef:
            c.run[SC_CENTRE](self.p * self.q, self.models, 0, 4 * self.models * self.models,
                             QuadArgs(self.each, self.coef, self.models, self.p * self.q, 1 if self.rule.mean else 0))

    def _count[C: WordColumn](self, mut c: C, at: Int, words: Int, some: Bool) raises -> Int:
        """How many of `words` words are not 0 (`some`), or not finite numbers. Waits, and reads a word a run."""
        var runs = sindy_runs(words)
        c.run[SC_FINITE](runs, 0, 0, sindy_run_length(words), QuadArgs(at, words, self.found, 1 if some else 0))
        var each = c.take(self.found, runs)
        var count = 0
        for k in range(runs):  # small-loop(the runs: at most 1024)
            count += Int(each[k])
        return count

    def pulled[C: WordColumn](self, mut c: C, theta: Int, y: Int, keep: Int, masks: List[UInt64], where: String) raises:
        """From what reached the coefficients (`bar`) and the coefficients themselves (`coef`), both loaded, the gradients in the features and in
        the targets (`theta_bar`, `y_bar`). An ensemble's models are fitted again, each by its own draws, since the coefficients of each are
        what its part of the gradient is made of; the gradients of the models are added up."""
        var size = self.p * self.q
        if self.rule.models == 0:
            self._settle(c, masks)
            self.matrix(c, theta, y, keep, 0, self.gram)
        else:
            self.solve(c, theta, y, keep, masks, where)
            c.run[SC_SHARE](size, 0, 0, 4 * self.models * self.models,
                            QuadArgs(self.each, self.bar, self.bars, self.models, size, 1 if self.rule.mean else 0))
        var cube = self.p * self.p * self.p
        var a = QuadArgs(self.gram, self.head, self.each, self.own, self.bars, self.l, self.u, self.rule.cell())
        if self.rule.code == OP_CONSTRAINED:
            c.run[SC_CONSTRAINED_ADJOINT](1, regress_slots(SC_CONSTRAINED_ADJOINT, self.p, self.q, self.rule.rows), 0, self.q * cube, a)
        else:
            c.run[SC_ADJOINT](self.models * self.q, regress_slots(SC_ADJOINT, self.p, self.q, 0), 0, 2 * cube, a)
        for m in range(self.models):  # driver-loop: over the ensemble's models (one regression: once)
            var times = keep
            if self.drawn != 0:
                self._draw(c, m)
                c.run[SC_COUNT](self.n, 0, 0, 1, QuadArgs(self.drawn, self.counts, keep, 0))
                c.run[SC_COUNT](self.many, 0, 0, 8, QuadArgs(self.drawn, self.counts, keep, 1))
                times = self.counts
            var theta_to = self.theta_bar if m == 0 else self.theta_part
            var y_to = self.y_bar if m == 0 else self.y_part
            c.run[SC_PULL_ROWS](self.n, 0, 0, 8 * size, QuadArgs(theta, y, self.l + m * size, self.u + m * size, theta_to, y_to, self.p, self.q, times,
                                                              self.own + m * size if self.own != 0 else 0))
            if m > 0:
                c.run[SC_COLUMN](self.n * self.p, 0, 0, 4, QuadArgs(theta_to, self.theta_bar, self.p, self.p, 0, 0, self.p, 1))
                c.run[SC_COLUMN](self.n * self.q, 0, 0, 4, QuadArgs(y_to, self.y_bar, self.q, self.q, 0, 0, self.q, 1))


# ---------------------------------------------------------------- a prediction and its score


struct SindyScore(Movable):
    """The answers of a model at the samples (n q numbers at `answers`), the score of them against the targets, and each one's way back."""

    var n: Int
    var p: Int
    var q: Int
    var coef: Int
    var answers: Int
    var sums: Int
    var means: Int
    var score: Int
    var each: Int
    var bar: Int
    var answers_bar: Int
    var y_bar: Int
    var theta_bar: Int
    var zeros: Int
    var parts: Int
    var gram: Int
    var coef_bar: Int

    def __init__(out self, n: Int, p: Int, q: Int, scored: Bool, pulls: Bool, mut places: SindyPlaces):
        self.n = n
        self.p = p
        self.q = q
        self.coef = places.part(p * q)
        self.answers = places.part(n * q)
        self.sums = places.part(sindy_runs(n) * 2 * q) if scored else 0
        self.means = places.part(q) if scored else 0
        self.score = places.part(1)
        self.each = places.part(2 * q) if scored else 0
        self.bar = places.part(1)
        self.answers_bar = 0
        self.y_bar = 0
        self.theta_bar = 0
        self.zeros = 0
        self.parts = 0
        self.gram = 0
        self.coef_bar = 0
        if pulls:
            self.answers_bar = places.part(n * q)
            self.y_bar = places.part(n * q) if scored else 0
            self.theta_bar = places.part(n * p)
            self.zeros = places.part(p * q)
            self.parts = places.part(sindy_runs(n) * (p + q) * (p + q))
            self.gram = places.part((p + q) * (p + q))
            self.coef_bar = places.part(p * q)

    def predict[C: WordColumn](self, mut c: C, theta: Int) raises:
        c.run[SC_PRODUCT](self.n, 0, 0, 2 * self.p * self.q, QuadArgs(theta, self.coef, self.answers, self.p, self.q))

    def judge[C: WordColumn](self, mut c: C, y: Int, keep: Int) raises:
        """The score at `score`."""
        var runs = sindy_runs(self.n)
        var work = 6 * self.q * sindy_run_length(self.n)
        c.run[SC_SCORE](runs, 0, 0, work, QuadArgs(self.answers, y, self.sums, self.q, self.n, keep, 0))
        c.run[SC_SCORE_END](self.q, 0, 0, 2 * runs, QuadArgs(self.sums, self.means, self.q, runs, 0))
        c.run[SC_SCORE](runs, 0, 0, work, QuadArgs(self.answers, y, self.sums, self.q, self.n, keep, self.means))
        c.run[SC_SCORE_END](1, 0, 0, 2 * runs * self.q, QuadArgs(self.sums, self.score, self.q, runs, 1))

    def judged_back[C: WordColumn](self, mut c: C, y: Int, keep: Int) raises:
        """From the number at `bar`, after `judge`: the gradients in the answers and in the targets."""
        c.run[SC_SCORE_END](self.q, 0, 0, 2 * sindy_runs(self.n), QuadArgs(self.sums, self.each, self.q, sindy_runs(self.n), 2))
        c.run[SC_SCORE_PULL](self.n, 0, 0, 12 * self.q,
                             QuadArgs(self.answers, y, self.each, self.q, self.answers_bar, self.y_bar, self.means, keep, self.bar))

    def pulled[C: WordColumn](self, mut c: C, theta: Int) raises:
        """From the gradient in the answers, those in the features (`theta_bar`) and in the coefficients (`coef_bar`): with g the first, g C and
        g' theta, the block of the normal matrix of theta and g side by side."""
        c.put(self.zeros, List[UInt64](length=self.p * self.q, fill=UInt64(0)))
        c.run[SC_PULL_ROWS](self.n, 0, 0, 8 * self.p * self.q,
                            QuadArgs(theta, self.answers_bar, self.coef, self.zeros, self.theta_bar, self.answers, self.p, self.q, 0))
        var side = self.p + self.q
        var runs = sindy_runs(self.n)
        c.run[SC_GRAM](runs * side, 0, 0, 2 * sindy_run_length(self.n) * side,
                       QuadArgs(theta, self.answers_bar, self.parts, self.p, self.q, self.n, 0, 0))
        c.run[SC_GRAM_SUM](side * side, 0, 0, runs, QuadArgs(self.parts, self.gram, side, runs))
        c.run[SC_COLUMN](self.q * self.p, 0, 0, 4, QuadArgs(self.gram + self.p * side, self.coef_bar, side, self.p, 0, 0, self.p))
