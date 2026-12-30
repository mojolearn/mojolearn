# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `level` keyword of the forecasters' interval methods and the shapes of their results, read by the theta / ETS
member (sequence/forecast_seq_member.mojo), ARIMA's (tsa/forecast_member.mojo) and the Croston member
(tsa/forecast_x_member.mojo). Typed words only: no launch, no state. Each function runs once per call."""
from std.memory import ArcPointer
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot
from core.member_abi import MemberMatrix, MEMBER_HOME_HANDOFF
from core.member_device_io import member_handoff_new, member_handoff_read, member_x_word
from core.member_predict_dst import MemberLeft
from core.normal_dist_helpers_run import normal_inv_cdf64

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: the export blocks of an interval method's results: the point forecasts, the bounds, the fitted values, their bounds
comptime FL_BLOCK_OFFSET = 50
comptime FL_MEAN = 0
comptime FL_LO = 1
comptime FL_HI = 2
comptime FL_FITTED = 3
comptime FL_FITTED_LO = 4
comptime FL_FITTED_HI = 5
comptime FL_COUNT = 6


def forecast_levels(options: Int, count: Int, at: Int, who: String) raises -> List[Float64]:
    """The levels (percent) packed at option word `at` (the count, then the values; none when the call carries no such
    word), each checked to lie in [0, 100)."""
    var levels = List[Float64]()
    if count <= at:
        return levels^
    var w = Span(unsafe_ptr=_F64P(unsafe_from_address=options), length=count)  # the call's words, read by index below
    var given = Int(w[at])
    if given < 0 or at + 1 + given > count:
        raise Error("mojolearn: internal error (please report it): " + who + ": the level words end before their values")
    for k in range(given):  # small-loop(the asked levels)
        var v = w[at + 1 + k]
        if not (v >= 0.0 and v < 100.0):
            raise Error("ValueError: " + who + ": each level is a percentage in [0, 100), got " + String(v))
        levels.append(v)
    return levels^


def forecast_level_quantiles(levels: List[Float64]) -> List[Float32]:
    """The standard normal quantile at (1 + level / 100) / 2 of each level: the half width of its central interval in
    standard deviations."""
    var z = List[Float32]()
    for k in range(len(levels)):  # small-loop(the asked levels)
        z.append(Float32(normal_inv_cdf64(0.5 + levels[k] / 200.0)))
    return z^


struct ForecastIntervals(Copyable, Movable, Defaultable):
    """One interval call's results, kept by the state that made them until its next such call or fit: `values[k]` the
    words of result FL_* k (empty: not asked), series x steps, each step's levels together."""
    var values: List[List[Float32]]
    var series: Int
    var steps: Int
    var observations: Int
    var levels: Int
    # (lane w1132d) the asked results of a state whose series lies on the device, each in a slot of the hand-off store that the
    # operations write in place of host words (`address`: its address word, below 0), in the order asked; `place[k]` is result
    # k's slot (-1: none). Empty for every other state, whose results are `values`
    var there: List[ArcPointer[MemberLeft]]
    var place: List[Int]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.place = List[Int]()
        self.values = List[List[Float32]]()
        for _ in range(FL_COUNT):  # small-loop(the six results)
            self.values.append(List[Float32]())
        self.series = 0
        self.steps = 0
        self.observations = 0
        self.levels = 0

    def __init__(out self, series: Int, steps: Int, observations: Int, levels: Int, fitted: Bool):
        """Zeroed results of the asked sizes: the point forecasts, with levels their bounds, with `fitted` the fitted
        values and, with levels too, theirs."""
        self.there = List[ArcPointer[MemberLeft]]()
        self.place = List[Int]()
        self.values = List[List[Float32]]()
        self.series = series
        self.steps = steps
        self.observations = observations
        self.levels = levels
        var counts = self._counts(fitted)
        for k in range(FL_COUNT):  # small-loop(the six results)
            self.values.append(List[Float32](length=counts[k], fill=Float32(0.0)))

    def __init__(out self, route: DeviceRoute, series: Int, steps: Int, observations: Int, levels: Int, fitted: Bool) raises:
        """The same results in slots of `route`'s hand-off store, not zeroed: the operations write every word."""
        self = Self()
        self.series = series
        self.steps = steps
        self.observations = observations
        self.levels = levels
        var counts = self._counts(fitted)
        for k in range(FL_COUNT):  # small-loop(the six results)
            self.place.append(len(self.there) if counts[k] > 0 else -1)
            if counts[k] > 0:
                self.there.append(ArcPointer(MemberLeft(member_handoff_new(route, series, counts[k] // series))))

    def _counts(self, fitted: Bool) -> List[Int]:
        var ahead = self.series * self.steps
        var within = self.series * self.observations if fitted else 0
        return [ahead, ahead * self.levels, ahead * self.levels, within, within * self.levels, within * self.levels]

    def address(self, which: Int) -> Int:
        """The words of result `which`, 0 when it is not asked; below 0 the address word of its slot."""
        if len(self.place) > 0:
            return member_x_word(self.there[self.place[which]][].slot.view()) if self.place[which] >= 0 else 0
        return Int(self.values[which].unsafe_ptr()) if len(self.values[which]) > 0 else 0

    def settle(mut self, stays: Bool) raises:
        """Before a read of the results: a reader of host words (not `stays`) has those of the slots brought home, once,
        counted, and the slots freed. Two compares otherwise."""
        if stays or len(self.place) == 0:
            return
        for k in range(FL_COUNT):  # small-loop(the six results)
            if self.place[k] >= 0:
                ref h = self.there[self.place[k]][].slot
                var home = List[Float32](length=h.rows * h.cols, fill=Float32(0.0))
                member_handoff_read(h, Int(home.unsafe_ptr()))
                self.values[k] = home^
        self.place = List[Int]()
        self.there = List[ArcPointer[MemberLeft]]()

    def shown(self, view: MemberMatrix) -> MemberMatrix:
        """A result's view at its `address`: a slot's as the hand-off view of the same extents."""
        if view.data >= 0:
            return view.copy()
        var there = view.copy()
        there.data = fold_x_slot(view.data)
        there.home = MEMBER_HOME_HANDOFF
        return there^

    def view(self, which: Int) -> MemberMatrix:
        """Result `which` in the caller's shape (an export view whose `steps` word says the rank): one series (steps,)
        or (steps, levels), several with a leading series axis; an empty view when it was not asked."""
        var words = len(self.values[which])
        if len(self.place) > 0 and self.place[which] >= 0:
            ref h = self.there[self.place[which]][].slot
            words = h.rows * h.cols
        if words == 0 or self.series < 1:
            return MemberMatrix()
        var bounds = which != FL_MEAN and which != FL_FITTED
        var steps = self.observations if which >= FL_FITTED else self.steps
        var at = self.address(which)
        if self.series == 1:
            if bounds:
                return self.shown(MemberMatrix(at, steps, self.levels))
            var one = MemberMatrix(at, 1, steps)
            one.steps = -1  # rank 1
            return self.shown(one)
        var many = MemberMatrix(at, self.series, words // self.series)
        if bounds:
            many.steps = steps  # rank 3
        return self.shown(many)
