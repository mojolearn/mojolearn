# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `level` keyword of the forecasters' interval methods and the shapes of their results, read by the theta / ETS
member (sequence/forecast_seq_member.mojo), the Croston member (tsa/forecast_x_member.mojo) and AutoARIMA's
(tsa/autoarima_member.mojo). Typed words only: no launch, no state. Each function runs once per call."""
from core.member_abi import MemberMatrix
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
    var w = _F64P(unsafe_from_address=options)
    var given = Int(w[unsafe_offset=at])
    if given < 0 or at + 1 + given > count:
        raise Error("member ABI: " + who + ": the level words end before their values")
    for k in range(given):  # small-loop(the asked levels)
        var v = w[unsafe_offset=at + 1 + k]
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

    def __init__(out self):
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
        self.values = List[List[Float32]]()
        self.series = series
        self.steps = steps
        self.observations = observations
        self.levels = levels
        var ahead = series * steps
        var within = series * observations if fitted else 0
        var counts: List[Int] = [ahead, ahead * levels, ahead * levels, within, within * levels, within * levels]
        for k in range(FL_COUNT):  # small-loop(the six results)
            self.values.append(List[Float32](length=counts[k], fill=Float32(0.0)))

    def address(self, which: Int) -> Int:
        """The words of result `which`, 0 when it is not asked."""
        return Int(self.values[which].unsafe_ptr()) if len(self.values[which]) > 0 else 0

    def view(self, which: Int) -> MemberMatrix:
        """Result `which` in the caller's shape (an export view whose `steps` word says the rank): one series (steps,)
        or (steps, levels), several with a leading series axis; an empty view when it was not asked."""
        var words = len(self.values[which])
        if words == 0 or self.series < 1:
            return MemberMatrix(Int(self.values[which].unsafe_ptr()), 0, 0)
        var bounds = which != FL_MEAN and which != FL_FITTED
        var steps = self.observations if which >= FL_FITTED else self.steps
        var at = Int(self.values[which].unsafe_ptr())
        if self.series == 1:
            if bounds:
                return MemberMatrix(at, steps, self.levels)
            var one = MemberMatrix(at, 1, steps)
            one.steps = -1  # rank 1
            return one^
        var many = MemberMatrix(at, self.series, words // self.series)
        if bounds:
            many.steps = steps  # rank 3
        return many^
