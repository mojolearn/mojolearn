# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN half of the Croston and GARCH forecasters: the ForecastX member's (tsa/forecast_x_member.mojo) typed runs, moved
UNCHANGED out of sequence/xseq_forecast_run.mojo (lane seams, 2026-12-10), which keeps the theta and ETS runs the
ForecastSeq member (sequence/forecast_seq_member.mojo) reads. The two halves had no caller in common: the series
family's member and its rows (tsa/forecast_x_rows.mojo, the series unit's) now import no module of the neural family
but its leaves (sequence/xseq_door_run.mojo, sequence/garch_words.mojo).

Typed values only: the model checks in the forecasters' own words and refusal texts, the argument words of each glue
operation and the glue entry calls (`sequence/xseq_door_run.mojo` `xseq_run_glue`). Each is called once per fit,
forecast or simulation; nothing here loops over rows.
"""
from std.math import floor
from std.memory import bitcast
from core.entry_table import EntryRef
from core.xseq_entry_table import (
    XS_CROSTON, XS_CROSTON_CONFORMAL, XS_CROSTON_FITTED, XS_CROSTON_FORECAST, XS_CROSTON_SCORES, XS_GARCH,
    XS_GARCH_MEAN, XS_GARCH_SCALE, XS_GARCH_SIMULATE,
)
from sequence.xseq_door_run import xseq_run_glue
from sequence.garch_words import GARCH_DIST_NORMAL, garch_dist_shapes


# ---------------------------------------------------------------- Croston

def forecast_run_croston_check_n(n: Int, estimator: String) raises:
    if n < 1:
        raise Error("ValueError: " + estimator + ": y must hold at least one observation per series")


def forecast_run_croston_check_h(h: Int, method: String) raises:
    """A Croston horizon is a whole number of at least 0, in the schema's words (core/schema/forecast_x.json h
    "min"); `method` is "<Class>.<method>"."""
    if h < 0:
        raise Error("ValueError: " + method + ": h must be a whole number of at least 0, got " + String(h))


def forecast_run_croston(entry: EntryRef, y: Int, mean: Int, batch: Int, n: Int, variant: Int) raises:
    """Each series' Croston mean (`XS_CROSTON`)."""
    var addresses: List[Int] = [y, mean]
    var words: List[Int] = [batch, n, variant]
    _ = xseq_run_glue(entry, XS_CROSTON, addresses, words, List[Float64]())


def forecast_run_croston_forecast(entry: EntryRef, mean: Int, forecast: Int, batch: Int, h: Int) raises:
    """Every forecast row its series' mean (`XS_CROSTON_FORECAST`)."""
    var addresses: List[Int] = [mean, forecast]
    var words: List[Int] = [batch, h]
    _ = xseq_run_glue(entry, XS_CROSTON_FORECAST, addresses, words, List[Float64]())


def forecast_run_croston_scores(entry: EntryRef, y: Int, scores: Int, batch: Int, n: Int, variant: Int, windows: Int,
                                steps: Int) raises:
    """The conformity scores of the last `windows` windows of `steps` steps (`XS_CROSTON_SCORES`)."""
    var addresses: List[Int] = [y, scores]
    var words: List[Int] = [batch, n, variant, windows, steps]
    _ = xseq_run_glue(entry, XS_CROSTON_SCORES, addresses, words, List[Float64]())


def _place(mut places: List[Float32], at: Float64):
    """The place `at` (from 0) among ascending values as the rank below it, from 1, and the share of the way to the
    next one."""
    var below = floor(at)
    places.append(Float32(below + 1.0))
    places.append(Float32(at - below))


def forecast_run_croston_places(levels: List[Float64], windows: Int, error_method: Bool) -> List[Float32]:
    """The places of each level's (lower, upper) bound among the 2 `windows` ascending values point - scores, point +
    scores (`op_croston_conformal`): 'conformal_distribution' takes the central quantiles of those values,
    'conformal_error' the point -/+ one quantile of the scores. A quantile q of n values is numpy's linear one, at
    (n - 1) q from 0, as statsforecast takes both (models.py `_add_conformal_distribution_intervals`,
    `_add_conformal_error_intervals`)."""
    var places = List[Float32]()
    for k in range(len(levels)):  # small-loop(the asked levels)
        if error_method:
            var at = Float64(windows - 1) * (levels[k] / 100.0)
            _place(places, Float64(windows - 1) - at)
            _place(places, Float64(windows) + at)
        else:
            var tail = (100.0 - levels[k]) / 200.0
            _place(places, Float64(2 * windows - 1) * tail)
            _place(places, Float64(2 * windows - 1) * (1.0 - tail))
    return places^


def forecast_run_croston_conformal(entry: EntryRef, mean: Int, scores: Int, places: Int, lower: Int, upper: Int,
                                   batch: Int, windows: Int, steps: Int, h: Int, levels: Int) raises:
    """Each level's bounds of the first h steps (`XS_CROSTON_CONFORMAL`)."""
    var addresses: List[Int] = [mean, scores, places, lower, upper]
    var words: List[Int] = [batch, windows, steps, h, levels]
    _ = xseq_run_glue(entry, XS_CROSTON_CONFORMAL, addresses, words, List[Float64]())


def forecast_run_croston_fitted(entry: EntryRef, y: Int, z: Int, fitted: Int, lower: Int, upper: Int, batch: Int,
                                n: Int, variant: Int, levels: Int) raises:
    """The in-sample fitted values and, with levels, their normal bounds (`XS_CROSTON_FITTED`)."""
    var addresses: List[Int] = [y, z, fitted, lower, upper]
    var words: List[Int] = [batch, n, variant, levels]
    _ = xseq_run_glue(entry, XS_CROSTON_FITTED, addresses, words, List[Float64]())


# ---------------------------------------------------------------- GARCH

def forecast_run_round_half_even(x: Float64) raises -> Int:
    """Python's `round(x)` of a float as its integer: ties to even, its
    refusals of NaN and infinity. Plain arithmetic on one scalar word."""
    if x != x:
        raise Error("ValueError: cannot convert float NaN to integer")
    if x > 9.2e18 or x < -9.2e18:
        raise Error("OverflowError: round() of the GARCH stall drop exceeds the integer word")
    var f = floor(x)
    var whole = Int(f)
    var d = x - f
    if d > 0.5:
        return whole + 1
    if d < 0.5:
        return whole
    return whole + (whole & 1)


def forecast_run_garch_check_n(n: Int) raises:
    if n < 10:
        raise Error("GARCH: each series needs at least 10 observations")


def forecast_run_garch_check_finite(finite: Bool) raises:
    if not finite:
        raise Error("GARCH: y holds a non-finite value")


def forecast_run_garch_check_horizon(h: Int, method: String) raises:
    """A GARCH horizon (fit's stored forecast, forecast's steps ahead) is a whole number of at least one step, in the
    schema's words (core/schema/forecast_x.json horizon "min"). A smaller value was once computed as 1 by fit and
    read as a Python slice by forecast (0 no column, -j the last j dropped); both are refused now."""
    if h < 1:
        raise Error("ValueError: GARCH." + method + ": horizon must be a whole number of at least 1, got "
                    + String(h))


def forecast_run_garch_words(batch: Int, n: Int, h: Int, p: Int, o: Int, q: Int, constant: Bool) -> List[Int]:
    var words: List[Int] = [batch, n, h, p, o, q, 1 if constant else 0]
    return words^


def forecast_run_garch_stall(mut words: List[Int], iterations: Int, drop: Float64) raises:
    """The FAST stop's two words: the iteration cap and the relative drop in
    parts per 1e9 (Python's round of it, ties to even)."""
    words.append(iterations)
    words.append(forecast_run_round_half_even(drop * 1e9))


def forecast_run_garch_dist(mut words: List[Int], dist: Int):
    """The fit words' tenth word, the innovation density (sequence/ops_impl.mojo `garch_impl`): appended after the
    stall words, which are filled with -1 (the default stop) when the caller gave none. Nothing is appended for
    the normal density without stall words (the 7-word form, the Python door's)."""
    if dist == GARCH_DIST_NORMAL and len(words) == 7:
        return
    forecast_run_garch_dist_words(words, dist)


def forecast_run_garch_dist_words(mut words: List[Int], dist: Int):
    """`forecast_run_garch_dist`'s words, the normal density's written too (the general form reads them)."""
    if len(words) == 7:
        words.append(-1)
        words.append(-1)
    words.append(dist)


def forecast_run_garch_width(p: Int, o: Int, q: Int, dist: Int, regressors: Int) -> Int:
    """The params row of one series: mu, the regression mean's other coefficients, omega, alpha[p], gamma[o], beta[q]
    and the density's shapes (arch's parameter order)."""
    return 2 + regressors + p + o + q + garch_dist_shapes(dist)


struct GarchMeanRun(Copyable, Movable):
    """The general form of a GARCH run (sequence/garch_spec.mojo): the power, the held-back observations and the
    regression mean, whose windows of lags are [lo, hi) back from the observation and whose regressors x have kx
    columns. `general` False: the plain form, whose words nothing is added to."""
    var general: Bool
    var power: Float32
    var hold: Int
    var lo: List[Int]
    var hi: List[Int]
    var kx: Int
    var x: List[Float32]

    def __init__(out self):
        self.general = False
        self.power = Float32(2.0)
        self.hold = 0
        self.lo = List[Int]()
        self.hi = List[Int]()
        self.kx = 0
        self.x = List[Float32]()

    def regressors(self) -> Int:
        return len(self.lo) + self.kx

    def longest(self) -> Int:
        """The longest lag."""
        var most = 0
        for j in range(len(self.hi)):  # small-loop(the lag windows)
            most = max(most, self.hi[j])
        return most

    def append(self, mut words: List[Int]):
        """[the power's bits, hold_back, nl, kx, lo[nl], hi[nl]] after a fit's or a simulation's words."""
        words.append(Int(bitcast[DType.uint32](self.power)))
        words.append(self.hold)
        words.append(len(self.lo))
        words.append(self.kx)
        self.windows(words)

    def windows(self, mut words: List[Int]):
        for j in range(len(self.lo)):  # small-loop(the lag windows)
            words.append(self.lo[j])
        for j in range(len(self.hi)):  # small-loop(the lag windows)
            words.append(self.hi[j])


def forecast_run_garch(entry: EntryRef, y: Int, params: Int, info: Int, sigma: Int, forecast: Int,
                       words: List[Int], mean: GarchMeanRun, x: Int) raises:
    """The GARCH fit and forecast (`XS_GARCH`); `mean` the general form, its regressors (n x kx) at `x`."""
    var addresses: List[Int] = [y, params, info, sigma, forecast]
    var given = words.copy()
    if mean.general:
        if len(given) == 7:
            forecast_run_garch_dist_words(given, GARCH_DIST_NORMAL)
        mean.append(given)
        addresses.append(x)
    _ = xseq_run_glue(entry, XS_GARCH, addresses, given, List[Float64]())


def forecast_run_garch_scale(entry: EntryRef, y: Int, x: Int, scales: Int, scaled: Int, batch: Int, n: Int,
                             constant: Bool, mean: GarchMeanRun) raises:
    """Each series' scale and the scaled series (`XS_GARCH_SCALE`): arch's `rescale=True`."""
    var addresses: List[Int] = [y, x, scales, scaled]
    var words: List[Int] = [batch, n, 1 if constant else 0, mean.hold, len(mean.lo), mean.kx]
    mean.windows(words)
    _ = xseq_run_glue(entry, XS_GARCH_SCALE, addresses, words, List[Float64]())


def forecast_run_garch_mean(entry: EntryRef, y: Int, params: Int, variances: Int, future: Int, mean_out: Int,
                            variance_out: Int, batch: Int, n: Int, h: Int, width: Int, mean: GarchMeanRun) raises:
    """The mean's forecast and the forecast series' variance from the residual variances (`XS_GARCH_MEAN`), each
    B x h; `future` the regressors of the h steps, h x kx (0 without them)."""
    var addresses: List[Int] = [y, params, variances, future, mean_out, variance_out]
    var words: List[Int] = [batch, n, h, len(mean.lo), mean.kx, width]
    mean.windows(words)
    _ = xseq_run_glue(entry, XS_GARCH_MEAN, addresses, words, List[Float64]())


def forecast_run_garch_simulate_words(batch: Int, simulations: Int, length: Int, p: Int, o: Int, q: Int,
                                      burn_or_n: Int, mode: Int, dist: Int, seed: Int) -> List[Int]:
    """The words of `XS_GARCH_SIMULATE` (sequence/garch_sim_impl.mojo; audit-new-finance): mode 0 arch's
    `simulate(params, nobs=length, burn=burn_or_n)`, mode 1 the simulation forecast of `length` steps from the end
    of a fitted series of `burn_or_n` observations; `seed` a 64-bit word split into its 32-bit halves."""
    var words: List[Int] = [batch, simulations, length, p, o, q, burn_or_n, mode, dist, seed & 0xFFFFFFFF,
                            (seed >> 32) & 0xFFFFFFFF]
    return words^


def forecast_run_garch_simulate(entry: EntryRef, params: Int, y: Int, sigma: Int, values: Int, second: Int,
                                mean_variance: Int, words: List[Int], mean: GarchMeanRun, x: Int) raises:
    """GARCH simulation (`XS_GARCH_SIMULATE`): `params` the fitted rows (B x (2 + p + o + q (+ 1 for nu))), `y` and
    `sigma` the fitted series and its conditional volatility (forecast mode; 0 in simulate mode), `values` and
    `second` (B S x L: the simulated values, and their volatility (simulate) or variance (forecast)), and
    `mean_variance` (B x L, forecast mode: the variance forecast, the mean over the S paths; 0 in simulate mode).
    `mean` the general form, its regressors at `x` (the fitted ones in forecast mode, the paths' in simulate mode)."""
    var addresses: List[Int] = [params, y, sigma, values, second, mean_variance]
    var given = words.copy()
    if mean.general:
        mean.append(given)
        addresses.append(x)
    _ = xseq_run_glue(entry, XS_GARCH_SIMULATE, addresses, given, List[Float64]())
