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
from core.entry_table import EntryRef
from core.xseq_entry_table import (
    XS_CROSTON, XS_CROSTON_CONFORMAL, XS_CROSTON_FITTED, XS_CROSTON_FORECAST, XS_CROSTON_SCORES, XS_GARCH,
    XS_GARCH_SIMULATE,
)
from sequence.xseq_door_run import xseq_run_glue
from sequence.garch_words import GARCH_DIST_NORMAL, GARCH_DIST_T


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


def forecast_run_garch_dist_code(dist: String) raises -> Int:
    """arch's `arch_model(dist=...)` spelling (lower-cased, as arch lower-cases it) as the fit's innovation word
    (sequence/garch.mojo GARCH_DIST_*): 'normal' / 'gaussian' 0, 't' / 'studentst' 1; arch's other densities are
    refused naming what is served; any other text is arch's own refusal (lane new-finance, 2026-12-06)."""
    var d = dist.lower()
    if d == "normal" or d == "gaussian":
        return GARCH_DIST_NORMAL
    if d == "t" or d == "studentst":
        return GARCH_DIST_T
    if d == "skewstudent" or d == "skewt" or d == "ged" or d == "generalized error":
        raise Error("NotImplementedError: GARCH: dist='" + dist + "' is not implemented (served: 'normal', "
                    + "'gaussian', 't', 'studentst')")
    raise Error("ValueError: Unknown model type in dist")


def forecast_run_garch_dist(mut words: List[Int], dist: Int):
    """The fit words' tenth word, the innovation density (sequence/ops_impl.mojo `garch_impl`): appended after the
    stall words, which are filled with -1 (the default stop) when the caller gave none. Nothing is appended for
    the normal density without stall words (the 7-word form, the Python door's)."""
    if dist == GARCH_DIST_NORMAL and len(words) == 7:
        return
    if len(words) == 7:
        words.append(-1)
        words.append(-1)
    words.append(dist)


def forecast_run_garch_width(p: Int, o: Int, q: Int, dist: Int) -> Int:
    """The params row of one series: mu, omega, alpha[p], gamma[o], beta[q] and, with Student-t innovations, nu
    (arch's parameter order)."""
    return 2 + p + o + q + (1 if dist == GARCH_DIST_T else 0)


def forecast_run_garch(entry: EntryRef, y: Int, params: Int, info: Int, sigma: Int, forecast: Int,
                       words: List[Int]) raises:
    """The GARCH fit and forecast (`XS_GARCH`)."""
    var addresses: List[Int] = [y, params, info, sigma, forecast]
    _ = xseq_run_glue(entry, XS_GARCH, addresses, words, List[Float64]())


def forecast_run_garch_simulate_words(batch: Int, simulations: Int, length: Int, p: Int, o: Int, q: Int,
                                      burn_or_n: Int, mode: Int, dist: Int, seed: Int) -> List[Int]:
    """The words of `XS_GARCH_SIMULATE` (sequence/garch_sim_impl.mojo; audit-new-finance): mode 0 arch's
    `simulate(params, nobs=length, burn=burn_or_n)`, mode 1 the simulation forecast of `length` steps from the end
    of a fitted series of `burn_or_n` observations; `seed` a 64-bit word split into its 32-bit halves."""
    var words: List[Int] = [batch, simulations, length, p, o, q, burn_or_n, mode, dist, seed & 0xFFFFFFFF,
                            (seed >> 32) & 0xFFFFFFFF]
    return words^


def forecast_run_garch_simulate(entry: EntryRef, params: Int, y: Int, sigma: Int, values: Int, second: Int,
                                mean_variance: Int, words: List[Int]) raises:
    """GARCH simulation (`XS_GARCH_SIMULATE`): `params` the fitted rows (B x (2 + p + o + q (+ 1 for nu))), `y` and
    `sigma` the fitted series and its conditional volatility (forecast mode; 0 in simulate mode), `values` and
    `second` (B S x L: the simulated values, and their volatility (simulate) or variance (forecast)), and
    `mean_variance` (B x L, forecast mode: the variance forecast, the mean over the S paths; 0 in simulate mode)."""
    var addresses: List[Int] = [params, y, sigma, values, second, mean_variance]
    _ = xseq_run_glue(entry, XS_GARCH_SIMULATE, addresses, words, List[Float64]())
