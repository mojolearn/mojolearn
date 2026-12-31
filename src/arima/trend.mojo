# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ARIMA's TIME TREND: the powers of t = 1, 2, .. as the first regressors of the regression with ARIMA errors

    y_t = d_0 + sum_j d_j t^j + x_t b + u_t,    u_t ARIMA(p, d, q)(P, D, Q, s)

(statsmodels 0.15.0 tsa/arima/model.py, its notes: every trend term is a regressor; past the sample t goes on, n + 1,
n + 2, ..). A regressor is differenced with y, so with d + D > 0 the term t is a drift, and a power below d + D
vanishes: core/arima_trend_word.mojo, which defines the word a trend is, refuses it in statsmodels' words. The
coefficients and the ARMA terms maximize one likelihood together, the method's (statsmodels' 'statespace').

THE COLUMNS ARE A CLOSED FORM OF THE TIME INDEX, `trend_cell`, computed where the regressors of a fit or a forecast
lie: one launch for all of them on the device (arima/impl/trend_device.mojo), the host's workers here. No column is
uploaded and no host loop goes over time for a device. What a column is made of, four words a term, travels behind
the caller's regressors (`trend_plan_words`): one list, one upload, the same words on every column.

WHERE TIME STARTS (statsmodels' trend_offset; lane w1289c). t is trend_offset at the first observation, 1 by default: the
word says it (core/arima_trend_word.mojo `arima_trend_shift`), the plan holds it, and every column adds it to the time
index its caller counts from 1.

THE FIT'S COORDINATES (`trend_plan`, fitting True). t^j beside an AR coefficient below 1 is a badly scaled search, so
the fit's column j is t^j times a power of two that brings the differenced column to at most about 1 (exact in
float32: the model is the same one), less about its mean when the model has an intercept (the starting regression has
no constant column: with centred columns its slopes are the ones of the regression that has). `trend_report_series`
turns the fitted mu and coefficients back into the ones of t^j itself, so params_, mu_ and beta_ are in the caller's
units and a prediction reads plain powers of t. x_ and x0_ stay in the optimizer's coordinates, as they are for the AR
terms.

Inputs: our requirements and the cited behaviour. No state.
"""
from core.arima_trend_word import ARIMA_TREND_MAX_POWER, arima_trend_shift
from checks.numerics import ftz, identical_mul_add
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from core.step_words import StepWords

comptime TrendWords = StepWords[DType.float32]
#: Past this a power of t and its products with a coefficient leave float32's range.
comptime ARIMA_TREND_MAX_VALUE = Float64(1.0e30)


struct TrendPlan(Copyable, Movable):
    """The trend's columns, ascending powers: column j is (t + shift)^powers[j] * scales[j] - centres[j]."""

    var powers: List[Int]
    var scales: List[Float32]
    var centres: List[Float32]
    var shift: Int

    def __init__(out self, shift: Int):
        self.shift = shift
        self.powers = List[Int]()
        self.scales = List[Float32]()
        self.centres = List[Float32]()


def trend_plan(trend: Int, d: Int, seasonal_d: Int, s: Int, n_obs: Int, last: Int, fitting: Bool) raises -> TrendPlan:
    """The columns of the word `trend` (module note), `last` the last time they reach; plain powers unless `fitting`.
    Host words, once per call: products and quotients of small numbers, never a sum of products, so every host
    computes the same ones."""
    var shift = arima_trend_shift(trend)
    var plan = TrendPlan(shift)
    var orders = d + seasonal_d
    var farthest = max(abs(1 + shift), abs(last + shift))
    for power in range(1, ARIMA_TREND_MAX_POWER + 1):  # small-loop(the powers of the word)
        if ((trend >> power) & 1) == 0:
            continue
        var reach = Float64(1.0)
        for _ in range(power):  # small-loop(the power)
            reach *= Float64(farthest)
        if reach > ARIMA_TREND_MAX_VALUE:
            raise Error("ValueError: ARIMA: trend holds the power " + String(power) + " of time, and " + String(farthest)
                + " to that power leaves the range of float32; use a lower power, or pass the term scaled as exog")
        var scale = Float64(1.0)
        var centre = Float64(0.0)
        if fitting:
            # the size of the differenced column at the end: power (power - 1) .. of them, n^(power - orders) s^D
            var centred = (trend & 1) != 0 and orders == 0
            var wide = farthest  # the largest time; t itself, centred, only spans its n
            if power == 1 and centred:
                wide = n_obs
            var size = Float64(1.0)
            for j in range(orders):  # small-loop(the differences, at most two)
                size *= Float64(power - j)
            for _ in range(power - orders):  # small-loop(the power)
                size *= Float64(wide)
            for _ in range(seasonal_d):  # small-loop(the seasonal differences, at most two)
                size *= Float64(s)
            while size * scale > 1.0:  # small-loop(the exponent of a float32)
                scale *= 0.5
            if centred:
                # the mean of t^power over 1 .. n: exact for 1 and 2, within a part in n^2 above
                if power == 1:
                    centre = Float64(2 * shift + n_obs + 1) / 2.0
                elif shift != 0:
                    # over 1 + shift .. n + shift, to the second order about their middle m (exact for 2 and 3):
                    # m^(power - 2) (m^2 + power (power - 1) (n^2 - 1) / 24), the bracket one whole number over 24
                    var twice = 2 * shift + n_obs + 1
                    centre = Float64(6 * twice * twice + power * (power - 1) * (n_obs * n_obs - 1)) / 24.0
                    for _ in range(power - 2):  # small-loop(the power)
                        centre *= Float64(twice) / 2.0
                elif power == 2:
                    centre = Float64((n_obs + 1) * (2 * n_obs + 1)) / 6.0
                else:
                    centre = Float64(2 * n_obs + power + 1) / Float64(2 * n_obs * (power + 1))
                    for _ in range(power):  # small-loop(the power)
                        centre *= Float64(n_obs)
                centre *= scale
        plan.powers.append(power)
        plan.scales.append(Float32(scale))
        plan.centres.append(Float32(centre))
    return plan^


def trend_plan_words(plan: TrendPlan, mut given: List[Float32]):
    """The plan behind the caller's regressors (`exog_filter_layout`'s list, from word `trend_held` on): the powers, the
    scales, the centres, the shift of time (below 2^20, exact), a word a term each. At most 96 words, once per list; none
    for a model without a trend."""
    for j in range(len(plan.powers)):  # small-loop(the trend's terms)
        given.append(Float32(plan.powers[j]))
    for j in range(len(plan.powers)):  # small-loop(the trend's terms)
        given.append(plan.scales[j])
    for j in range(len(plan.powers)):  # small-loop(the trend's terms)
        given.append(plan.centres[j])
    for _ in range(len(plan.powers)):  # small-loop(the trend's terms)
        given.append(Float32(plan.shift))


@always_inline
def trend_held(batch_size: Int, n_rows: Int, n_exog: Int) -> Int:
    """Where the plan's words begin: after the caller's regressors, or after the one word their empty list holds."""
    return max(1, batch_size * n_rows * n_exog)


@always_inline
def trend_cell(t: Int, power: Int, scale: Float32, centre: Float32) -> Float32:
    """The column of t^power at time t (the first observation's is trend_offset, 1 by default)."""
    var base = Float32(t)
    var value = base
    for _ in range(power - 1):
        value = ftz(value * base)
    return ftz(ftz(value * scale) - centre)


@always_inline
def trend_report_series(
    packed: TrendWords, at: Int, given: TrendWords, held: Int, terms: Int, k: Int, n_exog: Int, p: Int, q: Int,
    seasonal_p: Int,
):
    """One series' packed parameters ([mu, beta, ar, ma, sar, sma, sigma2] from word `at`; n_exog the trend's terms and
    the caller's) from the fit's coordinates into the ones of t^j (module note): a coefficient takes its scale, and the
    level loses the coefficient times the centre, so mu loses that times 1 less the AR sums, the terms in ascending
    powers. A term without a centre leaves mu alone (a model without an intercept holds none)."""
    var beta = at + k
    var ar = beta + n_exog
    var sar = ar + p + q
    var plain = Float32(1.0)
    for i in range(p):
        plain = ftz(plain - ftz(packed.load(ar + i)))
    var seasonal = Float32(1.0)
    for i in range(seasonal_p):
        seasonal = ftz(seasonal - ftz(packed.load(sar + i)))
    var level = ftz(plain * seasonal)
    for j in range(terms):
        var centre = given.load(held + 2 * terms + j)
        var b = ftz(packed.load(beta + j))
        packed.store(beta + j, ftz(b * given.load(held + terms + j)))
        if centre != Float32(0.0):
            packed.store(at, ftz(identical_mul_add(-ftz(b * centre), level, ftz(packed.load(at)))))


def trend_host_regressors(
    given: List[Float32], terms: Int, batch_size: Int, n_rows: Int, n_exog: Int, first: Int,
) raises -> List[Float32]:
    """The host column's regressors, `[(b * columns + i) * n_rows + t]`: the trend's columns from time `first` on, then
    the caller's (`given`, the same layout over its n_exog, the plan's words behind it). Every column of every series is
    an independent unit, split over the host's workers."""
    var columns = terms + n_exog
    var units = batch_size * columns
    var made = List[Float32](length=max(1, units * n_rows), fill=Float32(0.0))
    if n_rows == 0:
        return made^
    var held = trend_held(batch_size, n_rows, n_exog)
    var dst = TrendWords(host_list_ptr(made))
    var src = TrendWords(host_list_ptr(given))
    var tasks = host_predict_task_count_work(units, units * n_rows)
    var chunk = host_predict_chunk(units, tasks)

    def one(task: Int) {imm dst, imm src, imm chunk, imm units, imm columns, imm terms, imm n_rows, imm n_exog, imm first,
                        imm held}:
        for unit in range(task * chunk, min((task + 1) * chunk, units)):
            var b = unit // columns
            var i = unit - b * columns
            if i < terms:
                var power = Int(src.load(held + i))
                var scale = src.load(held + terms + i)
                var centre = src.load(held + 2 * terms + i)
                var start = first + Int(src.load(held + 3 * terms + i))
                for t in range(n_rows):
                    dst.store(unit * n_rows + t, trend_cell(start + t, power, scale, centre))
            else:
                var at = (b * n_exog + i - terms) * n_rows
                for t in range(n_rows):
                    dst.store(unit * n_rows + t, src.load(at + t))

    host_parallelize(one, tasks)
    _ = len(given)  # read through its address by the tasks above
    return made^


def trend_host_report(
    mut packed: List[Float32], given: List[Float32], terms: Int, batch_size: Int, n_obs: Int, k: Int, n_exog: Int,
    p: Int, q: Int, seasonal_p: Int,
) raises:
    """`trend_report_series` for every series, in place; the series over the host's workers."""
    var width = len(packed) // batch_size
    var held = trend_held(batch_size, n_obs, n_exog - terms)
    var dst = TrendWords(host_list_ptr(packed))
    var src = TrendWords(host_list_ptr(given))
    var tasks = host_predict_task_count_work(batch_size, batch_size * (4 * terms + p + seasonal_p))
    var chunk = host_predict_chunk(batch_size, tasks)

    def one(task: Int) {imm dst, imm src, imm chunk, imm batch_size, imm width, imm held, imm terms, imm k, imm n_exog,
                        imm p, imm q, imm seasonal_p}:
        for bid in range(task * chunk, min((task + 1) * chunk, batch_size)):
            trend_report_series(dst, bid * width, src, held, terms, k, n_exog, p, q, seasonal_p)

    host_parallelize(one, tasks)
    _ = len(packed) + len(given)  # read and written through their addresses by the tasks above
