# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ARIMA's TIME TREND: the powers of t = 1, 2, .. as the first regressors of the regression with ARIMA errors

    y_t = d_0 + sum_j d_j t^j + x_t b + u_t,    u_t ARIMA(p, d, q)(P, D, Q, s)

(statsmodels 0.15.0 tsa/arima/model.py, its notes: every trend term is a regressor; past the sample t goes on, n + 1,
n + 2, ..). A regressor is differenced with y, so with d + D > 0 the term t is a drift, and a power below d + D
vanishes: core/arima_trend_word.mojo, which defines the word a trend is, refuses it in statsmodels' words.

THE COLUMNS ARE A CLOSED FORM OF THE TIME INDEX, `trend_cell`, computed where the regressors of a fit or a forecast
lie: a launch a term on the device (arima/impl/trend_device.mojo), the host's workers here. No column is uploaded and
no host loop goes over time for a device.

THE FIT'S COORDINATES (`trend_plan`, fitting True). t^j beside an AR coefficient below 1 is a badly scaled search, so
the fit's column j is t^j times a power of two that brings the differenced column to at most about 1 (exact in
float32: the model is the same one), less about its mean when the model has an intercept (the starting regression has
no constant column: with centred columns its slopes are the ones of the regression that has). `trend_report_term`
turns the fitted mu and coefficients back into the ones of t^j itself, so params_, mu_ and beta_ are in the caller's
units and a prediction reads plain powers of t. x_ and x0_ stay in the optimizer's coordinates, as they are for the AR
terms.

Inputs: our requirements and the cited behaviour. No state.
"""
from core.arima_trend_word import ARIMA_TREND_MAX_POWER
from checks.numerics import ftz, identical_mul_add
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from core.step_words import StepWords

comptime TrendWords = StepWords[DType.float32]
#: Past this a power of t and its products with a coefficient leave float32's range.
comptime ARIMA_TREND_MAX_VALUE = Float64(1.0e30)


struct TrendPlan(Copyable, Movable):
    """The trend's columns, ascending powers: column j is t^powers[j] * scales[j] - centres[j]."""

    var powers: List[Int]
    var scales: List[Float32]
    var centres: List[Float32]

    def __init__(out self):
        self.powers = List[Int]()
        self.scales = List[Float32]()
        self.centres = List[Float32]()


def trend_plan(trend: Int, d: Int, seasonal_d: Int, s: Int, n_obs: Int, last: Int, fitting: Bool) raises -> TrendPlan:
    """The columns of the word `trend` (module note), `last` the last time they reach; plain powers unless `fitting`.
    Host words, once per call: products and quotients of small numbers, never a sum of products, so every host
    computes the same ones."""
    var plan = TrendPlan()
    var orders = d + seasonal_d
    for power in range(1, ARIMA_TREND_MAX_POWER + 1):  # small-loop(the powers of the word)
        if ((trend >> power) & 1) == 0:
            continue
        var reach = Float64(1.0)
        for _ in range(power):  # small-loop(the power)
            reach *= Float64(last)
        if reach > ARIMA_TREND_MAX_VALUE:
            raise Error("ValueError: ARIMA: trend holds the power " + String(power) + " of time, and " + String(last)
                + " to that power leaves the range of float32; use a lower power, or pass the term scaled as exog")
        var scale = Float64(1.0)
        var centre = Float64(0.0)
        if fitting:
            # the size of the differenced column at the end: power (power - 1) .. of them, n^(power - orders) s^D
            var size = Float64(1.0)
            for j in range(orders):  # small-loop(the differences, at most two)
                size *= Float64(power - j)
            for _ in range(power - orders):  # small-loop(the power)
                size *= Float64(n_obs)
            for _ in range(seasonal_d):  # small-loop(the seasonal differences, at most two)
                size *= Float64(s)
            while size * scale > 1.0:  # small-loop(the exponent of a float32)
                scale *= 0.5
            if (trend & 1) != 0 and orders == 0:
                # the mean of t^power over 1 .. n: exact for 1 and 2, within a part in n^2 above
                if power == 1:
                    centre = Float64(n_obs + 1) / 2.0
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


@always_inline
def trend_cell(t: Int, power: Int, scale: Float32, centre: Float32) -> Float32:
    """The column of t^power at time t (1 the first observation)."""
    var base = Float32(t)
    var value = base
    for _ in range(power - 1):
        value = ftz(value * base)
    return ftz(ftz(value * scale) - centre)


@always_inline
def trend_report_term(
    bid: Int, column: Int, columns: Int, mu: TrendWords, beta: TrendWords, ar: TrendWords, sar: TrendWords,
    p: Int, seasonal_p: Int, scale: Float32, centre: Float32,
):
    """One term of series `bid` from the fit's coordinates into the ones of t^j (module note): the level loses the
    coefficient times the centre, so mu loses that times 1 less the AR sums; the coefficient takes the scale. A term
    without a centre leaves mu alone (a model without an intercept holds none)."""
    var at = bid * columns + column
    var b = ftz(beta.load(at))
    if centre != Float32(0.0):
        var plain = Float32(1.0)
        for i in range(p):
            plain = ftz(plain - ftz(ar.load(bid * p + i)))
        var seasonal = Float32(1.0)
        for i in range(seasonal_p):
            seasonal = ftz(seasonal - ftz(sar.load(bid * seasonal_p + i)))
        mu.store(bid, ftz(identical_mul_add(-ftz(b * centre), ftz(plain * seasonal), ftz(mu.load(bid)))))
    beta.store(at, ftz(b * scale))


def trend_host_regressors(
    plan: TrendPlan, given: List[Float32], batch_size: Int, n_rows: Int, n_exog: Int, first: Int,
) raises -> List[Float32]:
    """The host column's regressors, `[(b * columns + i) * n_rows + t]`: the trend's columns from time `first` on, then
    the caller's (`given`, the same layout over its n_exog). Every column of every series is an independent unit, split
    over the host's workers."""
    var terms = len(plan.powers)
    var columns = terms + n_exog
    var units = batch_size * columns
    var made = List[Float32](length=max(1, units * n_rows), fill=Float32(0.0))
    if n_rows == 0:
        return made^
    var dst = TrendWords(host_list_ptr(made))
    var src = TrendWords(host_list_ptr(given))
    var tasks = host_predict_task_count_work(units, units * n_rows)
    var chunk = host_predict_chunk(units, tasks)

    def one(task: Int) {imm plan, imm dst, imm src, imm chunk, imm units, imm columns, imm terms, imm n_rows, imm n_exog,
                        imm first}:
        for unit in range(task * chunk, min((task + 1) * chunk, units)):
            var b = unit // columns
            var i = unit - b * columns
            if i < terms:
                var power = plan.powers[i]
                var scale = plan.scales[i]
                var centre = plan.centres[i]
                for t in range(n_rows):
                    dst.store(unit * n_rows + t, trend_cell(first + t, power, scale, centre))
            else:
                var at = (b * n_exog + i - terms) * n_rows
                for t in range(n_rows):
                    dst.store(unit * n_rows + t, src.load(at + t))

    host_parallelize(one, tasks)
    _ = len(given)  # read through its address by the tasks above
    return made^


def trend_host_report(
    plan: TrendPlan, batch_size: Int, columns: Int, mut mu: List[Float32], mut beta: List[Float32], ar: List[Float32],
    sar: List[Float32], p: Int, seasonal_p: Int,
) raises:
    """`trend_report_term` for every series, its terms in the device's order; the series over the host's workers."""
    var mu_at = TrendWords(host_list_ptr(mu))
    var beta_at = TrendWords(host_list_ptr(beta))
    var ar_at = TrendWords(host_list_ptr(ar))
    var sar_at = TrendWords(host_list_ptr(sar))
    var terms = len(plan.powers)
    var tasks = host_predict_task_count_work(batch_size, batch_size * terms * (p + seasonal_p + 4))
    var chunk = host_predict_chunk(batch_size, tasks)

    def one(task: Int) {imm plan, imm mu_at, imm beta_at, imm ar_at, imm sar_at, imm chunk, imm batch_size, imm columns,
                        imm terms, imm p, imm seasonal_p}:
        for bid in range(task * chunk, min((task + 1) * chunk, batch_size)):
            for j in range(terms):
                trend_report_term(bid, j, columns, mu_at, beta_at, ar_at, sar_at, p, seasonal_p, plan.scales[j],
                                  plan.centres[j])

    host_parallelize(one, tasks)
    _ = len(ar) + len(sar)  # read through their addresses by the tasks above
