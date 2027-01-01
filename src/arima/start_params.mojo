# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARIMA.fit's start_params: the caller's starting point, a row of params_ a series (mu, beta, ar, ma, sar, sma, sigma2, in
params_' units), checked and turned into the fit's coordinates. ONE BODY for the device's fit (arima/estimator.mojo) and the
host column (arima/host/arima_host_entries.mojo); no GPU import. Statsmodels' fit(start_params=..) takes the same values.

Host words, once per fit that gives them: series x N of them, never the series' data. No state."""
from std.math import isfinite

from arima.impl.timeSeries.jones_body import test_invparams
from arima.trend import TrendPlan
from checks.numerics import ftz, identical_mul_add


def arima_start_values(
    address: Int, batch_size: Int, k: Int, n_exog: Int, p: Int, q: Int, P: Int, Q: Int, plan: TrendPlan,
    free_ar: Bool = False, free_ma: Bool = False,
) raises -> List[Float32]:
    """The starting parameters at `address` (float32, series x N; n_exog the trend's terms and the caller's regressors) as the
    fit takes them: the trend's coefficients and mu in the coordinates of its columns, the inverse of arima/trend.mojo
    `trend_report_series`. Refused by name: a value that is not finite, AR or MA terms the unconstrained search has no
    coordinates for (free_ar, free_ma: the fit searches them as they are, any will do), a variance that is not positive."""
    var width = k + n_exog + p + q + P + Q + 1
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    var v = List[Float32](length=batch_size * width, fill=Float32(0.0))
    for i in range(batch_size * width):  # small-loop(the starting parameters, once per fit that gives them)
        v[i] = src[unsafe_offset=i]
        if not isfinite(v[i]):
            raise Error("ValueError: ARIMA: start_params holds a value that is not finite, at series "
                        + String(i // width) + ", parameter " + String(i % width))
    var held = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(v.unsafe_ptr()))
    for b in range(batch_size):  # small-loop(the series of the starting parameters)
        var at = b * width
        var ar = at + k + n_exog
        var ma = ar + p
        var sar = ma + q
        var sma = sar + P
        if not (free_ar or (test_invparams(held, ar, p, True) and test_invparams(held, sar, P, True))):
            raise Error("ValueError: ARIMA: start_params of series " + String(b)
                        + ": non-stationary starting autoregressive parameters; give a stationary start")
        if not (free_ma or (test_invparams(held, ma, q, False) and test_invparams(held, sma, Q, False))):
            raise Error("ValueError: ARIMA: start_params of series " + String(b)
                        + ": non-invertible starting MA parameters; give an invertible start")
        if not (v[at + width - 1] > Float32(0.0)):
            raise Error("ValueError: ARIMA: start_params of series " + String(b)
                        + ": the last parameter is sigma2 and must be positive")
        var terms = len(plan.powers)
        if terms == 0:
            continue
        var plain = Float32(1.0)
        for i in range(p):  # small-loop(at most 8 coefficients)
            plain = ftz(plain - ftz(v[ar + i]))
        var seasonal = Float32(1.0)
        for i in range(P):  # small-loop(at most 8 coefficients)
            seasonal = ftz(seasonal - ftz(v[sar + i]))
        var level = ftz(plain * seasonal)
        for j in range(terms):  # small-loop(the trend's terms)
            var beta = ftz(ftz(v[at + k + j]) / plan.scales[j])
            v[at + k + j] = beta
            if plan.centres[j] != Float32(0.0):
                v[at] = ftz(identical_mul_add(ftz(beta * plan.centres[j]), level, ftz(v[at])))
    _ = len(v)  # read through its address above
    return v^
