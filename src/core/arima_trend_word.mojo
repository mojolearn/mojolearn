# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ARIMA's trend as one word: the member's word 8 and the `k` of every native ARIMA entry. Bit j says the model holds
the power j of time: 'n' 0, 'c' 1, 't' 2, 'ct' 3, 'ctt' 7, a polynomial list bit j where its entry j is above 0
(statsmodels 0.15.0's `prepare_trend_spec`). Bit 0 is the intercept the filter has (`ARIMAOrder.k`, mu); the powers
from 1 on are its first regressors (arima/trend.mojo). Host words, read once per call. A leaf: the parameter reader
imports it, so it imports nothing."""

#: The highest power a trend may hold.
comptime ARIMA_TREND_MAX_POWER = 24


@always_inline
def arima_trend_intercept(trend: Int) -> Int:
    return trend & 1


def arima_trend_count(trend: Int) -> Int:
    """The regressors the trend adds: its powers from 1 on."""
    var count = 0
    var left = trend >> 1
    while left > 0:  # small-loop(the powers of the word); a trend of an intercept or none takes no step
        count += left & 1
        left >>= 1
    return count


def arima_trend_check(trend: Int, d: Int, seasonal_d: Int) raises:
    """A trend word of this table, and statsmodels' refusal of a term the differencing removes (its words). The
    intercept alone in a differenced model is mu, the constant of the differenced series: it is not a power of time."""
    if trend < 0 or trend >= (2 << ARIMA_TREND_MAX_POWER):
        raise Error("ValueError: ARIMA: trend holds a power of time above " + String(ARIMA_TREND_MAX_POWER)
            + ", which leaves the range of float32; use a lower power, or pass the term scaled as exog")
    if trend <= 1 or d + seasonal_d == 0:
        return
    if d + seasonal_d <= ARIMA_TREND_MAX_POWER and (trend & ((1 << (d + seasonal_d)) - 1)) == 0:
        return
    raise Error("ValueError: In models with integration (`d > 0`) or seasonal integration (`D > 0`), trend terms of "
        + "lower order than `d + D` cannot be (as they would be eliminated due to the differencing operation). For "
        + "example, a constant cannot be included in an ARIMA(1, 1, 1) model, but including a linear trend, which "
        + "would have the same effect as fitting a constant to the differenced data, is allowed.")
