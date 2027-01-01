# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ARIMA's trend as one word: the member's word 8 and the `k` of every native ARIMA entry. Bit j says the model holds
the power j of time: 'n' 0, 'c' 1, 't' 2, 'ct' 3, 'ctt' 7, a polynomial list bit j where its entry j is above 0
(statsmodels 0.15.0's `prepare_trend_spec`). Bit 0 is the intercept the filter has (`ARIMAOrder.k`, mu); the powers
from 1 on are its first regressors (arima/trend.mojo). Five bits above every power are no part of the trend:
ARIMA_KEEPS_DIFFERENCES, ARIMA_ASKS_VARIANCE and the three of ARIMA_SEARCH_BITS; the bits from 32 on say where time starts (`arima_trend_shift`). Host words, read once per call. A leaf: the parameter reader
imports it, so it imports nothing."""

#: The highest power a trend may hold.
comptime ARIMA_TREND_MAX_POWER = 24
#: One more bit of the word, no power of time: simple_differencing=False, the differences kept in the filter's state. It
#: travels with the trend because every fit, prediction, resident copy and saved model of ARIMA carries this word.
comptime ARIMA_KEEPS_DIFFERENCES = 1 << 30
#: A bit of one predict call, never of a model: the filter writes each step's error variance where the call would have had
#: its predictions (the intervals of a model whose filter does not run at its steady state: tsa/forecast_member.mojo).
comptime ARIMA_ASKS_VARIANCE = 1 << 29
#: Three more bits of the word, what the fit searches (lane w1289d): enforce_stationarity=False, the autoregressive terms
#: as they are and the ARMA states started unknown; enforce_invertibility=False, the moving-average terms as they are;
#: concentrate_scale=True, sigma2 no parameter of the likelihood but its best value at the others.
comptime ARIMA_FREE_AR = 1 << 28
comptime ARIMA_FREE_MA = 1 << 27
comptime ARIMA_CONCENTRATES = 1 << 26
#: The three together: what a reader of the powers alone leaves out and a saved model puts back.
comptime ARIMA_SEARCH_BITS = ARIMA_FREE_AR | ARIMA_FREE_MA | ARIMA_CONCENTRATES
#: The powers of time and the intercept, bits 0 .. 25.
comptime ARIMA_TREND_BITS = ARIMA_CONCENTRATES - 1
comptime _POWERS = ARIMA_TREND_BITS
#: Where the first observation's time stands in the word (trend_offset; lane w1289c): trend_offset - 1 in ARIMA_SHIFT_BITS bits
#: from bit 32, a negative one as twice its size less one, any other as twice itself; 0, time 1, is a word without it. The
#: word stays below 2^52, exact in the float64 a member's parameters are.
comptime ARIMA_SHIFT_AT = 32
comptime ARIMA_SHIFT_BITS = 20
comptime ARIMA_WORD_END = 1 << (ARIMA_SHIFT_AT + ARIMA_SHIFT_BITS)
#: The least and the greatest trend_offset a word holds.
comptime ARIMA_OFFSET_LEAST = 1 - (1 << (ARIMA_SHIFT_BITS - 1))
comptime ARIMA_OFFSET_GREATEST = 1 << (ARIMA_SHIFT_BITS - 1)


@always_inline
def arima_trend_shift(trend: Int) -> Int:
    """What is added to the time index 1, 2, .. of the word's powers: trend_offset - 1."""
    var held = trend >> ARIMA_SHIFT_AT
    return held >> 1 if (held & 1) == 0 else -((held + 1) >> 1)


@always_inline
def arima_trend_shifted(offset: Int) -> Int:
    """The bits of a trend_offset in ARIMA_OFFSET_LEAST .. ARIMA_OFFSET_GREATEST."""
    var shift = offset - 1
    return (2 * shift if shift >= 0 else -2 * shift - 1) << ARIMA_SHIFT_AT


@always_inline
def arima_keeps_differences(trend: Int) -> Bool:
    return (trend & ARIMA_KEEPS_DIFFERENCES) != 0


@always_inline
def arima_asks_variance(trend: Int) -> Bool:
    return (trend & ARIMA_ASKS_VARIANCE) != 0


@always_inline
def arima_frees_ar(trend: Int) -> Bool:
    return (trend & ARIMA_FREE_AR) != 0


@always_inline
def arima_frees_ma(trend: Int) -> Bool:
    return (trend & ARIMA_FREE_MA) != 0


@always_inline
def arima_concentrates(trend: Int) -> Bool:
    return (trend & ARIMA_CONCENTRATES) != 0


@always_inline
def arima_trend_intercept(trend: Int) -> Int:
    return trend & 1


def arima_trend_count(trend: Int) -> Int:
    """The regressors the trend adds: its powers from 1 on."""
    var count = 0
    var left = (trend & _POWERS) >> 1
    while left > 0:  # small-loop(the powers of the word); a trend of an intercept or none takes no step
        count += left & 1
        left >>= 1
    return count


def arima_trend_check(word: Int, d: Int, seasonal_d: Int) raises:
    """A `k` of the native entries: a word of this table, no power of time below d + D in it. The word 1 alone passes in
    a differenced model too: there it is mu, the constant of the differenced series, which AutoARIMA's fit_intercept
    asks for. ARIMA's own `trend` is held to the reference's whole rule by `arima_trend_refuse_eliminated`."""
    var trend = word & _POWERS if word >= 0 else word
    if (trend < 0 or trend >= (2 << ARIMA_TREND_MAX_POWER) or (word & (ARIMA_KEEPS_DIFFERENCES << 1)) != 0
            or word >= ARIMA_WORD_END):
        raise Error("ValueError: ARIMA: trend holds a power of time above " + String(ARIMA_TREND_MAX_POWER)
            + ", which leaves the range of float32; use a lower power, or pass the term scaled as exog")
    if trend != 1:
        arima_trend_refuse_eliminated(trend, d, seasonal_d)


def arima_trend_refuse_eliminated(trend: Int, d: Int, seasonal_d: Int) raises:
    """statsmodels' ARIMA refusal, in its words, of a term the differencing removes: every power held, the constant
    ('c', the power 0) included, is at least d + D."""
    if trend == 0 or d + seasonal_d == 0:
        return
    if d + seasonal_d <= ARIMA_TREND_MAX_POWER and (trend & ((1 << (d + seasonal_d)) - 1)) == 0:
        return
    raise Error("ValueError: In models with integration (`d > 0`) or seasonal integration (`D > 0`), trend terms of "
        + "lower order than `d + D` cannot be (as they would be eliminated due to the differencing operation). For "
        + "example, a constant cannot be included in an ARIMA(1, 1, 1) model, but including a linear trend, which "
        + "would have the same effect as fitting a constant to the differenced data, is allowed.")
