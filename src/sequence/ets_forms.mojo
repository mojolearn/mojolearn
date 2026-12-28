# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ETS WHOSE SERIES EACH HAVE THEIR OWN MODEL: the choice among models (the 'Z' letters and damped=None of the
specification) and the multiplicative trend, as statsforecast's `ets_f` makes them. The element bodies and the words
that name a model (no launch, no allocation); the fits, the forecast and the interval are sequence/ets.mojo's and
sequence/forecast_interval.mojo's one body each.

A FORM is one model as a number, `ets_form`: error + 2 trend + 6 season + 18 damped, error 0 A | 1 M, trend 0 N | 1 A |
2 M, season 0 N | 1 A | 2 M. It is word 9 of a series' info row (0 in the row of a fit whose series share one model),
so the forecast, the interval and the fitted values of a series read its own model.

THE CANDIDATES (`ets_candidates`), in the reference's order: errors A, M; trends N, A (M only where the trend letter is
M: the reference's AutoETS never searches it); seasons N, A, M; damped, then undamped. Left out, as there: an additive
error with a multiplicative trend or season, a multiplicative trend with an additive season, a damped model without a
trend, and a model of p parameters and starting states for p + 2 or fewer observations (there p + 1 or fewer are left
out and at p + 2 the criterion is infinite, which is never chosen). A series that is not positive
throughout takes no model with a multiplicative error or season (`op_ets_select`: it is a property of the series).

THE CHOICE: the smallest AICc, lik + 2 k + 2 k (k + 1) / (n - k - 1), k the smoothing parameters of the model (fixed ones
too, as there), its starting states and one for the variance; between equal ones the candidate earlier in that order.
A series of one repeated value is ETS(A, N, N) with alpha 0.9999, as there, whatever the letters: its level is the
value and its errors are 0, so nothing is estimated for it.

THE LAUNCHES (sequence/ets_forms_impl.mojo): the candidates are independent fits, so every (candidate, series) pair is
an element of one launch, in parallel; ETS(A, A | Ad, N) keeps the launch that model has on its own (a block of threads
a series, sequence/ets_team.mojo), so a chosen model has the bits of the same model asked by name."""
from sequence.ets import (
    ERR_M, SEAS_M, SEAS_N, ets_final_width, ets_fit_series, ets_forecast, _log,
)
from sequence.forecast_interval import ets_interval_series
from sequence.ops import FP, Args, add, ld, mul, st
from checks.numerics import ftz, identical_div

#: the letter that asks for a choice: error, trend, season; `damped` for both
comptime ETS_AUTO_ERROR = 2
comptime ETS_AUTO_TREND = 3
comptime ETS_AUTO_SEASON = 3
comptime ETS_AUTO_DAMPED = 2
comptime ETS_TREND_M = 2
#: the info row's word that holds the series' form
comptime ETS_INFO_FORM = 9
#: the smoothing parameter of a constant series
comptime ETS_CONSTANT_ALPHA = Float32(0.9999)

comptime OP_ETS_FORMS = 7841
comptime OP_ETS_FORMS_MT = 7842
comptime OP_ETS_SELECT = 7843
comptime OP_ETS_FORECAST_FORMS = 7844
comptime OP_ETS_INTERVAL_FORMS = 7845
comptime OP_ETSF_FIRST = 7841
comptime OP_ETSF_LAST = 7845


@always_inline
def ets_form(error: Int, trend: Int, season: Int, damped: Bool) -> Int:
    return error + 2 * trend + 6 * season + (18 if damped else 0)


@always_inline
def ets_form_error(form: Int) -> Int:
    return form % 2


@always_inline
def ets_form_trend(form: Int) -> Int:
    return (form // 2) % 3


@always_inline
def ets_form_season(form: Int) -> Int:
    return (form // 6) % 3


@always_inline
def ets_form_damped(form: Int) -> Bool:
    return form >= 18


@always_inline
def ets_form_own_launch(form: Int) -> Bool:
    """ETS(A, A | Ad, N), the model with a launch of its own (module note)."""
    return ets_form_error(form) == 0 and ets_form_trend(form) == 1 and ets_form_season(form) == 0


@always_inline
def ets_form_count(form: Int, m: Int) -> Int:
    """The smoothing parameters and starting states of a model with m seasons."""
    var trend = 1 if ets_form_trend(form) != 0 else 0
    var season = 1 if ets_form_season(form) != 0 else 0
    return 2 + 2 * trend + (1 if ets_form_damped(form) else 0) + season * m


def ets_candidates(error: Int, trend: Int, season: Int, damped: Int, n: Int, m: Int) -> List[Int]:
    """The forms the letters admit for series of n observations, in the order of the module note. Once per fit."""
    var found = List[Int]()
    for e in range(2):  # small-loop(at most 24 models)
        if error != ETS_AUTO_ERROR and error != e:
            continue
        for t in range(3):
            if trend != t and not (trend == ETS_AUTO_TREND and t != ETS_TREND_M):
                continue
            for s in range(3):
                if season != ETS_AUTO_SEASON and season != s:
                    continue
                if (e == 0 and (t == ETS_TREND_M or s == SEAS_M)) or (t == ETS_TREND_M and s == 1):
                    continue
                for d in range(1, -1, -1):
                    if (damped != ETS_AUTO_DAMPED and damped != d) or (t == 0 and d == 1):
                        continue
                    var form = ets_form(e, t, s, d == 1)
                    if ets_form_count(form, m) < n - 2:
                        found.append(form)
    return found^


@always_inline
def _ets_forms[MT: Bool](t: Int, a: Args):
    """One fit of a candidate: element t = r x B + series, r the launch's row of p6 (two words a row: the candidate's
    place, its form). p0 y [B, n]; p1 forecasts [C, B, h] out; p2 info [C, B, 10] out; p3 scratch [rows, B, i8]; p4
    initial seasonal states [C, B, m] out; p5 final states out, B x ets_final_width(m) words a candidate, a candidate
    without a season's rows ets_final_width(1) apart. i0 n, i1 h, i5 fixed mask, i7 m, i8 the scratch stride, i10 B; f0
    .. f4 and i9 as op_ets."""
    var b = a.i10
    var r = t // b
    var at = Int(ld(a.p6, 2 * r)) * b
    var form = Int(ld(a.p6, 2 * r + 1))
    var season = ets_form_season(form)
    var s = t - r * b
    var row = at + s
    var own = ets_final_width(a.i7 if season != SEAS_N else 1)
    # (its scratch is the element's: r b + s = t)
    ets_fit_series[MT](s, a, ets_form_error(form), ets_form_trend(form), ets_form_damped(form), season,
                       a.p1.unsafe_offset(row * a.i1), a.p2.unsafe_offset(row * 10), a.p3.unsafe_offset(t * a.i8),
                       a.p4.unsafe_offset(row * a.i7), a.p5.unsafe_offset(at * ets_final_width(a.i7) + s * own))


@always_inline
def _ets_aicc(lik: Float32, form: Int, n: Int, m: Int) -> Float32:
    """The criterion (module note); n - k - 1 >= 1 for every candidate (`ets_candidates`)."""
    var k = ets_form_count(form, m) + 1
    var penalty = add(Float32(2 * k), ftz(identical_div(Float32(2 * k * (k + 1)), Float32(n - k - 1))))
    return add(lik, penalty)


def op_ets_select(t: Int, a: Args):
    """Series t's model among the candidates (module note) and its rows. p0 y [B, n]; p1, p2, p4, p5 the candidates' rows
    (`_ets_forms`); p6 the candidates' forms [C]; p7 forecast [B, h] out; p8 info [B, 10] out, word 9 the form; p9
    initial seasonal states [B, m] out (0 without a season); p10 final states [B, ets_final_width(m)] out. i0 n, i1 h,
    i2 C, i7 m, i10 B."""
    var n = a.i0
    var h = a.i1
    var m = a.i7
    var width = ets_final_width(m)
    var y = a.p0.unsafe_offset(t * n)
    var f = a.p7.unsafe_offset(t * h)
    var info = a.p8.unsafe_offset(t * 10)
    var states = a.p9.unsafe_offset(t * m)
    var final = a.p10.unsafe_offset(t * width)
    var first = ld(y, 0)
    var constant = True
    var positive = True
    for i in range(n):
        var v = ld(y, i)
        constant = constant and v == first
        positive = positive and v > Float32(0.0)
    for j in range(m):
        st(states, j, Float32(0.0))
    for j in range(width):
        st(final, j, Float32(0.0))
    if constant:
        for i in range(h):
            st(f, i, first)
        for j in range(10):
            st(info, j, Float32(0.0))
        st(info, 0, ETS_CONSTANT_ALPHA)
        st(info, 2, Float32(1.0))
        st(info, 3, first)
        st(info, 5, mul(Float32(n), _log(Float32(1e-8))))  # (`ets_calc`'s likelihood of a sum of squares of 0)
        st(info, 7, Float32(1.0))
        st(final, 0, first)
        return
    var best = -1
    var least = Float32(0.0)
    for c in range(a.i2):  # the candidates of one series
        var form = Int(ld(a.p6, c))
        if not positive and (ets_form_error(form) == ERR_M or ets_form_season(form) == SEAS_M):
            continue
        var v = _ets_aicc(ld(a.p2, (c * a.i10 + t) * 10 + 5), form, n, m)
        # (a NaN is taken only while nothing else was; equal ones keep the earlier)
        if best < 0 or v < least or (least != least and v == v):
            best = c
            least = v
    if best < 0:
        best = 0
    var form = Int(ld(a.p6, best))
    var season = ets_form_season(form)
    var row = best * a.i10 + t
    for i in range(h):
        st(f, i, ld(a.p1, row * h + i))
    for j in range(ETS_INFO_FORM):
        st(info, j, ld(a.p2, row * 10 + j))
    st(info, ETS_INFO_FORM, Float32(form))
    if season != SEAS_N:
        for j in range(m):
            st(states, j, ld(a.p4, row * m + j))
    var own = ets_final_width(m if season != SEAS_N else 1)
    var kept = a.p5.unsafe_offset(best * a.i10 * width + t * own)
    for j in range(own):
        st(final, j, ld(kept, j))


def op_ets_forecast_forms(t: Int, a: Args):
    """`op_ets_forecast` of series that each have a form: p0 the final states [B, ets_final_width(m)], p2 the info rows
    [B, 10], p1 forecast [B, h] out. i1 h, i7 m."""
    var info = a.p2.unsafe_offset(t * 10)
    var form = Int(ld(info, ETS_INFO_FORM))
    var season = ets_form_season(form)
    var m = a.i7 if season != SEAS_N else 1
    var fin = a.p0.unsafe_offset(t * ets_final_width(a.i7))
    var f = a.p1.unsafe_offset(t * a.i1)
    if ets_form_trend(form) == ETS_TREND_M:
        ets_forecast[True](fin, ld(info, 2), True, season, m, a.i1, f)
    else:
        ets_forecast(fin, ld(info, 2), ets_form_trend(form) == 1, season, m, a.i1, f)


def op_ets_interval_forms(t: Int, a: Args):
    """`op_ets_interval` of series that each have a form, which says what i7, i8 and i9 say there: the same arguments, the
    seasonal and final states' rows as wide as the season m asked (i2) for every series."""
    var form = Int(ld(a.p1, t * 10 + ETS_INFO_FORM))
    var err = ets_form_error(form)
    var trend = ets_form_trend(form)
    var season = ets_form_season(form)
    var states = a.p10.unsafe_offset(t * a.i2)
    var fin = a.p11.unsafe_offset(t * ets_final_width(a.i2))
    if trend == ETS_TREND_M:
        ets_interval_series[True](t, a, err, trend, season, states, fin)
    else:
        ets_interval_series[False](t, a, err, trend, season, states, fin)


@always_inline
def apply_ets_forms[OP: Int](t: Int, a: Args):
    comptime if OP == OP_ETS_FORMS:
        _ets_forms[False](t, a)
    elif OP == OP_ETS_FORMS_MT:
        _ets_forms[True](t, a)
    elif OP == OP_ETS_SELECT:
        op_ets_select(t, a)
    elif OP == OP_ETS_FORECAST_FORMS:
        op_ets_forecast_forms(t, a)
    elif OP == OP_ETS_INTERVAL_FORMS:
        op_ets_interval_forms(t, a)
