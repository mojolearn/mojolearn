# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes and request words of the x_sequence glue entries: the forecaster bodies.

The entries are sequence/xseq_glue_host.mojo `x_sequence_glue_host_v1` and sequence/xseq_glue_device.mojo
`x_sequence_glue_device_v1`; the route rows name them (sequence/member_route_rows_fam2g.mojo, tsa/forecast_x_rows.mojo).

Glue request layouts (a: addresses, p: Int words, f: Float64 words). The
words are exactly the former Python entry's `addrs`, `ip`, `fp` lists, in
the same order (`sequence/ops_impl.mojo` documents each `*_impl`):
  XS_THETA                  a [y, forecast, info]         p [B, n, h, m, code, additive, mask] f [3]
  XS_THETA_FORECAST         a [y, info, forecast]         p [B, n, h, m]
  XS_CROSTON                a [y, mean]                   p [B, n, variant]
  XS_CROSTON_FORECAST       a [mean, forecast]            p [B, h]
  XS_ETS                    a [y, forecast, info, states, final] p [9 or 10]  f [4 or 5]
  XS_ETS_FORECAST           a [final, info, forecast]     p [B, h, trend, season, m]
                            (lane w705b: the forecast at another horizon from the fit's kept final states)
                            (trend 3: each series has a model of its own, in its info row)
  XS_ETS_FORMS              a [y, forecast, info, states, final] p [B, n, h, mask, m, stop, C, C forms]  f [4 or 5]
                            (each series' best of C models: sequence/ets_forms_impl.mojo)
  XS_GARCH                  a [y, params, info, sigma, forecast] p [7 or 9]
  XS_PROPHET_DAYS           a [src, days, info]           p [N, kind]
                            (lane w1180: src a slot's word, below 0: float64 days read there, days not written, info 5
                            words; the Prophet lists' other arrays may be slots' words too, but holidays, cap and floor)
  XS_PROPHET_FEATURES       a [days, periods, t, frac]    p [N, ns]    f [start, t_scale]
  XS_PROPHET_CHANGEPOINTS   a [days, user, out]           p [N, n_user, hist, n_cp] f [start, t_scale]
  XS_PROPHET_FIT            prophet_fit_impl's lists
  XS_PROPHET_PREDICT        prophet_predict_impl's lists
  XS_PROPHET_PREDICT_DAYS   prophet_predict_days_impl's lists
  XS_VAR_FIT                a [y, params, sigma, resid]   p [n, k, p, trend]
                            with exogenous regressors a [.., exog (n, kx)] p [.., kx]
                            the order search a [y, log-determinant (1), 0, 0, exog or 0] p [n, k, p, trend, kx, 1]
  XS_VAR_FORECAST          a [history, params, out]      p [k, p, trend, steps]
                            with exogenous regressors a [.., future exog (steps, kx)] p [.., kx]
  XS_THETA_INTERVAL .. XS_ARIMA_INTERVAL (17 .. 22: prediction intervals and fitted values)
                            the lists of sequence/forecast_interval_impl.mojo
  XS_STL                    a [y, season, trend, weights, resid] p [the STL plan words]
  XS_STL_STRENGTH           a [y, strength (B)]         p [the STL plan words]  (AutoARIMA's choice of D)
  XS_GARCH_SIMULATE         a [params, y, sigma, values, volatility|variance, mean variance] p [11]
                            (audit-new-finance: sequence/garch_sim_impl.mojo; simulate, and the simulation forecast)
                            XS_GARCH and XS_GARCH_SIMULATE take a sixth / seventh address and more words for a power
                            or a regression mean (sequence/garch_spec.mojo, sequence/garch_sim_impl.mojo)
  XS_GARCH_MEAN             a [y, params, residual variances, future x or 0, mean, variance] p [6 + 2 nl]
  XS_GARCH_SCALE            a [y, x or 0, scales, scaled y] p [6 + 2 nl]
The result word is the body's Int result. (XS_GARCH_SIMULATE was appended as operation 15: every earlier operation
keeps its number and layout; XS_OP_COUNT grew with it. XS_ETS writes its final states too, lane w705b:
XS_ETS_FORECAST is operation 16.)
"""

comptime XS_THETA = 0
comptime XS_THETA_FORECAST = 1
comptime XS_CROSTON = 2
comptime XS_CROSTON_FORECAST = 3
comptime XS_ETS = 4
comptime XS_GARCH = 5
comptime XS_PROPHET_DAYS = 6
comptime XS_PROPHET_FEATURES = 7
comptime XS_PROPHET_CHANGEPOINTS = 8
comptime XS_PROPHET_FIT = 9
comptime XS_PROPHET_PREDICT = 10
comptime XS_PROPHET_PREDICT_DAYS = 11
comptime XS_VAR_FIT = 12
comptime XS_VAR_FORECAST = 13
comptime XS_STL = 14
comptime XS_GARCH_SIMULATE = 15
comptime XS_ETS_FORECAST = 16
comptime XS_THETA_INTERVAL = 17
comptime XS_ETS_INTERVAL = 18
comptime XS_CROSTON_SCORES = 19
comptime XS_CROSTON_CONFORMAL = 20
comptime XS_CROSTON_FITTED = 21
comptime XS_ARIMA_INTERVAL = 22
comptime XS_GARCH_MEAN = 23
comptime XS_GARCH_SCALE = 24
comptime XS_STL_STRENGTH = 25
comptime XS_ETS_FORMS = 26
#: lane w1116 (appended: every earlier operation keeps its number and layout): the feature columns of a Prophet model at
#: given times, a [days, periods, orders, holidays, t out, X out] p [M, ns, nh, K] f [start, t_scale]
#: (sequence/ops_impl.mojo `prophet_design_impl`), and the gradient of its fit's objective at given parameters,
#: `prophet_slope_impl`'s lists (the fit's, with params and info read and the gradient written)
comptime XS_PROPHET_DESIGN = 27
comptime XS_PROPHET_SLOPE = 28
comptime XS_OP_COUNT = 29

# REMOVED (lane w1134, 2026-12-30): this file's slots per tier and vendor with their publish, read and resolve
# (docs/TOMBSTONES.md NEURAL_ENTRY_TABLES); the member device store's entry and `xseq_store_ref` went before them
# (2026-12-14, recoverable at a115eb634e and 3735378b21).


def xseq_glue_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    """Refuse a malformed request before any word is read; the per-operation
    word counts are each body's own checks (the former Python entries')."""
    if operation < 0 or operation >= XS_OP_COUNT:
        raise Error("x_sequence glue: unknown operation " + String(operation))
    if not result or na < 0 or np < 0 or nf < 0:
        raise Error("x_sequence glue: invalid request spans")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff):
        raise Error("x_sequence glue: null request span")


def xseq_glue_ints(address: Int, count: Int) -> List[Int]:
    """A request span as the typed list the bodies take (the former
    `py_ints` conversion); argument words, not data."""
    var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[Int](capacity=max(count, 1))
    for i in range(count):  # small-loop(entry argument words, not data)
        out.append(p[unsafe_offset=i])
    return out^


def xseq_glue_floats(address: Int, count: Int) -> List[Float64]:
    """A request span as the typed Float64 list (the former `py_f64s`)."""
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[Float64](capacity=max(count, 1))
    for i in range(count):  # small-loop(entry argument words, not data)
        out.append(p[unsafe_offset=i])
    return out^
