# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""ARIMA at the public boundary (lane checks-a run 4, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests: python_capi/tests/test_parity_arima.py on
origin/archive/python-tests-disaster-20261209 (from test_arima_exog.py, test_arima_parameter_lifetime.py,
test_arima_surface.py). The forms (core/schema/forecast.json ARIMA): fit takes the series as y (series x
observations) and the regressors by name as "exog" (series, observations, regressors), as the generated ARIMA.fit
passes them (the core's C form; it was series as X and regressors as a rank-3 y, which the core reads as no y); forecast
(query 0, keyword steps) and predict (keywords start / end) are call_named calls whose dst is series x horizon, the
future regressors as X of (series * horizon) x regressors. The planted series are the old test's: a splitmix64
innovation (integer arithmetic, so every column draws the same values) through a float64 AR / MA recursion, one cast
to float32 at the end (as src/arima/checks/fixtures.mojo builds them). The regressor problem's noise is a fixed
draw (`pseudo`) where the old test drew NumPy normals (inputs only; nothing is compared with a stored value).

    0  oR319 test_exog_fit_forecast_and_refusals + test_exog_and_plain_models_save_their_two_formats: ARIMA(1, 0, 0),
       trend 'c' with two regressors: n_exog_ 2, beta_ 3 x 2, params_ 3 x 5; forecast(h, exog) has the bytes of
       predict(n_obs, n_obs + h, exog) and is finite; the refusals ("future values must be provided", "only in-sample",
       "regressor column", "dimensions mismatch", "non-finite value at series 1, row 2, regressor 1",
       "above the limit of 17", "without any regression component", "without exogenous regressors"); the regressor
       model's file is mojolearn-arima-2 with an exog member, the plain one mojolearn-arima-1 without; a loaded model
       keeps n_exog_, beta_'s bytes and the forecast's
    1  oR320 test_save_load_round_trip_over_every_input_kind: three orders, with and without regressors, float32 and
       float64 series: a loaded model has the fitted one's params_, x_, x0_, fx_, n_iter_, retcode_, llf_, aic_, bic_
       and forecast bytes, and saves again to the same bytes (Fortran / Array / nested-list / 1-D inputs are Python
       forms: C)
    2  oR321 test_public_parameter_bits_and_owner_lifetime: mu_, beta_, ar_, ma_, sar_, sma_, sigma2_ are params_'s
       column blocks bit for bit, read 16 times; an absent mu_ / beta_ is refused (AR, MA, seasonal with a regressor)
    3  oR322 / oR323 arm_recovery / arm_criteria: AR(1), MA(1), ARMA(1, 1) on six planted series of 512: params_ is
       6 x (p + q + 1), each coefficient within mult * sqrt((1 - c^2) / n) of the truth and not broadcast, retcode_ all
       0, llf_ = -fx_ (n - 1) (rel 1e-5), aic_ = 2 N - 2 llf, bic_ = log(T) N - 2 llf, bic_ > aic_
    4  oR324 / oR325 arm_predict / arm_forecast: predict(0, n) is 6 x 512 and finite, predict() the same shape, a
       window is the full one's slice (identical mode); ARIMA(1, 1, 1) on the integrated series predicts NaN (the
       canonical 0x7FC00000) at t = 0 and finite values after; the AR(1) forecast is phi^h times the last value (rel
       2e-3) and decays, and is predict(n, n + h) (identical); the differenced forecast keeps the level
    5  oR326 arm_batch: three of six series fit alone give the six-series fit's rows (params_, n_iter_, retcode_);
       one series alone is 1 x 2 and gives its row, forecast and in-sample prediction
"""
from std.math import isfinite, isnan
from checks.libm_ref import log, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import has, expect_words, one_key, one_value, pseudo, same_f32, same_f64, same_bytes
from native.parity_a_files import saved_members
from mojo_api.member import Member, named_int
from mojo_api.estimators_generated import ARIMA
from mojo_api.values import MemberMatrix, SchemaValue, lent_view_f32
from mojo_api.capi_extern import MEMBER_F32, MEMBER_F64, MEMBER_OP_PREDICT

comptime PARITY_ARIMA_CASES = 6
comptime N_OBS = 512
comptime BATCH = 6


def _arima(p: Int, d: Int, q: Int, trend: Optional[String]) raises -> ARIMA:
    return ARIMA(Optional[Tuple[Float64, Float64, Float64]]((Float64(p), Float64(d), Float64(q))), trend=trend)


def _arima_seasonal(p: Int, d: Int, q: Int, sp: Int, sd: Int, sq: Int, period: Int, trend: Optional[String],
                    maxiter: Int) raises -> ARIMA:
    return ARIMA(Optional[Tuple[Float64, Float64, Float64]]((Float64(p), Float64(d), Float64(q))),
                 seasonal_order=Optional[Tuple[Float64, Float64, Float64, Float64]](
                     (Float64(sp), Float64(sd), Float64(sq), Float64(period))),
                 trend=trend, maxiter=maxiter)


def _fit_series(mut m: ARIMA, series: MemberMatrix, exog: List[Float32], e: Int) raises:
    """fit(y, exog) in the C form (forecast.json "y:F32[s,o]", "exog:F32[s,o,e]?"; the generated ARIMA.fit): the
    series as y (series x observations), the regressors (series, observations, e) by name as "exog", e columns (the
    core's member_call_exog lays them out (series * observations) x e). e 0: none."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    if e > 0:
        keys.append(String("exog"))
        values.append(lent_view_f32(Int(exog.unsafe_ptr()), len(exog), e))
    m.member.fit(MemberMatrix(), series, MemberMatrix(), 0, keys, values)
    _ = len(exog)


def _fit(mut m: ARIMA, y: List[Float32], s: Int, o: Int, exog: List[Float32], e: Int) raises:
    _fit_series(m, MemberMatrix(Int(y.unsafe_ptr()), s, o, MEMBER_F32), exog, e)
    _ = len(y)


def _fit_refusal(mut m: ARIMA, y: List[Float32], s: Int, o: Int, exog: List[Float32], e: Int) -> String:
    try:
        _fit(m, y, s, o, exog, e)
    except problem:
        return String(problem)
    return String("")


def _future(fut: List[Float32], rows: Int, e: Int) -> MemberMatrix:
    if e == 0:
        return MemberMatrix()
    return MemberMatrix(Int(fut.unsafe_ptr()), rows, e, MEMBER_F32)


def _forecast(mut m: ARIMA, s: Int, h: Int, fut: List[Float32], fut_rows: Int, e: Int) raises -> List[Float32]:
    var dst = List[Float32](length=s * h, fill=0.0)
    _ = m.member.call_named(MEMBER_OP_PREDICT, 0, _future(fut, fut_rows, e), MemberMatrix(), MemberMatrix(),
                            one_key("steps"), one_value(named_int(h)), MemberMatrix(Int(dst.unsafe_ptr()), s, h, MEMBER_F32),
                            MemberMatrix())
    _ = len(fut)
    return dst^


def _forecast_refusal(mut m: ARIMA, s: Int, h: Int, fut: List[Float32], fut_rows: Int, e: Int) -> String:
    try:
        _ = _forecast(m, s, h, fut, fut_rows, e)
    except problem:
        return String(problem)
    return String("")


def _predict(mut m: ARIMA, s: Int, start: Int, end: Int, fut: List[Float32], fut_rows: Int, e: Int) raises -> List[Float32]:
    var width = end - start
    var dst = List[Float32](length=s * max(width, 1), fill=0.0)
    var keys: List[String] = ["start", "end"]
    var values = List[SchemaValue]()
    values.append(named_int(start))
    values.append(named_int(end))
    _ = m.member.call_named(MEMBER_OP_PREDICT, -1, _future(fut, fut_rows, e), MemberMatrix(), MemberMatrix(), keys,
                            values, MemberMatrix(Int(dst.unsafe_ptr()), s, max(width, 1), MEMBER_F32), MemberMatrix())
    _ = len(fut)
    return dst^


def _predict_all(mut m: ARIMA, s: Int, n: Int) raises -> List[Float32]:
    """predict() with no keyword: start 0, end n_obs."""
    var dst = List[Float32](length=s * n, fill=0.0)
    _ = m.member.call_named(MEMBER_OP_PREDICT, -1, MemberMatrix(), MemberMatrix(), MemberMatrix(), List[String](),
                            List[SchemaValue](), MemberMatrix(Int(dst.unsafe_ptr()), s, n, MEMBER_F32), MemberMatrix())
    return dst^


def _predict_refusal(mut m: ARIMA, s: Int, start: Int, end: Int, fut: List[Float32], fut_rows: Int, e: Int) -> String:
    try:
        _ = _predict(m, s, start, end, fut, fut_rows, e)
    except problem:
        return String(problem)
    return String("")


def _identical(m: ARIMA) -> Bool:
    return m.runtime_numeric_mode() == "identical"


def _none() -> List[Float32]:
    return List[Float32]()


# ---- 0 regressors


def _exog_problem(mut exog: List[Float32], mut fut: List[Float32], mut series: List[Float32]):
    """b 3, n 96, h 8: exog (3, 96, 2), fut (3, 8, 2), series = noise + 2 exog0 - 0.5 exog1 (a real regression)."""
    exog = pseudo(3 * 96 * 2, 131)
    fut = pseudo(3 * 8 * 2, 132)
    series = pseudo(3 * 96, 133)
    for i in range(3):  # small-loop(series)
        for t in range(96):  # small-loop(observations)
            var at = (i * 96 + t) * 2
            series[i * 96 + t] += Float32(2.0) * exog[at] - Float32(0.5) * exog[at + 1]


def _exog() raises:
    var exog = List[Float32]()
    var fut = List[Float32]()
    var series = List[Float32]()
    _exog_problem(exog, fut, series)
    var m = _arima(1, 0, 0, Optional[String](String("c")))
    _fit(m, series, 3, 96, exog, 2)
    require(m.n_exog_() == 2 and len(m.beta_()) == 6, "n_exog_ 2 and beta_ 3 x 2")
    require(len(m.params_()) == 3 * 5, "params_ is not 3 x (1 + 2 + 1 + 1)")
    var n = m.n_obs_()
    var fc = _forecast(m, 3, 8, fut, 24, 2)
    var pr = _predict(m, 3, n, n + 8, fut, 24, 2)
    require(same_f32(fc, pr), "forecast(h, exog) and predict(n_obs, n_obs + h, exog) differ")
    for i in range(len(fc)):  # small-loop(forecasts)
        require(isfinite(fc[i]), "a forecast is not finite")
    expect_words(_forecast_refusal(m, 3, 8, _none(), 0, 0), "future values must be provided", "forecast without exog")
    expect_words(_predict_refusal(m, 3, 0, n, fut, 24, 2), "only in-sample", "an in-sample predict with exog")
    var one_col = List[Float32](capacity=24)
    for i in range(24):  # small-loop(rows)
        one_col.append(fut[i * 2])
    expect_words(_forecast_refusal(m, 3, 8, one_col, 24, 1), "regressor column", "one regressor of two")
    var longer = pseudo(3 * 9 * 2, 134)
    expect_words(_forecast_refusal(m, 3, 8, longer, 27, 2), "dimensions mismatch", "regressors of h + 1 rows")
    var bad = fut.copy()
    bad[(1 * 8 + 2) * 2 + 1] = Float32(0.0) / Float32(0.0)
    expect_words(_forecast_refusal(m, 3, 8, bad, 24, 2), "non-finite value at series 1, row 2, regressor 1",
                 "a NaN future regressor")
    var wide = pseudo(3 * 96 * 18, 135)
    var w = _arima(1, 0, 0, Optional[String](String("c")))
    expect_words(_fit_refusal(w, series, 3, 96, wide, 18), "n_exog=18 exogenous regressors is above the limit of 17",
                 "18 regressors")
    var plain = _arima(1, 0, 0, Optional[String](String("c")))
    _fit(plain, series, 3, 96, _none(), 0)
    expect_words(_forecast_refusal(plain, 3, 8, fut, 24, 2), "without any regression component",
                 "exog for a model fitted without")
    var problem = String("")
    try:
        _ = plain.beta_()
    except error:
        problem = String(error)
    expect_words(problem, "without exogenous regressors", "beta_ of a model without regressors")
    # the two formats
    var saved = m.save_bytes()
    var plain_saved = plain.save_bytes()
    require(Member.format(saved) == "mojolearn-arima-2", "a regressor model's file is not mojolearn-arima-2")
    require(Member.format(plain_saved) == "mojolearn-arima-1", "a plain model's file is not mojolearn-arima-1")
    var with_exog = False
    var members = saved_members(saved)
    for i in range(len(members)):  # small-loop(the file's members)
        if members[i].name == "exog":
            with_exog = True
    require(with_exog, "the regressor model's file holds no exog member")
    var plain_members = saved_members(plain_saved)
    for i in range(len(plain_members)):  # small-loop(the file's members)
        require(plain_members[i].name != "exog", "a model with no regressors saved an exog member")
    var back = ARIMA.load(saved)
    require(back.n_exog_() == 2 and same_f32(back.beta_(), m.beta_()), "a loaded model lost n_exog_ or beta_'s bytes")
    require(same_f32(_forecast(back, 3, 8, fut, 24, 2), fc), "a loaded model forecast differently")


# ---- 1 save / load round trip


def _same_fields(mut a: ARIMA, mut b: ARIMA, what: String) raises:
    require(same_f32(a.params_(), b.params_()) and same_f32(a.x_(), b.x_()) and same_f32(a.x0_(), b.x0_())
            and same_f32(a.fx_(), b.fx_()), what + ": params_ / x_ / x0_ / fx_ differ")
    require(same_f64(a.n_iter_(), b.n_iter_()) and same_f64(a.retcode_(), b.retcode_()) and same_f64(a.llf_(), b.llf_())
            and same_f64(a.aic_(), b.aic_()) and same_f64(a.bic_(), b.bic_()), what + ": n_iter_ / retcode_ / llf_ / aic_ / "
            + "bic_ differ")


def _round_trip() raises:
    var base = pseudo(4 * 128, 141)
    var exog = pseudo(4 * 128 * 2, 142)
    var fut = pseudo(4 * 6 * 2, 143)
    var wide = List[Float64](capacity=len(base))
    for i in range(len(base)):  # small-loop(fixture values)
        wide.append(Float64(base[i]))
    for k in range(3):  # small-loop(the three orders)
        for with_exog in range(2):  # small-loop(without, with regressors)
            for as_f64 in range(2):  # small-loop(float32, float64 series)
                var m: ARIMA
                if k == 0:
                    m = _arima(1, 0, 0, None)
                elif k == 1:
                    m = _arima(0, 1, 1, None)
                else:
                    m = _arima_seasonal(1, 0, 0, 1, 0, 0, 4, Optional[String](String("c")), 1000)
                var e = 2 if with_exog == 1 else 0
                var series = MemberMatrix(Int(base.unsafe_ptr()), 4, 128, MEMBER_F32)
                if as_f64 == 1:
                    series = MemberMatrix(Int(wide.unsafe_ptr()), 4, 128, MEMBER_F64)
                _fit_series(m, series, exog, e)  # e 0: exog not read
                var what = String("order ") + String(k)
                if e > 0:
                    what += " with regressors"
                if as_f64 == 1:
                    what += " float64"
                var saved = m.save_bytes()
                var back = ARIMA.load(saved)
                _same_fields(back, m, what)
                require(same_f32(_forecast(back, 4, 6, fut, 24, e), _forecast(m, 4, 6, fut, 24, e)),
                        what + ": the loaded model forecast differently")
                require(same_bytes(back.save_bytes(), saved), what + ": a loaded model saves other bytes")
    _ = len(base) + len(exog) + len(wide)


# ---- 2 parameter blocks


def _block_cols(params: List[Float32], rows: Int, width: Int, first: Int, count: Int) -> List[Float32]:
    var out = List[Float32](capacity=rows * count)
    for r in range(rows):  # small-loop(series)
        for c in range(first, first + count):  # small-loop(the block's columns)
            out.append(params[r * width + c])
    return out^


def _absent(m: ARIMA, name: String) -> Bool:
    try:
        _ = m.member.attribute_f32(name)
    except:
        return True
    return False


def _lifetime_one(p: Int, q: Int, sp: Int, sq: Int, period: Int, intercept: Int, regressors: Int) raises:
    var y = pseudo(4 * 64, 151)
    var exog = pseudo(4 * 64 * 1, 152)
    var m = _arima_seasonal(p, 0 if q == 0 else (1 if p == 0 else 0), q, sp, 0, sq, period, None, 3)
    _fit(m, y, 4, 64, exog, regressors)
    var params = m.params_()
    var width = len(params) // 4
    var names: List[String] = ["mu_", "beta_", "ar_", "ma_", "sar_", "sma_", "sigma2_"]
    var widths: List[Int] = [intercept, regressors, p, q, sp, sq, 1]
    var offset = 0
    for i in range(7):  # small-loop(the seven blocks)
        if (names[i] == "mu_" or names[i] == "beta_") and widths[i] == 0:
            require(_absent(m, names[i]), names[i] + " of a model without it answered")
            continue
        var want = _block_cols(params, 4, width, offset, widths[i])
        for _ in range(16):  # small-loop(repeated reads)
            require(same_f32(m.member.attribute_f32(names[i]), want), names[i] + " is not params_'s column block")
        offset += widths[i]
    require(offset == width, "the blocks do not tile params_ (" + String(offset) + " of " + String(width) + ")")


def _lifetime() raises:
    # (order, seasonal order, intercept width: 1 when d + D == 0 and the trend is None, regressors)
    _lifetime_one(1, 0, 0, 0, 0, 1, 0)  # ar: (1, 0, 0)
    _lifetime_one(0, 1, 0, 0, 0, 0, 0)  # ma: (0, 1, 1), d = 1: no intercept
    _lifetime_one(1, 0, 1, 0, 4, 1, 1)  # seasonal_exog: (1, 0, 0) x (1, 0, 0, 4), one regressor


# ---- planted series (splitmix64)


def _splitmix(a: Int, b: Int, salt: Int) -> UInt64:
    var golden = UInt64(0x9E3779B97F4A7C15)
    var mix_a = UInt64(0xBF58476D1CE4E5B9)
    var mix_b = UInt64(0x94D049BB133111EB)
    var z = UInt64(a + 1) * golden + UInt64(b + 1) * mix_a + UInt64(salt + 1) * mix_b
    z = (z ^ (z >> 30)) * mix_a
    z = (z ^ (z >> 27)) * mix_b
    return z ^ (z >> 31)


def _innovation(series: Int, t: Int) -> Float64:
    var s = Float64(0.0)
    for j in range(4):  # small-loop(four uniforms)
        s += Float64(_splitmix(series, t * 4 + j, 7) >> 11) * (1.0 / 9007199254740992.0)
    return (s - 2.0) * 1.7320508075688772


def _planted(phi: Float64, theta: Float64, has_phi: Bool, has_theta: Bool, first: Int, n: Int) -> List[Float32]:
    var out = List[Float32](capacity=BATCH * n)
    for b in range(BATCH):  # small-loop(series)
        var x = Float64(0.0)
        var prev = Float64(0.0)
        for t in range(n):  # small-loop(observations)
            var e = _innovation(first + b, t)
            if has_phi and has_theta:
                x = phi * x + e + theta * prev
                prev = e
                out.append(Float32(x))
            elif has_phi:
                x = phi * x + e
                out.append(Float32(x))
            else:
                out.append(Float32(e + theta * prev))
                prev = e
    return out^


def _ar1() -> List[Float32]:
    return _planted(0.7, 0.0, True, False, 100, N_OBS)


# ---- 3 recovery and criteria


def _recovery_one(p: Int, q: Int, phi: Float64, theta: Float64, mult_phi: Float64, mult_theta: Float64,
                  first: Int) raises:
    var y = _planted(phi, theta, p == 1, q == 1, first, N_OBS)
    var m = _arima(p, 0, q, Optional[String](String("n")))
    _fit(m, y, BATCH, N_OBS, _none(), 0)
    var params = m.params_()
    require(len(params) == BATCH * (p + q + 1), "params_ is not 6 x (p + q + 1)")
    require(len(m.retcode_()) == BATCH and len(m.llf_()) == BATCH, "retcode_ / llf_ are not 6 values")
    for which in range(2):  # small-loop(phi, theta)
        var wanted = (p == 1) if which == 0 else (q == 1)
        if not wanted:
            continue
        var truth = phi if which == 0 else theta
        var mult = mult_phi if which == 0 else mult_theta
        var block = m.ar_() if which == 0 else m.ma_()
        var bound = mult * sqrt((1.0 - truth * truth) / Float64(N_OBS))
        for s in range(BATCH):  # small-loop(series)
            var g = Float64(block[s])
            require(abs(g - truth) <= bound, "a coefficient " + String(g) + " is not within " + String(bound) + " of "
                    + String(truth))
            for t in range(s):  # small-loop(earlier series)
                require(block[t] != block[s], "a coefficient was broadcast across the series")
    var codes = m.retcode_()
    for s in range(BATCH):  # small-loop(series)
        require(codes[s] == 0.0, "retcode_ is not 0 for series " + String(s))
    var llf = m.llf_()
    var fx = m.fx_()
    var aic = m.aic_()
    var bic = m.bic_()
    var n_par = Float64(p + q + 1)
    for s in range(BATCH):  # small-loop(series)
        var f = Float64(fx[s])
        require(abs(-f * Float64(N_OBS - 1) - llf[s]) / max(abs(llf[s]), 1.0) < 1e-5, "llf_ is not the fit's own point")
        require(abs(aic[s] - (2.0 * n_par - 2.0 * llf[s])) <= 1e-9, "aic_ is not 2 N - 2 llf")
        require(abs(bic[s] - (log(Float64(N_OBS)) * n_par - 2.0 * llf[s])) <= 1e-9, "bic_ is not log(T) N - 2 llf")
        require(bic[s] - aic[s] > 0.0, "bic_ is not above aic_")


def _recovery() raises:
    _recovery_one(1, 0, 0.7, 0.0, 4.75, 0.0, 100)
    _recovery_one(0, 1, 0.0, 0.5, 0.0, 5.23, 200)
    _recovery_one(1, 1, 0.6, 0.3, 7.07, 5.93, 300)


# ---- 4 predict and forecast


def _cols(v: List[Float32], rows: Int, width: Int, first: Int, count: Int) -> List[Float32]:
    return _block_cols(v, rows, width, first, count)


def _predict_forecast() raises:
    var y = _ar1()
    var m = _arima(1, 0, 0, Optional[String](String("n")))
    _fit(m, y, BATCH, N_OBS, _none(), 0)
    var full = _predict(m, BATCH, 0, N_OBS, _none(), 0, 0)
    for i in range(len(full)):  # small-loop(predictions)
        require(isfinite(full[i]), "an in-sample prediction is not finite")
    require(len(_predict_all(m, BATCH, N_OBS)) == BATCH * N_OBS, "predict() is not 6 x 512")
    var win = _predict(m, BATCH, 3, 9, _none(), 0, 0)
    require(len(win) == BATCH * 6, "predict(3, 9) is not 6 x 6: end is excluded")
    if _identical(m):
        require(same_f32(win, _cols(full, BATCH, N_OBS, 3, 6)), "a windowed predict is not the full one's slice")
    var w = List[Float32](length=len(y), fill=0.0)
    for s in range(BATCH):  # small-loop(series)
        var acc = Float32(0.0)
        for t in range(N_OBS):  # small-loop(observations): the integrated series (input construction)
            acc += y[s * N_OBS + t]
            w[s * N_OBS + t] = acc
    var refused = String("")
    try:  # (the constructor refuses it, as statsmodels' does: no model is made to fit)
        _ = _arima(1, 1, 1, Optional[String](String("c")))
    except problem:
        refused = String(problem)
    expect_words(refused, "trend terms of lower order than `d + D` cannot be",
                 "ARIMA(1, 1, 1) with trend 'c' (statsmodels' refusal)")
    var md = _arima(1, 1, 1, Optional[String](String("n")))
    _fit(md, w, BATCH, N_OBS, _none(), 0)
    var pd = _predict(md, BATCH, 0, N_OBS, _none(), 0, 0)
    for s in range(BATCH):  # small-loop(series)
        require(isnan(pd[s * N_OBS]), "the differenced model's prediction at t = 0 is not NaN")
        if _identical(md):
            require(bitcast[DType.uint32](pd[s * N_OBS]) == UInt32(0x7FC00000), "not the canonical NaN")
        for t in range(1, N_OBS):  # small-loop(observations)
            require(isfinite(pd[s * N_OBS + t]), "a differenced prediction after t = 0 is not finite")
    require(len(md.params_()) == BATCH * 3 and _absent(md, String("mu_")), "ARIMA(1, 1, 1) 'n': params_ 6 x 3, no mu_")
    var h = 6
    var fc = _forecast(m, BATCH, h, _none(), 0, 0)
    var phi = m.ar_()
    for s in range(BATCH):  # small-loop(series)
        var acc = Float64(y[s * N_OBS + N_OBS - 1])
        for i in range(h):  # small-loop(horizon)
            acc = Float64(phi[s]) * acc
            var got = Float64(fc[s * h + i])
            require(isfinite(fc[s * h + i]) and abs(got - acc) / max(abs(acc), 1e-3) < 2e-3,
                    "the AR(1) forecast is not phi^h times the last value")
        require(abs(Float64(fc[s * h + h - 1])) <= abs(Float64(fc[s * h])) + 1e-6, "a stationary AR(1) forecast grows")
    if _identical(m):
        require(same_f32(fc, _predict(m, BATCH, N_OBS, N_OBS + h, _none(), 0, 0)), "forecast(h) is not predict(n, n + h)")
    var fd = _forecast(md, BATCH, 4, _none(), 0, 0)
    for s in range(BATCH):  # small-loop(series)
        require(isfinite(fd[s * 4]) and abs(Float64(fd[s * 4])) > 0.25 * abs(Float64(w[s * N_OBS + N_OBS - 1])),
                "the differenced forecast lost the level")


# ---- 5 batch composition


def _rows(v: List[Float32], width: Int, pick: List[Int]) -> List[Float32]:
    var out = List[Float32](capacity=len(pick) * width)
    for i in range(len(pick)):  # small-loop(picked rows)
        for c in range(width):  # small-loop(columns)
            out.append(v[pick[i] * width + c])
    return out^


def _rows64(v: List[Float64], pick: List[Int]) -> List[Float64]:
    var out = List[Float64](capacity=len(pick))
    for i in range(len(pick)):  # small-loop(picked rows)
        out.append(v[pick[i]])
    return out^


def _batch() raises:
    var y6 = _ar1()
    var m6 = _arima(1, 0, 0, Optional[String](String("n")))
    _fit(m6, y6, BATCH, N_OBS, _none(), 0)
    var pick: List[Int] = [0, 2, 4]
    var m3 = _arima(1, 0, 0, Optional[String](String("n")))
    _fit(m3, _rows(y6, N_OBS, pick), 3, N_OBS, _none(), 0)
    var p6 = m6.params_()
    if _identical(m6):
        require(same_f32(m3.params_(), _rows(p6, 2, pick)), "three of six fit alone differ from the six-series fit")
    require(same_f64(m3.n_iter_(), _rows64(m6.n_iter_(), pick)) and same_f64(m3.retcode_(), _rows64(m6.retcode_(), pick)),
            "three of six: n_iter_ / retcode_ differ")
    var two: List[Int] = [2]
    var m1 = _arima(1, 0, 0, Optional[String](String("n")))
    _fit(m1, _rows(y6, N_OBS, two), 1, N_OBS, _none(), 0)
    require(len(m1.params_()) == 2, "a batch of one is not 1 x 2")
    if _identical(m6):
        require(same_f32(m1.params_(), _rows(p6, 2, two)), "one series alone differs")
        require(same_f32(_forecast(m1, 1, 5, _none(), 0, 0), _rows(_forecast(m6, BATCH, 5, _none(), 0, 0), 5, two)),
                "one series alone forecasts differently")
        require(same_f32(_predict(m1, 1, 0, 8, _none(), 0, 0), _rows(_predict(m6, BATCH, 0, 8, _none(), 0, 0), 8, two)),
                "one series alone predicts differently in-sample")


def arima_case(index: Int) raises:
    if index == 0:
        _exog()
    elif index == 1:
        _round_trip()
    elif index == 2:
        _lifetime()
    elif index == 3:
        _recovery()
    elif index == 4:
        _predict_forecast()
    else:
        _batch()


def run_checks() raises:
    check_cases_serial("parity_a arima", PARITY_ARIMA_CASES, arima_case)


def test_arima() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
