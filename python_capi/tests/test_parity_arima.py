# SPDX-License-Identifier: Apache-2.0
"""Parity of the old ARIMA tests of the Python surface (last held at e8b04101e1^): bindings/mojolearn/tests/
test_arima_exog.py, test_arima_parameter_lifetime.py and test_arima_surface.py (its arms: refusals, recovery, criteria,
predict, forecast, batch composition). The kernels (Kalman filter, Jones transform, the fit's QR, L-BFGS, recovery and
batch invariance at the kernel boundary) are src/arima/checks/arima_check.mojo and fit_check.mojo; the host bodies are
src/checks/native_tests/tsa_training_arima.mojo and arima_state.mojo. This file is the public estimator's path: the
admission of y and exog, the returned shapes, the named parameter views, the refusals' classes and words, the model
file. Audit parity-tests E, chunk 1 (2026-12-09).

Expected values are the old tests' literals, a planted truth (the series are generated in this file from known
coefficients by the splitmix64 generator of src/arima/checks/fixtures.mojo, restated), a closed form in the fitted
values (the AR(1) forecast phi^h * y_n, aic = 2N - 2 llf, bic = log(T) N - 2 llf), or an equality of two public routes.
Nothing is computed by a reference library. Bit-for-bit arms are asserted in `identical` mode only (as the old file).

Independent tests (pytest -n <cores>); each makes its own estimators and its own files under tmp_path.
"""
import gc
import math
import zipfile

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

IDENTICAL = ml.numeric_mode() == "identical"


def _bits_equal(got, want, what):
    """Bit-for-bit in `identical`; in `fast` only the shapes (the old file's `bits_equal`, gated by the tier)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    if IDENTICAL:
        assert got.tobytes() == want.tobytes(), what


def _refused(exc, needle, fn, *a, **kw):
    with pytest.raises(exc) as e:
        fn(*a, **kw)
    if needle is not None:
        assert needle in str(e.value), (needle, str(e.value))


# ------------------------------------------------------------------ test_arima_exog.py

def _exog_problem():
    rng = np.random.default_rng(0)
    b, n, h = 3, 96, 8
    exog = rng.standard_normal((b, n, 2)).astype(np.float32)
    fut = rng.standard_normal((b, h, 2)).astype(np.float32)
    series = rng.standard_normal((b, n)).astype(np.float32)
    for i in range(b):
        # a real regression component, so beta is not a fit of noise on noise (input construction only)
        series[i] += (2.0 * exog[i, :, 0] - 0.5 * exog[i, :, 1]).astype(np.float32)
    return rng, b, n, h, exog, fut, series


def test_exog_fit_forecast_and_refusals():
    # old: test_arima_exog.py test_exog_fit_forecast_and_save_when_a_binding_can_fit (fit, forecast, refusals)
    rng, b, n, h, exog, fut, series = _exog_problem()
    m = ml.ARIMA(order=(1, 0, 0), trend="c").fit(series, exog)
    assert m.n_exog_ == 2 and np.asarray(m.beta_).shape == (b, 2), m.n_exog_
    assert np.asarray(m.params_).shape == (b, 1 + 2 + 1 + 1), np.asarray(m.params_).shape
    fc = np.asarray(m.forecast(h, exog=fut))
    pr = np.asarray(m.predict(m.n_obs_, m.n_obs_ + h, exog=fut))
    assert fc.tobytes() == pr.tobytes(), "forecast(h, exog) and predict(n_obs, n_obs + h, exog) differ"
    assert np.isfinite(fc).all(), fc
    _refused(ValueError, "future values must be provided", m.forecast, h)
    _refused(ValueError, "only in-sample", m.predict, 0, m.n_obs_, exog=fut)
    _refused(ValueError, "regressor column", m.forecast, h, exog=fut[:, :, :1])
    _refused(ValueError, "dimensions mismatch", m.forecast, h,
             exog=rng.standard_normal((b, h + 1, 2)).astype(np.float32))
    bad = fut.copy()
    bad[1, 2, 1] = np.nan
    _refused(Exception, "non-finite value at series 1, row 2, regressor 1", m.forecast, h, exog=bad)
    # one regressor above the QR solver's column bound (EXOG_MAX = 17)
    wide = rng.standard_normal((b, n, 18)).astype(np.float32)
    _refused(Exception, "EXOG_MAX", lambda: ml.ARIMA(order=(1, 0, 0), trend="c").fit(series, wide))
    plain = ml.ARIMA(order=(1, 0, 0), trend="c").fit(series)
    _refused(ValueError, "without any regression component", plain.forecast, h, exog=fut)
    _refused(AttributeError, "without exogenous regressors", lambda: plain.beta_)


def test_exog_and_plain_models_save_their_two_formats(tmp_path):
    # old: test_arima_exog.py test_exog_fit_forecast_and_save_when_a_binding_can_fit (the model files). The old
    # `host_model(path).forecast` arm has no successor: the forecast host binding is gone and `host_model` serves
    # predict only (the CPU column loads the same file through ARIMA.load).
    _, b, n, h, exog, fut, series = _exog_problem()
    m = ml.ARIMA(order=(1, 0, 0), trend="c").fit(series, exog)
    plain = ml.ARIMA(order=(1, 0, 0), trend="c").fit(series)
    fc = np.asarray(m.forecast(h, exog=fut))
    p_exog, p_plain = tmp_path / "exog.npz", tmp_path / "plain.npz"
    m.save(p_exog)
    plain.save(p_plain)
    with zipfile.ZipFile(p_exog) as zf:
        assert "exog.npy" in zf.namelist(), zf.namelist()
    with zipfile.ZipFile(p_plain) as zf:
        assert "exog.npy" not in zf.namelist(), "a model with no regressors saved an exog member"
    with np.load(p_exog, allow_pickle=False) as f:
        assert str(f["format"]) == "mojolearn-arima-2"
    with np.load(p_plain, allow_pickle=False) as f:
        assert str(f["format"]) == "mojolearn-arima-1"
    back = ml.ARIMA.load(p_exog)
    assert back.n_exog_ == 2
    assert np.asarray(back.beta_).tobytes() == np.asarray(m.beta_).tobytes()
    assert np.asarray(back.forecast(h, exog=fut)).tobytes() == fc.tobytes(), "a loaded model forecast differently"


_INPUT_KINDS = ("float32 C ndarray", "float64 ndarray", "float32 F ndarray", "mojolearn Array", "nested list",
                "one series")
_ORDERS = (dict(order=(1, 0, 0)), dict(order=(0, 1, 1)), dict(order=(1, 0, 0), seasonal_order=(1, 0, 0, 4), trend="c"))
_FIELDS = ("params_", "x_", "x0_", "fx_", "n_iter_", "retcode_", "llf_", "aic_", "bic_")


@pytest.mark.parametrize("kind", _INPUT_KINDS)
@pytest.mark.parametrize("k", range(len(_ORDERS)))
@pytest.mark.parametrize("with_exog", [False, True])
def test_save_load_round_trip_over_every_input_kind(tmp_path, kind, k, with_exog):
    # old: test_arima_exog.py test_save_load_round_trip_over_every_input_kind_the_verify_lanes_pass
    if with_exog and kind == "one series":
        pytest.skip("one series takes no batch of regressors (the old test's own exclusion)")
    rng = np.random.default_rng(7)
    b, n, h = 4, 128, 6
    base = np.ascontiguousarray(rng.standard_normal((n, b)).astype(np.float32).T)
    exog = np.ascontiguousarray(rng.standard_normal((b, n, 2)).astype(np.float32))
    fut = np.ascontiguousarray(rng.standard_normal((b, h, 2)).astype(np.float32))
    y = {"float32 C ndarray": lambda: base, "float64 ndarray": lambda: base.astype(np.float64),
         "float32 F ndarray": lambda: np.asfortranarray(base), "mojolearn Array": lambda: ml.Array.from_buffer(base),
         "nested list": lambda: base.tolist(), "one series": lambda: np.ascontiguousarray(base[0])}[kind]()
    m = ml.ARIMA(**_ORDERS[k]).fit(y, exog if with_exog else None)
    path = tmp_path / "m.npz"
    m.save(path)
    back = ml.ARIMA.load(path)
    for name in _FIELDS:
        assert np.asarray(getattr(back, name)).tobytes() == np.asarray(getattr(m, name)).tobytes(), name
    future = fut if with_exog else None
    assert np.asarray(back.forecast(h, exog=future)).tobytes() == np.asarray(m.forecast(h, exog=future)).tobytes()
    # a loaded model saves again, to the same bytes
    again = tmp_path / "again.npz"
    back.save(again)
    assert again.read_bytes() == path.read_bytes(), "re-save differs"


# ------------------------------------------------------------------ test_arima_parameter_lifetime.py

# (order, seasonal order, intercept width k: trend None is 1 when d + D == 0, regressors)
_LIFETIME = {"ar": ((1, 0, 0), (0, 0, 0, 0), 1, 0), "ma": ((0, 1, 1), (0, 0, 0, 0), 0, 0),
             "seasonal_exog": ((1, 0, 0), (1, 0, 0, 4), 1, 1)}


@pytest.mark.parametrize("case", sorted(_LIFETIME))
def test_public_parameter_bits_and_owner_lifetime(case):
    # old: test_arima_parameter_lifetime.py test_public_parameter_bits_and_owner_lifetime
    order, seasonal, intercept, regressors = _LIFETIME[case]
    y = np.random.default_rng(123).normal(size=(4, 64)).astype(np.float32)
    exog = np.random.default_rng(17).normal(size=(4, 64, 1)).astype(np.float32) if regressors else None
    model = ml.ARIMA(order=order, seasonal_order=seasonal, maxiter=3).fit(y, exog=exog)
    params = np.asarray(model.params_).copy()
    offset = 0
    expected = {}
    for name, width, flat in [("mu_", intercept, True), ("beta_", regressors, False), ("ar_", order[0], False),
                              ("ma_", order[2], False), ("sar_", seasonal[0], False), ("sma_", seasonal[2], False),
                              ("sigma2_", 1, True)]:
        if name in ("mu_", "beta_") and width == 0:
            with pytest.raises(AttributeError):
                getattr(model, name)
            continue
        value = params[:, offset:offset + width].copy()
        expected[name] = value.reshape(-1) if flat else value
        offset += width
    assert offset == params.shape[1]
    published = {}
    for _ in range(16):
        for name, want in expected.items():
            actual = np.asarray(getattr(model, name))
            assert actual.shape == want.shape, (name, actual.shape, want.shape)
            assert actual.dtype == np.float32
            assert actual.view(np.uint32).tobytes() == want.view(np.uint32).tobytes(), name
            assert not np.shares_memory(actual, np.asarray(model.params_))
            published[name] = actual
    del model
    gc.collect()
    for name, actual in published.items():
        assert actual.view(np.uint32).tobytes() == expected[name].view(np.uint32).tobytes(), name


# ------------------------------------------------------------------ test_arima_surface.py

_MASK = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15
_MIX_A = 0xBF58476D1CE4E5B9
_MIX_B = 0x94D049BB133111EB
SALT = 7
N_OBS = 512
BATCH = 6
PLANTED = (
    dict(name="ar1", order=(1, 0, 0), first=100, phi=0.7, theta=None, mult_phi=4.75, mult_theta=None),
    dict(name="ma1", order=(0, 0, 1), first=200, phi=None, theta=0.5, mult_phi=None, mult_theta=5.23),
    dict(name="arma11", order=(1, 0, 1), first=300, phi=0.6, theta=0.3, mult_phi=7.07, mult_theta=5.93),
)


def _splitmix(a, b, salt):
    z = (((a + 1) * _GOLDEN) + ((b + 1) * _MIX_A) + ((salt + 1) * _MIX_B)) & _MASK
    z = ((z ^ (z >> 30)) * _MIX_A) & _MASK
    z = ((z ^ (z >> 27)) * _MIX_B) & _MASK
    return z ^ (z >> 31)


def _innovation(series, t, salt):
    s = 0.0
    for j in range(4):
        s += float(_splitmix(series, t * 4 + j, salt) >> 11) * (1.0 / 9007199254740992.0)
    return (s - 2.0) * 1.7320508075688772


def _series(case, sid, n):
    """The planted series (float64 recursion, one cast at the end), as src/arima/checks/fixtures.mojo builds it."""
    out, x, prev = [], 0.0, 0.0
    phi, theta = case["phi"], case["theta"]
    for t in range(n):
        e = _innovation(sid, t, SALT)
        if phi is not None and theta is not None:
            x = phi * x + e + theta * prev
            prev = e
            out.append(x)
        elif phi is not None:
            x = phi * x + e
            out.append(x)
        else:
            out.append(e + theta * prev)
            prev = e
    return out


def _planted(case, n=N_OBS):
    return np.ascontiguousarray(np.array([_series(case, case["first"] + b, n) for b in range(BATCH)]),
                                dtype=np.float32)


@pytest.mark.parametrize("args,kw,exc,needle", [
    ((1, 0, 0), dict(trend="t"), NotImplementedError, "trend"),
    ((1, 0, 0), dict(trend="ct"), NotImplementedError, "trend"),
    ((1, 0, 0), dict(trend=[1, 1, 0, 1]), NotImplementedError, "trend"),
    ((1, 0, 0), dict(method="mle"), ValueError, "unknown method"),
    ((1, 0, 0), dict(verbose=True), NotImplementedError, "verbose"),
    ((1, 0, 0), dict(output_type="cudf"), NotImplementedError, "output_type"),
    ((1, 0), dict(), ValueError, "3 entries"),
    ((-1, 0, 0), dict(), ValueError, "non-negative"),
    ((1, 0, 0), dict(seasonal_order=(0, 0, 0)), ValueError, "4 entries"),
    ((1, 0, 0), dict(level=0.95), TypeError, "level"),
    ((1, 0, 0), dict(simple_differencing=False), TypeError, "simple_differencing"),
    ((1, 0, 0), dict(start_params=[0.1, 1.0]), TypeError, "start_params"),
])
def test_surface_construction_refusals(args, kw, exc, needle):
    # old: test_arima_surface.py arm_refusals, the Python half (a refusal at construction, or at the first fit when
    # the parameter is admitted there)
    y = _planted(PLANTED[0], 64)
    _refused(exc, needle, lambda: ml.ARIMA(args, **kw).fit(y))


def test_surface_fit_and_after_fit_refusals():
    # old: test_arima_surface.py arm_refusals, the core half and the refusals after a fit
    y = _planted(PLANTED[0], 64)
    _refused(ValueError, None, ml.ARIMA(order=(1, 0, 0)).fit, np.zeros((2, 3, 4), np.float32))
    _refused(ValueError, "call fit()", ml.ARIMA(order=(1, 0, 0)).predict, 0, 4)
    _refused(ValueError, "call fit()", ml.ARIMA(order=(1, 0, 0)).forecast, 4)
    _refused(ValueError, "dimensions mismatch", ml.ARIMA(order=(1, 0, 0)).fit, y,
             np.ones((BATCH, y.shape[1] + 1, 1), np.float32))
    bad = np.ones((BATCH, y.shape[1], 1), np.float32)
    bad[0, 3, 0] = np.nan
    _refused(Exception, "non-finite value at series 0, row 3, regressor 0", ml.ARIMA(order=(1, 0, 0)).fit, y, bad)
    _refused(Exception, "css", lambda: ml.ARIMA(order=(1, 0, 0), method="css").fit(y))
    _refused(Exception, "css-ml", lambda: ml.ARIMA(order=(1, 0, 0), method="css-ml").fit(y))
    _refused(Exception, "p, q, P, Q <= 8", ml.ARIMA(order=(9, 0, 0)).fit, y)
    _refused(Exception, "d + D <= 2", ml.ARIMA(order=(1, 3, 0)).fit, y)
    _refused(Exception, "at least one of p, q, P, Q", ml.ARIMA(order=(0, 0, 0), trend="n").fit, y)
    _refused(Exception, "invalid period for seasonal",
             ml.ARIMA(order=(0, 0, 0), seasonal_order=(1, 0, 0, 1), trend="n").fit, y)
    # rd = 0 + 8 + 1 = 9 with r = 1: the rd bound, not the r bound
    _refused(Exception, "block-per-series", ml.ARIMA(order=(0, 0, 0), seasonal_order=(0, 1, 0, 8), trend="c").fit, y)
    # r = 6, rd = 6: the r bound
    _refused(Exception, "Lyapunov", ml.ARIMA(order=(6, 0, 0), trend="n").fit, y)
    nan_y = y.copy()
    nan_y[1, 7] = np.float32("nan")
    _refused(Exception, "non-finite value at index", ml.ARIMA(order=(1, 0, 0)).fit, nan_y)
    _refused(Exception, "n_obs must be at least 2", ml.ARIMA(order=(1, 0, 0)).fit, y[:, :1])
    m = ml.ARIMA(order=(1, 0, 0), trend="n").fit(y)
    _refused(ValueError, "start < end", m.predict, 5, 5)
    _refused(ValueError, "steps must be >= 1", m.forecast, 0)
    _refused(AttributeError, "no intercept", lambda: m.mu_)


@pytest.mark.parametrize("case", PLANTED, ids=[c["name"] for c in PLANTED])
def test_surface_recovery_and_criteria(case):
    # old: test_arima_surface.py arm_recovery and arm_criteria
    y = _planted(case)
    m = ml.ARIMA(order=case["order"], trend="n").fit(y)
    p, d, q = case["order"]
    params = np.asarray(m.params_)
    assert params.shape == (BATCH, p + q + 1), params.shape
    assert np.asarray(m.retcode_).shape == (BATCH,) and np.asarray(m.llf_).shape == (BATCH,)
    for key, mult_key, block in (("phi", "mult_phi", "ar_"), ("theta", "mult_theta", "ma_")):
        truth = case[key]
        if truth is None:
            continue
        got = [float(v) for v in np.asarray(getattr(m, block), dtype=np.float64)[:, 0]]
        bound = case[mult_key] * math.sqrt((1.0 - truth * truth) / float(N_OBS))
        worst = max(abs(g - truth) for g in got)
        assert worst <= bound, (case["name"], key, worst, bound)
        assert len(set(round(g, 7) for g in got)) == BATCH, "a coefficient was broadcast across the series"
    assert int(np.count_nonzero(np.asarray(m.retcode_))) == 0, (m.retcode_, m.n_iter_)
    llf = [float(v) for v in np.asarray(m.llf_, dtype=np.float64)]
    fx = [float(v) for v in np.asarray(m.fx_, dtype=np.float64)]
    for f, l in zip(fx, llf):
        assert abs(-f * (N_OBS - 1) - l) / max(abs(l), 1.0) < 1e-5, "llf_ is not the fit's own point"
    # criteria: N the parameter count (params_ width), T the observations after differencing (d = D = 0 here)
    n_par = params.shape[1]
    t_obs = N_OBS - d
    aic = [float(v) for v in np.asarray(m.aic_, dtype=np.float64)]
    bic = [float(v) for v in np.asarray(m.bic_, dtype=np.float64)]
    for l, a, bb in zip(llf, aic, bic):
        assert abs(a - (2.0 * n_par - 2.0 * l)) <= 1e-9
        assert abs(bb - (math.log(t_obs) * n_par - 2.0 * l)) <= 1e-9
        assert bb - a > 0.0


def test_surface_predict_and_forecast():
    # old: test_arima_surface.py arm_predict and arm_forecast
    y = _planted(PLANTED[0])
    m = ml.ARIMA(order=(1, 0, 0), trend="n").fit(y)
    full = np.asarray(m.predict(0, N_OBS))
    assert full.shape == (BATCH, N_OBS), full.shape
    assert np.asarray(m.predict()).shape == full.shape, "end=None is n_obs"
    win = np.asarray(m.predict(3, 9))
    assert win.shape == (BATCH, 6), "end is excluded"
    assert np.isfinite(full).all()
    _bits_equal(win, full[:, 3:9], "a windowed predict is the slice of the full one")
    w = np.ascontiguousarray(np.cumsum(y, axis=1), dtype=np.float32)  # input construction (the integrated series)
    md = ml.ARIMA(order=(1, 1, 1), trend="c").fit(w)
    pd_ = np.asarray(md.predict(0, N_OBS))
    assert pd_.shape == (BATCH, N_OBS)
    assert np.isnan(pd_[:, 0]).all() and np.isfinite(pd_[:, 1:]).all()
    if IDENTICAL:
        assert (np.ascontiguousarray(pd_[:, 0]).view(np.uint32) == np.uint32(0x7FC00000)).all(), "not the canonical NaN"
    assert np.asarray(md.params_).shape == (BATCH, 4)
    assert np.asarray(md.mu_).shape == (BATCH,)
    # the AR(1) forecast is phi^h times the last observation (no intercept, no differencing)
    h = 6
    fc = np.asarray(m.forecast(h))
    assert fc.shape == (BATCH, h) and np.isfinite(fc).all()
    phi = [float(v) for v in np.asarray(m.ar_, dtype=np.float64)[:, 0]]
    last = [float(v) for v in y[:, -1]]
    for s in range(BATCH):
        acc = last[s]
        for i in range(h):
            acc = phi[s] * acc
            got = float(fc[s, i])
            assert abs(got - acc) / max(abs(acc), 1e-3) < 2e-3, (s, i, got, acc)
        assert abs(float(fc[s, -1])) <= abs(float(fc[s, 0])) + 1e-6, "a stationary AR(1) forecast decays"
    _bits_equal(fc, m.predict(N_OBS, N_OBS + h), "forecast(h) is predict(n_obs, n_obs + h)")
    fd = np.asarray(md.forecast(4))
    assert fd.shape == (BATCH, 4) and np.isfinite(fd).all()
    for s in range(BATCH):
        assert abs(float(fd[s, 0])) > 0.25 * abs(float(w[s, -1])), "the differenced forecast lost the level"


def test_surface_batch_composition():
    # old: test_arima_surface.py arm_batch
    case = PLANTED[0]
    y6 = _planted(case)
    m6 = ml.ARIMA(order=case["order"], trend="n").fit(y6)
    pick = [0, 2, 4]
    m3 = ml.ARIMA(order=case["order"], trend="n").fit(np.ascontiguousarray(y6[pick]))
    _bits_equal(m3.params_, np.asarray(m6.params_)[pick], "three of six")
    assert np.array_equal(np.asarray(m3.n_iter_), np.asarray(m6.n_iter_)[pick])
    assert np.array_equal(np.asarray(m3.retcode_), np.asarray(m6.retcode_)[pick])
    m1 = ml.ARIMA(order=case["order"], trend="n").fit(np.ascontiguousarray(y6[2:3]))
    assert np.asarray(m1.params_).shape == (1, 2), "a batch of one is still 2-D"
    _bits_equal(m1.params_, np.asarray(m6.params_)[2:3], "one alone")
    _bits_equal(m1.forecast(5), np.asarray(m6.forecast(5))[2:3], "the forecast")
    _bits_equal(m1.predict(0, 8), np.asarray(m6.predict(0, 8))[2:3], "the in-sample prediction")
    m1d = ml.ARIMA(order=case["order"], trend="n").fit(np.ascontiguousarray(y6[2]))
    _bits_equal(m1d.params_, m1.params_, "a 1-D y is the (1, n_obs) fit")
