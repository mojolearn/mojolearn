# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SEQUENCE LANE'S IDENTITY LANES.
#
# Owned by the `sequence` expansion lane. tools/identity_break.py executes this
# file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`), so a lane here is written exactly like a lane there:
#
#     @lane("sequence-example")
#     def _(ml, X, yc, yr, Xh=None):
#         m = ml.Example().fit(X)
#         return _fit(dict(out=_h(m.transform(X[:256]))), m, lambda e: (e.transform(Xh[:256]),))
#
#     _batch_decl(_rows_calls("transform", sl=slice(0, 256)), "sequence-example")
#
# Rules the loader enforces: spell every lane name literally; add only your
# own lanes (to LANES and the per-lane registries); rebind no existing name;
# prefix your own helpers with `_sequence_`. No imports are needed: np, _h,
# _fit, _rows_calls and the rest are this module's.


def _sequence_seq(X, rows=384, t=4, d=8):
    """`rows` fixture rows cut into rows // t sequences of t steps of the first
    d columns, with the target of each sequence's LAST row."""
    n = rows // t
    return np.ascontiguousarray(X[:rows, :d], dtype=np.float32).reshape(n, t, d)


def _sequence_targets(yc, yr, rows=384, t=4):
    return (np.ascontiguousarray(yc[t - 1:rows:t]), np.ascontiguousarray(yr[t - 1:rows:t], dtype=np.float32))


@lane("sequence-lstm")
def _(ml, X, yc, yr, Xh=None):
    """A two-layer LSTM regressor (Adam) and a one-layer LSTM classifier
    (SGD with Nesterov momentum): 96 sequences of 4 steps of 8 columns,
    batches of 32 shuffled, two epochs. Train column: both loss curves,
    both trained parameter vectors, the predictions and probabilities."""
    Xs = _sequence_seq(X)
    ycs, yrs = _sequence_targets(yc, yr)
    r = ml.LSTMRegressor(hidden_size=12, num_layers=2, learning_rate=1e-2, batch_size=32,
                         max_epochs=2, random_state=3).fit(Xs, yrs)
    c = ml.LSTMClassifier(hidden_size=10, optimizer="sgd", learning_rate=5e-2, batch_size=32,
                          max_epochs=2, random_state=4,
                          optimizer_options=dict(momentum=0.9, nesterov=True)).fit(Xs, ycs)
    Xhs = _sequence_seq(Xh)
    return _fit(dict(r_loss=_h(r.loss_curve_), r_params=_h(r.params_), r_pred=_h(r.predict(Xs)),
                     r_seq=_h(r.hidden_sequence(Xs[:16])),
                     c_loss=_h(c.loss_curve_), c_params=_h(c.params_), c_proba=_h(c.predict_proba(Xs)),
                     c_score=_h(np.float64(c.score(Xs, ycs)))),
                r, lambda e: (e.predict(Xhs),))


@lane("sequence-gru")
def _(ml, X, yc, yr, Xh=None):
    """A two-layer GRU regressor (RMSprop, centered, momentum) and a
    one-layer GRU classifier (Adagrad), the LSTM lane's data and batches."""
    Xs = _sequence_seq(X)
    ycs, yrs = _sequence_targets(yc, yr)
    r = ml.GRURegressor(hidden_size=12, num_layers=2, optimizer="rmsprop", learning_rate=1e-2,
                        batch_size=32, max_epochs=2, random_state=5,
                        optimizer_options=dict(momentum=0.5, centered=True)).fit(Xs, yrs)
    c = ml.GRUClassifier(hidden_size=10, optimizer="adagrad", learning_rate=5e-2, batch_size=32,
                         max_epochs=2, random_state=6).fit(Xs, ycs)
    Xhs = _sequence_seq(Xh)
    return _fit(dict(r_loss=_h(r.loss_curve_), r_params=_h(r.params_), r_pred=_h(r.predict(Xs)),
                     r_seq=_h(r.hidden_sequence(Xs[:16])),
                     c_loss=_h(c.loss_curve_), c_params=_h(c.params_), c_proba=_h(c.predict_proba(Xs)),
                     c_score=_h(np.float64(c.score(Xs, ycs)))),
                r, lambda e: (e.predict(Xhs),))


def _sequence_opt_run(ml, cls, X, steps=6, schedule=None, **kw):
    """Two float32 tensors cut from the fixture, `steps` updates with
    gradients cut from further fixture rows; the params and the state after.
    With `schedule` (lane w3i11-endpoints, 2026-11-25): the optimizer's
    `lr_schedule` is set to it before the first step and read back, and
    deleted (read back as None) before the last two steps."""
    p1 = np.ascontiguousarray(X[:32, :8], dtype=np.float32).copy()
    p2 = np.ascontiguousarray(X[32:40, 0], dtype=np.float32).copy()
    opt = cls([p1, p2], **kw)
    if schedule is not None:
        opt.lr_schedule = schedule
        if opt.lr_schedule is None:
            raise AssertionError(type(opt).__name__ + ".lr_schedule reads None after it was set")
    for k in range(steps):
        if schedule is not None and k == steps - 2:
            del opt.lr_schedule
            if opt.lr_schedule is not None:
                raise AssertionError(type(opt).__name__ + ".lr_schedule is not None after del")
        base = 40 + 48 * k
        g1 = np.ascontiguousarray(X[base:base + 32, 8:16], dtype=np.float32) * np.float32(0.5)
        g2 = np.ascontiguousarray(X[base + 32:base + 40, 1], dtype=np.float32)
        opt.step([g1, g2])
    if isinstance(opt.state, list) and opt.state and isinstance(opt.state[0], dict):
        return dict(params=_h(p1, p2), opt=opt)
    return dict(params=_h(p1, p2), state=_h(*opt.state))


@lane("sequence-rmsprop")
def _(ml, X, yc, yr, Xh=None):
    """RMSprop at torch's defaults and centered with momentum and weight decay."""
    a = _sequence_opt_run(ml, ml.RMSprop, X, lr=1e-2)
    b = _sequence_opt_run(ml, ml.RMSprop, X, lr=3e-3, centered=True, momentum=0.7, weight_decay=1e-2)
    c = _sequence_opt_run(ml, ml.RMSprop, X, schedule=ml.StepLR(1e-2, step_size=2), lr=1e-2)
    return _fit(dict(plain=a["params"], plain_state=a["state"], centered=b["params"], centered_state=b["state"],
                     scheduled=c["params"]))


@lane("sequence-adagrad")
def _(ml, X, yc, yr, Xh=None):
    """Adagrad at torch's defaults and with lr decay, weight decay and an
    initial accumulator."""
    a = _sequence_opt_run(ml, ml.Adagrad, X, lr=1e-2)
    b = _sequence_opt_run(ml, ml.Adagrad, X, lr=5e-2, lr_decay=0.1, weight_decay=1e-2,
                          initial_accumulator_value=0.1)
    c = _sequence_opt_run(ml, ml.Adagrad, X, schedule=ml.StepLR(5e-2, step_size=2), lr=5e-2)
    return _fit(dict(plain=a["params"], plain_state=a["state"], decayed=b["params"], decayed_state=b["state"],
                     scheduled=c["params"]))


@lane("sequence-autoarima")
def _(ml, X, yc, yr, Xh=None):
    """Four series of 200 observations: two raw fixture columns and two
    running sums of them (so KPSS splits the batch between d = 0 and d = 1),
    the search over p, q in {0, 1} (the orders the CPU ARIMA carries) by
    aicc, the refit and a 12-step forecast."""
    raw = np.ascontiguousarray(X[:200, 3:5].T, dtype=np.float32)
    walk = np.cumsum(raw, axis=1, dtype=np.float32)
    y = np.ascontiguousarray(np.concatenate([raw, walk]), dtype=np.float32)
    m = ml.AutoARIMA(y).search(d=range(2), p=range(2), q=range(2))
    m.fit()
    return _fit(dict(d=_h(m.d_), order=_h(m.order_), ic=_h(m.ic_), forecast=_h(m.forecast(12))), est=[("forecast", 12, lambda h: (m.forecast(h),), -1)])


@lane("sequence-stl")
def _(ml, X, yc, yr, Xh=None):
    """Three series of 120 observations (a fixture column plus a period-12
    wave, a running sum, a column alone): the default STL, and a robust one
    with jumps of 2 and degree-0 seasonal smoothing, both batched."""
    t = np.arange(120, dtype=np.float32)
    wave = np.sin(t * np.float32(2 * np.pi / 12)).astype(np.float32) * np.float32(3.0)
    c = np.ascontiguousarray(X[:120, 5], dtype=np.float32)
    y = np.ascontiguousarray(np.stack([c + wave, np.cumsum(c, dtype=np.float32) + wave, c]), dtype=np.float32)
    a = ml.STL(y, period=12).fit()
    b = ml.STL(y, period=12, robust=True, seasonal_deg=0, seasonal_jump=2, trend_jump=2,
               low_pass_jump=2).fit()
    return _fit(dict(seasonal=_h(a.seasonal), trend=_h(a.trend), resid=_h(a.resid),
                     r_seasonal=_h(b.seasonal), r_trend=_h(b.trend), r_weights=_h(b.weights)), est=y)


@lane("sequence-var")
def _(ml, X, yc, yr, Xh=None):
    """A three-variable VAR(2) with a constant on 300 fixture rows (the
    columns turned into a stable autoregression by a running filter), and a
    VAR(1) without one; params, sigma_u, residuals and a 10-step forecast."""
    e = np.ascontiguousarray(X[:300, 6:9], dtype=np.float32)
    y = np.zeros_like(e)
    for t in range(1, 300):
        y[t] = (np.float32(0.5) * y[t - 1] + e[t]).astype(np.float32)
    a = ml.VAR(y).fit(maxlags=2)
    b = ml.VAR(y).fit(maxlags=1, trend="n")
    return _fit(dict(params=_h(a.params), sigma_u=_h(a.sigma_u), resid=_h(a.resid),
                     forecast=_h(a.forecast(y, 10)), n_params=_h(b.params), n_forecast=_h(b.forecast(y, 10))), est=[("VAR", 10, lambda h: (a.forecast(y, h), b.forecast(y, h)), 0)])


@lane("sequence-mlp")
def _(ml, X, yc, yr, Xh=None):
    """sklearn-shaped MLPs on 384 rows of the first 10 columns: a regressor
    (two tanh layers, Adam, L2) and a three-class classifier (relu, SGD with
    Nesterov momentum and the adaptive rate), shuffled batches of 64,
    six epochs each, plus a binary logistic-output classifier."""
    Xm = np.ascontiguousarray(X[:384, :10], dtype=np.float32)
    y3 = (np.asarray(yc[:384]) + (Xm[:, 5] > 0).astype(np.int64)).astype(np.int64)
    r = ml.MLPRegressor(hidden_layer_sizes=(12, 8), activation="tanh", alpha=1e-3, batch_size=64,
                        max_iter=6, random_state=0, learning_rate_init=1e-2).fit(Xm, yr[:384])
    c = ml.MLPClassifier(hidden_layer_sizes=(10,), solver="sgd", learning_rate="adaptive", batch_size=64,
                         max_iter=6, random_state=1, learning_rate_init=5e-2).fit(Xm, y3)
    b = ml.MLPClassifier(hidden_layer_sizes=(6,), activation="logistic", batch_size=64, max_iter=6,
                         random_state=2).fit(Xm, yc[:384])
    Xhm = np.ascontiguousarray(Xh[:256, :10], dtype=np.float32)
    return _fit(dict(r_curve=_h(np.asarray(r.loss_curve_)), r_coefs=_h(*r.coefs_, *r.intercepts_),
                     r_pred=_h(r.predict(Xm)), c_curve=_h(np.asarray(c.loss_curve_)),
                     c_coefs=_h(*c.coefs_, *c.intercepts_), c_proba=_h(c.predict_proba(Xm)),
                     b_proba=_h(b.predict_proba(Xm)),
                     # score: predict, then the (weighted) accuracy, in one call
                     c_score=_h(np.float64(c.score(Xm, y3))),
                     b_score=_h(np.float64(b.score(Xm, yc[:384], np.abs(Xm[:, 0]) + np.float32(0.5))))),
                r, lambda e: (e.predict(Xhm),))


@lane("sequence-rnn")
def _(ml, X, yc, yr, Xh=None):
    """A two-layer tanh RNN regressor (Adam) and a one-layer relu RNN
    classifier (AdamW), the LSTM lane's data and batches."""
    Xs = _sequence_seq(X)
    ycs, yrs = _sequence_targets(yc, yr)
    r = ml.RNNRegressor(hidden_size=12, num_layers=2, learning_rate=1e-2, batch_size=32, max_epochs=2,
                        random_state=7).fit(Xs, yrs)
    c = ml.RNNClassifier(hidden_size=10, nonlinearity="relu", optimizer="adamw", learning_rate=1e-2,
                         batch_size=32, max_epochs=2, random_state=8).fit(Xs, ycs)
    Xhs = _sequence_seq(Xh)
    return _fit(dict(r_loss=_h(r.loss_curve_), r_params=_h(r.params_), r_pred=_h(r.predict(Xs)),
                     r_seq=_h(r.hidden_sequence(Xs[:16])),
                     c_loss=_h(c.loss_curve_), c_params=_h(c.params_), c_proba=_h(c.predict_proba(Xs)),
                     c_score=_h(np.float64(c.score(Xs, ycs)))),
                r, lambda e: (e.predict(Xhs),))


@lane("sequence-lion")
def _(ml, X, yc, yr, Xh=None):
    """Lion at the paper's defaults and with weight decay and other betas,
    and an LSTM regressor trained by it."""
    a = _sequence_opt_run(ml, ml.Lion, X, lr=1e-3)
    b = _sequence_opt_run(ml, ml.Lion, X, lr=3e-3, betas=(0.95, 0.98), weight_decay=0.1)
    c = _sequence_opt_run(ml, ml.Lion, X, schedule=ml.StepLR(1e-3, step_size=2), lr=1e-3)
    Xs = _sequence_seq(X)
    ycs, yrs = _sequence_targets(yc, yr)
    r = ml.LSTMRegressor(hidden_size=8, optimizer="lion", learning_rate=1e-3, batch_size=32, max_epochs=1,
                         random_state=9).fit(Xs, yrs)
    return _fit(dict(plain=a["params"], plain_state=a["state"], wd=b["params"], wd_state=b["state"],
                     lstm=_h(r.params_, r.loss_curve_), scheduled=c["params"]))


@lane("sequence-adafactor")
def _(ml, X, yc, yr, Xh=None):
    """Adafactor at torch's defaults and with weight decay, d and beta2_decay
    moved: the factored arm (a 32 x 8 matrix) and the vector arm."""
    a = _sequence_opt_run(ml, ml.Adafactor, X)
    b = _sequence_opt_run(ml, ml.Adafactor, X, lr=3e-2, beta2_decay=-0.6, d=2.0, weight_decay=0.1)
    c = _sequence_opt_run(ml, ml.Adafactor, X, schedule=ml.StepLR(1e-2, step_size=2))
    return _fit(dict(plain=a["params"], plain_state=_h(*[v for s in a["opt"].state for v in s.values()]),
                     moved=b["params"], moved_state=_h(*[v for s in b["opt"].state for v in s.values()]),
                     scheduled=c["params"]))


@lane("sequence-adafactor-maximize")
def _(ml, X, yc, yr, Xh=None):
    """An exactly representable ascent update with nonzero decoupled decay."""
    vector = np.array([1, -1, 1, -1], dtype=np.float32)
    matrix = vector.reshape(2, 2).copy()
    grad = np.array([1, 1, -1, -1], dtype=np.float32)
    opt = ml.Adafactor([vector, matrix], maximize=True, lr=0.25, weight_decay=0.5)
    opt.step([grad, grad.reshape(2, 2)])
    # RMS(parameter) and RMS(update) are 1. Decay scales by 7/8,
    # then the signed step adds a quarter of the gradient.
    expected = np.array([1.125, -0.625, 0.625, -1.125], dtype=np.float32)
    parts = dict(vector=_h(vector), matrix=_h(matrix))
    mismatch = _oracle_mismatch(
        ("vector ascent", vector, "expected vector", expected),
        ("matrix ascent", matrix, "expected matrix", expected.reshape(2, 2)),
    )
    if mismatch:
        raise NumericalMismatch(mismatch, parts)
    return _fit(parts)


@lane("sequence-lamb")
def _(ml, X, yc, yr, Xh=None):
    """LAMB at timm's defaults (global clip 1.0, weight decay 0.01) and with
    trust_clip, always_adapt, no decay and no clip."""
    a = _sequence_opt_run(ml, ml.LAMB, X, lr=1e-2)
    b = _sequence_opt_run(ml, ml.LAMB, X, lr=1e-2, weight_decay=0.0, always_adapt=True, trust_clip=True,
                          max_grad_norm=None)
    c = _sequence_opt_run(ml, ml.LAMB, X, schedule=ml.StepLR(1e-2, step_size=2), lr=1e-2)
    return _fit(dict(plain=a["params"], plain_state=a["state"], adapt=b["params"], adapt_state=b["state"],
                     scheduled=c["params"]))


@lane("sequence-adamax")
def _(ml, X, yc, yr, Xh=None):
    """Adamax at torch's defaults and with other betas and weight decay, and
    a GRU regressor trained by it."""
    a = _sequence_opt_run(ml, ml.Adamax, X)
    b = _sequence_opt_run(ml, ml.Adamax, X, lr=1e-2, betas=(0.8, 0.99), weight_decay=0.05)
    c = _sequence_opt_run(ml, ml.Adamax, X, schedule=ml.StepLR(2e-3, step_size=2))
    Xs = _sequence_seq(X)
    ycs, yrs = _sequence_targets(yc, yr)
    r = ml.GRURegressor(hidden_size=8, optimizer="adamax", learning_rate=2e-3, batch_size=32, max_epochs=1,
                        random_state=10).fit(Xs, yrs)
    return _fit(dict(plain=a["params"], plain_state=a["state"], moved=b["params"], moved_state=b["state"],
                     gru=_h(r.params_, r.loss_curve_), scheduled=c["params"]))


@lane("sequence-nadam")
def _(ml, X, yc, yr, Xh=None):
    """NAdam at torch's defaults and with decoupled decay and a faster
    momentum schedule, and an RNN classifier trained by it."""
    a = _sequence_opt_run(ml, ml.NAdam, X)
    b = _sequence_opt_run(ml, ml.NAdam, X, lr=1e-2, weight_decay=0.05, decoupled_weight_decay=True,
                          momentum_decay=0.01)
    Xs = _sequence_seq(X)
    ycs, _ = _sequence_targets(yc, yr)
    c = ml.RNNClassifier(hidden_size=8, optimizer="nadam", learning_rate=2e-3, batch_size=32, max_epochs=1,
                         random_state=11).fit(Xs, ycs)
    return _fit(dict(plain=a["params"], plain_state=a["state"], moved=b["params"], moved_state=b["state"],
                     rnn=_h(c.params_, c.loss_curve_)))


@lane("sequence-lr-schedulers")
def _(ml, X, yc, yr, Xh=None):
    """StepLR, ExponentialLR and OneCycleLR (cosine two-phase, linear
    three-phase) over 40 steps as float32 bits, and an LSTM regressor and a
    NAdam run driven by schedules."""
    sched = [ml.StepLR(0.1, step_size=7, gamma=0.5), ml.ExponentialLR(0.05, gamma=0.9),
             ml.OneCycleLR(0.2, total_steps=40), ml.OneCycleLR(0.2, total_steps=40, anneal_strategy="linear",
                                                               three_phase=True, pct_start=0.25)]
    bits = np.asarray([[s.bits_at(t) for t in range(1, 41)] for s in sched], dtype=np.uint32)
    Xs = _sequence_seq(X)
    ycs, yrs = _sequence_targets(yc, yr)
    r = ml.LSTMRegressor(hidden_size=8, batch_size=32, max_epochs=2, random_state=12,
                         lr_schedule=ml.OneCycleLR(0.02, total_steps=6)).fit(Xs, yrs)
    p1 = np.ascontiguousarray(X[:16, :4], dtype=np.float32).copy()
    opt = ml.NAdam([p1])
    opt.lr_schedule = ml.StepLR(1e-2, step_size=2)
    for k in range(5):
        opt.step([np.ascontiguousarray(X[16 + 16 * k:32 + 16 * k, 4:8], dtype=np.float32)])
    return _fit(dict(bits=_h(bits), lstm=_h(r.params_, r.loss_curve_), nadam=_h(p1)), est=(sched, r))


@lane("sequence-layernorm")
def _(ml, X, yc, yr, Xh=None):
    """LayerNorm over the 16 columns of 512 rows with a fixture-derived
    weight and bias, forward and backward (dy from further rows), and the
    functional form without affine over a (2, 8) normalized shape."""
    x = np.ascontiguousarray(X[:512], dtype=np.float32)
    ln = ml.LayerNorm(x.shape[1])
    ln.weight[:] = np.float32(1.0) + np.float32(0.125) * np.ascontiguousarray(X[512, :x.shape[1]], dtype=np.float32)
    ln.bias[:] = np.ascontiguousarray(X[513, :x.shape[1]], dtype=np.float32)
    y = ln(x)
    dx = ln.backward(np.ascontiguousarray(X[1024:1536], dtype=np.float32))
    x3 = np.ascontiguousarray(X[:256, :16], dtype=np.float32).reshape(256, 2, 8)
    y3 = ml.layer_norm_forward(x3, (2, 8), eps=1e-3)
    Xh3 = np.ascontiguousarray(Xh[:256, :x.shape[1]], dtype=np.float32)
    return _fit(dict(y=_h(y), dx=_h(dx), dw=_h(ln.weight_grad), db=_h(ln.bias_grad), y3=_h(y3)),
                ln, lambda e: (e.forward(Xh3),))


@lane("sequence-theta")
def _(ml, X, yc, yr, Xh=None):
    """Four series of 96 observations: a positive seasonal series (period 12,
    multiplicative after the ACF test), the same minus its minimum (additive),
    a random walk and a fixture column. AutoTheta over the batch and a
    DynamicOptimizedTheta with a fixed alpha; 18-step forecasts."""
    t = np.arange(96, dtype=np.float32)
    wave = np.sin(t * np.float32(2 * np.pi / 12)).astype(np.float32)
    c = np.ascontiguousarray(X[:96, 7], dtype=np.float32)
    y = np.stack([np.float32(20.0) + np.float32(4.0) * wave + np.float32(0.3) * c + np.float32(0.05) * t,
                  np.float32(4.0) * wave + np.float32(0.3) * c,
                  np.cumsum(c, dtype=np.float32), c]).astype(np.float32)
    a = ml.AutoTheta(season_length=12).fit(y)
    fa = a.predict(18)["mean"]
    d = ml.DynamicOptimizedTheta(season_length=12, alpha=0.3).fit(y)
    fd = d.predict(18)["mean"]
    return _fit(dict(auto=_h(fa), auto_info=_h(a.info_), dotm=_h(fd), dotm_info=_h(d.info_)), est=[("Theta", 18, lambda h: (a.predict(h)["mean"], d.predict(h)["mean"]), -1)])


@lane("sequence-croston")
def _(ml, X, yc, yr, Xh=None):
    """Six intermittent series of 120 observations (fixture columns kept
    where they exceed a threshold, one all-zero, one with negative events):
    the classic, optimized and SBA forecasts."""
    c = np.ascontiguousarray(X[:120, :6].T, dtype=np.float32)
    y = np.where(c > np.float32(0.8), c + np.float32(1.0), np.float32(0.0)).astype(np.float32)
    y[4] = np.float32(0.0)
    y[5] = np.where(c[5] < np.float32(-1.0), c[5], y[5]).astype(np.float32)
    out, models = {}, []
    for k, cls in (("classic", ml.CrostonClassic), ("optimized", ml.CrostonOptimized), ("sba", ml.CrostonSBA)):
        model = cls().fit(y)
        out[k] = _h(model.predict(4)["mean"])
        models.append((k, 4, lambda h, model=model: (model.predict(h)["mean"],), -1))
    return _fit(out, est=models)


@lane("sequence-ets")
@floor(observations=(36, "36 observations is n >= 3m for season_length 12, the classical decomposition's "
                         "initial states (sequence/ets.mojo:358; below it the Fourier arm the ana30 part "
                         "already holds), and above the 2m = 24 initial window (sequence/ets.mojo:383); "
                         "cut from 80 on 2026-11-05, lane/slow-verification-lanes"))
def _(ml, X, yc, yr, Xh=None):
    """Four series of 48 observations (a trend plus a fixture column, a
    random walk, a positive level series, a fixture column): damped
    ETS(A,Ad,N), ETS(M,Ad,N) on the positive rows, undamped AAN and simple
    ANN; 12-step forecasts. Seasonal (period 12, a fixed wave added): AAA
    and damped MAM on 48 observations (decomposition initial states), ANA
    on the first 30 (the Fourier initial states), MNM with period 5 on the
    positive rows."""
    # 48 observations (was 80, 2026-11-05 lane/slow-verification-lanes): four periods of 12,
    # so AAA / MAM / MNM still take the decomposition initial states (n >= 3m) and ana30 the
    # Fourier ones (n < 3m)
    observations = 48
    t = np.arange(observations, dtype=np.float32)
    c = np.ascontiguousarray(X[:observations, 9], dtype=np.float32)
    y = np.stack([np.float32(5.0) + np.float32(0.3) * t + c, np.cumsum(c, dtype=np.float32),
                  np.float32(40.0) + c, c]).astype(np.float32)
    pos = np.ascontiguousarray(y[:1] + np.float32(10.0) - np.minimum(y[:1].min(), np.float32(0.0)))
    out = dict(damped=_h(ml.DampedETS().fit(y).predict(12)["mean"]),
               mult=_h(ml.DampedETS(error="M").fit(pos).predict(12)["mean"]),
               aan=_h(ml.ETS(model="AAN", damped=False).fit(y).predict(12)["mean"]),
               ann=_h(ml.ETS(model="ANN", damped=False).fit(y).predict(12)["mean"]))
    wave = (np.float32(3.0) * np.sin(np.float32(2.0 * np.pi / 12.0) * t)).astype(np.float32)
    ys = (y + wave).astype(np.float32)
    ps = (np.float32(20.0) + np.abs(y) + wave).astype(np.float32)
    p5 = (np.float32(20.0) + np.abs(y) + np.float32(2.0) * np.cos(np.float32(2.0 * np.pi / 5.0) * t)).astype(np.float32)
    aaa = ml.ETS(season_length=12, model="AAA", damped=False).fit(ys)
    out.update(aaa=_h(aaa.predict(12)["mean"], aaa.info_, aaa.seasonal_states_),
               mamd=_h(ml.ETS(season_length=12, model="MAM", damped=True).fit(ps).predict(12)["mean"]),
               ana30=_h(ml.ETS(season_length=12, model="ANA", damped=False).fit(
                   np.ascontiguousarray(ys[:, :30])).predict(12)["mean"]),
               mnm5=_h(ml.ETS(season_length=5, model="MNM", damped=False).fit(p5).predict(12)["mean"]))
    return _fit(out, est=[("ETS AAA", 12, lambda h: (aaa.predict(h)["mean"],), -1)])


@lane("sequence-garch")
def _(ml, X, yc, yr, Xh=None):
    """Three return-like series of 300 observations built from fixture
    columns by a GARCH(1,1) filter: GARCH(1,1) with a constant mean,
    GJR-GARCH(1,1,1) with a zero mean; parameters, log-likelihoods,
    conditional volatility and 5-step variance forecasts."""
    z = np.ascontiguousarray(X[:300, 10:13].T, dtype=np.float32)
    # bounded shocks, |u| < 1.4, so the filter is stationary on every fixture
    zz = (np.float32(1.4) * z / (np.float32(1.0) + np.abs(z))).astype(np.float32)
    r = np.zeros_like(zz)
    s2 = np.full(3, np.float32(1.0), dtype=np.float32)
    for t in range(300):
        r[:, t] = (np.sqrt(s2) * zz[:, t]).astype(np.float32)
        s2 = (np.float32(0.1) + np.float32(0.1) * r[:, t] * r[:, t] + np.float32(0.8) * s2).astype(np.float32)
    g = ml.GARCH().fit(r, horizon=5)
    j = ml.GARCH(p=1, o=1, q=1, mean="Zero").fit(r, horizon=5)
    return _fit(dict(params=_h(g.params_), ll=_h(g.loglikelihood_), vol=_h(g.conditional_volatility_),
                     fc=_h(g.forecast(5)), gjr=_h(j.params_, j.loglikelihood_, j.forecast(5))), est=[("GARCH", 5, lambda h: (g.forecast(h), j.forecast(h)), -1)])


@lane("sequence-prophet")
def _(ml, X, yc, yr, Xh=None):
    """Two daily series over 120 days with a trend break, a weekly cycle and
    one holiday column (the auto weekly seasonality and 25 changepoints),
    additive, and the same with multiplicative seasonality; 21-day
    forecasts with the holiday continued."""
    t = np.arange(120, dtype=np.float64) + 19000.0
    c = np.ascontiguousarray(X[:120, 13:15].T, dtype=np.float32)
    k = np.where(np.arange(120) < 60, np.float32(0.05), np.float32(-0.02)).astype(np.float32)
    trend = np.cumsum(k, dtype=np.float32) + np.float32(10.0)
    week = np.sin(np.arange(120, dtype=np.float32) * np.float32(2 * np.pi / 7)).astype(np.float32)
    hol = (np.arange(141) % 30 == 5).astype(np.float32)
    y = (trend + week + np.float32(3.0) * hol[:120] + np.float32(0.2) * c).astype(np.float32)
    tf = np.arange(120, 141, dtype=np.float64) + 19000.0
    a = ml.ProphetForecaster().fit(t, y, holidays=hol[:120, None])
    fa = a.predict(tf, holidays=hol[120:, None])
    m = ml.ProphetForecaster(seasonality_mode="multiplicative").fit(t, y, holidays=hol[:120, None])
    fm = m.predict(tf, holidays=hol[120:, None])
    return _fit(dict(a_params=_h(a.params_), a_fc=_h(fa), m_params=_h(m.params_), m_fc=_h(fm)), est=[("Prophet", 21, lambda h: (a.predict(tf[:h], holidays=hol[120:120+h, None]), m.predict(tf[:h], holidays=hol[120:120+h, None])), -1)])


@lane("sequence-moe")
def _(ml, X, yc, yr, Xh=None):
    """A Mixtral block (16 -> 24, 6 experts, top 2) over 256 tokens of the
    fixture rows, and a top-3 block without renormalisation whose router has
    two identical rows (every probability tie, exercising the lower-index
    rule)."""
    x = np.ascontiguousarray(X[:256, :16], dtype=np.float32)
    a = ml.MoEBlock(16, 24, num_experts=6, top_k=2, random_state=1)
    ya = a(x)
    b = ml.MoEBlock(16, 12, num_experts=5, top_k=3, norm_topk_prob=False, random_state=2)
    router = b.router.copy()
    router[3] = router[1]
    b.router = router
    yb = b(x)
    return _fit(dict(ya=_h(ya), la=_h(a.router_logits_), sa=_h(a.selected_experts_), wa=_h(a.routing_weights_),
                     yb=_h(yb), sb=_h(b.selected_experts_), wb=_h(b.routing_weights_)),
                a, lambda e: (e(np.ascontiguousarray(Xh[:256, :16], dtype=np.float32)),))

# Batch declarations describe the returned estimator's public inference axis.
# Training minibatches are a separate property and are not inferred from these.
_batch_decl(_rows_calls("predict", "hidden_sequence", prep=_sequence_seq),
            "sequence-lstm", "sequence-gru", "sequence-rnn", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_rows_calls("predict", sl=np.s_[:256, :10]), "sequence-mlp", revision="expansion-batch-2026-09-28-v1")
# The fitted LayerNorm uses every fixture column (odd has 17, base has 16).
_batch_decl(_rows_calls("forward", sl=slice(0, 256)), "sequence-layernorm", revision="layernorm-batch-width-2026-09-28-v2")
_batch_decl(_rows_calls("__call__", sl=np.s_[:256, :16]), "sequence-moe", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:parameter-coupled optimizer (Adafactor factors second moments across tensor rows and "
            "columns and scales updates by tensor RMS; splitting parameter rows changes the algorithm)",
            "sequence-adafactor", "sequence-adafactor-maximize", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:parameter-coupled optimizer (LAMB uses tensor norms for its trust ratio and global "
            "gradient clipping; a sliced parameter registry is a different optimization problem)",
            "sequence-lamb", revision="expansion-batch-2026-09-28-v1")


def _sequence_batch_forecasts(ml, entries, Xh):
    return [_BatchPrefix(label, horizon, call, axis) for label, horizon, call, axis in entries]


_batch_decl(_sequence_batch_forecasts, "sequence-autoarima", "sequence-var", "sequence-theta",
            "sequence-croston", "sequence-ets", "sequence-garch", "sequence-prophet", revision="expansion-batch-2026-09-28-v1")


def _sequence_batch_stl(ml, series, Xh):
    def fit_rows(rows, options):
        model = ml.STL(rows, period=12, **options).fit()
        return tuple(np.asarray(getattr(model, name)) for name in ("seasonal", "trend", "resid"))
    return [_BatchRows("STL " + label, series, lambda r, options=options: fit_rows(r, options))
            for label, options in (("default", {}), ("robust", dict(robust=True, seasonal_deg=0,
                                      seasonal_jump=2, trend_jump=2, low_pass_jump=2)))]


_batch_decl(_sequence_batch_stl, "sequence-stl", revision="expansion-batch-2026-09-28-v1")


def _sequence_batch_schedulers(ml, fitted, Xh):
    schedules, rnn = fitted
    steps = np.arange(1, 41, dtype=np.int64).reshape(-1, 1)
    return [_BatchRows("scheduler bits at fixed absolute step", steps,
                       lambda rows: (np.asarray([[s.bits_at(int(t)) for s in schedules]
                                                  for t in rows[:, 0]], dtype=np.uint32),)),
            _BatchRows("scheduled LSTM predict", _sequence_seq(Xh), lambda rows: (rnn.predict(rows),))]


_batch_decl(_sequence_batch_schedulers, "sequence-lr-schedulers", revision="expansion-batch-2026-09-28-v1")


def _sequence_batch_optimizer(name, options):
    """Only coordinate-local optimizers; Adafactor/LAMB are declared separately."""
    def spec(ml, e, Xh):
        cls = getattr(ml, name)
        params = np.ascontiguousarray(Xh[:64, :8])
        gradients = [np.ascontiguousarray(Xh[64 + 64*j:128 + 64*j, 8:16]) for j in range(2)]
        indices = np.arange(64, dtype=np.int64).reshape(-1, 1)
        def evaluate(rows, kwargs):
            ids = rows[:, 0]
            p = np.ascontiguousarray(params[ids]).copy()
            optimizer = cls([p], **kwargs)
            for g in gradients:
                optimizer.step([np.ascontiguousarray(g[ids])])
            return (p,) + tuple(np.asarray(s).reshape(len(ids), 8) for s in optimizer.state)
        return [_BatchRows(name + " " + label, indices, lambda r, kw=kw: evaluate(r, kw))
                for label, kw in options]
    return spec


_batch_decl(_sequence_batch_optimizer("RMSprop", (("default", {}), ("centered", dict(
    lr=3e-3, centered=True, momentum=0.7, weight_decay=1e-2)))), "sequence-rmsprop", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_sequence_batch_optimizer("Adagrad", (("default", {}), ("decay", dict(
    lr=5e-2, lr_decay=0.1, weight_decay=1e-2, initial_accumulator_value=0.1)))), "sequence-adagrad", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_sequence_batch_optimizer("Lion", (("default", dict(lr=1e-3)), ("decay", dict(
    lr=3e-3, betas=(0.95, 0.98), weight_decay=0.1)))), "sequence-lion", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_sequence_batch_optimizer("Adamax", (("default", {}), ("decay", dict(
    lr=1e-2, betas=(0.8, 0.99), weight_decay=0.05)))), "sequence-adamax", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_sequence_batch_optimizer("NAdam", (("default", {}), ("decay", dict(
    lr=1e-2, weight_decay=0.05, decoupled_weight_decay=True, momentum_decay=0.01)))), "sequence-nadam", revision="expansion-batch-2026-09-28-v1")


# ---------------------------------------------------------------- the autograd tape (lane tape-verify, 2026-10-21)
# One seeded training step through the tape: a Sequential model, a recorded
# Session and a captured Program, each forward + backward + one optimizer step.
# Every part is the FNV-1a64 identity digest of one returned host array,
# computed in Mojo (autograd/model_verify.mojo verify_digest_py through the
# x_sequence binding, the digest `verify-model` reports); the seeded weights
# come from the same file's verify_fill_py (Philox4x32-10, exact in float32).
# Python only passes buffers. Sizes: the autograd smoke's MLP case (64 rows,
# 6 features, 8 hidden units): a correctness check that runs
# in seconds, so the routine `verify` scope carries it
# (bindings/mojolearn/_verification_profiles.py ROUTINE_TAPE).

def _sequence_tape_binding(ml):
    return ml._backend.binding("_mojolearn_x_sequence", "identical")


def _sequence_tape_digest(B, a):
    a = np.ascontiguousarray(a)
    # cpu-route: verification digest of a returned host array, after the run
    return str(B.verify_digest(a.ctypes.data, a.nbytes))


def _sequence_tape_seeded(B, shape, seed, stream):
    a = np.empty(shape, dtype=np.float32)
    # cpu-route: verification inputs made in Mojo before the run
    B.verify_fill(a.ctypes.data, a.size, seed, stream, 0)
    return a


def _sequence_tape_weights(B):
    """The seeded starting weights of the 6 -> 8 (tanh) -> 1 network."""
    return [_sequence_tape_seeded(B, shape, 21, k)
            for k, shape in enumerate(((6, 8), (1, 8), (8, 1), (1, 1)))]  # glue: four buffers


@lane("sequence-tape-sequential")
def _(ml, X, yc, yr, Xh=None):
    """A Sequential classifier (6 -> 8 relu -> 2, cross-entropy, SGD with
    momentum) on 64 fixture rows of 6 columns: one epoch of one full batch,
    unshuffled, so the fit is one forward, one backward on the tape and one
    optimizer step. Parts: the epoch loss (the forward), the momentum buffer
    after the first step (exactly the gradient, buf = grad on step one), the
    updated parameters, and the probabilities on the training and held-out
    rows."""
    B = _sequence_tape_binding(ml)
    x = np.ascontiguousarray(X[:64, :6], dtype=np.float32)
    y = np.ascontiguousarray(yc[:64], dtype=np.int64)
    xh = np.ascontiguousarray((X if Xh is None else Xh)[:64, :6], dtype=np.float32)
    m = ml.Sequential(numeric_mode="identical").linear(8).relu().linear(2)
    m = m.compile(loss="cross_entropy", optimizer="momentum", lr=0.05, momentum=0.9)
    m = m.fit(x, y, epochs=1, batch_size=64, shuffle=False, seed=0)
    d = lambda a: _sequence_tape_digest(B, a)
    return _fit(dict(loss=d(np.asarray(m.loss_curve_, dtype=np.float32)), grad=d(m.optimizer_m_),
                     params=d(m.params_), proba=d(m.predict_proba(x)), held_proba=d(m.predict_proba(xh))))


@lane("sequence-tape-program")
def _(ml, X, yc, yr, Xh=None):
    """The operation tape on a 6 -> 8 (tanh) -> 1 network with seeded
    weights, on 64 fixture rows of 6 columns and the regression target.
    Recorded session: forward, MSE loss, backward, every parameter's
    gradient, one Adam step and the updated parameters. Captured program:
    the same network captured and run, one epoch of one full unshuffled
    batch of Program.fit (SGD with momentum: one forward, backward and step),
    each parameter's momentum buffer (its gradient), the updated parameters
    and the program's outputs after the step on the training and held-out
    rows."""
    B = _sequence_tape_binding(ml)
    ops = ml.ops
    x = np.ascontiguousarray(X[:64, :6], dtype=np.float32)
    y = np.ascontiguousarray(yr[:64], dtype=np.float32).reshape(64, 1)
    xh = np.ascontiguousarray((X if Xh is None else Xh)[:64, :6], dtype=np.float32)
    init = _sequence_tape_weights(B)
    d = lambda a: _sequence_tape_digest(B, a)
    parts = {}
    with ops.Session(record=True, numeric_mode="identical") as s:
        w = [s.tensor(a, requires_grad=True) for a in init]  # glue: four parameters
        out = s.linear(s.linear(s.tensor(x), w[0], w[1], activation="tanh"), w[2], w[3])
        loss = s.mse(out, s.tensor(y))
        parts["tape_out"] = d(s.numpy(out))
        parts["tape_loss"] = d(s.numpy(loss))
        s.backward(loss)
        for k, h in enumerate(w):  # glue: one digest per parameter
            parts[f"tape_grad{k}"] = d(s.grad(h))
        s.step(s.optimizer("adam", lr=0.01), w)
        for k, h in enumerate(w):  # glue: one digest per parameter
            parts[f"tape_param{k}"] = d(s.numpy(h))
    with ops.Session(numeric_mode="identical") as s:
        w = [s.tensor(a) for a in init]  # glue: four parameters
        xin = s.tensor(np.zeros((64, 6), dtype=np.float32))
        program = s.capture([xin], [s.linear(s.linear(xin, w[0], w[1], activation="tanh"), w[2], w[3])])
        parts["prog_out"] = d(program.run(x))
        opt = s.optimizer("sgd", lr=0.05, momentum=0.9)
        program.fit(x, targets=y, optimizer=opt, epochs=1, batch_size=64, shuffle=False, seed=0)
        parts["prog_loss"] = d(np.asarray(program.loss_curve_, dtype=np.float32))
        for k, h in enumerate(w):  # glue: one digest per parameter
            parts[f"prog_grad{k}"] = d(s.numpy(s.optimizer_state(opt, h)["momentum_buffer"]))
            parts[f"prog_param{k}"] = d(s.numpy(h))
        parts["prog_after"] = d(program.run(x))
        parts["prog_held"] = d(program.run(xh))
    return _fit(parts)


# Lane seq-blocks-3 (2026-11-22): the Sequential sequence blocks' baselines, each one seeded step on 32 fixture
# sequences (one epoch of one full unshuffled batch, SGD with momentum, so the momentum buffer is the gradient):
# the epoch loss, the gradient, the updated parameters (a batch norm's running statistics included) and the
# probabilities on the training and held-out sequences. The recurrent lanes pass `lengths` (1 .. 8 of 8 steps).
def _sequence_blocks_data(X, yc, Xh, channels_first):
    x = np.ascontiguousarray(X[:256, :4], dtype=np.float32).reshape(32, 8, 4)
    xh = np.ascontiguousarray((X if Xh is None else Xh)[:256, :4], dtype=np.float32).reshape(32, 8, 4)
    if channels_first:
        # (sequences, channels 4, length 8)
        x = np.ascontiguousarray(x.transpose(0, 2, 1))
        xh = np.ascontiguousarray(xh.transpose(0, 2, 1))
    y = np.ascontiguousarray(yc[7:256:8], dtype=np.int64)
    return x, y, xh


def _sequence_blocks_step(ml, m, x, y, xh, lengths=None):
    B = _sequence_tape_binding(ml)
    m = m.compile(loss="cross_entropy", optimizer="momentum", lr=0.05, momentum=0.9)
    m = m.fit(x, y, epochs=1, batch_size=32, shuffle=False, seed=0, lengths=lengths)
    d = lambda a: _sequence_tape_digest(B, a)
    return _fit(dict(loss=d(np.asarray(m.loss_curve_, dtype=np.float32)), grad=d(m.optimizer_m_),
                     params=d(m.params_), proba=d(m.predict_proba(x, lengths=lengths)),
                     held_proba=d(m.predict_proba(xh, lengths=lengths))))


@lane("sequence-blocks-cnn1d")
def _(ml, X, yc, yr, Xh=None):
    """A 1D-CNN (conv1d, relu, max_pool1d, conv1d, relu, adaptive_avg_pool1d, linear) on 32 sequences of 4
    channels and 8 steps: one seeded training step."""
    x, y, xh = _sequence_blocks_data(X, yc, Xh, True)
    S = ml.Sequential
    m = (S(input_shape=(4, 8), numeric_mode="identical").conv1d(8, 3, padding=1).relu().max_pool1d(2)
         .conv1d(8, 3, padding=1).relu().adaptive_avg_pool1d(1).flatten().linear(2))
    return _sequence_blocks_step(ml, m, x, y, xh)


@lane("sequence-blocks-resnet1d")
def _(ml, X, yc, yr, Xh=None):
    """A ResNet-1D with batch norm (a conv-bn-relu stem, a residual block of two conv-bn layers with a 1x1
    conv-bn shortcut): one seeded training step; the running statistics are part of the parameters' digest."""
    x, y, xh = _sequence_blocks_data(X, yc, Xh, True)
    S = ml.Sequential
    body = S().conv1d(8, 3, padding=1, bias=False).batch_norm1d(8).relu().conv1d(8, 3, padding=1, bias=False).batch_norm1d(8)
    m = (S(input_shape=(4, 8), numeric_mode="identical").conv1d(8, 5, padding=2, bias=False).batch_norm1d(8).relu()
         .residual_block(body, S().conv1d(8, 1, bias=False).batch_norm1d(8)).relu()
         .adaptive_avg_pool1d(1).flatten().linear(2))
    return _sequence_blocks_step(ml, m, x, y, xh)


@lane("sequence-blocks-inceptiontime")
def _(ml, X, yc, yr, Xh=None):
    """An InceptionTime module with batch norm (three parallel branches: bottleneck conv5, bottleneck conv3,
    max_pool3 conv1; joined on the channels, batch norm, relu): one seeded training step."""
    x, y, xh = _sequence_blocks_data(X, yc, Xh, True)
    S = ml.Sequential
    m = (S(input_shape=(4, 8), numeric_mode="identical")
         .parallel(S().conv1d(4, 1, bias=False).conv1d(4, 5, padding=2, bias=False),
                   S().conv1d(4, 1, bias=False).conv1d(4, 3, padding=1, bias=False),
                   S().max_pool1d(3, 1, padding=1).conv1d(4, 1, bias=False))
         .batch_norm1d(12).relu().adaptive_avg_pool1d(1).flatten().linear(2))
    return _sequence_blocks_step(ml, m, x, y, xh)


def _sequence_blocks_recurrent(ml, X, yc, Xh, kind):
    x, y, xh = _sequence_blocks_data(X, yc, Xh, False)
    lengths = (np.arange(32) % 8 + 1).astype(np.int64)
    S = ml.Sequential
    m = S(input_shape=(8, 4), numeric_mode="identical")
    m = (m.gru(8) if kind == "gru" else m.lstm(8)).narrow(0, 7, 1).flatten().linear(2)
    return _sequence_blocks_step(ml, m, x, y, xh, lengths)


@lane("sequence-blocks-gru-lengths")
def _(ml, X, yc, yr, Xh=None):
    """A GRU layer over 32 sequences of 8 steps with lengths 1 .. 8 (packed: the padded steps never enter the
    state), its last step into a linear head: one seeded training step."""
    return _sequence_blocks_recurrent(ml, X, yc, Xh, "gru")


@lane("sequence-blocks-lstm-lengths")
def _(ml, X, yc, yr, Xh=None):
    """The LSTM form of sequence-blocks-gru-lengths."""
    return _sequence_blocks_recurrent(ml, X, yc, Xh, "lstm")


_batch_decl("n/a:training-step (the lane checks one seeded training step through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-tape-sequential", "sequence-tape-program",
            "sequence-blocks-cnn1d", "sequence-blocks-resnet1d", "sequence-blocks-inceptiontime",
            "sequence-blocks-gru-lengths", "sequence-blocks-lstm-lengths")


# lane neural-blocks-3 (2026-11-22): one lane per architecture family for "a model composed from the public
# layers" (Andrew, 2026-11-22: every architecture's pieces are public building blocks). Each builds a small
# Sequential from the public layers, fits one epoch of one full unshuffled batch (one forward, backward and
# optimizer step on the tape) on seeded inputs, and digests the loss, the updated parameters and the
# predictions on the training and seeded held-out rows.
_COMPOSED_ROWS = 16


def _composed(ml, shape, build, stream):
    B = _sequence_tape_binding(ml)
    width = int(np.prod(shape))
    x = _sequence_tape_seeded(B, (_COMPOSED_ROWS, width), 31, stream)
    xh = _sequence_tape_seeded(B, (_COMPOSED_ROWS, width), 37, stream)
    y = _sequence_tape_seeded(B, (_COMPOSED_ROWS, 1), 41, stream)
    m = build(ml.Sequential(numeric_mode="identical", input_shape=shape))
    m = m.compile(loss="mse", optimizer="sgd", lr=0.01)
    m = m.fit(x, y, epochs=1, batch_size=_COMPOSED_ROWS, shuffle=False, seed=0)
    d = lambda a: _sequence_tape_digest(B, a)
    return _fit(dict(loss=d(np.asarray(m.loss_curve_, dtype=np.float32)), params=d(m.params_),
                     pred=d(m.predict(x)), held_pred=d(m.predict(xh))))


@lane("sequence-composed-transformer")
def _(ml, X, yc, yr, Xh=None):
    """A Transformer-style model from the public layers over (8, 4) samples: linear(16), rms_norm, causal
    grouped-query rotary attention (2 heads, 1 kv head), silu, flatten, linear(1)."""
    return _composed(ml, (8, 4), lambda m: m.linear(16).rms_norm().attention(2, kv_heads=1).silu()
                     .flatten().linear(1), 0)


@lane("sequence-composed-mamba1")
def _(ml, X, yc, yr, Xh=None):
    """A Mamba-1 core from the public layers over (8, 4) samples: linear(16) to [u | delta | B | C] (dim 4,
    4 states), softplus, selective_scan(4), flatten, linear(1)."""
    return _composed(ml, (8, 4), lambda m: m.linear(16).softplus().selective_scan(4).flatten().linear(1), 1)


@lane("sequence-composed-mamba2")
def _(ml, X, yc, yr, Xh=None):
    """A Mamba-2 core from the public layers over (8, 2) samples: linear(321) to [x | B | C | dt] (one head),
    softplus, ssd_scan(1), flatten, linear(1)."""
    return _composed(ml, (8, 2), lambda m: m.linear(321).softplus().ssd_scan(1).flatten().linear(1), 2)


@lane("sequence-composed-mamba3")
def _(ml, X, yc, yr, Xh=None):
    """A Mamba-3 core from the public layers over (8, 4) samples: linear(30) to [v | k | q | dt | A | trap]
    (2 heads of 4 channels, 4 states), trapezoid_scan(2, 4), flatten, linear(1)."""
    return _composed(ml, (8, 4), lambda m: m.linear(30).trapezoid_scan(2, 4).flatten().linear(1), 5)


@lane("sequence-composed-recurrent")
def _(ml, X, yc, yr, Xh=None):
    """A recurrent model from the public layers over (8, 4) samples: lstm(8), gru(6), flatten, linear(1)."""
    return _composed(ml, (8, 4), lambda m: m.lstm(8).gru(6).flatten().linear(1), 3)


@lane("sequence-composed-conv1d")
def _(ml, X, yc, yr, Xh=None):
    """A 1D convolution model from the public layers over (4, 8) samples: conv1d(8, 3, padding 1), silu,
    a depthwise causal conv1d(8, 3, padding 2, groups 8) narrowed to the first 8 steps, flatten, linear(1)."""
    return _composed(ml, (4, 8), lambda m: m.conv1d(8, 3, padding=1).silu().conv1d(8, 3, padding=2, groups=8)
                     .narrow(1, 0, 8).flatten().linear(1), 4)


_COMPOSED_LANES = ("sequence-composed-transformer", "sequence-composed-mamba1", "sequence-composed-mamba2",
                   "sequence-composed-mamba3", "sequence-composed-recurrent", "sequence-composed-conv1d")
_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", *_COMPOSED_LANES)
