# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE RECURRENT ESTIMATORS' OPTIONS: IDENTITY LANES (lane rnn-parity-D, 2026-11-25).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` like tools/identity_lanes/sequence.py, into the same
# namespace; it reuses that fragment's `_sequence_seq` / `_sequence_targets` (called at run time, once every
# fragment is loaded). Each lane runs through the device view (`device_view`): once with device="cpu" and once
# with device="gpu" (docs/plans/VERIFY_THROUGH_DEVICE.md), so the two digests are the host column and the
# device column of GRUClassifier / LSTMRegressor with the options of lane rnn-parity
# (bindings/mojolearn/_x_sequence_rnn.py; sequence/recurrent.mojo rnn_fit's options loop, autograd/rules_recurrent.mojo
# rnn_forward_options / rnn_weighted_loss / rnn_predict_options). Registered in bindings/mojolearn/_surface_sequence.py
# (training_lanes, names, no reference). Sabotage arms (tools/identity_lanes/coverage_sabotage.tsv):
# coverage-sequence-rnn_parity_weight_gpu / _cpu (MOJOLEARN_RNN_PARITY_SABOTAGE_WEIGHT_DEVICE / _HOST forced on:
# the fit's loss weights drop their sample-weight factor on one side) must move sequence-rnn-weighted-steps;
# coverage-sequence-rnn_step_bits_gpu / _cpu (MOJOLEARN_RNN_STEP_BITS_SABOTAGE_DEVICE / _HOST forced on: the recurrent
# projections take the row-keyed split order again on one side) must make sequence-rnn-step-widths refuse there.
# coverage-sequence-rnn_review_lengths_gpu / _cpu and coverage-sequence-rnn_review_padding_gpu / _cpu
# (MOJOLEARN_RNN_REVIEW_SABOTAGE_LENGTHS_* / _PADDING_*: the two defects of before back on one side) must move or
# refuse sequence-rnn-padding-labels there.


def _rnn_parity_steps_y(n, t, tag):
    """(n, t) int64 labels, about one step in five positive, from the hashed stream (both classes present on
    every fixture: the fixtures' own labels can be constant)."""
    return (_hw((n, t), tag, 0.0, 1.0) > np.float32(0.8)).astype(np.int64)


def _rnn_parity_names(state):
    """The state_dict's keys, sorted and joined, as uint8 bytes (hashable by `_h`)."""
    return np.frombuffer(" ".join(sorted(state)).encode(), dtype=np.uint8)


@lane("sequence-rnn-weighted-steps")
def _(ml, X, yc, yr, Xh=None):
    """The user's whole-flight model on the estimator (lane rnn-parity, Andrew 2026-11-25): a GRUClassifier with
    output='sequence' (a score and a loss at every step) over 48 sequences of 8 steps of 6 fixture columns,
    lengths 1 .. 8 (each sequence's padded steps weigh 0), a label at every step (about one in five positive),
    sample_weight per step with the positives weighted 30, class_weight {0: 1, 1: 2}, clip_grad_norm 0.5,
    Adam, batches of 16 shuffled, two epochs. Train column: the loss curve, the trained parameters, the per-step
    probabilities and labels, and the score (accuracy over every valid step, weighted). The sabotage arms
    coverage-sequence-rnn_parity_weight_gpu / _cpu drop the sample weights from the loss weights on one side:
    the loss curve, parameters and probabilities move on that side only."""
    n, t, d = 48, 8, 6
    Xs = _sequence_seq(X, rows=n * t, t=t, d=d)
    lengths = (np.arange(n) % t + 1).astype(np.int64)
    y = _rnn_parity_steps_y(n, t, "rnn-ws:y")
    sw = np.where(y > 0, np.float32(30.0), np.float32(1.0)).astype(np.float32)
    c = ml.GRUClassifier(hidden_size=6, output="sequence", class_weight={0: 1.0, 1: 2.0}, clip_grad_norm=0.5,
                         learning_rate=1e-2, batch_size=16, max_epochs=2, random_state=7)
    c.fit(Xs, y, lengths=lengths, sample_weight=sw)
    Xhs = _sequence_seq(Xh, rows=n * t, t=t, d=d)
    return _fit(dict(loss=_h(c.loss_curve_), params=_h(c.params_),
                     proba=_h(c.predict_proba(Xs, lengths=lengths)),
                     labels=_h(c.predict(Xs, lengths=lengths)),
                     score=_h(np.float64(c.score(Xs, y, sample_weight=sw, lengths=lengths)))),
                c, lambda e: (e.predict_proba(Xhs, lengths=lengths),))


@lane("sequence-rnn-bidi-options")
def _(ml, X, yc, yr, Xh=None):
    """The recurrent options on an LSTMRegressor (lane rnn-parity): two bidirectional layers (hidden 5,
    dropout 0.25 between them, bias=False) over 48 sequences of 8 steps of 6 fixture columns, fitted with
    validation_data (the next 48 sequences) and early_stopping (n_iter_no_change 2, tol 0, up to 4 epochs, the
    best epoch restored), then partial_fit once from given initial states h_0 / c_0 (hashed stream, shape
    (4, 48, 5)). Parts: the validation curve and best epoch; the partial_fit loss curve and parameters; predict
    and hidden_sequence from h_0 / c_0; step()'s refusal (lane rnn-step-bits: a bidirectional model cannot
    stream, its reverse direction reads the later steps); the state_dict's keys (`_reverse` names, no recurrent
    biases) and arrays. Then the streaming promise on a unidirectional twin (two layers, output='sequence',
    bias=False, one epoch, per-step targets): step() in two pieces from (h_0, c_0) must be predict's every-step
    words, and its final state the one-call state (every width: sequence-rnn-step-widths)."""
    n, t, d, H = 48, 8, 6, 5
    Xs = _sequence_seq(X, rows=n * t, t=t, d=d)
    _, yrs = _sequence_targets(yc, yr, rows=n * t, t=t)
    Xv = _sequence_seq(X[n * t:], rows=n * t, t=t, d=d)
    _, yv = _sequence_targets(yc[n * t:], yr[n * t:], rows=n * t, t=t)
    h0 = _hw((4, n, H), "rnn-bo:h0", -0.5, 0.5)
    c0 = _hw((4, n, H), "rnn-bo:c0", -0.5, 0.5)
    m = ml.LSTMRegressor(hidden_size=H, num_layers=2, bidirectional=True, dropout=0.25, bias=False,
                         early_stopping=True, n_iter_no_change=2, tol=0.0, learning_rate=1e-2, batch_size=16,
                         max_epochs=4, random_state=9)
    m.fit(Xs, yrs, validation_data=(Xv, yv))
    parts = dict(validation=_h(np.asarray(m.validation_loss_), np.int64(m.best_epoch_)),
                 fit_params=_h(m.params_))
    m.partial_fit(Xs, yrs, h_0=h0, c_0=c0)
    parts["partial"] = _h(m.loss_curve_, m.params_, np.int64(m.n_iter_))
    pred = m.predict(Xs, h_0=h0, c_0=c0)
    parts["predict"] = _h(pred, m.hidden_sequence(Xs, h_0=h0, c_0=c0))
    # lane rnn-step-bits: a bidirectional model cannot stream (its reverse direction reads the later steps), so
    # step refuses it by name; hashed as a number (1 = refused with that message), so a lifted refusal moves it
    parts["step_refused"] = _h(np.int64(_refused(lambda: m.step(Xs[:, :4], (h0, c0)),
                                                 "step: a bidirectional model cannot stream")))
    state = m.state_dict()
    parts["state_dict"] = _h(_rnn_parity_names(state), *[np.asarray(state[k]) for k in sorted(state)])
    # the unidirectional twin: streaming in pieces equals the whole sequence
    ys = np.ascontiguousarray(yr[:n * t], dtype=np.float32).reshape(n, t)
    hu = _hw((2, n, H), "rnn-bo:hu", -0.5, 0.5)
    cu = _hw((2, n, H), "rnn-bo:cu", -0.5, 0.5)
    u = ml.LSTMRegressor(hidden_size=H, num_layers=2, output="sequence", bias=False, learning_rate=1e-2,
                         batch_size=16, max_epochs=1, random_state=10).fit(Xs, ys)
    pu = np.asarray(u.predict(Xs, h_0=hu, c_0=cu))
    ua, usa = u.step(Xs[:, :4], (hu, cu))
    ub, usb = u.step(Xs[:, 4:], usa)
    _, (uhn, ucn) = u.step(Xs, (hu, cu))
    _same_bytes("LSTMRegressor.step in two pieces", np.concatenate([np.asarray(ua), np.asarray(ub)], axis=1),
                "LSTMRegressor.predict every step", pu)
    _same_bytes("LSTMRegressor.step pieces h_n", np.asarray(usb[0]), "LSTMRegressor.step whole h_n", np.asarray(uhn))
    _same_bytes("LSTMRegressor.step pieces c_n", np.asarray(usb[1]), "LSTMRegressor.step whole c_n", np.asarray(ucn))
    parts["stream"] = _h(u.params_, pu, usb[0], usb[1])
    Xhs = _sequence_seq(Xh, rows=n * t, t=t, d=d)
    return _fit(parts, m, lambda e: (e.predict(Xhs),))


@lane("sequence-rnn-step-widths")
def _(ml, X, yc, yr, Xh=None):
    """The streaming promise at every input width (lane rnn-step-bits, Andrew 2026-11-25: a live system scoring
    minute by minute gets the whole-sequence pass's bits). For 8, 64, 65 and 300 inputs: an LSTMRegressor (hidden
    32, output='sequence', one epoch) over 4 sequences of 64 steps from the hashed stream; step() called 64 times,
    one step each, carrying (h, c) from None, must give predict's every-step words, and its final state the state
    of one step() over the whole sequence. The shape is the one that split the old order: the whole call's input
    projection is 256 x 128 (eight 64 x 64 tiles: one chain a cell), a one-step call's is 4 x 128 (a thin product
    the split-K rule took above 64 inputs), so 65 and 300 diverged and 8 and 64 did not. Parts per width: the
    parameters, the every-step predictions, h_n and c_n. Sabotage arms coverage-sequence-rnn_step_bits_gpu / _cpu
    (MOJOLEARN_RNN_STEP_BITS_SABOTAGE_DEVICE / _HOST forced on: the row-keyed split order back on one side) must
    make this lane REFUSE on that side at 65 and 300 inputs."""
    n, t, H = 4, 64, 32
    parts = {}
    m = None
    Xp = None
    for d in (8, 64, 65, 300):
        Xs = _hw((n, t, d), "rnn-sw:x" + str(d), -1.0, 1.0)
        ys = _hw((n, t), "rnn-sw:y" + str(d), -1.0, 1.0)
        m = ml.LSTMRegressor(hidden_size=H, output="sequence", learning_rate=1e-2, batch_size=4, max_epochs=1,
                             random_state=11).fit(Xs, ys)
        whole = np.asarray(m.predict(Xs))
        _, (hn, cn) = m.step(Xs)
        state = None
        steps = []
        for s in range(t):
            one, state = m.step(Xs[:, s:s + 1], state)
            steps.append(np.asarray(one))
        _same_bytes("LSTMRegressor.step one step at a time, " + str(d) + " inputs", np.concatenate(steps, axis=1),
                    "LSTMRegressor.predict every step", whole)
        _same_bytes("streamed h_n, " + str(d) + " inputs", np.asarray(state[0]), "step whole h_n", np.asarray(hn))
        _same_bytes("streamed c_n, " + str(d) + " inputs", np.asarray(state[1]), "step whole c_n", np.asarray(cn))
        parts["d" + str(d)] = _h(m.params_, whole, hn, cn)
        Xp = _hw((n, t, d), "rnn-sw:probe", -1.0, 1.0)
    return _fit(parts, m, lambda e: (e.predict(Xp),))


@lane("sequence-rnn-padding-labels")
def _(ml, X, yc, yr, Xh=None):
    """The two defects an outside review found in the recurrent options (lane rnn-review-fixes, 2026-11-25), on
    a GRUClassifier with output='sequence' over 6 sequences of 4 steps of 2 inputs (hidden 3, one epoch).
    P1-a: `lengths` are checked before anything reads one. A fit with class_weight='balanced' and a length of 0
    on the only sequence that holds class 1 must refuse with the lengths' own words; when the class histogram or
    the label encoder reads the lengths first, that class has no valid step and the fit refuses with another
    message instead (part `refused`, 1 = the lengths' words). P1-b: labels are read at valid steps only. The same
    fit with padding label 7 and with padding label 0 must give the same classes_ (0, 1), head width
    (n_outputs_ 2), parameters, probabilities and digest_ (checked byte for byte: a difference REFUSES), and a
    validation target whose padding holds 9, a label no valid step has, is not refused as unknown. Sabotage arms
    coverage-sequence-rnn_review_lengths_gpu / _cpu move `refused` on their side; coverage-sequence-
    rnn_review_padding_gpu / _cpu make classes_ (0, 1, 7) there and REFUSE."""
    n, t, d = 6, 4, 2
    Xs = _hw((n, t, d), "rnn-pl:x", -1.0, 1.0)
    steps = np.arange(t)[None, :]
    lengths = np.array([4, 3, 2, 1, 4, 2], np.int64)
    padded = steps >= lengths[:, None]
    y = (np.arange(n * t).reshape(n, t) % 2).astype(np.int64)

    def model(**kw):
        return ml.GRUClassifier(hidden_size=3, output="sequence", learning_rate=1e-2, batch_size=6, max_epochs=1,
                                random_state=5, **kw)

    # P1-a: class 1 only in sequence 2, whose length is 0
    y1 = np.zeros((n, t), np.int64)
    y1[2] = 1
    bad = np.array([4, 4, 0, 4, 4, 4], np.int64)
    refused = _refused(lambda: model(class_weight="balanced").fit(Xs, y1, lengths=bad),
                       "every length must be a whole number from 1 to the sequence length 4")
    # P1-b: only the padding label differs
    a = model().fit(Xs, np.where(padded, 7, y), lengths=lengths)
    b = model().fit(Xs, np.where(padded, 0, y), lengths=lengths)
    pa = np.asarray(a.predict_proba(Xs, lengths=lengths))
    da = np.frombuffer(str(a.digest_).encode(), dtype=np.uint8)
    _same_bytes("classes_, padding 7", np.asarray(a.classes_, np.int64), "classes_, padding 0",
                np.asarray(b.classes_, np.int64))
    _same_bytes("n_outputs_, padding 7", np.int64(a.n_outputs_), "n_outputs_, padding 0", np.int64(b.n_outputs_))
    _same_bytes("params_, padding 7", np.asarray(a.params_), "params_, padding 0", np.asarray(b.params_))
    _same_bytes("predict_proba, padding 7", pa, "predict_proba, padding 0",
                np.asarray(b.predict_proba(Xs, lengths=lengths)))
    _same_bytes("digest_, padding 7", da, "digest_, padding 0",
                np.frombuffer(str(b.digest_).encode(), dtype=np.uint8))
    v = model().fit(Xs, np.where(padded, 0, y), lengths=lengths,
                    validation_data=(Xs, np.where(padded, 9, y), lengths))
    parts = dict(refused=_h(np.int64(refused)),
                 classes=_h(np.asarray(a.classes_, np.int64), np.int64(a.n_outputs_)),
                 params=_h(a.params_), proba=_h(pa), digest=_h(da),
                 validation=_h(np.asarray(v.validation_loss_)))
    Xp = _hw((n, t, d), "rnn-pl:probe", -1.0, 1.0)
    return _fit(parts, a, lambda e: (e.predict_proba(Xp, lengths=lengths),))


_batch_decl("n/a:per-row-arguments (the endpoints under test take per-sequence lengths, per-step sample weights "
            "and initial states whose rows are the call's; the plain predict batch axis of these estimators is "
            "sequence-gru's and sequence-lstm's)", "sequence-rnn-weighted-steps", "sequence-rnn-bidi-options",
            "sequence-rnn-step-widths", "sequence-rnn-padding-labels")


@lane("sequence-rnn-partial-step")
def _(ml, X, yc, yr, Xh=None):
    """partial_fit and step on the recurrent estimators no lane called them on (lane w3i11-endpoints, 2026-11-25).
    32 sequences of 6 steps of 4 fixture columns, output='sequence' (a target at every step: labels about one step
    in five positive, regression targets from the hashed stream), hidden 5, one epoch of fit, then one partial_fit
    epoch from the trained parameters and optimizer state: GRUClassifier, GRURegressor, LSTMClassifier,
    RNNClassifier and RNNRegressor; part per class: the loss curve and the parameters after partial_fit. Then the
    streaming promise on GRUClassifier, LSTMClassifier and RNNRegressor: step() in two pieces (steps 0-2 from None,
    then 3-5 from the returned state) must give predict_proba's (classifiers) or predict's (regressor) every-step
    words byte for byte and its final hidden state the one-call state; part per class: the streamed scores and the
    final hidden state."""
    n, t, d, H = 32, 6, 4, 5
    Xs = _sequence_seq(X, rows=n * t, t=t, d=d)
    y_labels = _rnn_parity_steps_y(n, t, "rnn-ps:y")
    y_values = _hw((n, t), "rnn-ps:yr", -1.0, 1.0)
    common = dict(hidden_size=H, output="sequence", learning_rate=1e-2, batch_size=16, max_epochs=1, random_state=13)
    # each estimator is its own name (not a dict entry), so the coverage audit's receiver walk types it
    gru_clf = ml.GRUClassifier(**common).fit(Xs, y_labels)
    gru_reg = ml.GRURegressor(**common).fit(Xs, y_values)
    lstm_clf = ml.LSTMClassifier(**common).fit(Xs, y_labels)
    rnn_clf = ml.RNNClassifier(**common).fit(Xs, y_labels)
    rnn_reg = ml.RNNRegressor(**common).fit(Xs, y_values)
    parts = {}
    for name, m, y in (("gru_clf", gru_clf, y_labels), ("gru_reg", gru_reg, y_values),
                       ("lstm_clf", lstm_clf, y_labels), ("rnn_clf", rnn_clf, y_labels),
                       ("rnn_reg", rnn_reg, y_values)):  # driver-loop: over the five estimators
        m.partial_fit(Xs, y)
        parts[name] = _h(m.loss_curve_, m.params_)
    for name, est, whole in (("gru_clf", gru_clf, gru_clf.predict_proba(Xs)),
                             ("lstm_clf", lstm_clf, lstm_clf.predict_proba(Xs)),
                             ("rnn_reg", rnn_reg, rnn_reg.predict(Xs))):  # driver-loop: over the three streamers
        label = type(est).__name__
        first, state = est.step(Xs[:, :3])
        second, state = est.step(Xs[:, 3:], state)
        _, (h_whole, _c) = est.step(Xs)
        _same_bytes(label + ".step in two pieces", np.concatenate([np.asarray(first), np.asarray(second)], axis=1),
                    label + " predict / predict_proba every step", np.asarray(whole))
        _same_bytes(label + ".step pieces h_n", np.asarray(state[0]), label + ".step whole h_n", np.asarray(h_whole))
        parts[name + "_stream"] = _h(np.asarray(first), np.asarray(second), np.asarray(state[0]))
    Xhs = _sequence_seq(Xh, rows=n * t, t=t, d=d)
    return _fit(parts, gru_clf, lambda e: (e.predict_proba(Xhs),))


_batch_decl("n/a:training-step (partial_fit from trained parameters and optimizer state, and step() in two "
            "pieces against the one-call answers; losses, parameters, streamed scores and states are parts)",
            "sequence-rnn-partial-step")
