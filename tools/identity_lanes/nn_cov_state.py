# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE cov-neural's IDENTITY LANE (2026-12-01): Sequential's fitted-state members as a user reads them, so the
# endpoint census credits a lane to each (tools/verification_endpoints.py): params_, optimizer_m_, optimizer_v_,
# optimizer_w_, digest_, training_digest_, __getstate__ (the pickled copy's answers) and next_tokens. Two models,
# each built on a receiver made by `ml.Sequential(...)` with one statement per call (the census resolves the
# receiver only that way), fitted two seeded epochs of one full unshuffled batch with centered RMSprop with momentum
# (the one optimizer that fills all three buffers; the second step reads the first step's parameters, so the
# buffers carry the step's arithmetic). Executed by tools/identity_break.py in its own namespace like every fragment
# (see sequence.py's header); `_h`, `_fit`, `_ids` and sequence.py's tape helpers resolve when the lane runs.


def _nn_cov_state_hex(text):
    # a digest string as its 32 bytes (the harness hashes numeric arrays only)
    return np.frombuffer(bytes.fromhex(text), dtype=np.uint8)


@lane("sequence-composed-state")
def _(ml, X, yc, yr, Xh=None):
    """Two models, centered RMSprop with momentum 0.5, two seeded full-batch epochs each. A regressor
    linear(4), tanh, linear(1) over 8 seeded rows of 4 features (seeded in Mojo): params_, optimizer_m_ /
    _v_ / _w_, digest_, training_digest_, and a copy made through __getstate__ and pickle (its parameters,
    digest and predictions). A language model embedding(8, 4), lm_head(8) over 4 rows of 3 tokens cut from
    the fixture's bytes: its parameters and next_tokens with lengths 3, 2, 1, 3."""
    import pickle
    B = _sequence_tape_binding(ml)
    x = _sequence_tape_seeded(B, (8, 4), 61, 0)
    y = _sequence_tape_seeded(B, (8, 1), 63, 0)
    m = ml.Sequential(numeric_mode="identical", input_shape=(4,))
    m.linear(4)
    m.tanh()
    m.linear(1)
    m.compile(loss="mse", optimizer="rmsprop", lr=0.05, centered=True, momentum=0.5)
    m.fit(x, y, epochs=2, batch_size=8, shuffle=False, seed=7)
    state = m.__getstate__()
    twin = pickle.loads(pickle.dumps(m))
    ids = (_ids(X, 4, 4) % 8).astype(np.int32)
    lm = ml.Sequential(numeric_mode="identical", input_shape=(3,))
    lm.embedding(8, 4)
    lm.lm_head(8)
    lm.compile(loss="token_cross_entropy", optimizer="rmsprop", lr=0.05, centered=True, momentum=0.5)
    lm.fit(ids[:, :3], ids[:, 1:], epochs=2, batch_size=4, shuffle=False, seed=7)
    tokens = lm.next_tokens(ids[:, :3], lengths=np.array([3, 2, 1, 3], dtype=np.int64))
    return _fit(dict(
        state=_h(np.asarray(m.params_), np.asarray(m.optimizer_m_), np.asarray(m.optimizer_v_),
                 np.asarray(m.optimizer_w_), np.asarray(state["params_"]),
                 _nn_cov_state_hex(m.digest_), _nn_cov_state_hex(m.training_digest_)),
        twin=_h(np.asarray(twin.params_), _nn_cov_state_hex(twin.digest_), np.asarray(twin.predict(x))),
        lm=_h(np.asarray(lm.params_), np.asarray(tokens, dtype=np.int32))))


_batch_decl("n/a:training-step (two seeded epochs of composed models; the fitted state, its digests and the next "
            "tokens are parts, digested whole)", "sequence-composed-state")
