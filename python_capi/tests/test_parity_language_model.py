# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): LanguageModel (a compiled Sequential: embedding, transformer blocks, lm_head,
token_cross_entropy and AdamW) and Sequential.evaluate / next_tokens / loss_and_grads at the Python boundary, as the
old test_language_model_boundary.py checked them (bindings/mojolearn/tests/ at e8b04101e1^): what each call accepts,
returns, writes into the model and refuses; parameters loaded by vector and by registry name; ignore_index. Only
results of the library's own calls are compared with each other. The greedy next-token rule and the lm_head ignore are
native (src/checks/native_tests/language_model_next_token.mojo, lm_head_ignore.mojo).

The old LanguageModelConfig / LanguageModelTrainer.parameter_registry are this package's ByteLanguageModelConfig and
its parameter_registry (the same dimension fields; see the audit report's doubt). The old private `_options` loss
words are not ported.

PARALLEL PLAN: independent tests (own models): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _config(**kw):
    dims = dict(batch=4, length=8, d_model=16, n_heads=2, n_kv=1, head_dim=8, intermediate=32, n_layers=2,
                vocab_size=32)
    dims.update(kw)
    return ml.ByteLanguageModelConfig(**dims)


def _weights(config, scale=0.0078125):
    return ((np.arange(int(config.n_total)) % 17) - 8).astype(np.float32) * np.float32(scale)


def _ids(rows=4, length=9, vocab=32, seed=0):
    return np.random.default_rng(seed).integers(0, vocab, (rows, length), dtype=np.int32)


def test_language_model_is_a_compiled_sequential():
    m = ml.LanguageModel(_config())
    assert isinstance(m, ml.Sequential)
    with pytest.raises(AttributeError):
        _ = m.params_  # the first fit or train_step draws the seeded initialization


def test_registry_parameters_load_by_vector_and_by_name():
    config = _config()
    weights = _weights(config)
    flat = ml.LanguageModel(config, parameters=weights)
    names, offsets, sizes, shapes = config.parameter_registry()
    named = {}
    for name, offset, size, shape in zip(names, offsets, sizes, shapes):
        named[name] = weights[int(offset):int(offset) + int(size)].reshape(tuple(int(s) for s in shape))
    by_name = ml.LanguageModel(config, parameters=named)
    assert np.asarray(flat.params_).tobytes() == np.asarray(by_name.params_).tobytes()
    ids = _ids()
    assert np.asarray(flat.predict(ids[:, :8])).tobytes() == np.asarray(by_name.predict(ids[:, :8])).tobytes()
    state = flat.state_dict()
    assert np.asarray(state["0.weight"]).tobytes() == named["embed"].tobytes()
    assert np.asarray(state["1.q_proj.weight"]).tobytes() == named["block0.w_q"].tobytes()
    assert np.asarray(state["2.down_proj.weight"]).tobytes() == named["block1.w_down"].tobytes()
    assert np.asarray(state["3.weight"]).tobytes() == named["lm_head"].tobytes()


def test_train_step_evaluate_and_next_tokens():
    config = _config()
    m = ml.LanguageModel(config, parameters=_weights(config), lr=0.01)
    ids = _ids()
    loss = m.train_step(ids[:, :8], ids[:, 1:])
    assert isinstance(loss, float) and np.isfinite(loss)
    params, moment = np.asarray(m.params_).copy(), np.asarray(m.optimizer_m_).copy()
    held = _ids(seed=1)
    first = m.evaluate(held[:, :8], held[:, 1:])
    assert isinstance(first, float) and m.evaluate(held[:, :8], held[:, 1:]) == first
    assert np.asarray(m.params_).tobytes() == params.tobytes()
    assert np.asarray(m.optimizer_m_).tobytes() == moment.tobytes()
    tokens = np.asarray(m.next_tokens(held[:, :8]))
    assert tokens.dtype == np.int32 and tokens.shape == (4,) and ((tokens >= 0) & (tokens < 32)).all()
    ragged = np.asarray(m.next_tokens(held[:, :8], lengths=[8, 5, 3, 1]))
    assert ragged[0] == tokens[0]
    cut = held[:, :8].copy()
    cut[1, 5:] = 0
    assert np.asarray(m.next_tokens(cut, lengths=[8, 5, 3, 1]))[1] == ragged[1]


def test_refusals():
    config = _config()
    with pytest.raises(TypeError):
        ml.LanguageModel({"d_model": 16})
    with pytest.raises(ValueError):
        ml.LanguageModel(config, betas=0.9)
    with pytest.raises(ValueError):
        ml.LanguageModel(config, parameters=np.zeros(3, np.float32))
    with pytest.raises(ValueError):
        ml.LanguageModel(config, parameters={"embed": np.zeros((32, 16), np.float32)})
    with pytest.raises(ValueError):
        ml.LanguageModel(config).evaluate(_ids()[:, :8], _ids()[:, 1:])  # no parameters yet
    m = ml.LanguageModel(config, parameters=_weights(config))
    with pytest.raises(ValueError):
        m.next_tokens(_ids()[:, :8], lengths=[0, 1, 2, 3])
    with pytest.raises(ValueError):
        m.next_tokens(_ids()[:, :8], lengths=[9, 1, 2, 3])
    dense = ml.Sequential().linear(4).compile(loss="mse")
    dense.train_step(np.ones((2, 3), np.float32), np.ones((2, 4), np.float32))
    with pytest.raises(ValueError):
        dense.next_tokens(np.ones((2, 3), np.float32))
    with pytest.raises(TypeError, match="ignore_index"):
        ml.LanguageModel(config, parameters=_weights(config), ignore_index=1.5)


def test_ignored_targets_train_nothing():
    config = _config()
    m = ml.LanguageModel(config, parameters=_weights(config), lr=0.01, ignore_index=-100)
    ids = _ids()
    y = ids[:, 1:].copy()
    y[0, :] = -100
    first = m.evaluate(ids[:, :8], y)
    assert np.isfinite(first)
    other = ids[:, :8].copy()
    other[0, :] = (other[0, :] + 7) % 32
    assert m.evaluate(other, y) == first
    assert m.evaluate(ids[1:, :8], ids[1:, 1:]) == pytest.approx(first, rel=1e-5)
    loss, grads = m.loss_and_grads(ids[:, :8], y)
    loss2, grads2 = m.loss_and_grads(other, y)
    assert loss == pytest.approx(first, rel=1e-6) and loss2 == loss
    assert np.asarray(grads).tobytes() == np.asarray(grads2).tobytes()
    assert np.isfinite(m.train_step(ids[:, :8], y))
    assert np.isfinite(np.asarray(m.train_steps(np.stack([ids[:, :8], other]), np.stack([y, y])))).all()
    assert np.isnan(m.evaluate(ids[:, :8], np.full((4, 8), -100, np.int32)))


def test_no_ignored_target_keeps_the_loss():
    config = _config()
    a = ml.LanguageModel(config, parameters=_weights(config), lr=0.01)
    b = ml.LanguageModel(config, parameters=_weights(config), lr=0.01)
    ids = _ids(seed=3)
    assert a.train_step(ids[:, :8], ids[:, 1:]) == b.train_step(ids[:, :8], ids[:, 1:].copy())
    assert np.asarray(a.params_).tobytes() == np.asarray(b.params_).tobytes()
