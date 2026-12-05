# SPDX-License-Identifier: Apache-2.0
"""Public boundary of mojolearn.LanguageModel and of Sequential.evaluate and Sequential.next_tokens: what each call
accepts, returns, writes into the model and refuses. The model is a compiled Sequential (embedding, one
transformer_block a layer, lm_head; token_cross_entropy and AdamW), started from the trainer's registry parameters
through the layout map. No reference is computed here; only results of the library's own calls are compared with
each other (the verify lane sequence-language-model digests them on every device)."""
import numpy as np
import pytest

import mojolearn


def _config(**kw):
    dims = dict(batch=4, length=8, d_model=16, n_heads=2, n_kv=1, head_dim=8, intermediate=32, n_layers=2,
                vocab_size=32)
    dims.update(kw)
    return mojolearn.LanguageModelConfig(**dims)


def _weights(config, scale=0.0078125):
    return ((np.arange(config.n_total) % 17) - 8).astype(np.float32) * np.float32(scale)


def _ids(rows=4, length=9, vocab=32, seed=0):
    return np.random.default_rng(seed).integers(0, vocab, (rows, length), dtype=np.int32)


def test_language_model_is_a_compiled_sequential():
    config = _config()
    m = mojolearn.LanguageModel(config)
    assert type(m) is mojolearn.Sequential
    assert m.input_shape == (8,)
    assert not hasattr(m, "params_")  # the first fit or train_step draws the seeded initialization


def test_registry_parameters_load_by_vector_and_by_name():
    config = _config()
    weights = _weights(config)
    flat = mojolearn.LanguageModel(config, parameters=weights)
    registry = mojolearn.LanguageModelTrainer.parameter_registry(config)
    named = {r["name"]: weights[r["offset"]:r["offset"] + r["size"]].reshape(r["shape"]) for r in registry}
    by_name = mojolearn.LanguageModel(config, parameters=named)
    assert flat.params_.tobytes() == by_name.params_.tobytes()
    ids = _ids()
    assert flat.predict(ids[:, :8]).tobytes() == by_name.predict(ids[:, :8]).tobytes()
    state = flat.state_dict()
    assert np.asarray(state["0.weight"]).tobytes() == named["embed"].tobytes()
    assert np.asarray(state["1.q_proj.weight"]).tobytes() == named["block0.w_q"].tobytes()
    assert np.asarray(state["2.down_proj.weight"]).tobytes() == named["block1.w_down"].tobytes()
    assert np.asarray(state["3.weight"]).tobytes() == named["lm_head"].tobytes()


def test_train_step_evaluate_and_next_tokens():
    config = _config()
    m = mojolearn.LanguageModel(config, parameters=_weights(config), lr=0.01)
    ids = _ids()
    loss = m.train_step(ids[:, :8], ids[:, 1:])
    assert isinstance(loss, float) and np.isfinite(loss)
    params, moment = m.params_.copy(), m.optimizer_m_.copy()
    held = _ids(seed=1)
    first = m.evaluate(held[:, :8], held[:, 1:])
    assert isinstance(first, float)
    assert m.evaluate(held[:, :8], held[:, 1:]) == first
    assert m.params_.tobytes() == params.tobytes()
    assert m.optimizer_m_.tobytes() == moment.tobytes()
    tokens = m.next_tokens(held[:, :8])
    assert tokens.dtype == np.int32 and tokens.shape == (4,)
    assert ((tokens >= 0) & (tokens < 32)).all()
    # a row's next token at length k is that of the row cut to its first k ids (causal attention), padded
    ragged = m.next_tokens(held[:, :8], lengths=[8, 5, 3, 1])
    assert ragged[0] == tokens[0]
    cut = held[:, :8].copy()
    cut[1, 5:] = 0
    assert m.next_tokens(cut, lengths=[8, 5, 3, 1])[1] == ragged[1]


def test_refusals():
    config = _config()
    with pytest.raises(TypeError):
        mojolearn.LanguageModel({"d_model": 16})
    with pytest.raises(ValueError):
        mojolearn.LanguageModel(config, betas=0.9)
    with pytest.raises(ValueError):
        mojolearn.LanguageModel(config, parameters=np.zeros(3, np.float32))
    with pytest.raises(ValueError):
        mojolearn.LanguageModel(config, parameters={"embed": np.zeros((32, 16), np.float32)})
    m = mojolearn.LanguageModel(config)
    with pytest.raises(ValueError):
        m.evaluate(_ids()[:, :8], _ids()[:, 1:])  # no parameters yet
    m = mojolearn.LanguageModel(config, parameters=_weights(config))
    with pytest.raises(ValueError):
        m.next_tokens(_ids()[:, :8], lengths=[0, 1, 2, 3])
    with pytest.raises(ValueError):
        m.next_tokens(_ids()[:, :8], lengths=[9, 1, 2, 3])
    dense = mojolearn.Sequential().linear(4).compile(loss="mse")
    dense.train_step(np.ones((2, 3), np.float32), np.ones((2, 4), np.float32))
    with pytest.raises(ValueError):
        dense.next_tokens(np.ones((2, 3), np.float32))


def test_ignored_targets_train_nothing():
    """token_cross_entropy's ignore_index (-100, given): ignored targets add nothing to the loss or the gradient,
    and the mean is over the other targets."""
    config = _config()
    m = mojolearn.LanguageModel(config, parameters=_weights(config), lr=0.01, ignore_index=-100)
    ids = _ids()
    y = ids[:, 1:].copy()
    y[0, :] = -100  # every target of row 0 ignored
    first = m.evaluate(ids[:, :8], y)
    assert np.isfinite(first)
    other = ids[:, :8].copy()
    other[0, :] = (other[0, :] + 7) % 32  # row 0's inputs no longer matter
    assert m.evaluate(other, y) == first
    assert m.evaluate(ids[1:, :8], ids[1:, 1:]) == pytest.approx(first, rel=1e-5)
    loss, grads = m.loss_and_grads(ids[:, :8], y)
    loss2, grads2 = m.loss_and_grads(other, y)
    assert loss == pytest.approx(first, rel=1e-6) and loss2 == loss
    assert np.asarray(grads).tobytes() == np.asarray(grads2).tobytes()
    # train_step and train_steps take ignored targets too; a batch of ignored targets only has a NaN loss
    assert np.isfinite(m.train_step(ids[:, :8], y))
    losses = m.train_steps(np.stack([ids[:, :8], other]), np.stack([y, y]))
    assert np.isfinite(np.asarray(losses)).all()
    assert np.isnan(m.evaluate(ids[:, :8], np.full((4, 8), -100, np.int32)))


def test_token_masking_is_what_compile_was_asked():
    """The masked form is chosen by compile's ignore_index, never by scanning the ids: a token model compiled
    without it keeps the words it had (no loss words); one given ignore_index (-100 included) carries the mask
    word."""
    config = _config()
    assert "loss_words" not in mojolearn.LanguageModel(config, parameters=_weights(config))._options
    given = mojolearn.LanguageModel(config, parameters=_weights(config), ignore_index=-100)
    assert tuple(given._options["loss_words"]) == (-100, 1, 1)
    again = mojolearn.LanguageModel(config, parameters=_weights(config))
    assert "loss_words" not in again.compile(loss="token_cross_entropy", optimizer="adamw")._options
    assert tuple(again.compile(loss="token_cross_entropy", optimizer="adamw",
                               ignore_index=5)._options["loss_words"]) == (5, 1, 1)
    # cross_entropy's -100 is its default whether given or not: no words, as before
    dense = mojolearn.Sequential(numeric_mode="identical").linear(8).tanh().linear(3)
    assert "loss_words" not in dense.compile(loss="cross_entropy", ignore_index=-100)._options
    with pytest.raises(TypeError, match="ignore_index"):
        mojolearn.LanguageModel(config, parameters=_weights(config), ignore_index=1.5)


def test_no_ignored_target_keeps_the_loss():
    """Targets that hold no -100 train exactly as before: two models, one step each, the same words."""
    config = _config()
    a = mojolearn.LanguageModel(config, parameters=_weights(config), lr=0.01)
    b = mojolearn.LanguageModel(config, parameters=_weights(config), lr=0.01)
    ids = _ids(seed=3)
    assert a.train_step(ids[:, :8], ids[:, 1:]) == b.train_step(ids[:, :8], ids[:, 1:].copy())
    assert a.params_.tobytes() == b.params_.tobytes()
