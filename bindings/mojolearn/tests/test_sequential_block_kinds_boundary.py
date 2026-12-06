# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential's mamba1_block, mamba2_block, mamba3_block and transformer_block layers and of
lm_head(tie=): what each call accepts, writes into the layer description and refuses, the parameter names the
block classes use, and that a fitted model survives state_dict and a checkpoint. The numerics are the blocks' own
fused kernels (their native checks); the verify lanes sequence-composed-blocks, -mamba1-block and -mamba2-block
train them inside a model."""
import numpy as np
import pytest

import mojolearn


def _kinds(model):
    return [layer[0] for layer in model.layers]


def _rows(n, shape, seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((n,) + shape) * 0.5).astype(np.float32)
    y = rng.standard_normal((n, 1)).astype(np.float32)
    return x, y


def _tokens(n=8, length=8, vocab=32, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, vocab, size=(n, length + 1)).astype(np.int32)
    return np.ascontiguousarray(ids[:, :length], dtype=np.float32), np.ascontiguousarray(ids[:, 1:])


def _lm(tie=True):
    m = mojolearn.Sequential(input_shape=(8,)).embedding(32, 32).mamba3_block().transformer_block(2, 64, n_kv_heads=1)
    m = m.rms_norm()
    m = m.lm_head(tie=0) if tie else m.lm_head(32)
    return m.compile(loss="token_cross_entropy", optimizer="adamw", lr=0.01)


def test_layers_are_named_in_order():
    assert _kinds(_lm()) == ["embedding", "mamba3_block", "transformer_block", "rms_norm", "lm_head"]
    m = mojolearn.Sequential(input_shape=(8, 32)).mamba1_block().mamba2_block()
    assert _kinds(m) == ["mamba1_block", "mamba2_block"]


def test_transformer_block_describes_its_options():
    m = mojolearn.Sequential(input_shape=(8, 32)).transformer_block(
        4, 64, n_kv_heads=2, window=3, rope_theta=500000.0, qkv_bias=True, norm="layernorm", norm_bias=True,
        mlp="gelu", norm_eps=1e-5)
    words = m.layers[0][1]
    assert words[0] == 4 and words[1] == 2 and words[2] == 64 and words[3] == 3
    assert words[4] & 1 and words[4] & 4                                     # qkv_bias, norm_bias
    assert (words[4] >> 5) & 3 == 1 and (words[4] >> 7) & 7 == 1             # layernorm, gelu
    assert np.int32(words[5]).view(np.float32) == np.float32(1e-5)
    assert m.layers[0][2] == pytest.approx(500000.0)


def test_mamba2_block_dt_limit_words():
    m = mojolearn.Sequential(input_shape=(8, 32)).mamba2_block(dt_limit=(0.001, 0.1))
    assert m.layers[0][2] == pytest.approx(0.001)
    assert np.int32(m.layers[0][1][1]).view(np.float32) == np.float32(0.1)
    d = mojolearn.Sequential(input_shape=(8, 32)).mamba2_block()
    assert np.isinf(np.int32(d.layers[0][1][1]).view(np.float32))


@pytest.mark.parametrize("build, message", [
    (lambda m: m.transformer_block(3, 64), "multiple of n_heads"),
    (lambda m: m.transformer_block(4, 64, n_kv_heads=3), "n_kv_heads"),
    (lambda m: m.transformer_block(4, 64, rope_scaling={"type": "linear", "factor": 2.0}), "rope_scaling"),
    (lambda m: m.transformer_block(4, 64, attn_softcap=30.0), "attn_softcap"),
    (lambda m: m.transformer_block(4, 64, norm="batchnorm"), "norm"),
    (lambda m: m.transformer_block(4, 64, mlp="relu"), "mlp"),
    (lambda m: m.transformer_block(4, 64, qkv_bias=1), "qkv_bias"),
    (lambda m: m.mamba2_block(dt_limit=(0.1, 0.01)), "dt_limit"),
])
def test_refusals(build, message):
    x, y = _rows(4, (8, 32))
    with pytest.raises(Exception, match=message):
        build(mojolearn.Sequential(input_shape=(8, 32))).flatten().linear(1).compile(loss="mse").fit(x, y, epochs=1)


def test_mamba2_and_mamba3_need_a_multiple_of_32():
    x, y = _rows(4, (8, 16))
    for build in (lambda m: m.mamba2_block(), lambda m: m.mamba3_block()):
        with pytest.raises(Exception):
            build(mojolearn.Sequential(input_shape=(8, 16))).flatten().linear(1).compile(loss="mse").fit(x, y)


def test_block_parameters_carry_the_block_class_names():
    x, y = _rows(4, (8, 16))
    m = mojolearn.Sequential(input_shape=(8, 16)).mamba1_block().flatten().linear(1).compile(loss="mse")
    m = m.fit(x, y, epochs=1, batch_size=4)
    names = list(m.state_dict().keys())
    for piece in ("norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias", "x_proj.weight",
                  "dt_proj.weight", "dt_proj.bias", "A_log", "D", "out_proj.weight"):
        assert "0." + piece in names
    sd = m.state_dict()
    assert sd["0.in_proj.weight"].shape == (64, 16)
    assert sd["0.A_log"].shape == (32, 16)
    assert sd["0.conv1d.weight"].shape == (32, 1, 4)


def test_transformer_block_with_options_refuses_fit_before_any_work():
    # The decoder layer's backward exists for the default block only (autograd/rules_transformer.mojo, refused since
    # 2026-10-19); the fit refuses such a model in its own words before its first forward, naming what trains
    # (lane audit-t2misc). OWED, not here: the backward of the optional pieces; then this test goes back to
    # fitting and reading `state_dict` names ("0.q_proj.bias", "0.up_proj.weight", no "0.gate_proj.weight").
    x, y = _rows(4, (8, 32))
    m = (mojolearn.Sequential(input_shape=(8, 32)).transformer_block(2, 64, qkv_bias=True, mlp="gelu")
         .flatten().linear(1).compile(loss="mse"))
    with pytest.raises(Exception, match="has no backward for its options: fit trains the default decoder block"):
        m.fit(x, y, epochs=1, batch_size=4)


def test_tied_head_owns_no_tensor_and_trains():
    x, t = _tokens()
    tied = _lm(tie=True).fit(x, t, epochs=1, batch_size=8, shuffle=False, seed=0)
    untied = _lm(tie=False).fit(x, t, epochs=1, batch_size=8, shuffle=False, seed=0)
    assert not any(k.startswith("4.") for k in tied.state_dict())
    assert "4.weight" in untied.state_dict()
    assert np.asarray(tied.params_).size + 32 * 32 == np.asarray(untied.params_).size
    assert np.isfinite(tied.loss_curve_).all()
    assert np.asarray(tied.predict(x)).shape == (8, 8 * 32)


@pytest.mark.parametrize("build, message", [
    (lambda m: m.linear(8).lm_head(tie=0), "embedding"),
    (lambda m: m.embedding(32, 16).lm_head(vocab=16, tie=0), "num_embeddings"),
    (lambda m: m.embedding(32, 16).lm_head(tie=5), "earlier layer"),
    (lambda m: m.embedding(32, 16).lm_head(), "vocab"),
])
def test_tie_refusals(build, message):
    with pytest.raises(Exception, match=message):
        build(mojolearn.Sequential(input_shape=(8,)))


def test_tied_head_inside_a_container_is_renumbered():
    """The tie index is the sub-model's; emitted into the model it names the copied embedding."""
    body = mojolearn.Sequential().embedding(32, 32).lm_head(tie=0)
    m = mojolearn.Sequential(input_shape=(8,)).identity().residual_block(body)
    heads = [layer for layer in m.layers if layer[0] == "lm_head"]
    assert len(heads) == 1 and heads[0][1][2] == 1
    assert m.layers[heads[0][1][1]][0] == "embedding"
    assert heads[0][1][1] == 1


def test_fitted_blocks_survive_state_dict_and_checkpoint(tmp_path):
    x, t = _tokens()
    m = _lm().fit(x, t, epochs=1, batch_size=8, shuffle=False, seed=0)
    before = np.asarray(m.predict(x))
    fresh = _lm().load_state_dict(m.state_dict())
    assert np.array_equal(np.asarray(fresh.predict(x)), before)
    path = str(tmp_path / "blocks.ckpt")
    m.save_checkpoint(path)
    again = mojolearn.Sequential.from_checkpoint(path)
    assert np.array_equal(np.asarray(again.predict(x)), before)
