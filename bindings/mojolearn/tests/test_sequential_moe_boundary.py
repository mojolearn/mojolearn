# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential's moe layer: what the call accepts, writes into the layer description and refuses,
the parameter names and shapes MoEBlock uses (a MoEBlock's weights load into the layer), and that a fitted model
survives state_dict and a checkpoint. The numerics are MoEBlock's own kernels and backward (the native check
sequential_block_kinds, fixture 5); the verify lane sequence-composed-moe trains the layer inside a model."""
import numpy as np
import pytest

import mojolearn


def _rows(n, shape, seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((n,) + shape) * 0.5).astype(np.float32)
    y = rng.standard_normal((n, 1)).astype(np.float32)
    return x, y


def _model(**kw):
    return (mojolearn.Sequential(input_shape=(8, 16), numeric_mode="identical").moe(32, **kw).flatten().linear(1)
            .compile(loss="mse", optimizer="sgd", lr=0.01))


def test_moe_describes_moe_block_arguments():
    m = mojolearn.Sequential(input_shape=(8, 16)).moe(32, num_experts=4, top_k=1, norm_topk_prob=False)
    assert [layer[0] for layer in m.layers] == ["moe"]
    words = m.layers[0][1]
    assert words[0] == 32 and words[1] == 4 and words[2] == 1 and words[3] == 0
    d = mojolearn.Sequential(input_shape=(8, 16)).moe(32)
    assert d.layers[0][1][1] == 8 and d.layers[0][1][2] == 2 and d.layers[0][1][3] == 1   # MoEBlock's defaults


@pytest.mark.parametrize("build, message", [
    (lambda m: m.moe(32, num_experts=2, top_k=3), "top_k"),
    (lambda m: m.moe(0), "intermediate_size"),
    (lambda m: m.moe(32, num_experts=0), "num_experts"),
    (lambda m: m.moe(32, hidden_act="gelu"), "silu"),
    (lambda m: m.moe(32, norm_topk_prob=1), "norm_topk_prob"),
])
def test_refusals(build, message):
    with pytest.raises(Exception, match=message):
        build(mojolearn.Sequential(input_shape=(8, 16)))


def test_parameters_carry_moe_block_names_and_shapes():
    x, y = _rows(4, (8, 16))
    m = _model(num_experts=4).fit(x, y, epochs=1, batch_size=4, shuffle=False, seed=0)
    sd = m.state_dict()
    assert sd["0.router"].shape == (4, 16)
    assert sd["0.gate_up_proj"].shape == (4, 64, 16)
    assert sd["0.down_proj"].shape == (4, 16, 32)
    assert np.isfinite(m.loss_curve_).all()


def test_moe_block_weights_load_into_the_layer():
    block = mojolearn.MoEBlock(hidden_size=16, intermediate_size=32, num_experts=4, top_k=2)
    # Parameters exist once a fit made them (Sequential.state_dict since 98234a70a3, 2026-11-21: "fit it or
    # load_state_dict first"); this test, written 2026-12-01 without a run, read them from an unfitted model. One
    # epoch makes them, and the MoEBlock's weights then replace them (lane tfix2-misc).
    x, y = _rows(4, (8, 16))
    m = _model(num_experts=4).fit(x, y, epochs=1, batch_size=4, shuffle=False, seed=0)
    sd = m.state_dict()
    sd["0.router"] = np.asarray(block.router)
    sd["0.gate_up_proj"] = np.asarray(block.gate_up_proj)
    sd["0.down_proj"] = np.asarray(block.down_proj)
    m.load_state_dict(sd)
    back = m.state_dict()
    for name, mine in (("0.router", block.router), ("0.gate_up_proj", block.gate_up_proj),
                       ("0.down_proj", block.down_proj)):
        assert np.asarray(back[name]).tobytes() == np.asarray(mine, dtype=np.float32).tobytes()


def test_training_forward_is_the_predict():
    """moe has no dropout: the training-mode forward and the predict run the same launches."""
    x, y = _rows(4, (8, 16))
    m = _model(num_experts=4).fit(x, y, epochs=1, batch_size=4, shuffle=False, seed=0)
    assert np.asarray(m.forward(x)).tobytes() == np.asarray(m.predict(x)).tobytes()


def test_two_moe_layers_train_and_survive_a_checkpoint(tmp_path):
    x, y = _rows(4, (8, 16))
    m = (mojolearn.Sequential(input_shape=(8, 16), numeric_mode="identical").moe(32, num_experts=4)
         .rms_norm().moe(16, num_experts=2, top_k=1).flatten().linear(1)
         .compile(loss="mse", optimizer="adam", lr=0.01))
    m = m.fit(x, y, epochs=2, batch_size=2, shuffle=False, seed=0)
    before = np.asarray(m.predict(x))
    assert np.isfinite(before).all()
    path = str(tmp_path / "moe.ckpt")
    m.save_checkpoint(path)
    again = mojolearn.Sequential.from_checkpoint(path)
    assert np.asarray(again.predict(x)).tobytes() == before.tobytes()
