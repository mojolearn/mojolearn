# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of `digest_` on the standalone neural layers and the byte language models (lane covn-digest,
2026-12-01): LayerNorm, MoEBlock, the CNN layers (Conv2d, Conv1d, the max and average pools, BatchNorm2d,
BatchNorm1d, Dropout2d, the adaptive pools, BasicBlock), LanguageModelTrainer and LanguageModelInference.

Per class: `digest_` is 64 lower-case hex digits from construction; a pickle copy (and, where the class has one, a
state_dict / checkpoint copy) has the same digest; an answering call (`forward`, `evaluate`) leaves it unmoved; and a
change of the weights (or, for a layer without weights, of an architecture word) changes it. The hash itself is
native (bindings/fitted_digest_door.mojo, bindings/byte_lm_trainer_native_door.mojo); its cross-device identity is
read by the generic-digest lanes (tools/identity_lanes/generic.py)."""
import pickle
import re

import numpy as np
import pytest

import mojolearn

_HEX = re.compile(r"[0-9a-f]{64}")


def _rows(*shape, seed=0):
    return np.random.default_rng(seed).random(shape, dtype=np.float32)


def _hex(model):
    text = model.digest_
    assert isinstance(text, str) and _HEX.fullmatch(text), text
    return text


def _scaled(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32) * np.float32(2.0) + np.float32(0.5))


def _edit_layer_norm(m):
    m.weight = _scaled(m.weight)


def _edit_moe(m):
    m.router = _scaled(m.router)


def _edit_conv(m):
    m.set_weights(_scaled(m.weight_))


def _edit_conv1d(m):
    m.set_weights(_scaled(m.weight1d_))


def _edit_bn(m):
    m.weight_ = _scaled(m.weight_)


def _edit_block(m):
    m.conv1.set_weights(_scaled(m.conv1.weight_))


#: name -> (build, the forward input, a weight edit or None, a build that differs only in an architecture word or
#: None, train mode forward first then eval, has state_dict / load_state_dict)
_LAYERS = {
    "LayerNorm": (lambda: mojolearn.LayerNorm(8), _rows(6, 8), _edit_layer_norm,
                  lambda: mojolearn.LayerNorm(8, eps=1e-3), False, False),
    "MoEBlock": (lambda: mojolearn.MoEBlock(hidden_size=8, intermediate_size=16, num_experts=4, top_k=2),
                 _rows(2, 3, 8), _edit_moe,
                 lambda: mojolearn.MoEBlock(hidden_size=8, intermediate_size=16, num_experts=4, top_k=1), False,
                 False),
    "Conv2d": (lambda: mojolearn.Conv2d(2, 3, 3, padding=1), _rows(2, 2, 6, 6), _edit_conv,
               lambda: mojolearn.Conv2d(2, 3, 3, padding=1, dilation=2), False, True),
    "Conv1d": (lambda: mojolearn.Conv1d(2, 3, 3), _rows(2, 2, 12), _edit_conv1d,
               lambda: mojolearn.Conv1d(2, 3, 3, stride=2), False, True),
    "MaxPool2d": (lambda: mojolearn.MaxPool2d(2), _rows(2, 3, 6, 6), None,
                  lambda: mojolearn.MaxPool2d(2, stride=1), False, False),
    "AvgPool2d": (lambda: mojolearn.AvgPool2d(2), _rows(2, 3, 6, 6), None,
                  lambda: mojolearn.AvgPool2d(2, count_include_pad=False, padding=1), False, False),
    "MaxPool1d": (lambda: mojolearn.MaxPool1d(2), _rows(2, 3, 12), None,
                  lambda: mojolearn.MaxPool1d(3), False, False),
    "AvgPool1d": (lambda: mojolearn.AvgPool1d(2), _rows(2, 3, 12), None,
                  lambda: mojolearn.AvgPool1d(2, stride=1), False, False),
    "AdaptiveAvgPool2d": (lambda: mojolearn.AdaptiveAvgPool2d(3), _rows(2, 3, 7, 7), None,
                          lambda: mojolearn.AdaptiveAvgPool2d(2), False, False),
    "AdaptiveMaxPool2d": (lambda: mojolearn.AdaptiveMaxPool2d(3), _rows(2, 3, 7, 7), None,
                          lambda: mojolearn.AdaptiveMaxPool2d(2), False, False),
    "BatchNorm2d": (lambda: mojolearn.BatchNorm2d(3), _rows(4, 3, 5, 5), _edit_bn,
                    lambda: mojolearn.BatchNorm2d(3, eps=1e-3), True, True),
    "BatchNorm1d": (lambda: mojolearn.BatchNorm1d(6), _rows(8, 6), _edit_bn,
                    lambda: mojolearn.BatchNorm1d(6, eps=1e-3), True, True),
    "Dropout2d": (lambda: mojolearn.Dropout2d(0.25, random_state=1), _rows(2, 4, 3, 3), None,
                  lambda: mojolearn.Dropout2d(0.5, random_state=1), True, False),
    "BasicBlock": (lambda: mojolearn.BasicBlock(2, 4, stride=2), _rows(2, 2, 8, 8), _edit_block,
                   lambda: mojolearn.BasicBlock(2, 4, stride=1), True, True),
}


def _ready(name):
    build, x, _edit, _other, train_first, _sd = _LAYERS[name]
    layer = build()
    if train_first:
        layer.forward(x)    # one training-mode forward (running statistics, the dropout counter)
        layer.eval()        # from here on forward is a read-only answer
    return layer, x


@pytest.mark.parametrize("name", sorted(_LAYERS))
def test_layer_digest_is_hex_from_construction(name):
    _hex(_LAYERS[name][0]())


@pytest.mark.parametrize("name", sorted(_LAYERS))
def test_layer_digest_survives_pickle(name):
    # a layer as built: after a forward a layer may keep device handles of that call, which are not its state
    layer = _LAYERS[name][0]()
    first = _hex(layer)
    twin = pickle.loads(pickle.dumps(layer, protocol=pickle.HIGHEST_PROTOCOL))
    assert _hex(twin) == first
    assert _hex(layer) == first    # read twice: the same value


@pytest.mark.parametrize("name", sorted(name for name in _LAYERS if _LAYERS[name][5]))
def test_layer_digest_survives_state_dict_round_trip(name):
    build = _LAYERS[name][0]
    layer, _x = _ready(name)
    copy = build()
    if _LAYERS[name][4]:
        copy.eval()
    copy.load_state_dict(layer.state_dict())
    if name.startswith("BatchNorm"):
        # the running statistics are buffers: state_dict carries them as PyTorch does
        np.testing.assert_array_equal(np.asarray(copy.running_mean_), np.asarray(layer.running_mean_))
    assert _hex(copy) == _hex(layer)


@pytest.mark.parametrize("name", sorted(_LAYERS))
def test_layer_digest_unmoved_by_forward(name):
    layer, x = _ready(name)
    first = _hex(layer)
    layer.forward(x)
    assert _hex(layer) == first


@pytest.mark.parametrize("name", sorted(_LAYERS))
def test_layer_digest_moves_with_the_weights_or_the_architecture(name):
    build, _x, edit, other, _train_first, _sd = _LAYERS[name]
    layer = build()
    first = _hex(layer)
    assert _hex(other()) != first
    if edit is not None:
        edit(layer)
        assert _hex(layer) != first


def test_max_and_average_pools_differ():
    assert _hex(mojolearn.MaxPool2d(2)) != _hex(mojolearn.AvgPool2d(2))
    assert _hex(mojolearn.AdaptiveMaxPool2d(2)) != _hex(mojolearn.AdaptiveAvgPool2d(2))


def test_moe_digest_survives_load_state_dict():
    block = _LAYERS["MoEBlock"][0]()
    edited = _LAYERS["MoEBlock"][0]()
    _edit_moe(edited)
    assert _hex(edited) != _hex(block)
    block.load_state_dict({name: np.array(getattr(edited, name)) for name in ("router", "gate_up_proj", "down_proj")})
    assert _hex(block) == _hex(edited)


def test_moe_backward_leaves_the_digest():
    block, x = _ready("MoEBlock")
    first = _hex(block)
    block.backward(x, np.ones_like(x))
    assert block.router_grad_ is not None
    assert _hex(block) == first


def test_dropout_counter_is_training_state():
    drop = mojolearn.Dropout2d(0.25, random_state=1)
    first, training = _hex(drop), drop.training_digest_
    drop.forward(_rows(2, 4, 3, 3))    # training mode: the next mask continues from the call count
    assert _hex(drop) == first
    assert drop.training_digest_ != training


# ---------------------------------------------------------------- the byte language models
_LM_SHAPE = dict(batch=1, length=5, d_model=16, n_heads=2, n_kv=1, head_dim=8, intermediate=24, n_layers=1,
                 vocab_size=61)


def _lm():
    cfg = mojolearn.LanguageModelConfig(**_LM_SHAPE)
    weights = (np.random.default_rng(0).standard_normal(cfg.n_total) * 0.02).astype(np.float32)
    trainer = mojolearn.LanguageModelTrainer(weights, data_schedule={"corpus": "digest-boundary"}, shape=cfg)
    ids = np.random.default_rng(1).integers(0, _LM_SHAPE["vocab_size"],
                                            (_LM_SHAPE["batch"], _LM_SHAPE["length"] + 1), dtype=np.int32)
    return cfg, weights, trainer, ids


def test_trainer_digest_moves_with_training_not_with_evaluate():
    _cfg, _weights, trainer, ids = _lm()
    first, training = _hex(trainer), trainer.training_digest_
    assert _HEX.fullmatch(training)
    assert training != first
    trainer.evaluate(ids)
    assert _hex(trainer) == first and trainer.training_digest_ == training
    trainer.train_step(ids)
    assert _hex(trainer) != first
    assert trainer.training_digest_ != training


def test_trainer_digest_survives_a_checkpoint(tmp_path):
    _cfg, _weights, trainer, ids = _lm()
    trainer.train_step(ids)
    path = str(tmp_path / "lm.json")
    trainer.export_checkpoint(path)
    restored = mojolearn.LanguageModelTrainer.from_checkpoint(path)
    assert _hex(restored) == _hex(trainer)
    assert restored.training_digest_ == trainer.training_digest_


def test_inference_has_the_trainer_digest(tmp_path):
    cfg, weights, trainer, ids = _lm()
    inference = mojolearn.LanguageModelInference(weights, shape=cfg)
    assert _hex(inference) == _hex(trainer)
    inference.loss_bits(ids)
    assert _hex(inference) == _hex(trainer)
    trainer.train_step(ids)
    path = str(tmp_path / "lm.json")
    trainer.export_checkpoint(path)
    assert _hex(mojolearn.LanguageModelInference.from_checkpoint(path)) == _hex(trainer)
    assert _hex(mojolearn.LanguageModelInference(weights, shape=cfg)) != _hex(trainer)
