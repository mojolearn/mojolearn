# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential.compile's nadam, radam, adamax and adadelta optimizers, the schedules linear,
constant_factor, polynomial, cyclic and warmup_cosine, and the training words max_grad_norm, clip_grad_value and
accumulation_steps: admission and PyTorch's defaults, refusals in clear words, and the checkpoint round trip of
the training words (resume = one continuous fit). The numerics (each step against a float64 reference, every
schedule value, the accumulation and the clip, host versus device words) are the native check
checks/native_tests/nn_optim2.mojo."""
import os

import numpy as np
import pytest

import mojolearn


def _data(n=96, d=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    y = (0.6 * x[:, 0] - 0.4 * x[:, 1] * x[:, 2]).astype(np.float32)
    return x, y


def _model():
    return mojolearn.Sequential(numeric_mode="identical").linear(8).tanh().linear(1)


CONFIGS = [
    dict(optimizer="nadam", lr=0.01, schedule="linear", start_factor=0.5, total_iters=2),
    dict(optimizer="nadam", lr=0.01, weight_decay=0.01, decoupled_weight_decay=True, momentum_decay=0.01),
    dict(optimizer="radam", lr=0.01, schedule="warmup_cosine", warmup_steps=2, total_steps=12),
    dict(optimizer="adamax", lr=0.02, schedule="polynomial", total_iters=3, power=2.0, clip_grad_value=0.1),
    dict(optimizer="adadelta", lr=1.0, schedule="constant_factor", factor=0.5, total_iters=2),
    dict(optimizer="adam", lr=0.01, schedule="cyclic", base_lr=0.001, max_lr=0.01, step_size_up=2,
         cycle_momentum=False, accumulation_steps=2, max_grad_norm=1.0),
    dict(optimizer="adafactor", lr=0.03125, accumulation_steps=3),
    dict(optimizer="lamb", lr=0.02, clip_grad_value=0.5),
]


@pytest.mark.parametrize("kw", CONFIGS)
def test_each_optimizer_schedule_and_training_word_fits(kw):
    x, y = _data()
    m = _model().compile(loss="mse", **kw).fit(x, y, epochs=4, batch_size=32, seed=0)
    assert np.isfinite(m.params_).all() and np.isfinite(m.loss_curve_).all()
    assert np.isfinite(m.predict(x)).all()
    assert m.optimizer_m_.shape == m.params_.shape and m.optimizer_v_.shape == m.params_.shape


def test_defaults_follow_pytorch():
    o = _model().compile(optimizer="nadam")._options
    assert o["eps"] == 1e-8 and o["f7"] == 4e-3 and o["flags"] == 0
    o = _model().compile(optimizer="adadelta")._options
    assert o["eps"] == 1e-6 and o["f2"] == 0.9
    o = _model().compile(optimizer="radam", decoupled_weight_decay=True)._options
    assert o["flags"] == 1 and o["f1"] == 0.9 and o["f2"] == 0.999
    o = _model().compile(schedule="linear")._options
    assert tuple(o["sched_args"][:3]) == (1.0 / 3, 1.0, 5.0)
    o = _model().compile(schedule="constant_factor")._options
    assert tuple(o["sched_args"][:2]) == (1.0 / 3, 5.0)
    o = _model().compile(schedule="reduce_on_plateau")._options
    assert o["sched_args"][0] == 0.1
    o = _model().compile(schedule="cyclic", max_lr=0.1, cycle_momentum=False)._options
    assert tuple(o["sched_args"][:6]) == (-1.0, 0.1, 2000.0, 2000.0, 0.0, 1.0)
    o = _model().compile(schedule="step")._options
    assert o["gamma"] == 0.1
    # the training words are stored only when one is set
    assert "train_words" not in _model().compile()._options
    o = _model().compile(max_grad_norm=1.0, accumulation_steps=2)._options
    assert tuple(o["train_words"]) == (1.0, 0.0, 2)
    # lamb clips inside its own step: its max_grad_norm is f7
    assert "train_words" not in _model().compile(optimizer="lamb", max_grad_norm=2.0)._options


@pytest.mark.parametrize("value, lamb_norm, other_norm", [
    ("auto", 1.0, None),   # the default: timm's 1.0 for lamb, no clip for the other optimizers
    (None, 0.0, None),     # None never clips
    (0, 0.0, None),        # nor does 0
    (0.5, 0.5, 0.5),       # a number is the norm
])
def test_max_grad_norm_none_default_value_and_zero(value, lamb_norm, other_norm):
    kw = {} if value == "auto" else dict(max_grad_norm=value)
    lamb = _model().compile(optimizer="lamb", **kw)._options
    assert lamb["f7"] == lamb_norm
    assert (lamb["flags"] & 16 != 0) == (lamb_norm > 0.0)  # NN_LAMB_CLIP
    adam = _model().compile(optimizer="adam", **kw)._options
    if other_norm is None:
        assert "train_words" not in adam
    else:
        assert tuple(adam["train_words"]) == (other_norm, 0.0, 1)
    with pytest.raises((ValueError, TypeError, RuntimeError)) as info:
        _model().compile(optimizer="lamb", max_grad_norm="none")
    assert "max_grad_norm must be" in str(info.value)


@pytest.mark.parametrize("kw, message", [
    (dict(optimizer="nadam", beta1=1.0), "beta1 and beta2 must be in [0, 1)"),
    (dict(optimizer="nadam", momentum_decay=-1.0), "momentum_decay must be >= 0"),
    (dict(optimizer="adadelta", rho=1.5), "rho must be in [0, 1]"),
    (dict(schedule="linear", start_factor=0.0), "start_factor must be in (0, 1]"),
    (dict(schedule="constant_factor", factor=2.0), "factor must be in [0, 1]"),
    (dict(schedule="polynomial", total_iters=0), "total_iters must be a whole number"),
    (dict(schedule="cyclic", cycle_momentum=False), "cyclic needs max_lr"),
    (dict(schedule="cyclic", max_lr=0.1), "cycle_momentum=True"),
    (dict(schedule="cyclic", max_lr=0.1, cycle_momentum=False, mode="sine"), "mode must be"),
    (dict(schedule="cyclic", max_lr=0.1, cycle_momentum=False, scale_fn=lambda x: 1.0), "scale_fn"),
    (dict(schedule="warmup_cosine"), "warmup_cosine needs total_steps"),
    (dict(schedule="warmup_cosine", total_steps=4, warmup_steps=4), "warmup_steps must be"),
    (dict(max_grad_norm=-1.0), "max_grad_norm must be"),
    (dict(clip_grad_value=-1.0), "clip_grad_value must be"),
    (dict(accumulation_steps=0), "accumulation_steps must be"),
    (dict(accumulation_steps=1.5), "accumulation_steps must be an integer"),
    (dict(optimizer="radam", param_groups=[{"layers": [0], "lr": 0.1}]), "not available with radam"),
    (dict(schedule="linear", no_decay="bias"), "not available with"),
])
def test_refusals_in_words(kw, message):
    with pytest.raises((ValueError, TypeError, RuntimeError), match=None) as info:
        _model().compile(**kw)
    assert message in str(info.value)


def test_training_words_survive_a_checkpoint(tmp_path):
    x, y = _data()
    kw = dict(optimizer="radam", lr=0.01, schedule="warmup_cosine", warmup_steps=2, total_steps=12,
              max_grad_norm=0.5, clip_grad_value=0.2, accumulation_steps=2)
    whole = _model().compile(**kw).fit(x, y, epochs=4, batch_size=32, seed=0)
    half = _model().compile(**kw).fit(x, y, epochs=2, batch_size=32, seed=0)
    path = os.path.join(str(tmp_path), "m.ckpt")
    half.save_checkpoint(path)
    loaded = mojolearn.Sequential.from_checkpoint(path)
    assert tuple(loaded._options["train_words"]) == (0.5, 0.2, 2)
    resumed = loaded.fit(x, y, epochs=2, batch_size=32, seed=0, resume=True)
    assert np.array_equal(resumed.params_, whole.params_)
    assert np.array_equal(np.asarray(resumed.loss_curve_), np.asarray(whole.loss_curve_))


LOSSES = [
    ("bce", dict(), True, "prob"),
    ("poisson_nll", dict(), False, "counts"),
    ("poisson_nll", dict(log_input=False, full=True), True, "counts"),
    ("soft_margin", dict(), False, "signs"),
    ("hinge_embedding", dict(margin=0.5, reduction="sum"), False, "signs"),
    ("multilabel_soft_margin", dict(reduction="sum"), False, "multi"),
]


@pytest.mark.parametrize("loss, kw, sigmoid, target", LOSSES)
def test_each_new_loss_fits(loss, kw, sigmoid, target):
    x, y = _data()
    targets = dict(prob=(np.abs(y) / (1 + np.abs(y))).astype(np.float32),
                   counts=np.floor(np.abs(y) * 4).astype(np.float32),
                   signs=np.where(y > 0, 1, -1).astype(np.float32),
                   multi=(x[:, :3] > 0).astype(np.float32))[target]
    out = 3 if target == "multi" else 1
    m = mojolearn.Sequential(numeric_mode="identical").linear(8).tanh().linear(out)
    if sigmoid:
        m = m.sigmoid()
    m = m.compile(loss=loss, optimizer="adam", lr=0.01, **kw).fit(x, targets, epochs=3, batch_size=32, seed=0)
    assert np.isfinite(m.params_).all() and np.isfinite(m.loss_curve_).all()
    assert m._options["loss"] == loss


def test_new_loss_words_and_refusals():
    assert _model().compile(loss="poisson_nll")._options["huber_delta"] == 0.0
    assert _model().compile(loss="poisson_nll", log_input=False, full=True)._options["huber_delta"] == 3.0
    assert _model().compile(loss="hinge_embedding", margin=0.25)._options["huber_delta"] == 0.25
    with pytest.raises(TypeError, match="margin must be a number"):
        _model().compile(loss="hinge_embedding", margin="1")
    x, y = _data()
    with pytest.raises(ValueError, match="batchmean"):
        _model().compile(loss="soft_margin", reduction="batchmean").fit(x, np.sign(y), epochs=1)
