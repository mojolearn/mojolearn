# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential's training step (train_step, loss_and_grads, apply_gradients, forward): what each
call accepts, returns, writes into the model's fields and refuses, and that its state is the fit's (fit resumes from
steps, steps resume a fit, a checkpoint holds them). The step's words are those of the same batch of fit: the verify
lanes sequence-composed-train-step and -ce assert it by digest on every device. No reference is computed here; only
results of the library's own calls are compared with each other."""
import numpy as np
import pytest

import mojolearn


def _data(n=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 6)).astype(np.float32)
    y = rng.standard_normal((n, 1)).astype(np.float32)
    return x, y


def _model(loss="mse", out=1, optimizer="adam"):
    return mojolearn.Sequential().linear(8).relu().linear(out).compile(loss=loss, optimizer=optimizer, lr=0.01)


def test_train_step_is_the_batch_of_fit():
    x, y = _data()
    fitted = _model().fit(x, y, epochs=1, batch_size=len(x), shuffle=False, seed=3)
    stepped = _model()
    loss = stepped.train_step(x, y, seed=3)
    assert isinstance(loss, float)
    assert stepped.params_.tobytes() == fitted.params_.tobytes()
    assert stepped.optimizer_m_.tobytes() == fitted.optimizer_m_.tobytes()


def test_loss_and_grads_then_apply_is_train_step():
    x, y = _data()
    stepped = _model()
    loss = stepped.train_step(x, y)
    split = _model()
    split_loss, grads = split.loss_and_grads(x, y)
    assert split_loss == loss
    assert grads.dtype == np.float32 and grads.shape == split.params_.shape
    assert split.apply_gradients(grads) is split
    assert split.params_.tobytes() == stepped.params_.tobytes()


def test_loss_and_grads_changes_no_optimizer_state():
    x, y = _data()
    m = _model()
    m.train_step(x, y)
    params, moment = m.params_.copy(), m.optimizer_m_.copy()
    m.loss_and_grads(x, y)
    assert m.params_.tobytes() == params.tobytes()
    assert m.optimizer_m_.tobytes() == moment.tobytes()


def test_steps_continue_into_fit_and_back():
    x, y = _data()
    a = _model().fit(x[:8], y[:8], epochs=1, batch_size=8, shuffle=False, seed=1)
    a.train_step(x[8:], y[8:])
    b = _model().fit(x, y, epochs=1, batch_size=8, shuffle=False, seed=1)
    assert a.params_.tobytes() == b.params_.tobytes()
    a = a.fit(x, y, epochs=1, resume=True)
    assert a.n_iter_ == 2


def test_state_dict_and_checkpoint_see_the_steps(tmp_path):
    x, y = _data()
    m = _model()
    m.train_step(x, y)
    assert next(iter(m.parameters())).shape == (8, 6)
    path = tmp_path / "step.ckpt"
    m.save_checkpoint(path)
    again = mojolearn.Sequential.from_checkpoint(path)
    assert again.params_.tobytes() == m.params_.tobytes()
    m.train_step(x, y)
    again.train_step(x, y)
    assert again.params_.tobytes() == m.params_.tobytes()


def test_forward_is_training_mode_and_changes_nothing():
    x, y = _data()
    m = mojolearn.Sequential().linear(8).dropout(0.5).linear(1).compile(loss="mse")
    m.train_step(x, y)
    params = m.params_.copy()
    out = m.forward(x)
    assert out.dtype == np.float32 and out.shape == (len(x), 1)
    assert m.params_.tobytes() == params.tobytes()
    assert out.tobytes() != m.predict(x).reshape(len(x), 1).tobytes()  # dropout is on


def test_classification_takes_class_indices():
    x, _ = _data()
    labels = np.arange(len(x)) % 3
    m = _model("cross_entropy", 3)
    m.train_step(x, labels)
    assert list(m.classes_) == [0, 1, 2]
    with pytest.raises(ValueError, match="class indices"):
        m.train_step(x, labels + 1)
    with pytest.raises(ValueError, match="class indices"):
        m.train_step(x, labels + 0.5)


def test_refusals():
    x, y = _data()
    with pytest.raises(ValueError, match="compile"):
        mojolearn.Sequential().linear(1).train_step(x, y)
    with pytest.raises(ValueError, match="apply_gradients"):
        _model().apply_gradients(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="before forward"):
        _model().forward(x)
    m = _model()
    m.train_step(x, y)
    with pytest.raises(ValueError, match="one a parameter"):
        m.apply_gradients(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="seed"):
        _model().train_step(x, y, seed=-1)
    with pytest.raises(ValueError):
        m.train_step(x[:, :5], y)


def test_new_optimizer_starts_from_the_parameters():
    x, y = _data()
    m = _model()
    m.train_step(x, y)
    moment = m.optimizer_m_
    m.compile(loss="mse", optimizer="sgd", lr=0.01)
    m.train_step(x, y)
    assert m.optimizer_m_ is not moment  # a new optimizer state
    assert m.n_iter_ == 0
