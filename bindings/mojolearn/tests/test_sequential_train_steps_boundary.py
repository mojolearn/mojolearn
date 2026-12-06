# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential.train_steps and of the training session (on a device the parameters and the
optimizer buffers stay on the device between steps, and the model's fields are written back when they are read):
what train_steps accepts, returns and refuses, and that every read of the model after steps (params_, the optimizer
buffers, state_dict, a checkpoint, a pickled copy, digest_, predict, fit with resume=True) sees the last steps. The
words are the train_step loop's and fit's: the verify lane sequence-composed-train-steps asserts it by digest on
every device. No reference is computed here; only results of the library's own calls are compared with each other."""
import copy
import pickle

import numpy as np
import pytest

import mojolearn


def _data(steps=3, batch=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((steps, batch, 6)).astype(np.float32)
    y = rng.standard_normal((steps, batch, 1)).astype(np.float32)
    return x, y


def _model(loss="mse", out=1, optimizer="adam"):
    return mojolearn.Sequential().linear(8).relu().linear(out).compile(loss=loss, optimizer=optimizer, lr=0.01)


def test_train_steps_is_the_train_step_loop():
    x, y = _data()
    stacked = _model()
    losses = stacked.train_steps(x, y, seed=2)
    assert isinstance(losses, np.ndarray) and losses.dtype == np.float32 and losses.shape == (3,)
    looped = _model()
    loop = [looped.train_step(x[k], y[k], seed=2) for k in range(3)]
    assert [float(v) for v in losses] == loop
    assert stacked.params_.tobytes() == looped.params_.tobytes()
    assert stacked.optimizer_m_.tobytes() == looped.optimizer_m_.tobytes()
    assert stacked.optimizer_v_.tobytes() == looped.optimizer_v_.tobytes()


def test_train_steps_is_the_batches_of_fit():
    x, y = _data()
    stacked = _model()
    stacked.train_steps(x, y, seed=4)
    fitted = _model().fit(x.reshape(-1, 6), y.reshape(-1, 1), epochs=1, batch_size=8, shuffle=False, seed=4)
    assert stacked.params_.tobytes() == fitted.params_.tobytes()
    assert stacked.n_iter_ == 0  # a step ends no epoch


def test_reads_after_steps_see_the_last_steps(tmp_path):
    x, y = _data()
    m = _model()
    m.train_steps(x[:2], y[:2])
    m.train_step(x[2], y[2])
    reference = _model()
    reference.train_steps(x, y)
    expected = reference.params_.tobytes()
    assert m.params_.tobytes() == expected
    m.train_step(x[0], y[0])
    reference.train_step(x[0], y[0])
    # state_dict is in torch's layouts (98234a70a3: a Linear weight is (out, in)), not params_' order, so the
    # steps' model is compared with the reference's own state_dict, tensor by tensor (lane tfix2-misc: the
    # concatenation against params_ differed in the transposed weights, not in the values the steps wrote)
    mine, theirs = m.state_dict(), reference.state_dict()
    assert list(mine) == list(theirs)
    assert all(np.asarray(mine[k]).tobytes() == np.asarray(theirs[k]).tobytes() for k in mine)
    m.train_step(x[1], y[1])
    reference.train_step(x[1], y[1])
    path = tmp_path / "steps.ckpt"
    m.save_checkpoint(path)
    assert mojolearn.Sequential.from_checkpoint(path).params_.tobytes() == reference.params_.tobytes()
    m.train_step(x[2], y[2])
    reference.train_step(x[2], y[2])
    assert pickle.loads(pickle.dumps(m)).params_.tobytes() == reference.params_.tobytes()
    m.train_step(x[0], y[0])
    reference.train_step(x[0], y[0])
    assert copy.deepcopy(m).optimizer_v_.tobytes() == reference.optimizer_v_.tobytes()
    m.train_step(x[1], y[1])
    reference.train_step(x[1], y[1])
    assert m.predict(x[0]).tobytes() == reference.predict(x[0]).tobytes()


def test_evaluate_between_steps_changes_nothing():
    x, y = _data()
    m = _model()
    m.train_steps(x[:2], y[:2])
    loss = m.evaluate(x[2], y[2])
    assert isinstance(loss, float)
    m.train_step(x[2], y[2])
    reference = _model()
    reference.train_steps(x, y)
    assert m.params_.tobytes() == reference.params_.tobytes()


def test_fit_resumes_after_steps():
    x, y = _data()
    m = _model()
    m.train_steps(x, y)
    m.fit(x.reshape(-1, 6), y.reshape(-1, 1), epochs=1, batch_size=8, shuffle=False, resume=True)
    reference = _model()
    reference.train_steps(x, y)
    reference.params_  # the reference is read before its fit, the model was not: the same words either way
    reference.fit(x.reshape(-1, 6), y.reshape(-1, 1), epochs=1, batch_size=8, shuffle=False, resume=True)
    assert m.params_.tobytes() == reference.params_.tobytes()
    assert m.n_iter_ == 1


def test_assigning_params_after_steps():
    x, y = _data()
    m = _model()
    m.train_steps(x, y)
    replacement = np.zeros_like(m.params_)
    m.params_ = replacement
    assert m.params_ is replacement
    before = replacement.copy()
    m.train_step(x[0], y[0])  # trains from the assigned parameters, in the assigned array
    assert m.params_ is replacement
    assert replacement.tobytes() != before.tobytes()


def test_digest_reads_the_last_steps():
    x, y = _data()
    m = _model()
    m.train_steps(x, y)
    first = m.digest_
    reference = _model()
    reference.train_steps(x, y)
    reference.params_
    assert first == reference.digest_


def test_fields_before_training():
    m = _model()
    assert not hasattr(m, "params_")
    with pytest.raises(AttributeError):
        m.optimizer_m_


def test_train_steps_refusals():
    x, y = _data()
    with pytest.raises(ValueError, match="compile"):
        mojolearn.Sequential().linear(1).train_steps(x, y)
    with pytest.raises(ValueError, match="steps"):
        _model().train_steps(x[0], y[0])  # one batch is not stacked
    with pytest.raises(ValueError, match="steps"):
        _model().train_steps(x, y[:2])  # a different number of batches
    with pytest.raises(ValueError, match="seed"):
        _model().train_steps(x, y, seed=-1)


def test_train_steps_classification_takes_class_indices():
    x, _ = _data()
    labels = (np.arange(24) % 3).reshape(3, 8)
    m = _model("cross_entropy", 3)
    losses = m.train_steps(x, labels)
    assert losses.shape == (3,)
    assert list(m.classes_) == [0, 1, 2]
