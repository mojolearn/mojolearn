# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential.compile's ignore_index (cross_entropy and nll) and loss="multi_margin" (p,
margin): admission and PyTorch's defaults, refusals in clear words, classes_ without the ignored label, a fit with
no ignored label equal to the fit of before, and the checkpoint round trip of the loss words. The numerics (the
label remap, the masked losses and MultiMarginLoss against float64 formulas, host versus device words) are the
native check checks/native_tests/nn_losses_ignore.mojo."""
import os

import numpy as np
import pytest

import mojolearn


def _data(n=96, d=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    labels = (np.argmax(x[:, :3], axis=1)).astype(np.int64)
    return x, labels


def _model(out=3):
    return mojolearn.Sequential(numeric_mode="identical").linear(8).tanh().linear(out)


def test_loss_words_stored_only_off_their_defaults():
    assert "loss_words" not in _model().compile(loss="cross_entropy")._options
    assert "loss_words" not in _model().compile(loss="cross_entropy", ignore_index=-100, p=1)._options
    assert tuple(_model().compile(loss="nll", ignore_index=7)._options["loss_words"]) == (7, 1, 0)
    assert tuple(_model().compile(loss="multi_margin", p=2)._options["loss_words"]) == (-100, 2, 0)


@pytest.mark.parametrize("kw, message", [
    (dict(loss="cross_entropy", ignore_index=1.5), "ignore_index must be an integer"),
    (dict(loss="cross_entropy", ignore_index=True), "ignore_index must be an integer"),
    (dict(loss="multi_margin", p=3), "p must be 1 or 2"),
    (dict(loss="multi_margin", p=2.0), "p must be the integer 1 or 2"),
    (dict(loss="multi_margin", margin="1"), "margin must be a number"),
])
def test_refusals_in_words(kw, message):
    with pytest.raises((ValueError, TypeError, RuntimeError)) as info:
        _model().compile(**kw)
    assert message in str(info.value)


@pytest.mark.parametrize("loss", ["cross_entropy", "nll"])
def test_ignored_label_is_no_class(loss):
    x, labels = _data()
    y = labels.copy()
    y[::4] = -100
    m = _model().compile(loss=loss, optimizer="sgd", lr=0.05).fit(x, y, epochs=2, batch_size=32, seed=0)
    assert list(m.classes_) == [0, 1, 2]
    assert np.isfinite(m.params_).all() and np.isfinite(m.loss_curve_).all()
    assert set(np.unique(m.predict(x))) <= {0, 1, 2}


def test_ignore_index_names_a_label_value():
    x, labels = _data()
    y = labels.copy()
    y[::5] = 7
    m = _model().compile(loss="cross_entropy", ignore_index=7).fit(x, y, epochs=1, batch_size=32, seed=0)
    assert list(m.classes_) == [0, 1, 2]
    # without it, 7 is a fourth class, which a three-output model refuses
    with pytest.raises((ValueError, RuntimeError)) as info:
        _model().compile(loss="cross_entropy", ignore_index=-100).fit(x, y, epochs=1, batch_size=32, seed=0)
    assert "4 classes" in str(info.value)


def test_no_ignored_label_trains_the_words_of_before():
    x, labels = _data()
    a = _model().compile(loss="cross_entropy").fit(x, labels, epochs=2, batch_size=32, seed=0)
    b = _model().compile(loss="cross_entropy", ignore_index=11).fit(x, labels, epochs=2, batch_size=32, seed=0)
    assert np.array_equal(a.params_.view(np.uint32), b.params_.view(np.uint32))


def test_ignored_rows_add_nothing():
    # one full batch: the ignored rows' gradient is zero, so the step equals the step on the kept rows alone
    x, labels = _data()
    y = labels.copy()
    y[::3] = -100
    keep = y != -100
    a = _model().compile(loss="cross_entropy", optimizer="sgd", lr=0.1).fit(
        x, y, epochs=1, batch_size=len(x), shuffle=False, seed=0)
    b = _model().compile(loss="cross_entropy", optimizer="sgd", lr=0.1).fit(
        np.ascontiguousarray(x[keep]), np.ascontiguousarray(y[keep]), epochs=1, batch_size=int(keep.sum()),
        shuffle=False, seed=0)
    assert np.allclose(a.params_, b.params_, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kw", [dict(), dict(p=2, margin=0.5), dict(reduction="sum")])
def test_multi_margin_fits_and_predicts_labels(kw):
    x, labels = _data()
    m = _model().compile(loss="multi_margin", optimizer="sgd", lr=0.05, **kw).fit(
        x, labels, epochs=2, batch_size=32, seed=0)
    assert np.isfinite(m.params_).all() and np.isfinite(m.loss_curve_).all()
    assert set(np.unique(m.predict(x))) <= {0, 1, 2}


def test_multi_margin_refusals():
    x, labels = _data()
    with pytest.raises((ValueError, RuntimeError)) as info:
        _model(out=1).compile(loss="multi_margin").fit(x, labels % 2, epochs=1, seed=0)
    assert "outputs" in str(info.value) or "classes" in str(info.value)
    with pytest.raises((ValueError, RuntimeError)) as info:
        _model().compile(loss="multi_margin", reduction="batchmean").fit(x, labels, epochs=1, seed=0)
    assert "batchmean" in str(info.value)


def test_loss_words_survive_a_checkpoint(tmp_path):
    x, labels = _data()
    y = labels.copy()
    y[::4] = 9
    m = _model().compile(loss="nll", ignore_index=9).fit(x, y, epochs=1, batch_size=32, seed=0)
    path = os.path.join(str(tmp_path), "m.ckpt")
    m.save_checkpoint(path)
    loaded = mojolearn.Sequential.from_checkpoint(path)
    assert tuple(loaded._options["loss_words"]) == (9, 1, 0)
