# SPDX-License-Identifier: Apache-2.0
"""Public boundary of half-precision inference (lanes fp16-infer-1, fp16-infer-2; 2026-11-29): the `dtype=` keyword
of `Sequential.predict`, `predict_proba`, the label predict (`medimage.predict_labels`) and
`sliding_window_inference`. Admission and refusals in clear words, the returned objects (dtype, shape, every float
value a float16 value), closeness to the float32 predict, and the weights kept with the model (lane fp16-storage-1:
the float32 weights too): the same bits on every later call, `params_` read-only from the first predict, and new
weights after a fit, a resumed fit, load_state_dict or a new params_ array. The numerics (exact binary16 results worked by hand, host against device words)
are checked natively (checks/native_tests/autocast_half.mojo)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import Sequential


def rows(n, width, seed=0):
    return np.random.default_rng(seed).standard_normal((n, width)).astype(np.float32)


def is_half(values):
    values = np.asarray(values, dtype=np.float32)
    return np.array_equal(values.astype(np.float16).astype(np.float32), values, equal_nan=True)


def regressor(lr=0.01):
    x = rows(16, 16)
    y = np.linspace(-1, 1, 16, dtype=np.float32)
    m = Sequential(numeric_mode="identical", input_shape=(2, 8)).conv1d(4, 3, padding=1).leaky_relu()
    m = m.avg_pool1d(2).flatten().linear(1).compile(loss="mse", optimizer="sgd", lr=lr)
    return m.fit(x, y, epochs=1, batch_size=16, shuffle=False, seed=0), x, y


def classifier(loss="cross_entropy", classes=3):
    x = rows(16, 6, 1)
    y = np.arange(16) % classes
    m = Sequential(numeric_mode="identical", input_shape=(6,)).linear(8).relu().linear(3 if classes > 2 else 1)
    m = m.compile(loss=loss, optimizer="sgd", lr=0.05)
    return m.fit(x, y, epochs=1, batch_size=16, shuffle=False, seed=0), x, y


def unet():
    x = rows(4, 16, 2)
    masks = (x > 0).astype(np.float32)
    net = mojolearn.UNet(1, 1, 4, depth=1, base_channels=2, numeric_mode="identical")
    return net.compile(loss="dice_ce", optimizer="sgd", lr=0.05).fit(x, masks, epochs=1, batch_size=4, seed=0), x


def test_predict_returns_half_values_close_to_float32():
    m, x, _ = regressor()
    full = m.predict(x)
    half = m.predict(x, dtype="float16")
    assert isinstance(half, np.ndarray) and half.dtype == np.float32
    assert half.shape == full.shape
    assert is_half(half)
    np.testing.assert_allclose(half, full, rtol=2e-2, atol=2e-2)
    # the default is the float32 predict, unchanged
    assert np.array_equal(full, m.predict(x, dtype="float32"))
    assert np.array_equal(full, m.predict(x))


def test_half_spelling_and_the_kept_weights_give_the_same_bits():
    m, x, _ = regressor()
    a = m.predict(x, dtype="float16")  # builds the float16 weights
    assert np.array_equal(a, m.predict(x, dtype="half"))  # reads the kept ones
    assert np.array_equal(a, m.predict(x, None, "float16"))
    assert np.array_equal(a, m.predict(x, dtype="float16"))


def test_params_are_read_only_after_the_first_predict():
    # lane fp16-storage-1: the float32 weights are kept too, so any predict marks params_ read-only
    m, x, _ = regressor()
    assert m.params_.flags.writeable  # a fit alone changes nothing
    full = m.predict(x)
    assert not m.params_.flags.writeable
    with pytest.raises(ValueError):
        m.params_[0] = 1.0  # an in-place edit cannot leave the kept float32 weights stale
    assert np.array_equal(full, m.predict(x))  # the kept float32 weights give the same bits
    m.predict(x, dtype="float16")
    assert not m.params_.flags.writeable
    with pytest.raises(ValueError):
        m.params_[0] = 1.0  # nor the kept float16 weights


def test_float32_predict_follows_new_weights():
    m, x, y = regressor(lr=0.2)
    before = m.predict(x)
    m.fit(x, y, epochs=2, batch_size=16, shuffle=False, seed=0, resume=True)  # in place
    twin, _, _ = regressor(lr=0.2)
    twin.load_state_dict(m.state_dict())
    resumed = m.predict(x)
    assert np.array_equal(resumed, twin.predict(x)) and not np.array_equal(resumed, before)
    m.load_state_dict(regressor(lr=0.2)[0].state_dict())
    assert np.array_equal(m.predict(x), before)
    m.params_ = np.zeros_like(m.params_)  # a new params_ array: the supported way to change weights
    assert np.array_equal(m.predict(x), np.zeros_like(before))
    m.params_.flags.writeable = True
    m.params_[:] = twin.params_  # made writeable again and edited: the next predict sees it
    assert np.array_equal(m.predict(x), resumed)


def test_new_weights_after_fit_resume_and_load_state_dict():
    m, x, y = regressor(lr=0.2)  # steps large enough to move the float16 outputs
    before = m.predict(x, dtype="float16")
    # a resumed fit writes params_ in place: the next float16 predict uses the new weights
    m.fit(x, y, epochs=2, batch_size=16, shuffle=False, seed=0, resume=True)
    twin, _, _ = regressor(lr=0.2)
    twin.load_state_dict(m.state_dict())
    resumed = m.predict(x, dtype="float16")
    assert np.array_equal(resumed, twin.predict(x, dtype="float16"))
    assert not np.array_equal(resumed, before)
    # a new fit: new params_
    m.fit(x, -y, epochs=1, batch_size=16, shuffle=False, seed=1)
    other, _, _ = regressor(lr=0.2)
    other.load_state_dict(m.state_dict())
    assert np.array_equal(m.predict(x, dtype="float16"), other.predict(x, dtype="float16"))
    # load_state_dict of other weights: the float16 predict follows them
    m.load_state_dict(twin.state_dict())
    assert np.array_equal(m.predict(x, dtype="float16"), resumed)
    # a new params_ array assigned by the user, and one made writeable again and edited
    m.params_ = np.zeros_like(m.params_)
    zeros = m.predict(x, dtype="float16")
    assert np.array_equal(zeros, np.zeros_like(zeros))
    m.params_.flags.writeable = True
    m.params_[:] = twin.params_
    assert np.array_equal(m.predict(x, dtype="float16"), resumed)


def test_classifier_labels_and_probabilities():
    m, x, y = classifier()
    labels = m.predict(x, dtype="float16")
    assert labels.shape == (16,)
    assert set(np.unique(labels)) <= set(m.classes_)
    proba = m.predict_proba(x, dtype="float16")
    assert proba.shape == (16, 3) and proba.dtype == np.float32
    # softmax is on autocast's float32 list: float32 probabilities of float16 logits, rows summing to one
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(proba, m.predict_proba(x), atol=2e-2)


def test_binary_probabilities_are_both_half_values():
    m, x, _ = classifier("bce_with_logits", 2)
    proba = m.predict_proba(x, dtype="float16")
    assert proba.shape == (16, 2)
    assert is_half(proba)  # p and 1 - p are both float16 values
    np.testing.assert_allclose(proba, m.predict_proba(x), atol=2e-2)


def test_segmentation_logits_and_sliding_window():
    net, x = unet()
    logits = net.predict(x, dtype="float16")
    assert is_half(logits)
    volume = rows(1, 64, 3).reshape(1, 1, 8, 8)
    full = net.sliding_window_inference(volume, overlap=0.5, mode="gaussian", mirror_axes=(0, 1))
    half = net.sliding_window_inference(volume, overlap=0.5, mode="gaussian", mirror_axes=(0, 1), dtype="float16")
    assert half.shape == full.shape and is_half(half)
    np.testing.assert_allclose(half, full, rtol=2e-2, atol=2e-2)
    assert np.array_equal(half, net.sliding_window_inference(volume, overlap=0.5, mode="gaussian",
                                                             mirror_axes=(0, 1), dtype="half"))


def test_segmentation_labels():
    # mojolearn.adapters.medimage is the optional [medimage] extra: importing it refuses without nibabel and pydicom
    # (_optional.refuse_missing), so only this test needs them; the rest of the file runs without
    pytest.importorskip("nibabel")
    pytest.importorskip("pydicom")
    from mojolearn.adapters import medimage

    net, x = unet()
    labels = medimage.predict_labels(net, x.reshape(4, 1, 4, 4), dtype="float16")
    assert labels.dtype == np.int32 and labels.shape == (4, 4, 4)
    assert np.array_equal(labels, np.zeros((4, 4, 4), dtype=np.int32))  # one class channel: label 0 everywhere


def test_refusals_in_words():
    m, x, _ = regressor()
    with pytest.raises(ValueError, match="dtype must be 'float32' or 'float16'"):
        m.predict(x, dtype="bfloat16")
    with pytest.raises(ValueError, match="dtype must be 'float32' or 'float16'"):
        m.predict_proba(x, dtype="float64")
    with pytest.raises(Exception):
        m.predict(x, dtype=np.float16)  # a NumPy type object is not a native input type
    with pytest.raises(AttributeError):
        m.predict_autocast  # one way to ask: the keyword


def test_layer_without_float16_form_is_refused():
    x = rows(8, 32, 3)
    m = Sequential(numeric_mode="identical", input_shape=(8, 4)).linear(4).rms_norm().flatten().linear(1)
    m = m.compile(loss="mse", optimizer="sgd", lr=0.01)
    m = m.fit(x, np.zeros(8, dtype=np.float32), epochs=1, batch_size=8, shuffle=False, seed=0)
    with pytest.raises(ValueError, match="no float16 autocast form"):
        m.predict(x, dtype="float16")
    m.predict(x)  # the float32 predict is unchanged


def test_unfitted_model_is_refused():
    m = Sequential(input_shape=(4,)).linear(1)
    with pytest.raises(ValueError, match="fit"):
        m.predict(np.zeros((2, 4), dtype=np.float32), dtype="float16")
