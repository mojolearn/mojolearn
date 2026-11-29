# SPDX-License-Identifier: Apache-2.0
"""Public boundary of lane fp16-infer-1 (2026-11-29): `Sequential.predict_autocast`, fp16 autocast inference.
Admission and refusals in clear words, the returned objects (dtype, shape, every float value a float16 value), the
three methods, and closeness to the float32 predict. The numerics (exact binary16 results worked by hand, host
against device words) are checked natively (checks/native_tests/autocast_half.mojo)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import Sequential


def rows(n, width, seed=0):
    return np.random.default_rng(seed).standard_normal((n, width)).astype(np.float32)


def is_half(values):
    values = np.asarray(values, dtype=np.float32)
    return np.array_equal(values.astype(np.float16).astype(np.float32), values, equal_nan=True)


def regressor():
    x = rows(16, 16)
    y = np.linspace(-1, 1, 16, dtype=np.float32)
    m = Sequential(numeric_mode="identical", input_shape=(2, 8)).conv1d(4, 3, padding=1).leaky_relu()
    m = m.avg_pool1d(2).flatten().linear(1).compile(loss="mse", optimizer="sgd", lr=0.01)
    return m.fit(x, y, epochs=1, batch_size=16, shuffle=False, seed=0), x


def classifier():
    x = rows(16, 6, 1)
    y = np.arange(16) % 3
    m = Sequential(numeric_mode="identical", input_shape=(6,)).linear(8).relu().layer_norm().linear(3)
    m = m.compile(loss="cross_entropy", optimizer="sgd", lr=0.05)
    return m.fit(x, y, epochs=1, batch_size=16, shuffle=False, seed=0), x, y


def test_predict_returns_half_values_close_to_float32():
    m, x = regressor()
    half = m.predict_autocast(x)
    full = m.predict(x)
    assert isinstance(half, np.ndarray) and half.dtype == np.float32
    assert half.shape == full.shape
    assert is_half(half)
    np.testing.assert_allclose(half, full, rtol=2e-2, atol=2e-2)


def test_default_dtype_and_half_spelling_agree():
    m, x = regressor()
    a = m.predict_autocast(x)
    assert np.array_equal(a, m.predict_autocast(x, "float16"))
    assert np.array_equal(a, m.predict_autocast(x, dtype="half", method="predict"))
    assert np.array_equal(a, m.predict_autocast(x))  # the same bits again


def test_classifier_labels_and_probabilities():
    m, x, y = classifier()
    labels = m.predict_autocast(x)
    assert labels.shape == (16,)
    assert set(np.unique(labels)) <= set(m.classes_)
    proba = m.predict_autocast(x, method="predict_proba")
    assert proba.shape == (16, 3) and proba.dtype == np.float32
    # softmax is on autocast's float32 list: float32 probabilities of float16 logits, rows summing to one
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(proba, m.predict_proba(x), atol=2e-2)


def test_segmentation_labels():
    x = rows(4, 16, 2)
    masks = (x > 0).astype(np.float32)
    net = mojolearn.UNet(1, 1, 4, depth=1, base_channels=2, numeric_mode="identical")
    net = net.compile(loss="dice_ce", optimizer="sgd", lr=0.05).fit(x, masks, epochs=1, batch_size=4, seed=0)
    logits = net.predict_autocast(x)
    assert is_half(logits)
    labels = net.predict_autocast(x, method="predict_labels")
    assert labels.dtype == np.int32 and labels.shape == (4, 4, 4)


def test_refusals_in_words():
    m, x = regressor()
    with pytest.raises(ValueError, match="dtype must be 'float16'"):
        m.predict_autocast(x, dtype="bfloat16")
    with pytest.raises(ValueError, match="dtype must be 'float16'"):
        m.predict_autocast(x, dtype="float32")
    with pytest.raises(ValueError, match="method must be"):
        m.predict_autocast(x, method="transform")
    with pytest.raises(TypeError):
        m.predict_autocast(x, method=1)
    with pytest.raises(TypeError):
        m.predict_autocast(x, dtype=np.float16)  # a NumPy type object is not a native input type


def test_layer_without_autocast_form_is_refused():
    x = rows(8, 32, 3)
    m = Sequential(numeric_mode="identical", input_shape=(8, 4)).linear(4).rms_norm().flatten().linear(1)
    m = m.compile(loss="mse", optimizer="sgd", lr=0.01)
    m = m.fit(x, np.zeros(8, dtype=np.float32), epochs=1, batch_size=8, shuffle=False, seed=0)
    with pytest.raises(ValueError, match="no float16 autocast form"):
        m.predict_autocast(x)
    m.predict(x)  # the float32 predict is unchanged


def test_unfitted_model_is_refused():
    m = Sequential(input_shape=(4,)).linear(1)
    with pytest.raises(ValueError, match="fit"):
        m.predict_autocast(np.zeros((2, 4), dtype=np.float32))
