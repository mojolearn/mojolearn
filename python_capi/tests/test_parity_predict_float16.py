# SPDX-License-Identifier: Apache-2.0
"""Half-precision inference at the Python boundary: what the old package's bindings/mojolearn/tests/test_predict_float16.py
(last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 8): the `dtype=` keyword of
Sequential.predict, predict_proba, predict_labels and sliding_window_inference; the returned objects (float32 arrays
whose every value is a float16 value, their shapes), closeness to the float32 predict, the 'half' spelling, the same
bits on every call, predictions that follow new weights (a resumed fit, a new fit, load_state_dict, a new params_
array), and the refusals in words (core src/core/schema/nn_sequential.json dtype enum text, src/autograd/model.mojo
"no float16 autocast form"). The exact binary16 numerics are the native check
src/checks/native_tests/autocast_half.mojo.

`is_half` is an invariant (a value survives the round trip through float16), not a reference: no expected value is
computed with NumPy. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

Sequential = ml.Sequential


def rows(n, width, seed=0):
    return np.random.default_rng(seed).standard_normal((n, width)).astype(np.float32)


def is_half(values):
    values = np.asarray(values, dtype=np.float32)
    return np.array_equal(values.astype(np.float16).astype(np.float32), values, equal_nan=True)


def close(a, b, rtol, atol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return bool(np.all(np.abs(a - b) <= atol + rtol * np.abs(b)))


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
    net = ml.UNet(1, 1, 4, depth=1, base_channels=2, numeric_mode="identical")
    return net.compile(loss="dice_ce", optimizer="sgd", lr=0.05).fit(x, masks, epochs=1, batch_size=4, seed=0), x


def test_predict_returns_half_values_close_to_float32():
    m, x, _ = regressor()
    full = np.asarray(m.predict(x))
    half = m.predict(x, dtype="float16")
    assert isinstance(half, np.ndarray) and half.dtype == np.float32
    assert half.shape == full.shape
    assert is_half(half)
    assert close(half, full, 2e-2, 2e-2)
    # the default is the float32 predict, unchanged
    assert np.array_equal(full, m.predict(x, dtype="float32"))
    assert np.array_equal(full, m.predict(x))


def test_half_spelling_and_repeated_calls_give_the_same_bits():
    m, x, _ = regressor()
    a = np.asarray(m.predict(x, dtype="float16"))
    assert np.array_equal(a, m.predict(x, dtype="half"))
    assert np.array_equal(a, m.predict(x, None, "float16"))
    assert np.array_equal(a, m.predict(x, dtype="float16"))


def test_float32_predict_follows_new_weights():
    m, x, y = regressor(lr=0.2)
    before = np.asarray(m.predict(x))
    m.fit(x, y, epochs=2, batch_size=16, shuffle=False, seed=0, resume=True)  # in place
    twin, _, _ = regressor(lr=0.2)
    twin.load_state_dict(m.state_dict())
    resumed = np.asarray(m.predict(x))
    assert np.array_equal(resumed, twin.predict(x)) and not np.array_equal(resumed, before)
    m.load_state_dict(regressor(lr=0.2)[0].state_dict())
    assert np.array_equal(m.predict(x), before)


def test_float16_predict_follows_new_weights_after_fit_resume_and_load_state_dict():
    m, x, y = regressor(lr=0.2)  # steps large enough to move the float16 outputs
    before = np.asarray(m.predict(x, dtype="float16"))
    m.fit(x, y, epochs=2, batch_size=16, shuffle=False, seed=0, resume=True)
    twin, _, _ = regressor(lr=0.2)
    twin.load_state_dict(m.state_dict())
    resumed = np.asarray(m.predict(x, dtype="float16"))
    assert np.array_equal(resumed, twin.predict(x, dtype="float16"))
    assert not np.array_equal(resumed, before)
    m.fit(x, -y, epochs=1, batch_size=16, shuffle=False, seed=1)  # a new fit: new params_
    other, _, _ = regressor(lr=0.2)
    other.load_state_dict(m.state_dict())
    assert np.array_equal(m.predict(x, dtype="float16"), other.predict(x, dtype="float16"))
    m.load_state_dict(twin.state_dict())
    assert np.array_equal(m.predict(x, dtype="float16"), resumed)


def test_a_new_params_array_changes_both_predicts():
    """The old package's supported way to change weights: assign a new params_ array; both predicts follow it."""
    m, x, _ = regressor(lr=0.2)
    twin, _, _ = regressor(lr=0.2)
    want32 = np.asarray(twin.predict(x))
    m.params_ = np.zeros_like(np.asarray(m.params_))
    assert np.array_equal(m.predict(x), np.zeros_like(want32))
    zeros = np.asarray(m.predict(x, dtype="float16"))
    assert np.array_equal(zeros, np.zeros_like(zeros))
    m.params_ = np.array(twin.params_, copy=True)
    assert np.array_equal(m.predict(x), want32)


def test_classifier_labels_and_probabilities():
    m, x, y = classifier()
    labels = np.asarray(m.predict(x, dtype="float16"))
    assert labels.shape == (16,)
    assert set(np.unique(labels).tolist()) <= set(np.asarray(m.classes_).tolist())
    proba = np.asarray(m.predict_proba(x, dtype="float16"))
    assert proba.shape == (16, 3) and proba.dtype == np.float32
    # softmax is on autocast's float32 list: float32 probabilities of float16 logits, rows summing to one
    assert close(proba.sum(axis=1), np.ones(16), 1e-5, 0.0)
    assert close(proba, m.predict_proba(x), 0.0, 2e-2)


def test_binary_probabilities_are_both_half_values():
    m, x, _ = classifier("bce_with_logits", 2)
    proba = np.asarray(m.predict_proba(x, dtype="float16"))
    assert proba.shape == (16, 2)
    assert is_half(proba)  # p and 1 - p are both float16 values
    assert close(proba, m.predict_proba(x), 0.0, 2e-2)


def test_segmentation_logits_and_sliding_window():
    net, x = unet()
    assert is_half(net.predict(x, dtype="float16"))
    volume = rows(1, 64, 3).reshape(1, 1, 8, 8)
    full = np.asarray(net.sliding_window_inference(volume, overlap=0.5, mode="gaussian", mirror_axes=(0, 1)))
    half = np.asarray(net.sliding_window_inference(volume, overlap=0.5, mode="gaussian", mirror_axes=(0, 1),
                                                   dtype="float16"))
    assert half.shape == full.shape and is_half(half)
    assert close(half, full, 2e-2, 2e-2)
    assert np.array_equal(half, net.sliding_window_inference(volume, overlap=0.5, mode="gaussian",
                                                             mirror_axes=(0, 1), dtype="half"))


def test_segmentation_labels():
    net, x = unet()
    labels = np.asarray(net.predict_labels(x.reshape(4, 1, 4, 4), dtype="float16"))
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
