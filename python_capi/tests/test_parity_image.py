# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): `mojolearn.image` at the Python boundary as the old test_image_resample.py checked it
(bindings/mojolearn/tests/ at e8b04101e1^): returned dtype and shapes (the channel axis kept, trailing unit axes),
the caller's input untouched, integer images and preserve_range, Pillow's resample codes and reducing_gap, the
nnU-Net shape rule and the identity spacing, spline_filter orders 0 and 1, every refusal with its class, and no
Python callback. The scipy documentation oracles, analytic cases, label splines and Pillow coefficients are checked
natively (src/checks/native_tests/image_resample.mojo, oracle_image.mojo, x_image_door_rules_run.mojo). Expected
values are the old test's literals.

PARALLEL PLAN: independent tests (own inputs): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

image = ml.image


def _a(x):
    return np.asarray(x)


def test_returns_float32_array_of_the_output_shape():
    img = np.arange(48, dtype=np.float32).reshape(6, 8)
    out = image.resize(img, (3, 4))
    assert _a(out).shape == (3, 4) and _a(out).dtype == np.float32
    rgb = np.zeros((6, 8, 3), np.uint8)
    assert _a(image.resize(rgb, (12, 16))).shape == (12, 16, 3)
    assert _a(image.resize(img, (6, 8, 2))).shape == (6, 8, 2)
    assert _a(image.zoom(img, 0.5)).shape == (3, 4)
    assert _a(image.rescale(img, 2)).shape == (12, 16)
    assert _a(image.rescale(rgb, 0.5, channel_axis=-1)).shape == (3, 4, 3)


def test_input_is_not_modified():
    img = np.random.default_rng(0).random((5, 7)).astype(np.float32)
    keep = img.copy()
    image.zoom(img, 1.5, order=3)
    image.spline_filter(img)
    np.testing.assert_array_equal(img, keep)


def test_skimage_integer_scaling_and_preserve_range():
    u8 = np.full((4, 4), 255, np.uint8)
    np.testing.assert_allclose(_a(image.resize(u8, (2, 2))), 1.0, atol=1e-6)
    np.testing.assert_allclose(_a(image.resize(u8, (2, 2), preserve_range=True)), 255.0, atol=1e-4)
    np.testing.assert_array_equal(_a(image.resize(u8, (8, 8), order=0)), 255.0)


def test_pil_resample_code_is_its_name():
    x = np.random.default_rng(3).random((10, 13)).astype(np.float32)
    np.testing.assert_array_equal(_a(image.resize(x, (4, 5), convention="pil", resample=2)),
                                  _a(image.resize(x, (4, 5), convention="pil", resample="bilinear")))


def test_zoom_ramp_nearest():
    ramp = np.arange(9, dtype=np.float32)
    np.testing.assert_array_equal(_a(image.zoom(ramp, 17 / 9, order=1, mode="nearest")),
                                  np.arange(17, dtype=np.float32) * np.float32(0.5))


def test_spline_filter_orders_zero_and_one_are_the_identity():
    x = np.random.default_rng(2).random((5, 6)).astype(np.float32)
    assert _a(image.spline_filter(x)).shape == x.shape
    np.testing.assert_array_equal(_a(image.spline_filter1d(x, order=1)), x)
    np.testing.assert_array_equal(_a(image.spline_filter(x, order=1)), x)


def test_resample_to_spacing_shapes_and_identity():
    vol = np.random.default_rng(4).random((1, 8, 12, 12)).astype(np.float32)
    out = _a(image.resample_to_spacing(vol, (4.0, 1.0, 1.0), (1.0, 1.5, 1.5), channel_axis=0))
    assert out.shape == (1, 32, 8, 8)  # int(round(old / new * n))
    assert out.min() >= vol.min() - 1e-6 and out.max() <= vol.max() + 1e-6
    same = _a(image.resample_to_spacing(vol, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), channel_axis=0))
    np.testing.assert_array_equal(same, vol)


def test_pil_reducing_gap():
    x = np.random.default_rng(5).random((40, 36)).astype(np.float32)
    plain = _a(image.resize(x, (5, 4), convention="pil", resample="bilinear"))
    two = _a(image.resize(x, (5, 4), convention="pil", resample="bilinear", reducing_gap=2.0))
    assert two.shape == (5, 4) and np.abs(two - plain).max() < 0.1
    np.testing.assert_array_equal(_a(image.resize(x, (5, 4), convention="pil", resample="bilinear",
                                                  reducing_gap=100.0)), plain)
    np.testing.assert_array_equal(_a(image.resize(x, (5, 4), convention="pil", resample="nearest", reducing_gap=2.0)),
                                  _a(image.resize(x, (5, 4), convention="pil", resample="nearest")))
    c = np.full((16, 16), 3.5, np.float32)
    np.testing.assert_allclose(_a(image.resize(c, (2, 2), convention="pil", resample="box", reducing_gap=2.0)), 3.5,
                               rtol=1e-6)


@pytest.mark.parametrize("call,exc", [
    (lambda: image.resize(np.zeros((4, 4, 4)), (2,)), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), order=6), ValueError),
    (lambda: image.resize(np.zeros((4, 4), bool), (2, 2), order=1), ValueError),
    (lambda: image.resize(np.zeros((4, 4), bool), (2, 2), anti_aliasing=True), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), mode="bogus"), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), convention="cv2"), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), convention="pil", order=1), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), convention="pil", reducing_gap=0.5), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), reducing_gap=2.0), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), resample="bilinear"), ValueError),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), anti_aliasing=True, anti_aliasing_sigma=-1), ValueError),
    (lambda: image.resize(np.zeros((0, 4)), (2, 2)), ValueError),
    (lambda: image.zoom(np.zeros((4, 4)), 2, order=7), RuntimeError),
    (lambda: image.zoom(np.zeros((4, 4)), 2, mode="bogus"), RuntimeError),
    (lambda: image.zoom(np.zeros((4, 4)), (2, 2, 2)), RuntimeError),
    (lambda: image.zoom(np.zeros((4, 4)), 2, output=np.zeros((8, 8))), ValueError),
    (lambda: image.map_coordinates(np.zeros((4, 4)), [[1.0]]), RuntimeError),
    (lambda: image.spline_filter(np.zeros(4), order=6), RuntimeError),
    (lambda: image.spline_filter1d(np.zeros(4), axis=3), ValueError),
    (lambda: image.resample_to_spacing(np.zeros((4, 4, 4)), (1, 1), (1, 1, 1)), RuntimeError),
    (lambda: image.resample_to_spacing(np.zeros((4, 4, 4)), (1, 1, 1), (2, 2, 2), is_seg=True, order=6), ValueError),
    (lambda: image.resample_to_spacing(np.full((4, 4, 4), 0.5), (1, 1, 1), (2, 2, 2), is_seg=True, order=3),
     (ValueError, RuntimeError)),
    (lambda: image.resample_to_spacing(np.array([[[0.0, 1e6]]]), (1, 1, 1), (1, 0.5, 0.5), is_seg=True, order=2),
     (ValueError, RuntimeError)),
    (lambda: image.resize(np.zeros((4, 4)), (2, 2), device="tpu"), ValueError),
])
def test_refusals(call, exc):
    with pytest.raises(exc):
        call()


def test_no_python_callback_is_accepted():
    with pytest.raises(TypeError):
        image.zoom(np.zeros((4, 4)), lambda: 2)
