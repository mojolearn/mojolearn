# SPDX-License-Identifier: Apache-2.0
"""mojolearn.image at the Python API boundary (lane image-resample, 2026-11-29): what resize, rescale, zoom,
map_coordinates, spline_filter, spline_filter1d and resample_to_spacing admit, refuse and return. The oracles are
the scipy.ndimage documentation's printed outputs and NumPy restatements of Pillow's `precompute_coeffs`, torch's
area windows and nnU-Net's shape rule, written here. The kernels' numerical checks are native
(checks/native_tests/image_resample.mojo). The comparison with scikit-image, Pillow and SciPy themselves is run
outside the package (no such dependency here)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import image


def _a(x):
    return np.asarray(x)


# ---------------------------------------------------------------- returned objects


def test_returns_float32_array_of_the_output_shape():
    img = np.arange(48, dtype=np.float32).reshape(6, 8)
    out = image.resize(img, (3, 4))
    assert isinstance(out, mojolearn.Array)
    assert out.shape == (3, 4) and _a(out).dtype == np.float32
    # one length fewer: the channel axis is kept
    rgb = np.zeros((6, 8, 3), np.uint8)
    assert image.resize(rgb, (12, 16)).shape == (12, 16, 3)
    # more lengths: trailing axes of length 1
    assert image.resize(img, (6, 8, 2)).shape == (6, 8, 2)
    assert image.zoom(img, 0.5).shape == (3, 4)
    assert image.rescale(img, 2).shape == (12, 16)
    assert image.rescale(rgb, 0.5, channel_axis=-1).shape == (3, 4, 3)


def test_input_is_not_modified():
    img = np.random.default_rng(0).random((5, 7)).astype(np.float32)
    keep = img.copy()
    image.zoom(img, 1.5, order=3)
    image.spline_filter(img)
    np.testing.assert_array_equal(img, keep)


# ---------------------------------------------------------------- scipy documentation oracles


def test_map_coordinates_scipy_doc():
    a = np.arange(12.0).reshape((4, 3))
    np.testing.assert_allclose(_a(image.map_coordinates(a, [[0.5, 2], [0.5, 1]], order=1)), [2.0, 7.0], atol=1e-6)
    inds = np.array([[0.5, 2], [0.5, 4]])
    np.testing.assert_allclose(_a(image.map_coordinates(a, inds, order=1, cval=-33.3)), [2.0, -33.3], atol=1e-5)
    np.testing.assert_allclose(_a(image.map_coordinates(a, inds, order=1, mode="nearest")), [2.0, 8.0], atol=1e-6)


def test_order3_shift_scipy_doc():
    a = np.arange(12.0).reshape((4, 3))
    ii, jj = np.meshgrid(np.arange(4), np.arange(3), indexing="ij")
    got = _a(image.map_coordinates(a, np.stack([ii - 0.5, jj - 0.5])))
    want = [[0, 0, 0], [0, 1.362, 2.738], [0, 4.812, 6.187], [0, 8.263, 9.637]]
    np.testing.assert_allclose(got, want, atol=6e-4)


@pytest.mark.parametrize("mode,want,atol", [("constant", [0, 0, 0, 1, 2], 1e-4), ("nearest", [1, 1, 1, 1, 2], 1e-4),
                                            ("reflect", [3, 2, 1, 1, 2], 1e-4), ("wrap", [2, 3, 4, 1, 2], 0.5)])
def test_shift_modes_scipy_doc(mode, want, atol):
    b = np.array([1, 2, 3, 4, 5], np.float32)
    got = _a(image.map_coordinates(b, [[-3, -2, -1, 0, 1]], mode=mode))
    np.testing.assert_allclose(got, want, atol=atol)


# ---------------------------------------------------------------- analytic and NumPy-restated cases


def test_skimage_two_samples_to_four():
    x = np.array([0, 4], np.float32)
    np.testing.assert_array_equal(_a(image.resize(x, (4,))), [1, 1, 3, 3])
    np.testing.assert_array_equal(_a(image.resize(x, (4,), mode="edge")), [0, 1, 3, 4])


def test_skimage_integer_scaling_and_preserve_range():
    u8 = np.full((4, 4), 255, np.uint8)
    np.testing.assert_allclose(_a(image.resize(u8, (2, 2))), 1.0, atol=1e-6)
    np.testing.assert_allclose(_a(image.resize(u8, (2, 2), preserve_range=True)), 255.0, atol=1e-4)
    # order 0 keeps an integer image's values
    np.testing.assert_array_equal(_a(image.resize(u8, (8, 8), order=0)), 255.0)


def test_constant_image_stays_constant():
    img = np.full((9, 11), 7.25, np.float32)
    for kw in ({}, {"order": 3}, {"anti_aliasing": True}, {"mode": "constant", "cval": 7.25}):
        np.testing.assert_array_equal(_a(image.resize(img, (4, 5), **kw)), 7.25)


def _pil_coeffs(n_in, n_out, support, filt):
    scale = n_in / n_out
    fs = max(scale, 1.0)
    sup = support * fs
    rows = []
    for o in range(n_out):
        c = (o + 0.5) * scale
        lo = max(int(c - sup + 0.5), 0)
        hi = min(int(c + sup + 0.5), n_in)
        w = np.array([filt((x + lo - c + 0.5) / fs) for x in range(hi - lo)])
        row = np.zeros(n_in)
        row[lo:hi] = w / w.sum()
        rows.append(row)
    return np.array(rows)


def test_pil_bilinear_matches_precompute_coeffs():
    rng = np.random.default_rng(3)
    x = rng.random((10, 13)).astype(np.float32)
    tri = lambda t: max(0.0, 1.0 - abs(t))  # noqa: E731
    want = _pil_coeffs(10, 4, 1.0, tri) @ (x.astype(np.float64) @ _pil_coeffs(13, 5, 1.0, tri).T)
    got = _a(image.resize(x, (4, 5), convention="pil", resample="bilinear"))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    # Pillow's codes are accepted
    np.testing.assert_array_equal(_a(image.resize(x, (4, 5), convention="pil", resample=2)), got)


def test_area_windows():
    x = np.arange(4, dtype=np.float32)
    np.testing.assert_array_equal(_a(image.resize(x, (3,), convention="area")), [0.5, 1.5, 2.5])
    np.testing.assert_array_equal(_a(image.resize(x, (2,), convention="area")), [0.5, 2.5])


def test_zoom_identity_and_ramp():
    img = np.random.default_rng(1).random((4, 5)).astype(np.float32)
    np.testing.assert_array_equal(_a(image.zoom(img, 1)), img)
    ramp = np.arange(9, dtype=np.float32)
    np.testing.assert_array_equal(_a(image.zoom(ramp, 17 / 9, order=1, mode="nearest")), np.arange(17) * 0.5)


def test_spline_filter_interpolates():
    x = np.random.default_rng(2).random((5, 6)).astype(np.float32)
    c = _a(image.spline_filter(x))
    assert c.shape == x.shape
    ii, jj = np.meshgrid(np.arange(5), np.arange(6), indexing="ij")
    # interpolating the prefiltered coefficients without a second prefilter returns the samples
    back = _a(image.map_coordinates(c, np.stack([ii, jj]), prefilter=False, mode="mirror"))
    np.testing.assert_allclose(back, x, atol=2e-5)
    np.testing.assert_array_equal(_a(image.spline_filter1d(x, order=1)), x)
    np.testing.assert_array_equal(_a(image.spline_filter(x, order=1)), x)   # scipy's orders 0 and 1 (audit-api)


# ---------------------------------------------------------------- nnU-Net


def test_resample_to_spacing_shapes_and_labels():
    vol = np.random.default_rng(4).random((1, 8, 12, 12)).astype(np.float32)
    out = image.resample_to_spacing(vol, (4.0, 1.0, 1.0), (1.0, 1.5, 1.5), channel_axis=0)
    # int(round(old / new * n)): 32, 8, 8
    assert out.shape == (1, 32, 8, 8)
    o = _a(out)
    assert o.min() >= vol.min() - 1e-6 and o.max() <= vol.max() + 1e-6
    seg = np.zeros((1, 8, 12, 12), np.float32)
    seg[:, :, 6:, :] = 3
    lab = _a(image.resample_to_spacing(seg, (4.0, 1.0, 1.0), (1.0, 1.5, 1.5), is_seg=True, order=1,
                                       channel_axis=0))
    assert set(np.unique(lab)) <= {0.0, 3.0}
    same = _a(image.resample_to_spacing(vol, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), channel_axis=0))
    np.testing.assert_array_equal(same, vol)


def test_label_splines_follow_nnunet():
    # nnU-Net's resize_segmentation at order 3: per-label one-hot masks, largest label reaching 0.5, else 0. A
    # half-plane stays a half-plane (each mask's spline crosses 0.5 at the edge); the labels stay labels.
    seg = np.zeros((1, 6, 10, 10), np.float32)
    seg[:, :, 5:, :] = 2
    seg[:, :, :2, :] = 1
    lab = _a(image.resample_to_spacing(seg, (1.0, 1.0, 1.0), (1.0, 0.5, 0.5), is_seg=True, order=3,
                                       channel_axis=0))
    assert lab.shape == (1, 6, 20, 20)
    assert set(np.unique(lab)) <= {0.0, 1.0, 2.0}
    np.testing.assert_array_equal(lab[:, :, 12:, :], 2.0)
    np.testing.assert_array_equal(lab[:, :, :2, :], 1.0)
    # a constant label map is that label everywhere, at every order, together and separate-z
    one = np.full((1, 3, 6, 6), 4, np.int32)
    for order, order_z in ((2, 0), (5, 3), (3, 1)):
        out = _a(image.resample_to_spacing(one, (4.0, 1.0, 1.0), (1.0, 0.7, 0.7), is_seg=True, order=order,
                                           order_z=order_z, channel_axis=0))
        np.testing.assert_array_equal(out, 4.0)
    # negative labels and a gap between labels are labels too
    neg = np.zeros((5, 8), np.float32)
    neg[:, :3] = -2
    neg[:, 6:] = 7
    out = _a(image.resample_to_spacing(neg, (1.0, 1.0), (1.0, 0.5), is_seg=True, order=4))
    assert set(np.unique(out)) <= {-2.0, 0.0, 7.0}
    np.testing.assert_array_equal(out[:, :4], -2.0)
    np.testing.assert_array_equal(out[:, 13:], 7.0)


def test_pil_reducing_gap():
    rng = np.random.default_rng(5)
    x = rng.random((40, 36)).astype(np.float32)
    plain = _a(image.resize(x, (5, 4), convention="pil", resample="bilinear"))
    two = _a(image.resize(x, (5, 4), convention="pil", resample="bilinear", reducing_gap=2.0))
    assert two.shape == (5, 4)
    # a two-step resize is close to, not equal to, the one-step one (Pillow's documented trade)
    assert np.abs(two - plain).max() < 0.1
    # a gap too large to reduce anything is the one-step resize itself
    np.testing.assert_array_equal(_a(image.resize(x, (5, 4), convention="pil", resample="bilinear",
                                                  reducing_gap=100.0)), plain)
    # 'nearest' never reduces
    np.testing.assert_array_equal(_a(image.resize(x, (5, 4), convention="pil", resample="nearest", reducing_gap=2.0)),
                                  _a(image.resize(x, (5, 4), convention="pil", resample="nearest")))
    # box filter, factors 4 x 4 with the box the whole image: the reduce of a constant is the constant
    c = np.full((16, 16), 3.5, np.float32)
    np.testing.assert_allclose(_a(image.resize(c, (2, 2), convention="pil", resample="box", reducing_gap=2.0)), 3.5,
                               rtol=1e-6)


# ---------------------------------------------------------------- refusals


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
    # the label splines' own refusals come from the kernel's scan (non-integer labels; more than 65536 values)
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
