# SPDX-License-Identifier: Apache-2.0
"""mojolearn.medimg segmentation metrics at the Python API boundary (lane nf-medimg, 2026-12-01): what
compute_dice, compute_iou, get_confusion_matrix, compute_confusion_matrix_metric, compute_volume_similarity,
compute_hausdorff_distance and compute_average_surface_distance admit, refuse and return. The oracles are NumPy
restatements of MONAI's formulas written here (the counts, the rates, the surface as a mask minus its face-cross
erosion, brute-force nearest-surface distances). The kernels' numerical checks are native
(medimg/checks/seg_suite.mojo). The comparison with MONAI itself is run outside the package."""
import numpy as np
import pytest

import mojolearn
from mojolearn import medimg


def _a(x):
    return np.asarray(x)


def _onehot(labels, classes):
    eye = np.eye(classes, dtype=np.float32)
    return np.ascontiguousarray(np.moveaxis(eye[labels], -1, 1))


def _counts(p, y):
    tp = (p * y).reshape(p.shape[0], p.shape[1], -1).sum(-1)
    fp = (p * (1 - y)).reshape(p.shape[0], p.shape[1], -1).sum(-1)
    fn = ((1 - p) * y).reshape(p.shape[0], p.shape[1], -1).sum(-1)
    tn = ((1 - p) * (1 - y)).reshape(p.shape[0], p.shape[1], -1).sum(-1)
    return tp, fp, tn, fn


def _edges(mask):
    """The mask minus its scipy binary_erosion with the face cross and border value 0."""
    m = mask.astype(bool)
    pad = np.pad(m, 1, constant_values=False)
    inner = pad.copy()
    for ax in range(m.ndim):
        inner &= np.roll(pad, 1, axis=ax) & np.roll(pad, -1, axis=ax)
    sl = tuple(slice(1, -1) for _ in range(m.ndim))
    return m & ~inner[sl]


def _directed(src, dst, spacing):
    a = np.argwhere(_edges(src)) * np.asarray(spacing)
    b = np.argwhere(_edges(dst)) * np.asarray(spacing)
    if len(a) == 0:
        return np.full(len(b), np.inf) if len(b) else np.zeros(0)
    if len(b) == 0:
        return np.full(len(a), np.inf)
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return d.min(1)


@pytest.fixture
def pair():
    rng = np.random.default_rng(0)
    y = _onehot(rng.integers(0, 3, size=(2, 9, 8)), 3)
    p = _onehot(rng.integers(0, 3, size=(2, 9, 8)), 3)
    return p, y


# ---------------------------------------------------------------- returned objects and counts


def test_returns_float32_batch_by_channel(pair):
    p, y = pair
    out = medimg.compute_dice(p, y)
    assert isinstance(out, mojolearn.Array)
    assert out.shape == (2, 3) and _a(out).dtype == np.float32
    assert medimg.compute_dice(p, y, include_background=False).shape == (2, 2)
    assert medimg.get_confusion_matrix(p, y).shape == (2, 3, 4)


def test_confusion_counts_and_dice_iou(pair):
    p, y = pair
    tp, fp, tn, fn = _counts(p, y)
    cm = _a(medimg.get_confusion_matrix(p, y))
    np.testing.assert_array_equal(cm, np.stack([tp, fp, tn, fn], -1).astype(np.float32))
    np.testing.assert_allclose(_a(medimg.compute_dice(p, y)), 2 * tp / (2 * tp + fp + fn), rtol=1e-6)
    np.testing.assert_allclose(_a(medimg.compute_iou(p, y)), tp / (tp + fp + fn), rtol=1e-6)
    np.testing.assert_allclose(_a(medimg.compute_volume_similarity(p, y)),
                               2 * ((tp + fp) - (tp + fn)) / ((tp + fp) + (tp + fn)), rtol=1e-6, atol=1e-7)


def test_empty_rules():
    y = np.zeros((1, 2, 4, 4), np.float32)
    p = np.zeros_like(y)
    p[0, 1, 0, 0] = 1
    assert np.isnan(_a(medimg.compute_dice(y, y))[0, 1])
    assert _a(medimg.compute_dice(y, y, ignore_empty=False))[0, 1] == 1.0
    assert _a(medimg.compute_dice(p, y, ignore_empty=False))[0, 1] == 0.0
    assert _a(medimg.compute_iou(y, y, ignore_empty=False))[0, 1] == 1.0
    assert np.isnan(_a(medimg.compute_volume_similarity(y, y))[0, 1])


def test_confusion_matrix_metric_formulas():
    tp, fp, tn, fn = 8.0, 2.0, 85.0, 5.0
    cm = np.array([[[tp, fp, tn, fn]]], np.float32)
    want = {
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "precision": tp / (tp + fp),
        "NPV": tn / (tn + fn), "miss rate": fn / (fn + tp), "fall_out": fp / (fp + tn),
        "fdr": fp / (fp + tp), "for": fn / (fn + tn), "threat score": tp / (tp + fn + fp),
        "accuracy": (tp + tn) / (tp + fp + tn + fn), "f1": 2 * tp / (2 * tp + fn + fp),
        "balanced accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        "mcc": (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
        "informedness": tp / (tp + fn) + tn / (tn + fp) - 1,
    }
    for name, value in want.items():
        np.testing.assert_allclose(_a(medimg.compute_confusion_matrix_metric(name, cm)), [[value]], rtol=2e-6)
    zero = np.zeros((1, 4), np.float32)
    assert np.isnan(_a(medimg.compute_confusion_matrix_metric("sensitivity", zero))[0])
    with pytest.raises(NotImplementedError):
        medimg.compute_confusion_matrix_metric("auc", cm)
    with pytest.raises(ValueError):
        medimg.compute_confusion_matrix_metric("tpr", np.zeros((2, 3), np.float32))



def test_confusion_matrix_metric_device_keywords():
    # device= and numeric_mode= (lane cov-nf-d, 2026-12-01): the host column gives the same words as the default
    # device; an unknown device word is refused; an empty table gives an empty result
    cm = np.array([[[8.0, 2.0, 85.0, 5.0], [0.0, 0.0, 3.0, 1.0]]], np.float32)
    here = _a(medimg.compute_confusion_matrix_metric("mcc", cm))
    host = _a(medimg.compute_confusion_matrix_metric("mcc", cm, device="cpu"))
    assert here.shape == (1, 2) and here.tobytes() == host.tobytes()
    with pytest.raises(ValueError):
        medimg.compute_confusion_matrix_metric("tpr", cm, device="tpu")
    assert _a(medimg.compute_confusion_matrix_metric("tpr", np.zeros((0, 4), np.float32))).shape == (0,)


# ---------------------------------------------------------------- surface distances


def _square(shape, lo, hi):
    y = np.zeros((1, 2) + shape, np.float32)
    y[(0, 1) + tuple(slice(a, b) for a, b in zip(lo, hi))] = 1
    y[0, 0] = 1 - y[0, 1]
    return y


def test_hausdorff_of_shifted_squares():
    y = _square((16, 16), (4, 4), (10, 10))
    p = _square((16, 16), (4, 7), (10, 13))
    hd = _a(medimg.compute_hausdorff_distance(p, y))
    assert hd.shape == (1, 1)
    assert hd[0, 0] == pytest.approx(3.0)
    assert _a(medimg.compute_hausdorff_distance(p, y, spacing=(1.0, 0.5)))[0, 0] == pytest.approx(1.5)


def test_hausdorff_percentile_and_average_match_brute_force():
    rng = np.random.default_rng(3)
    lab_p = (rng.random((1, 7, 6, 5)) > 0.5).astype(np.int64)
    lab_y = (rng.random((1, 7, 6, 5)) > 0.5).astype(np.int64)
    p, y = _onehot(lab_p, 2), _onehot(lab_y, 2)
    sp = (1.5, 1.0, 0.7)
    d0 = _directed(p[0, 1], y[0, 1], sp)
    d1 = _directed(y[0, 1], p[0, 1], sp)
    q = lambda d: np.quantile(d.astype(np.float32), 0.95)
    np.testing.assert_allclose(_a(medimg.compute_hausdorff_distance(p, y, spacing=sp))[0, 0],
                               max(d0.max(), d1.max()), rtol=1e-6)
    np.testing.assert_allclose(_a(medimg.compute_hausdorff_distance(p, y, percentile=95, spacing=sp))[0, 0],
                               max(q(d0), q(d1)), rtol=1e-5)
    np.testing.assert_allclose(_a(medimg.compute_hausdorff_distance(p, y, directed=True, spacing=sp))[0, 0],
                               d0.max(), rtol=1e-6)
    np.testing.assert_allclose(_a(medimg.compute_average_surface_distance(p, y, spacing=sp))[0, 0], d0.mean(),
                               rtol=1e-5)
    np.testing.assert_allclose(_a(medimg.compute_average_surface_distance(p, y, symmetric=True, spacing=sp))[0, 0],
                               np.concatenate([d0, d1]).mean(), rtol=1e-5)


def test_surface_empty_rules():
    y = _square((8, 8), (2, 2), (5, 5))
    e = y.copy()
    e[0, 1] = 0
    assert np.isinf(_a(medimg.compute_hausdorff_distance(e, y))[0, 0])
    assert np.isinf(_a(medimg.compute_average_surface_distance(e, y))[0, 0])
    assert np.isnan(_a(medimg.compute_hausdorff_distance(e, e))[0, 0])


def test_input_is_not_modified(pair):
    p, y = pair
    keep = p.copy()
    medimg.compute_hausdorff_distance(p, y, percentile=95)
    np.testing.assert_array_equal(p, keep)


# ---------------------------------------------------------------- refusals


def test_refusals(pair):
    p, y = pair
    with pytest.raises(ValueError, match="same shapes"):
        medimg.compute_dice(p, y[:, :2])
    with pytest.raises(ValueError, match="binarized"):
        medimg.compute_dice(p * 0.5, y)
    with pytest.raises(ValueError, match="binarized"):
        medimg.compute_hausdorff_distance(p * 2, y)
    with pytest.raises(ValueError):
        medimg.compute_dice(p[:, :, 0, 0], y[:, :, 0, 0])  # (batch, channels) only: no spatial axis
    with pytest.raises(ValueError, match="two channels"):
        medimg.compute_hausdorff_distance(p[:, :1], y[:, :1])
    with pytest.raises(ValueError, match="between 0 and 100"):
        medimg.compute_hausdorff_distance(p, y, percentile=101)
    with pytest.raises(NotImplementedError):
        medimg.compute_hausdorff_distance(p, y, distance_metric="chessboard")
    with pytest.raises(ValueError):
        medimg.compute_hausdorff_distance(p, y, spacing=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        medimg.compute_average_surface_distance(p, y, spacing=0.0)
    with pytest.raises(NotImplementedError):
        medimg.compute_dice(p, y, num_classes=3)
    with pytest.raises(TypeError):
        medimg.compute_dice(p, y, include_background="yes")


def test_cpu_device_matches_default(pair):
    p, y = pair
    np.testing.assert_array_equal(_a(medimg.compute_hausdorff_distance(p, y, percentile=95, device="cpu")),
                                  _a(medimg.compute_hausdorff_distance(p, y, percentile=95)))
