# SPDX-License-Identifier: Apache-2.0
"""mojolearn.medimg connected regions and binary morphology at the Python API boundary (lane nf-medimg,
2026-12-01): label, region_sizes, get_largest_connected_component_mask, binary_fill_holes and the binary erosion,
dilation, opening and closing. The oracles are hand-worked images and NumPy restatements of the scipy definitions
written here (erosion: every structure offset on foreground, outside = border_value). The kernels' checks are native
(medimg/checks/region_suite.mojo). The comparison with scikit-image, SciPy and MONAI is run outside the package."""
import numpy as np
import pytest

import mojolearn
from mojolearn import medimg


def _a(x):
    return np.asarray(x)


def _erode(a, offsets, border=0):
    pad = np.pad(a.astype(bool), 1, constant_values=bool(border))
    out = np.ones(a.shape, bool)
    for o in offsets:
        sl = tuple(slice(1 + d, 1 + d + n) for d, n in zip(o, a.shape))
        out &= pad[sl]
    return out


def _cross(ndim):
    offs = [tuple(0 for _ in range(ndim))]
    for ax in range(ndim):
        for s in (-1, 1):
            o = [0] * ndim
            o[ax] = s
            offs.append(tuple(o))
    return offs


def test_label_numbering_and_connectivity():
    img = np.array([[1, 1, 0, 2],
                    [0, 1, 0, 2],
                    [3, 0, 1, 0]])
    lab, num = medimg.label(img, return_num=True, connectivity=1)
    assert isinstance(lab, mojolearn.Array) and _a(lab).dtype == np.int64
    np.testing.assert_array_equal(_a(lab), [[1, 1, 0, 2], [0, 1, 0, 2], [3, 0, 4, 0]])
    assert num == 4
    # full connectivity joins the diagonal 1 at (2, 2) to the first region
    lab2, num2 = medimg.label(img, return_num=True)
    np.testing.assert_array_equal(_a(lab2), [[1, 1, 0, 2], [0, 1, 0, 2], [3, 0, 1, 0]])
    assert num2 == 3
    # another background value
    np.testing.assert_array_equal(_a(medimg.label(img, background=1, connectivity=1))[0], [0, 0, 1, 2])


def test_region_sizes_is_bincount():
    lab = np.array([[0, 1, 1], [2, 2, 2], [0, 0, 4]])
    np.testing.assert_array_equal(_a(medimg.region_sizes(lab)), np.bincount(lab.ravel()))
    with pytest.raises(ValueError):
        medimg.region_sizes(np.array([[0, -1]]))


def test_largest_components():
    seg = np.zeros((10, 10), np.uint8)
    seg[1:4, 1:4] = 1   # 9 voxels
    seg[6:8, 6:9] = 1   # 6 voxels
    seg[0, 8] = 1       # 1 voxel
    one = _a(medimg.get_largest_connected_component_mask(seg))
    assert one.dtype == np.uint8 and one.sum() == 9 and one[2, 2] == 1
    two = _a(medimg.get_largest_connected_component_mask(seg, num_components=2))
    assert two.sum() == 15 and two[0, 8] == 0


def test_fill_holes():
    ring = np.zeros((6, 6), np.uint8)
    ring[1:5, 1:5] = 1
    ring[2:4, 2:4] = 0
    filled = _a(medimg.binary_fill_holes(ring))
    np.testing.assert_array_equal(filled, (np.pad(np.ones((4, 4)), 1)).astype(np.uint8))
    # a gap to the border is not a hole
    ring[2, 1] = 0
    ring[2, 0] = 0
    np.testing.assert_array_equal(_a(medimg.binary_fill_holes(ring)), ring)


def test_erosion_dilation_definitions():
    rng = np.random.default_rng(1)
    a = (rng.random((7, 8)) > 0.4).astype(np.uint8)
    cross = _cross(2)
    np.testing.assert_array_equal(_a(medimg.binary_erosion(a)), _erode(a, cross).astype(np.uint8))
    np.testing.assert_array_equal(_a(medimg.binary_erosion(a, border_value=1)), _erode(a, cross, 1).astype(np.uint8))
    # dilation is the complement's erosion with the reflected structure (symmetric here)
    np.testing.assert_array_equal(_a(medimg.binary_dilation(a)), (~_erode(1 - a, cross, 1)).astype(np.uint8))
    full = np.ones((3, 3), np.uint8)
    offs = [(i - 1, j - 1) for i in range(3) for j in range(3)]
    np.testing.assert_array_equal(_a(medimg.binary_erosion(a, structure=full)), _erode(a, offs).astype(np.uint8))
    twice = _a(medimg.binary_erosion(a, iterations=2))
    np.testing.assert_array_equal(twice, _erode(_erode(a, cross), cross).astype(np.uint8))


def test_opening_closing_compose():
    rng = np.random.default_rng(2)
    a = (rng.random((6, 7, 5)) > 0.5).astype(np.uint8)
    e = _a(medimg.binary_erosion(a))
    np.testing.assert_array_equal(_a(medimg.binary_opening(a)), _a(medimg.binary_dilation(e)))
    d = _a(medimg.binary_dilation(a))
    np.testing.assert_array_equal(_a(medimg.binary_closing(a)), _a(medimg.binary_erosion(d)))
    # iterations < 1: repeated until nothing changes, the empty image for an erosion of a bounded set
    assert _a(medimg.binary_erosion(a, iterations=0)).sum() == 0


def test_refusals():
    img = np.zeros((4, 4), np.int32)
    with pytest.raises(ValueError):
        medimg.label(img, connectivity=3)
    with pytest.raises(ValueError):
        medimg.label(np.full((2, 2), 0.5))
    with pytest.raises(ValueError):
        medimg.label(np.zeros((2, 2, 2, 2)))
    with pytest.raises(NotImplementedError):
        medimg.binary_erosion(img, mask=img)
    with pytest.raises(NotImplementedError):
        medimg.binary_erosion(img, origin=1)
    with pytest.raises(ValueError):
        medimg.binary_erosion(img, structure=np.ones((5, 5)))
    with pytest.raises(ValueError):
        medimg.get_largest_connected_component_mask(img, num_components=0)


def test_cpu_device_matches_default():
    rng = np.random.default_rng(4)
    a = (rng.random((9, 9, 9)) > 0.6).astype(np.uint8)
    np.testing.assert_array_equal(_a(medimg.label(a, device="cpu")), _a(medimg.label(a)))
    np.testing.assert_array_equal(_a(medimg.binary_closing(a, device="cpu")), _a(medimg.binary_closing(a)))
