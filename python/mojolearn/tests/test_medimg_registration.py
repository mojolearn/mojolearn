# SPDX-License-Identifier: Apache-2.0
"""mojolearn.medimg registration and transforms at the Python API boundary (lane nf-medimg, 2026-12-01):
register_rigid, register_affine, demons_registration, affine_transform, warp and compose_displacement_fields. The
oracles are exact cases worked here (an image registered to itself keeps the identity and a zero field; the
identity transform and a zero field return the input; integer shifts move samples by whole voxels) and the
reduction of the mean squared difference on a shifted blob. The kernels' checks are native
(medimg/checks/reg_suite.mojo). The comparison with SimpleITK and SciPy is run outside the package."""
import numpy as np
import pytest

import mojolearn
from mojolearn import medimg


def _a(x):
    return np.asarray(x)


def _blob(shape, centre, width):
    grids = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    r2 = sum((g - c) ** 2 for g, c in zip(grids, centre))
    return np.exp(-r2 / np.float32(width)).astype(np.float32)


def test_identity_registration_is_exact():
    img = _blob((24, 20), (11.0, 9.5), 30.0)
    for register in (medimg.register_rigid, medimg.register_affine):
        matrix, offset, values = register(img, img, number_of_iterations=5, shrink_factors=(2, 1),
                                          smoothing_sigmas=(1.0, 0.0))
        assert isinstance(matrix, mojolearn.Array) and matrix.shape == (2, 2) and offset.shape == (2,)
        np.testing.assert_array_equal(_a(matrix), np.eye(2, dtype=np.float32))
        np.testing.assert_array_equal(_a(offset), np.zeros(2, np.float32))
        assert values.shape == (2,) and _a(values)[-1] == 0.0


def test_rigid_registration_reduces_the_mean_squared_difference():
    fixed = _blob((48, 48), (23.0, 25.0), 60.0)
    moving = np.roll(fixed, (2, -1), axis=(0, 1))
    matrix, offset, _ = medimg.register_rigid(fixed, moving, learning_rate=300.0, number_of_iterations=60,
                                              shrink_factors=(2, 1), smoothing_sigmas=(1.0, 0.0))
    before = np.mean((moving - fixed) ** 2)
    moved = _a(medimg.affine_transform(moving, _a(matrix), _a(offset), order=1))
    after = np.mean((moved - fixed) ** 2)
    assert after < 0.8 * before
    np.testing.assert_allclose(_a(offset), [2.0, -1.0], atol=0.75)


def test_affine_correlation_runs_in_3d():
    vol = _blob((12, 11, 10), (5.5, 5.0, 4.5), 10.0)
    matrix, offset, values = medimg.register_affine(vol, np.roll(vol, 1, axis=2), metric="correlation",
                                                    learning_rate=0.5, number_of_iterations=3,
                                                    shrink_factors=(1,), smoothing_sigmas=(0.0,))
    assert matrix.shape == (3, 3) and offset.shape == (3,) and values.shape == (1,)
    assert np.all(np.isfinite(_a(matrix)))


def test_demons_identity_and_improvement():
    fixed = _blob((40, 40), (20.0, 20.0), 50.0)
    zero = _a(medimg.demons_registration(fixed, fixed, number_of_iterations=5))
    assert zero.shape == (2, 40, 40) and zero.dtype == np.float32
    np.testing.assert_array_equal(zero, 0.0)
    moving = _blob((40, 40), (21.5, 19.0), 50.0)
    field = medimg.demons_registration(fixed, moving, number_of_iterations=60, standard_deviations=1.0)
    moved = _a(medimg.warp(moving, field, mode="nearest"))
    assert np.mean((moved - fixed) ** 2) < 0.5 * np.mean((moving - fixed) ** 2)


def test_affine_transform_exact_cases():
    img = np.arange(30, dtype=np.float32).reshape(5, 6)
    np.testing.assert_array_equal(_a(medimg.affine_transform(img, np.eye(2), order=1)), img)
    shifted = _a(medimg.affine_transform(img, np.eye(2), offset=(1.0, 0.0), order=1))
    np.testing.assert_array_equal(shifted[:-1], img[1:])
    assert np.all(shifted[-1] == 0.0)
    hom = np.eye(3)
    hom[0, 2] = 1.0
    np.testing.assert_array_equal(_a(medimg.affine_transform(img, hom, order=1)), shifted)
    np.testing.assert_array_equal(_a(medimg.affine_transform(img, np.ones(2), order=0)), img)
    # the cubic spline interpolates: identity at the grid points (prefiltered), to float32 rounding
    np.testing.assert_allclose(_a(medimg.affine_transform(img, np.eye(2), order=3, mode="nearest")), img,
                               atol=1e-4)
    assert medimg.affine_transform(img, np.eye(2), output_shape=(3, 4), order=1).shape == (3, 4)


def test_warp_and_compose_exact_cases():
    img = np.arange(30, dtype=np.float32).reshape(5, 6)
    zero = np.zeros((2, 5, 6), np.float32)
    np.testing.assert_array_equal(_a(medimg.warp(img, zero)), img)
    shift = zero.copy()
    shift[1] = 1.0
    w = _a(medimg.warp(img, shift))
    np.testing.assert_array_equal(w[:, :-1], img[:, 1:])
    a = zero.copy()
    a[0] = 1.0
    np.testing.assert_array_equal(_a(medimg.compose_displacement_fields(a, zero)), a)
    b = zero.copy()
    b[1] = -2.0
    np.testing.assert_array_equal(_a(medimg.compose_displacement_fields(a, b)), a + b)


def test_refusals():
    img = np.zeros((6, 6), np.float32)
    with pytest.raises(ValueError):
        medimg.register_rigid(img, np.zeros((6, 6, 6), np.float32))
    with pytest.raises(ValueError):
        medimg.register_affine(img, img, metric="mattes")
    with pytest.raises(ValueError):
        medimg.register_affine(img, img, shrink_factors=(2, 1), smoothing_sigmas=(1.0,))
    with pytest.raises(ValueError):
        medimg.register_rigid(img, img, learning_rate=0.0)
    with pytest.raises(ValueError):
        medimg.demons_registration(img, np.zeros((6, 5), np.float32))
    with pytest.raises(NotImplementedError):
        medimg.demons_registration(img, img, standard_deviations=(1.0, 2.0))
    with pytest.raises(ValueError):
        medimg.warp(img, np.zeros((3, 6, 6), np.float32))
    with pytest.raises(RuntimeError):
        medimg.affine_transform(img, np.eye(2), order=6)
    with pytest.raises(RuntimeError):
        medimg.affine_transform(img, np.eye(2), mode="bogus")
    with pytest.raises(NotImplementedError):
        medimg.affine_transform(img, np.eye(2), output=img)


def test_cpu_device_matches_default():
    fixed = _blob((20, 18), (9.0, 8.5), 18.0)
    moving = np.roll(fixed, 1, axis=0)
    a = medimg.register_rigid(fixed, moving, learning_rate=50.0, number_of_iterations=4, shrink_factors=(1,),
                              smoothing_sigmas=(0.0,))
    b = medimg.register_rigid(fixed, moving, learning_rate=50.0, number_of_iterations=4, shrink_factors=(1,),
                              smoothing_sigmas=(0.0,), device="cpu")
    for x, y in zip(a, b):
        np.testing.assert_array_equal(_a(x), _a(y))
