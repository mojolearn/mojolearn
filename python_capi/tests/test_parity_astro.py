# SPDX-License-Identifier: Apache-2.0
"""`mojolearn.astro` at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): what the attitude, frame,
geodesy and orbit functions admit, refuse and return, as the old package's test held it
(bindings/mojolearn/tests/test_astro_boundary.py at e8b04101e1^). The kernels' numbers are the native suites
(src/astro/checks/*_suite.mojo, run by src/checks/native_tests/astro_check.mojo); the single-item values and one
refusal per function are the conformance replay (src/core/schema/functions/astro.json). Here: the batched shapes and
dtypes returned, the initial state returned at t0 word for word, the input left unmodified, and every refusal the old
test listed with its exception class.

Every name called exists in python_capi/mojolearn_capi/_generated_functions.py (the 'astro' module of FUNCTIONS).
No expected value is computed with NumPy: the inputs are arrays, the expectations are shapes, classes and the inputs
themselves.

PARALLEL PLAN: every test is independent (no shared state, no file written): `pytest -n <cores>` splits them.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

astro = ml.astro


def _a(x):
    return np.asarray(x)


# ---------------------------------------------------------------- returned objects


def test_returns_float32_arrays_of_the_item_shape():
    q = np.tile(np.array([0.0, 0.0, 0.70710678, 0.70710678], np.float32), (5, 1))
    out = astro.quaternion_multiply(q, q)
    assert _a(out).shape == (5, 4) and _a(out).dtype == np.float32
    assert _a(astro.quaternion_to_matrix(q)).shape == (5, 3, 3)
    assert _a(astro.matrix_to_quaternion(np.eye(3))).shape == (4,)
    assert _a(astro.quaternion_to_euler(q, "xyz")).shape == (5, 3)
    assert _a(astro.euler_to_quaternion("x", np.zeros(7))).shape == (7, 4)
    # one rotation for many vectors, one vector for many rotations
    assert _a(astro.quaternion_rotate(q[0], np.ones((6, 3)))).shape == (6, 3)
    assert _a(astro.quaternion_rotate(q, [1.0, 0.0, 0.0])).shape == (5, 3)


def test_frames_return_tuples_and_broadcast_the_origin():
    lat = np.linspace(-60, 60, 9)
    x, y, z = astro.geodetic2ecef(lat, 10.0, 0.0)
    assert _a(x).shape == _a(y).shape == _a(z).shape == (9,)
    e, n, u = astro.ecef2enu(x, y, z, 45.0, 7.0, 300.0)
    assert _a(e).shape == (9,)
    assert len(astro.vincenty_inverse(lat, 0.0, 0.0, 10.0)) == 3
    assert len(astro.state_to_kepler([7.0e6, 0.0, 0.0], [0.0, 7546.0, 100.0])) == 6


def test_propagators_return_bodies_by_times_by_three():
    r0 = np.array([[7.0e6, 0, 0], [7.2e6, 0, 0]], np.float32)
    v0 = np.array([[0, 7546.0, 0], [0, 7440.0, 50.0]], np.float32)
    t = np.array([0.0, 60.0, 120.0], np.float32)
    r, v = astro.propagate_orbits(r0, v0, t)
    assert _a(r).shape == _a(v).shape == (2, 3, 3)
    r1, _ = astro.kepler_propagate(r0[0], v0[0], t)
    assert _a(r1).shape == (3, 3)
    # an output time at t0 is the initial state, word for word
    np.testing.assert_array_equal(_a(r)[:, 0, :], r0)
    np.testing.assert_array_equal(_a(v)[:, 0, :], v0)


def test_input_is_not_modified():
    q = np.random.default_rng(0).random((4, 4)).astype(np.float32)
    keep = q.copy()
    astro.quaternion_to_euler(q, "ZXZ")
    astro.quaternion_slerp(q, q[::-1].copy(), 0.25)
    np.testing.assert_array_equal(q, keep)


# ---------------------------------------------------------------- refusals


_Q = np.array([0.0, 0.0, 0.0, 1.0], np.float32)
_R0 = [7.0e6, 0, 0]
_V0 = [0, 7546.0, 0]
_T = [0.0, 1.0]


@pytest.mark.parametrize("call, exc", [
    (lambda: astro.quaternion_to_euler(_Q, "xy"), ValueError),
    (lambda: astro.quaternion_to_euler(_Q, "xYz"), ValueError),
    (lambda: astro.quaternion_to_euler(_Q, "xxz"), ValueError),
    (lambda: astro.euler_to_quaternion("xyzx", [0, 0, 0, 0]), ValueError),
    (lambda: astro.euler_to_quaternion("abc", [0, 0, 0]), ValueError),
    (lambda: astro.euler_to_quaternion(3, [0, 0, 0]), TypeError),
    (lambda: astro.quaternion_multiply(np.zeros((3, 3)), _Q), ValueError),
    (lambda: astro.quaternion_multiply(np.ones((3, 4)), np.ones((2, 4))), ValueError),
    (lambda: astro.matrix_to_quaternion(np.eye(4)), ValueError),
    (lambda: astro.quaternion_rotate(_Q, np.zeros((0, 3))), ValueError),
    (lambda: astro.quaternion_rotate(_Q, [1.0, 0.0, 0.0], inverse="yes"), TypeError),
    (lambda: astro.geodetic2ecef(0.0, 0.0, 0.0, ell="grs80"), NotImplementedError),
    (lambda: astro.geodetic2ecef(True, 0.0, 0.0), TypeError),
    (lambda: astro.haversine_distance(0, 0, 1, 1, radius=-1.0), ValueError),
    (lambda: astro.vincenty_inverse(0, 0, 1, 1, max_iter=0), ValueError),
    (lambda: astro.vincenty_direct(0, 0, 10.0, 1000.0, tol=0.0), ValueError),
    (lambda: astro.kepler_to_state(7.0e6, 0.0, 0.0, 0.0, 0.0, 0.0, mu=0.0), ValueError),
    (lambda: astro.kepler_propagate(_R0, _V0, _T, newton_iterations=0), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, method="euler"), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, method="BDF"), NotImplementedError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, force_model="sun"), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, method="RK4"), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, dt=1.0), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, method="leapfrog", dt=1.0, force_model="drag"), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, [10.0, 1.0]), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, _T, t0=5.0), ValueError),
    (lambda: astro.propagate_orbits(_R0, _V0, [[0.0, 1.0]]), ValueError),
    (lambda: astro.ballistic_trajectory([0, 0, 0], [10.0, 0, 10.0], _T, method="yoshida4", dt=0.1,
                                        ballistic_coefficient=1e-3), ValueError),
    (lambda: astro.quaternion_multiply(_Q, _Q, device="tpu"), ValueError),
])
def test_refusals(call, exc):
    with pytest.raises(exc):
        call()


def test_no_python_callback_is_accepted():
    with pytest.raises(TypeError):
        astro.quaternion_multiply(lambda: _Q, _Q)
    with pytest.raises(TypeError):
        astro.propagate_orbits(_R0, _V0, _T, method=len)
