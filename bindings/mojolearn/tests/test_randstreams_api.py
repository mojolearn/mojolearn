# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.RandomStream, Sobol and Halton at the Python API boundary (lane nf-randstreams, 2026-12-01):
parameters, admission and refusals, the objects returned, the state round trip. The draws themselves (the stream
layout, the transforms, the sequences) are checked exactly by randstreams/checks/randstreams_suite.mojo."""
import numpy as np
import pytest

from mojolearn.randstreams import Halton, RandomStream, Sobol


def test_shapes_and_types():
    rs = RandomStream(1)
    u = np.asarray(rs.uniform(size=7))
    assert u.shape == (7,) and u.dtype == np.float32
    z = np.asarray(rs.normal(size=(4, 3)))
    assert z.shape == (4, 3) and z.dtype == np.float32
    k = np.asarray(rs.integers(0, 10, size=(2, 5)))
    assert k.shape == (2, 5) and k.dtype == np.int64
    assert isinstance(rs.random(), float)
    assert isinstance(rs.integers(3), int)
    assert np.asarray(rs.exponential(size=0)).shape == (0,)


def test_same_seed_same_values_and_calls_advance():
    a = RandomStream(42, 3)
    b = RandomStream(42, 3)
    x1 = np.asarray(a.normal(size=100))
    np.testing.assert_array_equal(x1, np.asarray(b.normal(size=100)))
    x2 = np.asarray(a.normal(size=100))
    assert not np.array_equal(x1, x2)  # call 1 draws from its own sub-stream
    c = RandomStream(42, 4)
    assert not np.array_equal(x1, np.asarray(c.normal(size=100)))


def test_state_round_trip():
    rs = RandomStream(2 ** 64 - 1, 9)
    rs.uniform(size=3)
    state = rs.state_dict()
    assert state == {"seed": 2 ** 64 - 1, "stream": 9, "counter": 1}
    other = RandomStream()
    other.load_state_dict(state)
    np.testing.assert_array_equal(np.asarray(other.gamma(0.5, size=20)), np.asarray(rs.gamma(0.5, size=20)))


def test_ranges():
    rs = RandomStream(7)
    u = np.asarray(rs.uniform(-2.0, 3.0, size=5000))
    assert u.min() >= -2.0 and u.max() <= 3.0
    flipped = np.asarray(rs.uniform(5.0, 2.0, size=500))  # numpy accepts high < low
    assert flipped.min() >= 2.0 and flipped.max() <= 5.0
    k = np.asarray(rs.integers(-5, 7, size=5000))
    assert k.min() >= -5 and k.max() <= 6
    e = np.asarray(rs.integers(1, 6, size=5000, endpoint=True))
    assert e.min() >= 1 and e.max() == 6
    assert np.all(np.asarray(rs.exponential(2.0, size=1000)) >= 0.0)
    assert np.all(np.asarray(rs.gamma(0.0, size=10)) == 0.0)
    p = np.asarray(rs.permutation(1000))
    np.testing.assert_array_equal(np.sort(p), np.arange(1000))


@pytest.mark.parametrize("call, kind", [
    (lambda: RandomStream(-1), ValueError),
    (lambda: RandomStream(2 ** 64), ValueError),
    (lambda: RandomStream(1.5), TypeError),
    (lambda: RandomStream(True), TypeError),
    (lambda: RandomStream(0, 2 ** 32), ValueError),
    (lambda: RandomStream(0, device="tpu"), ValueError),
    (lambda: RandomStream(0).normal(0.0, -1.0, size=3), ValueError),
    (lambda: RandomStream(0).exponential(-1.0, size=3), ValueError),
    (lambda: RandomStream(0).gamma(-0.5, size=3), ValueError),
    (lambda: RandomStream(0).uniform(0.0, float("inf"), size=3), ValueError),
    (lambda: RandomStream(0).normal(size=-1), ValueError),
    (lambda: RandomStream(0).integers(5, 5), ValueError),
    (lambda: RandomStream(0).integers(0, 2 ** 32 + 1), ValueError),
    (lambda: RandomStream(0).integers(0, 10, dtype="float32"), TypeError),
    (lambda: RandomStream(0).permutation(np.arange(4)), TypeError),
    (lambda: Sobol(38), ValueError),
    (lambda: Sobol(0), ValueError),
    (lambda: Sobol(2, bits=30), ValueError),
    (lambda: Sobol(2, optimization="random-cd"), ValueError),
    (lambda: Halton(0), ValueError),
    (lambda: Halton(2, optimization="lloyd"), ValueError),
])
def test_refusals(call, kind):
    with pytest.raises(kind):
        call()


def test_load_state_refuses_a_partial_state():
    with pytest.raises(ValueError):
        RandomStream(0).load_state_dict({"seed": 1})


def test_sobol_unscrambled_points():
    pts = np.asarray(Sobol(3, scramble=False).random(4))
    assert pts.dtype == np.float32 and pts.shape == (4, 3)
    np.testing.assert_array_equal(pts, [[0, 0, 0], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25], [0.25, 0.75, 0.75]])


def test_sobol_position_methods():
    s = Sobol(4, seed=11)
    whole = np.asarray(s.random(16))
    assert s.num_generated == 16 and s.d == 4
    assert s.reset() is s and s.num_generated == 0
    assert s.fast_forward(5) is s
    np.testing.assert_array_equal(np.asarray(s.random(11)), whole[5:])
    s.reset()
    assert np.asarray(s.random_base2(3)).shape == (8, 4)
    with pytest.raises(ValueError, match="balance properties"):
        s.random_base2(2)  # 8 + 4 is not a power of two


def test_sobol_scramble_seed():
    a = np.asarray(Sobol(2, seed=1).random(8))
    b = np.asarray(Sobol(2, seed=2).random(8))
    np.testing.assert_array_equal(a, np.asarray(Sobol(2, seed=1).random(8)))
    assert not np.array_equal(a, b)
    # one point in each eighth of every dimension (scrambling keeps the net)
    for j in range(2):  # glue: two dimensions
        np.testing.assert_array_equal(np.sort(np.floor(a[:, j] * 8)), np.arange(8))


def test_halton_unscrambled_points():
    pts = np.asarray(Halton(2, scramble=False).random(4))
    np.testing.assert_array_equal(pts[:, 0], [0.0, 0.5, 0.25, 0.75])
    assert pts[1, 1] == np.float32(5592405 * 2.0 ** -24)  # 1/3 to 24 bits, rounded down
    h = Halton(3, seed=5)
    h.fast_forward(2)
    np.testing.assert_array_equal(np.asarray(h.random(3)), np.asarray(Halton(3, seed=5).random(5))[2:])


def test_device_cpu_runs_on_the_host():
    # device='cpu' is admitted on every installation (the host column); the words are compared across devices only
    # by the release's one verification, never here
    x = np.asarray(RandomStream(3, device="cpu").normal(size=64))
    assert x.shape == (64,) and np.all(np.isfinite(x))
