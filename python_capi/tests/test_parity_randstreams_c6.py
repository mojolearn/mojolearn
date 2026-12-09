# SPDX-License-Identifier: Apache-2.0
"""mojolearn.randstreams (RandomStream, Sobol, Halton) at the Python boundary, through the shipped adapter over the C
library (audit parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_randstreams_api.py (last held at e8b04101e1^): the shapes
and types returned, same seed same values, calls advancing the stream, the state round trip, the ranges each draw
keeps, every refusal the old test listed, the partial state, Sobol's position methods and seeds and Halton's
fast_forward. The draws themselves (the Philox layout, the transforms, the moments, the unscrambled Sobol and Halton
points, the scrambled nets) are checked exactly by src/randstreams/checks/randstreams_suite.mojo; the C smoke
(src/capi/tests/smoke_p3rand.h) holds the stored draws and three refusal texts. Expected values are literals or the
invariants of each draw. Independent tests (pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

RandomStream = ml.randstreams.RandomStream
Sobol = ml.randstreams.Sobol
Halton = ml.randstreams.Halton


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
    assert x1.tobytes() == np.asarray(b.normal(size=100)).tobytes()
    x2 = np.asarray(a.normal(size=100))
    assert x1.tobytes() != x2.tobytes()  # call 1 draws from its own sub-stream
    c = RandomStream(42, 4)
    assert x1.tobytes() != np.asarray(c.normal(size=100)).tobytes()


def test_state_round_trip():
    rs = RandomStream(2 ** 64 - 1, 9)
    rs.uniform(size=3)
    state = rs.state_dict()
    assert dict(state) == {"seed": 2 ** 64 - 1, "stream": 9, "counter": 1}
    other = RandomStream()
    other.load_state_dict(state)
    assert np.asarray(other.gamma(0.5, size=20)).tobytes() == np.asarray(rs.gamma(0.5, size=20)).tobytes()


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
    assert sorted(np.asarray(rs.permutation(1000)).tolist()) == list(range(1000))


_REFUSALS = [
    ("seed -1", lambda: RandomStream(-1), ValueError),
    ("seed 2^64", lambda: RandomStream(2 ** 64), ValueError),
    ("seed float", lambda: RandomStream(1.5), TypeError),
    ("seed bool", lambda: RandomStream(True), TypeError),
    ("stream 2^32", lambda: RandomStream(0, 2 ** 32), ValueError),
    ("device tpu", lambda: RandomStream(0, device="tpu"), ValueError),
    ("normal scale -1", lambda: RandomStream(0).normal(0.0, -1.0, size=3), ValueError),
    ("exponential -1", lambda: RandomStream(0).exponential(-1.0, size=3), ValueError),
    ("gamma -0.5", lambda: RandomStream(0).gamma(-0.5, size=3), ValueError),
    ("uniform inf", lambda: RandomStream(0).uniform(0.0, float("inf"), size=3), ValueError),
    ("size -1", lambda: RandomStream(0).normal(size=-1), ValueError),
    ("integers empty", lambda: RandomStream(0).integers(5, 5), ValueError),
    ("integers 2^32 + 1", lambda: RandomStream(0).integers(0, 2 ** 32 + 1), ValueError),
    ("integers float32", lambda: RandomStream(0).integers(0, 10, dtype="float32"), TypeError),
    ("permutation array", lambda: RandomStream(0).permutation(np.arange(4)), TypeError),
    ("Sobol 38", lambda: Sobol(38), ValueError),
    ("Sobol 0", lambda: Sobol(0), ValueError),
    ("Sobol bits 30", lambda: Sobol(2, bits=30), ValueError),
    ("Sobol optimization", lambda: Sobol(2, optimization="random-cd"), ValueError),
    ("Halton 0", lambda: Halton(0), ValueError),
    ("Halton optimization", lambda: Halton(2, optimization="lloyd"), ValueError),
]


@pytest.mark.parametrize("name,call,kind", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_refusals(name, call, kind):
    with pytest.raises(kind):
        call()


def test_load_state_refuses_a_partial_state():
    with pytest.raises(ValueError):
        RandomStream(0).load_state_dict({"seed": 1})


def test_sobol_unscrambled_points_are_float32_rows():
    pts = np.asarray(Sobol(3, scramble=False).random(4))
    assert pts.dtype == np.float32 and pts.shape == (4, 3)
    assert pts.tolist() == [[0, 0, 0], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25], [0.25, 0.75, 0.75]]


def test_sobol_position_methods():
    s = Sobol(4, seed=11)
    whole = np.asarray(s.random(16))
    assert s.num_generated == 16 and s.d == 4
    assert s.reset() is s and s.num_generated == 0
    assert s.fast_forward(5) is s
    assert np.asarray(s.random(11)).tobytes() == np.ascontiguousarray(whole[5:]).tobytes()
    s.reset()
    assert np.asarray(s.random_base2(3)).shape == (8, 4)
    with pytest.raises(ValueError, match="balance properties"):
        s.random_base2(2)  # 8 + 4 is not a power of two


def test_sobol_scramble_seed():
    a = np.asarray(Sobol(2, seed=1).random(8))
    b = np.asarray(Sobol(2, seed=2).random(8))
    assert a.tobytes() == np.asarray(Sobol(2, seed=1).random(8)).tobytes()
    assert a.tobytes() != b.tobytes()
    for j in range(2):  # driver-loop: two dimensions; one point in each eighth (scrambling keeps the net)
        assert sorted(int(v) for v in np.floor(a[:, j] * 8)) == list(range(8))


def test_halton_points_and_fast_forward():
    pts = np.asarray(Halton(2, scramble=False).random(4))
    assert pts[:, 0].tolist() == [0.0, 0.5, 0.25, 0.75]
    assert pts[1, 1] == np.float32(5592405 * 2.0 ** -24)  # 1/3 to 24 bits, rounded down
    h = Halton(3, seed=5)
    h.fast_forward(2)
    assert np.asarray(h.random(3)).tobytes() == np.ascontiguousarray(np.asarray(Halton(3, seed=5).random(5))[2:]).tobytes()


def test_the_column_device_is_admitted():
    # one library is one column: the explicit device is this column's (device='cpu' on a GPU column is refused)
    x = np.asarray(RandomStream(3, device=ml.column()["device"]).normal(size=64))
    assert x.shape == (64,) and np.all(np.isfinite(x))
