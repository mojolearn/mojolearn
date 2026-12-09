# SPDX-License-Identifier: Apache-2.0
"""IsotonicRegression's `increasing='auto'` and `out_of_bounds` at the Python boundary of the generated adapter, as
relations between the product's own outputs (no reference is computed): 'auto' on data that rises fits what
increasing=True fits and on data that falls what increasing=False fits (increasing_ says which); out_of_bounds='clip'
predicts, beyond the training range, the fitted value at X_min_ / X_max_; the default 'nan' predicts NaN there and
the same values inside it.

Moved from the old package's sanity script (audit parity-tests E chunk 1, 2026-12-09): bindings/mojolearn/tests/
test_x_linear_sanity.py at e8b04101e1^, case "isotonic" (the kwargs increasing='auto', out_of_bounds='clip' and the
NaN pattern beyond the range; its value comparison with scikit-learn is the pinned fixture
src/checks/oracle_fixtures/linear/IsotonicRegression.oracle, run by src/checks/native_tests/oracle_linear.mojo).

PARALLEL PLAN: every test fits its own small model; nothing is shared, so `pytest -n <cores>` splits them.
"""
import math

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


def _data(sign, ties):
    rng = np.random.default_rng(4)
    x = rng.standard_normal(400).astype(np.float32)
    if ties:
        x = (np.round(x * 4) / 4).astype(np.float32)
    y = (sign * x + 0.7 * rng.standard_normal(400)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, 400).astype(np.float32)
    return x, y, w


_Q = np.linspace(-4, 4, 97).astype(np.float32)


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32)).tobytes()


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("sign,direction", [(1.0, True), (-1.0, False)])
def test_auto_fits_the_direction_of_the_data(ties, sign, direction):
    x, y, w = _data(sign, ties)
    auto = ml.IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(x, y, sample_weight=w)
    fixed = ml.IsotonicRegression(increasing=direction, out_of_bounds="clip").fit(x, y, sample_weight=w)
    assert bool(auto.increasing_) is direction
    assert _bits(auto.predict(_Q)) == _bits(fixed.predict(_Q))


@pytest.mark.parametrize("ties", [False, True])
def test_clip_predicts_the_edge_values_beyond_the_range(ties):
    x, y, w = _data(1.0, ties)
    m = ml.IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w)
    lo, hi = float(m.X_min_), float(m.X_max_)
    edge = np.asarray(m.predict(np.array([lo, hi], dtype=np.float32)), dtype=np.float64)
    pred = np.asarray(m.predict(_Q), dtype=np.float64)
    for q, p in zip(_Q.tolist(), pred.tolist()):
        assert not math.isnan(p)
        if q < lo:
            assert p == edge[0]
        elif q > hi:
            assert p == edge[1]


@pytest.mark.parametrize("kw", [{}, {"y_min": -0.5, "y_max": 0.8}])
def test_default_out_of_bounds_is_nan_beyond_the_range(kw):
    x, y, w = _data(1.0, False)
    nan = ml.IsotonicRegression(**kw).fit(x, y, sample_weight=w)
    clip = ml.IsotonicRegression(out_of_bounds="clip", **kw).fit(x, y, sample_weight=w)
    lo, hi = float(nan.X_min_), float(nan.X_max_)
    pn = np.asarray(nan.predict(_Q), dtype=np.float64).tolist()
    pc = np.asarray(clip.predict(_Q), dtype=np.float64).tolist()
    for q, a, b in zip(_Q.tolist(), pn, pc):
        if lo <= q <= hi:
            assert a == b
        else:
            assert math.isnan(a)
    if kw:
        # the bounds as float32 values (0.8 rounds up by 1.2e-8)
        assert all(kw["y_min"] - 1e-6 <= v <= kw["y_max"] + 1e-6 for v in pc)
