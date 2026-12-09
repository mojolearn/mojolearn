# SPDX-License-Identifier: Apache-2.0
"""Every sequence-family entry called TWICE in one process gives the same words the second time (audit parity-tests
E, chunk 5, 2026-12-09), as the old package's bindings/mojolearn/tests/test_x_sequence_repeat.py (at e8b04101e1^)
held it: the second pass of a process once hung or read freed device buffers because each call built a context whose
buffers outlived it. The numbers themselves are the pinned fixtures (src/checks/native_tests/oracle_sequence.mojo and
the sequence_* / tsa_* native checks); this file holds only the repeat-call lifetime property, on the column the
package loaded (one process per column is the outer unit: the CPU library, each GPU library).

No expected value is computed: the first pass's words are the reference for the second. Each group also checks that
its outputs are not all the inputs left unchanged (an in-place optimizer that never wrote would pass trivially).

Every name called exists in python_capi/mojolearn_capi/_generated_estimators.py (LSTMRegressor, GRURegressor,
RNNRegressor, LSTMClassifier, GRUClassifier, RNNClassifier, RMSprop, Adagrad, Lion, Adamax, NAdam, LAMB, Adafactor,
STL, VAR, MLPRegressor, AutoTheta, CrostonOptimized, DampedETS, GARCH, ProphetForecaster, MoEBlock, AutoARIMA,
ExponentialSmoothing) and _generated_functions.py (layer_norm_forward, layer_norm_backward, kpss_test).

PARALLEL PLAN: one test per entry group, independent (each builds its own inputs and estimators, no shared state, no
file written): `pytest -n <cores>` splits them. The two passes of one group stay in one process on purpose (that is
the property).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml


def _inputs():
    rng = np.random.default_rng(3)
    t = np.arange(96)
    d = {}
    d["Y"] = np.stack([20 + 0.3 * t + 3 * np.sin(2 * np.pi * t / 12) + rng.standard_normal(96),
                       50 + 2 * np.cos(2 * np.pi * t / 12) + rng.standard_normal(96)]).astype(np.float32)
    d["Xs"] = rng.standard_normal((32, 5, 4)).astype(np.float32)
    d["ys"] = (d["Xs"][:, -1, 0] + 0.5 * d["Xs"][:, -2, 1]).astype(np.float32)
    d["yc"] = (d["ys"] > 0).astype(np.int64)
    d["Xm"] = rng.standard_normal((40, 4)).astype(np.float32)
    d["ym"] = (d["Xm"][:, 0] - d["Xm"][:, 1]).astype(np.float32)
    d["inter"] = np.where(rng.random((2, 60)) < 0.3, rng.integers(1, 5, (2, 60)), 0).astype(np.float32)
    d["V"] = rng.standard_normal((80, 3)).astype(np.float32).cumsum(0) * np.float32(0.1)
    d["G"] = (rng.standard_normal(400) * 0.5).astype(np.float32)
    d["days"] = np.arange(120, dtype=np.float64) + 18000.0
    d["yp"] = (10 + 0.05 * np.arange(120) + np.sin(2 * np.pi * np.arange(120) / 7)).astype(np.float32)
    d["xn"] = rng.standard_normal((6, 5)).astype(np.float32)
    return d


def _words(v):
    """One output as bytes: a dict (a forecast frame) by its sorted keys, a tuple or list item by item."""
    if isinstance(v, dict):
        return b"".join(k.encode() + _words(v[k]) for k in sorted(v))
    if isinstance(v, (list, tuple)):
        return b"".join(_words(x) for x in v)
    return np.ascontiguousarray(np.asarray(v)).tobytes()


def _rnn(d):
    out = []
    for cls in (ml.LSTMRegressor, ml.GRURegressor, ml.RNNRegressor):
        out.append(cls(hidden_size=4, batch_size=16, max_epochs=2).fit(d["Xs"], d["ys"]).predict(d["Xs"]))
    for cls in (ml.LSTMClassifier, ml.GRUClassifier, ml.RNNClassifier):
        out.append(cls(hidden_size=4, batch_size=16, max_epochs=2).fit(d["Xs"], d["yc"]).predict_proba(d["Xs"]))
    return out


def _optimizers(d):
    out = []
    for cls in (ml.RMSprop, ml.Adagrad, ml.Lion, ml.Adamax, ml.NAdam, ml.LAMB, ml.Adafactor):
        p = np.ones((4, 3), dtype=np.float32)
        o = cls([p])
        for k in range(3):
            o.step([np.full((4, 3), 0.1 * (k + 1), dtype=np.float32)])
        assert p.tobytes() != np.ones((4, 3), np.float32).tobytes(), cls.__name__ + " did not update its parameter"
        out.append(p)
    return out


def _decompose(d):
    r = ml.STL(d["Y"], period=12).fit()
    vr = ml.VAR(d["V"]).fit(maxlags=2)
    return [r.seasonal, r.trend, vr.params, vr.forecast(d["V"], steps=3)]


def _layers(d):
    out = [ml.MLPRegressor(hidden_layer_sizes=(5,), max_iter=3, random_state=0).fit(d["Xm"], d["ym"])
           .predict(d["Xm"])]
    out.append(ml.layer_norm_forward(d["xn"]))
    out.append(ml.layer_norm_backward(d["xn"], d["xn"]))
    mo = ml.MoEBlock(4, 6, num_experts=3, top_k=2, random_state=1)
    out.append(mo.forward(np.ascontiguousarray(d["xn"][:, :4])))
    return out


def _forecasters(d):
    out = [ml.AutoTheta(season_length=12).fit(d["Y"]).predict(4),
           ml.CrostonOptimized().fit(d["inter"]).predict(3),
           ml.DampedETS().fit(d["Y"]).predict(5)]
    g = ml.GARCH().fit(d["G"], horizon=2)
    out += [g.params_, g.forecast(2)]
    out.append(ml.ProphetForecaster().fit(d["days"], d["yp"]).predict(d["days"][:10]))
    return out


def _tsa(d):
    am = ml.AutoARIMA(d["Y"])
    am.search(d=range(2), p=range(2), q=range(2), ic="aic")
    am.fit()
    out = [am.forecast(3), ml.kpss_test(d["Y"])]
    hw = ml.ExponentialSmoothing(d["Y"].copy(), seasonal_periods=12, ts_num=2).fit()
    out.append(hw.forecast(4))
    return out


@pytest.mark.parametrize("group", [_rnn, _optimizers, _decompose, _layers, _forecasters, _tsa],
                         ids=lambda g: g.__name__.strip("_"))
def test_every_sequence_entry_twice_in_one_process(group):
    first = [_words(v) for v in group(_inputs())]
    second = [_words(v) for v in group(_inputs())]
    assert len(first) == len(second)
    for i, (u, v) in enumerate(zip(first, second)):
        assert u == v, "%s output %d of the second pass differs from the first (column %s)" % (
            group.__name__, i, ml.column())
