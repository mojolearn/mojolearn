# SPDX-License-Identifier: Apache-2.0
"""LocalOutlierFactor at the Python boundary (audit parity-tests E, chunk 4): what the old package's
bindings/mojolearn/tests/test_lof_native_state.py (last at e8b04101e1^) checked there and no current file did: the
labels' dtype, a refused refit that leaves the fitted model answering as before, and the novelty refusal that comes
before the query's finite check. The numerics are src/checks/native_tests/lof_native.mojo; the refusal texts of the
core (n_neighbors, metric, novelty) are src/checks/native_tests/neighbors_local_run.mojo. The old test's Python
mechanisms (the legacy numerical door entries, fitted arrays rebound on the instance and re-read by the query, scalar
hooks on a rebound offset_, the NumPy formatter of a diagnostic) are not mechanisms of the core and are not ported.
Expected values are the model's own earlier answers (no NumPy math).

PARALLEL PLAN: every test is independent (its own estimators, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data():
    return np.array([[0, 0], [1, 0], [2, 0], [9, 0]], dtype="f4")


def _query():
    return np.array([[0.5, 0], [8, 0]], dtype="f4")


def test_lof_labels_are_int64():
    # test_lof_runtime_ignores_replaced_legacy_numerical_entries: the labels' dtype (the schema's I64[n])
    fit_predict = ml.LocalOutlierFactor(n_neighbors=2, contamination=0.25).fit_predict(_data())
    model = ml.LocalOutlierFactor(n_neighbors=2, contamination=0.25, novelty=True).fit(_data())
    predicted = model.predict(_query())
    assert np.asarray(fit_predict).dtype == np.dtype("int64")
    assert np.asarray(predicted).dtype == np.dtype("int64")
    assert set(np.asarray(fit_predict).tolist()) <= {-1, 1}


def test_lof_failed_finite_refit_keeps_previous_model():
    model = ml.LocalOutlierFactor(n_neighbors=2, novelty=True).fit(_data())
    scores = np.asarray(model.score_samples(_query())).tobytes()
    decision = np.asarray(model.decision_function(_query())).tobytes()
    bad = _data()
    bad[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN|infinity|finite"):
        model.fit(bad)
    # the core still holds the model of the last good fit
    assert np.asarray(model.score_samples(_query())).tobytes() == scores
    assert np.asarray(model.decision_function(_query())).tobytes() == decision
    assert int(model.n_samples_fit_) == 4 and int(model.n_features_in_) == 2


@pytest.mark.parametrize("method", ["score_samples", "decision_function", "predict"])
def test_lof_novelty_refusal_precedes_query_finite_check(method):
    model = ml.LocalOutlierFactor(n_neighbors=2, novelty=False)
    model.fit_predict(_data())
    bad = _query()
    bad[0, 0] = np.nan
    with pytest.raises(AttributeError, match="has no attribute '%s'" % method):
        getattr(model, method)(bad)
