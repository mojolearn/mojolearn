# SPDX-License-Identifier: Apache-2.0
"""Query-door boundary of the classical infer rows (lane fix-classical-infer-xq).

Each public predict/transform is ONE call into its compiled owner, and the PCA
query and fit doors consult the model-selection fold provider only for a
DeviceRows fold: a plain array never reaches it (the per-call provider probe
the wave-9 doors ran and 0.8.66 did not)."""
import numpy as np
import pytest
import mojolearn as ml


def _x(rows=64, cols=6, seed=3):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float32)


def _counting(monkeypatch, module, name):
    calls = []
    entry = getattr(module, name)

    def counted(*args):
        calls.append(args[1])
        return entry(*args)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_pca_transform_is_one_native_call(monkeypatch):
    from mojolearn import decomposition

    x = _x()
    model = ml.PCA(n_components=3, svd_solver="covariance_eigh", numeric_mode="identical").fit(x)
    calls = _counting(monkeypatch, decomposition, "_PCA_ENTRY")
    z = np.asarray(model.transform(x))
    assert calls == ["transform"]
    assert z.shape == (64, 3)
    assert z.dtype == np.float32 and z.flags["C_CONTIGUOUS"] and z.flags["WRITEABLE"]


@pytest.mark.parametrize("operation", ["fit", "transform"])
def test_pca_plain_array_never_consults_the_fold_provider(operation, monkeypatch):
    from mojolearn.decomposition import _PCA_CONTEXT

    calls = []

    class Forbidden:
        """The fold bases record the PCA door reads to resolve the member's fold route
        (providers/python/member_decomposition_boundary_door.mojo `_fold_base_loaded`, read through
        `.get` for a mapping that is not an exact dict). The route is resolved once, on the
        estimator's first fit; a later fit or transform of a plain array must not read it."""

        def get(self, *args, **kwargs):
            calls.append(True)
            raise AssertionError("fold provider consulted for a plain array")

    x = _x()
    model = ml.PCA(n_components=3, svd_solver="covariance_eigh", numeric_mode="identical").fit(x)
    monkeypatch.setitem(_PCA_CONTEXT, "decomp_fold_bases", Forbidden())
    if operation == "fit":
        model.fit(x)
    else:
        assert np.asarray(model.transform(x)).shape == (64, 3)
    assert calls == []


def test_pca_nonfinite_query_still_refused():
    x = _x()
    model = ml.PCA(n_components=3, svd_solver="covariance_eigh", numeric_mode="identical").fit(x)
    bad = x.copy()
    bad[5, 2] = np.nan
    with pytest.raises(Exception, match="NaN or infinity"):
        model.transform(bad)


@pytest.mark.parametrize("method", ["predict", "decision_function"])
def test_svc_query_is_one_native_call(method, monkeypatch):
    from mojolearn import _svm_impl

    x = _x(rows=80)
    y = (x[:, 0] + 0.25 * x[:, 1] > 0).astype(np.float32)
    model = ml.SVC(C=1.0, kernel="rbf", gamma=0.2).fit(x, y)
    getattr(model, method)(x)  # the first call takes the resident lease
    calls = _counting(monkeypatch, _svm_impl, "_NATIVE")
    out = np.asarray(getattr(model, method)(x))
    assert calls == ["family_svc_svc_" + ("predict" if method == "predict" else "decision")]
    assert out.shape == (80,)


def test_svc_resident_predict_holds_its_query_between_calls():
    """Lane fix-svc-query-resident: a resident SVC predict keeps its query
    buffers under its lease (core/query_x_held.mojo), so the store holds one
    query after a predict, repeated predicts give the same answers, a NaN
    query is still refused, and dropping the model frees the held query."""
    import gc
    from mojolearn import _backend

    binding = _backend.binding("_mojolearn_svm", "identical")
    if not hasattr(binding, "svm_resident_stats"):
        pytest.skip("CPU provider has no device-resident SVM store")
    gc.collect()
    before = binding.svm_resident_stats()
    if len(before) < 6:
        pytest.skip("binding predates the held-query readout")
    x = _x(rows=80)
    y = (x[:, 0] + 0.25 * x[:, 1] > 0).astype(np.float32)
    model = ml.SVC(C=1.0, kernel="rbf", gamma=0.2).fit(x, y)
    first = np.asarray(model.predict(x))
    assert binding.svm_resident_stats()[5] == before[5] + 1
    smaller = np.asarray(model.predict(x[:30]))  # a prefix of the held buffer
    again = np.asarray(model.predict(x))
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first[:30], smaller)
    assert binding.svm_resident_stats()[5] == before[5] + 1
    bad = x.copy()
    bad[3, 1] = np.inf
    with pytest.raises(Exception, match="NaN or infinity"):
        model.predict(bad)
    np.testing.assert_array_equal(np.asarray(model.predict(x)), first)  # the refused call's flag is not this call's
    del model
    gc.collect()
    assert binding.svm_resident_stats()[5] == before[5]


def test_svc_resident_predict_keeps_its_lease_between_calls():
    """Lane flag-svc-infer: repeated predicts of one fitted SVC reuse the
    lease taken by the first one (no second upload of the support rows and
    duals, no new held query), and give the same decisions, now copied
    straight from the device into the output after the device NaN test."""
    import gc
    from mojolearn import _backend

    binding = _backend.binding("_mojolearn_svm", "identical")
    if not hasattr(binding, "svm_resident_stats"):
        pytest.skip("CPU provider has no device-resident SVM store")
    gc.collect()
    x = _x(rows=80)
    y = (x[:, 0] + 0.25 * x[:, 1] > 0).astype(np.float32)
    model = ml.SVC(C=1.0, kernel="rbf", gamma=0.2).fit(x, y)
    first = np.asarray(model.decision_function(x))
    after_first = binding.svm_resident_stats()
    for _ in range(3):
        np.testing.assert_array_equal(np.asarray(model.decision_function(x)), first)
    later = binding.svm_resident_stats()
    assert later[3] == after_first[3], "a repeated predict uploaded the fitted arrays again"
    assert later[0] == after_first[0], "a repeated predict opened another lease"
    assert later[5] == after_first[5]
