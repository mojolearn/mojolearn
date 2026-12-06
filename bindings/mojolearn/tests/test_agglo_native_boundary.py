# SPDX-License-Identifier: Apache-2.0
"""Agglomerative public admission, storage and ownership seams; kernels use Mojo fixtures."""
import copy
import gc
import weakref

import numpy as np
import pytest
import mojolearn as ml


def _x():
    return np.array([[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1],
                     [4, 4], [4.1, 4], [4, 4.1], [4.1, 4.1]], dtype=np.float32)


def _model(**options):
    # AgglomerativeClustering has no `numeric_mode=` constructor parameter (its
    # fit uses the process default mode, `identical`, since c8539dd9b1); the
    # public way to pick a mode is `mojolearn.set_numeric_mode`.
    settings = dict(n_clusters=2, linkage="single", metric="euclidean",
                    prediction_data=True)
    settings.update(options)
    return ml.AgglomerativeClustering(**settings)


# prediction_data=False beside a linkage / metric with no predict rule: prediction_data=True is refused there at fit
# (lane AUDIT-WARD, 2026-12-06); this test is about the typed requests, not prediction data
@pytest.mark.parametrize("options", [{}, {"compute_distances": True}, {"linkage": "ward", "prediction_data": False},
                                     {"linkage": "average", "metric": "cosine", "prediction_data": False}])
def test_agglo_typed_requests_bypass_legacy_compute_entries(options, monkeypatch):
    from mojolearn import _backend

    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("legacy numerical entry was called")

    for name, entries in {
        "_mojolearn_linkage": ("linkage_fit",),
        "_mojolearn_x_cluster": ("x_cluster_call",),
        "_mojolearn_x_neighbors": ("x_neighbors_call",),
        "_mojolearn_density": ("labeled_reference_prepare", "labeled_reference_predict", "labeled_reference_predict_resident"),
    }.items():
        binding = _backend.binding(name, "identical")
        for entry in entries:
            monkeypatch.setattr(binding, entry, forbidden, raising=False)
    model = _model(**options)
    assert model.fit(_x() + 0.25) is model
    assert np.asarray(model.labels_).shape == (8,)
    if model.linkage == "single":
        assert np.asarray(model.predict(_x()[:2])).shape == (2,)
    assert calls == []


@pytest.mark.parametrize("route,module,factory", [
    ("solver", "_mojolearn_linkage", "hierarchy_solver_native_api_v1"),
    ("cluster", "_mojolearn_x_cluster", "hierarchy_cluster_native_api_v1"),
    ("predict", "_mojolearn_density", "dbscan_native_api_v1"),
])
def test_agglo_python_descriptor_factory_is_refused_without_call(route, module, factory, monkeypatch):
    from mojolearn import _backend

    # THE VIEW HOLD (lane typed-core-L4 wave 4d): every entry, the labeled-reference ("predict") one
    # included, is connected when a fit builds its member route; a held predict connects nothing.
    model = _model(compute_distances=route == "cluster")
    calls = []

    def forbidden():
        calls.append(True)
        raise AssertionError("Python factory was called")

    # The product connected the exact compiled module at import (`_native_family_bridge.connect_bindings`); on a
    # CPU-only install `binding()` is the `_HostBinding` facade, so patch the module the product reads.
    monkeypatch.setattr(_backend.exact_host_module(_backend.binding(module, "identical")), factory, forbidden)
    # one refusal per replaced entry: "native provider requires compiled entry <name>"
    # (bindings/neural_descriptor_pyapi_door.mojo:293)
    with pytest.raises(TypeError, match="compiled (extension )?entry"):
        model.fit(_x())
    assert calls == []


@pytest.mark.parametrize("field", ["n_clusters", "linkage", "metric", "c", "compute_full_tree",
                                    "distance_threshold", "compute_distances", "prediction_data"])
def test_agglo_rebound_scalar_protocols_are_refused_without_hooks(field):
    model = _model()
    calls = []

    class Protocol:
        @property
        def __class__(self):
            calls.append("class")
            return int

        def __int__(self):
            calls.append("int")
            return 2

        def __float__(self):
            calls.append("float")
            return 0.5

        def __bool__(self):
            calls.append("bool")
            return True

        def __eq__(self, other):
            calls.append("eq")
            return False

        def __hash__(self):
            calls.append("hash")
            return 0

        def __repr__(self):
            calls.append("repr")
            return "native"

    setattr(model, field, Protocol())
    with pytest.raises(TypeError, match="native|hooks"):
        model.fit(_x())
    assert calls == []


def test_agglo_connectivity_callback_is_refused_without_call():
    calls = []

    def connectivity(x):
        calls.append(True)
        return np.eye(len(x), dtype=np.float32)

    with pytest.raises(TypeError, match="connectivity callbacks"):
        _model(connectivity=connectivity).fit(_x())
    assert calls == []


def test_agglo_normalized_metadata_precedes_prediction_flag_refusal():
    model = _model(prediction_data=np.bool_(True), connectivity=None, compute_distances=1)
    with pytest.raises(TypeError, match="prediction_data must be a bool"):
        model.fit(_x())
    assert model._connectivity == "pairwise"
    assert model._compute_distances is True
    assert "labels_" not in vars(model)


def test_agglo_fit_predict_returns_public_label_storage():
    model = _model(compute_distances=True)
    labels = model.fit_predict(_x())
    assert np.shares_memory(np.asarray(labels), np.asarray(model.labels_))
    assert np.asarray(model.children_).shape == (7, 2)
    assert np.asarray(model.distances_).shape == (7,)


def test_agglo_predict_keeps_namespace_identity_and_fitted_snapshot():
    x = _x()
    model = _model().fit(x)
    expected = np.asarray(model.predict(_x())).copy()
    before = dict(vars(model))
    x[:] = 100
    np.testing.assert_array_equal(np.asarray(model.predict(_x())), expected)
    assert vars(model).keys() == before.keys()
    assert all(vars(model)[name] is value for name, value in before.items())


def test_agglo_rebound_reference_arrays_are_imported_once_and_repointed():
    # THE VIEW HOLD (lane typed-core-L4 wave 4d): rebound `_fit_X` / `labels_` are imported ONCE at the
    # next predict and the fields re-pointed to the new state's views; later in-place writes to the
    # caller's own arrays are not seen (the recipe's one difference), writes through the fields are.
    model = _model().fit(_x())
    refs = np.asarray(model._fit_X).copy()
    labels = np.asarray(model.labels_).copy() + 9
    model._fit_X, model.labels_ = refs, labels
    before = np.asarray(model.predict(refs)).copy()
    assert model._fit_X is not refs and model.labels_ is not labels
    np.testing.assert_array_equal(np.asarray(model.labels_), labels)
    labels += 1
    np.testing.assert_array_equal(np.asarray(model.predict(refs)), before)


def test_agglo_pickle_strips_native_residency_and_refits():
    model = _model().fit(_x())
    expected = np.asarray(model.predict(_x())).copy()
    assert "_resident_holder" not in vars(model)
    assert "_resident_holder" not in model.__getstate__()
    restored = copy.deepcopy(model)
    np.testing.assert_array_equal(np.asarray(restored.predict(_x())), expected)
    assert restored.fit(_x()) is restored
    assert model.fit(_x()) is model


def test_agglo_legacy_internal_predict_keeps_direct_uploads():
    from mojolearn import _backend, _hierarchy_impl

    model = _model().fit(_x())
    expected = np.asarray(model.predict(_x())).copy()
    binding = _backend.exact_host_module(_backend.binding("_mojolearn_density", "identical"))
    result = _hierarchy_impl._NATIVE(model, "family_xc_agglo_predict", (binding, _x()), _hierarchy_impl._NATIVE_CONTEXT)
    np.testing.assert_array_equal(np.asarray(result), expected)
    assert "_resident_holder" not in vars(model)


def test_agglo_resident_owner_does_not_keep_estimator_alive():
    model = _model().fit(_x())
    model.predict(_x())
    reference = weakref.ref(model)
    del model
    gc.collect()
    assert reference() is None


def test_agglo_default_linkage_is_ward_as_scikit_learn():
    # Andrew, 2026-12-06: the default linkage is 'ward', scikit-learn's documented default
    # (sklearn.cluster.AgglomerativeClustering(linkage='ward')), on the signature, the instance and get_params.
    import inspect
    assert inspect.signature(ml.AgglomerativeClustering).parameters["linkage"].default == "ward"
    model = ml.AgglomerativeClustering()
    assert model.linkage == "ward"
    assert model.get_params()["linkage"] == "ward"
    # The default fit is ward's x_cluster tree route (no Boruvka rounds): the two separated groups split.
    labels = np.asarray(model.fit_predict(_x()))
    assert len(set(labels[:4].tolist())) == 1 and len(set(labels[4:].tolist())) == 1 and labels[0] != labels[4]
    assert model.n_boruvka_rounds_ == -1


_PREDICTION_DATA_RULE = ("prediction_data=True needs linkage='single' with metric='euclidean' or 'l2', the only "
                         "settings with a predict rule")


@pytest.mark.parametrize("options", [{}, {"linkage": "complete"}, {"linkage": "average"},
                                     {"linkage": "single", "metric": "cosine"}])
def test_agglo_prediction_data_without_predict_rule_is_refused_at_fit(options):
    # Lane AUDIT-WARD (2026-12-06, the orchestrator's decision): prediction_data=True where predict has no rule (the
    # default linkage 'ward' included) is refused AT FIT, before any row is read, in core's words naming
    # linkage='single' (cluster/cfb_agglo_run.mojo AGGLO_PREDICTION_DATA_RULE_TEXT); nothing is fitted.
    model = ml.AgglomerativeClustering(n_clusters=2, prediction_data=True, **options)
    with pytest.raises(NotImplementedError, match=_PREDICTION_DATA_RULE):
        model.fit(_x())
    assert "labels_" not in vars(model)
    with pytest.raises(NotImplementedError, match=_PREDICTION_DATA_RULE):
        ml.AgglomerativeClustering(n_clusters=2, prediction_data=True, **options).fit_predict(_x())
    # the same settings without prediction data fit
    assert ml.AgglomerativeClustering(n_clusters=2, **options).fit(_x() + 1.0).labels_ is not None


def test_agglo_default_linkage_predict_is_refused_in_words():
    # ward has no predict rule (DEVIATION 2740 is single linkage's): a default fit keeps no rows; predict, on the
    # public path (prediction_data set after the fit) and the internal x_cluster leaf, refuses naming linkage='single'.
    from mojolearn import _backend, _hierarchy_impl

    model = ml.AgglomerativeClustering(n_clusters=2).fit(_x())
    model.set_params(prediction_data=True)
    want = "only linkage='single' with metric='euclidean' or 'l2' has a predict rule"
    with pytest.raises(NotImplementedError, match=want):
        model.predict(_x())
    binding = _backend.exact_host_module(_backend.binding("_mojolearn_density", "identical"))
    with pytest.raises(NotImplementedError, match=want):
        _hierarchy_impl._NATIVE(model, "family_xc_agglo_predict", (binding, _x()), _hierarchy_impl._NATIVE_CONTEXT)


@pytest.mark.parametrize("options", [{}, {"linkage": "average"}, {"linkage": "single", "compute_distances": True}])
def test_agglo_tree_route_dense_bound_is_refused_before_allocation(options):
    # Lane AUDIT-WARD: the tree route (the default ward, every linkage off the single-linkage solver route) keeps the
    # dense n x n float32 matrix, which its GPU kernels index with a 32-bit int: past 46,340 rows it is refused in
    # words before anything is allocated, on every column (46,341 x 1 rows are 185 KB; the matrix would be 8.0 GiB).
    linkage = options.get("linkage", "ward")
    x = np.zeros((46341, 1), dtype=np.float32)
    with pytest.raises(ValueError, match=r"n_rows=46341 > 46340; linkage='%s' builds its tree from the dense n x n "
                                         r"float32 dissimilarity matrix \(8\.0 GiB at this n\)" % linkage):
        ml.AgglomerativeClustering(n_clusters=2, **options).fit(x)


@pytest.mark.parametrize("value", [np.array(7), np.array([7])])
def test_agglo_refusal_does_not_invoke_numpy_formatters(value):
    calls = []

    def forbidden(value):
        calls.append(True)
        raise AssertionError("array formatter was called")

    with np.printoptions(formatter={"all": forbidden}):
        with pytest.raises(NotImplementedError, match="c=.*refused"):
            _model(c=value).fit(_x())
    assert calls == []
