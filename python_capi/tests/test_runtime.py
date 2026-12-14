# SPDX-License-Identifier: Apache-2.0
"""The runtime's own cases over the REAL library that have no other coverage yet (python_capi/mojolearn_capi/_runtime.py):
fitted attributes and their cache, labels through the core, parameters carried across a fit, splitters, grids,
partial_fit, a function's conditional outputs, model files. Independent tests, no shared state (pytest -n <cores>).

Agent task w260 (2026-12-14): the file imported the deleted test_conformance.py for its fixture and failed at
collection; the fixture is literal now. Its 28 tests whose behaviour is covered elsewhere went to the Python forms
test (python_capi/tests/test_stub_forms.py) and the cases; each kept test's row in
~/mojolearn-evidence/briefs-20261214/w260-map.tsv says what it still waits on (most: the stand-in's fitted
attributes, w260-stand-in-needs.md, or a member case)."""
import array
import copy
import pickle
import threading

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _generated_estimators as gen  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

#: two separated groups of six rows, three features (float64), and their class codes (data only, no expectation)
X = np.array([[0.1 * ((3 * i + j) % 5) + (4.0 if i >= 6 else 0.0) for j in range(3)] for i in range(12)],
             dtype=np.float64)
CODES = np.array([0] * 6 + [1] * 6, dtype=np.int64)
COLUMN = ml.column()


def kmeans(**kw):
    kw.setdefault("n_clusters", 2)
    kw.setdefault("random_state", 7)
    return gen.KMeans(**kw)


def make():
    """The classifier the text-label and pickling tests fit."""
    return gen.LogisticRegression(max_iter=100)


def need(name):
    """The generated class `name`, or a skip naming why (not offered at this schema)."""
    cls = getattr(gen, name, None)
    if cls is None:
        pytest.skip("%s is not offered at this schema (see _generated_estimators.py's header)" % name)
    return cls


def test_an_unfitted_attribute_is_not_there():
    m = kmeans()
    with pytest.raises(Exception) as info:
        m.cluster_centers_
    assert isinstance(info.value, AttributeError)  # NotFittedError is an AttributeError: hasattr answers False
    assert rt.core_text(info.value).startswith("NotFittedError: ")
    assert not hasattr(m, "cluster_centers_")
    assert hasattr(m.fit(X), "cluster_centers_")


def test_every_layout_predicts_as_the_array():
    # (the descriptor half is the forms case test_every_array_is_one_descriptor_of_the_callers_memory)
    f = np.asfortranarray(X)
    tall = np.zeros((2 * X.shape[0], X.shape[1]))
    tall[::2] = X
    read_only = X.copy()
    read_only.setflags(write=False)
    m = kmeans().fit(X)
    p = m.predict(X)
    assert p.dtype == np.int32 and p.shape == (X.shape[0],)
    assert np.array_equal(m.predict(X[::-1]), p[::-1])
    for form in (f, X.astype(np.float32), tall[::2], X.tolist(), X.astype(">f8"), read_only):
        assert np.array_equal(m.predict(form), p)
    assert np.array_equal(kmeans().fit_predict(X), m.labels_)


def test_without_numpy_an_attribute_is_an_array(monkeypatch):
    m = kmeans().fit(X)
    want = m.predict(X)
    centers = m.cluster_centers_
    monkeypatch.setattr(rt, "_np", None)
    flat = array.array("d", X.ravel().tolist())
    view = memoryview(flat).cast("B").cast("d", X.shape)
    got = m.predict(view)
    assert got.typestr == "<i4" and got.tolist() == want.tolist()
    c2 = kmeans().fit(view).cluster_centers_
    assert isinstance(c2, ml.Array)
    assert np.array_equal(np.asarray(c2), centers)


def test_text_labels_and_pickling():
    text = np.where(CODES == 0, "no", "yes")
    m = make().fit(X, text)
    assert list(m.classes_) == ["no", "yes"]
    p = m.predict(X)
    assert p.dtype.kind == "U"
    r = pickle.loads(pickle.dumps(m))
    assert list(r.classes_) == ["no", "yes"]
    assert np.array_equal(r.predict(X), p)
    with pytest.raises(Exception) as info:
        make().fit(X, np.asarray([], dtype=str))
    assert "NUL" not in rt.core_text(info.value)  # the core's refusal of the empty y


def test_numeric_label_dtypes_round_trip():
    labels = (CODES * 3 + 1).astype(np.int32)
    m = make().fit(X, labels)
    assert m.classes_.dtype == np.int32 and m.classes_.tolist() == [1, 4]
    assert m.predict(X).dtype == np.int32
    r = copy.deepcopy(m)
    assert r._handle != m._handle
    assert np.array_equal(r.predict(X), m.predict(X))


def test_parameters_after_a_fit():
    m = kmeans()
    m.set_params(n_clusters=3)
    m.fit(X)
    assert m.cluster_centers_.shape == (3, X.shape[1])
    want = m.predict(X)
    m.set_params(n_clusters=2)
    assert m.get_params()["n_clusters"] == 2
    assert m.cluster_centers_.shape == (3, X.shape[1])
    assert np.array_equal(m.predict(X), want)
    m.fit(X)
    assert m.cluster_centers_.shape == (2, X.shape[1])
    m.n_clusters = 4  # an attribute set: the next fit
    m.fit(np.vstack([X, X + 0.5]))
    assert m.cluster_centers_.shape == (4, X.shape[1])
    with pytest.raises(Exception) as info:
        m.set_params(no_such_parameter=1)
    assert "no_such_parameter" in rt.core_text(info.value)
    with pytest.raises(ValueError) as info:
        m.set_params(no_such_parameter=object())
    assert "no_such_parameter" in rt.core_text(info.value)
    assert gen.KMeans()._core_param("n_clusters") == gen.KMeans().get_params()["n_clusters"]  # the schema default


def test_attributes_by_name_and_their_cache():
    m = kmeans().fit(X)
    centers = m.cluster_centers_
    assert centers.shape == (2, X.shape[1])
    assert m.cluster_centers_ is centers  # kept after the first read
    assert isinstance(m.n_iter_, int)
    assert isinstance(m.inertia_, float)
    assert m.n_features_in_ == X.shape[1]
    m.fit(X + 1.0)  # a fit clears the kept values
    assert m.cluster_centers_ is not centers


def test_different_states_on_different_threads():
    models = [kmeans(random_state=i).fit(X) for i in range(4)]
    want = [m.predict(X) for m in models]
    got = [None] * len(models)

    def run(i):
        for _ in range(20):
            got[i] = models[i].predict(X)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(models))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for a, b in zip(got, want):
        assert np.array_equal(a, b)


def test_core_version_is_the_packages():
    assert ml.core_version() == ml.__version__


def test_save_and_load_through_the_core_model_file(tmp_path):
    m = kmeans().fit(X)
    path = tmp_path / "kmeans.mojolearn"
    m.save(path)
    loaded = gen.KMeans.load(path)
    assert np.array_equal(loaded.predict(X), m.predict(X))
    assert np.array_equal(loaded.cluster_centers_, m.cluster_centers_)
    assert loaded.get_params()["n_clusters"] == 2  # the file's parameters
    assert gen.KMeans.load_bytes(m.save_bytes()).predict(X).tolist() == m.predict(X).tolist()
    with pytest.raises(Exception) as info:
        kmeans().save(tmp_path / "unfitted")
    assert "fitted" in rt.core_text(info.value)


def test_a_refit_is_sized_from_its_own_input():
    cls = need("StandardScaler")
    s = cls()
    assert s.fit_transform(X).shape == X.shape
    wide = np.hstack([X, X])
    assert s.fit_transform(wide).shape == wide.shape  # never the last fit's width (MOJOLEARN_SIZE_FIT_OUTPUT)


def test_set_params_on_a_fitted_state_keeps_the_fit():
    s = need("StandardScaler")().fit(X)
    want = s.transform(X)
    s.set_params(copy=False)
    assert s.get_params()["copy"] is False
    assert np.array_equal(s.transform(X), want)


def test_set_params_on_a_fitted_state_never_hides_a_bad_value():
    other = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    m = kmeans().fit(X)
    want = m.predict(X)
    handle = m._handle
    with pytest.raises(Exception) as info:
        m.set_params(device=other)
    assert "device" in rt.core_text(info.value) or other in rt.core_text(info.value)
    assert m.get_params()["device"] is None and m._handle == handle
    assert np.array_equal(m.predict(X), want)
    m.fit(X)


def test_named_members_of_a_list_parameter():
    meta = need("VotingClassifier")
    inner = need("LogisticRegression")()
    key = inner._PARAMS[0]
    try:
        v = meta(estimators=[("lr", inner)])
    except (TypeError, ValueError) as e:  # the core judged the list in its words
        assert rt.core_text(e)
        return
    p = v.get_params(deep=True)
    assert p["lr"] is inner and ("lr__%s" % key) in p
    v.set_params(**{"lr__%s" % key: p["lr__%s" % key]})
    assert v.get_params(deep=True)["lr"] is inner


def test_a_dict_param_is_read_back_as_one_tree():
    m = need("LogisticRegression")(class_weight={0: 1.0, 1: 2.0})
    got = m._core_param("class_weight")
    assert got == {0: 1.0, 1: 2.0} and all(type(k) is int for k in got)


@pytest.mark.parametrize("labels", [("a.b", "@form", "notices"), ("0", "1")])
def test_scores_keys_share_one_table(labels):
    y = np.repeat(labels, 4)
    x = np.arange(len(y) * 2, dtype=np.float64).reshape(-1, 2)
    scores = gen.LogisticRegressionCV(cv=2).fit(x, y).scores_
    assert set(scores) == (set(labels) if len(labels) > 2 else {"1"})
    table = next(iter(scores.values()))
    assert table.ndim == 2 and all(a is table for a in scores.values())


def test_an_attribute_shaped_by_a_setting():
    cls = need("GaussianMixture")
    k, d = 2, X.shape[1]
    for kind, shape in (("full", (k, d, d)), ("diag", (k, d)), ("spherical", (k,)), ("tied", (d, d))):
        g = cls(n_components=k, covariance_type=kind, random_state=0).fit(X)
        assert np.asarray(g.covariances_).shape == shape, kind


def test_get_feature_names_out_is_text():
    cls = need("PCA")
    names = cls(n_components=2).fit(X).get_feature_names_out()
    assert len(names) == 2 and all(isinstance(n, str) for n in names)


def test_a_splitter_yields_train_and_test_rows():
    cv = need("KFold")(n_splits=3)
    folds = list(cv.split(X))
    assert len(folds) == 3 == cv.get_n_splits()
    seen = []
    for train, test in folds:
        assert not set(np.asarray(train).tolist()) & set(np.asarray(test).tolist())
        seen += np.asarray(test).tolist()
    assert sorted(seen) == list(range(X.shape[0]))


def test_parameter_grid_is_a_sequence_of_dicts():
    g = need("ParameterGrid")({"b": ["x", "y", "z"], "a": [1, 2]})
    assert len(g) == 6
    every = list(g)
    assert every[0] == {"a": 1, "b": "x"} and every[1] == {"a": 1, "b": "y"}  # keys sorted, rightmost fastest
    assert every[-1] == {"a": 2, "b": "z"}
    assert g[0] == every[0] and g[-1] == every[-1]
    assert type(every[0]["a"]) is int and type(every[0]["b"]) is str
    assert [type(c) for c in every] == [dict] * 6


def test_parameter_grid_answers_an_estimator_candidate_as_the_callers_object():
    cls, ridge = need("ParameterGrid"), need("Ridge")
    a, b = ridge(alpha=1.0), ridge(alpha=2.0)
    g = cls({"estimator": [a, b]})
    got = [c["estimator"] for c in g]
    assert got[0] is a and got[1] is b and g[1]["estimator"] is b


def test_partial_fit_takes_classes():
    cls = need("GaussianNB")
    half = X.shape[0] // 2
    rows = np.vstack([X[::2], X[1::2]])  # both classes in each half
    codes = np.concatenate([CODES[::2], CODES[1::2]])
    m = cls().partial_fit(rows[:half], codes[:half], classes=[0, 1])
    m.partial_fit(rows[half:], codes[half:])
    assert m.classes_.tolist() == [0, 1]
    text = np.where(codes == 0, "no", "yes")
    t = cls().partial_fit(rows[:half], text[:half], classes=["no", "yes"])
    t.partial_fit(rows[half:], text[half:])
    assert list(t.classes_) == ["no", "yes"]
    assert set(t.predict(X).tolist()) <= {"no", "yes"}


def test_a_functions_outputs_as_python_returns_them():
    fn = getattr(ml, "kpss_test", None)
    if fn is None:
        pytest.skip("kpss_test is not offered")
    y = np.array([[((7 * i + 3 * j) % 11) / 5.0 - 1.0 for j in range(2)] for i in range(50)], dtype=np.float32)
    alone = fn(y)
    assert not isinstance(alone, tuple)
    pair = fn(y, return_statistic=True)
    assert isinstance(pair, tuple) and len(pair) == 2
    assert np.array_equal(np.asarray(pair[0]), np.asarray(alone))


def test_a_json_output_is_the_value_it_encodes():
    assert ml.numeric_mode() == COLUMN["numeric_mode"]
    assert ml.vendor() == COLUMN["vendor"]


def test_text_labels_transform_through_the_core():
    cls = need("LabelEncoder")
    words = ["b", "a", "c", "a"]
    enc = cls().fit(words)
    assert list(enc.classes_) == ["a", "b", "c"]
    assert np.asarray(enc.transform(words)).tolist() == [1, 0, 2, 0]
    assert list(enc.inverse_transform(np.asarray([1, 0, 2], dtype=np.int32))) == ["b", "a", "c"]


def test_train_test_split_takes_its_arrays_positionally():
    from mojolearn_capi.model_selection import train_test_split
    Xs = np.arange(20, dtype=np.float64).reshape(10, 2)
    ys = np.arange(10, dtype=np.float64)
    parts = train_test_split(Xs, ys, test_size=0.2, shuffle=False)
    assert isinstance(parts, list) and len(parts) == 4  # X_train, X_test, y_train, y_test (scikit-learn's order)
    assert parts[0].shape == (8, 2) and parts[1].shape == (2, 2)
    assert np.asarray(parts[2]).tolist() == list(range(8)) and np.asarray(parts[3]).tolist() == [8.0, 9.0]


def test_a_method_spelled_as_a_module_function():
    cls = need("HDBSCAN")
    pts = np.array([[0.1 * (i % 5), 0.1 * (i % 3)] for i in range(20)]
                   + [[5.0 + 0.1 * (i % 5), 5.0 + 0.1 * (i % 3)] for i in range(20)], dtype=np.float32)
    model = cls(min_cluster_size=5, prediction_data=True).fit(pts)
    via_function = ml.hdbscan.approximate_predict(model, pts[:4])
    via_method = model.approximate_predict(pts[:4])
    assert np.array_equal(np.asarray(via_function[0]), np.asarray(via_method[0]))


def test_an_optimizer_steps_its_held_params_in_place():
    p = np.asarray([0.5, -1.0, 0.25], np.float32)
    opt = need("SGD")([p], lr=0.5)
    opt.step([np.asarray([0.25, 0.5, -0.5], np.float32)])
    assert p.tolist() == [0.375, -1.25, 0.5]
    assert opt.momentum == 0.0
