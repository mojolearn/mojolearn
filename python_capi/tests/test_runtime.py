# SPDX-License-Identifier: Apache-2.0
"""The runtime's own cases (python_capi/mojolearn_capi/_runtime.py): handle release, the error kinds, the copy rule
(a view vs a copy), the no-numpy path, text labels, pickling, parameters, attributes, scikit-learn's surface, threads,
nested estimators. Independent tests, no shared state (pytest -n <cores>)."""
import array
import copy
import gc
import pickle
import threading

import pytest

np = pytest.importorskip("numpy")

# thin-core audit (2026-12-09): the cases come from the ONE shared case file (src/capi/tests/conformance.cases), read by
# test_conformance.py's parser; there is no generated conformance_generated.py any more
from test_conformance import C  # noqa: E402

#: the estimators with a nested-estimator parameter (python_template.py's deleted `conformance_tail`: a param whose
#: reading is "estimator" or "estimator_list"), whose handle path test_nested_estimators_are_state_handles replays;
#: one not offered at this schema is skipped there
NESTED_PARAMS = [
    ("MCMC", "sampler"), ("RandomWalkMetropolis", "model"), ("HMC", "model"), ("NUTS", "model"),
    ("SplitConformalRegressor", "estimator"), ("SplitConformalClassifier", "estimator"),
    ("CrossConformalRegressor", "estimator"), ("ConformalizedQuantileRegressor", "estimator"),
    ("ParallelByteLanguageModelTrainer", "state"), ("Worker", "state"), ("Worker", "batches"), ("Worker", "trainer"),
    ("Worker", "lr_for_step"), ("BaggingClassifier", "estimator"), ("BaggingRegressor", "estimator"),
    ("AdaBoostClassifier", "estimator"), ("AdaBoostRegressor", "estimator"), ("GridSearchCV", "estimator"),
    ("RandomizedSearchCV", "estimator"), ("RFE", "estimator"), ("IterativeImputer", "estimator"),
    ("VotingClassifier", "estimators"), ("VotingRegressor", "estimators"), ("StackingClassifier", "estimators"),
    ("StackingClassifier", "final_estimator"), ("StackingRegressor", "estimators"),
    ("StackingRegressor", "final_estimator"), ("OneVsRestClassifier", "estimator"),
    ("CalibratedClassifierCV", "estimator"), ("MultiOutputRegressor", "estimator"),
    ("MultiOutputClassifier", "estimator"), ("TreeExplainer", "model"), ("KernelExplainer", "model"),
    ("PermutationExplainer", "model"), ("GaussianProcessRegressor", "kernel"), ("GaussianProcessClassifier", "kernel"),
    ("Sum", "k1"), ("Sum", "k2"), ("Product", "k1"), ("Product", "k2"), ("CausalLM", "plan"),
    ("ParallelCausalLM", "plan"), ("CausalLMState", "owner"), ("Mamba1DecodeSession", "block"),
    ("Mamba1DecodeSession", "state"), ("Mamba2DecodeSession", "block"), ("Mamba2DecodeSession", "state"),
    ("Mamba3DecodeSession", "block"), ("Mamba3DecodeSession", "state"), ("TransformerDecodeSession", "block"),
    ("TransformerDecodeSession", "state"), ("SGD", "lr_schedule"), ("Adam", "lr_schedule"), ("AdamW", "lr_schedule"),
    ("ParallelForestPredictor", "estimator"), ("ParallelQueries", "estimator"), ("ReferenceShardedNeighbors", "estimator"),
    ("ParticleFilter", "model")]

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _generated_estimators as gen  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

FX = C.FIXTURES["shared"]
X = np.asarray(FX["x"], dtype=np.float64).reshape(FX["rows"], FX["cols"])
CODES = np.asarray(FX["y_codes"], dtype=np.int64)
COLUMN = ml.column()


def kmeans(**kw):
    kw.setdefault("n_clusters", 2)
    kw.setdefault("random_state", 7)
    return gen.KMeans(**kw)


def labelled_case():
    """The first served classifier case of the conformance table (the text-label and pickling tests use it)."""
    for c in C.CASES:
        if c["labels"] and c["fixture"] == "shared":
            return c
    pytest.skip("no served classifier at this schema")


def make(case):
    return getattr(gen, case["estimator"])(**{k: (np.asarray(v) if isinstance(v, list) else v)
                                              for k, v in case["construct"]})


# ---- loading


def test_column_and_names():
    col = ml.column()
    assert col["device"] in ("cpu", "gpu")
    assert col["numeric_mode"] in ("identical", "fast")
    assert col["vendor"] in ("cpu", "metal", "cuda", "hip")
    assert "KMeans" in ml.estimator_names()
    assert ml.KMeans is gen.KMeans


# ---- lifetime


def test_close_is_idempotent_and_a_closed_estimator_refuses():
    m = kmeans()
    assert m._handle != 0
    m.close()
    assert m._handle == 0
    m.close()  # twice: nothing to free
    with pytest.raises(RuntimeError, match="has been closed"):  # the core's words (core12)
        m.fit(X)
    with kmeans() as k:
        k.fit(X)
    assert k._handle == 0


def test_the_collector_frees():
    for _ in range(200):
        kmeans().fit(X)  # dropped at once: freed by their finalizers
    gc.collect()
    m = kmeans().fit(X)
    fin = m._finalizer
    assert fin.alive
    del m
    gc.collect()
    assert not fin.alive


# ---- errors


def test_error_kinds_keep_the_core_text():
    e = rt._exception("ValueError: n_clusters=0 should be >= 1")
    assert type(e) is ValueError
    assert str(e) == "n_clusters=0 should be >= 1"
    assert rt.core_text(e) == "ValueError: n_clusters=0 should be >= 1"
    e = rt._exception("KeyError: 'no_such'")
    assert isinstance(e, KeyError) and str(e) == "'no_such'"
    e = rt._exception("NotFittedError: This KMeans instance is not fitted yet.")
    assert isinstance(e, ml.NotFittedError) and isinstance(e, AttributeError) and isinstance(e, ValueError)
    e = rt._exception("HostIForestKernelError: a word Python has no class for")
    assert isinstance(e, ml.MojolearnError) and e.kind == "HostIForestKernelError"
    e = rt._exception("no class word at all")
    assert isinstance(e, ml.MojolearnError)


def test_names_the_core_cannot_carry_are_refused():
    # (lane fix-py: every dict is ONE TREE value since core-audit3 C3 / lane final-adapt, its keys NUL-ended texts of
    # their own nodes: a unit separator in a key is carried, only a NUL cannot be; this test still said the deleted
    # DICT form, keys joined by the unit separator)
    with pytest.raises(ValueError, match="NUL"):
        rt._pack(rt._Named(), b"class_weight", {"a\0b": 1.0, "c": 2.0}, "")
    with pytest.raises(ValueError, match="NUL"):
        rt._pack(rt._Named(), b"name", "a\0b", "")  # a plain text value: only a NUL cannot be carried
    named = rt._pack(rt._Named(), b"class_weight", {"a\x1fb": 1.0, "c": 2.0}, "")
    # (lane core-asks item 2 c: a builtin dict goes UNTYPED; the core reads its keys where the type takes an array only)
    assert named.kinds == [rt._TREE_KIND | rt.VALUE_UNTYPED] and named.integers == [5]  # the root and two entries
    with pytest.raises(ValueError, match="cannot"):
        rt._check_joined(b"estimators", ["a\x1fb"], "the name")  # a list's names ARE joined by the unit separator


def test_core_refusals_raise_their_class():
    with pytest.raises(TypeError, match="bogus_name"):
        gen.KMeans(bogus_name=1)  # Python's own words: the signature is scikit-learn's
    with pytest.raises(Exception) as info:
        kmeans(init=None).fit(X)  # the conformance refusal of KMeans' init, at fit
    assert rt.core_text(info.value).startswith("TypeError: ")


def test_an_unfitted_attribute_is_not_there():
    m = kmeans()
    with pytest.raises(Exception) as info:
        m.cluster_centers_
    assert isinstance(info.value, AttributeError)  # NotFittedError is an AttributeError: hasattr answers False
    assert rt.core_text(info.value).startswith("NotFittedError: ")
    assert not hasattr(m, "cluster_centers_")
    assert hasattr(m.fit(X), "cluster_centers_")


# ---- arrays: the copy rule


def test_view_or_copy():
    # lane py-thin (core10 M3): every array is ONE strided descriptor of the caller's own memory, never copied here:
    # the core admits a dense one of an accepted dtype by pointer and converts any other once
    f = np.asfortranarray(X)
    tall = np.zeros((2 * X.shape[0], X.shape[1]))
    tall[::2] = X
    big_endian = X.astype(">f8")
    reversed_rows = X[::-1]
    read_only = X.copy()
    read_only.setflags(write=False)
    for a in (X, f, X.astype(np.float32), np.round(X * 4).astype(np.int64), tall[::2], X.astype(np.float16),
              big_endian, reversed_rows, np.asfortranarray(X)[:, ::2], read_only, X[:, 0]):
        found = rt._array_in(a, "X")
        assert found.dtype == rt.LAYOUT_STRIDED and not found.copied
        d = found.keep[0]
        assert d.data == a.__array_interface__["data"][0] and d.rank == a.ndim  # the caller's memory, its rank
        assert list(d.strides[:a.ndim]) == list(a.strides)
    assert rt._array_in(big_endian, "X").keep[0].flags & rt._W["STRIDED_SWAP"]
    assert rt._array_in(X.tolist(), "X").copied  # a list: laid out once (a list has no memory)
    m = kmeans().fit(X)
    p = m.predict(X)
    assert p.dtype == np.int32 and p.shape == (X.shape[0],)
    assert np.array_equal(m.predict(reversed_rows), p[::-1])
    for form in (f, X.astype(np.float32), tall[::2], X.tolist(), big_endian, read_only):
        assert np.array_equal(m.predict(form), p)
    # the training rows' output of fit_predict is the fit's labels_
    assert np.array_equal(kmeans().fit_predict(X), m.labels_)


def test_without_numpy(monkeypatch):
    m = kmeans().fit(X)
    want = m.predict(X)
    centers = m.cluster_centers_
    monkeypatch.setattr(rt, "_np", None)
    flat = array.array("d", X.ravel().tolist())
    view = memoryview(flat).cast("B").cast("d", X.shape)
    got = m.predict(view)
    assert isinstance(got, ml.Array)
    assert got.shape == want.shape and got.typestr == "<i4"
    assert got.tolist() == want.tolist()
    assert np.array_equal(np.asarray(got), want)  # numpy views the Array through __array_interface__, no copy
    m2 = kmeans().fit(view)
    c2 = m2.cluster_centers_
    assert isinstance(c2, ml.Array)
    assert np.array_equal(np.asarray(c2), centers)
    with pytest.raises(TypeError):
        m.predict(X.tolist())  # a list is not converted without numpy
    restored = pickle.loads(pickle.dumps(got))
    assert restored == got


# ---- labels


def test_text_labels_and_pickling():
    case = labelled_case()
    text = np.where(CODES == 0, "no", "yes")
    m = make(case).fit(X, text)
    assert list(m.classes_) == ["no", "yes"]
    p = m.predict(X)
    assert p.dtype.kind == "U"
    r = pickle.loads(pickle.dumps(m))
    assert list(r.classes_) == ["no", "yes"]
    assert np.array_equal(r.predict(X), p)
    with pytest.raises(ValueError, match="NUL"):
        make(case).fit(X, ["a\0b" if c else "c" for c in CODES])
    # no labels at all: the core's refusal of the empty y, not the runtime's NUL refusal
    with pytest.raises(Exception) as info:
        make(case).fit(X, np.asarray([], dtype=str))
    assert "NUL" not in rt.core_text(info.value)


def test_numeric_label_dtypes_round_trip():
    case = labelled_case()
    labels = (CODES * 3 + 1).astype(np.int32)
    m = make(case).fit(X, labels)
    assert m.classes_.dtype == np.int32 and m.classes_.tolist() == [1, 4]
    assert m.predict(X).dtype == np.int32
    r = copy.deepcopy(m)
    assert r._handle != m._handle
    assert np.array_equal(r.predict(X), m.predict(X))


# ---- pickling, copies


def test_pickle_and_copies_make_new_states():
    m = kmeans().fit(X)
    for r in (pickle.loads(pickle.dumps(m)), copy.copy(m), copy.deepcopy(m)):
        assert r._handle != m._handle
        assert np.array_equal(r.predict(X), m.predict(X))
        if COLUMN["numeric_mode"] == "identical":
            assert r.fitted_digest() == m.fitted_digest()
    u = pickle.loads(pickle.dumps(kmeans(n_clusters=3)))
    assert u.get_params()["n_clusters"] == 3 and not u.__sklearn_is_fitted__()


# ---- parameters


def test_parameters():
    m = kmeans()
    assert m.get_params()["n_clusters"] == 2
    assert m._core_param("n_clusters") == 2
    assert gen.KMeans()._core_param("n_clusters") == gen.KMeans().get_params()["n_clusters"]  # the schema default
    m.set_params(n_clusters=3)
    assert m._core_param("n_clusters") == 3
    m.fit(X)
    assert m.cluster_centers_.shape == (3, X.shape[1])
    # after a fit (ABI 10): the core keeps the fit under the new value, or (its blocks no longer mean the same) the
    # value takes effect at the next fit, as in scikit-learn; either way the fitted model still predicts from its fit
    want = m.predict(X)
    m.set_params(n_clusters=2)
    assert m.get_params()["n_clusters"] == 2
    assert m.cluster_centers_.shape == (3, X.shape[1])
    assert np.array_equal(m.predict(X), want)
    m.fit(X)
    assert m.cluster_centers_.shape == (2, X.shape[1])
    assert m._core_param("n_clusters") == 2
    m.n_clusters = 4  # an attribute set: the next fit
    m.fit(np.vstack([X, X + 0.5]))
    assert m.cluster_centers_.shape == (4, X.shape[1])
    with pytest.raises(Exception) as info:
        m.set_params(no_such_parameter=1)
    assert "no_such_parameter" in rt.core_text(info.value)
    with pytest.raises(ValueError) as info:
        m.set_params(no_such_parameter=object())  # a value the runtime cannot pack: still the core's words
    assert "no_such_parameter" in rt.core_text(info.value)
    # a CONSTRUCT-stage value refused when the fitted estimator is made again keeps it usable (its fitted state is
    # kept, never freed into a "closed" handle) and the next fit refuses again (KMeans' device: capi/mojolearn_estimators.h
    # "construct"; another column's device is refused in words)
    fitted = kmeans().fit(X)
    want = fitted.predict(X)
    # (audit adopt-py, round 8 "device='gpu' needs a GPU build" raised at the assignment: set_params on a fitted state
    # makes a scratch state from the values, so a value the core refuses is raised NOW, the parameters left as they
    # were (the runtime's set_params rule); a value it only refuses at the fit is refused there. Either way the fitted
    # estimator stays usable)
    try:
        fitted.device = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    except ValueError:
        assert fitted.get_params()["device"] is None  # refused at the set: nothing changed
    else:
        with pytest.raises(Exception):
            fitted.fit(X)
        assert fitted._handle != 0 and np.array_equal(fitted.predict(X), want)
        with pytest.raises(Exception):
            fitted.fit(X)
    assert fitted._handle != 0 and np.array_equal(fitted.predict(X), want)
    fitted.device = None
    assert fitted.fit(X).cluster_centers_.shape == (2, X.shape[1])
    assert repr(kmeans()) == "KMeans(n_clusters=2, random_state=7)"
    assert repr(gen.KMeans()) == "KMeans()"


def test_sklearn_surface():
    sklearn = pytest.importorskip("sklearn")
    from sklearn.base import clone, is_classifier, is_regressor
    m = kmeans()
    c = clone(m)
    assert c is not m and c.get_params() == m.get_params()
    assert not is_classifier(m)
    assert is_regressor(gen.LinearRegression()) if hasattr(gen, "LinearRegression") else True
    from sklearn.utils.validation import check_is_fitted
    with pytest.raises(Exception):
        check_is_fitted(m)
    check_is_fitted(m.fit(X))
    assert sklearn is not None


# ---- attributes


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


# ---- threads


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


# ---- nested estimators


@pytest.mark.parametrize("meta,param", NESTED_PARAMS)
def test_nested_estimators_are_state_handles(meta, param):
    if not hasattr(gen, meta):
        pytest.skip("%s is not offered at this schema" % meta)
    inner = gen.LinearRegression() if hasattr(gen, "LinearRegression") else kmeans()
    try:
        outer = getattr(gen, meta)(**{param: inner})
    except (TypeError, ValueError, NotImplementedError) as e:  # the core judged the nested estimator in its words
        # (w10-python: TreeExplainer refuses a model of no tree family in the old door's NotImplementedError words, the
        # shared case csmoke_a cases2_misca2_tree_explainer_of_a_linear_model; the tuple named two classes only)
        assert rt.core_text(e)
        return
    inner.close()  # cloned at construction: the outer estimator does not need it
    assert outer._handle != 0


# ---- lane A3-PYTHON (ABI 10): one test per capability; each fails if its capability is wrong


def need(name):
    """The generated class `name`, or a skip naming why (not offered at this schema)."""
    cls = getattr(gen, name, None)
    if cls is None:
        pytest.skip("%s is not offered at this schema (see _generated_estimators.py's header)" % name)
    return cls


class _FakeEntry:
    def __init__(self, value):
        self.value = value

    def __call__(self, *args):
        return self.value


class _FakeLibrary:
    """A library object with only some entries (the round-two failure: an ABI 9 library)."""

    def __init__(self, abi):
        self.mojolearn_core_abi_version = _FakeEntry(abi)


def test_abi_version_is_read_first_and_a_missing_entry_is_named():
    # (lane fix-py: the version is the runtime's own, RUNTIME_ABI, read from the module, not the ABI 10 literal this
    # test was written at; round5: "assert 15 == 10")
    from mojolearn_capi import _generated_constants as K
    abi = rt.RUNTIME_ABI
    assert rt._library_abi(rt._LIB) == K.ABI_VERSION == abi
    with pytest.raises(rt.LibraryError) as info:
        rt._library_abi(_FakeLibrary(abi - 1))
    assert "version %d" % (abi - 1) in str(info.value) and "needs version %d" % abi in str(info.value)
    with pytest.raises(rt.LibraryError) as info:
        rt._declare(_FakeLibrary(abi), abi)  # reports the version, lacks every other entry: the first one is named
    text = str(info.value)
    first = next(name for name in rt._SIGNATURES if not hasattr(_FakeLibrary(abi), name))
    assert "reports C API version %d" % abi in text and ("has no %s," % first) in text  # the first one it lacks


def test_core_version_numeric_mode_and_vendor_used():
    assert ml.core_version() == ml.__version__
    m = kmeans()  # needs no fit
    assert m.numeric_mode_used() == COLUMN["numeric_mode"]
    assert m.vendor_used() == COLUMN["vendor"]


def test_save_and_load_through_the_core_model_file(tmp_path):
    m = kmeans().fit(X)
    path = tmp_path / "kmeans.mojolearn"
    m.save(path)
    loaded = gen.KMeans.load(path)
    assert loaded._fitted and loaded._handle != m._handle
    assert np.array_equal(loaded.predict(X), m.predict(X))
    assert np.array_equal(loaded.cluster_centers_, m.cluster_centers_)
    assert loaded.get_params()["n_clusters"] == 2  # the file's parameters
    assert gen.KMeans.load_bytes(m.save_bytes()).predict(X).tolist() == m.predict(X).tolist()
    with pytest.raises(Exception) as info:
        kmeans().save(tmp_path / "unfitted")
    assert "fitted" in rt.core_text(info.value)
    with pytest.raises(ValueError, match="device"):
        gen.KMeans.load(path, device="tpu")


def test_clone_is_the_cores():
    m = kmeans().fit(X)
    c = m.__sklearn_clone__()
    assert c is not m and c._handle != m._handle and not c._fitted
    assert c.get_params() == m.get_params()
    assert c._core_param("n_clusters") == 2 and c._core_param("random_state") == 7
    assert np.array_equal(c.fit(X).predict(X), m.predict(X))
    m.n_clusters = 3  # pending (not sent yet): the clone carries it
    assert m.__sklearn_clone__()._core_param("n_clusters") == 3


def test_a_refit_is_sized_from_its_own_input():
    cls = need("StandardScaler")
    if not hasattr(cls, "fit_transform"):
        pytest.skip("StandardScaler.fit_transform is not offered")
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
    # lane AUDIT-A3-PYTHON: a value the core refuses is raised by set_params itself (the old package's constructor
    # checks), never deferred into the next fit; the estimator, its parameters and its fit are left as they were
    other = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    m = kmeans().fit(X)
    want = m.predict(X)
    handle = m._handle
    with pytest.raises(Exception) as info:
        m.set_params(device=other)
    assert "device" in rt.core_text(info.value) or other in rt.core_text(info.value)
    # (lane fix-py: `_pending` was deleted with ABI 14's pending set, core-params row 16; the core holds a waiting
    # value)
    assert m.get_params()["device"] is None and m._handle == handle
    assert np.array_equal(m.predict(X), want)
    m.fit(X)  # nothing pending: the next fit is an ordinary one


def test_an_attribute_change_goes_to_the_same_state():
    # lane AUDIT-A3-PYTHON: `est.copy = False` then fit sets the value on the SAME state (the core's set_params), so a
    # warm_start fit continues as scikit-learn's does; a new state is made only where the core cannot carry the fit
    s = need("StandardScaler")().fit(X)
    handle = s._handle
    s.copy = False
    s.fit(X)
    assert s._handle == handle and s._core_param("copy") is False  # (`_pending` deleted with ABI 14's pending set)


def test_named_members_of_a_list_parameter():
    # lane AUDIT-A3-PYTHON: scikit-learn's _BaseComposition surface (VotingClassifier's estimators=[('lr', ...)])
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


def test_a_user_subclass_keeps_its_own_parameters():
    # lane AUDIT-A3-PYTHON: scikit-learn reads a subclass's own signature (the old package connects it too)
    class Tagged(gen.KMeans):
        def __init__(self, n_clusters=2, random_state=7, tag="t"):
            super().__init__(n_clusters=n_clusters, random_state=random_state)
            self.tag = tag

    m = Tagged(tag="x")
    assert m.get_params()["tag"] == "x"  # (lane thin3-core: the unused `_get_param_names` deleted)
    m.set_params(tag="y")
    assert m.tag == "y"
    for c in (m.__sklearn_clone__(), copy.deepcopy(m)):  # deepcopy: __reduce__'s path (a local class does not pickle)
        assert type(c) is Tagged and c.tag == "y" and c.get_params()["n_clusters"] == 2


def test_get_param_items():
    cls = need("MinMaxScaler")
    m = cls(feature_range=(-1.0, 2.0))
    assert m._core_param("feature_range") == (-1.0, 2.0)


def test_a_dict_param_is_sent_and_read_as_one_tree():
    # lane final-adapt: every dict goes as ONE TREE (the core decodes a flat dict of numbers as its DICT) and a DICT or
    # nested value is read back whole (lane adopt-py: from the one mojolearn_estimator_get_params RESULT, its keys by
    # THE KEY SEGMENTS), a whole numeric key as an int
    named = rt._pack(rt._Named(), b"class_weight", {0: 1.0, 1: 2.0}, "dict")
    assert named.kinds[0] == rt._TREE_KIND | rt.VALUE_UNTYPED  # (lane core-asks item 2 c: the core decides)
    m = need("LogisticRegression")(class_weight={0: 1.0, 1: 2.0})
    got = m._core_param("class_weight")
    assert got == {0: 1.0, 1: 2.0} and all(type(k) is int for k in got)


def test_the_four_forms_go_untyped_whatever_the_parameter():
    # lane core-asks (item 2; was `_pack`'s reads of the parameter's value type): a byte string, a function of this
    # package, a class and a tuple holding None go as Python holds them, marked
    # MOJOLEARN_VALUE_UNTYPED, the same whatever value type the parameter states; the core reads each by that type
    for vtype in ("", "array|None", "bytes", "tuple"):
        named = rt._pack(rt._Named(), b"k", b"\x00ab", vtype)
        assert named.kinds == [rt._BYTES_KIND | rt.VALUE_UNTYPED] and named.integers == [1]
        named = rt._pack(rt._Named(), b"k", bytearray(b"\x00ab"), vtype)
        assert named.kinds == [rt._BYTES_KIND | rt.VALUE_UNTYPED] and named.numbers == [1.0]
        named = rt._pack(rt._Named(), b"k", (None, 1e-3), vtype)
        assert named.kinds == [rt._TREE_KIND | rt.VALUE_UNTYPED] and named.integers == [3]
        named = rt._pack(rt._Named(), b"k", int, vtype)
        assert named.kinds == [rt._CALLABLE_KIND | rt.VALUE_UNTYPED] and named.numbers == [1.0]  # a type
        assert named.tuples[0]  # its name's address


def test_iterable_array_admission():
    values = iter([1, 2, 3])
    for refused in (values, range(2**100)):
        named = rt._pack(rt._Named(), b"k", refused, "")
        assert named.kinds == [rt._OBJECT_KIND]
    assert next(values) == 1
    for admitted in (values, range(2), {1: object(), 2: object()}):
        named = rt._pack(rt._Named(), b"k", admitted, "array")
        assert named.kinds == [rt._VALUE["tuple"]] and named.integers == [2]


@pytest.mark.parametrize("labels", [("a.b", "@form", "notices"), ("0", "1")])
def test_scores_keys_share_one_table(labels):
    y = np.repeat(labels, 4)
    x = np.arange(len(y) * 2, dtype=np.float64).reshape(-1, 2)
    scores = gen.LogisticRegressionCV(cv=2).fit(x, y).scores_
    assert set(scores) == (set(labels) if len(labels) > 2 else {"1"})
    table = next(iter(scores.values()))
    assert table.ndim == 2 and all(a is table for a in scores.values())


def test_texts_and_integers_value_kinds():
    named = rt._pack(rt._Named(), b"k", ["a", "bc"], "list")
    assert named.kinds == [rt._VALUE["texts"]] and named.integers == [2]
    assert named.texts[0] == b"a\0bc\0"
    named = rt._pack(rt._Named(), b"k", np.asarray([1, 2 ** 60], dtype=np.int64), "list|None")
    assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED] and named.integers == [2]
    named = rt._pack(rt._Named(), b"k", np.asarray([1, 2], dtype=np.int64), "array|None")
    # lane py-thin (core10 M4): an int array is INTEGERS by its type, described; the core makes it the param's ARRAY
    assert named.kinds == [rt._VALUE["integers"] | rt.VALUE_STRIDED]
    named = rt._pack(rt._Named(), b"k", np.asarray([1.5, 2.0]), "array|None")
    assert named.kinds == [rt._VALUE["array"] | rt.VALUE_STRIDED]
    named = rt._pack(rt._Named(), b"k", (1.0, "a", 2.0), "tuple")
    assert named.kinds == [rt._TREE_KIND]  # (core10 M5: a mixed tuple is a TREE; the core refuses it in words)
    with pytest.raises(ValueError, match="NUL"):
        rt._pack(rt._Named(), b"k", ["a\0b"], "list")


def test_arrays_the_core_converts_are_described_never_copied():
    # ABI 14 (core-admission rows 1-3): another dtype, a strided view, a datetime of any unit: one descriptor, no copy
    for a in (np.asarray([[True, False]]), np.zeros((3, 4))[:, ::2], np.asarray(["2020-01-01"], "datetime64[D]")):
        found = rt._array_in(a, "X")
        assert found.dtype & rt.LAYOUT_STRIDED and not found.copied
    # the two readers that take no descriptor (a dst, a sparse part) keep the dense pointer (lane last-py, core11 R3:
    # a method's array block is described now, `_array_in` has no dense argument)
    dense = rt._dense_in(X, rt._CORE_REALS, (1, 2), "X")
    assert dense.dtype == rt.DTYPE_F64 and dense.addr == X.__array_interface__["data"][0]
    block = rt._function_array(X, "X")[0]
    assert block.dtype & rt.LAYOUT_STRIDED and not block.copied
    d = rt._strided_in(np.asarray(["2020-01-01"], "datetime64[s]"), "t").keep[0]
    assert d.dtype == rt._W["DTYPE_DATETIME"] and d.unit == 7 and d.rank == 1


def test_an_array_is_described_in_the_dtype_it_was_made():
    # lane final-adapt (del-py doubt): "<u2" is uint16's and the core's bfloat16 words' typestr alike; an Array made as
    # uint16 is described U16, only an Array of the core's bfloat16 words BF16, through its copies, views and pickles
    u16 = rt.Array.from_buffer(array.array("H", [1, 2, 3, 4]))
    assert rt._descriptor(rt._strided_in(u16, "a")).dtype == rt._W["DTYPE_U16"]
    bf16 = rt.Array(bytearray(8), "<u2", (2, 2), True)
    for a in (bf16, bf16.copy(), bf16.reshape(4), pickle.loads(pickle.dumps(bf16)), rt._rows_part(bf16, 1, 1)):
        assert rt._descriptor(rt._strided_in(a, "a")).dtype == rt.DTYPE_BF16
    assert u16.reshape(2, 2) != bf16
    labels = rt.Array(bytearray(6), "<u2", (3,))  # (`_empty`'s Array of a uint16 answer: no flag)
    assert rt._descriptor(rt._strided_in(labels, "a")).dtype == rt._W["DTYPE_U16"]


def test_an_attribute_shaped_by_a_setting():
    cls = need("GaussianMixture")
    k, d = 2, X.shape[1]
    for kind, shape in (("full", (k, d, d)), ("diag", (k, d)), ("spherical", (k,)), ("tied", (d, d))):
        g = cls(n_components=k, covariance_type=kind, random_state=0).fit(X)
        assert np.asarray(g.covariances_).shape == shape, kind


def test_get_feature_names_out_is_text():
    cls = need("PCA")
    if not hasattr(cls, "get_feature_names_out"):
        pytest.skip("PCA.get_feature_names_out is not offered")
    names = cls(n_components=2).fit(X).get_feature_names_out()
    assert len(names) == 2 and all(isinstance(n, str) for n in names)


def test_a_splitter_yields_train_and_test_rows():
    cls = need("KFold")
    cv = cls(n_splits=3)
    folds = list(cv.split(X))
    assert len(folds) == 3 == cv.get_n_splits()
    seen = []
    for train, test in folds:
        assert not set(np.asarray(train).tolist()) & set(np.asarray(test).tolist())
        seen += np.asarray(test).tolist()
    assert sorted(seen) == list(range(X.shape[0]))


def test_parameter_grid_is_a_sequence_of_dicts():
    cls = need("ParameterGrid")
    g = cls({"b": ["x", "y", "z"], "a": [1, 2]})
    assert len(g) == 6
    every = list(g)
    assert every[0] == {"a": 1, "b": "x"} and every[1] == {"a": 1, "b": "y"}  # keys sorted, rightmost fastest
    assert every[-1] == {"a": 2, "b": "z"}
    assert g[0] == every[0] and g[-1] == every[-1]
    # lane adopt-py (core-forms B3): the core answers each candidate's VALUES (was: positions mapped onto the caller's
    # lists here); a value keeps its Python type
    assert type(every[0]["a"]) is int and type(every[0]["b"]) is str
    assert [type(c) for c in every] == [dict] * 6


def test_parameter_grid_answers_an_estimator_candidate_as_the_callers_object():
    # core-forms B3 / AUDIT ADDENDA: an estimator candidate is the handle GIVEN (MOJOLEARN_DTYPE_ESTIMATOR), read back
    # as the caller's own object (`_note_nested` walks the grid's candidate lists)
    cls, ridge = need("ParameterGrid"), need("Ridge")
    a, b = ridge(alpha=1.0), ridge(alpha=2.0)
    g = cls({"estimator": [a, b]})
    got = [c["estimator"] for c in g]
    assert got[0] is a and got[1] is b and g[1]["estimator"] is b


def test_partial_fit_takes_classes():
    cls = need("GaussianNB")
    if not hasattr(cls, "partial_fit"):
        pytest.skip("GaussianNB.partial_fit is not offered")
    half = X.shape[0] // 2
    m = cls().partial_fit(X[:half], CODES[:half], classes=[0, 1])
    m.partial_fit(X[half:], CODES[half:])
    assert m.classes_.tolist() == [0, 1]
    text = np.where(CODES == 0, "no", "yes")
    t = cls().partial_fit(X[:half], text[:half], classes=["no", "yes"])
    t.partial_fit(X[half:], text[half:])
    assert list(t.classes_) == ["no", "yes"]
    assert set(t.predict(X).tolist()) <= {"no", "yes"}


class _FakeCSR:
    """The attributes a scipy.sparse CSR matrix has (SciPy is never imported)."""
    format = "csr"

    def __init__(self):
        self.shape = (2, 3)
        self.data = np.asarray([1.0, 2.0, 3.0])
        self.indices = np.asarray([0, 2, 1], dtype=np.int32)
        self.indptr = np.asarray([0, 2, 3], dtype=np.int32)
        self.nnz = 3
        self.has_canonical_format = True


def test_sparse_x_is_one_descriptor_by_pointer():
    s = _FakeCSR()
    found = rt._x_in(s)
    assert found.dtype == rt.LAYOUT_SPARSE and (found.rows, found.cols) == (2, 3) and not found.copied
    d = found.keep[0]
    assert (d.layout, d.rows, d.cols, d.nnz) == (rt.SPARSE_CSR, 2, 3, 3)
    # (lane fix-py: since core12 (last-py N2) each part is its own rank-1 strided descriptor, MOJOLEARN_SPARSE_
    # STRIDED_PARTS, its dtype word in the part; the sparse descriptor's three addresses are the parts' descriptors and
    # its dtype words are unread (0). This test still said the counted dense parts)
    import ctypes
    for address, keep, part, code in ((d.data, found.keep[1], s.data, rt.DTYPE_F64),
                                      (d.indices, found.keep[2], s.indices, rt.DTYPE_I32),
                                      (d.pointers, found.keep[3], s.indptr, rt.DTYPE_I32)):
        strided = keep[0]
        assert address == ctypes.addressof(strided) and strided.rank == 1 and strided.dtype == code
        assert strided.data == part.__array_interface__["data"][0]  # the caller's memory, by pointer
    assert d.flags == rt.SPARSE_CANONICAL | rt.SPARSE_STRIDED_PARTS and ctypes_sizeof(d) == 8 * 12
    assert "scipy" not in rt.__dict__


def ctypes_sizeof(x):
    import ctypes
    return ctypes.sizeof(x)


def test_out_is_the_callers_buffer():
    out = np.empty((2, 3), dtype=np.float32)
    addr, rank, shape, code = rt._out_buffer(out, "out")
    assert addr == out.__array_interface__["data"][0] and rank == 2 and list(shape) == [2, 3]
    assert code == rt.DTYPE_F32
    with pytest.raises(ValueError, match="C-contiguous"):
        rt._out_buffer(np.empty((3, 2), dtype=np.float32).T, "out")
    readonly = np.empty(3)
    readonly.flags.writeable = False
    with pytest.raises(ValueError):
        rt._out_buffer(readonly, "out")


def test_the_old_module_layout():
    assert isinstance(gen.MODULES, dict)
    for module, names in gen.MODULES.items():
        # (lane adopt-py, round 8's failure "module 'mojolearn_capi' has no attribute 'mixedmodels.cov_struct'": a
        # dotted module is reached part by part, as `import mojolearn_capi.mixedmodels.cov_struct` lays it out in
        # __init__.py; getattr of the dotted name was never an attribute)
        sub = ml
        for part in module.split("."):  # driver-loop: over the module path's parts
            sub = getattr(sub, part)
        for name in names:
            if name in gen.ESTIMATORS:
                assert getattr(sub, name) is getattr(ml, name)  # every estimator is also top-level
            else:
                # (lane fix-py: a module function of a class's method, hdbscan.all_points_membership_vectors, lives in
                # its module only, as in the old package, whose top level never had it)
                assert callable(getattr(sub, name))
    if "Ridge" in gen.ESTIMATORS and "linear_model" in gen.MODULES:
        from mojolearn_capi.linear_model import Ridge
        assert Ridge is ml.Ridge
    # lane AUDIT-A3-PYTHON: the old package's own public module files (naive_bayes.py) and its exceptions module
    if "GaussianNB" in gen.ESTIMATORS:
        from mojolearn_capi.naive_bayes import GaussianNB
        assert GaussianNB is ml.GaussianNB
    from mojolearn_capi.exceptions import NotFittedError
    assert NotFittedError is ml.NotFittedError


def test_a_functions_outputs_as_python_returns_them():
    fn = getattr(ml, "kpss_test", None)
    if fn is None:
        pytest.skip("kpss_test is not offered")
    y = np.random.default_rng(0).standard_normal((50, 2)).astype(np.float32)
    alone = fn(y)
    assert not isinstance(alone, tuple)
    pair = fn(y, return_statistic=True)
    assert isinstance(pair, tuple) and len(pair) == 2
    assert np.array_equal(np.asarray(pair[0]), np.asarray(alone))


def test_a_json_output_is_the_value_it_encodes():
    # lane AUDIT-A3-PYTHON: numeric_mode() answers 'identical' as the old package's does, never byte values
    from mojolearn_capi import _generated_functions as gf
    slot = getattr(gf, "_F_numeric_mode", None)
    if slot is None or "value" not in slot.json_outputs:
        pytest.skip("numeric_mode's output is not marked \"text\": \"json\" in the manifest yet (SHARED NEED)")
    assert ml.numeric_mode() == COLUMN["numeric_mode"]
    assert ml.vendor() == COLUMN["vendor"]


def test_text_labels_transform_through_the_core():
    cls = need("LabelEncoder")
    if not hasattr(cls, "transform"):
        pytest.skip("LabelEncoder.transform is not offered")
    words = ["b", "a", "c", "a"]
    enc = cls().fit(words)
    assert list(enc.classes_) == ["a", "b", "c"]
    assert np.asarray(enc.transform(words)).tolist() == [1, 0, 2, 0]
    if hasattr(cls, "inverse_transform"):
        assert list(enc.inverse_transform(np.asarray([1, 0, 2], dtype=np.int32))) == ["b", "a", "c"]


def test_rank_3_x_is_one_descriptor_whose_steps_the_core_reads():
    # lane py-thin (core10 M3): no steps word here; the core reads t from the descriptor's second extent
    X3 = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    found = rt._x_in(X3)
    d = found.keep[0]
    assert found.dtype == rt.LAYOUT_STRIDED and not found.copied and not hasattr(found, "steps")
    assert d.rank == 3 and list(d.extents[:3]) == [2, 3, 4] and d.data == X3.__array_interface__["data"][0]
    assert not rt._x_in(X3[:, ::-1, :]).copied  # strided: described as it is; the core converts once
    found = rt._x_in(X3.tolist())  # a rank-3 list: laid out once (through the table test), rank 3
    held = found.keep
    while isinstance(held, tuple):  # (the descriptor is the first of the objects the argument keeps)
        held = held[0]
    assert found.dtype == rt.LAYOUT_STRIDED and found.copied and held.rank == 3


# ---- audit-w2-gen/py: the old package's forms and the ABI 11 lifetime rules


def test_train_test_split_takes_its_arrays_positionally():
    from mojolearn_capi import _generated_functions as gf
    slot = getattr(gf, "_F_model_selection_train_test_split", None)
    if slot is None or slot.star is None:
        pytest.skip("train_test_split is not offered with *arrays")
    from mojolearn_capi.model_selection import train_test_split
    Xs = np.arange(20, dtype=np.float64).reshape(10, 2)
    ys = np.arange(10, dtype=np.float64)
    parts = train_test_split(Xs, ys, test_size=0.2, shuffle=False)
    assert isinstance(parts, list) and len(parts) == 4  # X_train, X_test, y_train, y_test (scikit-learn's order)
    assert parts[0].shape == (8, 2) and parts[1].shape == (2, 2)
    assert np.asarray(parts[2]).tolist() == list(range(8)) and np.asarray(parts[3]).tolist() == [8.0, 9.0]


def test_a_method_spelled_as_a_module_function():
    cls = need("HDBSCAN")
    import mojolearn_capi as pkg
    module = next((getattr(pkg, m) for m, names in gen.MODULES.items() if "approximate_predict" in names), None)
    if module is None:
        pytest.skip("hdbscan's approximate_predict is not offered as a module function")
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))]).astype(np.float32)
    model = cls(min_cluster_size=5, prediction_data=True).fit(pts)
    via_function = module.approximate_predict(model, pts[:4])
    via_method = model.approximate_predict(pts[:4])
    assert np.array_equal(np.asarray(via_function[0]), np.asarray(via_method[0]))


def test_lent_buffers_outlive_a_nested_estimators_set_params():
    # ABI 11 decision (q): a meta-estimator's clone of a nested estimator borrows what the nested one was lent; the
    # meta-estimator holds those buffers itself, so a later set_params / close of the nested one frees nothing it reads
    est = kmeans()
    fake = np.arange(4, dtype=np.float64)
    est.__dict__["_lent"]["fake"] = [fake]
    named = rt._Named()
    rt._pack(named, b"estimator", est, "")
    held = named.keep[-1]
    assert held[0] is est and any(x is fake for group in held[1] for x in group)
    est.__dict__["_lent"].pop("fake")
    assert any(x is fake for group in held[1] for x in group)  # still held by the meta-estimator's snapshot


# ---- lane adapt2: one light case per second-wave Python idiom (tools/ops/adapter_templates/offer.py names each)


def test_the_digest_encoder_writes_the_cores_structure_text():
    # lane adapters-thin (row 6): the value is ONE TREE (the core writes the structure text from it); its nodes' kinds
    # in pre-order, the bytes as hex text, an array an item by index
    tree, items, whole = rt._digest_tree([None, True, 3, "ab", b"\x00\x01", 1.0, {"k": np.asarray([1, 2], np.int32)}])
    kinds = [w & 255 for w in tree.words[0::2]]
    # (lane fix-py: since lane thin3-core the BYTES leaf holds the RAW bytes with word 2 = their count + 1, and the
    # core writes their hex; this test still said the adapter's hex text)
    assert whole is None and len(items) == 1 and tree.texts[5] == b"\x00\x01" and tree.words[2 * 5 + 1] == 3
    assert kinds == [20, 4, 2, 0, 3, rt._TREE_BYTES, 1, 22, 3, 23]
    assert rt._digest_tree(np.asarray([1.0, 2.0]))[2] is not None
    # ABI 14 (core-admission W-ADM4): an object is the record node with EVERY field; a bool array is an item as it is

    class Box:
        def __init__(self):
            self.mask = np.asarray([True, False])
            self._private = 1

    tree, items, _whole = rt._digest_tree(Box())
    assert tree.words[0] == rt._TREE_RECORD | (2 << 8) and tree.texts[0] == b"Box" and items[0].dtype == np.bool_


def test_a_flat_dict_nests_and_flattens_back():
    # ABI 14 (core-state row 13): the core declares the lists / tuples ("@nesting"); a rank-0 field is a number
    nested = rt._nest_flat({"state.0.exp_avg": np.asarray([1.0, 2.0], np.float32), "param_groups.0.lr": 0.5,
                            "param_groups.0.betas.0": 0.9, "param_groups.0.betas.1": 0.99,
                            "@nesting": ["param_groups", "param_groups.0.betas"], "@nesting_forms": [1, 2],
                            "@nesting_counts": [1, 2]})
    assert list(nested["state"][0]["exp_avg"]) == [1.0, 2.0] and nested["param_groups"][0]["lr"] == 0.5
    assert nested["param_groups"][0]["betas"] == (0.9, 0.99)
    arrays, numbers = rt._flatten_dict({"state": {0: {"exp_avg": np.zeros(2, np.float32)}}, "param_groups": {0: {"lr": 0.5,
                                                                                                       "betas": (0.9, 0.99)}}})
    assert list(arrays) == ["state.0.exp_avg"]
    assert numbers == {"param_groups.0.lr": 0.5, "param_groups.0.betas.0": 0.9, "param_groups.0.betas.1": 0.99}


def test_held_groups_names_dict_tensor_ids_and_fit_arrays():
    a, b = np.zeros(2, np.float32), np.ones(3, np.float32)
    held, block, trees = rt._held_block([a, b], "params", None)
    assert held[0] is a and held[1] is b and block[0][1] is a and block[1][1] is b and trees is None
    groups = [{"params": [a], "lr": 0.1}, {"params": [b]}]
    held, block, trees = rt._held_block(groups, "params", "ParamGroup")
    assert held[0] is a and held[1] is b and block is None and trees["params"] is groups
    named, arrays = rt._Named(), []
    rt._pack_tree(named, b"params", groups, arrays)  # ABI 14: ONE TREE value, its arrays the block's
    assert named.kinds == [rt._TREE_KIND] and named.integers == [11] and arrays[0] is a and arrays[1] is b
    assert rt._names_dict({"names": ["w", "b"], "b": 2, "w": 1}, "names") == {"w": 1, "b": 2}
    assert rt._is_tensor_id(3) and rt._is_tensor_id([1, 2]) and not rt._is_tensor_id(True) and not rt._is_tensor_id(a)
    assert rt._with_arrays(None, (("graph", None),)) is None
    # (lane parity29: `_given`'s list of (key bytes, value, vtype) in, the same form out, the array added by name)
    given = rt._with_arrays([(b"k", 1, "")], (("graph", a),))
    assert given[0] == (b"k", 1, "") and given[1][0] == b"graph" and given[1][1] is a and given[1][2] == "array"
    assert rt._given_value(given, "graph") is a and rt._given_value(given, "other") is None
    assert rt._kw_given(None, {"w": a}, "array") == [(b"w", a, "array")]  # (lane py-thin: was `_dict_given`)
    assert rt._kw_given(None, {"w": a}) == [(b"w", a, "")]
    assert rt._tuple_items(None, (1, 2)) == (1, 2) and rt._tuple_items(a, (1, 2))[0] is a


def test_an_optimizer_steps_its_held_params_in_place():
    if not hasattr(gen, "SGD"):
        pytest.skip("no SGD at this schema")
    p = np.asarray([0.5, -1.0, 0.25], np.float32)
    opt = gen.SGD([p], lr=0.5)
    opt.step([np.asarray([0.25, 0.5, -0.5], np.float32)])
    assert p.tolist() == [0.375, -1.25, 0.5]
    assert opt.momentum == 0.0


def test_the_nested_reader_decodes_the_key_segments_and_an_empty_mapping():
    # lane adopt-py (core-forms AUDIT ADDENDA, capi/mojolearn_core.h THE KEY SEGMENTS): a caller's dict key holding
    # '.', '%', digits as text, a negative int, a float, True / False / None reads back as that key; an empty dict is
    # MOJOLEARN_NESTING_MAPPING (count 0), never a list
    fields = {"d.a%2Eb": 1.0, "d.%s7": 2.0, "d.%i-1": 3.0, "d.%r0%2E5": 4.0, "d.%T": 5.0, "d.%N": 6.0, "d.3": 7.0,
              "d.x%25y": 8.0, "@nesting": ["e", "f.g"], "@nesting_forms": [3, 3], "@nesting_counts": [0, 0]}
    got = rt._nest_flat(fields)
    assert got["d"] == {"a.b": 1.0, "7": 2.0, -1: 3.0, 0.5: 4.0, True: 5.0, None: 6.0, 3: 7.0, "x%y": 8.0}
    assert got["e"] == {} and got["f"] == {"g": {}}
