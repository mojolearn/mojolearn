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

import conformance_generated as C

np = pytest.importorskip("numpy")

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
    with pytest.raises(ValueError, match="was closed"):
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
    # a dict's text keys and a list's names travel joined by the unit separator in one NUL-ended text
    for bad in ("a\x1fb", "a\0b"):
        with pytest.raises(ValueError, match="cannot carry"):
            rt._pack(rt._Named(), b"class_weight", {bad: 1.0, "c": 2.0}, "")
    with pytest.raises(ValueError, match="NUL"):
        rt._pack(rt._Named(), b"name", "a\0b", "")  # a plain text value: only a NUL cannot be carried
    named = rt._pack(rt._Named(), b"class_weight", {"a": 1.0, "b": 2.0}, "")
    assert named.texts == [b"a\x1fb"] and named.integers == [2]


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
    a = rt._matrix_in(X)
    assert not a.copied and a.dtype == rt.DTYPE_F64
    f = np.asfortranarray(X)
    a = rt._matrix_in(f)
    assert not a.copied and a.dtype == rt.DTYPE_F64 | rt.LAYOUT_COLUMN_MAJOR
    a = rt._matrix_in(X.astype(np.float32))
    assert not a.copied and a.dtype == rt.DTYPE_F32
    a = rt._matrix_in(np.round(X * 4).astype(np.int64))
    assert not a.copied and a.dtype == rt.DTYPE_I64
    tall = np.zeros((2 * X.shape[0], X.shape[1]))
    tall[::2] = X
    assert rt._matrix_in(tall[::2]).copied  # strided with gaps: copied once
    assert rt._matrix_in(X.astype(np.float16)).copied  # another dtype: copied once into float64
    assert rt._matrix_in(X.tolist()).copied  # a list: copied once
    big_endian = X.astype(">f8")
    assert rt._matrix_in(big_endian).copied
    with pytest.raises(ValueError, match="2D"):
        rt._matrix_in(X[:, 0])
    reversed_rows = X[::-1]  # negative strides: copied once into C order, never read backwards
    a = rt._matrix_in(reversed_rows)
    assert a.copied and a.dtype == rt.DTYPE_F64
    every_other_column = np.asfortranarray(X)[:, ::2]  # Fortran order with gaps: copied once
    assert rt._matrix_in(every_other_column).copied
    read_only = X.copy()
    read_only.setflags(write=False)  # X is const for the core: a read-only array passes by pointer
    a = rt._matrix_in(read_only)
    assert not a.copied and a.addr == read_only.__array_interface__["data"][0]
    a = rt._matrix_in(X)
    assert a.addr == X.__array_interface__["data"][0]  # the very buffer, no copy
    one_row = np.asfortranarray(X[:1])  # one row in either order is the same layout: no layout bit
    assert rt._matrix_in(one_row).dtype == rt.DTYPE_F64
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
    m.set_params(n_clusters=2)  # after a fit: takes effect at the next fit, as in scikit-learn
    assert m.cluster_centers_.shape == (3, X.shape[1])
    m.fit(X)
    assert m.cluster_centers_.shape == (2, X.shape[1])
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
    fitted.device = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    with pytest.raises(Exception):
        fitted.fit(X)
    assert fitted._handle != 0 and np.array_equal(fitted.predict(X), want)
    with pytest.raises(Exception):
        fitted.fit(X)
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


@pytest.mark.parametrize("meta,param", C.NESTED_PARAMS or [("", "")])
def test_nested_estimators_are_state_handles(meta, param):
    if not meta:
        pytest.skip("no offered estimator takes a nested estimator at this schema")
    inner = gen.LinearRegression() if hasattr(gen, "LinearRegression") else kmeans()
    try:
        outer = getattr(gen, meta)(**{param: inner})
    except (TypeError, ValueError) as e:  # the core judged the nested estimator in its words
        assert rt.core_text(e)
        return
    inner.close()  # cloned at construction: the outer estimator does not need it
    assert outer._handle != 0
