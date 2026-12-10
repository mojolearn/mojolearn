# SPDX-License-Identifier: Apache-2.0
"""Lifetimes and buffers across the Python boundary (lane mrun-py, 2026-12-09; AGENTS.md part 5: buffer admission and
returned objects are Python's). Over every fitted model of _boundary_models.py:

  * a fitted, queried model is collected after `del` (no reference cycle through a resident copy or a cache);
  * the caller's arrays may change after fit: the model answers as before (the core keeps what it needs);
  * a call leaves the caller's input arrays as they were;
  * an answer, and a fitted attribute array read before, keep their bytes after the model is closed and dropped;

and the forms of one family: a fitted array is read-only and replacing it with a copy of itself keeps the answers
(IncrementalPCA, TruncatedSVD, GaussianRandomProjection, AlternatingLeastSquares); a replaced KMeans
cluster_centers_ answers the next query and is detached from the caller's array; module functions leave their inputs.

Successor rows: checks-a 26, 40, 66, 87-91, 125, 135, 139, 144, 210 and checks-a run-2 C rows (agglo predict after the
caller overwrites X, iforest edit of the caller's X, kde caller rows edited, hdbscan caller mutation after fit, astro
and image_resample inputs not modified); checks-fn 254, oR438; checks-c 57, 791, 792. Every compared value is the
library's own answer before and after.

PARALLEL PLAN: every test is independent and fits its own model (`pytest -n <cores>`)."""
import copy
import gc
import weakref

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

from _boundary_models import IDS, MODELS, answers, as_bytes, fitted  # noqa: E402


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_a_fitted_queried_model_is_collected_after_del(row):
    model = fitted(row)
    answers(model, row)
    reference = weakref.ref(model)
    del model
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_the_callers_arrays_may_change_after_fit(row):
    want = answers(fitted(row), row)
    name, make, fit, queries = row
    own = tuple(np.array(a, copy=True) for a in fit)
    model = make().fit(*own)
    for a in own:
        if a.dtype.kind == "f":
            a[...] = 100
        else:
            a[...] = 1
    del own
    gc.collect()
    assert answers(model, row) == want


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_a_call_leaves_the_callers_inputs(row):
    name, make, fit, queries = row
    before = [as_bytes(a) for a in fit] + [as_bytes(a) for _m, args in queries for a in args]
    model = fitted(row)
    answers(model, row)
    after = [as_bytes(a) for a in fit] + [as_bytes(a) for _m, args in queries for a in args]
    assert after == before


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_answers_keep_their_bytes_after_the_model_is_dropped(row):
    model = fitted(row)
    held = [getattr(model, method)(*args) for method, args in row[3]]
    want = [as_bytes(h) for h in held]
    model.close()
    del model
    gc.collect()
    assert [as_bytes(h) for h in held] == want


@pytest.mark.parametrize("make,names", [
    (lambda: ml.MeanShift(bandwidth=0.5), ("cluster_centers_", "labels_")),
    (lambda: ml.AffinityPropagation(random_state=0), ("cluster_centers_", "labels_")),
    (lambda: ml.NMF(n_components=2, init="random", solver="cd", max_iter=2, random_state=7), ("components_",)),
    (lambda: ml.PCA(n_components=2), ("components_", "mean_")),
], ids=["MeanShift", "AffinityPropagation", "NMF", "PCA"])
def test_fitted_arrays_keep_their_bytes_after_the_model_is_dropped(make, names):
    x = np.abs(np.array([[((3 * i + j) % 11) / 10.0 + (4.0 if i >= 12 else 0.0) for j in range(4)]
                         for i in range(24)], dtype=np.float32))
    model = make().fit(x)
    held = {name: getattr(model, name) for name in names}
    want = {name: as_bytes(value) for name, value in held.items()}
    del model, x
    gc.collect()
    assert {name: as_bytes(value) for name, value in held.items()} == want


# ---- a fitted array is read-only; a replacement of the same values keeps the answers (checks-a 87, 89-91)


def _life_data(seed=0, rows=40, cols=6):
    return np.array([[(((seed + 1) * 31 + 7 * i + 3 * j) % 17) / 17.0 for j in range(cols)] for i in range(rows)],
                    dtype=np.float32)


def _ipca():
    model = ml.IncrementalPCA(n_components=3, whiten=True).fit(_life_data())
    X = _life_data(seed=1)
    return model, "components_", lambda m: (m.transform(X), m.inverse_transform(m.transform(X)))


def _als():
    ratings = np.array([[1.0 if (3 * i + 5 * j) % 7 < 2 else 0.0 for j in range(16)] for i in range(24)],
                       dtype=np.float32)
    model = ml.AlternatingLeastSquares(factors=4, iterations=3, random_state=0).fit(ratings)
    return model, "item_factors", lambda m: tuple(m.recommend(1, None, N=5)) + tuple(m.similar_items(2, N=5))


def _grp():
    model = ml.GaussianRandomProjection(n_components=4, random_state=0).fit(_life_data())
    return model, "components_", lambda m: (m.transform(_life_data(seed=2)),)


def _tsvd():
    X = _life_data()
    model = ml.TruncatedSVD(n_components=3, algorithm="covariance_eigh").fit(X)
    return model, "components_", lambda m: (m.transform(X), m.inverse_transform(m.transform(X)))


@pytest.mark.parametrize("make", [_ipca, _als, _grp, _tsvd], ids=["IncrementalPCA", "AlternatingLeastSquares",
                                                                  "GaussianRandomProjection", "TruncatedSVD"])
def test_a_fitted_array_is_read_only_and_a_replacement_of_its_values_keeps_the_answers(make):
    model, array, query = make()
    first = as_bytes(query(model))
    assert as_bytes(query(model)) == first
    with pytest.raises(ValueError):
        np.asarray(getattr(model, array))[...] = 0
    setattr(model, array, np.array(getattr(model, array), copy=True))
    assert as_bytes(query(model)) == first


# ---- a replaced KMeans cluster_centers_ answers the next query and is detached (checks-a 40)


def test_replaced_centers_answer_the_next_query_and_are_detached():
    data = np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)
    model = ml.KMeans(n_clusters=2, init="array", init_centroids=np.array([[0, 0], [10, 0]], dtype=np.float32),
                      n_init=1, max_iter=10, random_state=7, numeric_mode="identical").fit(data)
    query = np.array([[1, 0]], dtype=np.float32)
    assert np.asarray(model.predict(query)).tolist() == [0]
    replacement = np.array([[100, 0], [10, 0]], dtype=np.float32)
    model.cluster_centers_ = replacement
    assert np.asarray(model.predict(query)).tolist() == [1]
    assert np.asarray(model.cluster_centers_).tolist() == [[100, 0], [10, 0]]
    replacement[0, 0] = 0
    assert np.asarray(model.predict(query)).tolist() == [1]


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_a_copy_of_a_queried_kmeans_predicts_as_the_model(copier):
    data = np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)
    model = ml.KMeans(n_clusters=2, n_init=1, random_state=7).fit(data)
    want = as_bytes(model.predict(data))
    assert as_bytes(copier(model).predict(data)) == want


def test_a_query_leaves_the_estimators_public_namespace():
    """checks-a run-2 C dbscan vars(model): predict adds, removes and rebinds no instance attribute."""
    x = np.array([[0, 0], [0.1, 0], [2, 2], [2.1, 2], [10, 10]], dtype=np.float32)
    model = ml.DBSCAN(eps=0.25, min_samples=2, algorithm="brute", prediction_data=True).fit(x)
    before = dict(vars(model))
    model.predict(x[:2])
    assert before.keys() == vars(model).keys()
    assert all(vars(model)[name] is value for name, value in before.items())
    model.predict(x[2:4])
    assert all(vars(model)[name] is value for name, value in before.items())


def test_importing_the_package_imports_no_framework(tmp_path):
    """checks-a run-2 C medimage_adapter: importing the package imports no reader or framework (each is imported
    only by the adapter that uses it). A fresh interpreter over the installed package."""
    from _adapter_support import child
    code = ("import sys, mojolearn\n"
            "print(sorted(m for m in ('nibabel', 'pydicom', 'SimpleITK', 'torch', 'pandas', 'scipy', 'sklearn',"
            " 'anndata', 'mudata', 'pyarrow') if m in sys.modules))\n")
    done = child(code, tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"


# ---- module functions leave their inputs (astro, image, linalg, metrics)


def test_module_functions_leave_their_inputs():
    q = np.array([[0.1, 0.2, 0.3, 0.9], [0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.70710678, 0.70710678],
                  [0.3, 0.1, 0.4, 0.8]], dtype=np.float32)
    keep = q.copy()
    ml.astro.quaternion_to_euler(q, "ZXZ")
    ml.astro.quaternion_slerp(q, q[::-1].copy(), 0.25)
    assert q.tobytes() == keep.tobytes()
    img = np.arange(48, dtype=np.float32).reshape(6, 8)
    keep = img.copy()
    ml.image.resize(img, (3, 4))
    ml.image.zoom(img, 0.5)
    assert img.tobytes() == keep.tobytes()
    a = np.array([[2.0, 1.0], [1.0, 3.0], [0.5, 0.25]], dtype=np.float32)
    keep = a.copy()
    ml.linalg.qr(a, mode="r")
    assert a.tobytes() == keep.tobytes()
    y_true = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    y_pred = np.array([0, 1, 0, 0, 1], dtype=np.int64)
    keep_true, keep_pred = y_true.copy(), y_pred.copy()
    ml.metrics.accuracy_score(y_true, y_pred)
    assert y_true.tobytes() == keep_true.tobytes() and y_pred.tobytes() == keep_pred.tobytes()
