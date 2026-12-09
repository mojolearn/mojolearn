# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): saved-model CPU inference (`host_model`, `host_predict`) and the KMeans model file, as
the old test_host_attribute_lifetime.py, test_host_embedding_finalizer.py, test_host_model_kmeans.py,
test_host_neighbor_finalizer_layout.py and test_host_radius_bindings.py checked them (bindings/mojolearn/tests/ at
e8b04101e1^): a saved model answers on the CPU the same bytes as the fitted model; the KMeans file is deterministic,
round-trips its attributes, moves its answer when one centroid word moves, and refuses a truncated, foreign,
inconsistent or wrongly typed file in the core's words (src/core/native_archive_reader.mojo:825-880). The old
module-connection rows, the Python finalizer and descriptor hooks and the refcount guards of the old extension were
mechanisms of the old package and are gone with it.

Files are edited with NumPy's own .npz reader and writer (storage only, no arithmetic on values but the one-ULP
step, which is the perturbation under test, not a reference).

PARALLEL PLAN: independent tests (each writes only under its own tmp_path): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


def _rows(n=512, d=6, seed=11):
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


# ---- AgglomerativeClustering (test_host_attribute_lifetime.py)


def test_public_fit_save_host_load_and_prediction_roundtrip(tmp_path):
    values = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [8, 8], [8, 9], [9, 8], [9, 9]], dtype=np.float32)
    original = ml.AgglomerativeClustering(n_clusters=2, linkage="single", prediction_data=True).fit(values)
    expected = np.asarray(original.predict(values))
    path = tmp_path / "public-agglomerative"
    original.save(path)
    restored = ml.host_model(str(path))
    assert restored.vendor_used() == "cpu"
    _same(restored.predict(values), expected)
    _same(ml.host_predict(str(path), values), expected)
    query = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    _same(restored.predict(query), ml.host_predict(str(path), query))


# ---- Embedding (test_host_embedding_finalizer.py)


def test_saved_embedding_forwards_on_the_cpu(tmp_path):
    rng = np.random.default_rng(11)
    w = rng.uniform(-0.25, 0.25, (32, 8)).astype(np.float32)
    ids = rng.integers(0, 32, 64).astype(np.int32)
    model = ml.Embedding(32, 8, padding_idx=3, weight=w)
    path = tmp_path / "embedding"
    model.save(path)
    host = ml.host_model(str(path))
    assert host.vendor_used() == "cpu"
    _same(model.forward(ids), host.forward(ids))


# ---- neighbours (test_host_neighbor_finalizer_layout.py, test_host_radius_bindings.py)


def _neighbor_data():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((48, 5)).astype(np.float32)
    q = rng.standard_normal((6, 5)).astype(np.float32)
    return x, q, (x[:, 0] > 0).astype(np.int64), x[:, 1].astype(np.float32)


def _neighbor_fit(name):
    x, q, yc, yr = _neighbor_data()
    if name == "NearestNeighbors":
        return ml.NearestNeighbors(n_neighbors=3, numeric_mode="identical").fit(x), q
    if name == "KNeighborsClassifier":
        return ml.KNeighborsClassifier(n_neighbors=3, numeric_mode="identical").fit(x, yc), q
    if name == "KNeighborsRegressor":
        return ml.KNeighborsRegressor(n_neighbors=3, numeric_mode="identical").fit(x, yr), q
    if name == "RadiusNeighbors":
        return ml.RadiusNeighbors(radius=2.5, numeric_mode="identical").fit(x), q
    return ml.IVFIndex(n_lists=3, n_probes=2, n_neighbors=4, random_state=1, numeric_mode="identical").fit(x), q


def _answers(model, q, name):
    if name == "IVFIndex":
        return list(model.search(q))
    if name == "RadiusNeighbors":
        distances, indices = model.radius_neighbors(q, sort_results=True)
        return [np.concatenate([np.asarray(r) for r in distances]), np.concatenate([np.asarray(r) for r in indices])]
    out = list(model.kneighbors(q))
    if name in ("KNeighborsClassifier", "KNeighborsRegressor"):
        out.append(model.predict(q))
    return out


@pytest.mark.parametrize("name", ["NearestNeighbors", "KNeighborsClassifier", "KNeighborsRegressor",
                                  "RadiusNeighbors", "IVFIndex"])
def test_saved_neighbor_model_queries_on_the_cpu(tmp_path, name):
    model, q = _neighbor_fit(name)
    path = tmp_path / name
    model.save(path)
    host = ml.host_model(str(path))
    assert host.vendor_used() == "cpu"
    assert host.n_features_in_ == model.n_features_in_
    for wanted, got in zip(_answers(model, q, name), _answers(host, q, name)):
        _same(wanted, got)
    if name == "KNeighborsClassifier":
        _same(model.classes_, host.classes_)


@pytest.mark.parametrize("metric,extra", [("euclidean", {}), ("manhattan", {}), ("chebyshev", {}),
                                          ("minkowski", {"p": 3})])
def test_saved_radius_sorted_ties_and_empty_rows(tmp_path, metric, extra):
    x = np.array([[0, 0], [1, 0], [-1, 0], [0, 2], [1, 1]], dtype=np.float32)
    query = np.array([[0, 0], [10, 10], [1, 0]], dtype=np.float32)
    model = ml.RadiusNeighbors(radius=1.5, metric=metric, **extra).fit(x)
    path = tmp_path / "radius"
    model.save(path)
    host = ml.host_model(str(path))
    expected = model.radius_neighbors(query, sort_results=True)
    actual = host.radius_neighbors(query, sort_results=True)
    for wanted_rows, actual_rows in zip(expected, actual):
        assert len(wanted_rows) == len(actual_rows) == len(query)
        for wanted, got in zip(wanted_rows, actual_rows):
            _same(wanted, got)
    assert len(actual[0][1]) == len(actual[1][1]) == 0
    np.testing.assert_array_equal(np.asarray(actual[1][0])[:3], [0, 1, 2])


# ---- KMeans (test_host_model_kmeans.py)


def _probe(e, Xh):
    return [np.asarray(e.predict(Xh)), np.asarray(e.transform(Xh))]


def test_unfitted_kmeans_refuses_save(tmp_path):
    with pytest.raises(Exception) as info:
        ml.KMeans().save(tmp_path / "m")
    assert "not fitted" in rt.core_text(info.value)


@pytest.mark.parametrize("label,kw", [
    ("plain", dict(n_clusters=6, random_state=3)),
    ("sqrt", dict(n_clusters=6, random_state=3, metric="l2_sqrt_expanded")),
    ("random-start", dict(n_clusters=5, init="random", n_init=2, random_state=7)),
    ("classic-pp", dict(n_clusters=5, random_state=4, oversampling_factor=0.0)),
])
def test_host_model_reproduces_the_fitted_model(tmp_path, label, kw):
    X = _rows()
    Xt, Xh = X[:384], X[384:]
    est = ml.KMeans(**kw).fit(Xt)
    path = tmp_path / "model"
    est.save(path)
    host = ml.host_model(str(path))
    assert host.vendor_used() == "cpu"
    for a, b in zip(_probe(est, Xh), _probe(host, Xh)):
        _same(a, b)
    _same(host.labels_, est.labels_)
    _same(host.predict(Xt), est.labels_)
    assert host.n_iter_ == est.n_iter_ and host.inertia_ == est.inertia_
    assert (host.sum_scale_, host.weight_scale_) == (est.sum_scale_, est.weight_scale_)


def test_the_same_model_saves_to_the_same_bytes():
    est = ml.KMeans(n_clusters=4, random_state=1).fit(_rows(256, 4, seed=2))
    assert est.save_bytes() == est.save_bytes()


def test_plain_load_round_trips(tmp_path):
    est = ml.KMeans(n_clusters=4, random_state=1).fit(_rows(256, 4, seed=3))
    path = tmp_path / "m"
    est.save(path)
    back = ml.KMeans.load(path)
    _same(back.cluster_centers_, est.cluster_centers_)
    p = back.get_params()
    assert p["metric"] == "euclidean" and p["init"] == "k-means++" and p["n_clusters"] == 4
    assert back.n_features_in_ == 4


def _saved(tmp_path):
    path = tmp_path / "m.npz"
    ml.KMeans(n_clusters=4, random_state=1).fit(_rows(256, 4, seed=3)).save(path)
    return path


def _members(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _write(tmp_path, name, members):
    out = tmp_path / name
    np.savez(out, **members)
    return out


def _refused(path, words, kind=Exception):
    with pytest.raises(kind) as info:
        ml.KMeans.load(path)
    assert not isinstance(info.value, AssertionError)
    if words:
        assert words in rt.core_text(info.value), rt.core_text(info.value)


def test_one_ulp_in_the_file_moves_the_answer(tmp_path):
    X = _rows()
    Xt, Xh = X[:384], X[384:]
    path = tmp_path / "model.npz"
    ml.KMeans(n_clusters=6, random_state=3).fit(Xt).save(path)
    good = _probe(ml.host_model(str(path)), Xh)
    members = _members(path)
    centers = np.array(members["centers"], dtype=np.float32)
    old = centers.flat[0]
    centers.flat[0] = np.nextafter(old, np.float32(np.inf if old >= 0 else -np.inf), dtype=np.float32)
    assert centers.flat[0] != old
    members["centers"] = centers
    bad = _probe(ml.host_model(str(_write(tmp_path, "bumped.npz", members))), Xh)
    assert any(g.tobytes() != b.tobytes() for g, b in zip(good, bad)), "one ULP on centers[0] changed nothing"


def test_a_truncated_file_refuses(tmp_path):
    whole = _saved(tmp_path).read_bytes()
    cut = tmp_path / "cut.npz"
    cut.write_bytes(whole[: len(whole) // 2])
    _refused(cut, "")


def test_a_file_of_another_format_refuses_by_its_tag(tmp_path):
    other = _write(tmp_path, "other.npz", {"format": np.array("mojolearn-kmeans-0"), "estimator": np.array("KMeans")})
    _refused(other, "mojolearn-kmeans-0", ValueError)
    with pytest.raises(ValueError):
        ml.host_model(str(other))


def test_a_file_saved_by_another_estimator_refuses_by_name(tmp_path):
    members = _members(_saved(tmp_path))
    members["estimator"] = np.array("DBSCAN")
    _refused(_write(tmp_path, "other.npz", members), "DBSCAN", ValueError)


def test_a_centroid_count_that_disagrees_with_the_dimensionality_refuses(tmp_path):
    members = _members(_saved(tmp_path))
    members["centers"] = np.ascontiguousarray(members["centers"][:3])
    _refused(_write(tmp_path, "short.npz", members), "centers shape", ValueError)


def test_a_meta_of_the_wrong_length_refuses(tmp_path):
    members = _members(_saved(tmp_path))
    members["meta"] = members["meta"][:4]
    _refused(_write(tmp_path, "bad.npz", members), "meta fields", ValueError)


def test_a_metric_name_that_disagrees_with_its_code_refuses(tmp_path):
    members = _members(_saved(tmp_path))
    members["metric"] = np.array("l2_sqrt_expanded")  # the code member still says 0
    _refused(_write(tmp_path, "bad.npz", members), "but its meta holds code 0", ValueError)


def test_an_unknown_metric_name_refuses_by_name(tmp_path):
    members = _members(_saved(tmp_path))
    members["metric"] = np.array("mahalanobis")
    _refused(_write(tmp_path, "bad.npz", members), "mahalanobis", ValueError)


def test_a_labels_count_that_disagrees_with_the_fit_refuses(tmp_path):
    members = _members(_saved(tmp_path))
    members["labels"] = members["labels"][:-1]
    _refused(_write(tmp_path, "bad.npz", members), "labels hold", ValueError)


def test_a_cast_is_refused_rather_than_performed(tmp_path):
    members = _members(_saved(tmp_path))
    members["centers"] = members["centers"].astype(np.float64)
    _refused(_write(tmp_path, "bad.npz", members), "refusing to cast", ValueError)
