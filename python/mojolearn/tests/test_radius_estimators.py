# SPDX-License-Identifier: Apache-2.0
"""The radius-neighbours estimators (lane radius-est-1, 2026-11-29): the
boundary of NearestNeighbors.radius_neighbors / radius_neighbors_graph,
RadiusNeighborsClassifier and RadiusNeighborsRegressor (admission, refusals,
returned objects), with scikit-learn's own example values and, where
scikit-learn is installed, its answers on a seeded fixture as the oracle."""
import warnings

import numpy as np
import pytest

import mojolearn as ml

X4 = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
Y4 = np.array([0, 0, 1, 1])


def _data(seed=7, n=200, d=3):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d), dtype=np.float32)
    X[11] = X[2]
    y = (X[:, 0] * 3).astype(np.int64).clip(0, 2)
    t = (X[:, 0] + 2 * X[:, 1]).astype(np.float32)
    return X, y, t


def test_sklearn_docstring_example():
    clf = ml.RadiusNeighborsClassifier(radius=1.0).fit(X4, Y4)
    assert list(np.asarray(clf.predict(np.array([[1.5]], np.float32)))) == [0]
    proba = np.asarray(clf.predict_proba(np.array([[1.0]], np.float32)))
    np.testing.assert_allclose(proba, [[2 / 3, 1 / 3]], rtol=1e-6)
    reg = ml.RadiusNeighborsRegressor(radius=1.0).fit(X4, Y4.astype(np.float32))
    np.testing.assert_allclose(np.asarray(reg.predict(np.array([[1.5]], np.float32))), [0.5])


def test_parameters_match_scikit_learn():
    clf = ml.RadiusNeighborsClassifier()
    params = clf.get_params()
    for key, value in dict(radius=1.0, weights="uniform", algorithm="auto", leaf_size=30, p=2,
                           metric="minkowski", outlier_label=None, metric_params=None, n_jobs=None).items():
        assert params[key] == value
    assert "outlier_label" not in ml.RadiusNeighborsRegressor().get_params()
    assert ml.NearestNeighbors().get_params()["radius"] == 1.0


def test_outliers():
    far = np.array([[9.0]], np.float32)
    with pytest.raises(ValueError, match="No neighbors found for test samples"):
        ml.RadiusNeighborsClassifier(radius=1.0).fit(X4, Y4).predict(far)
    clf = ml.RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent").fit(X4, Y4)
    assert list(np.asarray(clf.predict(far))) == [0]
    assert clf.outlier_label_ == [0]
    clf = ml.RadiusNeighborsClassifier(radius=1.0, outlier_label=7).fit(X4, Y4)
    with pytest.warns(UserWarning, match="Outlier label 7 is not in training classes"):
        proba = np.asarray(clf.predict_proba(far))
    np.testing.assert_array_equal(proba, [[0.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert list(np.asarray(clf.predict(far))) == [7]
    with pytest.raises(TypeError, match="dtype of outlier_label"):
        ml.RadiusNeighborsClassifier(outlier_label="x").fit(X4, Y4)
    with pytest.raises(ValueError, match="length of outlier_label"):
        ml.RadiusNeighborsClassifier(outlier_label=[0, 1]).fit(X4, Y4)
    reg = ml.RadiusNeighborsRegressor(radius=1.0).fit(X4, Y4.astype(np.float32))
    with pytest.warns(UserWarning, match="predicting NaN"):
        assert np.isnan(np.asarray(reg.predict(far))[0])


def test_refusals():
    with pytest.raises(ValueError, match="callable"):
        ml.RadiusNeighborsClassifier(weights=lambda d: d).fit(X4, Y4)
    with pytest.raises(ValueError, match="algorithm"):
        ml.RadiusNeighborsRegressor(algorithm="cover_tree").fit(X4, Y4.astype(np.float32))
    with pytest.raises(ValueError, match="metric_params"):
        ml.RadiusNeighborsClassifier(metric_params={"w": 1}).fit(X4, Y4)
    with pytest.raises(ValueError):
        ml.RadiusNeighborsClassifier(metric="cosine").fit(X4, Y4)
    with pytest.raises(ValueError):
        ml.NearestNeighbors(metric="cosine").fit(X4).radius_neighbors(X4)
    with pytest.raises(ValueError, match="sort_results"):
        ml.NearestNeighbors().fit(X4).radius_neighbors(X4, return_distance=False, sort_results=True)
    with pytest.raises(ValueError, match="Unsupported mode"):
        ml.NearestNeighbors().fit(X4).radius_neighbors_graph(X4, mode="weights")
    for algorithm in ("auto", "ball_tree", "kd_tree", "brute"):
        ml.RadiusNeighborsClassifier(algorithm=algorithm).fit(X4, Y4)


def test_radius_neighbors_returned_objects():
    nn = ml.NearestNeighbors(radius=1.0).fit(X4)
    dist, ind = nn.radius_neighbors(sort_results=True)
    assert isinstance(ind, np.ndarray) and ind.dtype == object and len(ind) == 4
    assert [list(np.asarray(r)) for r in ind] == [[1], [0, 2], [1, 3], [2]]  # each point left out of its own row
    assert all(np.asarray(r).dtype == np.int64 for r in ind)
    np.testing.assert_array_equal(np.asarray(dist[1]), [1.0, 1.0])
    only = nn.radius_neighbors(X4[:1], radius=1.5, return_distance=False)
    assert sorted(np.asarray(only[0]).tolist()) == [0, 1]
    g = nn.radius_neighbors_graph(mode="distance")
    assert g.format == "csr" and g.shape == (4, 4)
    np.testing.assert_array_equal(np.asarray(g.indptr), [0, 1, 3, 5, 6])
    c = nn.radius_neighbors_graph(X4)
    np.testing.assert_array_equal(np.asarray(c.data), np.ones(10, np.float32))


def test_x_none_leaves_each_point_out():
    X, y, t = _data()
    clf = ml.RadiusNeighborsClassifier(radius=0.3, outlier_label="most_frequent").fit(X, y)
    _, ind = clf.radius_neighbors()
    assert all(i not in np.asarray(r) for i, r in enumerate(ind))
    assert np.asarray(clf.predict(None)).shape == (len(X),)
    reg = ml.RadiusNeighborsRegressor(radius=0.3).fit(X, t)
    assert np.asarray(reg.predict(None)).shape == (len(X),)


def test_multi_output_and_score():
    X, y, t = _data()
    y2 = np.stack([y, (X[:, 1] > 0.5).astype(np.int64)], axis=1)
    clf = ml.RadiusNeighborsClassifier(radius=0.3, outlier_label="most_frequent").fit(X, y2)
    assert np.asarray(clf.predict(X[:10])).shape == (10, 2)
    assert len(clf.predict_proba(X[:10])) == 2
    one = ml.RadiusNeighborsClassifier(radius=0.3, outlier_label="most_frequent").fit(X, y)
    assert 0.5 < one.score(X, y) <= 1.0
    reg = ml.RadiusNeighborsRegressor(radius=0.3).fit(X, t)
    assert reg.score(X, t) > 0.5


def test_str_labels():
    labels = np.array(["a", "a", "b", "b"])
    clf = ml.RadiusNeighborsClassifier(radius=1.0, outlier_label="z").fit(X4, labels)
    assert list(clf.classes_) == ["a", "b"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = clf.predict(np.array([[1.5], [9.0]], np.float32))
    assert list(out) == ["a", "z"]


def test_fingerprint_metric():
    bits = np.random.default_rng(3).random((60, 128)) < 0.1
    packed = np.packbits(bits, axis=1)
    y = (bits[:, :16].sum(1) % 2).astype(np.int64)
    clf = ml.RadiusNeighborsClassifier(radius=0.9, metric="tanimoto", outlier_label="most_frequent").fit(packed, y)
    proba = np.asarray(clf.predict_proba(packed[:8]))
    np.testing.assert_allclose(proba.sum(1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["minkowski", "manhattan", "chebyshev"])
def test_against_scikit_learn(weights, metric):
    sk = pytest.importorskip("sklearn.neighbors")
    X, y, t = _data()
    Q = X[:40] + np.float32(0.01)
    ours = ml.RadiusNeighborsClassifier(radius=0.3, weights=weights, metric=metric,
                                        outlier_label="most_frequent").fit(X, y)
    ref = sk.RadiusNeighborsClassifier(radius=0.3, weights=weights, metric=metric,
                                       outlier_label="most_frequent").fit(X.astype(np.float64), y)
    np.testing.assert_allclose(np.asarray(ours.predict_proba(Q)), ref.predict_proba(Q.astype(np.float64)), atol=2e-6)
    r_ours = ml.RadiusNeighborsRegressor(radius=0.3, weights=weights, metric=metric).fit(X, t)
    r_ref = sk.RadiusNeighborsRegressor(radius=0.3, weights=weights, metric=metric).fit(X.astype(np.float64), t)
    np.testing.assert_allclose(np.asarray(r_ours.predict(Q)), r_ref.predict(Q.astype(np.float64)), rtol=2e-5,
                               atol=2e-6)
    nn = ml.NearestNeighbors(radius=0.3, metric=metric).fit(X)
    _, ind = nn.radius_neighbors(Q, sort_results=True)
    _, ref_ind = sk.NearestNeighbors(radius=0.3, metric=metric).fit(X.astype(np.float64)).radius_neighbors(
        Q.astype(np.float64), sort_results=True)
    # near-ties at the radius may differ by one float32 rounding: compare as sets, allowing that edge
    for mine, theirs in zip(ind, ref_ind):
        assert len(set(np.asarray(mine).tolist()) ^ set(theirs.tolist())) <= 1
