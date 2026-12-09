# SPDX-License-Identifier: Apache-2.0
"""The radius-neighbours estimators at the Python boundary, through the shipped adapter over the C library (audit
parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_radius_estimators.py (last held at e8b04101e1^):
NearestNeighbors.radius_neighbors / radius_neighbors_graph, RadiusNeighborsClassifier and RadiusNeighborsRegressor:
scikit-learn's parameter defaults, the outlier labels' warnings and refusals, the parameter refusals, the returned
objects (object arrays of int64 rows, the CSR graph), predict(None), multi-output, string labels, the fingerprint
metric and the hand-computed votes under three metrics and two weightings. The vote's numbers on scikit-learn's own
example are native (src/checks/native_tests/radius_vote.mojo). Expected values are closed forms written out (the
square roots of the stated squared distances, evaluated with the standard library). Independent tests
(pytest -n <cores>).
"""
import math
import warnings

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

X4 = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
Y4 = np.array([0, 0, 1, 1])


def _data(seed=7, n=200, d=3):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d), dtype=np.float32)
    X[11] = X[2]
    y = (X[:, 0] * 3).astype(np.int64).clip(0, 2)
    t = (X[:, 0] + 2 * X[:, 1]).astype(np.float32)
    return X, y, t


def test_parameters_match_scikit_learn():
    params = ml.RadiusNeighborsClassifier().get_params()
    for key, value in dict(radius=1.0, weights="uniform", algorithm="auto", leaf_size=30, p=2,
                           metric="minkowski", outlier_label=None, metric_params=None, n_jobs=None).items():
        assert params[key] == value, key
    assert "outlier_label" not in ml.RadiusNeighborsRegressor().get_params()
    assert ml.NearestNeighbors().get_params()["radius"] == 1.0


def test_outliers():
    far = np.array([[9.0]], np.float32)
    with pytest.raises(ValueError, match="No neighbors found for test samples"):
        ml.RadiusNeighborsClassifier(radius=1.0).fit(X4, Y4).predict(far)
    clf = ml.RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent").fit(X4, Y4)
    assert list(np.asarray(clf.predict(far))) == [0]
    assert list(clf.outlier_label_) == [0]
    clf = ml.RadiusNeighborsClassifier(radius=1.0, outlier_label=7).fit(X4, Y4)
    with pytest.warns(UserWarning, match="Outlier label 7 is not in training classes"):
        proba = np.asarray(clf.predict_proba(far))
    assert proba.tolist() == [[0.0, 0.0]]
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
    calls = []
    with pytest.raises(ValueError, match="callable"):
        ml.RadiusNeighborsClassifier(weights=lambda d: calls.append(d) or d).fit(X4, Y4)
    assert calls == []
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
    for algorithm in ("auto", "ball_tree", "kd_tree", "brute"):  # driver-loop: four admitted words
        ml.RadiusNeighborsClassifier(algorithm=algorithm).fit(X4, Y4)


def test_radius_neighbors_returned_objects():
    nn = ml.NearestNeighbors(radius=1.0).fit(X4)
    dist, ind = nn.radius_neighbors(sort_results=True)
    assert isinstance(ind, np.ndarray) and ind.dtype == object and len(ind) == 4
    assert [list(np.asarray(r)) for r in ind] == [[1], [0, 2], [1, 3], [2]]  # each point left out of its own row
    assert all(np.asarray(r).dtype == np.int64 for r in ind)
    assert np.asarray(dist[1]).tolist() == [1.0, 1.0]
    only = nn.radius_neighbors(X4[:1], radius=1.5, return_distance=False)
    assert sorted(np.asarray(only[0]).tolist()) == [0, 1]
    g = nn.radius_neighbors_graph(mode="distance")
    assert g.format == "csr" and g.shape == (4, 4)
    assert np.asarray(g.indptr).tolist() == [0, 1, 3, 5, 6]
    c = nn.radius_neighbors_graph(X4)
    assert np.asarray(c.data).tolist() == [1.0] * 10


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
    y = (bits[:, :16].sum(1) % 2).astype(np.int64)  # the labels (input), not a reference
    clf = ml.RadiusNeighborsClassifier(radius=0.9, metric="tanimoto", outlier_label="most_frequent").fit(packed, y)
    proba = np.asarray(clf.predict_proba(packed[:8]))
    assert np.allclose(proba.sum(1), 1.0, rtol=1e-6, atol=0)


# Hand-computed values on a four-point fixture, radius 1.0; no distance lies near the radius.
#   q0 = (0.5, 0.25): to (0,0) and (1,0) euclidean sqrt(0.3125), manhattan 0.75, chebyshev 0.5;
#                     to (0,1) euclidean sqrt(0.8125), manhattan 1.25 (outside), chebyshev 0.75; (2,2) outside
#   q1 = (2.0, 1.5):  only (2,2), at 0.5 in every metric
XH = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], np.float32)
YH = np.array([0, 0, 1, 1])
TH = np.array([0.0, 1.0, 2.0, 3.0], np.float32)
QH = np.array([[0.5, 0.25], [2.0, 1.5]], np.float32)
_A, _B = 1.0 / math.sqrt(0.3125), 1.0 / math.sqrt(0.8125)  # 1/d weights of q0's euclidean neighbours
_HAND = {
    "minkowski": ([0, 1, 2], [math.sqrt(0.3125)] * 2 + [math.sqrt(0.8125)],
                  {"uniform": (2 / 3, 1.0), "distance": (2 * _A / (2 * _A + _B), (_A + 2 * _B) / (2 * _A + _B))}),
    "manhattan": ([0, 1], [0.75, 0.75], {"uniform": (1.0, 0.5), "distance": (1.0, 0.5)}),
    "chebyshev": ([0, 1, 2], [0.5, 0.5, 0.75], {"uniform": (2 / 3, 1.0), "distance": (0.75, 0.875)}),
}


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["minkowski", "manhattan", "chebyshev"])
def test_hand_computed_votes(weights, metric):
    ids, dists, by_weights = _HAND[metric]
    p0, r0 = by_weights[weights]
    clf = ml.RadiusNeighborsClassifier(radius=1.0, weights=weights, metric=metric).fit(XH, YH)
    proba = np.asarray(clf.predict_proba(QH))
    assert proba.shape == (2, 2)
    assert np.allclose(proba, [[p0, 1.0 - p0], [0.0, 1.0]], rtol=2e-6, atol=1e-7)
    assert list(np.asarray(clf.predict(QH))) == [0 if p0 > 0.5 else 1, 1]
    reg = ml.RadiusNeighborsRegressor(radius=1.0, weights=weights, metric=metric).fit(XH, TH)
    assert np.allclose(np.asarray(reg.predict(QH)), [r0, 3.0], rtol=2e-6, atol=0)
    dist, ind = ml.NearestNeighbors(radius=1.0, metric=metric).fit(XH).radius_neighbors(QH, sort_results=True)
    assert sorted(np.asarray(ind[0]).tolist()) == ids and np.asarray(ind[1]).tolist() == [3]
    assert np.allclose(np.asarray(dist[0]), dists, rtol=2e-6, atol=0)
    assert np.allclose(np.asarray(dist[1]), [0.5], rtol=2e-6, atol=0)
