# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): KMeans's `metric` and `oversampling_factor` at the Python boundary, as the old
test_kmeans_metric_surface.py gate checked them (bindings/mojolearn/tests/ at e8b04101e1^, arms METRIC and OVS): the
default, 'euclidean' and 'l2_expanded' are one arm (identical mode: the same centers and inertia bits); the rooted
metric fits and its labels_ are its own predict (the DEVIATION 2716 regression: labels_ forced to 0 on a
wide-magnitude fixture); unsupported metrics are refused by name or code; oversampling_factor 2.0 is the default,
0.0 the classic seeding, a negative or bool factor refused, and the factor unread under init='random'. The query
arithmetic is src/checks/native_tests/cluster_kmeans_query.mojo. The old float64 argmin oracle is replaced by the
relation labels_ == predict(X) (no NumPy reference).

PARALLEL PLAN: independent tests (own estimators): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

IDENTICAL = ml.column()["numeric_mode"] == "identical"


def _x(seed=0):
    return np.ascontiguousarray((np.random.default_rng(seed).random((512, 4), dtype=np.float32) * 4.0).astype(np.float32))


def _wide(seed=1):
    x = np.random.default_rng(seed).standard_normal((512, 4)).astype(np.float32) * np.logspace(-2, 2, 4).astype(np.float32)
    return np.ascontiguousarray(x.astype(np.float32))


def _bits_same(a, b):
    a, b = np.ascontiguousarray(np.asarray(a)), np.ascontiguousarray(np.asarray(b))
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_default_euclidean_and_l2_expanded_are_one_arm():
    x = _x()
    base = ml.KMeans(n_clusters=4, random_state=3).fit(x)
    euc = ml.KMeans(n_clusters=4, random_state=3, metric="euclidean").fit(x)
    l2e = ml.KMeans(n_clusters=4, random_state=3, metric="l2_expanded").fit(x)
    if IDENTICAL:
        assert _bits_same(base.cluster_centers_, euc.cluster_centers_)
        assert _bits_same(base.cluster_centers_, l2e.cluster_centers_)
        assert base.inertia_ == euc.inertia_
    sq = ml.KMeans(n_clusters=4, random_state=3, metric="l2_sqrt_expanded").fit(x)
    assert np.asarray(sq.cluster_centers_).shape == (4, 4) and np.isfinite(sq.inertia_)


@pytest.mark.parametrize("data", ["uniform", "wide"])
@pytest.mark.parametrize("metric", ["l2_expanded", "l2_sqrt_expanded"])
def test_labels_are_the_models_own_prediction(data, metric):
    xs = _x() if data == "uniform" else _wide()
    m = ml.KMeans(n_clusters=4, random_state=3, metric=metric).fit(xs)
    np.testing.assert_array_equal(np.asarray(m.labels_), np.asarray(m.predict(xs)))
    assert len(set(np.asarray(m.labels_).tolist())) > 1


@pytest.mark.parametrize("metric,exc,words", [
    ("cosine", Exception, "metric must be one of"),
    ("cosine_expanded", Exception, "metric must be one of"),
    (2, Exception, "L2Expanded (0) and L2SqrtExpanded"),
    ("manhattan", ValueError, "metric must be"),
])
def test_unsupported_metrics_are_refused_by_name(metric, exc, words):
    with pytest.raises(exc) as info:
        ml.KMeans(n_clusters=4, metric=metric).fit(_x())
    assert words in ml.core_text(info.value)


def test_oversampling_factor():
    x = _x()
    base = ml.KMeans(n_clusters=4, random_state=3).fit(x)
    two = ml.KMeans(n_clusters=4, random_state=3, oversampling_factor=2.0).fit(x)
    if IDENTICAL:
        assert _bits_same(base.cluster_centers_, two.cluster_centers_)
    classic = ml.KMeans(n_clusters=4, random_state=3, oversampling_factor=0.0).fit(x)
    assert np.asarray(classic.cluster_centers_).shape == (4, 4) and np.isfinite(classic.inertia_)
    assert classic.n_iter_ >= 1
    with pytest.raises(Exception, match="oversampling_factor"):
        ml.KMeans(n_clusters=4, oversampling_factor=-1.0).fit(x)
    with pytest.raises(TypeError, match="oversampling_factor"):
        ml.KMeans(n_clusters=4, oversampling_factor=True).fit(x)
    rnd = ml.KMeans(n_clusters=4, random_state=3, init="random", oversampling_factor=0.0).fit(x)
    assert np.isfinite(rnd.inertia_)
