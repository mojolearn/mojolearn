# SPDX-License-Identifier: Apache-2.0
"""GaussianMixture at the Python boundary (audit parity-tests E, chunk 4): what the old package's
test_mixture_surface.py and test_mixture_reload_state.py (git e8b04101e1^:bindings/mojolearn/tests/) asserted at the
API, on the package under test: the fitted attributes' shapes, the scoring entries' invariants, the reproducible
random initialization, the supported options, the refusals by name, the few-valued-columns regression, and a saved
model scoring the same bytes after load.

Every expected value is an invariant the old tests asserted (weights sum to one, a probability row sums to one, score
is the mean of score_samples, planted blobs separated, the same seed gives the same bits) or a literal bound (the
lower bound above 10). No reference is computed with NumPy math: NumPy builds the inputs and compares arrays.

PARALLEL PLAN: every test is independent (its own estimators and data; files only under pytest's tmp_path):
`pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

GaussianMixture = ml.GaussianMixture
COLUMN = ml.column()


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((48, 2), dtype=np.float32) * 0.5
    b = rng.random((48, 2), dtype=np.float32) * 0.5 + np.float32(4.0)
    x = np.ascontiguousarray(np.concatenate([a, b]).astype(np.float32))
    planted = np.concatenate([np.zeros(48, np.int32), np.ones(48, np.int32)])
    return x, planted


def _same_bits(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _agreement(labels, planted):
    return max(float(np.mean(labels == planted)), float(np.mean(labels == 1 - planted)))


def test_fit_attributes_and_scoring_invariants():
    x, planted = _blobs()
    m = GaussianMixture(n_components=2, max_iter=50, random_state=0).fit(x)
    assert np.asarray(m.weights_).shape == (2,) and np.asarray(m.means_).shape == (2, 2)
    assert np.asarray(m.covariances_).shape == (2, 2, 2) and np.asarray(m.precisions_cholesky_).shape == (2, 2, 2)
    assert abs(float(np.sum(np.asarray(m.weights_, dtype=np.float64))) - 1.0) < 1e-5
    assert 1 <= int(m.n_iter_) <= 50 and bool(m.converged_) in (True, False) and np.isfinite(m.lower_bound_)
    assert _agreement(np.asarray(m.predict(x)), planted) == 1.0
    pr = np.asarray(m.predict_proba(x), dtype=np.float64)
    assert pr.shape == (96, 2) and np.max(np.abs(pr.sum(1) - 1.0)) < 1e-4
    ll = np.asarray(m.score_samples(x))
    sc = float(m.score(x))
    assert ll.shape == (96,) and abs(sc - float(np.mean(ll.astype(np.float64)))) < 1e-3 * max(1.0, abs(sc))
    bic, aic = float(m.bic(x)), float(m.aic(x))
    assert np.isfinite(bic) and np.isfinite(aic) and bic != aic
    assert np.asarray(m.fit_predict(x)).shape == (96,)


def test_one_row_scored_alone_equals_that_row_of_the_batch():
    if COLUMN["numeric_mode"] != "identical":
        pytest.skip("the row-alone-equals-batch bits are promised in identical mode")
    x, _ = _blobs()
    m = GaussianMixture(n_components=2, max_iter=50, random_state=0).fit(x)
    assert _same_bits(np.asarray(m.score_samples(x[:1])), np.asarray(m.score_samples(x))[:1])


def test_random_init_fits_and_the_same_seed_gives_the_same_model():
    x, _ = _blobs()
    m2 = GaussianMixture(n_components=2, max_iter=50, random_state=0, init_params="random").fit(x)
    assert abs(float(np.sum(np.asarray(m2.weights_, dtype=np.float64))) - 1.0) < 1e-5
    assert np.isfinite(m2.lower_bound_) and np.isfinite(np.asarray(m2.means_)).all() and 1 <= int(m2.n_iter_) <= 50
    if COLUMN["numeric_mode"] != "identical":
        return
    m2b = GaussianMixture(n_components=2, max_iter=50, random_state=0, init_params="random").fit(x)
    for name in ("means_", "covariances_", "weights_"):
        assert _same_bits(np.asarray(getattr(m2b, name)), np.asarray(getattr(m2, name))), name
    assert int(m2b.n_iter_) == int(m2.n_iter_)


@pytest.mark.parametrize("options", [
    {"covariance_type": "tied"}, {"covariance_type": "diag"}, {"covariance_type": "spherical"},
    {"init_params": "k-means++"}, {"init_params": "random_from_data"}, {"n_init": 2}, {"warm_start": True},
    {"means_init": "first_two_rows"},
], ids=lambda o: "-".join("%s=%s" % kv for kv in o.items()))
def test_supported_options_fit_and_predict(options):
    x, _ = _blobs()
    if options.get("means_init") == "first_two_rows":
        options = {"means_init": x[:2].copy()}
    model = GaussianMixture(n_components=2, **options).fit(x)
    assert np.asarray(model.predict(x)).shape == (96,) and np.isfinite(model.lower_bound_)


def _nan_cell():
    x, _ = _blobs()
    bad = x.copy()
    bad[3, 1] = np.float32("nan")
    return bad


REFUSALS = [
    ("covariance_type", ValueError, lambda x: GaussianMixture(n_components=2, covariance_type="unknown").fit(x)),
    ("init_params", Exception, lambda x: GaussianMixture(n_components=2, init_params="unknown").fit(x)),
    ("means", ValueError, lambda x: GaussianMixture(n_components=2, means_init=x[:1].copy()).fit(x)),
    ("n_components", ValueError, lambda x: GaussianMixture(n_components=0).fit(x)),
    ("", Exception, lambda x: GaussianMixture(n_components=97).fit(x)),
    ("row 3|NaN|finite", Exception, lambda x: GaussianMixture(n_components=2).fit(_nan_cell())),
    ("fit", Exception, lambda x: GaussianMixture().predict(x)),
    ("features", ValueError, lambda x: GaussianMixture(n_components=2, max_iter=10).fit(x).predict(x[:, :1].copy())),
]


@pytest.mark.parametrize("needle,kind,call", REFUSALS, ids=["%d" % i for i in range(len(REFUSALS))])
def test_refusals_by_name(needle, kind, call):
    x, _ = _blobs()
    with pytest.raises(kind, match=needle):
        call(x)


def _degenerate(seed, n=600):
    """Few-valued columns (the old test's taxi-like block): five binary columns, one four-valued column and two
    heavy-tailed ones, standardized (input construction only)."""
    rng = np.random.default_rng(seed)
    cols = [rng.random(n) < p for p in (0.5, 0.2, 0.05, 0.3, 0.1)]
    cols.append(rng.integers(0, 4, n))
    cols += [rng.lognormal(0, 1.5, n) for _ in range(2)]
    x = np.stack(cols, 1).astype(np.float64)
    x = (x - x.mean(0)) / x.std(0)
    return np.ascontiguousarray(x.astype(np.float32))


@pytest.mark.parametrize("seed", [12, 4])
def test_classic_kmeanspp_start_on_few_valued_columns(seed):
    """The k-means init is the classic greedy k-means++ (KMeans with oversampling_factor=0): at max_iter=0 the model
    is the initial M-step, whose means are the k-means clusters' centres; the full fit reaches a lower bound above 10
    (the k-means|| start stopped near 4)."""
    k = 6
    x = _degenerate(seed)
    m0 = GaussianMixture(n_components=k, max_iter=0, random_state=0).fit(x)
    km = ml.KMeans(n_clusters=k, random_state=0, oversampling_factor=0.0).fit(x)
    got = np.asarray(m0.means_, dtype=np.float64)
    want = np.asarray(km.cluster_centers_, dtype=np.float64)
    assert got.shape == want.shape and float(np.max(np.abs(got - want))) < 1e-4
    m = GaussianMixture(n_components=k, max_iter=100, random_state=0).fit(x)
    assert np.isfinite(m.lower_bound_) and float(m.lower_bound_) > 10.0


def test_exported_and_numeric_mode_used():
    assert "GaussianMixture" in ml.__all__ and "mixture" in ml.__all__
    assert ml.mixture.GaussianMixture is GaussianMixture
    assert GaussianMixture().numeric_mode_used() == COLUMN["numeric_mode"]


@pytest.mark.parametrize("initialization", ["kmeans", "random"])
def test_saved_model_scores_the_same_bytes_after_load(tmp_path, initialization):
    x = np.random.default_rng(7).normal(size=(256, 4)).astype(np.float32)
    query = x[:32].copy()
    fitted = GaussianMixture(n_components=2, max_iter=5, random_state=3, init_params=initialization).fit(x)
    path = tmp_path / "model.mojolearn"
    fitted.save(path)
    loaded = GaussianMixture.load(path)
    from_bytes = GaussianMixture.load_bytes(fitted.save_bytes())
    for method in ("score_samples", "predict", "predict_proba", "score", "bic", "aic"):
        want = np.asarray(getattr(fitted, method)(query))
        for other in (loaded, from_bytes):
            got = np.asarray(getattr(other, method)(query))
            assert got.shape == want.shape and got.dtype == want.dtype and got.tobytes() == want.tobytes(), method
