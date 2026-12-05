# SPDX-License-Identifier: Apache-2.0
"""The public boundary of the doublet detector (lane sc-scrublet-1, 2026-11-28): `mojolearn.Scrublet`. Inputs (dense
and the CSR form), refusals, returned objects and their shapes and types, the parameters. No SciPy: the sparse input
is a plain object exposing the CSR form. The numerical cases live in checks/native_tests/x_prep_scrublet_check.mojo.
NOT RUN by the lane (lanes do not run tests)."""
import numpy as np
import pytest

import mojolearn as ml


class _Csr:
    """The CSR form of a dense block (format, shape, indptr, indices, data)."""
    format = "csr"

    def __init__(self, A):
        A = np.asarray(A, dtype=np.float32)
        nz = A != 0
        self.indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32)
        self.indices = np.nonzero(nz)[1].astype(np.int32)
        self.data = A[nz]
        self.shape = A.shape


def _counts(n=240, g=30, seed=0):
    """Three cell types, each with its own block of genes: the simulated doublets of two types are apart."""
    rng = np.random.default_rng(seed)
    C = rng.poisson(1.0, (n, g)).astype(np.float32)
    for t in range(3):
        C[np.arange(n) % 3 == t, 10 * t:10 * (t + 1)] += 6.0
    return C


def test_fit_shapes_and_types():
    C = _counts()
    m = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(C)
    n = C.shape[0]
    sim = int(n * 2.0)
    for name, shape in (("doublet_scores_", (n,)), ("doublet_errors_", (n,)), ("z_scores_", (n,)),
                        ("predicted_doublets_", (n,)), ("doublet_scores_sim_", (sim,)),
                        ("doublet_errors_sim_", (sim,)), ("doublet_parents_", (sim, 2))):
        assert np.asarray(getattr(m, name)).shape == shape, name
    assert np.asarray(m.doublet_scores_).dtype == np.float32
    assert np.asarray(m.doublet_parents_).dtype == np.int32
    assert set(np.unique(np.asarray(m.predicted_doublets_)).tolist()) <= {0, 1}
    assert m.threshold_ == pytest.approx(0.25)
    assert m.n_neighbors_ == int(round(0.5 * np.sqrt(n)))
    assert m.n_features_in_ == C.shape[1]
    parents = np.asarray(m.doublet_parents_)
    assert parents.min() >= 0 and parents.max() < n
    # the calls are the scores above the threshold
    np.testing.assert_array_equal(np.asarray(m.predicted_doublets_),
                                  (np.asarray(m.doublet_scores_) > np.float32(0.25)).astype(np.uint8))
    assert m.detected_doublet_rate_ == pytest.approx(float(np.asarray(m.predicted_doublets_).mean()))


def test_simulated_doublets_score_higher():
    m = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(_counts())
    assert np.median(np.asarray(m.doublet_scores_sim_)) > np.median(np.asarray(m.doublet_scores_))


def test_csr_equals_dense():
    C = _counts()
    a = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(C)
    b = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(_Csr(C))
    np.testing.assert_array_equal(np.asarray(a.doublet_scores_), np.asarray(b.doublet_scores_))
    np.testing.assert_array_equal(np.asarray(a.doublet_parents_), np.asarray(b.doublet_parents_))


def test_same_seed_same_words_other_seed_other_parents():
    C = _counts()
    a = ml.Scrublet(n_prin_comps=8, threshold=0.25, random_state=3).fit(C)
    b = ml.Scrublet(n_prin_comps=8, threshold=0.25, random_state=3).fit(C)
    c = ml.Scrublet(n_prin_comps=8, threshold=0.25, random_state=4).fit(C)
    np.testing.assert_array_equal(np.asarray(a.doublet_scores_), np.asarray(b.doublet_scores_))
    assert not np.array_equal(np.asarray(a.doublet_parents_), np.asarray(c.doublet_parents_))


def test_fit_predict_returns_the_calls():
    C = _counts()
    calls = np.asarray(ml.Scrublet(n_prin_comps=8, threshold=0.25).fit_predict(C))
    m = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(C)
    np.testing.assert_array_equal(calls, np.asarray(m.predicted_doublets_))


def test_gene_mask_and_log():
    C = _counts()
    mask = np.zeros(C.shape[1], dtype=bool)
    mask[:20] = True
    m = ml.Scrublet(n_prin_comps=5, threshold=0.25, gene_mask=mask, log_transform=True).fit(C)
    assert np.asarray(m.doublet_scores_).shape == (C.shape[0],)


def test_automatic_threshold_or_its_refusal():
    C = _counts()
    try:
        m = ml.Scrublet(n_prin_comps=8).fit(C)
    except RuntimeError as error:
        assert "two modes" in str(error)
        return
    lo = float(np.min(np.asarray(m.doublet_scores_sim_)))
    hi = float(np.max(np.asarray(m.doublet_scores_sim_)))
    assert lo <= m.threshold_ <= hi


@pytest.mark.parametrize("params, words", [
    (dict(sim_doublet_ratio=0.0), "sim_doublet_ratio"),
    (dict(expected_doublet_rate=1.0), "expected_doublet_rate"),
    (dict(stdev_doublet_rate=0.0), "stdev_doublet_rate"),
    (dict(n_prin_comps=0), "n_prin_comps"),
    (dict(n_prin_comps=1000), "n_prin_comps"),
    (dict(n_neighbors=0), "n_neighbors"),
    (dict(random_state=-1), "random_state"),
    (dict(threshold=float("nan")), "threshold"),
])
def test_refusals(params, words):
    with pytest.raises(ValueError, match=words):
        ml.Scrublet(**params).fit(_counts())


def test_gene_mask_refusals():
    C = _counts()
    with pytest.raises(ValueError, match="gene_mask"):
        ml.Scrublet(gene_mask=np.ones(C.shape[1] + 1, dtype=bool)).fit(C)
    with pytest.raises(TypeError, match="gene_mask"):
        ml.Scrublet(gene_mask=np.ones(C.shape[1], dtype=np.int64)).fit(C)
    with pytest.raises(ValueError, match="no gene"):
        ml.Scrublet(gene_mask=np.zeros(C.shape[1], dtype=bool)).fit(C)


def test_params_round_trip():
    m = ml.Scrublet(n_prin_comps=12, threshold=0.3)
    p = m.get_params()
    assert p["n_prin_comps"] == 12 and p["threshold"] == 0.3 and p["sim_doublet_ratio"] == 2.0
    m.set_params(n_prin_comps=9)
    assert m.n_prin_comps == 9
