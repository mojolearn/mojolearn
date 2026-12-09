# SPDX-License-Identifier: Apache-2.0
"""The spatial statistics (spatial_autocorr, ripley, nhood_enrichment, co_occurrence) at the Python boundary: what the
old package's bindings/mojolearn/tests/test_spatial_stats.py (last at e8b04101e1^) checked there and no current file
did (audit parity-tests E, chunk 8): the returned columns and keys (Squidpy's), their dtypes and shapes, the
parameters each admits, the graph forms (the (indptr, indices, n) tuple, a CSR record, a dense matrix, list rows), the
device='cpu' bytes equal to the default's, and every refusal in words. The numerics are the native check
src/checks/native_tests/x_neighbors_spatial_stats_check.mojo; the values below are the hand-checked literals the old
test asserted (I = 1/3, C = 0.3, L(1.5) = 0.48860251, counts [[2, 1], [1, 2]], co-occurrence 1 and 4/3), no
reference is computed. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import types

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

mojolearn = ml

# the path graph 0 - 1 - 2 - 3, unit weights (hand-checked in the native check: I = 1/3, C = 0.3)
_PATH = (np.array([0, 1, 3, 5, 6], np.int32), np.array([1, 0, 2, 1, 3, 2], np.int32), 4)
_X = np.array([[1, 4], [2, 3], [3, 2], [4, 1]], np.float32)


def _record(indptr, indices, n):
    return types.SimpleNamespace(indptr=indptr, indices=indices, data=np.ones(len(indices), np.float32),
                                 shape=(n, n), format="csr", nnz=len(indices))


def test_autocorr_returns_squidpy_columns():
    res = mojolearn.spatial_autocorr(_X, _PATH, transformation=False)
    assert list(res) == ["genes", "I", "pval_norm", "var_norm", "pval_rand", "var_rand", "pval_norm_fdr_bh",
                         "pval_rand_fdr_bh"]
    assert np.asarray(res["genes"]).dtype == np.int32
    assert np.asarray(res["genes"]).tolist() == [0, 1]
    for key in list(res)[1:]:
        assert np.asarray(res[key]).dtype == np.float32
        assert np.asarray(res[key]).shape == (2,)
    assert np.asarray(res["I"])[0] == np.float32(1.0 / 3.0)


def test_autocorr_parameters():
    g = _record(*_PATH)
    c = mojolearn.spatial_autocorr(_X, g, mode="geary", transformation=False, corr_method=None)
    assert list(c) == ["genes", "C", "pval_norm", "var_norm", "pval_rand", "var_rand"]
    assert np.asarray(c["C"])[0] == np.float32(0.3)
    p = mojolearn.spatial_autocorr(_X, g, n_perms=19, seed=4, corr_method="bonferroni", genes=[1])
    assert "pval_sim" in p and "pval_z_sim" in p and "var_sim" in p and "pval_sim_bonferroni" in p
    assert np.asarray(p["genes"]).tolist() == [1]
    q = mojolearn.spatial_autocorr(_X, g, n_perms=19, seed=4, corr_method="bonferroni", genes=[1])
    assert np.asarray(p["pval_sim"]).tolist() == np.asarray(q["pval_sim"]).tolist()
    t = mojolearn.spatial_autocorr(_X, g, n_perms=19, alternative="two-sided")
    assert 0.0 < float(np.asarray(t["pval_sim"])[0]) <= 1.0
    d = mojolearn.spatial_autocorr(_X, g, two_tailed=True, transformation=False)
    base = mojolearn.spatial_autocorr(_X, g, transformation=False)
    assert abs(float(np.asarray(d["pval_norm"])[0]) - 2 * float(np.asarray(base["pval_norm"])[0])) < 1e-6
    mojolearn.spatial_autocorr(_X, g, n_jobs=4, backend="threading", show_progress_bar=False)


def test_autocorr_admits_dense_graph_and_lists():
    dense = np.zeros((4, 4), np.float32)
    for i, j in ((0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)):
        dense[i, j] = 1.0
    a = mojolearn.spatial_autocorr(_X.tolist(), dense, transformation=False)
    assert np.asarray(a["I"])[0] == np.float32(1.0 / 3.0)


def test_autocorr_refusals():
    g = _PATH
    with pytest.raises(ValueError, match="mode"):
        mojolearn.spatial_autocorr(_X, g, mode="getis")
    with pytest.raises(TypeError, match="transformation"):
        mojolearn.spatial_autocorr(_X, g, transformation=1)
    with pytest.raises(ValueError, match="n_perms"):
        mojolearn.spatial_autocorr(_X, g, n_perms=0)
    with pytest.raises(ValueError, match="corr_method"):
        mojolearn.spatial_autocorr(_X, g, corr_method="holm")
    with pytest.raises(ValueError, match="alternative"):
        mojolearn.spatial_autocorr(_X, g, alternative="sideways")
    with pytest.raises(ValueError, match="not both"):
        mojolearn.spatial_autocorr(_X, g, alternative="less", two_tailed=True)
    with pytest.raises(ValueError, match="rows"):
        mojolearn.spatial_autocorr(_X[:3], g)
    with pytest.raises(ValueError, match="genes"):
        mojolearn.spatial_autocorr(_X, g, genes=[0, 5])
    with pytest.raises(ValueError, match="row 1"):
        mojolearn.spatial_autocorr(_X, (np.array([0, 1, 3, 5, 6], np.int32),
                                        np.array([1, 2, 0, 1, 3, 2], np.int32), 4))
    with pytest.raises(ValueError, match="seed"):
        mojolearn.spatial_autocorr(_X, g, seed=-1)
    with pytest.raises(ValueError, match="device"):
        mojolearn.spatial_autocorr(_X, g, device="tpu")


def test_autocorr_cpu_device_matches_default():
    a = mojolearn.spatial_autocorr(_X, _PATH, n_perms=9, seed=2)
    b = mojolearn.spatial_autocorr(_X, _PATH, n_perms=9, seed=2, device="cpu")
    for key in a:
        assert np.asarray(a[key]).tobytes() == np.asarray(b[key]).tobytes()


# ---------------------------------------------------------------- ripley
_SQ = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)


def test_ripley_returns_squidpy_keys():
    res = mojolearn.ripley(_SQ, ["a"] * 4, mode="L", support=[0.0, 0.5, 1.0, 1.5], n_simulations=3, seed=1)
    assert sorted(res) == ["L_stat", "area", "bins", "clusters", "pvalues", "sims_stat"]
    assert np.asarray(res["L_stat"]).shape == (1, 4)
    assert np.asarray(res["sims_stat"]).shape == (3, 4)
    assert np.asarray(res["pvalues"]).shape == (1, 4)
    assert list(res["clusters"]) == ["a"]
    assert abs(float(np.asarray(res["L_stat"])[0, 3]) - 0.48860251) < 1e-6
    assert abs(res["area"] - 1.0) < 1e-6


def test_ripley_parameters():
    rng = np.random.default_rng(0)
    xy = rng.random((60, 2), dtype=np.float32)
    cl = np.arange(60) % 2
    for mode in ("F", "G", "L", "K"):
        r = mojolearn.ripley(xy, cl, mode=mode, n_simulations=2, n_observations=16, n_steps=6, seed=2)
        assert np.asarray(r[mode + "_stat"]).shape == (2, 6)
        assert np.asarray(r["bins"]).shape == (6,)
    a = mojolearn.ripley(xy, cl, mode="F", n_simulations=2, n_observations=16, n_steps=6, seed=2)
    b = mojolearn.ripley(xy, cl, mode="F", n_simulations=2, n_observations=16, n_steps=6, seed=2)
    assert np.asarray(a["sims_stat"]).tobytes() == np.asarray(b["sims_stat"]).tobytes()
    for corr in ("none", "border"):
        mojolearn.ripley(xy, cl, mode="K", edge_correction=corr, n_simulations=1, n_observations=16,
                         max_dist=0.3, n_steps=4)
    for corr in ("isotropic", "translation"):
        mojolearn.ripley(xy, cl, mode="L", edge_correction=corr, window="bbox", n_simulations=1,
                         n_observations=16, max_dist=0.3, n_steps=4)
    mojolearn.ripley(xy, cl, mode="K", edge_correction="translation", window=(-0.5, 1.5, -0.5, 1.5),
                     area=4.0, n_simulations=1, n_observations=16, max_dist=0.3, n_steps=4)


def test_ripley_refusals():
    with pytest.raises(ValueError, match="mode"):
        mojolearn.ripley(_SQ, [0] * 4, mode="H")
    with pytest.raises(ValueError, match="metric"):
        mojolearn.ripley(_SQ, [0] * 4, metric="manhattan")
    with pytest.raises(ValueError, match="edge_correction"):
        mojolearn.ripley(_SQ, [0] * 4, mode="F", edge_correction="border")
    with pytest.raises(ValueError, match="rectangular"):
        mojolearn.ripley(_SQ, [0] * 4, mode="K", edge_correction="isotropic")
    with pytest.raises(ValueError, match="n_neigh"):
        mojolearn.ripley(_SQ, [0, 1, 1, 1], mode="G", n_neigh=2)
    with pytest.raises(ValueError, match="no area"):
        mojolearn.ripley(np.array([[0, 0], [1, 1], [2, 2]], np.float32), [0] * 3, mode="L")
    with pytest.raises(ValueError, match="support"):
        mojolearn.ripley(_SQ, [0] * 4, mode="L", support=[0.0, 1.0, 0.5])
    with pytest.raises(ValueError, match="rows"):
        mojolearn.ripley(_SQ, [0] * 3)
    with pytest.raises(TypeError, match="n_steps"):
        mojolearn.ripley(_SQ, [0] * 4, n_steps=5.0)


# ---------------------------------------------------------------- nhood_enrichment, co_occurrence
def test_nhood_enrichment_returns_zscore_and_count():
    z, count = mojolearn.nhood_enrichment(["x", "x", "y", "y"], _PATH, n_perms=20, seed=3)
    assert np.asarray(z).dtype == np.float32 and np.asarray(z).shape == (2, 2)
    assert np.asarray(count).dtype == np.int32
    assert np.asarray(count).tolist() == [[2, 1], [1, 2]]
    z2, _ = mojolearn.nhood_enrichment(["x", "x", "y", "y"], _record(*_PATH), n_perms=20, seed=3)
    assert np.asarray(z).tobytes() == np.asarray(z2).tobytes()
    zl, _ = mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, libraries=[0, 0, 1, 1], n_perms=5)
    assert np.isnan(np.asarray(zl)).all()
    mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, n_perms=5, numba_parallel=True, n_jobs=2, backend="threading",
                               show_progress_bar=False)
    # api-gaps-sc: Squidpy's handle_nan and normalization (squidpy gr/_nhood.py:321-323, 516-520)
    z0, _ = mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, libraries=[0, 0, 1, 1], n_perms=5, handle_nan="zero")
    assert np.asarray(z0).tolist() == [[0.0, 0.0], [0.0, 0.0]]
    zt, ct = mojolearn.nhood_enrichment(["x", "x", "y", "y"], _PATH, n_perms=20, seed=3, normalization="total")
    assert np.asarray(zt).tobytes() == np.asarray(z).tobytes() and np.asarray(ct).tolist() == [[2, 1], [1, 2]]


def test_nhood_enrichment_refusals():
    with pytest.raises(ValueError, match="n_perms"):
        mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, n_perms=0)
    with pytest.raises(ValueError, match="labels"):
        mojolearn.nhood_enrichment([0, 0, 1], _PATH)
    with pytest.raises(ValueError, match="libraries"):
        mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, libraries=[0, 1])
    with pytest.raises(TypeError, match="numba_parallel"):
        mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, numba_parallel=1)
    with pytest.raises(ValueError, match="conditional"):
        mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, normalization="conditional")
    with pytest.raises(ValueError, match="min_cell_count"):
        mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, min_cell_count=2)
    with pytest.raises(ValueError, match="handle_nan"):
        mojolearn.nhood_enrichment([0, 0, 1, 1], _PATH, handle_nan="drop")


def test_co_occurrence_returns_occ_and_interval():
    xy = np.array([[0, 0], [1, 0], [3, 0]], np.float32)
    occ, interval = mojolearn.co_occurrence(xy, [0, 0, 1], interval=[2.5, 0.0, 1.5])
    assert np.asarray(occ).shape == (2, 2, 2) and np.asarray(occ).dtype == np.float32
    assert np.asarray(interval).tolist() == [0.0, 1.5, 2.5]
    # api-gaps-sc: no cell paired with itself, and 0 for a label without pairs (squidpy gr/_ppatterns.py:315,377)
    assert abs(float(np.asarray(occ)[0, 0, 0]) - 1.0) < 1e-5 and float(np.asarray(occ)[1, 1, 0]) == 0.0
    assert abs(float(np.asarray(occ)[0, 1, 1]) - 4.0 / 3.0) < 1e-5
    occ3, iv3 = mojolearn.co_occurrence(xy, [0, 0, 1], interval=3)
    assert np.asarray(iv3).tolist() == [1.0, 1.25, 1.5]
    a = mojolearn.co_occurrence(xy, [0, 0, 1], interval=3)[0]
    b = mojolearn.co_occurrence(xy, [0, 0, 1], interval=3, device="cpu")[0]
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_co_occurrence_refusals():
    xy = np.array([[0, 0], [1, 0], [3, 0]], np.float32)
    with pytest.raises(ValueError, match="interval"):
        mojolearn.co_occurrence(xy, [0, 0, 1], interval=1)
    with pytest.raises(ValueError, match="n_splits"):
        mojolearn.co_occurrence(xy, [0, 0, 1], n_splits=2)
    with pytest.raises(ValueError, match="rows"):
        mojolearn.co_occurrence(xy, [0, 0])
