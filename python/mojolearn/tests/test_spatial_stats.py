# SPDX-License-Identifier: Apache-2.0
"""The spatial statistics at the Python API boundary (lane spatial-2, 2026-11-29): the inputs they admit, their
refusals, their parameters and the objects they return. The numerical checks are native
(checks/native_tests/x_neighbors_spatial_stats_check.mojo); the values below are hand-checked, no reference is
computed."""
import numpy as np
import pytest

import mojolearn

# the path graph 0 - 1 - 2 - 3, unit weights (hand-checked in the native check: I = 1/3, C = 0.3)
_PATH = (np.array([0, 1, 3, 5, 6], np.int32), np.array([1, 0, 2, 1, 3, 2], np.int32), 4)
_X = np.array([[1, 4], [2, 3], [3, 2], [4, 1]], np.float32)


def _record(indptr, indices, n):
    import types
    return types.SimpleNamespace(indptr=indptr, indices=indices, data=np.ones(len(indices), np.float32),
                                 shape=(n, n), format="csr")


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
