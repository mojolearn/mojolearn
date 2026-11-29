# SPDX-License-Identifier: Apache-2.0
"""mojolearn.pharmacometrics at the Python API boundary (lane nlme-sim-1, 2026-11-29): what simulate_random_effects,
vpc and npde admit, refuse and return. NumPy restatements of the references (the vpc R package's binning and
quantile type 7, the npde R package's Cholesky decorrelation) are the independent oracles; the numerical checks of
the kernels are native (checks/native_tests/pmx_check.mojo, pmx_device_check.mojo)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import pharmacometrics as pmx


def test_draws_shapes_reproducible_and_correlated():
    omega = np.array([[1.0, 0.5], [0.5, 1.0]], np.float32)
    sigma = np.array([[0.04]], np.float32)
    d = pmx.simulate_random_effects(omega, sigma, n_subjects=3000, n_observations=50, n_replicates=2, random_state=3)
    assert set(d) == {"eta", "eps"}
    assert d["eta"].shape == (2, 3000, 2) and d["eta"].dtype == np.float32
    assert d["eps"].shape == (2, 50, 1)
    again = pmx.simulate_random_effects(omega, sigma, n_subjects=3000, n_observations=50, n_replicates=2,
                                        random_state=3)
    np.testing.assert_array_equal(again["eta"], d["eta"])
    # one stream per (replicate, subject): fewer subjects is a prefix of every replicate
    few = pmx.simulate_random_effects(omega, sigma, n_subjects=10, n_observations=5, n_replicates=2, random_state=3)
    np.testing.assert_array_equal(few["eta"], d["eta"][:, :10])
    np.testing.assert_array_equal(few["eps"], d["eps"][:, :5])
    r = np.corrcoef(d["eta"][0].T)[0, 1]
    assert abs(r - 0.5) < 0.05
    assert abs(d["eps"].std() - 0.2) < 0.03
    other = pmx.simulate_random_effects(omega, n_subjects=10, random_state=4)
    assert not np.array_equal(other["eta"][0], few["eta"][0])
    assert other["eps"].shape == (1, 0, 0)


def test_draws_refusals():
    with pytest.raises(ValueError, match="square"):
        pmx.simulate_random_effects(np.ones((2, 3), np.float32))
    with pytest.raises(ValueError, match="symmetric"):
        pmx.simulate_random_effects(np.array([[1, 0.2], [0.3, 1]], np.float32))
    with pytest.raises(ValueError, match="positive definite"):
        pmx.simulate_random_effects(np.array([[1, 2], [2, 1]], np.float32))
    with pytest.raises(ValueError, match="n_replicates"):
        pmx.simulate_random_effects(np.eye(1, dtype=np.float32), n_replicates=0)
    with pytest.raises(ValueError, match="random_state"):
        pmx.simulate_random_effects(np.eye(1, dtype=np.float32), random_state=-1)
    with pytest.raises((ValueError, TypeError), match="device"):
        pmx.simulate_random_effects(np.eye(1, dtype=np.float32), device="nowhere")


def _type7(v, p):
    return np.quantile(np.asarray(v, np.float64), p, method="linear")


def test_vpc_matches_the_reference_binning():
    rng = np.random.default_rng(0)
    t = np.tile(np.arange(1, 9, dtype=np.float32), 25)
    obs = rng.normal(size=t.size).astype(np.float32)
    sim = rng.normal(size=(60, t.size)).astype(np.float32)
    edges = np.array([0.5, 2.5, 4.5, 8.5], np.float32)
    out = pmx.vpc(t, obs, sim, bins=edges, pi=(0.1, 0.5, 0.9), ci=(0.05, 0.95))
    assert out["obs_quantiles"].shape == (1, 3, 3)
    assert out["sim_quantiles"].shape == (60, 1, 3, 3)
    assert out["sim_quantiles_ci"].shape == (1, 3, 3, 2)
    np.testing.assert_array_equal(out["bin_edges"], edges)
    for b in range(3):
        m = (t >= edges[b]) & ((t < edges[b + 1]) if b < 2 else (t <= edges[b + 1]))
        assert out["bin_count"][0, b] == m.sum()
        np.testing.assert_allclose(out["obs_quantiles"][0, b], _type7(obs[m], [0.1, 0.5, 0.9]), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out["bin_mid"][0, b], t[m].mean(), rtol=1e-5)
        per_rep = np.array([_type7(sim[r, m], [0.1, 0.5, 0.9]) for r in range(60)])
        np.testing.assert_allclose(out["sim_quantiles"][:, 0, b], per_rep, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out["sim_quantiles_ci"][0, b], _type7(out["sim_quantiles"][:, 0, b], [0.05, 0.95]).T,
                                   rtol=1e-5, atol=1e-5)
    assert np.all(np.isnan(out["pred_bin_median"]))


def test_vpc_equal_count_bins_strata_pred_corr_and_blq():
    rng = np.random.default_rng(1)
    n = 120
    t = rng.uniform(0, 24, n).astype(np.float32)
    strata = (np.arange(n) % 2).astype(np.int32)
    pred = (2.0 + np.exp(-t / 8)).astype(np.float32)
    obs = (pred * np.exp(0.2 * rng.normal(size=n))).astype(np.float32)
    sim = (pred * np.exp(0.2 * rng.normal(size=(30, n)))).astype(np.float32)
    out = pmx.vpc(t, obs, sim, bins=4, stratify=strata, pred_corr=True, pred=pred, lloq=1.9, bin_mid="middle")
    assert out["bin_count"].shape == (2, 4) and out["bin_count"].sum() == n
    np.testing.assert_allclose(out["bin_edges"], _type7(t, np.arange(5) / 4), rtol=1e-5)
    e = out["bin_edges"]
    np.testing.assert_allclose(out["bin_mid"][0], (e[:-1] + e[1:]) / 2, rtol=1e-6)
    b = np.clip(np.searchsorted(e, t, side="right") - 1, 0, 3)
    for s in range(2):
        for k in range(4):
            m = (strata == s) & (b == k)
            pm = np.median(pred[m])
            np.testing.assert_allclose(out["pred_bin_median"][s, k], pm, rtol=1e-6)
            blq = obs[m] < 1.9
            np.testing.assert_allclose(out["obs_blq_fraction"][s, k], blq.mean(), rtol=1e-6)
            y = np.where(blq, -np.inf, obs[m] * pm / pred[m])
            want = _type7(y, [0.05, 0.5, 0.95])
            got = out["obs_quantiles"][s, k]
            for g, w in zip(got, want):
                if np.isfinite(w):
                    np.testing.assert_allclose(g, w, rtol=1e-4)
                else:
                    assert np.isnan(g)
    assert out["sim_blq_fraction_ci"].shape == (2, 4, 3)


def test_vpc_refusals():
    t = np.arange(10, dtype=np.float32)
    y = np.zeros(10, np.float32)
    s = np.zeros((5, 10), np.float32)
    with pytest.raises(ValueError, match="observed"):
        pmx.vpc(t, y[:9], s)
    with pytest.raises(ValueError, match="simulated"):
        pmx.vpc(t, y, s[:, :9])
    with pytest.raises(ValueError, match="increasing"):
        pmx.vpc(t, y, s, bins=[0, 2, 1])
    with pytest.raises(ValueError, match="pi"):
        pmx.vpc(t, y, s, pi=(0.5, 1.5))
    with pytest.raises(ValueError, match="pred"):
        pmx.vpc(t, y, s, pred_corr=True)
    with pytest.raises(ValueError, match="pred_corr_lower_bnd"):
        pmx.vpc(t, y, s, pred_corr=True, pred=np.zeros(10, np.float32))
    with pytest.raises(TypeError, match="pred_corr"):
        pmx.vpc(t, y, s, pred_corr=1)
    with pytest.raises(ValueError, match="bin_mid"):
        pmx.vpc(t, y, s, bin_mid="median")
    with pytest.raises(ValueError, match="stratify"):
        pmx.vpc(t, y, s, stratify=-np.ones(10, np.int32))
    bad = y.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pmx.vpc(t, bad, s)


def _npde_oracle(obs, sim, ids):
    """The npde package's Cholesky decorrelation per subject, pd boundary 1/K."""
    k = sim.shape[0]
    pde = np.empty(obs.size)
    for i in np.unique(ids):
        m = ids == i
        ys = sim[:, m].astype(np.float64)
        e = ys.mean(0)
        v = np.cov(ys, rowvar=False).reshape(m.sum(), m.sum())
        linv = np.linalg.inv(np.linalg.cholesky(v))
        yo = linv @ (obs[m] - e)
        yd = (linv @ (ys - e).T).T
        p = (yd < yo).mean(0)
        pde[m] = np.clip(p, 1 / k, 1 - 1 / k)
    return pde


def test_npde_matches_the_reference_decorrelation():
    rng = np.random.default_rng(2)
    ids = np.repeat(np.arange(15), 4).astype(np.int32)
    cov = np.array([[1, .6, .3, .1], [.6, 1, .6, .3], [.3, .6, 1, .6], [.1, .3, .6, 1]])
    l = np.linalg.cholesky(cov)
    sim = np.concatenate([(l @ rng.normal(size=(4, 400))).T for _ in range(15)], axis=1).astype(np.float32)
    obs = np.concatenate([l @ rng.normal(size=4) for _ in range(15)]).astype(np.float32)
    out = pmx.npde(obs, sim, ids)
    for key in ("npde", "npd", "pde", "pd"):
        assert out[key].shape == (60,) and out[key].dtype == np.float32
    want = _npde_oracle(obs, sim, ids)
    # one replicate on either side of an observation is the float32 decorrelation's margin
    assert np.max(np.abs(out["pde"] - want)) <= 2.0 / 400
    np.testing.assert_allclose(out["pd"], np.clip((sim < obs).mean(0), 1 / 400, 1 - 1 / 400), atol=1e-6)
    t = out["npde_tests"]
    assert t["n"] == 60
    np.testing.assert_allclose(t["mean"], out["npde"].mean(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(t["variance"], out["npde"].var(ddof=1), rtol=1e-4)
    assert 0 <= t["p_global"] <= 1 and t["p_global"] == pytest.approx(min(1, 3 * min(t["p_mean"], t["p_variance"], t["p_normality"])), rel=1e-5)
    inv = pmx.npde(obs, sim, ids, decorr_method="inverse")
    assert inv["npde"].shape == (60,)
    np.testing.assert_array_equal(inv["npd"], out["npd"])


def test_npde_censoring_and_refusals():
    rng = np.random.default_rng(3)
    ids = np.repeat(np.arange(5), 3).astype(np.int32)
    sim = rng.normal(size=(50, 15)).astype(np.float32)
    obs = rng.normal(size=15).astype(np.float32)
    obs[[0, 4]] = -5
    out = pmx.npde(obs, sim, ids, lloq=-4.0)
    assert np.isnan(out["npde"][[0, 4]]).all() and np.isfinite(np.delete(out["npde"], [0, 4])).all()
    assert out["npde_tests"]["n"] == 13
    with pytest.raises(ValueError, match="polar"):
        pmx.npde(obs, sim, ids, decorr_method="polar")
    with pytest.raises(ValueError, match="cens_method"):
        pmx.npde(obs, sim, ids, cens_method="cdf")
    with pytest.raises(ValueError, match="ties"):
        pmx.npde(obs, sim, ids, ties=False)
    with pytest.raises(ValueError, match="two replicates"):
        pmx.npde(obs, sim[:1], ids)
    with pytest.raises(ValueError, match="positive definite"):
        pmx.npde(obs, np.repeat(sim[:1], 3, axis=0), ids)  # identical replicates: a zero covariance
    with pytest.raises(ValueError, match="ids"):
        pmx.npde(obs, sim, ids[:5])


def test_public_names():
    assert mojolearn.pharmacometrics is pmx
    assert pmx.__all__ == ["simulate_random_effects", "vpc", "npde"]
    with pytest.raises(TypeError):
        pmx.vpc(np.zeros(3), np.zeros(3), np.zeros((2, 3)), callback=lambda: None)
