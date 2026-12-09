# SPDX-License-Identifier: Apache-2.0
"""`pharmacometrics.vpc`, `pharmacometrics.npde` and `NonlinearMixedEffects.simulate(n_replicates=)` at the Python
boundary: what the old package's bindings/mojolearn/tests/test_pharmacometrics.py (last at e8b04101e1^) checked there
and no current file did (audit parity-tests E, chunk 5): the returned dicts, their keys, shapes and dtypes, the binning
(given edges, equal-count bins, strata, the 'middle' bin mid), prediction correction and BLQ fractions, the npde
package's decorrelation and its pd boundary 1/(2K), censoring, the refusals by name, the replicate rule of simulate and
the two diagnostics run on the estimator's own replicates. The old test compared against NumPy restatements of the R
references on random data; here the inputs are small enough that the reference numbers are worked by hand in the
comments (R's quantile type 7; npde's pd clipped to [1/(2K), 1 - 1/(2K)]; a one-observation subject's decorrelation is
a positive scaling, so its pde is its pd). The kernels' units are the native check src/checks/native_tests/
pmx_check.mojo. No reference answer is computed: NumPy lays out inputs only. PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

pmx = ml.pharmacometrics
NAN = float("nan")


def _arrays(d):
    return {k: (v if isinstance(v, dict) or not hasattr(v, "__len__") and not hasattr(v, "__array__")
                else np.asarray(v)) for k, v in d.items()}


def _field(obj, name):
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


def _close(got, want, tol):
    got = np.asarray(got, np.float64).ravel()
    want = np.asarray(want, np.float64).ravel()
    assert got.shape == want.shape, (got.shape, want.shape)
    for g, w in zip(got, want):
        if math.isnan(w):
            assert math.isnan(g), (g, w)
        else:
            assert abs(g - w) <= tol * max(1.0, abs(w)), (g, w)


def test_vpc_given_edges_type7_quantiles():
    # one bin [0.5, 4.5] holding t = 1, 2, 3, 4; type 7 quantiles at 0.25 / 0.5 / 0.75 of 1, 2, 3, 4 are
    # 1.75, 2.5, 3.25 and of 2, 4, 6, 8 are 3.5, 5, 6.5; over the two replicates the 0.05 / 0.95 levels are
    # a + 0.05 (b - a) and a + 0.95 (b - a)
    t = np.array([1, 2, 3, 4], np.float32)
    obs = np.array([1, 2, 3, 4], np.float32)
    sim = np.array([[1, 2, 3, 4], [2, 4, 6, 8]], np.float32)
    edges = np.array([0.5, 4.5], np.float32)
    out = _arrays(pmx.vpc(t, obs, sim, bins=edges, pi=(0.25, 0.5, 0.75), ci=(0.05, 0.95)))
    assert out["obs_quantiles"].shape == (1, 1, 3)
    assert out["sim_quantiles"].shape == (2, 1, 1, 3)
    assert out["sim_quantiles_ci"].shape == (1, 1, 3, 2)
    _close(out["bin_edges"], [0.5, 4.5], 0.0)
    assert out["bin_count"][0, 0] == 4
    _close(out["obs_quantiles"][0, 0], [1.75, 2.5, 3.25], 1e-6)
    _close(out["bin_mid"][0, 0], 2.5, 1e-6)
    _close(out["sim_quantiles"][0, 0, 0], [1.75, 2.5, 3.25], 1e-6)
    _close(out["sim_quantiles"][1, 0, 0], [3.5, 5.0, 6.5], 1e-6)
    _close(out["sim_quantiles_ci"][0, 0], [[1.8375, 3.4125], [2.625, 4.875], [3.4125, 6.3375]], 1e-5)
    assert np.all(np.isnan(out["pred_bin_median"]))


def test_vpc_equal_count_bins_strata_pred_corr_and_blq():
    # two equal-count bins over t = 1..8: edges at the type 7 quantiles 0, 0.5, 1 of t: 1, 4.5, 8; stratum 0 holds
    # t = 1..4 (bin 0), stratum 1 t = 5..8 (bin 1, the last bin closed); 'middle' mids 2.75 and 6.25; pred 2
    # everywhere: the corrected observation is the observation; lloq 1.9 censors the one observation 1 of stratum 0:
    # BLQ fraction 1/4 there, and its 0.05 quantile touches the censored value (NaN), its 0.5 / 0.95 are 3
    t = np.arange(1, 9, dtype=np.float32)
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1], np.int32)
    pred = np.full(8, 2.0, np.float32)
    obs = np.array([1, 3, 3, 3, 3, 3, 3, 3], np.float32)
    sim = np.full((2, 8), 3.0, np.float32)
    out = _arrays(pmx.vpc(t, obs, sim, bins=2, stratify=strata, pred_corr=True, pred=pred, lloq=1.9,
                          bin_mid="middle"))
    assert out["bin_count"].shape == (2, 2) and out["bin_count"].sum() == 8
    assert out["bin_count"][0, 0] == 4 and out["bin_count"][1, 1] == 4
    _close(out["bin_edges"], [1.0, 4.5, 8.0], 1e-6)
    _close(out["bin_mid"][0], [2.75, 6.25], 1e-6)
    _close(out["pred_bin_median"][0, 0], 2.0, 1e-6)
    _close(out["pred_bin_median"][1, 1], 2.0, 1e-6)
    _close(out["obs_blq_fraction"][0, 0], 0.25, 1e-6)
    _close(out["obs_blq_fraction"][1, 1], 0.0, 1e-6)
    _close(out["obs_quantiles"][0, 0], [NAN, 3.0, 3.0], 1e-5)
    _close(out["obs_quantiles"][1, 1], [3.0, 3.0, 3.0], 1e-5)
    assert out["sim_blq_fraction_ci"].shape == (2, 2, 3)


def test_vpc_refusals():
    t = np.arange(10, dtype=np.float32)
    y = np.zeros(10, np.float32)
    s = np.zeros((5, 10), np.float32)
    with pytest.raises(ValueError, match="observed"):
        pmx.vpc(t, y[:9], s)
    with pytest.raises(ValueError, match="simulated"):
        pmx.vpc(t, y, s[:, :9])
    with pytest.raises(ValueError, match="increasing"):
        pmx.vpc(t, y, s, bins=np.array([0, 2, 1], np.float32))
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


# Single-observation subjects, K = 4 replicates 1, 2, 3, 4: pd = #(sim < obs) / 4, clipped to [1/8, 7/8]; obs 2.5 ->
# 0.5, obs 0.5 -> 0 -> 1/8, obs 4.5 -> 1 -> 7/8, obs 3.5 -> 3/4; npde = Phi^-1(pde): 0, -1.1503493803760079,
# +1.1503493803760079, 0.6744897501960817.
_Z18 = 1.1503493803760079
_Z34 = 0.6744897501960817


def _npde_case():
    ids = np.array([0, 1, 2, 3], np.int32)
    obs = np.array([2.5, 0.5, 4.5, 3.5], np.float32)
    sim = np.tile(np.array([[1.0], [2.0], [3.0], [4.0]], np.float32), (1, 4))
    return obs, sim, ids


def test_npde_by_hand():
    obs, sim, ids = _npde_case()
    out = _arrays(pmx.npde(obs, sim, ids))
    for key in ("npde", "npd", "pde", "pd"):
        assert out[key].shape == (4,) and out[key].dtype == np.float32, key
    _close(out["pd"], [0.5, 0.125, 0.875, 0.75], 1e-6)
    _close(out["pde"], [0.5, 0.125, 0.875, 0.75], 1e-6)
    _close(out["npde"], [0.0, -_Z18, _Z18, _Z34], 1e-5)
    tests = out["npde_tests"]
    assert _field(tests, "n") == 4
    p = [_field(tests, k) for k in ("p_mean", "p_variance", "p_normality", "p_global")]
    assert all(0.0 <= v <= 1.0 for v in p)
    # each test's p-value is Bonferroni-corrected (gof.test: min(1, 3 p)), so the global p is their minimum
    assert abs(p[3] - min(p[:3])) <= 1e-5 * max(1e-30, p[3])
    inv = _arrays(pmx.npde(obs, sim, ids, decorr_method="inverse"))
    assert inv["npde"].shape == (4,)
    assert inv["npd"].tobytes() == out["npd"].tobytes()


def test_npde_censoring_and_refusals():
    obs, sim, ids = _npde_case()
    out = _arrays(pmx.npde(obs, sim, ids, lloq=0.75))  # observation 1 (0.5) is below the limit
    assert math.isnan(out["npde"][1]) and np.isfinite(np.delete(out["npde"], [1])).all()
    assert _field(out["npde_tests"], "n") == 3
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
        pmx.npde(obs, sim, ids[:2])


def test_public_names():
    for name in ("NonlinearMixedEffects", "simulate", "vpc", "npde", "expm", "expm_multiply", "read_nmtran"):
        assert name in pmx.__all__, name
    with pytest.raises(TypeError):
        pmx.vpc(np.zeros(3, np.float32), np.zeros(3, np.float32), np.zeros((2, 3), np.float32), callback=lambda: None)


def _nlme_design(n_sub=12):
    ids = np.repeat(np.arange(1, n_sub + 1), 6).astype(np.float32)
    t = np.tile(np.array([0, 0.5, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    return ids, t, amt


def test_nlme_simulate_replicates():
    ids, t, amt = _nlme_design()
    m = ml.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01])
    one = np.asarray(m.simulate(ids, t, AMT=amt, seed=4))
    five = np.asarray(m.simulate(ids, t, AMT=amt, seed=4, n_replicates=5))
    three = np.asarray(m.simulate(ids, t, AMT=amt, seed=4, n_replicates=3))
    assert five.shape == (5, ids.size) and five.dtype == np.float32
    assert five[0].tobytes() == one.tobytes()          # replicate 0 is the single simulation
    assert five[:3].tobytes() == three.tobytes()       # a replicate does not depend on the replicate count
    obs = t > 0
    assert np.isnan(five[:, ~obs]).all() and np.isfinite(five[:, obs]).all()
    assert not np.array_equal(five[1], five[2])
    with pytest.raises(ValueError, match="n_replicates"):
        m.simulate(ids, t, AMT=amt, n_replicates=0)
    with pytest.raises(TypeError, match="n_replicates"):
        m.simulate(ids, t, AMT=amt, n_replicates=2.0)


def test_vpc_and_npde_from_nlme_replicates():
    ids, t, amt = _nlme_design()
    m = ml.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01])
    obs = t > 0
    dv = np.ascontiguousarray(np.asarray(m.simulate(ids, t, AMT=amt, seed=1))[obs])
    sim = np.ascontiguousarray(np.asarray(m.simulate(ids, t, AMT=amt, seed=2, n_replicates=200))[:, obs])
    v = _arrays(pmx.vpc(np.ascontiguousarray(t[obs]), dv, sim,
                        bins=np.array([0.25, 0.75, 1.5, 3, 6, 9], np.float32)))
    assert v["bin_count"].sum() == obs.sum()
    lo, hi = v["sim_quantiles_ci"][0, :, 1, 0], v["sim_quantiles_ci"][0, :, 1, -1]
    assert np.all(lo <= hi)
    d = pmx.npde(dv, sim, np.ascontiguousarray(ids[obs].astype(np.int32)))
    # the data were simulated from the model itself: the global test should not reject at 1%
    assert _field(d["npde_tests"], "p_global") > 0.01
