# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE PHARMACOMETRICS LANES (lane nlme-sim-1, 2026-11-29): mojolearn.pharmacometrics.vpc and
# npde. tools/identity_break.py executes this file in its own namespace after every helper exists; it loads after
# functions.py (id order), whose `_functions_d` digest it uses. Helpers carry the `_pmx_` prefix.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): every input is generated here from the
# harness's hashed stream (`_hw`, a pure function of its seed string), never the board fixture `X`, at the smallest
# size that reaches each path once: 96 observations and 50 replicates for
# the VPC, 12 subjects of 4 observations and 60 replicates for the NPDE. Device-agnostic: no `device=`, no vendor
# read. Every reference is RECORD OWED to the release's one verification. The fault arms are
# coverage-pmx-gpu / coverage-pmx-cpu (tools/identity_lanes/coverage_sabotage.tsv).

_PMX_BATCH_NA = ("n/a:function (a public function over the whole input it is given; a row subset is another call, "
                 "so there is no row-wise batch proposition)")


def _pmx_vpc_data(tag):
    """96 observations at 8 times x 12 subjects, 50 simulated replicates, a positive population prediction."""
    t = np.ascontiguousarray(np.tile(np.arange(1, 9, dtype=np.float32), 12))
    pred = np.ascontiguousarray(np.float32(2) + np.float32(4) / t)
    obs = np.ascontiguousarray(pred * (np.float32(1) + _hw((96,), tag + ":obs", -0.4, 0.4)))
    sim = np.ascontiguousarray(pred[None, :] * (np.float32(1) + _hw((50, 96), tag + ":sim", -0.4, 0.4)))
    return t, obs, sim, pred


def _pmx_npde_data(tag):
    """12 subjects of 4 observations; 60 replicates whose values share a per-subject term (correlated rows)."""
    ids = np.ascontiguousarray(np.repeat(np.arange(12, dtype=np.int32), 4))
    shared = _hw((60, 12), tag + ":shared", -1.0, 1.0)
    sim = np.ascontiguousarray(_hw((60, 48), tag + ":sim", -1.0, 1.0) + np.float32(0.6) * np.repeat(shared, 4, axis=1))
    obs = np.ascontiguousarray(_hw((48,), tag + ":obs", -1.0, 1.0)
                               + np.float32(0.6) * np.repeat(_hw((12,), tag + ":obs-shared", -1.0, 1.0), 4))
    return obs, sim, ids


def _pmx_npde_large(tag):
    """3 subjects of 40 observations (at or above pmx/device.mojo PMX_BLOCK_MIN_OBS: the device's block form, lane
    devices-gaps-a); 120 replicates (more than a subject's observations, so its covariance is positive definite)."""
    ids = np.ascontiguousarray(np.repeat(np.arange(3, dtype=np.int32), 40))
    shared = _hw((120, 3), tag + ":shared", -1.0, 1.0)
    sim = np.ascontiguousarray(_hw((120, 120), tag + ":sim", -1.0, 1.0)
                               + np.float32(0.6) * np.repeat(shared, 40, axis=1))
    obs = np.ascontiguousarray(_hw((120,), tag + ":obs", -1.0, 1.0)
                               + np.float32(0.6) * np.repeat(_hw((3,), tag + ":obs-shared", -1.0, 1.0), 40))
    return obs, sim, ids


def _pmx_tests_d(block):
    return _functions_d(np.asarray([block[k] for k in sorted(block)], dtype=np.float64))


@lane("pmx-vpc")
def _(ml, X, yc, yr, Xh=None):
    """vpc: 4 equal-count bins over time, two strata, the 5/50/95th percentiles and their 5/50/95% intervals."""
    t, obs, sim, _pred = _pmx_vpc_data("pmx-vpc")
    strata = np.ascontiguousarray((np.arange(96) % 2).astype(np.int32))
    out = ml.pharmacometrics.vpc(t, obs, sim, bins=4, stratify=strata)
    return _fit({k: _functions_d(out[k]) for k in ("bin_edges", "bin_count", "bin_mid", "obs_quantiles",
                                                   "sim_quantiles", "sim_quantiles_ci")})


@lane("pmx-vpc-pc-blq")
def _(ml, X, yc, yr, Xh=None):
    """vpc: explicit edges, the prediction correction (pcVPC), an LLOQ that censors part of every replicate, the
    BLQ fractions and their intervals, bin_mid='middle'."""
    t, obs, sim, pred = _pmx_vpc_data("pmx-vpc-pc-blq")
    edges = np.array([0.5, 2.5, 4.5, 8.5], np.float32)
    out = ml.pharmacometrics.vpc(t, obs, sim, bins=edges, pred_corr=True, pred=pred, lloq=2.4, bin_mid="middle",
                                 pi=(0.1, 0.5, 0.9), ci=(0.05, 0.95))
    return _fit({k: _functions_d(out[k]) for k in ("bin_mid", "obs_quantiles", "sim_quantiles_ci",
                                                   "obs_blq_fraction", "sim_blq_fraction_ci", "pred_bin_median")})


@lane("pmx-npde")
def _(ml, X, yc, yr, Xh=None):
    """npde: Cholesky decorrelation per subject, pd / pde / npd / npde and both gof test blocks."""
    obs, sim, ids = _pmx_npde_data("pmx-npde")
    out = ml.pharmacometrics.npde(obs, sim, ids)
    lobs, lsim, lids = _pmx_npde_large("pmx-npde-large")
    big = ml.pharmacometrics.npde(lobs, lsim, lids)
    return _fit(dict(npde=_functions_d(out["npde"]), npd=_functions_d(out["npd"]), pde=_functions_d(out["pde"]),
                     npde_tests=_pmx_tests_d(out["npde_tests"]), npd_tests=_pmx_tests_d(out["npd_tests"]),
                     large_pde=_functions_d(big["pde"]), large_npde_tests=_pmx_tests_d(big["npde_tests"])))


@lane("pmx-npde-inverse")
def _(ml, X, yc, yr, Xh=None):
    """npde: the inverse square-root decorrelation (Jacobi) with an LLOQ that omits part of the observations."""
    obs, sim, ids = _pmx_npde_data("pmx-npde-inverse")
    out = ml.pharmacometrics.npde(obs, sim, ids, decorr_method="inverse", lloq=-0.9)
    lobs, lsim, lids = _pmx_npde_large("pmx-npde-inverse-large")
    big = ml.pharmacometrics.npde(lobs, lsim, lids, decorr_method="inverse", lloq=-0.9)
    return _fit(dict(npde=_functions_d(out["npde"]), npd=_functions_d(out["npd"]),
                     npde_tests=_pmx_tests_d(out["npde_tests"]), large_pde=_functions_d(big["pde"])))


@lane("pmx-nlme-replicates")
def _(ml, X, yc, yr, Xh=None):
    """NonlinearMixedEffects.simulate(n_replicates=2): 8 subjects of a one-compartment oral model with a full
    OMEGA and combined error, two replicates in one launch (the replicate streams; lane fixtures-light-2,
    2026-11-29: was six, and the replicate-streams arms move replicate 1 onward)."""
    ids = np.ascontiguousarray(np.repeat(np.arange(1, 9), 5).astype(np.float32))
    t = np.ascontiguousarray(np.tile(np.array([0, 0.5, 1, 3, 8], np.float32), 8))
    amt = np.ascontiguousarray(np.where(t == 0, 100, 0).astype(np.float32))
    m = ml.NonlinearMixedEffects("one_compartment_oral", theta=[1.0, 2.0, 20.0],
                                 omega=[[0.09, 0.01, 0.0], [0.01, 0.04, 0.0], [0.0, 0.0, 0.04]],
                                 sigma=[0.01, 0.02], error="combined")
    sims = m.simulate(ids, t, AMT=amt, seed=17, n_replicates=2)
    return _fit(dict(replicates=_functions_d(sims)))


_batch_decl(_PMX_BATCH_NA, "pmx-nlme-replicates","pmx-vpc", "pmx-vpc-pc-blq", "pmx-npde", "pmx-npde-inverse")
