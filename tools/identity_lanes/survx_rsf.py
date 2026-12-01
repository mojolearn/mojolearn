# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nf-portfolio-rsf's IDENTITY LANE (2026-12-01): mojolearn.survx.RandomSurvivalForest (release family `survx`;
# the bindings `_mojolearn_x_survx_rsf` and `_mojolearn_x_survx_rsf_host`; RECORD OWED).
#
# Verify through `device=`: the lane calls the estimator with no `device=` and the harness's view gives the side, so
# the same lane runs the device column (the forest's device builder with survx/rsf_objective.mojo, the curves and
# predict kernels of survx/rsf_device.mojo) and the host column (the host builder's log-rank branch,
# survx/rsf_host.mojo). The fixture is light (AGENTS.md "Verification has light fixtures"): 120 subjects, 4 features,
# times on a grid of tenths (ties), about a third censored, a few censored before the first event time; at most 8
# trees of depth at most 6 over 16 bins. Every code path once: the bootstrap and the full sample, a feature count
# and the 'sqrt' fraction, max_leaf_nodes, and the three predictions. Each part digests the event times, the fitted
# arrays, the three predictions of 24 subjects and the model's digest_.
#
# Loaded by tools/identity_break.py after `functions`; helpers here are prefixed `_survx_rsf_`.


def _survx_rsf_fixture(n, tag):
    """n subjects: 4 rounded hashed features; times in tenths that shrink with the first feature (many ties); about a
    third censored; y the structured (event, time) array of sksurv.util.Surv.from_arrays."""
    X = np.ascontiguousarray(np.round(_hw((n, 4), tag + ":x", -1.0, 1.0), 3).astype(np.float32))
    u = _hw((n,), tag + ":t", 0.0, 1.0).astype(np.float64)
    t = np.maximum(np.round(0.1 + 9.9 * u / (1.5 + X[:, 0].astype(np.float64)), 1), 0.1)
    e = _hw((n,), tag + ":e", 0.0, 1.0) > np.float32(0.34)
    y = np.zeros(n, dtype=[("event", "?"), ("time", "<f8")])
    y["event"] = e
    y["time"] = t
    return X, y


def _survx_rsf_parts(rsf, Xq):
    return _functions_d(rsf.unique_times_, rsf._offsets, rsf._colid, rsf._quesval, rsf._left, rsf._curves,
                        rsf.predict(Xq), rsf.predict_cumulative_hazard_function(Xq),
                        rsf.predict_survival_function(Xq), rsf.digest_)


@lane("fn-survx-rsf")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.survx.RandomSurvivalForest (lane nf-portfolio-rsf, 2026-12-01; RECORD OWED): 120 subjects of
    `_survx_rsf_fixture`. Parts: bootstrap (8 trees, depth 6, 'sqrt' features), full (no bootstrap, every feature),
    leaves (max_leaf_nodes 6, 2 features, max_samples 0.75). Sabotage arms coverage-survx-rsf-gain-gpu and -cpu (a
    later bin's statistic raised in the device objective / the host builder's branch: the splits move),
    coverage-survx-rsf-curves-cpu (each hazard step scaled, host only) and coverage-survx-rsf-average-gpu (the
    ensemble's 1 / n_trees scaled, device only)."""
    Xf, y = _survx_rsf_fixture(120, "fn-survx-rsf")
    Xq = Xf[:24]
    R = ml.survx.RandomSurvivalForest
    common = dict(n_bins=16, random_state=7)
    return _functions_resident(ml, "RandomSurvivalForest", lambda p: dict(
        bootstrap=_survx_rsf_parts(R(n_estimators=8, max_depth=6, **common).fit(Xf, y), Xq),
        full=_survx_rsf_parts(R(n_estimators=4, max_depth=5, bootstrap=False, max_features=None,
                                min_samples_leaf=5, **common).fit(Xf, y), Xq),
        leaves=_survx_rsf_parts(R(n_estimators=4, max_leaf_nodes=6, max_features=2, max_samples=0.75,
                                  **common).fit(Xf, y), Xq),
    ), form="scalar")
