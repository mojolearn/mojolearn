# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE BAYESIAN SAMPLING FAMILY'S LANES (release family `bayes`; lane nf-mcmc, 2026-12-01; RECORD OWED).
#
# tools/identity_break.py executes this file in the harness's namespace. It loads BEFORE `functions` (fragments load
# in name order), so nothing here reads a `_functions_*` helper at load time; the lane bodies call
# `_functions_d` when they run, after every fragment has loaded. Every lane loads the bayes bindings
# (`_mojolearn_x_bayes_host`, and `_mojolearn_x_bayes` on a GPU) and nothing of another family.
#
# The samplers have a GPU route (the same bodies as the host column, one thread per chain): their lanes record both
# sides, and the GPU column must equal the CPU column word for word. The diagnostics have both columns too (one body
# over float64 words, one parameter per GPU thread; lane cov-nf-c-gpu-bayesbe, 2026-12-01): their lane records both
# sides, and so does MCMC.summary (it runs where the MCMC object runs).
# Fixtures are LIGHT (AGENTS.md "Verification has light fixtures"):
# each sampler path once, a handful of chains, warmup just long enough to reach Stan's adaptation windows (num_warmup
# >= 20 opens them; 40 gives an initial buffer of 6, one 30-iteration window and a terminal buffer of 4), and a few
# dozen kept draws. Every input is float32 from the hashed stream or an exact literal: the same words on every box.

_bayes_BATCH_NA = ("n/a:function (a sampling run or a diagnostic over the whole input it is given; a row subset is "
                   "another call, so there is no row-wise batch proposition)")


def _bayes_cov3():
    """A 3 x 3 symmetric positive definite covariance of exact float32 words."""
    return np.array([[1.0, 0.5, 0.0], [0.5, 2.0, 0.25], [0.0, 0.25, 1.5]], dtype=np.float32)


def _bayes_regression(n, tag):
    """n rows, two float32 covariates in [-1, 1) from the hashed stream; a Gaussian response and 0/1 labels from
    fixed-order IEEE operations on them."""
    X = np.ascontiguousarray(_hw((n, 2), tag + ":x", -1.0, 1.0))
    noise = _hw((n,), tag + ":e", -0.5, 0.5)
    y = np.ascontiguousarray(((np.float32(0.5) + np.float32(1.5) * X[:, 0]) - X[:, 1]) + noise)
    yb = np.ascontiguousarray(((X[:, 0] - X[:, 1]) + noise > np.float32(0.0)).astype(np.float32))
    return X, y, yb


def _bayes_parts(m):
    """A run's answer: the kept draws by name, every extra field, and the last state; the run's own summary
    (MCMC.summary, the diagnostics over the draws on the run's device) and the run's `digest_` and `training_digest_` (as
    UTF-8 bytes, read after the answer calls: a read-only call that moved the state moves the lane) (lane cov-nf-c,
    2026-12-01)."""
    return _functions_d(m.get_samples(group_by_chain=True), m.get_extra_fields(group_by_chain=True), m.last_state,
                        m.summary(), np.frombuffer(m.digest_.encode("utf-8"), dtype=np.uint8),
                        np.frombuffer(m.training_digest_.encode("utf-8"), dtype=np.uint8))


@lane("bayes-nuts")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.bayes.NUTS through MCMC (RECORD OWED): the correlated 3-D Gaussian (4 chains, 40 warmup with one
    adaptation window, 24 draws, max_tree_depth 6) and the eight-schools hierarchical model (2 chains, 40 warmup, 16
    draws, thinning 2 of 32); each part digests the draws, the extra fields (accept_prob, potential_energy,
    diverging, num_steps, tree_depth) and the last state (positions, tuned step sizes, mass diagonals)."""
    b = ml.bayes
    fields = ("accept_prob", "potential_energy", "num_steps", "tree_depth")
    g = b.MCMC(b.NUTS(b.MultivariateNormalModel(np.array([1.0, -1.0, 0.5], dtype=np.float32), _bayes_cov3()),
                      max_tree_depth=6), num_warmup=40, num_samples=24, num_chains=4)
    g.run(20261201, extra_fields=fields)
    y8 = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float32)
    s8 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float32)
    h = b.MCMC(b.NUTS(b.HierarchicalNormalModel(y8, s8), target_accept_prob=0.9), num_warmup=40, num_samples=32,
               num_chains=2, thinning=2)
    h.run(7, extra_fields=fields)
    return _fit(dict(gauss=_bayes_parts(g), hier=_bayes_parts(h)))


@lane("bayes-hmc-rwm")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.bayes.HMC and RandomWalkMetropolis through MCMC (RECORD OWED): HMC with num_steps 5 on the linear
    regression (48 rows, 2 covariates and an intercept; 3 chains, 40 warmup, 16 draws), HMC with
    trajectory_length 1.5 (num_steps None: the step count follows the tuned step) on the logistic regression without
    an intercept (2 chains, 40 warmup, 16 draws), and random-walk Metropolis (scale 0.7, no warmup, a caller's
    initial point per chain) on the 3-D Gaussian (3 chains, 40 draws); digests as bayes-nuts."""
    b = ml.bayes
    Xr, y, yb = _bayes_regression(48, "bayes-hmc-rwm")
    fields = ("accept_prob", "potential_energy", "num_steps")
    lin = b.MCMC(b.HMC(b.LinearRegressionModel(Xr, y), num_steps=5), num_warmup=40, num_samples=16, num_chains=3)
    lin.run(11, extra_fields=fields)
    lg = b.MCMC(b.HMC(b.LogisticRegressionModel(Xr, yb, fit_intercept=False), trajectory_length=1.5),
                num_warmup=40, num_samples=16, num_chains=2)
    lg.run(12, extra_fields=fields)
    rw = b.MCMC(b.RandomWalkMetropolis(b.MultivariateNormalModel(np.zeros(3, dtype=np.float32), _bayes_cov3()),
                                       scale=0.7), num_warmup=0, num_samples=40, num_chains=3)
    rw.run(13, init_params=np.array([[0.5, 0.0, -0.5], [1.0, 1.0, 1.0], [-1.0, 0.25, 0.0]], dtype=np.float32),
           extra_fields=("accept_prob",))
    return _fit(dict(linreg=_bayes_parts(lin), logreg=_bayes_parts(lg), rwm=_bayes_parts(rw)))


@lane("bayes-diagnostics")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.bayes.rhat, ess, mcse and summary (RECORD OWED): a (4 chains, 50 draws, 3) float32 array from the
    hashed stream with a drift along the draws added elementwise in float32 (draw index times 0.02, so the chains
    are not stationary and R-hat and the ESS move off their trivial values), and a (3, 21) float64 array (an odd
    draw count: the split drops the middle draw); every R-hat, ESS and MCSE method once, the ESS prob forms once and
    the summary of both."""
    b = ml.bayes
    drift = (np.float32(0.02) * np.arange(50, dtype=np.float32))[None, :, None]
    a = np.ascontiguousarray(_hw((4, 50, 3), "bayes-diagnostics:a", -1.0, 1.0) + drift)
    c = np.ascontiguousarray(_hw((3, 21), "bayes-diagnostics:c", 0.0, 4.0).astype(np.float64))
    parts = {}
    for method in ("rank", "split", "folded", "z_scale", "identity"):  # glue: each R-hat method once
        parts["rhat-" + method] = _functions_d(b.rhat(a, method=method), b.rhat(c, method=method))
    for method in ("bulk", "tail", "quantile", "mean", "sd", "median", "mad", "z_scale", "folded",
                   "identity"):  # glue: each ESS method once (prob at its default where one is read)
        parts["ess-" + method] = _functions_d(b.ess(a, method=method), b.ess(c, method=method, relative=True))
    # glue: the ESS prob forms once each (lane numfix, 2026-12-05): tail's one p and pair, quantile's p, local's pair
    parts["ess-prob"] = _functions_d(b.ess(a, method="tail", prob=0.05), b.ess(c, method="tail", prob=(0.1, 0.8)),
                                     b.ess(a, method="quantile", prob=0.3),
                                     b.ess(c, method="local", prob=(0.25, 0.75), relative=True))
    for method in ("mean", "sd"):  # glue: each MCSE method once
        parts["mcse-" + method] = _functions_d(b.mcse(a, method=method), b.mcse(c, method=method))
    parts["summary"] = _functions_d(b.summary({"a": a, "c": c}))
    return _fit(parts)


_batch_decl(_bayes_BATCH_NA, "bayes-nuts", "bayes-hmc-rwm", "bayes-diagnostics")
