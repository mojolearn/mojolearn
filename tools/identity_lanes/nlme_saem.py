# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE saem-1's IDENTITY LANE (2026-11-29): NonlinearMixedEffects(method='saem') (bindings/mojolearn/_pmx_estimator.py over
# nlme/saem*.mojo and bindings/nlme_saem_unpack.mojo), loaded by tools/identity_break.py `_load_lane_fragments`.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): three short SAEM fits of six subjects each (2 burn-in, 8
# exploratory, 4 smoothing iterations, 5 post-estimation steps, 100 importance samples per subject):
#   nlme_saem_mu_   one compartment, IV bolus, exponential etas on CL and V, a power covariate on CL, proportional
#                   error: every parameter has a closed-form M-step; the SA and linearised covariances
#   nlme_saem_num_  V without a random effect and a combined error (the numerical M-step), two chains
#   nlme_saem_cpu_  (lane pmx-gaps-1) a closed-form fit with device='cpu': the host column inside the GPU binding
# Digested: the estimates, both OFVs and log-likelihoods, the conditional modes, means and variances, the
# iteration history (it moves with any change of the step-size phases or of a chain's draws), the standard
# errors and the residuals. The observations are simulated by the estimator itself (Mojo, fixed seeds).

_NLME_SAEM_TIMES = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0)


def _nlme_saem_design(n_sub):
    """Per subject one dose of 100 at time 0 then the observation times; covariate column 0 is a weight."""
    # cpu-route: verification record designs built before the run
    per = 1 + len(_NLME_SAEM_TIMES)
    ids = np.repeat(np.arange(1, n_sub + 1), per).astype(np.float32)
    t = np.tile(np.array((0.0,) + _NLME_SAEM_TIMES, np.float32), n_sub)
    dose = np.tile(np.array([1.0] + [0.0] * len(_NLME_SAEM_TIMES), np.float32), n_sub)
    wt = np.repeat(50.0 + 5.0 * (np.arange(n_sub) % 7), per).astype(np.float32)
    return dict(ID=ids, TIME=t, AMT=(100.0 * dose).astype(np.float32), EVID=dose, COV=wt.reshape(-1, 1))


def _nlme_saem_case(ml, prefix, parts, seed, **kw):
    # lane fixtures-light-1, 2026-11-29: 8 exploratory (4 annealed) and 4 smoothing iterations (were 20, 10, 10)
    # and 100 importance samples (were 200): both step phases, the annealing and the phase switch are reached;
    # the step_phase arm moves smoothing iterations 2 onward, the chain-seed arms every iteration
    # lane fixtures-light-2, 2026-11-29: optimization_iter 2 (was 5): the numerical M-step of nlme_saem_num_ (one
    # BFGS run each of its 12 post-burn iterations) still takes the first update and a second step; the closed-form
    # fit never reads it; gamma, the phases and the draws are untouched
    light = dict(method="saem", n_burn=2, n_exploratory=8, n_smoothing=4, n_annealing=4, n_fim_iter=5,
                 n_is_samples=100, optimization_iter=2)
    light.update(kw)
    m = ml.NonlinearMixedEffects(**light)
    design = _nlme_saem_design(6)
    ids, t = design["ID"], design["TIME"]
    rest = {k: v for k, v in design.items() if k not in ("ID", "TIME")}
    dv = m.simulate(ids, t, seed=seed, **rest)
    m.fit(ids, t, dv, **rest)
    d = lambda a: _h(np.asarray(a))
    parts[prefix + "theta"] = d(m.theta_)
    parts[prefix + "cov_theta"] = d(m.covariate_theta_)
    parts[prefix + "omega"] = d(m.omega_)
    parts[prefix + "sigma"] = d(m.sigma_)
    parts[prefix + "ofv"] = d(np.array([m.ofv_, m.ofv_lin_, m.loglik_is_, m.loglik_lin_], np.float64))
    parts[prefix + "eta"] = d(m.eta_)
    parts[prefix + "cond_mean"] = d(m.cond_mean_eta_)
    parts[prefix + "cond_var"] = d(m.cond_var_eta_)
    parts[prefix + "history"] = d(m.history_)
    parts[prefix + "ipred"] = d(m.ipred_)
    parts[prefix + "cwres"] = d(m.cwres_)
    parts[prefix + "se"] = d(np.concatenate([np.asarray(m.theta_se_), np.asarray(m.sigma_se_), np.asarray(m.se_lin_)]))


@lane("nlme-saem")
def _(ml, X, yc, yr, Xh=None):
    """Three short SAEM fits of NonlinearMixedEffects (closed-form M-step with the SA and linearised covariances;
    numerical M-step with two chains; the closed-form fit again with device='cpu'), observations simulated by the estimator from fixed seeds; estimates, OFVs,
    log-likelihoods, conditional modes / means / variances, the iteration history and standard errors digested."""
    parts = {}
    _nlme_saem_case(ml, "nlme_saem_mu_", parts, 201, model="one_compartment", theta=[2.0, 20.0],
                    omega=[0.09, 0.04], sigma=[0.01], error="proportional",
                    covariates=[("CL", 0, "power", 70.0, 0.75)])
    _nlme_saem_case(ml, "nlme_saem_num_", parts, 203, model="one_compartment", theta=[2.0, 20.0], omega=[0.09],
                    eta=["CL"], sigma=[0.01, 0.01], error="combined", n_chains=2)
    # lane pmx-gaps-1: the host column of the GPU binding (device='cpu'; the CPU binding runs the same column),
    # so a fault in the host SAEM passes moves this case on the GPU column too (coverage-nlme-saem_host_chain_seed_cpu_route)
    _nlme_saem_case(ml, "nlme_saem_cpu_", parts, 205, model="one_compartment", theta=[2.0, 20.0],
                    omega=[0.09, 0.04], sigma=[0.01], error="proportional", device="cpu")
    return _fit(parts)


_batch_decl("n/a:population-fit (three short SAEM fits; their predictions, residuals and history are train parts, "
            "digested whole)", "nlme-saem")
