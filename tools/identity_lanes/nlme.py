# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nlme-1's IDENTITY LANE (2026-11-29): NonlinearMixedEffects (python/mojolearn/_pmx_estimator.py over nlme/ and
# bindings/nlme_native_door.mojo), loaded by tools/identity_break.py `_load_lane_fragments`.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): twelve small fits (lane pmx-gaps-1 added two, lane pmx-gaps-2 five), each path once,
# six subjects each, the outer iterations capped (max_iter 2, lane fixtures-light-2; was 4) so each fit stops
# after a few steps:
#   nlme_focei_  one compartment, IV bolus with an additional dose (ADDL 1, II 12), FOCEI, proportional error, a
#                power covariate on CL, the covariance step, predict (IPRED and PRED) on the fitted records
#   nlme_foce_   one compartment oral at steady state (SS 1, II 12, CMT 1), FOCE, combined error, an exponential
#                covariate on V
#   nlme_fo_     two compartments, a zero-order infusion (RATE 50), FO with the posthoc eta search, additive
#                error, a full 2 x 2 OMEGA on CL and V1
#   nlme_oral2_  two compartments oral, FOCEI, exponential etas on all five parameters, no covariance step
#   nlme_rform_  (lane nlme-2; was nlme_laplace_ with method='laplace' until lane laplace-defer-1) one compartment,
#                IV bolus, FOCEI, combined error, a power covariate on CL, the covariance step as MATRIX=R; the S
#                form on nlme_foce_; the default sandwich on nlme_focei_ and nlme_fo_; each covariance step also
#                digests its correlation matrix and eigenvalues
#   nlme_three_  (lane pmx-gaps-1) three compartments, IV bolus, FOCEI, proportional error, a power covariate on CL,
#                the covariance step (the width-7 instantiation)
#   nlme_three_oral_ (lane pmx-gaps-1) three compartments oral, FOCE (was Laplace until lane laplace-defer-1), no
#                covariance step
#   nlme_bounds_ (lane pmx-gaps-2) one compartment, FOCEI, THETA bounds (CL above 0.5, V below 40), the weight
#                exponent fixed at 0.75 and OMEGA_V fixed, the covariance step over the free parameters
#   nlme_rate_   (lane pmx-gaps-2) two compartments in the rate-constant form (K, V1, K12, K21), FOCE
#   nlme_kcl_    (lane pmx-gaps-2) one compartment oral by (KA, K, CL), FO, no covariance step
#   nlme_dosepar_ (lane pmx-gaps-2) one compartment oral, ALAG1 and F1 estimated (an eta on ALAG1, F1 in (0, 1)),
#                FOCEI: the extended width 8
#   nlme_combined1_ (lane pmx-gaps-2) one compartment, the combined error whose sds add, FOCEI (was Laplace until
#                lane laplace-defer-1), width 8
#   nlme_laplace_refused (lane laplace-defer-1, 2026-11-30) method='laplace' is refused by name on the lane's side:
#                Laplace is deferred, built only with -D MOJOLEARN_NLME_LAPLACE
#                (docs/plans/NLME_LAPLACE_DEFERRED_2026-11-30.md); a lifted refusal reads DIVERGENT
# The observations are simulated by the estimator itself (`simulate`: Mojo, fixed seeds, from the initial
# estimates); the record designs below are plain arrays.

_NLME_TIMES = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 13.0, 16.0)


def _nlme_design(n_sub, ss=0, addl=0, rate=0.0, cmt=0.0):
    """Per subject one dose at time 0 then the observation times; covariate column 0 is a weight."""
    # cpu-route: verification record designs built before the run
    per = 1 + len(_NLME_TIMES)
    ids = np.repeat(np.arange(1, n_sub + 1), per).astype(np.float32)
    t = np.tile(np.array((0.0,) + _NLME_TIMES, np.float32), n_sub)
    dose = np.tile(np.array([1.0] + [0.0] * len(_NLME_TIMES), np.float32), n_sub)
    wt = np.repeat(50.0 + 5.0 * (np.arange(n_sub) % 7), per).astype(np.float32)
    return dict(ID=ids, TIME=t, AMT=(100.0 * dose).astype(np.float32), EVID=dose, RATE=(rate * dose).astype(np.float32),
                CMT=(cmt * dose).astype(np.float32), SS=(ss * dose).astype(np.float32),
                II=(12.0 * dose * (1.0 if (ss or addl) else 0.0)).astype(np.float32),
                ADDL=(addl * dose).astype(np.float32), COV=wt.reshape(-1, 1))


def _nlme_case(ml, prefix, parts, design, seed, predict=False, **kw):
    # lane fixtures-light-2, 2026-11-29: 2 outer iterations (were 4): iteration 1 runs the first-update scaling and
    # the BFGS update (nlme/driver.mojo), iteration 2 a step along the updated H; status 2 (max_iter reached) is a
    # result, not a refusal; the subject-sum and OFV arms move the first evaluation, modal_dosing the simulation
    m = ml.NonlinearMixedEffects(max_iter=2, **kw)
    ids, t = design["ID"], design["TIME"]
    rest = {k: v for k, v in design.items() if k not in ("ID", "TIME")}
    dv = m.simulate(ids, t, seed=seed, **rest)
    m.fit(ids, t, dv, **rest)
    d = lambda a: _h(np.asarray(a))
    parts[prefix + "sim"] = d(dv)
    parts[prefix + "theta"] = d(m.theta_)
    parts[prefix + "cov_theta"] = d(m.covariate_theta_)
    parts[prefix + "omega"] = d(m.omega_)
    parts[prefix + "sigma"] = d(m.sigma_)
    parts[prefix + "ofv"] = d(np.array([m.ofv_], np.float64))
    parts[prefix + "eta"] = d(m.eta_)
    parts[prefix + "ipred"] = d(m.ipred_)
    parts[prefix + "cwres"] = d(m.cwres_)
    parts[prefix + "shrinkage"] = d(m.eta_shrinkage_)
    # lane pmx-gaps-2: NONMEM's VR and EBV shrinkage forms
    parts[prefix + "shrinkage_forms"] = d(np.concatenate([np.asarray(m.eta_shrinkage_vr_), np.asarray(m.ebv_shrinkage_),
                                                          np.asarray(m.ebv_shrinkage_vr_),
                                                          np.array([m.eps_shrinkage_vr_], np.float64)]))
    if kw.get("covariance", True):
        parts[prefix + "se"] = d(np.concatenate([np.asarray(m.theta_se_), np.asarray(m.sigma_se_)]))
        parts[prefix + "corr"] = d(m.correlation_)
        parts[prefix + "eig"] = d(m.covariance_eigenvalues_)
    if predict:
        parts[prefix + "predict_ipred"] = d(m.predict(ids, t, **rest))
        parts[prefix + "predict_pred"] = d(m.predict(ids, t, kind="pred", **rest))


@lane("nlme")
def _(ml, X, yc, yr, Xh=None):
    """Twelve small population fits of NonlinearMixedEffects (FOCEI, FOCE, FO, FOCEI on the two-compartment oral
    model; FOCEI and FOCE on the three-compartment models; bolus with ADDL, oral steady state, infusion; the three
    covariance forms), observations simulated by the estimator from fixed seeds; estimates, OFV, EBEs, predictions,
    CWRES, shrinkage and standard errors digested; and the refusal of the deferred method='laplace'."""
    parts = {}
    _nlme_case(ml, "nlme_focei_", parts, _nlme_design(6, addl=1), 101, predict=True,
               model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01],
               error="proportional", covariates=[("CL", 0, "power", 70.0, 0.75)])
    _nlme_case(ml, "nlme_foce_", parts, _nlme_design(6, ss=1, cmt=1.0), 103,
               model="one_compartment_oral", method="foce", theta=[1.2, 2.0, 20.0], omega=[0.1, 0.05],
               eta=["CL", "V"], sigma=[0.01, 0.01], error="combined", covariates=[("V", 0, "exponential", 60.0, 0.01)],
               covariance_matrix="S")
    _nlme_case(ml, "nlme_fo_", parts, _nlme_design(6, rate=50.0), 107,
               model="two_compartment", method="fo", theta=[2.0, 10.0, 3.0, 30.0],
               omega=[[0.09, 0.02], [0.02, 0.04]], eta=["CL", "V1"], sigma=[0.05], error="additive")
    _nlme_case(ml, "nlme_oral2_", parts, _nlme_design(6), 109, covariance=False,
               model="two_compartment_oral", method="focei", theta=[1.5, 2.0, 10.0, 3.0, 30.0],
               omega=[0.05, 0.09, 0.04, 0.05, 0.05], sigma=[0.01], error="proportional")
    _nlme_case(ml, "nlme_rform_", parts, _nlme_design(6), 113,
               model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01, 0.01],
               error="combined", covariates=[("CL", 0, "power", 70.0, 0.75)], covariance_matrix="R")
    # lane pmx-gaps-1: the three-compartment models (derivative width 7): FOCEI on the IV model with the covariance
    # step, FOCE on the oral model (Laplace until lane laplace-defer-1)
    _nlme_case(ml, "nlme_three_", parts, _nlme_design(6), 127,
               model="three_compartment", method="focei", theta=[2.0, 10.0, 3.0, 30.0, 0.5, 50.0],
               omega=[0.09, 0.04], eta=["CL", "V1"], sigma=[0.01], error="proportional",
               covariates=[("CL", 0, "power", 70.0, 0.75)])
    _nlme_case(ml, "nlme_three_oral_", parts, _nlme_design(6, cmt=1.0), 131, covariance=False,
               model="three_compartment_oral", method="foce", theta=[1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0],
               omega=[0.05, 0.09], eta=["KA", "CL"], sigma=[0.01], error="proportional")
    # lane pmx-gaps-2: THETA bounds and fixed parameters (nlme/bounds.mojo): a fixed allometric exponent on CL, V
    # bounded above, OMEGA_V fixed, the covariance step over the free parameters
    _nlme_case(ml, "nlme_bounds_", parts, _nlme_design(6), 137,
               model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01],
               error="proportional", covariates=[("CL", 0, "power", 70.0, 0.75)], covariate_fixed=[True],
               theta_bounds=[(0.5, None), (None, 40.0)], omega_fixed=[False, True])
    # lane pmx-gaps-2: the rate-constant parameterisation (NONMEM TRANS1) of the two-compartment model, FOCE, and
    # K and CL (V = CL / K) of the one-compartment oral model, FO
    _nlme_case(ml, "nlme_rate_", parts, _nlme_design(6), 139, model="two_compartment", parameterization="rate",
               method="foce", theta=[0.2, 10.0, 0.3, 0.1], omega=[0.09, 0.04], eta=["K", "V1"], sigma=[0.01],
               error="proportional")
    _nlme_case(ml, "nlme_kcl_", parts, _nlme_design(6, cmt=1.0), 149, covariance=False,
               model="one_compartment_oral", parameterization="rate_clearance", method="fo", theta=[1.2, 0.1, 2.0],
               omega=[0.1, 0.05, 0.09], sigma=[0.05], error="additive")
    # lane pmx-gaps-2, the extended width (8): ALAG1 and F1 estimated (an eta on ALAG1), FOCEI; and the combined
    # error whose standard deviations add, FOCEI (Laplace until lane laplace-defer-1)
    _nlme_case(ml, "nlme_dosepar_", parts, _nlme_design(6, cmt=1.0), 151,
               model="one_compartment_oral", method="focei", theta=[1.2, 2.0, 20.0, 0.3, 0.8], omega=[0.09, 0.04],
               eta=["CL", "ALAG1"], sigma=[0.01], error="proportional", dose_parameters=["ALAG1", "F1"],
               theta_bounds=[None, None, None, None, (0.0, 1.0)])
    _nlme_case(ml, "nlme_combined1_", parts, _nlme_design(6), 157, covariance=False,
               model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.04, 0.01],
               error="combined1")
    # lane laplace-defer-1 (2026-11-30): the deferred method is refused by name (bindings/nlme_native_door.mojo), on
    # the side this lane runs; a number, so a lifted refusal reads DIVERGENT, not REFUSED
    lap = _nlme_design(2)
    lap_rest = {k: v for k, v in lap.items() if k not in ("ID", "TIME")}
    parts["nlme_laplace_refused"] = _h(np.array([_refused(
        lambda: ml.NonlinearMixedEffects(model="one_compartment", method="laplace", theta=[2.0, 20.0],
                                         omega=[0.09, 0.04], sigma=[0.01]).fit(
            lap["ID"], lap["TIME"], np.ones_like(lap["TIME"]), **lap_rest),
        "method='laplace' is not available in this release; use 'focei'")], np.int64))
    return _fit(parts)


_batch_decl("n/a:population-fit (seven small population fits; their predictions and residuals are train parts, "
            "digested whole)", "nlme")
