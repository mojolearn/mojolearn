# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nmtran-1's IDENTITY LANE (2026-11-29): the NM-TRAN control-stream reader of the nlme family
# (mojolearn.pharmacometrics.read_nmtran, NonlinearMixedEffects.from_nmtran / to_nmtran; nlme/nmtran.mojo through
# bindings/nlme_nmtran_door.mojo), loaded by tools/identity_break.py `_load_lane_fragments`.
#
# LIGHT (AGENTS.md "Verification has light fixtures"): one control stream (one compartment IV, a power covariate and
# an IF switch on CL, combined error, FOCEI with MAXEVAL=2, the covariance step), read once, built once, observations
# simulated by the estimator itself (Mojo, a fixed seed) for six subjects, one two-iteration fit. Digested: the spec's
# initial estimates and covariate effects, the NONMEM-order estimates and standard errors, the OFV and the
# written-back control stream. The fault arm coverage-nlme-nmtran_theta_index swaps THETA(1) and THETA(2) in the
# reader: CL and V start from each other's values, so every part moves.

_NMTRAN_LANE_STREAM = """$PROBLEM nlme-nmtran identity lane
$INPUT ID TIME AMT EVID DV WT SEX
$DATA lane.csv IGNORE=@
$SUBROUTINES ADVAN1 TRANS2
$PK
  TVCL = THETA(1)*(WT/70)**THETA(3)
  IF (SEX.EQ.1) TVCL = TVCL*THETA(4)
  CL = TVCL*EXP(ETA(1))
  V = THETA(2)*EXP(ETA(2))
  S1 = V
$ERROR
  IPRED = F
  Y = IPRED + IPRED*EPS(1) + EPS(2)
$THETA (0, 2) ; CL
 (0, 20)      ; V
 0.75         ; WT on CL
 (0, 1.2)     ; SEX on CL
$OMEGA 0.09 0.04
$SIGMA 0.01 0.01
$ESTIMATION METHOD=1 INTERACTION MAXEVAL=2
$COVARIANCE
$TABLE ID TIME IPRED CWRES ETA1 NOPRINT FILE=sdtab
"""

_NMTRAN_LANE_TIMES = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0)


def _nmtran_lane_design(n_sub):
    """Per subject one dose of 100 at time 0 then the observation times; WT and the SEX indicator as COV."""
    # cpu-route: verification record designs built before the run
    per = 1 + len(_NMTRAN_LANE_TIMES)
    ids = np.repeat(np.arange(1, n_sub + 1), per).astype(np.float32)
    t = np.tile(np.array((0.0,) + _NMTRAN_LANE_TIMES, np.float32), n_sub)
    dose = np.tile(np.array([1.0] + [0.0] * len(_NMTRAN_LANE_TIMES), np.float32), n_sub)
    wt = np.repeat(50.0 + 5.0 * (np.arange(n_sub) % 7), per).astype(np.float32)
    sex = np.repeat((np.arange(n_sub) % 2).astype(np.float32), per)
    # COV in the order of spec["cov_columns"]: WT, then the indicator SEX.EQ.1
    cov = np.stack([wt, (sex == 1.0).astype(np.float32)], axis=1)
    return dict(ID=ids, TIME=t, AMT=(100.0 * dose).astype(np.float32), EVID=dose, COV=cov)


@lane("nlme-nmtran")
def _(ml, X, yc, yr, Xh=None):
    """An NM-TRAN control stream read by read_nmtran, built by NonlinearMixedEffects.from_nmtran and fitted for two
    iterations on observations the estimator simulates from a fixed seed; the spec, the NONMEM-order estimates,
    their standard errors, the OFV and the to_nmtran text digested."""
    from mojolearn.pharmacometrics import read_nmtran
    parts = {}
    d = lambda a: _h(np.asarray(a))
    spec = read_nmtran(_NMTRAN_LANE_STREAM)
    est = spec["estimator"]
    parts["nmtran_spec_theta"] = d(np.asarray(est["theta"], np.float64))
    parts["nmtran_spec_cov"] = d(np.asarray([c[4] for c in est["covariates"]], np.float64))
    m = ml.NonlinearMixedEffects.from_nmtran(_NMTRAN_LANE_STREAM)
    design = _nmtran_lane_design(6)
    ids, t = design["ID"], design["TIME"]
    rest = {k: v for k, v in design.items() if k not in ("ID", "TIME")}
    dv = m.simulate(ids, t, seed=301, **rest)
    m.fit(ids, t, dv, **rest)
    parts["nmtran_sim"] = d(dv)
    parts["nmtran_nm_theta"] = d(m.nm_theta_)
    parts["nmtran_nm_omega"] = d(m.nm_omega_)
    parts["nmtran_nm_sigma"] = d(m.nm_sigma_)
    parts["nmtran_nm_theta_se"] = d(m.nm_theta_se_)
    parts["nmtran_ofv"] = d(np.array([m.ofv_], np.float64))
    parts["nmtran_ipred"] = d(m.ipred_)
    parts["nmtran_written"] = d(np.frombuffer(m.to_nmtran().encode(), np.uint8))
    return _fit(parts)


_batch_decl("n/a:population-fit (one control stream read, built and fitted for two iterations; its predictions and "
            "the written-back control stream are train parts, digested whole)", "nlme-nmtran")
