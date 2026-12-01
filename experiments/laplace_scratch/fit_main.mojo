# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fit quality of the Laplace objective by directional passes against the present method (lane laplace-scratch-1,
experimental; host column, no device): the verify lane's three Laplace cases (tools/identity_lanes/nlme.py
nlme_laplace_, nlme_three_oral_, nlme_combined1_) and the reproduction case of
~/mojolearn-evidence/apple-verify-34443620be/repro_nlme.py (CASEIDX=4, two outer iterations; CPU reference OFV
-24.81540820002556), each fitted twice from the same simulated observations: by the present host backend and by
`LapHost`. Prints both OFVs, iteration counts and estimates.

Serial by design (one process, one core: the laptop's limit for this lane)."""
from checks.native_tests.nlme_cases import Population, simulate_into, f64s
from nlme.layout import (
    MK, MK3, MKX, METHOD_LAPLACE, ERROR_PROPORTIONAL, ERROR_COMBINED, ERROR_COMBINED1, MODEL_ONE_CMT,
    MODEL_THREE_CMT_ORAL, COV_POWER, COVMAT_R,
)
from nlme.settings import NlmeSettings, nlme_request
from nlme.host_backend import NlmeHost
from nlme.fit import nlme_fit_on
from experiments.laplace_scratch.hostcol import LapHost


def _design(n_sub: Int, cmt: Float32) -> Population:
    """tools/identity_lanes/nlme.py `_nlme_design`: per subject one dose of 100 at time 0, then eight observation
    times; covariate column 0 a weight."""
    var pop = Population(0, Float32(100.0), Float32(0.0), cmt)
    var times: List[Float32] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 13.0, 16.0]
    pop.n_sub = n_sub
    for s in range(n_sub):
        var wt = Float32(50.0) + Float32(5.0) * Float32(s % 7)
        for j in range(9):
            pop.id.append(Float32(s + 1))
            pop.time.append(Float32(0.0) if j == 0 else times[j - 1])
            pop.dv.append(Float32(0.0))
            pop.amt.append(Float32(100.0) if j == 0 else Float32(0.0))
            pop.evid.append(Float32(1.0) if j == 0 else Float32(0.0))
            pop.rate.append(Float32(0.0))
            pop.cmt.append(cmt if j == 0 else Float32(0.0))
            pop.cov.append(wt)
    return pop^


def fit_case[K: Int](what: String, st: NlmeSettings, model: Int, cmt: Float32, seed: UInt64) raises:
    var req = nlme_request(st)
    var pop = _design(6, cmt)
    var sim = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, seed)
    var old = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p)
    var a = nlme_fit_on(old, req, 6)
    var new = LapHost[K](NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p))
    var b = nlme_fit_on(new, req, 6)
    print("FIT", what, "OFV present", a.ofv, "new", b.ofv, "| iterations", a.n_iter, b.n_iter, "| evaluations",
          a.n_eval, b.n_eval, "| status", a.status, b.status)
    for i in range(len(a.rep)):
        print("  estimate", i, "present", a.rep[i], "new", b.rep[i], "| se", a.se[i], b.se[i])


def main() raises:
    # the reproduction case: proportional error, no covariate effect, two outer iterations
    var r = NlmeSettings(MODEL_ONE_CMT, METHOD_LAPLACE, ERROR_PROPORTIONAL)
    r.theta = f64s(2.0, 20.0)
    r.eta_of[0] = 0
    r.eta_of[1] = 1
    r.q = 2
    r.omega = f64s(0.09, 0.04)
    r.sigma = f64s(0.01)
    r.max_iter = 2
    r.covariance = False
    fit_case[MK]("repro-caseidx4 (reference -24.81540820002556)", r, MODEL_ONE_CMT, Float32(0.0), UInt64(101))
    # nlme_laplace_: combined error, a power covariate on CL, the covariance step as MATRIX=R
    var l1 = NlmeSettings(MODEL_ONE_CMT, METHOD_LAPLACE, ERROR_COMBINED)
    l1.theta = f64s(2.0, 20.0)
    l1.eta_of[0] = 0
    l1.eta_of[1] = 1
    l1.q = 2
    l1.omega = f64s(0.09, 0.04)
    l1.sigma = f64s(0.01, 0.01)
    l1.c = 1
    l1.cov_param[0] = 0
    l1.cov_col[0] = 0
    l1.cov_kind[0] = COV_POWER
    l1.cov_ref[0] = 70.0
    l1.cov_init[0] = 0.75
    l1.matrix = COVMAT_R
    fit_case[MK]("nlme_laplace_", l1, MODEL_ONE_CMT, Float32(0.0), UInt64(113))
    # nlme_three_oral_: three compartments oral, etas on KA and CL, no covariance step
    var l2 = NlmeSettings(MODEL_THREE_CMT_ORAL, METHOD_LAPLACE, ERROR_PROPORTIONAL)
    l2.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0)
    l2.eta_of[0] = 0
    l2.eta_of[1] = 1
    l2.q = 2
    l2.omega = f64s(0.05, 0.09)
    l2.sigma = f64s(0.01)
    l2.covariance = False
    fit_case[MK3]("nlme_three_oral_", l2, MODEL_THREE_CMT_ORAL, Float32(1.0), UInt64(131))
    # nlme_combined1_: the combined error whose sds add (the extended width), no covariance step
    var l3 = NlmeSettings(MODEL_ONE_CMT, METHOD_LAPLACE, ERROR_COMBINED1)
    l3.theta = f64s(2.0, 20.0)
    l3.eta_of[0] = 0
    l3.eta_of[1] = 1
    l3.q = 2
    l3.omega = f64s(0.09, 0.04)
    l3.sigma = f64s(0.04, 0.01)
    l3.covariance = False
    fit_case[MKX]("nlme_combined1_", l3, MODEL_ONE_CMT, Float32(0.0), UInt64(157))
