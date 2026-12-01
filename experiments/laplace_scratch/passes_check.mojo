# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Standalone driver of the Laplace arm -D MOJOLEARN_NLME_FAST_LAPLACE_PASSES (lane laplace-scratch-1; nlme/laplace_hd.mojo)
through the PRODUCT backends: for the reproduction case of ~/mojolearn-evidence/apple-verify-34443620be/
repro_nlme.py (CASEIDX=4; CPU reference OFV of the third-order jet method -24.81540820002556) and the verify lane's
three Laplace cases (tools/identity_lanes/nlme.py nlme_laplace_, nlme_three_oral_, nlme_combined1_) it

  - evaluates the objective and gradient once on the device (timed: the first launch of the five kernels) and on the
    host, and counts the words that differ;
  - fits on the device (timed) and on the host and compares the OFV, the reported estimates and the etas bit for bit.

Build it WITH the define to measure the arm and WITHOUT it to print the present method's numbers for the same cases
(the device half is skipped without the define unless LAPLACE_DEVICE_OLD is defined: the present Laplace kernels
take minutes to start on the Apple GPU).

One process; the host half runs across the host's cores (`host_parallelize` inside the backend)."""
from std.memory import bitcast
from std.sys.compile import is_defined
from std.time import perf_counter_ns
from checks.native_tests.nlme_cases import Population, simulate_into, f64s
from nlme.layout import (
    MK, MK3, MKX, METHOD_LAPLACE, ERROR_PROPORTIONAL, ERROR_COMBINED, ERROR_COMBINED1, MODEL_ONE_CMT,
    MODEL_THREE_CMT_ORAL, COV_POWER, COVMAT_R, NLME_OBJ_LAPLACE, NLME_LAPLACE_PASSES,
)
from nlme.settings import NlmeSettings, nlme_request
from nlme.host_backend import NlmeHost
from nlme.device_backend import NlmeDevice
from nlme.driver import _phi32
from nlme.fit import nlme_fit_on

comptime DEVICE = NLME_LAPLACE_PASSES or is_defined["LAPLACE_DEVICE_OLD"]()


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


def _secs(t0: Int) -> Float64:
    return Float64(perf_counter_ns() - t0) * 1e-9


def _diff32(a: List[Float32], b: List[Float32]) -> Int:
    var bad = 0
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            bad += 1
    return bad


def _diff64(a: List[Float64], b: List[Float64]) -> Int:
    var bad = 0
    for i in range(len(a)):
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            bad += 1
    return bad


def run_case[K: Int](what: String, st: NlmeSettings, model: Int, cmt: Float32, seed: UInt64) raises:
    var req = nlme_request(st)
    var pop = _design(6, cmt)
    var sim = NlmeHost[K, NLME_OBJ_LAPLACE](req.spec.copy(), req.fs.copy(), pop.records(model, False), req.sh.q,
                                           req.sh.p)
    simulate_into(sim, pop, req, seed)
    var phi = _phi32(req.phi)
    var host = NlmeHost[K, NLME_OBJ_LAPLACE](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q,
                                            req.sh.p)
    var t0 = perf_counter_ns()
    var eh = host.evaluate(phi.copy(), True)
    var s_eh = _secs(t0)
    t0 = perf_counter_ns()
    var fh = nlme_fit_on(host, req, 6)
    var s_fh = _secs(t0)
    print("HOST", what, "evaluate OFV", Float64(eh[0]) + Float64(eh[31]), "secs", s_eh, "| fit OFV", fh.ofv,
          "iterations", fh.n_iter, "evaluations", fh.n_eval, "status", fh.status, "secs", s_fh)
    for i in range(len(fh.rep)):
        print("  estimate", i, fh.rep[i], "se", fh.se[i])
    comptime if DEVICE:
        var dev = NlmeDevice[K, NLME_OBJ_LAPLACE](req.spec.copy(), req.fs.copy(), pop.records(model, True),
                                                  req.sh.q, req.sh.p)
        t0 = perf_counter_ns()
        var ed = dev.evaluate(phi.copy(), True)
        var s_ed = _secs(t0)
        t0 = perf_counter_ns()
        var ed2 = dev.evaluate(phi.copy(), True)
        var s_ed2 = _secs(t0)
        t0 = perf_counter_ns()
        var fd = nlme_fit_on(dev, req, 6)
        var s_fd = _secs(t0)
        print("DEVICE", what, "first evaluate secs", s_ed, "second", s_ed2, "| fit OFV", fd.ofv, "iterations",
              fd.n_iter, "secs", s_fd, "| first evaluate + fit", s_ed + s_ed2 + s_fd)
        print("BITS", what, "evaluate words differing", _diff32(eh, ed) + _diff32(eh, ed2), "of", 2 * len(eh),
              "| fit: ofv", 0 if bitcast[DType.uint64](fh.ofv) == bitcast[DType.uint64](fd.ofv) else 1,
              "estimates", _diff64(fh.rep, fd.rep), "of", len(fh.rep), "etas", _diff32(fh.eta, fd.eta), "of",
              len(fh.eta), "diagnostics", _diff32(fh.dg, fd.dg), "of", len(fh.dg))
        _ = dev^


def main() raises:
    print("arm NLME_LAPLACE_PASSES:", NLME_LAPLACE_PASSES)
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
    run_case[MK]("MK repro-caseidx4", r, MODEL_ONE_CMT, Float32(0.0), UInt64(101))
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
    run_case[MK]("MK nlme_laplace_", l1, MODEL_ONE_CMT, Float32(0.0), UInt64(113))
    # nlme_three_oral_: three compartments oral, etas on KA and CL, no covariance step
    var l2 = NlmeSettings(MODEL_THREE_CMT_ORAL, METHOD_LAPLACE, ERROR_PROPORTIONAL)
    l2.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0)
    l2.eta_of[0] = 0
    l2.eta_of[1] = 1
    l2.q = 2
    l2.omega = f64s(0.05, 0.09)
    l2.sigma = f64s(0.01)
    l2.covariance = False
    run_case[MK3]("MK3 nlme_three_oral_", l2, MODEL_THREE_CMT_ORAL, Float32(1.0), UInt64(131))
    # nlme_combined1_: the combined error whose sds add (the extended width), no covariance step
    var l3 = NlmeSettings(MODEL_ONE_CMT, METHOD_LAPLACE, ERROR_COMBINED1)
    l3.theta = f64s(2.0, 20.0)
    l3.eta_of[0] = 0
    l3.eta_of[1] = 1
    l3.q = 2
    l3.omega = f64s(0.09, 0.04)
    l3.sigma = f64s(0.04, 0.01)
    l3.covariance = False
    run_case[MKX]("MKX nlme_combined1_", l3, MODEL_ONE_CMT, Float32(0.0), UInt64(157))
