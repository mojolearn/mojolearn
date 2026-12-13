# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Standalone driver of FO / FOCE / FOCEI (and one Laplace case) through the PRODUCT backends (lane nlme-passes-1;
the directional passes, nlme/passes.mojo; at a2ac2eb1da the same driver also built the second-order jets: the
numbers of both are in ~/mojolearn-evidence/nlme-passes-1/run-j1.log and run-d1.log). It runs
the cases of the verify lane `nlme` (the old tools/identity_lanes/nlme.py, deleted; at 838ad63a2e: same models, methods, error models, designs of six
subjects) and prints, per case:

  HOST    the OFV and the gradient at the initial parameters, the largest deviation of the gradient from central
          differences of the OFV, the fit (lane settings: two outer iterations) and a full fit (200 iterations)
  DEVICE  the first evaluation (the kernels' first launch), the steady time of an evaluation with the gradient, the
          fit; and the words that differ between device and host (evaluation, OFV, estimates, etas, diagnostics)

-D PASSES_NO_DEVICE builds the host half alone. One process; the host half runs across the host's cores."""
from std.memory import bitcast
from std.sys.compile import is_defined
from std.time import perf_counter_ns
from checks.native_tests.nlme_cases import Population, simulate_into, f64s
from nlme.layout import (
    MK, MK3, MKX, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE, ERROR_ADDITIVE, ERROR_PROPORTIONAL,
    ERROR_COMBINED, ERROR_COMBINED1, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL,
    MODEL_THREE_CMT, MODEL_TWO_CMT_RATE, MODEL_ONE_CMT_ORAL_KCL, COV_POWER, COV_EXPONENTIAL, NLME_OBJ_PLAIN,
)
from nlme.settings import NlmeSettings, nlme_request, NlmeRequest
from nlme.host_backend import NlmeHost
from nlme.device_backend import NlmeDevice
from nlme.driver import _phi32, NlmeBackend, nlme_sum_ofv
from nlme.fit import nlme_fit_on

comptime DEVICE = not is_defined["PASSES_NO_DEVICE"]()
comptime STEADY = 20


def _design(n_sub: Int, cmt: Float32) -> Population:
    """The old tools/identity_lanes/nlme.py `_nlme_design` (deleted; at 838ad63a2e): per subject one dose of 100 at time 0, then eight observation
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


def _fd[B: NlmeBackend](mut be: B, req: NlmeRequest, base: List[Float32]) raises -> Float64:
    """Largest |central difference - gradient| / max(1, |gradient|) over the outer parameters (step 1e-2)."""
    var worst = Float64(0.0)
    var step = Float64(1e-2)
    for i in range(req.sh.p):
        var up = req.phi.copy()
        var dn = req.phi.copy()
        up[i] = up[i] + step
        dn[i] = dn[i] - step
        var fu = nlme_sum_ofv(be.evaluate(_phi32(up), False))
        var fd = nlme_sum_ofv(be.evaluate(_phi32(dn), False))
        var g = Float64(base[1 + i])
        var dev = abs((fu - fd) / (Float64(2.0) * step) - g) / max(Float64(1.0), abs(g))
        if dev > worst or dev != dev:
            worst = dev
    return worst


def run_case[K: Int](what: String, st0: NlmeSettings, model: Int, cmt: Float32, seed: UInt64, n_sub: Int) raises:
    var st = st0.copy()
    var req = nlme_request(st)
    var pop = _design(n_sub, cmt)
    var sim = NlmeHost[K, NLME_OBJ_PLAIN](req.spec.copy(), req.fs.copy(), pop.records(model, False), req.sh.q,
                                           req.sh.p)
    simulate_into(sim, pop, req, seed)
    var dsum = Float64(0.0)
    for i in range(pop.n()):
        dsum += Float64(pop.dv[i])
    var phi = _phi32(req.phi)
    var host = NlmeHost[K, NLME_OBJ_PLAIN](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q,
                                            req.sh.p)
    var eh = host.evaluate(phi.copy(), True)
    var t0 = perf_counter_ns()
    for _ in range(STEADY):
        _ = host.evaluate(phi.copy(), True)
    var s_eh = _secs(t0) / Float64(STEADY)
    print("HOST", what, "dvsum", dsum, "OFV0", nlme_sum_ofv(eh), "grad-eval secs", s_eh)
    for i in range(req.sh.p):
        print("  GRAD", what, i, eh[1 + i], bitcast[DType.uint32](eh[1 + i]))
    print("FD", what, "largest deviation from differences", _fd(host, req, eh))
    var fh = nlme_fit_on(host, req, n_sub)
    print("FIT", what, "OFV", fh.ofv, "iterations", fh.n_iter, "evaluations", fh.n_eval, "status", fh.status)
    for i in range(len(fh.rep)):
        print("  EST", what, i, fh.rep[i], "se", fh.se[i])
    var dgs = Float64(0.0)
    for i in range(len(fh.dg)):
        if fh.dg[i] == fh.dg[i]:
            dgs += Float64(fh.dg[i])
    print("  DIAG", what, "sum of finite diagnostics", dgs, "eta shrinkage", fh.eta_shrinkage[0], "ebv",
          fh.ebv_shrinkage[0])
    # the full fit (quality): 200 iterations, no covariance step
    var st2 = st0.copy()
    st2.max_iter = 200
    st2.covariance = False
    var req2 = nlme_request(st2)
    var host2 = NlmeHost[K, NLME_OBJ_PLAIN](req2.spec.copy(), req2.fs.copy(), pop.records(model, True), req2.sh.q,
                                             req2.sh.p)
    t0 = perf_counter_ns()
    var f2 = nlme_fit_on(host2, req2, n_sub)
    print("FULLFIT", what, "OFV", f2.ofv, "iterations", f2.n_iter, "evaluations", f2.n_eval, "status", f2.status,
          "secs", _secs(t0))
    for i in range(len(f2.rep)):
        print("  FULLEST", what, i, f2.rep[i])
    comptime if DEVICE:
        var dev = NlmeDevice[K, NLME_OBJ_PLAIN](req.spec.copy(), req.fs.copy(), pop.records(model, True),
                                                  req.sh.q, req.sh.p)
        t0 = perf_counter_ns()
        var ed = dev.evaluate(phi.copy(), True)
        var s_ed = _secs(t0)
        t0 = perf_counter_ns()
        for _ in range(STEADY):
            _ = dev.evaluate(phi.copy(), True)
        var s_ed2 = _secs(t0) / Float64(STEADY)
        t0 = perf_counter_ns()
        for _ in range(STEADY):
            _ = dev.evaluate(phi.copy(), False)
        var s_ed3 = _secs(t0) / Float64(STEADY)
        t0 = perf_counter_ns()
        var fd = nlme_fit_on(dev, req, n_sub)
        var s_fd = _secs(t0)
        print("DEVICE", what, "first evaluate secs", s_ed, "steady grad-eval secs", s_ed2, "steady value-eval secs",
              s_ed3, "| fit OFV", fd.ofv, "iterations", fd.n_iter, "secs", s_fd)
        print("BITS", what, "evaluate words differing", _diff32(eh, ed), "of", len(eh),
              "| fit: ofv", 0 if bitcast[DType.uint64](fh.ofv) == bitcast[DType.uint64](fd.ofv) else 1,
              "estimates", _diff64(fh.rep, fd.rep), "of", len(fh.rep), "etas", _diff32(fh.eta, fd.eta), "of",
              len(fh.eta), "diagnostics", _diff32(fh.dg, fd.dg), "of", len(fh.dg), "se", _diff64(fh.se, fd.se))
        _ = dev^


def _base(model: Int, method: Int, error: Int) -> NlmeSettings:
    var st = NlmeSettings(model, method, error)
    st.max_iter = 2
    return st^


def main() raises:
    comptime NS = 6
    comptime if not is_defined["PASSES_SKIP_A"]():
        # nlme_focei_: one compartment, proportional, a power covariate on CL
        var a = _base(MODEL_ONE_CMT, METHOD_FOCEI, ERROR_PROPORTIONAL)
        a.theta = f64s(2.0, 20.0)
        a.eta_of[0] = 0
        a.eta_of[1] = 1
        a.q = 2
        a.omega = f64s(0.09, 0.04)
        a.sigma = f64s(0.01)
        a.c = 1
        a.cov_param[0] = 0
        a.cov_col[0] = 0
        a.cov_kind[0] = COV_POWER
        a.cov_ref[0] = 70.0
        a.cov_init[0] = 0.75
        run_case[MK]("focei-1cmt", a, MODEL_ONE_CMT, Float32(0.0), UInt64(101), NS)
        # nlme_foce_: one compartment oral, combined, etas on CL and V, an exponential covariate on V
        var b = _base(MODEL_ONE_CMT_ORAL, METHOD_FOCE, ERROR_COMBINED)
        b.theta = f64s(1.2, 2.0, 20.0)
        b.eta_of[1] = 0
        b.eta_of[2] = 1
        b.q = 2
        b.omega = f64s(0.1, 0.05)
        b.sigma = f64s(0.01, 0.01)
        b.c = 1
        b.cov_param[0] = 2
        b.cov_col[0] = 0
        b.cov_kind[0] = COV_EXPONENTIAL
        b.cov_ref[0] = 60.0
        b.cov_init[0] = 0.01
        run_case[MK]("foce-1cmt-oral", b, MODEL_ONE_CMT_ORAL, Float32(1.0), UInt64(103), NS)
        # nlme_fo_: two compartments, a full OMEGA block, additive
        var c = _base(MODEL_TWO_CMT, METHOD_FO, ERROR_ADDITIVE)
        c.theta = f64s(2.0, 10.0, 3.0, 30.0)
        c.eta_of[0] = 0
        c.eta_of[1] = 1
        c.q = 2
        c.omega_full = True
        c.omega = f64s(0.09, 0.02, 0.02, 0.04)
        c.sigma = f64s(0.05)
        run_case[MK]("fo-2cmt", c, MODEL_TWO_CMT, Float32(0.0), UInt64(107), NS)
        # nlme_two_oral_: two compartments oral, five etas
        var d = _base(MODEL_TWO_CMT_ORAL, METHOD_FOCEI, ERROR_PROPORTIONAL)
        d.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0)
        for k in range(5):
            d.eta_of[k] = k
        d.q = 5
        d.omega = f64s(0.05, 0.09, 0.04, 0.05, 0.05)
        d.sigma = f64s(0.01)
        run_case[MK]("focei-2cmt-oral", d, MODEL_TWO_CMT_ORAL, Float32(1.0), UInt64(109), NS)
    comptime if not is_defined["PASSES_SKIP_B"]():
        # nlme_three_: three compartments
        var e = _base(MODEL_THREE_CMT, METHOD_FOCEI, ERROR_PROPORTIONAL)
        e.theta = f64s(2.0, 10.0, 3.0, 30.0, 0.5, 50.0)
        e.eta_of[0] = 0
        e.eta_of[1] = 1
        e.q = 2
        e.omega = f64s(0.09, 0.04)
        e.sigma = f64s(0.01)
        run_case[MK3]("focei-3cmt", e, MODEL_THREE_CMT, Float32(0.0), UInt64(127), NS)
        # nlme_rate_: two compartments by rate constants, FOCE
        var f = _base(MODEL_TWO_CMT_RATE, METHOD_FOCE, ERROR_PROPORTIONAL)
        f.theta = f64s(0.2, 10.0, 0.3, 0.1)
        f.eta_of[0] = 0
        f.eta_of[1] = 1
        f.q = 2
        f.omega = f64s(0.09, 0.04)
        f.sigma = f64s(0.01)
        run_case[MK]("foce-2cmt-rate", f, MODEL_TWO_CMT_RATE, Float32(0.0), UInt64(139), NS)
        # nlme_kcl_: one compartment oral by K and CL, FO, three etas
        var g = _base(MODEL_ONE_CMT_ORAL_KCL, METHOD_FO, ERROR_ADDITIVE)
        g.theta = f64s(1.2, 0.1, 2.0)
        for k in range(3):
            g.eta_of[k] = k
        g.q = 3
        g.omega = f64s(0.1, 0.05, 0.09)
        g.sigma = f64s(0.05)
        run_case[MK]("fo-1cmt-oral-kcl", g, MODEL_ONE_CMT_ORAL_KCL, Float32(1.0), UInt64(149), NS)
    comptime if not is_defined["PASSES_SKIP_X"]():
        # nlme_dose_: one compartment oral with ALAG1 and F1 (the extended width)
        var h = _base(MODEL_ONE_CMT_ORAL, METHOD_FOCEI, ERROR_PROPORTIONAL)
        h.theta = f64s(1.2, 2.0, 20.0, 0.3, 0.8)
        h.eta_of[1] = 0
        h.eta_of[3] = 1
        h.q = 2
        h.omega = f64s(0.09, 0.04)
        h.sigma = f64s(0.01)
        h.dose_alag = True
        h.dose_f = True
        h.theta_fixed[4] = True
        run_case[MKX]("focei-alag-f1", h, MODEL_ONE_CMT_ORAL, Float32(1.0), UInt64(151), NS)
        # the combined error whose sds add, FOCEI (the extended width)
        var i = _base(MODEL_ONE_CMT, METHOD_FOCEI, ERROR_COMBINED1)
        i.theta = f64s(2.0, 20.0)
        i.eta_of[0] = 0
        i.eta_of[1] = 1
        i.q = 2
        i.omega = f64s(0.09, 0.04)
        i.sigma = f64s(0.04, 0.01)
        run_case[MKX]("focei-combined1", i, MODEL_ONE_CMT, Float32(0.0), UInt64(157), NS)
    comptime if not is_defined["PASSES_NO_LAPLACE"]():
        # the Laplace passes through the arm's shared search (must equal the default build's words)
        var r = _base(MODEL_ONE_CMT, METHOD_LAPLACE, ERROR_PROPORTIONAL)
        r.theta = f64s(2.0, 20.0)
        r.eta_of[0] = 0
        r.eta_of[1] = 1
        r.q = 2
        r.omega = f64s(0.09, 0.04)
        r.sigma = f64s(0.01)
        r.covariance = False
        run_case[MK]("laplace-1cmt", r, MODEL_ONE_CMT, Float32(0.0), UInt64(101), NS)
