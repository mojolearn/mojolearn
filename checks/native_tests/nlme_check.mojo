# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The nonlinear mixed-effects family on the host column (lane nlme-1, 2026-11-29; nlme/, the same bodies the
device kernels run one thread per subject).

    the catalogue through the one dosing engine (lane pkpd-unify-1: pkpd/engine.mojo with the modal state of
        nlme/pk.mojo): the one-compartment bolus jet against its float64 closed form, first and second derivatives;
        steady state (bolus, an infusion shorter and one longer than II) against the explicit sum of 200 past
        doses; the two-compartment and oral unit responses at time 0, the oral model's central dose; the engine
        workspace size
    the records: an unsorted two-subject file is sorted by (ID, TIME) with ties in input order and grouped; a
        dose's CMT is the engine's compartment; a reset (EVID 3) clears the earlier dose; a modelled rate is
        refused by name
    the gradients: FO (additive), FOCE (combined), FOCEI (proportional) and FOCEI with a full OMEGA block, the
        exact dOFV/dphi against central differences of the OFV (the test's oracle; no runtime path differences)
    the theory: FOCE and FOCEI are the same objective under additive error; FO tends to FOCE as OMEGA vanishes
    recovery: 40 subjects simulated by the family from a fixed seed at known THETA, OMEGA, SIGMA; FOCEI from a
        perturbed start recovers them within the stated tolerances, with finite standard errors; FOCE and FO
        descend from the same start; the CWRES at the FOCEI estimate have mean near 0 and variance near 1
    lane nlme-2: the third-order jet against its closed form and against differences of the exact Hessian;
        the Laplace gradients (proportional, combined with a full OMEGA) against differences of its OFV; Laplace
        is at least as close as FOCEI to the exact marginal likelihood (quadrature over one eta); the
        indefinite-eta-Hessian rule (pivoted LU, singular refused); the three covariance forms agree at a
        well-specified estimate, with a unit-diagonal correlation whose eigenvalues sum to its size; the
        Jacobi eigenvalues of a known matrix; Laplace recovers the known parameters
"""
from std.math import exp, sqrt, log
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, gradient_case, f64s
from nlme.layout import (
    MQ, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE,
    ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED, DG_STRIDE, DG_CWRES, RI_STRIDE, T3, h3ix, hix,
    COVMAT_SANDWICH, COVMAT_R, COVMAT_S, WS_STRIDE, model_is_oral, RF_STRIDE, RF_TIME, RF_AMT, RF_RATE, RF_II,
    RI_EVID, RI_CMT, RI_SS, EVID_DOSE, EVID_OBS,
)
from nlme.jet import Jet, JetN
from nlme.pk import pk_modes, SubjectDose, NLME_DOSE_N, NLME_ENGINE_WORDS
from pkpd.codes import PK_METHOD_MODAL, PK_ROUTE_IV
from pkpd.engine import pk_engine_words
from nlme.records import NlmeRecordInput, nlme_records
from nlme.settings import NlmeSettings, nlme_request
from nlme.driver import _phi32, nlme_sum_ofv, nlme_covariance, nlme_sym_eigenvalues, NlmeFitResult
from nlme.small_linalg import Mat5, Vec8, mat5_zero, lu_solve5
from nlme.spec import spec_read, subject_params, NF, NI
from nlme.subject import inner_eval, inner_search
from nlme.host_backend import NlmeHost
from nlme.host_column import NlmeHostColumn


def _close(a: Float64, b: Float64, rel: Float64) -> Bool:
    return abs(a - b) <= rel * max(abs(b), Float64(1e-30))


def _one_dose[S: Bool, T: Int = 1](model: Int, depot: Bool, pv: SIMD[DType.float32, 8], amt: Float32, rate: Float32,
                                   ss: Int, ii: Float32, t: Float32) -> JetN[T]:
    """lane pkpd-unify-1: the concentration jet t after one dose record (at time 0; SS / II as given), through the
    estimator's dosing path: the records run through the one dosing-event engine with the catalogue's modal state."""
    var rf = List[Float32](length=2 * RF_STRIDE, fill=Float32(0.0))
    var ri = List[Int32](length=2 * RI_STRIDE, fill=Int32(0))
    rf[RF_AMT] = amt
    rf[RF_RATE] = rate
    rf[RF_II] = ii
    ri[RI_EVID] = Int32(EVID_DOSE)
    ri[RI_CMT] = Int32(1 if (depot or not model_is_oral(model)) else 2)
    ri[RI_SS] = Int32(ss)
    rf[RF_STRIDE + RF_TIME] = t
    ri[RI_STRIDE + RI_EVID] = Int32(EVID_OBS)
    var rfp = NF(unsafe_from_address=Int(rf.unsafe_ptr()))
    var rip = NI(unsafe_from_address=Int(ri.unsafe_ptr()))
    var mc = pk_modes[S, T](model, False, pv)
    var md = pk_modes[S, T](model, model_is_oral(model), pv)
    var dose = SubjectDose[T, S](model, mc, md, rfp, rip, 0, 2, False)
    _ = dose.record(rfp, rip, 0, False)
    var f = dose.record(rfp, rip, 1, True)
    _ = rf^
    _ = ri^
    return f


def test_engine_workspace_words() raises:
    # lane pkpd-unify-1: the estimator's engine workspace is the engine's own count for two compartments
    require(pk_engine_words(PK_METHOD_MODAL, PK_ROUTE_IV, NLME_DOSE_N) == NLME_ENGINE_WORDS,
            "NLME_ENGINE_WORDS matches pk_engine_words(PK_METHOD_MODAL, ., 2)")


def test_one_compartment_bolus_jet() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    var f = _one_dose[True](MODEL_ONE_CMT, False, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0), Float32(3.0))
    var cl = Float64(2.0)
    var v = Float64(20.0)
    var t = Float64(3.0)
    var c = Float64(100.0) / v * exp(-cl / v * t)
    require(_close(Float64(f.v), c, 1e-5), "C(3) " + String(f.v) + " vs " + String(c))
    require(_close(Float64(f.d[0]), -t / v * c, 1e-4), "dC/dCL")
    require(_close(Float64(f.d[1]), c * (-1.0 / v + cl * t / (v * v)), 1e-4), "dC/dV")
    require(_close(Float64(f.h[0]), (t / v) * (t / v) * c, 1e-4), "d2C/dCL2")


def _single_bolus(t: Float64) -> Float64:
    return Float64(100.0) / 20.0 * exp(-0.1 * t)


def _single_infusion(t: Float64, rate: Float64) -> Float64:
    # AMT 100 at `rate` (duration 100 / rate), k = 0.1, V = 20
    var k = Float64(0.1)
    var dur = 100.0 / rate
    if t <= 0.0:
        return 0.0
    if t <= dur:
        return rate / (k * 20.0) * (1.0 - exp(-k * t))
    return rate / (k * 20.0) * (1.0 - exp(-k * dur)) * exp(-k * (t - dur))


def test_steady_state_is_the_sum_of_past_doses() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    for tau in [1.0, 3.0, 11.0]:
        var b = _one_dose[False](MODEL_ONE_CMT, False, pv, Float32(100.0), Float32(0.0), 1, Float32(12.0),
                                 Float32(tau)).v
        var s = Float64(0.0)
        for n in range(200):
            s += _single_bolus(Float64(tau) + 12.0 * Float64(n))
        require(_close(Float64(b), s, 1e-5), "steady-state bolus at " + String(tau))
        # rate 50: 2 time units; rate 5: 20 time units, longer than II (lane pkpd-unify-1: the engine keeps the
        # earlier infusions still running; nlme-1 refused it)
        for rate in [50.0, 5.0]:
            var i = _one_dose[False](MODEL_ONE_CMT, False, pv, Float32(100.0), Float32(rate), 1, Float32(12.0),
                                     Float32(tau)).v
            var si = Float64(0.0)
            for n in range(200):
                si += _single_infusion(Float64(tau) + 12.0 * Float64(n), Float64(rate))
            require(_close(Float64(i), si, 1e-5), "steady-state infusion at " + String(tau) + ", rate "
                    + String(rate))


def test_unit_responses_at_time_zero() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 10.0
    pv[2] = 3.0
    pv[3] = 30.0
    var c0 = _one_dose[False](MODEL_TWO_CMT, False, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                              Float32(0.0)).v
    require(_close(Float64(c0), 10.0, 1e-5), "two compartments: C(0) = D / V1, got " + String(c0))
    var po = SIMD[DType.float32, 8](0.0)
    po[0] = 1.5
    po[1] = 2.0
    po[2] = 20.0
    var o0 = _one_dose[False](MODEL_ONE_CMT_ORAL, True, po, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                              Float32(0.0)).v
    require(abs(Float64(o0)) < 1e-5, "oral: C(0) = 0, got " + String(o0))
    # a central dose of the oral model reaches the central modes only: C(0) = D / V
    var oc = _one_dose[False](MODEL_ONE_CMT_ORAL, False, po, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                              Float32(0.0)).v
    require(_close(Float64(oc), 5.0, 1e-5), "oral model, central dose: C(0) = D / V, got " + String(oc))


def test_records_sorted_grouped_reset() raises:
    # input: (id 2, t 1 obs), (id 1, t 0 dose), (id 2, t 0 dose), (id 1, t 2 reset), (id 1, t 3 obs)
    var ids: List[Float32] = [2.0, 1.0, 2.0, 1.0, 1.0]
    var tm: List[Float32] = [1.0, 0.0, 0.0, 2.0, 3.0]
    var dvv: List[Float32] = [1.0, 0.0, 0.0, 0.0, 1.0]
    var amt: List[Float32] = [0.0, 100.0, 100.0, 0.0, 0.0]
    var ev: List[Float32] = [0.0, 1.0, 1.0, 3.0, 0.0]
    var inp = NlmeRecordInput(5, 0, MODEL_ONE_CMT, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(amt.unsafe_ptr()), Int(ev.unsafe_ptr()), 0, 0, 0, 0, 0, 0, 0)
    var rec = nlme_records(inp)
    require(rec.n_sub == 2 and rec.n_obs == 2, "two subjects, two observations")
    require(rec.order[0] == 1 and rec.order[1] == 3 and rec.order[2] == 4, "subject 1 in time order")
    require(rec.order[3] == 2 and rec.order[4] == 0, "subject 2 in time order")
    require(Int(rec.sub_off[1]) == 3, "subject 2 starts at sorted record 3")
    # lane pkpd-unify-1: a dose's CMT is the engine's 1-based compartment; the reset is the engine's: subject 1's
    # observation after its reset (sorted rows 0..2: dose, reset, observation) sees nothing of the earlier dose
    require(Int(rec.ri[0 * RI_STRIDE + RI_CMT]) == 1, "an IV dose goes to compartment 1")
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    var rfp = NF(unsafe_from_address=Int(rec.rf.unsafe_ptr()))
    var rip = NI(unsafe_from_address=Int(rec.ri.unsafe_ptr()))
    var mc = pk_modes[False](MODEL_ONE_CMT, False, pv)
    var dose = SubjectDose[1, False](MODEL_ONE_CMT, mc, mc, rfp, rip, 0, 3, False)
    _ = dose.record(rfp, rip, 0, False)
    var at_reset = dose.record(rfp, rip, 1, True)
    var after = dose.record(rfp, rip, 2, True)
    require(at_reset.v > Float32(0.0), "the dose is in the state up to the reset row")
    require(after.v == Float32(0.0), "the reset clears the earlier dose")
    var rate: List[Float32] = [0.0, -1.0, 0.0, 0.0, 0.0]
    var bad = NlmeRecordInput(5, 0, MODEL_ONE_CMT, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(amt.unsafe_ptr()), Int(ev.unsafe_ptr()), 0,
                              Int(rate.unsafe_ptr()), 0, 0, 0, 0, 0)
    var refused = False
    try:
        _ = nlme_records(bad)
    except e:
        refused = String(e).find("modelled") >= 0
    require(refused, "RATE -1 must be refused by name")
    _ = ids^
    _ = tm^
    _ = dvv^
    _ = amt^
    _ = ev^
    _ = rate^


def _gradient(method: Int, error: Int, full: Bool, what: String) raises:
    var st = one_cmt_settings(method, error)
    if full:
        st.omega_full = True
        st.omega = f64s(0.09, 0.02, 0.02, 0.04)
    var req = nlme_request(st)
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var be = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    # a point off the truth: every gradient component is away from zero
    var off = req.copy()
    for i in range(off.sh.p):
        off.phi[i] = off.phi[i] + Float64(0.05) * Float64((i % 3) - 1)
    gradient_case(be, off, Float64(1e-2), Float64(5e-2), what)


def test_gradients_fo_additive() raises:
    _gradient(METHOD_FO, ERROR_ADDITIVE, False, "FO additive")


def test_gradients_foce_combined() raises:
    _gradient(METHOD_FOCE, ERROR_COMBINED, False, "FOCE combined")


def test_gradients_focei_proportional() raises:
    _gradient(METHOD_FOCEI, ERROR_PROPORTIONAL, False, "FOCEI proportional")


def test_gradients_focei_full_omega() raises:
    _gradient(METHOD_FOCEI, ERROR_COMBINED, True, "FOCEI full OMEGA")


def _ofv(method: Int, error: Int, omega: List[Float64]) raises -> Float64:
    var st = one_cmt_settings(method, error)
    st.omega = omega.copy()
    var req = nlme_request(st)
    var truth = nlme_request(one_cmt_settings(method, error))
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT, False), truth.sh.q, truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(5))
    var be = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    return nlme_sum_ofv(be.evaluate(_phi32(req.phi), False))


def test_foce_equals_focei_under_additive_error() raises:
    var a = _ofv(METHOD_FOCE, ERROR_ADDITIVE, f64s(0.09, 0.04))
    var b = _ofv(METHOD_FOCEI, ERROR_ADDITIVE, f64s(0.09, 0.04))
    require(abs(a - b) <= 1e-5 * max(Float64(1.0), abs(b)), "FOCE " + String(a) + " vs FOCEI " + String(b))


def test_fo_tends_to_foce_as_omega_vanishes() raises:
    var a = _ofv(METHOD_FO, ERROR_PROPORTIONAL, f64s(1e-8, 1e-8))
    var b = _ofv(METHOD_FOCE, ERROR_PROPORTIONAL, f64s(1e-8, 1e-8))
    require(abs(a - b) <= 1e-3 * max(Float64(1.0), abs(b)), "FO " + String(a) + " vs FOCE " + String(b))


def _start(method: Int) -> NlmeSettings:
    var st = one_cmt_settings(method, ERROR_PROPORTIONAL)
    st.theta = f64s(3.0, 14.0)
    st.omega = f64s(0.2, 0.2)
    st.sigma = f64s(0.04)
    st.cov_init[0] = 0.3
    return st^


def test_focei_recovers_known_parameters() raises:
    var truth = nlme_request(one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var pop = Population(40, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT, False), truth.sh.q, truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(7))
    var start = nlme_request(_start(METHOD_FOCEI))
    var probe = NlmeHost(start.spec.copy(), start.fs.copy(), pop.records(MODEL_ONE_CMT, True), start.sh.q, start.sh.p)
    var ofv0 = nlme_sum_ofv(probe.evaluate(_phi32(start.phi), False))
    var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), start)
    require(res.status <= 1, "FOCEI did not converge (status " + String(res.status) + ")")
    require(res.ofv < ofv0, "FOCEI did not descend")
    # rep: CL, V, weight exponent, OMEGA_CL, OMEGA_V, SIGMA_prop
    require(abs(res.rep[0] / 2.0 - 1.0) < 0.15, "CL " + String(res.rep[0]))
    require(abs(res.rep[1] / 20.0 - 1.0) < 0.15, "V " + String(res.rep[1]))
    require(abs(res.rep[2] - 0.75) < 0.6, "weight exponent " + String(res.rep[2]))
    require(res.rep[3] > 0.04 and res.rep[3] < 0.2, "OMEGA_CL " + String(res.rep[3]))
    require(res.rep[4] > 0.015 and res.rep[4] < 0.1, "OMEGA_V " + String(res.rep[4]))
    require(res.rep[5] > 0.005 and res.rep[5] < 0.018, "SIGMA " + String(res.rep[5]))
    require(res.cov_ok, "the covariance step failed")
    for i in range(len(res.se)):
        require(res.se[i] > 0.0 and (res.se[i] - res.se[i]) == 0.0, "standard error " + String(i))
    # CWRES at the estimate: mean near 0, variance near 1
    var s1 = Float64(0.0)
    var s2 = Float64(0.0)
    var n = 0
    for r in range(len(res.dg) // DG_STRIDE):
        var w = Float64(res.dg[r * DG_STRIDE + DG_CWRES])
        if (w - w) == 0.0:
            s1 += w
            s2 += w * w
            n += 1
    require(n == 40 * 6, "one CWRES per observation")
    var mean = s1 / Float64(n)
    var var_ = s2 / Float64(n) - mean * mean
    require(abs(mean) < 0.25 and var_ > 0.6 and var_ < 1.4, "CWRES mean " + String(mean) + " variance " + String(var_))
    for method in [METHOD_FOCE, METHOD_FO]:
        var st = nlme_request(_start(method))
        var pr = NlmeHost(st.spec.copy(), st.fs.copy(), pop.records(MODEL_ONE_CMT, True), st.sh.q, st.sh.p)
        var f0 = nlme_sum_ofv(pr.evaluate(_phi32(st.phi), False))
        var rm = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), st)
        require(rm.ofv < f0, "method " + String(method) + " did not descend")


# ---- lane nlme-2 ---------------------------------------------------------------------------------------------


def _hess_entry(model: Int, pv: SIMD[DType.float32, 8], depot: Bool, k: Int) -> Float64:
    return Float64(_one_dose[True](model, depot, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                   Float32(3.0)).h[k])


def test_third_order_jet() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    var f = _one_dose[True, T3](MODEL_ONE_CMT, False, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                Float32(3.0))
    var a = Float64(3.0) / 20.0
    var c = Float64(100.0) / 20.0 * exp(-2.0 * a)
    require(_close(Float64(f.t[h3ix(0, 0, 0)]), -a * a * a * c, 1e-3), "d3C/dCL3 " + String(f.t[h3ix(0, 0, 0)]))
    # the third-order pass carries the same value, gradient and Hessian as the second-order one
    var f2 = _one_dose[True](MODEL_ONE_CMT, False, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0), Float32(3.0))
    require(f2.v == f.v and f2.d[1] == f.d[1] and f2.h[hix(0, 1)] == f.h[hix(0, 1)], "orders 2 and 3 agree")
    # d3C/dCL2 dV against differences of the exact Hessian in V
    var up = pv
    var dn = pv
    up[1] = pv[1] + Float32(0.05)
    dn[1] = pv[1] - Float32(0.05)
    var fd = (_hess_entry(MODEL_ONE_CMT, up, False, hix(0, 0)) - _hess_entry(MODEL_ONE_CMT, dn, False, hix(0, 0))) / 0.1
    require(_close(Float64(f.t[h3ix(0, 0, 1)]), fd, 2e-2), "d3C/dCL2dV " + String(f.t[h3ix(0, 0, 1)]) + " vs " + String(fd))
    # two compartments, oral (sqrt and reciprocal chains): d3C/dKA dCL dV1 against differences in V1
    var po = SIMD[DType.float32, 8](0.0)
    po[0] = 1.5
    po[1] = 2.0
    po[2] = 10.0
    po[3] = 3.0
    po[4] = 30.0
    var fo = _one_dose[True, T3](MODEL_TWO_CMT_ORAL, True, po, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                 Float32(3.0))
    var pu = po
    var pd = po
    pu[2] = po[2] + Float32(0.05)
    pd[2] = po[2] - Float32(0.05)
    var fdo = (_hess_entry(MODEL_TWO_CMT_ORAL, pu, True, hix(0, 1))
               - _hess_entry(MODEL_TWO_CMT_ORAL, pd, True, hix(0, 1))) / 0.1
    require(abs(Float64(fo.t[h3ix(0, 1, 2)]) - fdo) <= 3e-2 * max(abs(fdo), Float64(1e-3)),
            "two compartments oral d3C/dKAdCLdV1 " + String(fo.t[h3ix(0, 1, 2)]) + " vs " + String(fdo))


def test_gradients_laplace_proportional() raises:
    _gradient(METHOD_LAPLACE, ERROR_PROPORTIONAL, False, "Laplace proportional")


def test_gradients_laplace_combined_full_omega() raises:
    _gradient(METHOD_LAPLACE, ERROR_COMBINED, True, "Laplace combined, full OMEGA")


def test_gradients_laplace_additive() raises:
    _gradient(METHOD_LAPLACE, ERROR_ADDITIVE, False, "Laplace additive")


def _one_eta(method: Int) -> NlmeSettings:
    var st = one_cmt_settings(method, ERROR_PROPORTIONAL)
    st.eta_of[1] = -1
    st.q = 1
    st.omega = f64s(0.25)
    st.sigma = f64s(0.04)
    return st^


def _host_ofv(st: NlmeSettings, mut pop: Population) raises -> Float64:
    var req = nlme_request(st)
    var be = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    return nlme_sum_ofv(be.evaluate(_phi32(req.phi), False))


def test_laplace_closer_than_focei_to_the_exact_marginal() raises:
    """The exact -2 log likelihood of a one-eta model by quadrature (6001-point trapezoid over eta-hat +- 3,
    six OMEGA standard deviations each way): the test's oracle, built from the family's own l(eta). Laplace is
    the second-order approximation of that integral; FOCEI also drops the residual and curvature terms of the
    eta Hessian, so Laplace is at least as close."""
    var req = nlme_request(_one_eta(METHOD_LAPLACE))
    var pop = Population(12, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(3))
    var lap = _host_ofv(_one_eta(METHOD_LAPLACE), pop)
    var foi = _host_ofv(_one_eta(METHOD_FOCEI), pop)
    var rec = pop.records(MODEL_ONE_CMT, True)
    var phi = _phi32(req.phi)
    var s = spec_read(NI(unsafe_from_address=Int(req.spec.unsafe_ptr())), NF(unsafe_from_address=Int(req.fs.unsafe_ptr())))
    var php = NF(unsafe_from_address=Int(phi.unsafe_ptr()))
    var rf = NF(unsafe_from_address=Int(rec.rf.unsafe_ptr()))
    var ri = NI(unsafe_from_address=Int(rec.ri.unsafe_ptr()))
    var cov = NF(unsafe_from_address=Int(rec.sub_cov.unsafe_ptr()))
    var scratch = List[Float32](length=rec.n_rec * WS_STRIDE, fill=Float32(0.0))
    var scr = NF(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var exact = Float64(0.0)
    # lane fixtures-light-2, 2026-11-29: 601 grid points (was 6001), step 0.01 over eta_hat +- 3: the trapezoid
    # rule on this smooth integrand, decayed to nothing at both ends, is spectrally accurate (error about
    # exp(-2 pi^2 sd^2 / step^2) for a posterior sd of eta well above 0.01), far below the 1e-3 slack; the exact
    # marginal is computed here, so no stored number depends on N
    comptime N = 601
    for i in range(rec.n_sub):
        var r0 = Int(rec.sub_off[i])
        var r1 = Int(rec.sub_off[i + 1])
        var par = subject_params(s, php, cov + i * rec.ncov)
        var eh = inner_search(s, par, Vec8(0.0), rf, ri, r0, r1, scr, True)
        var lo = Float64(eh[0]) - 3.0
        var step = 6.0 / Float64(N - 1)
        var ls = List[Float64](capacity=N)
        var lmin = Float64(1e300)
        for g in range(N):
            var e = Vec8(0.0)
            e[0] = Float32(lo + step * Float64(g))
            var l = Float64(inner_eval(s, par, e, rf, ri, r0, r1, scr, True).l)
            require((l - l) == 0.0, "l(eta) is finite on the grid")
            ls.append(l)
            lmin = min(lmin, l)
        var acc = Float64(0.0)
        for g in range(N):
            var w = 0.5 if (g == 0 or g == N - 1) else 1.0
            acc += w * exp(-(ls[g] - lmin) / 2.0)
        exact += lmin - 2.0 * log(acc * step) + log(2.0 * 3.141592653589793) + log(Float64(0.25))
    _ = phi^
    _ = scratch^
    var el = abs(lap - exact)
    var ef = abs(foi - exact)
    require(el <= ef + 1e-3, "Laplace " + String(lap) + " FOCEI " + String(foi) + " exact " + String(exact))


def test_laplace_tends_to_focei_as_omega_vanishes() raises:
    # log|H/2| - log|M| -> 0 as OMEGA^-1 dominates both (eta-hat -> 0)
    var a = _ofv(METHOD_LAPLACE, ERROR_PROPORTIONAL, f64s(1e-8, 1e-8))
    var b = _ofv(METHOD_FOCEI, ERROR_PROPORTIONAL, f64s(1e-8, 1e-8))
    require(abs(a - b) <= 1e-4 * max(Float64(1.0), abs(b)), "Laplace " + String(a) + " vs FOCEI " + String(b))


def test_eta_hessian_rule_pivoted_lu() raises:
    # indefinite (eigenvalues -1, 3, 3): A x = b with x = (1, 1, 2)
    var a = mat5_zero()
    a[0] = 1.0
    a[1] = 2.0
    a[MQ] = 2.0
    a[MQ + 1] = 1.0
    a[2 * MQ + 2] = 3.0
    var b = Vec8(0.0)
    b[0] = 3.0
    b[1] = 3.0
    b[2] = 6.0
    var x = Vec8(0.0)
    require(lu_solve5(a, 3, b, x), "an indefinite nonsingular H is solved")
    require(abs(x[0] - 1.0) < 1e-6 and abs(x[1] - 1.0) < 1e-6 and abs(x[2] - 2.0) < 1e-6, "LU solution")
    var sg = mat5_zero()
    sg[0] = 1.0
    sg[1] = 1.0
    sg[MQ] = 1.0
    sg[MQ + 1] = 1.0
    var y = Vec8(0.0)
    require(not lu_solve5(sg, 2, b, y), "a singular H is refused (the 2M fallback)")


def test_jacobi_eigenvalues() raises:
    var m: List[Float64] = [2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0]
    var ev = nlme_sym_eigenvalues(m, 3)
    require(abs(ev[0] - 1.0) < 1e-12 and abs(ev[1] - 3.0) < 1e-12 and abs(ev[2] - 5.0) < 1e-12,
            "eigenvalues " + String(ev[0]) + ", " + String(ev[1]) + ", " + String(ev[2]))


def _recovery_population() raises -> Population:
    var truth = nlme_request(one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var pop = Population(40, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT, False), truth.sh.q, truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(7))
    return pop^


def test_covariance_forms_agree_at_a_well_specified_estimate() raises:
    var pop = _recovery_population()
    var start = nlme_request(_start(METHOD_FOCEI))
    var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), start)
    require(res.cov_ok, "the sandwich step failed: " + res.cov_message)
    var p = start.sh.p
    var tr = Float64(0.0)
    for i in range(p):
        require(abs(res.corr[i * p + i] - 1.0) < 1e-12, "the correlation's diagonal is 1")
        tr += res.eig[i]
    require(abs(tr - Float64(p)) < 1e-9, "the eigenvalues sum to the correlation's size")
    require(res.eig[0] > 0.0 and res.cond >= 1.0, "condition number " + String(res.cond))
    for matrix in [COVMAT_R, COVMAT_S]:
        var be = NlmeHost(start.spec.copy(), start.fs.copy(), pop.records(MODEL_ONE_CMT, True), start.sh.q, p)
        var other = NlmeFitResult()
        other.phi = res.phi.copy()
        nlme_covariance(be, start.sh, matrix, other)
        require(other.cov_ok, "covariance form " + String(matrix) + " failed: " + other.cov_message)
        for i in range(p):
            var ratio = other.se[i] / res.se[i]
            require(ratio > 0.5 and ratio < 2.0, "form " + String(matrix) + " SE[" + String(i) + "] ratio " + String(ratio))


def test_laplace_recovers_known_parameters() raises:
    var pop = _recovery_population()
    var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), nlme_request(_start(METHOD_LAPLACE)))
    require(res.status <= 1, "Laplace did not converge (status " + String(res.status) + ")")
    require(abs(res.rep[0] / 2.0 - 1.0) < 0.15, "CL " + String(res.rep[0]))
    require(abs(res.rep[1] / 20.0 - 1.0) < 0.15, "V " + String(res.rep[1]))
    require(res.rep[3] > 0.04 and res.rep[3] < 0.2, "OMEGA_CL " + String(res.rep[3]))
    require(res.rep[4] > 0.015 and res.rep[4] < 0.1, "OMEGA_V " + String(res.rep[4]))
    require(res.rep[5] > 0.005 and res.rep[5] < 0.018, "SIGMA " + String(res.rep[5]))
    require(res.cov_ok, "the covariance step failed: " + res.cov_message)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
