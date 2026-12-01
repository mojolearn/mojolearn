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
    lane pmx-gaps-1: the three-compartment models at width 7: values and first derivatives (IV and oral) against
        a float64 RK4 integration of the compartment equations; second and third derivatives against differences
        of the exact lower orders; exact FO / FOCE / FOCEI / Laplace gradients against differences of the OFV; a
        short FOCEI fit descends; more than 30 estimated parameters refused by name
"""
from std.math import exp, sqrt, log
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, gradient_case, f64s
from nlme.layout import (
    MK, MK3, MQ, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL, T3K3, h3ixk, hixk, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE,
    ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED, DG_STRIDE, DG_CWRES, RI_STRIDE, T3, h3ix, hix,
    COVMAT_SANDWICH, COVMAT_R, COVMAT_S, WS_STRIDE, model_is_oral, RF_STRIDE, RF_TIME, RF_AMT, RF_RATE, RF_II,
    RI_EVID, RI_CMT, RI_SS, EVID_DOSE, EVID_OBS, COV_EXPONENTIAL, NLME_LAPLACE_BUILT,
)
from nlme.jet import Jet, JetN
from nlme.pk import pk_modes, SubjectDose, NLME_DOSE_N, NLME_ENGINE_WORDS, NlmeArenaLayout
from pkpd.codes import PK_METHOD_MODAL, PK_ROUTE_IV
from pkpd.engine import pk_engine_words
from nlme.records import NlmeRecordInput, nlme_records
from nlme.settings import NlmeSettings, nlme_request
from nlme.driver import _phi32, nlme_sum_ofv, nlme_covariance, nlme_sym_eigenvalues, NlmeFitResult
from nlme.small_linalg import Mat5, Vec8, mat5_zero, lu_solve5
from nlme.spec import spec_read, subject_params, NF, NI
from nlme.subject import inner_eval, inner_search
from nlme.host_backend import NlmeHost, host_task_arena
from nlme.host_column import NlmeHostColumn


def _close(a: Float64, b: Float64, rel: Float64) -> Bool:
    return abs(a - b) <= rel * max(abs(b), Float64(1e-30))


def _one_dose[S: Bool, T: Int = 1, K: Int = MK](model: Int, depot: Bool, pv: SIMD[DType.float32, 8], amt: Float32,
                                                rate: Float32, ss: Int, ii: Float32, t: Float32) -> JetN[K, T]:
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
    # lane nlme-gpu-frame-1: the run's state in a host workspace of the subject bodies' layout
    var aw = List[Float32](length=NlmeArenaLayout[K].WORDS, fill=Float32(0.0))
    var ar = host_task_arena[K](NF(unsafe_from_address=Int(aw.unsafe_ptr())))
    var dose = SubjectDose[K, T, S](model, pv, ar, 0, rfp, rip, 0, 2, False)
    var f = dose.jet()
    dose.record(rfp, rip, 0, False, f)
    dose.record(rfp, rip, 1, True, f)
    _ = rf^
    _ = ri^
    _ = aw^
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
    var aw = List[Float32](length=NlmeArenaLayout[MK].WORDS, fill=Float32(0.0))
    var ar = host_task_arena[MK](NF(unsafe_from_address=Int(aw.unsafe_ptr())))
    var dose = SubjectDose[MK, 1, False](MODEL_ONE_CMT, pv, ar, 0, rfp, rip, 0, 3, False)
    var at_reset = dose.jet()
    var after = dose.jet()
    dose.record(rfp, rip, 0, False, at_reset)
    dose.record(rfp, rip, 1, True, at_reset)
    dose.record(rfp, rip, 2, True, after)
    _ = rec^  # rfp and rip are addresses of its buffers
    _ = aw^   # ar's words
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
    comptime if NLME_LAPLACE_BUILT:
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
    else:
        print("skipped: test_third_order_jet: Laplace is deferred")


def test_gradients_laplace_proportional() raises:
    comptime if NLME_LAPLACE_BUILT:
        _gradient(METHOD_LAPLACE, ERROR_PROPORTIONAL, False, "Laplace proportional")
    else:
        print("skipped: test_gradients_laplace_proportional: Laplace is deferred")


def test_gradients_laplace_combined_full_omega() raises:
    comptime if NLME_LAPLACE_BUILT:
        _gradient(METHOD_LAPLACE, ERROR_COMBINED, True, "Laplace combined, full OMEGA")
    else:
        print("skipped: test_gradients_laplace_combined_full_omega: Laplace is deferred")


def test_gradients_laplace_additive() raises:
    comptime if NLME_LAPLACE_BUILT:
        _gradient(METHOD_LAPLACE, ERROR_ADDITIVE, False, "Laplace additive")
    else:
        print("skipped: test_gradients_laplace_additive: Laplace is deferred")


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
    comptime if NLME_LAPLACE_BUILT:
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
        var aw = List[Float32](length=NlmeArenaLayout[MK].WORDS, fill=Float32(0.0))
        var ar = host_task_arena[MK](NF(unsafe_from_address=Int(aw.unsafe_ptr())))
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
            var eh = inner_search(s, par, Vec8(0.0), rf, ri, r0, r1, scr, True, ar)
            var lo = Float64(eh[0]) - 3.0
            var step = 6.0 / Float64(N - 1)
            var ls = List[Float64](capacity=N)
            var lmin = Float64(1e300)
            for g in range(N):
                var e = Vec8(0.0)
                e[0] = Float32(lo + step * Float64(g))
                var l = Float64(inner_eval(s, par, e, rf, ri, r0, r1, scr, True, ar).l)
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
        _ = aw^   # ar's words
        _ = req^  # spec_read was handed addresses of req.spec and req.fs
        _ = rec^
        var el = abs(lap - exact)
        var ef = abs(foi - exact)
        require(el <= ef + 1e-3, "Laplace " + String(lap) + " FOCEI " + String(foi) + " exact " + String(exact))
    else:
        print("skipped: test_laplace_closer_than_focei_to_the_exact_marginal: Laplace is deferred")


def test_laplace_tends_to_focei_as_omega_vanishes() raises:
    comptime if NLME_LAPLACE_BUILT:
        # log|H/2| - log|M| -> 0 as OMEGA^-1 dominates both (eta-hat -> 0)
        var a = _ofv(METHOD_LAPLACE, ERROR_PROPORTIONAL, f64s(1e-8, 1e-8))
        var b = _ofv(METHOD_FOCEI, ERROR_PROPORTIONAL, f64s(1e-8, 1e-8))
        require(abs(a - b) <= 1e-4 * max(Float64(1.0), abs(b)), "Laplace " + String(a) + " vs FOCEI " + String(b))
    else:
        print("skipped: test_laplace_tends_to_focei_as_omega_vanishes: Laplace is deferred")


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
    comptime if NLME_LAPLACE_BUILT:
        var pop = _recovery_population()
        var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), nlme_request(_start(METHOD_LAPLACE)))
        require(res.status <= 1, "Laplace did not converge (status " + String(res.status) + ")")
        require(abs(res.rep[0] / 2.0 - 1.0) < 0.15, "CL " + String(res.rep[0]))
        require(abs(res.rep[1] / 20.0 - 1.0) < 0.15, "V " + String(res.rep[1]))
        require(res.rep[3] > 0.04 and res.rep[3] < 0.2, "OMEGA_CL " + String(res.rep[3]))
        require(res.rep[4] > 0.015 and res.rep[4] < 0.1, "OMEGA_V " + String(res.rep[4]))
        require(res.rep[5] > 0.005 and res.rep[5] < 0.018, "SIGMA " + String(res.rep[5]))
        require(res.cov_ok, "the covariance step failed: " + res.cov_message)
    else:
        print("skipped: test_laplace_recovers_known_parameters: Laplace is deferred")


# ---- lane pmx-gaps-1: the three-compartment models at derivative width MK3 --------------------------------------


def _three_ref(p: List[Float64], oral: Bool, t: Float64) -> Float64:
    """The test's oracle: the central concentration t after a dose of 100 (into the depot when `oral`, else the
    central compartment) by classical RK4 in float64 on the compartment equations, 20000 steps. p = (CL, V1, Q2,
    V2, Q3, V3[, KA])."""
    var cl = p[0]
    var v1 = p[1]
    var k10 = cl / v1
    var k12 = p[2] / v1
    var k21 = p[2] / p[3]
    var k13 = p[4] / v1
    var k31 = p[4] / p[5]
    var ka = p[6] if oral else 0.0
    var x = SIMD[DType.float64, 4](0.0)   # central, peripheral 2, peripheral 3, depot
    if oral:
        x[3] = 100.0
    else:
        x[0] = 100.0
    var n = 20000
    var h = t / Float64(n)
    var kr = SIMD[DType.float64, 8](0.0)
    kr[0] = k10
    kr[1] = k12
    kr[2] = k13
    kr[3] = k21
    kr[4] = k31
    kr[5] = ka
    for _ in range(n):
        var a = _three_rhs(x, kr)
        var b = _three_rhs(x + 0.5 * h * a, kr)
        var c = _three_rhs(x + 0.5 * h * b, kr)
        var d = _three_rhs(x + h * c, kr)
        x = x + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
    return x[0] / v1


def _three_rhs(y: SIMD[DType.float64, 4], kr: SIMD[DType.float64, 8]) -> SIMD[DType.float64, 4]:
    """dx/dt of (central, peripheral 2, peripheral 3, depot) with kr = (k10, k12, k13, k21, k31, KA)."""
    var d = SIMD[DType.float64, 4](0.0)
    d[0] = -(kr[0] + kr[1] + kr[2]) * y[0] + kr[3] * y[1] + kr[4] * y[2] + kr[5] * y[3]
    d[1] = kr[1] * y[0] - kr[3] * y[1]
    d[2] = kr[2] * y[0] - kr[4] * y[2]
    d[3] = -kr[5] * y[3]
    return d


def _three_pv(oral: Bool) -> SIMD[DType.float32, 8]:
    """CL 2, V1 10, Q2 3, V2 30, Q3 0.5, V3 50 (KA 1.5 first for the oral model, the estimator's order)."""
    var pv = SIMD[DType.float32, 8](0.0)
    var o = 1 if oral else 0
    if oral:
        pv[0] = 1.5
    pv[o] = 2.0
    pv[o + 1] = 10.0
    pv[o + 2] = 3.0
    pv[o + 3] = 30.0
    pv[o + 4] = 0.5
    pv[o + 5] = 50.0
    return pv


def _three_ref_params(pv: SIMD[DType.float32, 8], oral: Bool) -> List[Float64]:
    """The oracle's parameter order (CL, V1, Q2, V2, Q3, V3, KA) from the estimator's."""
    var o = 1 if oral else 0
    var p = List[Float64]()
    for i in range(6):
        p.append(Float64(pv[o + i]))
    p.append(Float64(pv[0]) if oral else 0.0)
    return p^


def test_three_compartment_values_and_gradients_against_rk4() raises:
    for oral in [False, True]:
        var model = MODEL_THREE_CMT_ORAL if oral else MODEL_THREE_CMT
        var pv = _three_pv(oral)
        var t = Float64(3.0)
        var f = _one_dose[True, 1, MK3](model, oral, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0), Float32(3.0))
        var rk4 = _three_ref(_three_ref_params(pv, oral), oral, t)
        require(_close(Float64(f.v), rk4, 1e-4), "three compartments (oral " + String(oral) + ") C(3) " + String(f.v)
                + " vs RK4 " + String(rk4))
        var k = 7 if oral else 6
        for j in range(k):
            var up = _three_ref_params(pv, oral)
            var dn = _three_ref_params(pv, oral)
            # estimator index j -> oracle index (KA is the estimator's first, the oracle's last)
            var oi = (6 if j == 0 else j - 1) if oral else j
            var hstep = 1e-4 * up[oi]
            up[oi] = up[oi] + hstep
            dn[oi] = dn[oi] - hstep
            var fd = (_three_ref(up, oral, t) - _three_ref(dn, oral, t)) / (2.0 * hstep)
            require(abs(Float64(f.d[j]) - fd) <= 2e-3 * max(abs(fd), 1e-3 * abs(rk4)),
                    "three compartments (oral " + String(oral) + ") dC/dp" + String(j) + " " + String(f.d[j]) + " vs "
                    + String(fd))
        # the IV model's seventh lane stays exactly zero
        if not oral:
            require(f.d[6] == Float32(0.0), "the unused lane stays zero")


def test_three_compartment_hessian_and_third_order() raises:
    # second derivatives against differences of the exact first derivatives; third against the exact Hessian
    var pv = _three_pv(True)
    # the third order is Laplace's only (deferred: nlme/layout.mojo NLME_LAPLACE_BUILT); without it, the Hessian
    comptime ORDER = T3K3 if NLME_LAPLACE_BUILT else 1
    var f = _one_dose[True, ORDER, MK3](MODEL_THREE_CMT_ORAL, True, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                       Float32(3.0))
    var f2 = _one_dose[True, 1, MK3](MODEL_THREE_CMT_ORAL, True, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                     Float32(3.0))
    require(f2.v == f.v and f2.d[2] == f.d[2] and f2.h[hixk[MK3](1, 2)] == f.h[hixk[MK3](1, 2)],
            "orders 2 and 3 agree at width 7")
    var up = pv
    var dn = pv
    up[2] = pv[2] + Float32(0.02)   # V1
    dn[2] = pv[2] - Float32(0.02)
    var fu = _one_dose[True, 1, MK3](MODEL_THREE_CMT_ORAL, True, up, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                     Float32(3.0))
    var fdn = _one_dose[True, 1, MK3](MODEL_THREE_CMT_ORAL, True, dn, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                      Float32(3.0))
    # d2C / dCL dV1 (lanes 1, 2) and d2C / dQ3 dV1 (lanes 5, 2)
    for j in [1, 5]:
        var fd = (Float64(fu.d[j]) - Float64(fdn.d[j])) / 0.04
        var hv = Float64(f.h[hixk[MK3](j, 2)])
        require(abs(hv - fd) <= 3e-2 * max(abs(fd), 1e-4), "d2C/dp" + String(j) + "dV1 " + String(hv) + " vs " + String(fd))
    # d3C / dKA dCL dV1 against differences of the exact Hessian entry (KA, CL) in V1
    comptime if NLME_LAPLACE_BUILT:
        var fd3 = (Float64(fu.h[hixk[MK3](0, 1)]) - Float64(fdn.h[hixk[MK3](0, 1)])) / 0.04
        var tv = Float64(f.t[h3ixk[MK3](0, 1, 2)])
        require(abs(tv - fd3) <= 5e-2 * max(abs(fd3), 1e-4), "d3C/dKAdCLdV1 " + String(tv) + " vs " + String(fd3))


def _three_settings(method: Int, oral: Bool) -> NlmeSettings:
    """The three-compartment model at CL 2, V1 10, Q2 3, V2 30, Q3 0.5, V3 50 (KA 1.5), exponential etas on CL and
    V1 (OMEGA 0.09, 0.04), proportional error, a power weight effect on CL."""
    var st = NlmeSettings(MODEL_THREE_CMT_ORAL if oral else MODEL_THREE_CMT, method, ERROR_PROPORTIONAL)
    var o = 1 if oral else 0
    st.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0) if oral else f64s(2.0, 10.0, 3.0, 30.0, 0.5, 50.0)
    st.eta_of[o] = 0
    st.eta_of[o + 1] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    st.sigma = f64s(0.01)
    st.c = 1
    st.cov_param[0] = o
    st.cov_col[0] = 0
    st.cov_ref[0] = 70.0
    st.cov_init[0] = 0.75
    st.max_iter = 50
    st.tol = 1e-6
    return st^


def _three_gradient(method: Int, oral: Bool, what: String) raises:
    var req = nlme_request(_three_settings(method, oral))
    var model = MODEL_THREE_CMT_ORAL if oral else MODEL_THREE_CMT
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(1.0) if oral else Float32(0.0))
    var sim = NlmeHost[MK3](req.spec.copy(), req.fs.copy(), pop.records(model, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(17))
    var be = NlmeHost[MK3](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p)
    var off = req.copy()
    for i in range(off.sh.p):
        off.phi[i] = off.phi[i] + Float64(0.05) * Float64((i % 3) - 1)
    gradient_case(be, off, Float64(1e-2), Float64(5e-2), what)


def test_three_compartment_gradients() raises:
    _three_gradient(METHOD_FOCEI, False, "three compartments FOCEI")
    _three_gradient(METHOD_FO, True, "three compartments oral FO")
    _three_gradient(METHOD_FOCE, True, "three compartments oral FOCE")
    comptime if NLME_LAPLACE_BUILT:
        _three_gradient(METHOD_LAPLACE, True, "three compartments oral Laplace")


def test_three_compartment_fit_descends() raises:
    # one short FOCEI fit through the host column (width picked from the model code) from a perturbed start
    var truth = nlme_request(_three_settings(METHOD_FOCEI, False))
    var pop = Population(12, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost[MK3](truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_THREE_CMT, False), truth.sh.q,
                            truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(19))
    var st = _three_settings(METHOD_FOCEI, False)
    st.theta = f64s(2.6, 13.0, 3.0, 30.0, 0.5, 50.0)
    var start = nlme_request(st)
    var probe = NlmeHost[MK3](start.spec.copy(), start.fs.copy(), pop.records(MODEL_THREE_CMT, True), start.sh.q,
                              start.sh.p)
    var ofv0 = nlme_sum_ofv(probe.evaluate(_phi32(start.phi), False))
    var res = NlmeHostColumn.fit(pop.records(MODEL_THREE_CMT, True), start)
    require(res.ofv < ofv0, "three compartments FOCEI did not descend")
    require(abs(res.rep[0] / 2.0 - 1.0) < 0.3, "CL " + String(res.rep[0]))


def test_three_compartment_parameter_limit_refused() raises:
    # 7 THETAs + 8 covariate effects + a full 5 x 5 OMEGA (15) + combined error (2) = 32 > 30
    var st = _three_settings(METHOD_FOCEI, True)
    st.error = ERROR_COMBINED
    st.sigma = f64s(0.01, 0.01)
    st.q = 5
    for k in range(5):
        st.eta_of[k] = k
    st.omega_full = True
    st.omega = List[Float64](length=25, fill=0.0)
    for a in range(5):
        st.omega[a * 5 + a] = 0.1
    st.c = 8
    for e in range(8):
        st.cov_param[e] = e % 7
        st.cov_col[e] = 0
        st.cov_kind[e] = COV_EXPONENTIAL
        st.cov_ref[e] = 60.0
        st.cov_init[e] = 0.0
    var refused = False
    try:
        _ = nlme_request(st)
    except e:
        refused = String(e).find("at most 30") >= 0
    require(refused, "more than 30 estimated parameters must be refused by name")


def _infusion_subject(n_doses: Int, gap: Float32, dur: Float32) raises -> String:
    """One subject: n_doses infusions of 100 lasting `dur`, one every `gap`, then one observation; the refusal
    text of nlme_records, or "" when admitted."""
    var ids = List[Float32]()
    var tm = List[Float32]()
    var dvv = List[Float32]()
    var amt = List[Float32]()
    var ev = List[Float32]()
    var rate = List[Float32]()
    for k in range(n_doses):
        ids.append(1.0)
        tm.append(Float32(k) * gap)
        dvv.append(0.0)
        amt.append(100.0)
        ev.append(1.0)
        rate.append(Float32(100.0) / dur)
    ids.append(1.0)
    tm.append(Float32(n_doses) * gap)
    dvv.append(1.0)
    amt.append(0.0)
    ev.append(0.0)
    rate.append(0.0)
    var n = len(ids)
    var inp = NlmeRecordInput(n, 0, MODEL_ONE_CMT, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(amt.unsafe_ptr()), Int(ev.unsafe_ptr()), 0,
                              Int(rate.unsafe_ptr()), 0, 0, 0, 0, 0)
    var text = String("")
    try:
        _ = nlme_records(inp)
    except e:
        text = String(e)
    _ = ids^
    _ = tm^
    _ = dvv^
    _ = amt^
    _ = ev^
    _ = rate^
    return text


def test_engine_queue_limit_refused_at_admission() raises:
    # lane pmx-gaps-1: 33 infusions all running at once are refused by name; 40 infusions one after the other (each
    # ended before the next) are admitted (the bound trips, the engine's own events show the queue never overflows)
    var over = _infusion_subject(33, Float32(0.1), Float32(100.0))
    require(over.find("infusions running") >= 0 and over.find("32") >= 0, "33 running infusions refused: " + over)
    var fine = _infusion_subject(40, Float32(10.0), Float32(1.0))
    require(fine == "", "40 sequential infusions admitted, got: " + fine)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
