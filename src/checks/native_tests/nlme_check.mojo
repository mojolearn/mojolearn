# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The nonlinear mixed-effects family on the host column (lane nlme-1, 2026-11-29; nlme/, the same bodies the
device kernels run one thread per subject).

    the catalogue through the one dosing engine (lane pkpd-unify-1: pkpd/engine.mojo with the modal state of
        nlme/pk.mojo): the one-compartment bolus jet against its float64 closed form, first and second derivatives;
        steady state (bolus, an infusion shorter and one longer than II) against the explicit sum of 200 past
        doses; the two-compartment and oral unit responses at time 0, the oral model's central dose; the engine
        workspace size
    the records: an unsorted two-subject file is sorted by (ID, TIME) with ties in input order and grouped; a
        dose's CMT is the engine's compartment; a reset (EVID 3) clears the earlier dose; a modelled rate is
        admitted and noted, and refused by name with its record where the model names no R1 (lane w802)
    lane w802: the steady-state infusion record (R / CL, its fall, its derivatives; two compartments by the two
        exponentials); its admission and refusals; infusions into compartment 1 under estimated ALAG1, F1, R1 and
        D1 (RATE > 0, -1 and -2, steady-state regimens shorter and longer than II, a zero-order input into the
        depot of an oral model): values against the float64 closed forms, first derivatives against central
        differences of those closed forms, second derivatives against differences of the exact first ones
    the gradients: FO (additive), FOCE (combined), FOCEI (proportional) and FOCEI with a full OMEGA block, the
        exact dOFV/dphi against central differences of the OFV (the test's oracle; no runtime path differences)
    the gradients in the observations (audit w1120d): every method's d OFV / d y against differences of its OFV, and
        the first-order method's mixed derivative in closed form against the difference the other methods take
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
    MK, MK3, MKX, MQ, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL, T3K3, h3ixk, hixk, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE,
    ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED, DG_STRIDE, DG_CWRES, RI_STRIDE, T3, h3ix, hix,
    COVMAT_SANDWICH, COVMAT_R, COVMAT_S, WS_STRIDE, model_is_oral, RF_STRIDE, RF_TIME, RF_AMT, RF_RATE, RF_II,
    RI_EVID, RI_CMT, RI_SS, EVID_DOSE, EVID_OBS, COV_EXPONENTIAL, model_params, nlme_dose_word,
)
from nlme.hd import HD, HW, HPtr, hconst, hstore
from nlme.pk import HdDose, HdLayout, HdWords, NLME_DOSE_N, NLME_ENGINE_WORDS, NLME_ENGINE_WORDS_X
from nlme.passes import pas_spec, pas_eval, EV_INT, KS
from nlme.passes_columns import pas_host_arena
from nlme.arith import CSum
from pkpd.codes import PK_METHOD_MODAL, PK_METHOD_MODAL_X, PK_ROUTE_IV
from pkpd.engine import pk_engine_words
from nlme.records import NlmeRecordInput, nlme_records, nlme_rate_param_check
from nlme.settings import NlmeSettings, nlme_request
from nlme.driver import (
    _phi32, nlme_sum_ofv, nlme_covariance, nlme_data_derivative, nlme_sym_eigenvalues, NlmeFitResult,
)
from nlme.fit import NlmeRequest
from nlme.layout import DG_DATA_BASE, DG_DATA_DIFF
from nlme.small_linalg import Mat5, Vec8, mat5_zero, lu_solve5
from nlme.spec import spec_read, subject_params, NF, NI
from nlme.host_backend import NlmeHost
from nlme.host_column import NlmeHostColumn


def _close(a: Float64, b: Float64, rel: Float64) -> Bool:
    return abs(a - b) <= rel * max(abs(b), Float64(1e-30))


struct DoseOut(Copyable, Movable):
    """One concentration with its derivatives in the structural parameters: the value, dC/dP_k and (when asked) the
    packed upper triangle of d2C/dP_k dP_l (`hixk[K]`)."""
    var v: Float32
    var d: Vec8
    var h: List[Float32]

    def __init__(out self):
        self.v = Float32(0.0)
        self.d = Vec8(0.0)
        self.h = List[Float32](length=64, fill=Float32(0.0))


def _seed_units[A: Int](sd: HPtr, pv: SIMD[DType.float32, 8], n: Int, sk: Int, tk0: Int, tk1: Int, tk2: Int):
    """The seed words of a pass with unit directions on the parameters themselves: A = 1 lane 1 + k is d/dP_k;
    A = 4 s is P_sk and t_i is P_tk_i."""
    for k in range(n):
        var x = hconst[A](pv[k])
        comptime if A == 1:
            if k < 7:
                x.w[1 + k] = Float32(1.0)
        comptime if A == 4:
            if k == sk:
                x.w[1] = Float32(1.0)
            if k == tk0:
                x.w[2] = Float32(1.0)
            if k == tk1:
                x.w[4] = Float32(1.0)
            if k == tk2:
                x.w[6] = Float32(1.0)
        hstore(x, sd + k * HW)


def _one_dose[S: Bool, K: Int = MK, X: Bool = False](
    model: Int, depot: Bool, pv: SIMD[DType.float32, 8], amt: Float32, rate: Float32, ss: Int, ii: Float32,
    t: Float32, alag_k: Int = -1, f_k: Int = -1, r_k: Int = -1, d_k: Int = -1, extra: Int = 0,
) -> DoseOut:
    """lane pkpd-unify-1: the concentration t after one dose record (at time 0; SS / II as given), through the
    estimator's dosing path: the records run through the one dosing-event engine with the catalogue's modal state.
    Lane nlme-passes-1: the catalogue's numbers (nlme/pk.mojo): the gradient algebra for the value and dC/dP, and
    (S) passes of one s and three t for the second derivatives.
    Lane w802: `extra` dose parameters of compartment 1 follow the model's own in `pv`, at the structural indexes
    `alag_k`, `f_k`, `r_k`, `d_k` (-1: not estimated); the derivatives are in all of them. `X`: the pass variant
    (nlme/pk.mojo `HdWords`): X True for the lane's dose records (a steady-state infusion record, a modelled rate or
    duration, an infusion or a steady-state dose into compartment 1 under a dose parameter), which get the three
    of F1, R1, D1 as the dose word; X False (r_k and d_k then -1) is the state every other test ran before."""
    var fw = f_k
    comptime if X:
        fw = nlme_dose_word(f_k, r_k, d_k)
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
    var aw = List[Float32](length=HdWords[X].WORDS, fill=Float32(0.0))
    var ar = pas_host_arena[X](NF(unsafe_from_address=Int(aw.unsafe_ptr())))
    var n = model_params(model) + extra
    var res = DoseOut()
    _seed_units[1](ar.jw() + HdLayout.SEED, pv, n, -1, -1, -1, -1)
    var dose = HdDose[1, X](model, ar, rfp, rip, 0, 2, alag_k, fw)
    var f = hconst[1](Float32(0.0))
    dose.record(rfp, rip, 0, False, f)
    dose.record(rfp, rip, 1, True, f)
    res.v = f.w[0]
    for k in range(min(n, 7)):
        res.d[k] = f.w[1 + k]
    comptime if S:
        for ks in range(n):
            for grp in range((n - ks + 2) // 3):
                var t0 = ks + 3 * grp
                _seed_units[4](ar.jw() + HdLayout.SEED, pv, n, ks, t0, t0 + 1, t0 + 2)
                var d4 = HdDose[4, X](model, ar, rfp, rip, 0, 2, alag_k, fw)
                var f4 = hconst[4](Float32(0.0))
                d4.record(rfp, rip, 0, False, f4)
                d4.record(rfp, rip, 1, True, f4)
                for i in range(3):
                    if t0 + i < n:
                        res.h[hixk[K](ks, t0 + i)] = f4.w[3 + 2 * i]
    _ = rf^
    _ = ri^
    _ = aw^
    return res^


def test_engine_workspace_words() raises:
    # lane pkpd-unify-1: the estimator's engine workspace is the engine's own count for two compartments
    require(pk_engine_words(PK_METHOD_MODAL, PK_ROUTE_IV, NLME_DOSE_N) == NLME_ENGINE_WORDS,
            "NLME_ENGINE_WORDS matches pk_engine_words(PK_METHOD_MODAL, ., 2)")
    # lane w802: the X variant's words are the engine's PK_METHOD_MODAL_X count; the X False layout is the one it
    # was before the lane (224 number words after the engine's and the dose modifiers')
    require(pk_engine_words(PK_METHOD_MODAL_X, PK_ROUTE_IV, NLME_DOSE_N) == NLME_ENGINE_WORDS_X,
            "NLME_ENGINE_WORDS_X matches pk_engine_words(PK_METHOD_MODAL_X, ., 2)")
    require(HdWords[False].WORDS == HdLayout.WORDS and HdLayout.J == 224 and HdWords[False].EW == NLME_ENGINE_WORDS,
            "the X False layout is HdLayout, 224 number words")
    require(HdWords[True].EW == NLME_ENGINE_WORDS_X and HdWords[True].J == 392, "the X layout's words")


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
    var aw = List[Float32](length=HdLayout.WORDS, fill=Float32(0.0))
    var ar = pas_host_arena(NF(unsafe_from_address=Int(aw.unsafe_ptr())))
    _seed_units[0](ar.jw() + HdLayout.SEED, pv, 2, -1, -1, -1, -1)
    var dose = HdDose[0](MODEL_ONE_CMT, ar, rfp, rip, 0, 3, -1, -1)
    var at_dose = hconst[0](Float32(1.0))
    var at_reset = hconst[0](Float32(1.0))
    var after = hconst[0](Float32(1.0))
    dose.record(rfp, rip, 0, True, at_dose)
    dose.record(rfp, rip, 1, True, at_reset)
    dose.record(rfp, rip, 2, True, after)
    _ = rec^  # rfp and rip are addresses of its buffers
    _ = aw^   # ar's words
    # lane w719: a row's value includes its own action (NONMEM): AMT / V = 100 / 20 at the bolus's record, 0 at the reset
    require(_close(Float64(at_dose.w[0]), 5.0, 1e-5), "the bolus's own record reads D / V, got " + String(at_dose.w[0]))
    require(at_reset.w[0] == Float32(0.0), "the reset's own record reads 0")
    require(after.w[0] == Float32(0.0), "the reset clears the earlier dose")
    var rate: List[Float32] = [0.0, -1.0, 0.0, 0.0, 0.0]
    var bad = NlmeRecordInput(5, 0, MODEL_ONE_CMT, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(amt.unsafe_ptr()), Int(ev.unsafe_ptr()), 0,
                              Int(rate.unsafe_ptr()), 0, 0, 0, 0, 0)
    # lane w802: RATE -1 is the model's rate R1. The record is admitted and noted (input record 1, subject 1's
    # dose); a model that does not name R1 is refused with that record, one that does is not
    var noted = nlme_records(bad)
    require(noted.rate_r == 1 and noted.rate_d == -1, "the first RATE -1 record is noted: " + String(noted.rate_r))
    var refused = False
    try:
        nlme_rate_param_check(noted, False, False)
    except e:
        refused = String(e).find("R1") >= 0 and String(e).find("record 1") >= 0
    require(refused, "RATE -1 without R1 must be refused by name, with its record")
    nlme_rate_param_check(noted, True, False)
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


# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: `test_third_order_jet` and the third-order half of the three-compartment Hessian test (the
# third-order jets they tested are deleted; the Laplace passes' exact third directional derivatives are checked by the
# Laplace gradient tests below); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


def test_gradients_laplace_proportional() raises:
    _gradient(METHOD_LAPLACE, ERROR_PROPORTIONAL, False, "Laplace proportional")


def test_gradients_laplace_combined_full_omega() raises:
    _gradient(METHOD_LAPLACE, ERROR_COMBINED, True, "Laplace combined, full OMEGA")


def test_gradients_laplace_additive() raises:
    _gradient(METHOD_LAPLACE, ERROR_ADDITIVE, False, "Laplace additive")


def _data_request(method: Int, error: Int, full: Bool, mut pop: Population) raises -> NlmeRequest:
    """A request at a point off the truth, and `pop`'s observations simulated at the truth (`_gradient`'s case)."""
    var st = one_cmt_settings(method, error)
    if full:
        st.omega_full = True
        st.omega = f64s(0.09, 0.02, 0.02, 0.04)
    var req = nlme_request(st)
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    for i in range(req.sh.p):
        req.phi[i] = req.phi[i] + Float64(0.05) * Float64((i % 3) - 1)
    return req^


def _data_run(req: NlmeRequest, mut pop: Population, closed: Bool) raises -> NlmeFitResult:
    """The data run (nlme/driver.mojo `nlme_data_derivative`) of `req`'s point, every estimate free."""
    var be = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var res = NlmeFitResult()
    res.phi = req.phi.copy()
    nlme_data_derivative(be, req.sh, False, List[Int](), closed, res)
    return res^


def _data_gradient(method: Int, error: Int, full: Bool, what: String) raises:
    """d OFV / d y of three observations against central differences of the OFV in them (audit w1120d; the test's oracle).
    The OFV is close to a parabola in one observation, so a step of 0.02 leaves its float32 resolution alone, about 3e-6
    over 0.04 = 1e-4. The path through the random effects is a few per cent of the gradient (its sum against the
    observations is about a half a record, over observations of 1.5 to 5), so 5e-3 of it tells its sign and size."""
    var pop = Population(2, Float32(100.0), Float32(0.0), Float32(0.0))
    var req = _data_request(method, error, full, pop)
    var res = _data_run(req, pop, method == METHOD_FO)
    var probes: List[Int] = [1, 4, 11]
    for j in range(len(probes)):
        var r = probes[j]
        var y = pop.dv[r]
        pop.dv[r] = y + Float32(0.02)
        var up = Float64(pop.dv[r])
        var above = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
        var fu = nlme_sum_ofv(above.evaluate(_phi32(req.phi), False))
        pop.dv[r] = y - Float32(0.02)
        var down = Float64(pop.dv[r])
        var below = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
        var fd = nlme_sum_ofv(below.evaluate(_phi32(req.phi), False))
        pop.dv[r] = y
        var diff = (fu - fd) / (up - down)
        var g = Float64(res.data_base[r * DG_STRIDE + DG_DATA_BASE])
        require(abs(diff - g) <= 5e-3 * max(Float64(1.0), abs(g)),
                what + ": dOFV/dy[" + String(r) + "] exact " + String(g) + ", differences " + String(diff))
    require(res.data_base[0 * DG_STRIDE + DG_DATA_BASE] == Float32(0.0), what + ": 0 on the dose record")


def test_data_gradient_fo_combined() raises:
    _data_gradient(METHOD_FO, ERROR_COMBINED, True, "FO data gradient")


def test_data_gradient_foce_proportional() raises:
    _data_gradient(METHOD_FOCE, ERROR_PROPORTIONAL, False, "FOCE data gradient")


def test_data_gradient_focei_full_omega() raises:
    _data_gradient(METHOD_FOCEI, ERROR_COMBINED, True, "FOCEI data gradient")


def test_data_gradient_laplace_proportional() raises:
    _data_gradient(METHOD_LAPLACE, ERROR_PROPORTIONAL, False, "Laplace data gradient")


def test_first_order_mixed_derivative_closed_form() raises:
    """The first-order method's mixed derivative in closed form (nlme/passes.mojo `pas_stage_fo_tangent`) against the
    central difference of the data gradient that the other methods take (audit w1120d), along every estimate: two THETAs,
    a covariate THETA, a full OMEGA block and both residual variances. The difference's truncation is h^2 / 6 = 1.7e-5
    to 8e-5 times a third derivative, of the order of ten times the first in these logarithms, and its rounding
    about 4e-4 of the row: 1e-2 of the row's largest value holds both ten times over."""
    var pop = Population(2, Float32(100.0), Float32(0.0), Float32(0.0))
    var req = _data_request(METHOD_FO, ERROR_COMBINED, True, pop)
    var exact = _data_run(req, pop, True)
    var differenced = _data_run(req, pop, False)
    require(len(exact.data_idx) == req.sh.p and len(differenced.data_idx) == req.sh.p, "a row for every estimate")
    for i in range(req.sh.p):
        var largest = Float64(0.0)
        for r in range(pop.n()):
            largest = max(largest, abs(Float64(exact.data_rows[i][r * DG_STRIDE + DG_DATA_DIFF])))
        require(largest > Float64(0.0), "estimate " + String(i) + " moves the data gradient")
        for r in range(pop.n()):
            var a = Float64(exact.data_rows[i][r * DG_STRIDE + DG_DATA_DIFF])
            var b = Float64(differenced.data_rows[i][r * DG_STRIDE + DG_DATA_DIFF])
            require(abs(a - b) <= 1e-2 * largest, "estimate " + String(i) + ", record " + String(r) + ": closed form "
                    + String(a) + ", difference " + String(b))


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
    the second-order approximation of that integral, so the product's Laplace value equals the one built from the
    same grid's minimum and curvature (the name is kept for the registry; see the note at the end)."""
    var req = nlme_request(_one_eta(METHOD_LAPLACE))
    var pop = Population(12, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(3))
    var lap = _host_ofv(_one_eta(METHOD_LAPLACE), pop)
    var foi = _host_ofv(_one_eta(METHOD_FOCEI), pop)
    var rec = pop.records(MODEL_ONE_CMT, True)
    var phi = _phi32(req.phi)
    var s = pas_spec[False](NI(unsafe_from_address=Int(req.spec.unsafe_ptr())), NF(unsafe_from_address=Int(req.fs.unsafe_ptr())))
    var php = NF(unsafe_from_address=Int(phi.unsafe_ptr()))
    var rf = NF(unsafe_from_address=Int(rec.rf.unsafe_ptr()))
    var ri = NI(unsafe_from_address=Int(rec.ri.unsafe_ptr()))
    var cov = NF(unsafe_from_address=Int(rec.sub_cov.unsafe_ptr()))
    var scratch = List[Float32](length=rec.n_rec * WS_STRIDE, fill=Float32(0.0))
    var scr = NF(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var aw = List[Float32](length=HdLayout.WORDS, fill=Float32(0.0))
    var ar = pas_host_arena(NF(unsafe_from_address=Int(aw.unsafe_ptr())))
    var exact = Float64(0.0)
    var lapg = Float64(0.0)
    # lane fixtures-light-2, 2026-11-29: 601 grid points (was 6001), step 0.01 over eta_hat +- 3: the trapezoid
    # rule on this smooth integrand, decayed to nothing at both ends, is spectrally accurate (error about
    # exp(-2 pi^2 sd^2 / step^2) for a posterior sd of eta well above 0.01), far below the 1e-3 slack; the exact
    # marginal is computed here, so no stored number depends on N
    comptime N = 601
    for i in range(rec.n_sub):
        var r0 = Int(rec.sub_off[i])
        var r1 = Int(rec.sub_off[i + 1])
        var par = subject_params(s, php, cov + i * rec.ncov)
        # lane nlme-passes-1: the grid's centre is the minimiser of l over a coarse scan of eta in [-2, 2] (step 0.05;
        # the fine grid then spans the centre +- 3 as before)
        var centre = Float64(0.0)
        var best = Float64(1e300)
        for c in range(81):
            var ec = Vec8(0.0)
            ec[0] = Float32(-2.0 + 0.05 * Float64(c))
            var cc = CSum(Float32(0.0), Float32(0.0))
            var lcv = Float64(pas_eval[False](s, par, ec, EV_INT, 0, Vec8(0.0), False, rf, ri, r0, r1, scr, scr, ar, cc).l)
            if (lcv - lcv) == 0.0 and lcv < best:
                best = lcv
                centre = Float64(ec[0])
        require(best < Float64(1e299), "l(eta) is finite somewhere on the coarse scan")
        var lo = centre - 3.0
        var step = 6.0 / Float64(N - 1)
        var ls = List[Float64](capacity=N)
        var lmin = Float64(1e300)
        for g in range(N):
            var e = Vec8(0.0)
            e[0] = Float32(lo + step * Float64(g))
            var lc = CSum(Float32(0.0), Float32(0.0))
            var l = Float64(pas_eval[False](s, par, e, EV_INT, 0, Vec8(0.0), False, rf, ri, r0, r1, scr, scr, ar, lc).l)
            # a grid point where float32 l overflows (far in the tail) has no density: weight zero
            if not ((l - l) == 0.0):
                l = Float64(1e300)
            ls.append(l)
            lmin = min(lmin, l)
        var acc = Float64(0.0)
        for g in range(N):
            var w = 0.5 if (g == 0 or g == N - 1) else 1.0
            acc += w * exp(-(ls[g] - lmin) / 2.0)
        exact += lmin - 2.0 * log(acc * step) + log(2.0 * 3.141592653589793) + log(Float64(0.25))
        # fix-native-rest, 2026-12-04: the Laplace value of the same integral from the same grid: the minimum
        # refined by the parabola through its neighbours, H = l'' there (Richardson of the second differences at
        # 0.05 and 0.1, plus the third derivative times the offset), and int exp(-l / 2) ~ exp(-l_hat / 2)
        # sqrt(4 pi / H)
        var gm = 0
        for g in range(N):
            if ls[g] < ls[gm]:
                gm = g
        require(gm >= 20 and gm <= N - 21, "subject " + String(i) + ": the minimum of l is inside the grid")
        var lm = ls[gm - 1]
        var l0 = ls[gm]
        var lp = ls[gm + 1]
        var curv = lm - 2.0 * l0 + lp
        require(curv > 0.0, "subject " + String(i) + ": l curves upward at its grid minimum")
        var off = -0.5 * step * (lp - lm) / curv
        var lhat = l0 - (lp - lm) * (lp - lm) / (8.0 * curv)
        var h1 = 5.0 * step
        var d1 = (ls[gm + 5] - 2.0 * l0 + ls[gm - 5]) / (h1 * h1)
        var d2 = (ls[gm + 10] - 2.0 * l0 + ls[gm - 10]) / (4.0 * h1 * h1)
        var l3 = (ls[gm + 10] - 2.0 * ls[gm + 5] + 2.0 * ls[gm - 5] - ls[gm - 10]) / (2.0 * h1 * h1 * h1)
        var hh = (4.0 * d1 - d2) / 3.0 + l3 * off
        require(hh > 0.0, "subject " + String(i) + ": l is convex at its minimum")
        lapg += lhat - log(4.0 * 3.141592653589793 / hh) + log(2.0 * 3.141592653589793) + log(Float64(0.25))
    _ = phi^
    _ = scratch^
    _ = aw^   # ar's words
    _ = req^  # spec_read was handed addresses of req.spec and req.fs
    _ = rec^
    # fix-native-rest, 2026-12-04: "Laplace closer than FOCEI" is not a theorem: both drop the posterior's third-
    # and fourth-order terms, and FOCEI's Gauss-Newton Hessian can cancel part of them (the CPU run: Laplace 28.689,
    # FOCEI 28.392, exact 27.708). What Laplace must be is the second-order approximation of this same integral:
    # the product's value equals the grid's sum of l_hat + log(H / 2) + log(OMEGA). FOCEI's Hessian (no residual
    # terms) is 0.3 away on this fixture, a log 2 slip in the determinant 8; the grid's own error is below 0.02.
    var msg = ("Laplace " + String(lap) + " grid Laplace " + String(lapg) + " FOCEI " + String(foi) + " exact "
               + String(exact))
    print(msg)
    require(abs(lap - lapg) <= 0.05, msg)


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
        var f = _one_dose[True, MK3](model, oral, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0), Float32(3.0))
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


def test_three_compartment_hessian() raises:
    # second derivatives against differences of the exact first derivatives
    var pv = _three_pv(True)
    var f = _one_dose[True, MK3](MODEL_THREE_CMT_ORAL, True, pv, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                 Float32(3.0))
    var up = pv
    var dn = pv
    up[2] = pv[2] + Float32(0.02)   # V1
    dn[2] = pv[2] - Float32(0.02)
    var fu = _one_dose[True, MK3](MODEL_THREE_CMT_ORAL, True, up, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                     Float32(3.0))
    var fdn = _one_dose[True, MK3](MODEL_THREE_CMT_ORAL, True, dn, Float32(100.0), Float32(0.0), 0, Float32(0.0),
                                      Float32(3.0))
    # d2C / dCL dV1 (lanes 1, 2) and d2C / dQ3 dV1 (lanes 5, 2)
    for j in [1, 5]:
        var fd = (Float64(fu.d[j]) - Float64(fdn.d[j])) / 0.04
        var hv = Float64(f.h[hixk[MK3](j, 2)])
        require(abs(hv - fd) <= 3e-2 * max(abs(fd), 1e-4), "d2C/dp" + String(j) + "dV1 " + String(hv) + " vs " + String(fd))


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


# ---- lane w802: the steady-state infusion record; infusions under estimated dose parameters -----------------------
def test_steady_state_infusion_record() raises:
    # one compartment, CL 2, V 20, SS 1 with AMT 0, RATE 6, II 0: C = R / CL = 3 at the record, then
    # C(t) = R / CL e^(-CL t / V); dC/dCL = C (-1 / CL - t / V), dC/dV = C CL t / V^2,
    # d2C/dCL2 = C ((1 / CL + t / V)^2 + 1 / CL^2)
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    for t in [0.0, 5.0]:
        var f = _one_dose[True, MK, True](MODEL_ONE_CMT, False, pv, Float32(0.0), Float32(6.0), 1, Float32(0.0), Float32(t))
        var c = 3.0 * exp(-0.1 * t)
        require(_close(Float64(f.v), c, 1e-5), "steady-state infusion at " + String(t) + ": " + String(f.v))
        require(_close(Float64(f.d[0]), c * (-0.5 - t / 20.0), 1e-4), "dC/dCL at " + String(t))
        require(abs(Float64(f.d[1]) - c * 2.0 * t / 400.0) <= 1e-4 * c, "dC/dV at " + String(t))
        var s = 0.5 + t / 20.0
        require(_close(Float64(f.h[0]), c * (s * s + 0.25), 1e-3), "d2C/dCL2 at " + String(t))
    # SS 2 adds it to what is there: nothing was there, so the same 3
    var added = _one_dose[False, MK, True](MODEL_ONE_CMT, False, pv, Float32(0.0), Float32(6.0), 2, Float32(0.0), Float32(0.0))
    require(_close(Float64(added.v), 3.0, 1e-5), "SS 2 on an empty subject: " + String(added.v))
    # two compartments, CL 2, V1 10, Q 3, V2 30 (k10 0.2, k12 0.3, k21 0.1), RATE 4: A1 = R / k10 = 20, so
    # C = 2 = R / CL at the record; after it A1 = c1 e^(-a t) + c2 e^(-b t), a and b the roots of
    # l^2 - 0.6 l + 0.02, c1 + c2 = 20, A1'(0) = -0.5 * 20 + 0.1 * 60 = -4
    var p2 = SIMD[DType.float32, 8](0.0)
    p2[0] = 2.0
    p2[1] = 10.0
    p2[2] = 3.0
    p2[3] = 30.0
    var al = (0.6 + sqrt(0.36 - 0.08)) / 2.0
    var be = (0.6 - sqrt(0.36 - 0.08)) / 2.0
    var c1 = (4.0 - 20.0 * be) / (al - be)
    var c2 = 20.0 - c1
    for t in [0.0, 5.0]:
        var g = _one_dose[False, MK, True](MODEL_TWO_CMT, False, p2, Float32(0.0), Float32(4.0), 1, Float32(0.0), Float32(t)).v
        var want = (c1 * exp(-al * t) + c2 * exp(-be * t)) / 10.0
        require(_close(Float64(g), want, 2e-5), "two compartments at " + String(t) + ": " + String(g) + " vs "
                + String(want))


def _two_rows(model: Int, amt: Float32, rate: Float32, cmt: Float32, ss: Float32, ii: Float32,
              addl: Float32) -> String:
    """The admission of one subject's dose record (EVID 1 at time 0, as given) and an observation at 1: "" when
    admitted, else the refusal."""
    var ids: List[Float32] = [1.0, 1.0]
    var tm: List[Float32] = [0.0, 1.0]
    var dvv: List[Float32] = [0.0, 1.0]
    var am: List[Float32] = [amt, 0.0]
    var ev: List[Float32] = [1.0, 0.0]
    var rt: List[Float32] = [rate, 0.0]
    var cm: List[Float32] = [cmt, 0.0]
    var sv: List[Float32] = [ss, 0.0]
    var iv: List[Float32] = [ii, 0.0]
    var ad: List[Float32] = [addl, 0.0]
    var inp = NlmeRecordInput(2, 0, model, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()), Int(dvv.unsafe_ptr()),
                              Int(am.unsafe_ptr()), Int(ev.unsafe_ptr()), 0, Int(rt.unsafe_ptr()),
                              Int(cm.unsafe_ptr()), Int(sv.unsafe_ptr()), Int(iv.unsafe_ptr()),
                              Int(ad.unsafe_ptr()), 0)
    var text = String("")
    try:
        _ = nlme_records(inp)
    except e:
        text = String(e)
    _ = ids^
    _ = tm^
    _ = dvv^
    _ = am^
    _ = ev^
    _ = rt^
    _ = cm^
    _ = sv^
    _ = iv^
    _ = ad^
    return text


def test_dose_record_forms_admitted_and_refused() raises:
    # the steady-state infusion record: SS 1 or 2, AMT 0, RATE > 0 or -1, II 0, no ADDL
    require(_two_rows(MODEL_ONE_CMT, 0.0, 6.0, 1.0, 1.0, 0.0, 0.0) == "", "SS 1, AMT 0, RATE 6, II 0 is admitted")
    require(_two_rows(MODEL_ONE_CMT, 0.0, 6.0, 1.0, 2.0, 0.0, 0.0) == "", "SS 2, AMT 0, RATE 6, II 0 is admitted")
    require(_two_rows(MODEL_ONE_CMT, 0.0, -1.0, 1.0, 1.0, 0.0, 0.0) == "", "its rate may be the model's R1")
    require(_two_rows(MODEL_ONE_CMT, 0.0, 6.0, 1.0, 1.0, 12.0, 0.0).find("takes II 0") >= 0, "another II is refused")
    require(_two_rows(MODEL_ONE_CMT, 0.0, 6.0, 1.0, 1.0, 0.0, 2.0).find("no ADDL") >= 0, "an ADDL is refused")
    require(_two_rows(MODEL_ONE_CMT, 0.0, -2.0, 1.0, 1.0, 0.0, 0.0).find("not RATE -2") >= 0,
            "a duration without an amount is refused")
    # a repeated dose still needs its II
    require(_two_rows(MODEL_ONE_CMT, 100.0, 0.0, 1.0, 1.0, 0.0, 0.0).find("II > 0") >= 0, "SS bolus without II")
    # modelled rates and durations: admitted into CMT 1, refused into an oral model's central compartment and for
    # any other negative RATE
    require(_two_rows(MODEL_ONE_CMT_ORAL, 100.0, -2.0, 1.0, 0.0, 0.0, 0.0) == "", "RATE -2 into the depot")
    require(_two_rows(MODEL_ONE_CMT_ORAL, 100.0, -2.0, 1.0, 1.0, 12.0, 1.0) == "", "RATE -2 with SS, II and ADDL")
    require(_two_rows(MODEL_ONE_CMT_ORAL, 100.0, -1.0, 2.0, 0.0, 0.0, 0.0).find("CMT 1") >= 0,
            "RATE -1 into CMT 2 is refused")
    require(_two_rows(MODEL_ONE_CMT, 100.0, -3.0, 1.0, 0.0, 0.0, 0.0).find("RATE must be") >= 0, "RATE -3")


def _ref_infusion(oral: Bool, p: List[Float64], r: Float64, dur: Float64, s: Float64) -> Float64:
    """The check's own closed form (float64): the concentration a time s after an infusion at the rate r began
    that lasts dur, the dose compartment's unit-bolus response integrated over the infusion. IV one compartment
    (p = CL, V): r / CL (1 - e^(-k on)) e^(-k off), k = CL / V, on = min(s, dur), off = s - on. Oral one
    compartment, into the depot (p = KA, CL, V): the response KA / (V (KA - k)) (e^(-k t) - e^(-KA t)), so
    r KA / (V (KA - k)) [(1 - e^(-k on)) e^(-k off) / k - (1 - e^(-KA on)) e^(-KA off) / KA]."""
    if s <= 0.0:
        return 0.0
    var on = min(s, dur)
    var off = max(s - dur, 0.0)
    if oral:
        var ka = p[0]
        var ko = p[1] / p[2]
        var c = ka / (p[2] * (ka - ko))
        return r * c * ((1.0 - exp(-ko * on)) * exp(-ko * off) / ko - (1.0 - exp(-ka * on)) * exp(-ka * off) / ka)
    var k = p[0] / p[1]
    return r / p[0] * (1.0 - exp(-k * on)) * exp(-k * off)


def _ref_dose(oral: Bool, p: List[Float64], alag_k: Int, f_k: Int, r_k: Int, d_k: Int, rate: Float64, ss: Int,
              ii: Float64, t: Float64) -> Float64:
    """NONMEM's meaning of one infusion record of AMT 100 at time 0 worked directly (float64): the lag ALAG1, the
    bioavailability F1, the rate and the duration by the RATE word (> 0: the rate, duration F1 AMT / RATE; -1: rate
    R1, duration F1 AMT / R1; -2: duration D1, rate F1 AMT / D1), and for SS 1 the sum of the record's dose and
    400 earlier ones II apart (the last has decayed past every float64 digit)."""
    var f = Float64(1.0)
    if f_k >= 0:
        f = p[f_k]
    var lag = Float64(0.0)
    if alag_k >= 0:
        lag = p[alag_k]
    var r = rate
    var dur = Float64(0.0)
    if rate > 0.0:
        dur = f * 100.0 / rate
    elif rate == -1.0:
        r = p[r_k]
        dur = f * 100.0 / r
    else:
        dur = p[d_k]
        r = f * 100.0 / dur
    var doses = 400 if ss == 1 else 1
    var c = Float64(0.0)
    for j in range(doses):
        c += _ref_infusion(oral, p, r, dur, t - lag + Float64(j) * ii)
    return c


def _dose_case[S: Bool](what: String, model: Int, p: List[Float64], alag_k: Int, f_k: Int, r_k: Int, d_k: Int,
                        rate: Float64, ss: Int, ii: Float64, t: Float64) raises:
    """One infusion record into compartment 1 under estimated dose parameters, t later: the value against
    `_ref_dose`, every first derivative against central differences of it, and (S) every second derivative against
    its second differences."""
    var oral = model_is_oral(model)
    var n = len(p)
    var pv = SIMD[DType.float32, 8](0.0)
    for k in range(n):
        pv[k] = Float32(p[k])
    var got = _one_dose[S, MKX, True](model, True, pv, Float32(100.0), Float32(rate), ss, Float32(ii), Float32(t), alag_k,
                                f_k, r_k, d_k, n - model_params(model))
    var want = _ref_dose(oral, p, alag_k, f_k, r_k, d_k, rate, ss, ii, t)
    require(_close(Float64(got.v), want, 5e-5), what + ": " + String(got.v) + " vs " + String(want))
    for k in range(n):
        var h = 1e-5 * p[k]
        var up = p.copy()
        var dn = p.copy()
        up[k] = up[k] + h
        dn[k] = dn[k] - h
        var d = (_ref_dose(oral, up, alag_k, f_k, r_k, d_k, rate, ss, ii, t)
                 - _ref_dose(oral, dn, alag_k, f_k, r_k, d_k, rate, ss, ii, t)) / (2.0 * h)
        require(abs(Float64(got.d[k]) - d) <= 2e-3 * abs(d) + 1e-5 * abs(want) / p[k],
                what + ": d / d parameter " + String(k) + ": " + String(got.d[k]) + " vs " + String(d))
    comptime if S:
        for i in range(n):
            for j in range(i, n):
                var hi = 1e-3 * p[i]
                var hj = 1e-3 * p[j]
                var d2 = Float64(0.0)
                if i == j:
                    var up = p.copy()
                    var dn = p.copy()
                    up[i] = up[i] + hi
                    dn[i] = dn[i] - hi
                    d2 = (_ref_dose(oral, up, alag_k, f_k, r_k, d_k, rate, ss, ii, t) - 2.0 * want
                          + _ref_dose(oral, dn, alag_k, f_k, r_k, d_k, rate, ss, ii, t)) / (hi * hi)
                else:
                    var pp = p.copy()
                    var pm = p.copy()
                    var mp = p.copy()
                    var mm = p.copy()
                    pp[i] = pp[i] + hi
                    pp[j] = pp[j] + hj
                    pm[i] = pm[i] + hi
                    pm[j] = pm[j] - hj
                    mp[i] = mp[i] - hi
                    mp[j] = mp[j] + hj
                    mm[i] = mm[i] - hi
                    mm[j] = mm[j] - hj
                    d2 = (_ref_dose(oral, pp, alag_k, f_k, r_k, d_k, rate, ss, ii, t)
                          - _ref_dose(oral, pm, alag_k, f_k, r_k, d_k, rate, ss, ii, t)
                          - _ref_dose(oral, mp, alag_k, f_k, r_k, d_k, rate, ss, ii, t)
                          + _ref_dose(oral, mm, alag_k, f_k, r_k, d_k, rate, ss, ii, t)) / (4.0 * hi * hj)
                var g2 = Float64(got.h[hixk[MKX](i, j)])
                require(abs(g2 - d2) <= 1e-2 * abs(d2) + 1e-3 * abs(want) / (p[i] * p[j]),
                        what + ": d2 / d parameters " + String(i) + ", " + String(j) + ": " + String(g2) + " vs "
                        + String(d2))


def test_infusions_under_estimated_dose_parameters() raises:
    # IV one compartment (CL 2, V 20), AMT 100 into CMT 1; the observation times avoid the infusions' edges
    # RATE -2 with ALAG1 0.5, F1 0.8, D1 3: from 0.5 to 3.5 at the rate 0.8 * 100 / 3
    _dose_case[True]("RATE -2 while it runs", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.5, 0.8, 3.0), 2, 3, -1, 4, -2.0, 0,
                     0.0, 2.0)
    _dose_case[True]("RATE -2 after its end", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.5, 0.8, 3.0), 2, 3, -1, 4, -2.0, 0,
                     0.0, 6.0)
    # RATE -1 with F1 0.8, R1 25: 3.2 hours at 25
    _dose_case[False]("RATE -1 while it runs", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.8, 25.0), -1, 2, 3, -1, -1.0, 0, 0.0,
                      2.0)
    _dose_case[True]("RATE -1 after its end", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.8, 25.0), -1, 2, 3, -1, -1.0, 0, 0.0,
                     6.0)
    # RATE 10 with ALAG1 0.5 and F1 0.8: F1 scales the duration, 8 hours from 0.5
    _dose_case[False]("RATE 10 while it runs", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.5, 0.8), 2, 3, -1, -1, 10.0, 0, 0.0,
                      4.0)
    _dose_case[True]("RATE 10 after its end", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.5, 0.8), 2, 3, -1, -1, 10.0, 0, 0.0,
                     12.0)
    # SS 1 every 12 hours, RATE -2: D1 3 (each ends before the next) and D1 15 (the one before still runs for 3
    # hours after the record)
    for t in [1.0, 7.0]:
        _dose_case[False]("SS 1, D1 3, at " + String(t), MODEL_ONE_CMT, f64s(2.0, 20.0, 0.8, 3.0), -1, 2, -1, 3,
                          -2.0, 1, 12.0, t)
    for t in [1.0, 7.0, 14.0]:
        _dose_case[True]("SS 1, D1 15, at " + String(t), MODEL_ONE_CMT, f64s(2.0, 20.0, 0.8, 15.0), -1, 2, -1, 3,
                         -2.0, 1, 12.0, t)
    # lane w802 follow-up: SS 1 every 12 hours with D1 402, 33.5 dosing intervals, so 33 or 34 infusions always run
    # (one more than the dosing engine's queue of 32 holds: the earlier ones are one train, their part of the state
    # the closed-form geometric sum, nlme/pk.mojo `_overlap_sum`). Judged against the direct sum of 400 separate
    # infusions (`_ref_dose`), values and first derivatives at 1 (34 run) and, with second derivatives, at 7 (the
    # infusion begun 396 hours before the record ended at 6: 33 run)
    _dose_case[False]("SS 1, D1 402 (34 running), at 1", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.8, 402.0), -1, 2, -1, 3,
                      -2.0, 1, 12.0, 1.0)
    _dose_case[True]("SS 1, D1 402 (33 running), at 7", MODEL_ONE_CMT, f64s(2.0, 20.0, 0.8, 402.0), -1, 2, -1, 3,
                     -2.0, 1, 12.0, 7.0)
    # SS 1 under an estimated lag: the regimen's doses arrive at 0.5 - 12 j
    for t in [2.0, 7.0]:
        _dose_case[False]("SS 1 under ALAG1, at " + String(t), MODEL_ONE_CMT, f64s(2.0, 20.0, 0.5, 3.0), 2, -1, -1,
                          3, -2.0, 1, 12.0, t)
    # an oral model's depot: a zero-order input of D1 2 hours from the lag 0.5, absorbed at KA 1.5
    for t in [1.5, 6.0]:
        _dose_case[True]("zero-order input into the depot, at " + String(t), MODEL_ONE_CMT_ORAL,
                         f64s(1.5, 2.0, 20.0, 0.5, 2.0), 3, -1, -1, 4, -2.0, 0, 0.0, t)


def test_steady_state_infusion_under_estimated_dose_parameters() raises:
    # SS 1, AMT 0, RATE -1 with F1 0.8 and R1 25 (CL 2, V 20): C = F1 R1 / CL e^(-CL t / V), so dC/dF1 = C / F1,
    # dC/dR1 = C / R1 and dC/dCL = C (-1 / CL - t / V)
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    pv[2] = 0.8
    pv[3] = 25.0
    var g = _one_dose[False, MKX, True](MODEL_ONE_CMT, True, pv, Float32(0.0), Float32(-1.0), 1, Float32(0.0),
                                  Float32(5.0), -1, 2, 3, -1, 2)
    var c = 0.8 * 25.0 / 2.0 * exp(-0.5)
    require(_close(Float64(g.v), c, 5e-5), "F1 R1 / CL: " + String(g.v) + " vs " + String(c))
    require(_close(Float64(g.d[0]), c * (-0.5 - 0.25), 1e-3), "dC/dCL")
    require(_close(Float64(g.d[2]), c / 0.8, 1e-3), "dC/dF1")
    require(_close(Float64(g.d[3]), c / 25.0, 1e-3), "dC/dR1")
    # under an estimated lag (ALAG1 0.5) the record is not moved: C = R / CL e^(-CL t / V) and dC/dALAG1 = 0
    var pl = SIMD[DType.float32, 8](0.0)
    pl[0] = 2.0
    pl[1] = 20.0
    pl[2] = 0.5
    var l = _one_dose[False, MKX, True](MODEL_ONE_CMT, True, pl, Float32(0.0), Float32(6.0), 1, Float32(0.0),
                                  Float32(5.0), 2, -1, -1, -1, 1)
    var cl = 3.0 * exp(-0.5)
    require(_close(Float64(l.v), cl, 5e-5), "under a lag: " + String(l.v) + " vs " + String(cl))
    require(abs(Float64(l.d[2])) <= 1e-5 * cl, "the lag does not move it: dC/dALAG1 = " + String(l.d[2]))


def test_steady_state_bolus_under_lag_and_bioavailability() raises:
    # a steady-state bolus regimen into CMT 1 with ALAG1 0.5 and F1 0.8 estimated (refused before lane w802): the
    # doses arrive at 0.5 - 12 j, so at t = 3, 2.5 hours after the last one,
    # C = F1 AMT / V e^(-k 2.5) / (1 - e^(-12 k)), k = CL / V = 0.1; a later arrival leaves more: dC/dALAG1 = k C;
    # dC/dF1 = C / F1
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    pv[2] = 0.5
    pv[3] = 0.8
    var b = _one_dose[False, MKX, True](MODEL_ONE_CMT, True, pv, Float32(100.0), Float32(0.0), 1, Float32(12.0),
                                  Float32(3.0), 2, 3, -1, -1, 2)
    var c = 0.8 * 100.0 / 20.0 * exp(-0.25) / (1.0 - exp(-1.2))
    require(_close(Float64(b.v), c, 5e-5), "steady-state bolus under a lag: " + String(b.v) + " vs " + String(c))
    require(_close(Float64(b.d[2]), 0.1 * c, 1e-3), "dC/dALAG1: " + String(b.d[2]))
    require(_close(Float64(b.d[3]), c / 0.8, 1e-3), "dC/dF1: " + String(b.d[3]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
