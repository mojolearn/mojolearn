# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The nonlinear mixed-effects family on the host column (lane nlme-1, 2026-11-29; nlme/, the same bodies the
device kernels run one thread per subject).

    the catalogue: the one-compartment bolus jet against its float64 closed form, first and second derivatives;
        steady state (bolus and infusion) against the explicit sum of 200 past doses; the two-compartment and
        oral unit responses at time 0
    the records: an unsorted two-subject file is sorted by (ID, TIME) with ties in input order and grouped; a
        reset (EVID 3) starts the dose sum; a modelled rate is refused by name
    the gradients: FO (additive), FOCE (combined), FOCEI (proportional) and FOCEI with a full OMEGA block, the
        exact dOFV/dphi against central differences of the OFV (the test's oracle; no runtime path differences)
    the theory: FOCE and FOCEI are the same objective under additive error; FO tends to FOCE as OMEGA vanishes
    recovery: 40 subjects simulated by the family from a fixed seed at known THETA, OMEGA, SIGMA; FOCEI from a
        perturbed start recovers them within the stated tolerances, with finite standard errors; FOCE and FO
        descend from the same start; the CWRES at the FOCEI estimate have mean near 0 and variance near 1
"""
from std.math import exp, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, gradient_case, f64s
from nlme.layout import (
    MQ, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, ERROR_ADDITIVE,
    ERROR_PROPORTIONAL, ERROR_COMBINED, DG_STRIDE, DG_CWRES, RI_STRIDE, RI_RESET,
)
from nlme.jet import Jet
from nlme.pk import pk_modes, pk_dose
from nlme.records import NlmeRecordInput, nlme_records
from nlme.settings import NlmeSettings, nlme_request
from nlme.driver import _phi32
from nlme.host_backend import NlmeHost
from nlme.host_column import NlmeHostColumn


def _close(a: Float64, b: Float64, rel: Float64) -> Bool:
    return abs(a - b) <= rel * max(abs(b), Float64(1e-30))


def test_one_compartment_bolus_jet() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    var m = pk_modes[True](MODEL_ONE_CMT, False, pv)
    var f = pk_dose[True](m, Float32(100.0), Float32(0.0), Float32(3.0), False, Float32(0.0))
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


def _single_infusion(t: Float64) -> Float64:
    # rate 50 for 2 time units, k = 0.1, V = 20
    var k = Float64(0.1)
    if t <= 2.0:
        return 50.0 / (k * 20.0) * (1.0 - exp(-k * t))
    return 50.0 / (k * 20.0) * (1.0 - exp(-k * 2.0)) * exp(-k * (t - 2.0))


def test_steady_state_is_the_sum_of_past_doses() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 20.0
    var m = pk_modes[False](MODEL_ONE_CMT, False, pv)
    for tau in [1.0, 3.0, 11.0]:
        var b = pk_dose[False](m, Float32(100.0), Float32(0.0), Float32(tau), True, Float32(12.0)).v
        var s = Float64(0.0)
        for n in range(200):
            s += _single_bolus(Float64(tau) + 12.0 * Float64(n))
        require(_close(Float64(b), s, 1e-5), "steady-state bolus at " + String(tau))
        var i = pk_dose[False](m, Float32(100.0), Float32(50.0), Float32(tau), True, Float32(12.0)).v
        var si = Float64(0.0)
        for n in range(200):
            si += _single_infusion(Float64(tau) + 12.0 * Float64(n))
        require(_close(Float64(i), si, 1e-5), "steady-state infusion at " + String(tau))


def test_unit_responses_at_time_zero() raises:
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = 2.0
    pv[1] = 10.0
    pv[2] = 3.0
    pv[3] = 30.0
    var m = pk_modes[False](MODEL_TWO_CMT, False, pv)
    var c0 = pk_dose[False](m, Float32(100.0), Float32(0.0), Float32(0.0), False, Float32(0.0)).v
    require(_close(Float64(c0), 10.0, 1e-5), "two compartments: C(0) = D / V1, got " + String(c0))
    var po = SIMD[DType.float32, 8](0.0)
    po[0] = 1.5
    po[1] = 2.0
    po[2] = 20.0
    var mo = pk_modes[False](MODEL_ONE_CMT_ORAL, True, po)
    var o0 = pk_dose[False](mo, Float32(100.0), Float32(0.0), Float32(0.0), False, Float32(0.0)).v
    require(abs(Float64(o0)) < 1e-5, "oral: C(0) = 0, got " + String(o0))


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
    require(Int(rec.ri[2 * RI_STRIDE + RI_RESET]) == 1, "the observation after the reset sums from the reset")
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
    return Float64(be.evaluate(_phi32(req.phi), False)[0])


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
    var ofv0 = Float64(probe.evaluate(_phi32(start.phi), False)[0])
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
        var f0 = Float64(pr.evaluate(_phi32(st.phi), False)[0])
        var rm = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), st)
        require(rm.ofv < f0, "method " + String(method) + " did not descend")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
