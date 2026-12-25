# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What published NONMEM / nlmixr2 fits need beyond the catalogue's first form (lane pmx-gaps-2, 2026-11-29), on
the host column. The fixtures are the family's own synthetic population (checks/native_tests/nlme_cases.mojo),
simulated by the family from a fixed seed: no published data set.

    THETA bounds and fixed parameters (nlme/bounds.mojo): the map's transforms against their closed forms and their
        inverses; dOFV/dx against central differences of the OFV through the map; an unbounded, unfixed request is
        not mapped (the fit runs the code it ran); a fixed THETA keeps its value exactly, has a NaN standard error
        and leaves the covariance step and the parameter count; an upper bound below the unbounded estimate holds
        the estimate inside; the refusals (initial value outside its bounds, SAEM with bounds, a partly fixed full
        OMEGA block, everything fixed)
    lane w802: an infusion into the depot under an estimated lag and bioavailability against its closed form; the
        exact gradient of the objective with R1 or D1 estimated (RATE -1 / RATE -2 doses) against central
        differences, by FOCEI and by Laplace; what is still refused (SS 2 under an estimated lag; a RATE -2 record
        in a model without D1)
"""
from std.math import exp, log, sqrt
from std.testing import TestSuite
from checks.numerics import identical_log64
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, f64s, gradient_case
from nlme.layout import (
    MK, MK3, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL, MODEL_ONE_CMT_RATE, MODEL_ONE_CMT_ORAL_RATE, MODEL_TWO_CMT_RATE, MODEL_TWO_CMT_ORAL_RATE,
    MODEL_THREE_CMT_RATE, MODEL_THREE_CMT_ORAL_RATE, MODEL_ONE_CMT_KCL, MODEL_ONE_CMT_ORAL_KCL, METHOD_FOCEI,
    METHOD_SAEM, ERROR_PROPORTIONAL, METHOD_FO, METHOD_FOCE, METHOD_LAPLACE, ERROR_COMBINED, ERROR_COMBINED1, MKX,
    SP_EXT, SP_ALAG_K, SP_F_K, SP_R_K, SP_D_K, DG_STRIDE, DG_PRED, NLME_OBJ_BOTH,
)
from nlme.records import NlmeRecordInput, NlmeRecords, nlme_records
from nlme.arith import is_over32
from nlme.pk import hd_modes, HNM
from nlme.hd import HW
from nlme.spec import spec_read, subject_params, NF, NI
from nlme.subject import resid_var
from nlme.bounds import (
    NlmeFree, FREE_IDENTITY, FREE_FIXED, FREE_LOWER, FREE_UPPER, FREE_BOTH, nlme_free_x, nlme_free_phi,
    nlme_free_chain,
)
from nlme.settings import NlmeSettings, nlme_request
from nlme.driver import _phi32, nlme_sum_ofv
from nlme.host_backend import NlmeHost
from nlme.host_column import NlmeHostColumn
from nlme.column_route import nlme_dose_x


def _finite(x: Float64) -> Bool:
    return (x - x) == Float64(0.0)


def _map4() -> NlmeFree:
    """Four entries: a log THETA in (1, 5), a covariate THETA above -0.5, one below 2, one fixed."""
    var fr = NlmeFree()
    fr.mapped = True
    fr.p = 4
    fr.code = [FREE_BOTH, FREE_LOWER, FREE_UPPER, FREE_FIXED]
    fr.lo = [1.0, -0.5, 0.0, 0.0]
    fr.hi = [5.0, 0.0, 2.0, 0.0]
    fr.log_out = [True, False, False, False]
    fr.hold = [log(Float64(2.0)), 0.25, 1.5, 0.7]
    fr.idx = [0, 1, 2]
    return fr^


def test_bounds_map_transforms() raises:
    var fr = _map4()
    var x = nlme_free_x(fr, fr.hold)
    require(len(x) == 3, "three free coordinates")
    # closed forms of the inverse: logit((2 - 1) / (5 - 1)), log(0.25 + 0.5), log(2 - 1.5)
    require(abs(x[0] - log(Float64(1.0) / Float64(3.0))) < 1e-12, "both bounds: x " + String(x[0]))
    require(abs(x[1] - log(Float64(0.75))) < 1e-12, "lower bound: x " + String(x[1]))
    require(abs(x[2] - log(Float64(0.5))) < 1e-12, "upper bound: x " + String(x[2]))
    var phi = nlme_free_phi(fr, x)
    for i in range(4):
        require(abs(phi[i] - fr.hold[i]) < 1e-12, "round trip of entry " + String(i))
    require(phi[3] == 0.7, "a fixed entry is held exactly")
    # far outside: the values stay inside their bounds
    var big: List[Float64] = [40.0, -40.0, 40.0]
    var pb = nlme_free_phi(fr, big)
    # phi is log(v) with v = 1 + 4 logistic(40), which rounds to 5: compare in the log domain with the product's own
    # log (exp(log 5) in the host libm can come back one ulp above 5, which is the check's rounding, not the bound's)
    require(pb[0] <= identical_log64(5.0) and pb[0] > identical_log64(4.99), "upper side of (1, 5): " + String(pb[0]))
    # -0.5 + exp(-40) rounds to -0.5 in float64: the bound is reached, never crossed
    require(pb[1] >= -0.5 and pb[1] < -0.49, "the lower bound holds: " + String(pb[1]))
    require(pb[2] < 2.0 and pb[2] > -1e30, "the upper bound holds")
    # the chain rule against central differences of phi(x)
    var gphi: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var g = List[Float64](length=3, fill=Float64(0.0))
    nlme_free_chain(fr, x, gphi, g)
    for j in range(3):
        var up = x.copy()
        var dn = x.copy()
        up[j] = up[j] + 1e-6
        dn[j] = dn[j] - 1e-6
        var fd = (nlme_free_phi(fr, up)[fr.idx[j]] - nlme_free_phi(fr, dn)[fr.idx[j]]) / 2e-6
        require(abs(fd - g[j]) < 1e-6 * max(Float64(1.0), abs(g[j])), "dphi/dx of " + String(j) + ": " + String(g[j])
                + " vs " + String(fd))


def test_unbounded_request_is_not_mapped() raises:
    var st = one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL)
    # (0, init) and (0, init, None) are a typical value's natural bound: no map
    st.theta_has_lo[0] = True
    st.theta_lo[0] = 0.0
    var req = nlme_request(st)
    require(not req.free.mapped and len(req.free.idx) == 0, "no map without a bound or a FIX")
    st.theta_has_hi[1] = True
    st.theta_hi[1] = 100.0
    var b = nlme_request(st)
    require(b.free.mapped and b.free.code[1] == FREE_BOTH and b.free.lo[1] == 0.0 and len(b.free.idx) == b.sh.p,
            "an upper bound maps its THETA")


def _population(n: Int) raises -> Population:
    var truth = nlme_request(one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var pop = Population(n, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT, False), truth.sh.q, truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(11))
    return pop^


def _start() -> NlmeSettings:
    var st = one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.theta = f64s(2.6, 16.0)
    st.omega = f64s(0.15, 0.1)
    st.sigma = f64s(0.02)
    st.cov_init[0] = 0.75
    st.max_iter = 60
    return st^


def test_fixed_parameters_held() raises:
    var pop = _population(24)
    var st = _start()
    # the weight exponent fixed at its allometric 0.75 and OMEGA_V fixed
    st.cov_fixed[0] = True
    st.omega_fixed[1] = True
    var req = nlme_request(st)
    require(req.free.mapped and req.free.n_free() == req.sh.p - 2, "two entries held")
    var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), req)
    require(res.status <= 3 and _finite(res.ofv), "the fit ran")
    # rep: CL, V, exponent, OMEGA_CL, OMEGA_V, SIGMA
    require(res.rep[2] == 0.75, "the fixed exponent is held exactly: " + String(res.rep[2]))
    require(abs(res.rep[4] - 0.1) < 1e-12, "OMEGA_V is held: " + String(res.rep[4]))
    require(res.n_est == req.sh.p - 2, "the parameter count leaves the fixed ones out")
    if res.cov_ok:
        require(not _finite(res.se[2]) and not _finite(res.se[4]), "a fixed parameter has no standard error")
        require(_finite(res.se[0]) and res.se[0] > 0.0, "a free parameter has one")
        require(len(res.eig) == req.sh.p - 2, "eigenvalues of the free parameters only")
    # the free parameters still descend from the start
    var probe = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var ofv0 = nlme_sum_ofv(probe.evaluate(_phi32(req.phi), False))
    require(res.ofv < ofv0, "the free parameters descend")


def test_upper_bound_holds_the_estimate() raises:
    var pop = _population(24)
    var st = _start()
    # V's true value is 20: an upper bound of 17 holds the estimate below it
    st.theta_has_hi[1] = True
    st.theta_hi[1] = 17.0
    var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), nlme_request(st))
    require(_finite(res.ofv), "the fit ran")
    require(res.rep[1] < 17.0 and res.rep[1] > 14.0, "V inside its bound: " + String(res.rep[1]))


def _refused(st: NlmeSettings, needle: String) raises:
    try:
        _ = nlme_request(st)
    except error:
        require(needle in String(error), "the refusal names " + needle + ": " + String(error))
        return
    raise Error("not refused: " + needle)


def test_bounds_refusals() raises:
    var a = _start()
    a.theta_has_lo[0] = True
    a.theta_lo[0] = 3.0
    _refused(a, "above its lower bound")
    var b = _start()
    b.cov_has_hi[0] = True
    b.cov_hi[0] = 0.5
    _refused(b, "below its upper bound")
    var c = _start()
    c.theta_fixed[0] = True
    c.method = METHOD_SAEM
    _refused(c, "method='saem'")
    var d = _start()
    d.omega_full = True
    d.omega = f64s(0.15, 0.01, 0.01, 0.1)
    d.omega_fixed[0] = True
    _refused(d, "fixed whole")
    var e = _start()
    e.theta_fixed[0] = True
    e.theta_fixed[1] = True
    e.cov_fixed[0] = True
    e.omega_block_fixed = True
    e.sigma_fixed[0] = True
    _refused(e, "nothing is left to estimate")


# ---- item 2: the rate-constant parameterisations ---------------------------------------------------------------


def _response[K: Int](model: Int, depot: Bool, pv: SIMD[DType.float32, 8], t: Float32) -> Float64:
    """The unit-bolus central response sum_i A_i exp(-l_i t) of the modes (float64 sum of the float32 modes)."""
    # lane nlme-passes-1: the one catalogue's modes over the value-only number (parameter k at seed word 8 k)
    var w = List[Float32](length=(8 + 2 * HNM) * HW, fill=Float32(0.0))
    var sd = NF(unsafe_from_address=Int(w.unsafe_ptr()))
    for k in range(8):
        sd[k * HW] = pv[k]
    var pa = sd + 8 * HW
    var pl = pa + HNM * HW
    var n = hd_modes[0](model, depot, sd, pa, pl)
    var c = Float64(0.0)
    for i in range(n):
        c += Float64(pa[i * HW]) * exp(-Float64(pl[i * HW]) * Float64(t))
    _ = w^
    return c


def _same_response[K: Int](clr: Int, rate: Int, depot: Bool, pc: SIMD[DType.float32, 8],
                           pr: SIMD[DType.float32, 8], what: String) raises:
    var times: List[Float32] = [0.25, 1.0, 3.0, 9.0, 24.0]
    for i in range(len(times)):
        var a = _response[K](clr, depot, pc, times[i])
        var b = _response[K](rate, depot, pr, times[i])
        require(abs(a - b) <= 2e-5 * max(abs(a), Float64(1e-6)), what + " at t " + String(times[i]) + ": "
                + String(a) + " vs " + String(b))


def test_rate_forms_match_the_clearance_forms() raises:
    # one compartment: CL 2, V 20 -> K 0.1; oral KA 1.3
    var c1 = SIMD[DType.float32, 8](2.0, 20.0, 0, 0, 0, 0, 0, 0)
    _same_response[MK](MODEL_ONE_CMT, MODEL_ONE_CMT_RATE, False, c1,
                       SIMD[DType.float32, 8](0.1, 20.0, 0, 0, 0, 0, 0, 0), "K, V")
    _same_response[MK](MODEL_ONE_CMT, MODEL_ONE_CMT_KCL, False, c1,
                       SIMD[DType.float32, 8](0.1, 2.0, 0, 0, 0, 0, 0, 0), "K, CL")
    var o1 = SIMD[DType.float32, 8](1.3, 2.0, 20.0, 0, 0, 0, 0, 0)
    for dep in [True, False]:
        _same_response[MK](MODEL_ONE_CMT_ORAL, MODEL_ONE_CMT_ORAL_RATE, dep, o1,
                           SIMD[DType.float32, 8](1.3, 0.1, 20.0, 0, 0, 0, 0, 0), "KA, K, V")
        _same_response[MK](MODEL_ONE_CMT_ORAL, MODEL_ONE_CMT_ORAL_KCL, dep, o1,
                           SIMD[DType.float32, 8](1.3, 0.1, 2.0, 0, 0, 0, 0, 0), "KA, K, CL")
    # two compartments: CL 2, V1 10, Q 3, V2 30 -> K 0.2, K12 0.3, K21 0.1
    var c2 = SIMD[DType.float32, 8](2.0, 10.0, 3.0, 30.0, 0, 0, 0, 0)
    _same_response[MK](MODEL_TWO_CMT, MODEL_TWO_CMT_RATE, False, c2,
                       SIMD[DType.float32, 8](0.2, 10.0, 0.3, 0.1, 0, 0, 0, 0), "K, V1, K12, K21")
    var o2 = SIMD[DType.float32, 8](1.5, 2.0, 10.0, 3.0, 30.0, 0, 0, 0)
    for dep in [True, False]:
        _same_response[MK](MODEL_TWO_CMT_ORAL, MODEL_TWO_CMT_ORAL_RATE, dep, o2,
                           SIMD[DType.float32, 8](1.5, 0.2, 10.0, 0.3, 0.1, 0, 0, 0), "KA, K, V1, K12, K21")
    # three compartments: CL 2, V1 10, Q2 3, V2 30, Q3 0.5, V3 50 -> K 0.2, K12 0.3, K21 0.1, K13 0.05, K31 0.01
    var c3 = SIMD[DType.float32, 8](2.0, 10.0, 3.0, 30.0, 0.5, 50.0, 0, 0)
    _same_response[MK3](MODEL_THREE_CMT, MODEL_THREE_CMT_RATE, False, c3,
                        SIMD[DType.float32, 8](0.2, 10.0, 0.3, 0.1, 0.05, 0.01, 0, 0), "three, rate")
    var o3 = SIMD[DType.float32, 8](1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0, 0)
    for dep in [True, False]:
        _same_response[MK3](MODEL_THREE_CMT_ORAL, MODEL_THREE_CMT_ORAL_RATE, dep, o3,
                            SIMD[DType.float32, 8](1.5, 0.2, 10.0, 0.3, 0.1, 0.05, 0.01, 0), "three oral, rate")


def _rate_settings() -> NlmeSettings:
    """`one_cmt_settings` in the rate form (K, V): K = CL / V = 0.1, the weight effect on K."""
    var st = one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.model = MODEL_ONE_CMT_RATE
    st.theta = f64s(0.1, 20.0)
    return st^


def test_rate_form_objective_and_gradient() raises:
    var pop = _population(12)
    # (CL, V) with etas on both against (K, V) at K = CL / V with no eta on V: the same model when V has none
    var a = one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL)
    a.eta_of[1] = -1
    a.q = 1
    a.omega = f64s(0.09)
    a.c = 0
    var b = _rate_settings()
    b.eta_of[1] = -1
    b.q = 1
    b.omega = f64s(0.09)
    b.c = 0
    var ra = nlme_request(a)
    var rb = nlme_request(b)
    var ha = NlmeHost(ra.spec.copy(), ra.fs.copy(), pop.records(MODEL_ONE_CMT, True), ra.sh.q, ra.sh.p)
    var hb = NlmeHost(rb.spec.copy(), rb.fs.copy(), pop.records(MODEL_ONE_CMT_RATE, True), rb.sh.q, rb.sh.p)
    var fa = nlme_sum_ofv(ha.evaluate(_phi32(ra.phi), False))
    var fb = nlme_sum_ofv(hb.evaluate(_phi32(rb.phi), False))
    require(abs(fa - fb) <= 1e-4 * max(Float64(1.0), abs(fa)), "the same OFV: " + String(fa) + " vs " + String(fb))
    # the rate form's exact gradient against differences of its OFV
    var g = nlme_request(_rate_settings())
    var hg = NlmeHost(g.spec.copy(), g.fs.copy(), pop.records(MODEL_ONE_CMT_RATE, True), g.sh.q, g.sh.p)
    gradient_case(hg, g, 1e-2, 5e-2, "FOCEI, (K, V)")


# ---- items 4 and 5: the extended width (ALAG1, F1; the combined error whose sds add) ------------------------------


def _oral_dose_settings(method: Int, error: Int) -> NlmeSettings:
    """One compartment oral (KA 1.2, CL 2, V 20) with ALAG1 0.4 and F1 0.8 estimated, exponential etas on CL and
    ALAG1 (eta order CL, ALAG1), no covariate."""
    var st = NlmeSettings(MODEL_ONE_CMT_ORAL, method, error)
    st.dose_alag = True
    st.dose_f = True
    st.theta = f64s(1.2, 2.0, 20.0, 0.4, 0.8)
    st.eta_of[1] = 0
    st.eta_of[3] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    if error == ERROR_PROPORTIONAL:
        st.sigma = f64s(0.01)
    else:
        st.sigma = f64s(0.01, 0.01)
    st.max_iter = 40
    st.tol = 1e-7
    return st^


def _oral_population(n: Int) raises -> Population:
    """Depot doses (CMT 1) of 100 at time 0, the family's observation times."""
    return Population(n, Float32(100.0), Float32(0.0), Float32(1.0))


def test_lag_and_bioavailability_against_the_closed_form() raises:
    var req = nlme_request(_oral_dose_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    require(req.spec[SP_EXT] == Int32(1) and req.spec[SP_ALAG_K] == Int32(3) and req.spec[SP_F_K] == Int32(4),
            "the extended width's words")
    var pop = _oral_population(2)
    var be = NlmeHost[MKX](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT_ORAL, False), req.sh.q,
                           req.sh.p)
    var dg = be.diagnostics(_phi32(req.phi), False, False)
    var ka = Float64(1.2)
    var k = Float64(2.0) / Float64(20.0)
    var c0 = Float64(0.8) * Float64(100.0) * ka / (Float64(20.0) * (ka - k))
    var times: List[Float64] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    for j in range(len(times)):
        var tt = times[j] - Float64(0.4)
        var want = c0 * (exp(-k * tt) - exp(-ka * tt))
        var got = Float64(dg[(1 + j) * DG_STRIDE + DG_PRED])
        require(abs(got - want) <= 1e-5 * want, "PRED at " + String(times[j]) + ": " + String(got) + " vs "
                + String(want))
    # the dose record itself and the time before the lag predict 0
    require(dg[DG_PRED] == Float32(0.0), "nothing before the lagged dose")


def _early_lag(method: Int) -> NlmeSettings:
    """`_oral_dose_settings` with ALAG1 0.1 (fix-native-rest, 2026-12-04): the OFV is differentiable only where no
    observation sits at a subject's lag time. With ALAG1 0.4 and the eta's sd 0.2 the 0.5 h observation falls
    before the lag at eta_ALAG > log 1.25 (1.1 sd): its prediction is 0, the proportional residual variance 0, so
    l(eta) has a kink there and eta-hat can sit on it; the FOCEI gradient (39.57) and the central differences
    (35.97) then measure different one-sided slopes. At 0.1 the lag reaches 0.5 h only at eta = log 5, 8 sd out."""
    var st = _oral_dose_settings(method, ERROR_PROPORTIONAL)
    st.theta[3] = 0.1
    return st^


def test_lag_and_bioavailability_gradients() raises:
    var truth = nlme_request(_early_lag(METHOD_FOCEI))
    var pop = _oral_population(12)
    var sim = NlmeHost[MKX](truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT_ORAL, False), truth.sh.q,
                            truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(17))
    var methods: List[Int] = [METHOD_FOCEI]
    methods.append(METHOD_LAPLACE)
    for method in methods:
        var req = nlme_request(_early_lag(method))
        var be = NlmeHost[MKX](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT_ORAL, True), req.sh.q,
                               req.sh.p)
        gradient_case(be, req, 1e-2, 5e-2, "ALAG1 and F1, method " + String(method))


def test_combined1_gradients() raises:
    var pop = _population(12)
    var methods: List[Int] = [METHOD_FO, METHOD_FOCE, METHOD_FOCEI]
    methods.append(METHOD_LAPLACE)
    for method in methods:
        var st = one_cmt_settings(method, ERROR_COMBINED1)
        st.sigma = f64s(0.04, 0.01)
        var req = nlme_request(st)
        require(req.spec[SP_EXT] == Int32(1), "combined1 runs at the extended width")
        var be = NlmeHost[MKX](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
        gradient_case(be, req, 1e-2, 5e-2, "combined1, method " + String(method))


def test_combined1_variance() raises:
    # V = (a + b f)^2 against V = a^2 + b^2 f^2: the extended width's residual variance at one prediction
    var st = one_cmt_settings(METHOD_FOCEI, ERROR_COMBINED1)
    st.sigma = f64s(0.04, 0.01)
    var r1 = nlme_request(st)
    var s1 = spec_read[MKX](NI(unsafe_from_address=Int(r1.spec.unsafe_ptr())),
                            NF(unsafe_from_address=Int(r1.fs.unsafe_ptr())))
    var cov: List[Float32] = [60.0]
    var phi = _phi32(r1.phi)
    var par = subject_params(s1, NF(unsafe_from_address=Int(phi.unsafe_ptr())),
                             NF(unsafe_from_address=Int(cov.unsafe_ptr())))
    var f = Float32(3.0)
    var want = (Float64(0.2) + Float64(0.1) * Float64(3.0)) ** 2
    require(abs(Float64(resid_var(s1, par, f)) - want) <= 1e-5 * want, "combined1 variance "
            + String(resid_var(s1, par, f)))
    _ = phi^  # subject_params was handed their addresses
    _ = cov^
    st.error = ERROR_COMBINED
    var r2 = nlme_request(st)
    require(r2.spec[SP_EXT] == Int32(0), "combined2 stays at the first width")


def test_infusion_into_the_depot_under_lag_and_bioavailability() raises:
    # lane w802: an infusion into CMT 1 with ALAG1 and F1 estimated was refused; it is served. RATE 50 with F1 0.8
    # lasts F1 AMT / RATE = 1.6 hours from the lag 0.4, a zero-order input into the depot absorbed at KA 1.2:
    # with the response KA / (V (KA - k)) (e^(-k t) - e^(-KA t)) of a unit dose into the depot, k = CL / V,
    # C(s) = 50 KA / (V (KA - k)) [(1 - e^(-k on)) e^(-k off) / k - (1 - e^(-KA on)) e^(-KA off) / KA],
    # on = min(s, 1.6), off = s - on, s the time since the lag
    var req = nlme_request(_oral_dose_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var pop = Population(2, Float32(100.0), Float32(50.0), Float32(1.0))
    var be = NlmeHost[MKX, NLME_OBJ_BOTH, True](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT_ORAL, False), req.sh.q,
                           req.sh.p)
    var dg = be.diagnostics(_phi32(req.phi), False, False)
    var ka = Float64(1.2)
    var k = Float64(2.0) / Float64(20.0)
    var c0 = Float64(50.0) * ka / (Float64(20.0) * (ka - k))
    var times: List[Float64] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    for j in range(len(times)):
        var s = times[j] - Float64(0.4)
        var on = min(s, Float64(1.6))
        var off = s - on
        var want = c0 * ((1.0 - exp(-k * on)) * exp(-k * off) / k - (1.0 - exp(-ka * on)) * exp(-ka * off) / ka)
        var got = Float64(dg[(1 + j) * DG_STRIDE + DG_PRED])
        require(abs(got - want) <= 2e-5 * want, "PRED at " + String(times[j]) + ": " + String(got) + " vs "
                + String(want))


def _modelled_settings(method: Int, duration: Bool) -> NlmeSettings:
    """`_early_lag` (KA 1.2, CL 2, V 20, ALAG1 0.1, F1 0.8) with D1 1.5 (`duration`) or R1 60 estimated too: six
    structural parameters. A RATE -2 dose of 100 runs from 0.1 to 1.6; a RATE -1 dose lasts 0.8 * 100 / 60 = 1.33
    hours, to 1.43: no observation time (0.5, 1, 2, ...) sits on an edge for any eta the search visits."""
    var st = _early_lag(method)
    if duration:
        st.dose_d = True
        st.theta = f64s(1.2, 2.0, 20.0, 0.1, 0.8, 1.5)
    else:
        st.dose_r = True
        st.theta = f64s(1.2, 2.0, 20.0, 0.1, 0.8, 60.0)
    return st^


def test_modelled_duration_and_rate_gradients() raises:
    # lane w802: R1 and D1 are structural parameters like any other: the exact gradient of the objective in every
    # parameter (the dose parameters' among them) against central differences of the objective, by FOCEI (first
    # and second derivatives of the prediction) and by Laplace (third)
    for which in range(2):
        var duration = which == 0
        var rate = Float32(-2.0) if duration else Float32(-1.0)
        var truth = nlme_request(_modelled_settings(METHOD_FOCEI, duration))
        require(truth.spec[SP_EXT] == Int32(1) and truth.spec[SP_R_K] == Int32(-1 if duration else 5)
                and truth.spec[SP_D_K] == Int32(5 if duration else -1), "the dose parameters' words")
        var pop = Population(12, Float32(100.0), rate, Float32(1.0))
        var sim = NlmeHost[MKX, NLME_OBJ_BOTH, True](truth.spec.copy(), truth.fs.copy(),
                                                     pop.records(MODEL_ONE_CMT_ORAL, False), truth.sh.q, truth.sh.p)
        simulate_into(sim, pop, truth, UInt64(23))
        var methods: List[Int] = [METHOD_FOCEI]
        methods.append(METHOD_LAPLACE)
        for method in methods:
            var req = nlme_request(_modelled_settings(method, duration))
            var be = NlmeHost[MKX, NLME_OBJ_BOTH, True](req.spec.copy(), req.fs.copy(),
                                                        pop.records(MODEL_ONE_CMT_ORAL, True), req.sh.q, req.sh.p)
            gradient_case(be, req, 1e-2, 5e-2, ("D1" if duration else "R1") + " with ALAG1 and F1, method "
                          + String(method))


def test_dose_parameter_refusals() raises:
    # lane w802: what is left of the refusal. An SS 2 dose into CMT 1 while ALAG1 is estimated (the engine has no
    # superposed steady state under a lag time) ...
    var req = nlme_request(_oral_dose_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var ids: List[Float32] = [1.0, 1.0]
    var tm: List[Float32] = [0.0, 1.0]
    var dvv: List[Float32] = [0.0, 1.0]
    var am: List[Float32] = [100.0, 0.0]
    var ss: List[Float32] = [2.0, 0.0]
    var ii: List[Float32] = [12.0, 0.0]
    var inp = NlmeRecordInput(2, 0, MODEL_ONE_CMT_ORAL, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(am.unsafe_ptr()), 0, 0, 0, 0, Int(ss.unsafe_ptr()),
                              Int(ii.unsafe_ptr()), 0, 0)
    var text = String("")
    try:
        _ = NlmeHostColumn.fit(nlme_records(inp), req)
    except error:
        text = String(error)
    _ = ids^
    _ = tm^
    _ = dvv^
    _ = am^
    _ = ss^
    _ = ii^
    require(text.find("SS 2 dose into CMT 1") >= 0, "SS 2 under an estimated lag is refused by name: " + text)
    # ... and a RATE -2 record in a model that names no D1 (this one names ALAG1 and F1)
    var pop = Population(3, Float32(100.0), Float32(-2.0), Float32(1.0))
    var none = String("")
    try:
        _ = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT_ORAL, True), req)
    except error:
        none = String(error)
    require(none.find("D1") >= 0 and none.find("record 0") >= 0, "RATE -2 without D1 names the parameter and the "
            + "record: " + none)


def _addl_records(d_addl: Float32) raises -> NlmeRecords:
    """Two subjects of the oral one-compartment model, each a RATE -2 dose of 100 at time 0 and one observation:
    subject 7's dose alone, observed at 24; subject 9's with ADDL `d_addl` more every 12 hours, observed at 480.

    The observations are near the predictions at both durations the test evaluates (`_modelled_settings`: ka 1.2,
    k 0.1, V 20, F1 0.8, ALAG1 0.1). Past the infusion's end the concentration is
    (80 / D) ka / (V (ka - k)) (e^(k D) - 1) / k e^(-k (t - 0.1)), which at D 1.5 is 4.708 e^(-0.1 (t - 0.1)):
    0.431 at 24, and 2.05 at 480 for the 40 doses given by then; at D 400 the one infusion still runs at 24 and
    gives 0.090. Subject 7 must not be observed at 480: a single dose has left 6.8e-21 there, so the proportional
    error's (y - f)^2 / (0.01 f^2) is 2e42 for y = 1, a value no Float32 objective holds."""
    var ids: List[Float32] = [7.0, 7.0, 9.0, 9.0]
    var tm: List[Float32] = [0.0, 24.0, 0.0, 480.0]
    var dvv: List[Float32] = [0.0, 0.2, 0.0, 2.0]
    var am: List[Float32] = [100.0, 0.0, 100.0, 0.0]
    var rt: List[Float32] = [-2.0, 0.0, -2.0, 0.0]
    var ii: List[Float32] = [0.0, 0.0, 12.0, 0.0]
    var addl: List[Float32] = [0.0, 0.0, d_addl, 0.0]
    var inp = NlmeRecordInput(4, 0, MODEL_ONE_CMT_ORAL, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(am.unsafe_ptr()), 0, 0, Int(rt.unsafe_ptr()), 0, 0,
                              Int(ii.unsafe_ptr()), Int(addl.unsafe_ptr()), 0)
    var rec = nlme_records(inp)
    _ = ids^
    _ = tm^
    _ = dvv^
    _ = am^
    _ = rt^
    _ = ii^
    _ = addl^
    return rec^


def test_queue_overflow_by_a_parameter_is_named() raises:
    # lane w802 follow-up, THE OVERFLOW WORD: a modelled duration D1 of 400 hours with a dose every 12 keeps 33
    # infusions of subject 9's ADDL series running at once from hour 384, one more than the dosing engine's queue
    # holds. That is a value of the parameters, not of the data, so the records are admitted and the evaluation
    # says it: the objective's sum is +infinity (never a NaN, which would name no cause), the backend names subject
    # 9 (not subject 7, whose one infusion fits), and a fit started there is refused in words that name the subject
    # and the cause. With D1 1.5 the same records give a finite objective and name nobody.
    for method in [METHOD_FOCEI, METHOD_LAPLACE]:
        var st = _modelled_settings(method, True)
        st.theta[5] = 400.0
        var req = nlme_request(st)
        var be = NlmeHost[MKX, NLME_OBJ_BOTH, True](req.spec.copy(), req.fs.copy(), _addl_records(Float32(40.0)),
                                                    req.sh.q, req.sh.p)
        require(be.overflow_id() != be.overflow_id(), "no subject named before an evaluation")
        var sums = be.evaluate(_phi32(req.phi), False)
        require(is_over32(sums[0]), "method " + String(method) + ": the sum is the overflow word, got "
                + String(sums[0]))
        require(be.overflow_id() == 9.0, "method " + String(method) + ": subject 9 is named, got "
                + String(be.overflow_id()))
        var text = String("")
        try:
            _ = NlmeHostColumn.fit(_addl_records(Float32(40.0)), req)
        except error:
            text = String(error)
        require(text.find("subject 9's infusions overlap") >= 0 and text.find("initial estimates") >= 0
                and text.find("D1") >= 0, "method " + String(method) + ": the refusal names the subject and the "
                + "cause: " + text)
        var fine = nlme_request(_modelled_settings(method, True))
        var ok = NlmeHost[MKX, NLME_OBJ_BOTH, True](fine.spec.copy(), fine.fs.copy(), _addl_records(Float32(40.0)),
                                                    fine.sh.q, fine.sh.p)
        var good = ok.evaluate(_phi32(fine.phi), False)
        require(_finite(Float64(good[0])) and ok.overflow_id() != ok.overflow_id(), "method " + String(method)
                + ": D1 1.5 gives a finite objective and names nobody, got " + String(good[0]))


def _ss_regimen(amt: Float32) raises -> NlmeRecords:
    """One subject of the IV one-compartment model: SS 1, `amt` at RATE 1 every 12 hours, one observation at 1."""
    var ids: List[Float32] = [1.0, 1.0]
    var tm: List[Float32] = [0.0, 1.0]
    var dvv: List[Float32] = [0.0, 1.0]
    var am: List[Float32] = [amt, 0.0]
    var rt: List[Float32] = [1.0, 0.0]
    var ss: List[Float32] = [1.0, 0.0]
    var ii: List[Float32] = [12.0, 0.0]
    var inp = NlmeRecordInput(2, 0, MODEL_ONE_CMT, True, Int(ids.unsafe_ptr()), Int(tm.unsafe_ptr()),
                              Int(dvv.unsafe_ptr()), Int(am.unsafe_ptr()), 0, 0, Int(rt.unsafe_ptr()), 0,
                              Int(ss.unsafe_ptr()), Int(ii.unsafe_ptr()), 0, 0)
    var rec = nlme_records(inp)
    _ = ids^
    _ = tm^
    _ = dvv^
    _ = am^
    _ = rt^
    _ = ss^
    _ = ii^
    return rec^


def test_pass_variant_is_decided_from_the_records() raises:
    # lane w802, last follow-up: the X variant of the passes (nlme/pk.mojo `HdWords`) is picked once per call from
    # the admitted records, and only for what the estimators did not serve before the lane; every other call runs
    # the variant it ran then.
    var ext = nlme_request(_oral_dose_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    # ALAG1 and F1 estimated, boluses into the depot: served before the lane, X False
    var bolus = Population(3, Float32(100.0), Float32(0.0), Float32(1.0))
    require(not nlme_dose_x(bolus.records(MODEL_ONE_CMT_ORAL, True), ext), "boluses under ALAG1 and F1: X False")
    # the same fit with an infusion into the depot: refused before the lane, the X variant now
    var infusion = Population(3, Float32(100.0), Float32(50.0), Float32(1.0))
    require(nlme_dose_x(infusion.records(MODEL_ONE_CMT_ORAL, True), ext), "an infusion into CMT 1 under F1: X")
    # a modelled duration
    var modelled = Population(3, Float32(100.0), Float32(-2.0), Float32(1.0))
    require(nlme_dose_x(modelled.records(MODEL_ONE_CMT_ORAL, True),
                        nlme_request(_modelled_settings(METHOD_FOCEI, True))), "RATE -2: X")
    # no dose parameter: a steady-state regimen whose 25 earlier infusions fit the queue one by one ran before the
    # lane and runs X False; one whose 33 do not (refused before the lane) is noted as a train and runs X
    var plain = nlme_request(_start())
    var short = _ss_regimen(Float32(300.0))
    require(not short.trains and not nlme_dose_x(short, plain), "25 overlapping infusions: X False")
    var long = _ss_regimen(Float32(400.0))
    require(long.trains and nlme_dose_x(long, plain), "33 overlapping infusions: one train, X")


def test_too_many_structural_parameters() raises:
    var st = NlmeSettings(MODEL_THREE_CMT_ORAL, METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.dose_alag = True
    st.dose_f = True
    st.theta = f64s(1.0, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0, 0.4, 0.8)
    st.eta_of[1] = 0
    st.q = 1
    st.omega = f64s(0.09)
    st.sigma = f64s(0.01)
    _refused(st, "at most 8 structural parameters")


# ---- item 6: NONMEM's shrinkage forms ---------------------------------------------------------------------------


def test_shrinkage_forms() raises:
    var pop = _population(24)
    var res = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), nlme_request(_start()))
    require(len(res.eta_shrinkage_vr) == 2 and len(res.ebv_shrinkage) == 2 and len(res.ebv_shrinkage_vr) == 2,
            "one value per eta")
    for a in range(2):
        var sd = res.eta_shrinkage[a]
        require(abs(res.eta_shrinkage_vr[a] - (1.0 - (1.0 - sd) * (1.0 - sd))) < 1e-12, "ETASHRINKVR from SD")
        var ev = res.ebv_shrinkage_vr[a]
        require(_finite(ev) and ev > 0.0 and ev < 1.0, "EBVSHRINKVR in (0, 1): " + String(ev))
        require(abs(res.ebv_shrinkage[a] - (1.0 - sqrt(1.0 - ev))) < 1e-12, "EBVSHRINKSD from VR")
        # the law of total variance: the EBEs' spread and their conditional variances share OMEGA
        require(abs(ev - res.eta_shrinkage_vr[a]) < 0.25, "EBV and ETA variance shrinkage agree: " + String(ev)
                + " vs " + String(res.eta_shrinkage_vr[a]))
    var e = res.eps_shrinkage
    require(abs(res.eps_shrinkage_vr - (1.0 - (1.0 - e) * (1.0 - e))) < 1e-12, "EPSSHRINKVR from SD")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
