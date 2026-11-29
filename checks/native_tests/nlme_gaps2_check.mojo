# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""What published NONMEM / nlmixr2 fits need beyond the catalogue's first form (lane pmx-gaps-2, 2026-11-29), on
the host column. The fixtures are the family's own synthetic population (checks/native_tests/nlme_cases.mojo),
simulated by the family from a fixed seed: no published data set.

    THETA bounds and fixed parameters (nlme/bounds.mojo): the map's transforms against their closed forms and their
        inverses; dOFV/dx against central differences of the OFV through the map; an unbounded, unfixed request is
        not mapped (the fit runs the code it ran); a fixed THETA keeps its value exactly, has a NaN standard error
        and leaves the covariance step and the parameter count; an upper bound below the unbounded estimate holds
        the estimate inside; the refusals (initial value outside its bounds, SAEM with bounds, a partly fixed full
        OMEGA block, everything fixed)
"""
from std.math import exp, log
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, f64s
from nlme.layout import MODEL_ONE_CMT, METHOD_FOCEI, METHOD_SAEM, ERROR_PROPORTIONAL
from nlme.bounds import (
    NlmeFree, FREE_IDENTITY, FREE_FIXED, FREE_LOWER, FREE_UPPER, FREE_BOTH, nlme_free_x, nlme_free_phi,
    nlme_free_chain,
)
from nlme.settings import NlmeSettings, nlme_request
from nlme.driver import _phi32, nlme_sum_ofv
from nlme.host_backend import NlmeHost
from nlme.host_column import NlmeHostColumn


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
    require(exp(pb[0]) <= 5.0 and exp(pb[0]) > 4.99, "upper side of (1, 5)")
    require(pb[1] > -0.5 and pb[1] < -0.49, "the lower bound holds")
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
