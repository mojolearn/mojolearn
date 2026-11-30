# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""The nonlinear mixed-effects family on the device column (lane nlme-1, 2026-11-29; nlme/device_backend.mojo:
one launch of one thread per subject per pass, the fixed-tree sums on the device).

    the gradients: FOCEI (proportional) and FO (additive), the exact dOFV/dphi against central differences of
        the device OFV
    lane nlme-2: the Laplace kernel's gradient against central differences of the device OFV; the device and
        host columns return the same bits for every word of a Laplace evaluation (OFV, its low word, gradient)
    recovery: 40 subjects simulated on the device from a fixed seed; FOCEI from a perturbed start recovers the
        parameters within the host check's tolerances
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, gradient_case, f64s
from std.memory import bitcast
from nlme.layout import MODEL_ONE_CMT, METHOD_FO, METHOD_FOCEI, METHOD_LAPLACE, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED
from nlme.layout import METHOD_FOCE, SP_MAXINNER
from nlme.driver import _phi32
from nlme.host_backend import NlmeHost
from nlme.settings import nlme_request
from nlme.device_backend import NlmeDevice
from nlme.device_column import NlmeDeviceColumn


def _gradient(method: Int, error: Int, what: String) raises:
    var req = nlme_request(one_cmt_settings(method, error))
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeDevice(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    _ = sim^
    var be = NlmeDevice(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var off = req.copy()
    for i in range(off.sh.p):
        off.phi[i] = off.phi[i] + Float64(0.05) * Float64((i % 3) - 1)
    gradient_case(be, off, Float64(1e-2), Float64(5e-2), what)
    _ = be^


def test_device_gradients_focei() raises:
    _gradient(METHOD_FOCEI, ERROR_PROPORTIONAL, "device FOCEI")


def test_device_gradients_fo() raises:
    _gradient(METHOD_FO, ERROR_ADDITIVE, "device FO")



def test_device_gradients_laplace() raises:
    _gradient(METHOD_LAPLACE, ERROR_COMBINED, "device Laplace")


def test_device_and_host_laplace_same_bits() raises:
    var req = nlme_request(one_cmt_settings(METHOD_LAPLACE, ERROR_PROPORTIONAL))
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var a = host.evaluate(_phi32(req.phi), True)
    var b = dev.evaluate(_phi32(req.phi), True)
    for i in range(len(a)):
        require(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]), "word " + String(i) + ": host " + String(a[i])
                + " device " + String(b[i]))
    _ = dev^


def _first_word_diff(a: List[Float32], b: List[Float32]) -> Int:
    """The first index whose float32 WORDS differ (a NaN word compared as a word too), -1 when none; the shorter
    length when only the lengths differ."""
    var n = min(len(a), len(b))
    for i in range(n):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return i
    if len(a) != len(b):
        return n
    return -1


def _word(l: List[Float32], i: Int) -> String:
    if i < 0 or i >= len(l):
        return "-"
    return String(bitcast[DType.uint32](l[i])) + " (" + String(l[i]) + ")"


def _side_line(what: String, a: List[Float32], b: List[Float32], mut bad: Int) -> String:
    var i = _first_word_diff(a, b)
    if i < 0:
        return what + " ="
    bad += 1
    return what + " @" + String(i) + " host " + _word(a, i) + " device " + _word(b, i)


def _inner_case(method: Int, error: Int, maxinner: Int, mut bad: Int) raises:
    """One FOCE / FOCEI evaluation (OFV, low word, gradient) and its trial etas on both columns, with the inner
    search capped at `maxinner` Newton steps (0: the final pass at the start eta = 0, no step)."""
    var req = nlme_request(one_cmt_settings(method, error))
    req.spec[SP_MAXINNER] = Int32(maxinner)
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var phi = _phi32(req.phi)
    var a = host.evaluate(phi, True)
    var b = dev.evaluate(phi, True)
    host.accept()
    dev.accept()
    var ea = host.etas()
    var eb = dev.etas()
    var head = "nlme inner probe: method " + String(method) + " error " + String(error) + " maxinner " + String(maxinner)
    var le = _side_line("eta", ea, eb, bad)
    var lo = _side_line("objective", a, b, bad)
    print(head, "|", le, "|", lo)
    _ = dev^


def _posthoc_case(error: Int, maxinner: Int, mut bad: Int) raises:
    """FO's posthoc step (nlme/diagnostics.mojo: the inner search with V at f(eta), from eta = 0) and the
    diagnostics words on both columns, capped at `maxinner` Newton steps."""
    var req = nlme_request(one_cmt_settings(METHOD_FO, error))
    req.spec[SP_MAXINNER] = Int32(maxinner)
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var phi = _phi32(req.phi)
    var ga = host.diagnostics(phi, True, True)
    var gb = dev.diagnostics(phi, True, True)
    var ea = host.etas()
    var eb = dev.etas()
    var head = "nlme posthoc probe: FO error " + String(error) + " maxinner " + String(maxinner)
    var le = _side_line("eta", ea, eb, bad)
    var lg = _side_line("diagnostics", ga, gb, bad)
    print(head, "|", le, "|", lg)
    _ = dev^


def test_device_and_host_inner_search_same_bits() raises:
    """Lane nlme-bits-1 (2026-11-30): the installed wheel's FOCE / FOCEI fits and FO's posthoc etas differ between
    the device and the host column while FO's estimates agree, so the inner eta search (nlme/subject.mojo
    `inner_search` / `inner_eval`) parts the columns. Every (method, error model, inner step cap) prints one line with
    the first differing word of the etas and of the objective words (host and device word and value), so one run
    says whether the start (cap 0: the final pass at eta = 0), the first Newton step (cap 1) or a later step parts
    them, and for which error model. Fails when any case differs. Serial over its cases on purpose: each case is a
    few launches on the family's one DeviceContext over six subjects, and its line must print in a fixed order."""
    var bad = 0
    var methods: List[Int] = [METHOD_FOCEI, METHOD_FOCE]
    var errors: List[Int] = [ERROR_PROPORTIONAL, ERROR_ADDITIVE, ERROR_COMBINED]
    var caps: List[Int] = [0, 1, 2, 50]
    for mi in range(len(methods)):
        for ei in range(len(errors)):
            for ci in range(len(caps)):
                _inner_case(methods[mi], errors[ei], caps[ci], bad)
    for ei in range(len(errors)):
        for ci in range(1, len(caps)):
            _posthoc_case(errors[ei], caps[ci], bad)
    require(bad == 0, String(bad) + " probe words differ between the host and the device column (lines above)")


def test_device_focei_recovers_known_parameters() raises:
    var truth = nlme_request(one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var pop = Population(40, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeDevice(truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT, False), truth.sh.q,
                         truth.sh.p)
    simulate_into(sim, pop, truth, UInt64(7))
    _ = sim^
    var st = one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.theta = f64s(3.0, 14.0)
    st.omega = f64s(0.2, 0.2)
    st.sigma = f64s(0.04)
    st.cov_init[0] = 0.3
    var res = NlmeDeviceColumn.fit(pop.records(MODEL_ONE_CMT, True), nlme_request(st))
    require(res.status <= 1, "device FOCEI did not converge (status " + String(res.status) + ")")
    require(abs(res.rep[0] / 2.0 - 1.0) < 0.15, "CL " + String(res.rep[0]))
    require(abs(res.rep[1] / 20.0 - 1.0) < 0.15, "V " + String(res.rep[1]))
    require(res.rep[3] > 0.04 and res.rep[3] < 0.2, "OMEGA_CL " + String(res.rep[3]))
    require(res.rep[4] > 0.015 and res.rep[4] < 0.1, "OMEGA_V " + String(res.rep[4]))
    require(res.rep[5] > 0.005 and res.rep[5] < 0.018, "SIGMA " + String(res.rep[5]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
