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
from nlme.layout import MODEL_ONE_CMT, METHOD_FO, METHOD_FOCEI, METHOD_LAPLACE, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED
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
