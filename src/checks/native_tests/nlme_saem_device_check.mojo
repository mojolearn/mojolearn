# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device fit must be the host column's, bit for bit
"""SAEM on the device column (lane saem-1, 2026-11-29; nlme/saem_device.mojo: one launch of one thread per unit per
pass, the fixed-tree sums on the device).

    the columns agree: a SAEM fit of a small population on the device equals the host column's fit of the same
        records word for word (estimates, OFV by importance sampling, linearised OFV, conditional means and
        variances, standard errors, the iteration history), with one and with two chains
    recovery: 40 subjects; SAEM from the perturbed start recovers the parameters within the host check's tolerances
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_saem_cases import saem_population, saem_start, saem_light
from nlme.layout import MODEL_ONE_CMT, METHOD_SAEM, MK3, MKX
from nlme.settings import nlme_request
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.host_column import NlmeHostColumn
from nlme.device_column import NlmeDeviceColumn
from nlme.host_ops import nlme_host_fit_saem
from nlme.device_ops import nlme_device_fit_saem


def _same(a: List[Float64], b: List[Float64], what: String) raises:
    require(len(a) == len(b), what + ": lengths")
    for i in range(len(a)):
        var nan_a = not ((a[i] - a[i]) == 0.0)
        var nan_b = not ((b[i] - b[i]) == 0.0)
        require((nan_a and nan_b) or a[i] == b[i], what + "[" + String(i) + "] host " + String(b[i]) + " device "
                + String(a[i]))


def _same32(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths")
    for i in range(len(a)):
        require(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]), what + "[" + String(i) + "]")


def _columns_agree(n_chains: Int) raises:
    var pop = saem_population(8, UInt64(21))
    var req = nlme_request(saem_start(METHOD_SAEM))
    var st = saem_light()
    st.n_chains = n_chains
    var h = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, st)
    var d = NlmeDeviceColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, st)
    _results_agree(d, h)


def _results_agree(d: SaemFitResult, h: SaemFitResult) raises:
    _same(d.base.phi, h.base.phi, "phi")
    require(d.base.ofv == h.base.ofv, "IS OFV host " + String(h.base.ofv) + " device " + String(d.base.ofv))
    require(d.ofv_lin == h.ofv_lin, "linearised OFV")
    _same(d.base.se, h.base.se, "SA standard errors")
    _same(d.se_lin, h.se_lin, "linearised standard errors")
    _same(d.history, h.history, "history")
    _same32(d.cond_mean, h.cond_mean, "conditional means")
    _same32(d.cond_var, h.cond_var, "conditional variances")
    _same32(d.base.eta, h.base.eta, "conditional modes")


def test_device_equals_host_one_chain() raises:
    _columns_agree(1)


def test_device_equals_host_two_chains() raises:
    _columns_agree(2)


def _columns_agree_at[K: Int]() raises:
    """Lane nlme-gpu-frame-1: the same fit run through width K's instantiations of both columns' SAEM and FOCEI
    backends (the model's own width is MK; the wider instantiations carry its lanes and zeros)."""
    var pop = saem_population(8, UInt64(21))
    var req = nlme_request(saem_start(METHOD_SAEM))
    var st = saem_light()
    st.n_chains = 1
    var h = nlme_host_fit_saem[K](pop.records(MODEL_ONE_CMT, True), req, st)
    var d = nlme_device_fit_saem[K](pop.records(MODEL_ONE_CMT, True), req, st)
    _results_agree(d, h)


def test_device_equals_host_width_mk3() raises:
    _columns_agree_at[MK3]()


def test_device_equals_host_width_mkx() raises:
    _columns_agree_at[MKX]()


def test_device_saem_recovers_known_parameters() raises:
    var pop = saem_population(40, UInt64(7))
    var st = SaemSettings()
    st.n_exploratory = 150
    st.n_smoothing = 100
    st.n_annealing = 75
    st.n_fim_iter = 60
    st.n_is_samples = 1000
    var res = NlmeDeviceColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), nlme_request(saem_start(METHOD_SAEM)), st)
    var r = res.base.rep.copy()
    require(abs(r[0] / 2.0 - 1.0) < 0.15, "CL " + String(r[0]))
    require(abs(r[1] / 20.0 - 1.0) < 0.15, "V " + String(r[1]))
    require(r[3] > 0.04 and r[3] < 0.2, "OMEGA_CL " + String(r[3]))
    require(r[4] > 0.015 and r[4] < 0.1, "OMEGA_V " + String(r[4]))
    require(r[5] > 0.005 and r[5] < 0.018, "SIGMA " + String(r[5]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
