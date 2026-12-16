# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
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
from nlme.layout import METHOD_FOCE, SP_MAXINNER, MQ, MC, MK, MK3, MKX
from nlme.layout import (
    METHOD_SAEM, SP_METHOD, SP_ZF, SP_Q, RI_EVID, RI_STRIDE, EVID_OBS,
)
from max.gpu import block_dim, block_idx, thread_idx
from core.host_parallel import host_parallelize
from nlme.spec import NF, NI, spec_read, subject_params
from nlme.small_linalg import Vec8, mat5_zero
from nlme.host_backend import _fp, _ip
from nlme.driver import _phi32
from nlme.host_backend import NlmeHost
from nlme.settings import nlme_request
from nlme.device_backend import NlmeDevice
from nlme.device_column import NlmeDeviceColumn
from nlme.saem import SPAR_WORDS, SPAR_RW, IS_BLOCK
from nlme.saem_types import saem_classes, saem_words
from nlme.saem_driver import saem_t_const
from nlme.saem_host import SaemHost
from nlme.saem_device import SaemDevice
from checks.native_tests.nlme_saem_cases import saem_light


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


def _laplace_same_bits[K: Int](what: String) raises:
    var req = nlme_request(one_cmt_settings(METHOD_LAPLACE, ERROR_PROPORTIONAL))
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var a = host.evaluate(_phi32(req.phi), True)
    var b = dev.evaluate(_phi32(req.phi), True)
    # lane nlme-bits-1: every differing word (index, both words in hex), not only the first
    var bad = 0
    var lines = String("")
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            bad += 1
            lines += ("\n  word " + String(i) + ": host " + hex(bitcast[DType.uint32](a[i])) + " (" + String(a[i])
                      + ") device " + hex(bitcast[DType.uint32](b[i])) + " (" + String(b[i]) + ")")
    print("laplace same bits, width", what + ":", bad, "of", len(a), "words differ" + lines)
    require(bad == 0, String(bad) + " Laplace objective words differ between the host and the device at width " + what
            + lines)
    _ = dev^


def test_device_and_host_laplace_same_bits() raises:
    _laplace_same_bits[MK]("MK")


def test_device_and_host_laplace_same_bits_mk3() raises:
    """Lane nlme-gpu-frame-1: the same words at the three-compartment width (its own kernel instantiation)."""
    _laplace_same_bits[MK3]("MK3")


def test_device_and_host_laplace_same_bits_mkx() raises:
    """Lane nlme-gpu-frame-1: the same words at the extended width."""
    _laplace_same_bits[MKX]("MKX")


# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: the Laplace probe of lane nlme-bits-1 (`_trace_parts`, `_trace_kernel`, `_scratch_written`,
# `_diff_line_masked`, `_laplace_probe`, `test_device_and_host_laplace_probe`: the third-order jet trace pass run on
# each column's own per-record scratch; the jet Laplace and that scratch are deleted); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


def _diff_line(what: String, a: List[Float32], b: List[Float32], mut bad: Int) -> String:
    """`what`: the count of differing words, the first index and both words in hex."""
    var n = min(len(a), len(b))
    var cnt = 0
    var first = -1
    for i in range(n):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            cnt += 1
            if first < 0:
                first = i
    if cnt == 0:
        return what + " ="
    bad += 1
    return (what + " " + String(cnt) + " of " + String(n) + " differ, first @" + String(first) + " host "
            + hex(bitcast[DType.uint32](a[first])) + " (" + String(a[first]) + ") device "
            + hex(bitcast[DType.uint32](b[first])) + " (" + String(b[first]) + ")")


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


def _inner_case[K: Int = MK](method: Int, error: Int, maxinner: Int, mut bad: Int) raises:
    """One FOCE / FOCEI evaluation (OFV, low word, gradient) and its trial etas on both columns, with the inner
    search capped at `maxinner` Newton steps (0: the final pass at the start eta = 0, no step), at width K."""
    var req = nlme_request(one_cmt_settings(method, error))
    req.spec[SP_MAXINNER] = Int32(maxinner)
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var phi = _phi32(req.phi)
    var a = host.evaluate(phi, True)
    var b = dev.evaluate(phi, True)
    host.accept()
    dev.accept()
    var ea = host.etas()
    var eb = dev.etas()
    var head = ("nlme inner probe: width " + String(K) + " method " + String(method) + " error " + String(error)
                + " maxinner " + String(maxinner))
    var le = _side_line("eta", ea, eb, bad)
    var lo = _side_line("objective", a, b, bad)
    print(head, "|", le, "|", lo)
    _ = dev^


def _posthoc_case[K: Int = MK](error: Int, maxinner: Int, mut bad: Int) raises:
    """FO's posthoc step (nlme/diagnostics.mojo: the inner search with V at f(eta), from eta = 0) and the
    diagnostics words on both columns, capped at `maxinner` Newton steps, at width K."""
    var req = nlme_request(one_cmt_settings(METHOD_FO, error))
    req.spec[SP_MAXINNER] = Int32(maxinner)
    var pop = Population(6, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var phi = _phi32(req.phi)
    var ga = host.diagnostics(phi, True, True)
    var gb = dev.diagnostics(phi, True, True)
    var ea = host.etas()
    var eb = dev.etas()
    var head = "nlme posthoc probe: width " + String(K) + " FO error " + String(error) + " maxinner " + String(maxinner)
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
    _inner_suite[MK](bad)
    require(bad == 0, String(bad) + " probe words differ between the host and the device column (lines above)")


def _inner_suite[K: Int](mut bad: Int) raises:
    var methods: List[Int] = [METHOD_FOCEI, METHOD_FOCE]
    var errors: List[Int] = [ERROR_PROPORTIONAL, ERROR_ADDITIVE, ERROR_COMBINED]
    var caps: List[Int] = [0, 1, 2, 50]
    for mi in range(len(methods)):
        for ei in range(len(errors)):
            for ci in range(len(caps)):
                _inner_case[K](methods[mi], errors[ei], caps[ci], bad)
    for ei in range(len(errors)):
        for ci in range(1, len(caps)):
            _posthoc_case[K](errors[ei], caps[ci], bad)


def test_device_and_host_inner_search_same_bits_mk3() raises:
    """Lane nlme-gpu-frame-1: the FOCE / FOCEI / FO-posthoc cases at the three-compartment width."""
    var bad = 0
    _inner_suite[MK3](bad)
    require(bad == 0, String(bad) + " probe words differ at width MK3 (lines above)")


def test_device_and_host_inner_search_same_bits_mkx() raises:
    """Lane nlme-gpu-frame-1: the FOCE / FOCEI / FO-posthoc cases at the extended width."""
    var bad = 0
    _inner_suite[MKX](bad)
    require(bad == 0, String(bad) + " probe words differ at width MKX (lines above)")


def _laplace_launch[K: Int](what: String) raises:
    """One subject, the Laplace objective kernel at width K (its own instantiation), with the gradient: a frame too
    large for the device fails HERE by name (CUDA_ERROR_OUT_OF_MEMORY at the launch), not inside another test."""
    var req = nlme_request(one_cmt_settings(METHOD_LAPLACE, ERROR_PROPORTIONAL))
    var pop = Population(1, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var dev = NlmeDevice[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var w = dev.evaluate(_phi32(req.phi), True)
    print("nlme laplace launch: width", what, "OFV", w[0])
    require(w[0] == w[0], "the Laplace kernel at width " + what + " returned a NaN OFV")
    _ = dev^


def test_laplace_kernel_launches_mk() raises:
    _laplace_launch[MK]("MK")


def test_laplace_kernel_launches_mk3() raises:
    _laplace_launch[MK3]("MK3")


def test_laplace_kernel_launches_mkx() raises:
    _laplace_launch[MKX]("MKX")


# ------------------------------------------------------------------------------------- every kernel, every width
# Lane nlme-gpu-frame-1 (2026-11-30): the subject kernels keep their heavy state in the backend's workspace buffer
# (nlme/pk.mojo `NlmeArenaLayout`), not in the thread's frame, which the device reserves for every resident thread.
# Every subject kernel of the device column launches at every width with one subject and with 64, and returns the
# host column's words: a frame or workspace too large fails at its launch by name, a word that differs prints.


def _saem_kernels[K: Int](mut pop: Population, mut bad: Int) raises -> String:
    """SAEM's device kernels at width K (design, chain start, MCMC, the objective and its derivatives, the Louis
    terms, importance sampling over two blocks: `saem_is_kernel` on a workspace of its own) against SAEM's host
    column, one pass each from the same words."""
    var req = nlme_request(one_cmt_settings(METHOD_SAEM, ERROR_PROPORTIONAL))
    var sst = saem_light()
    sst.n_chains = 1
    var cls = saem_classes(req.spec, req.sh)
    var spec = req.spec.copy()
    spec[SP_METHOD] = Int32(METHOD_FOCEI)
    var hrec = pop.records(MODEL_ONE_CMT, True)
    # the SUBJECT count (Population.n() counts records: run of 673f09157a, the device column read past its subjects)
    var n_sub = hrec.n_sub
    var ncov = hrec.ncov
    var sh = SaemHost[K](req.spec.copy(), req.fs.copy(), saem_words(cls, sst, n_sub), hrec, req.sh.p,
                         cls.bmask.copy(), 1, UInt64(3), UInt64(4))
    var be = NlmeDevice[K](spec^, req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var sd = SaemDevice[K](req.spec.copy(), req.fs.copy(), saem_words(cls, sst, n_sub), n_sub, ncov, req.sh.p,
                           cls.bmask.copy(), 1, UInt64(3), UInt64(4), be.d_rf.copy(), be.d_ri.copy(),
                           be.d_off.copy(), be.d_cov.copy())
    var phi = _phi32(req.phi)
    var spar = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
    for i in range(min(len(phi), SPAR_RW)):
        spar[i] = phi[i]
    for i in range(MQ * MQ):
        spar[SPAR_RW + i] = Float32(0.3)
    var o1 = _diff_line("SAEM design", sh.design(), sd.design(), bad)
    sh.init_chains(spar)
    sd.init_chains(spar)
    var o2 = _diff_line("SAEM mcmc", sh.mcmc(spar, 0), sd.mcmc(spar, 0), bad)
    var o3 = _diff_line("SAEM objective", sh.evaluate(phi, True), sd.evaluate(phi, True), bad)
    var o4 = _diff_line("SAEM Louis", sh.fim_step(spar, Float32(1.0), True), sd.fim_step(spar, Float32(1.0), True), bad)
    var ct = Float32(saem_t_const(4))
    var o5 = _diff_line("SAEM IS", sh.is_ll(phi, 2 * IS_BLOCK, 4, ct), sd.is_ll(phi, 2 * IS_BLOCK, 4, ct), bad)
    _ = sd^
    _ = be^
    return o1 + " | " + o2 + " | " + o3 + " | " + o4 + " | " + o5


def _kernels_at[K: Int](n_sub: Int, what: String, mut bad: Int) raises:
    """Every subject kernel at width K over n_sub subjects, host words against device words."""
    var req = nlme_request(one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL))
    var pop = Population(n_sub, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var q = req.sh.q
    var phi = _phi32(req.phi)
    # FOCEI (nlme_objective_kernel), its etas, EBV, predict and simulate (one replicate on the fit's workspace,
    # two on their own)
    var host = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice[K](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var l1 = _diff_line("FOCEI", host.evaluate(phi, True), dev.evaluate(phi, True), bad)
    host.accept()
    dev.accept()
    var l2 = _diff_line("FOCEI eta", host.etas(), dev.etas(), bad)
    var l3 = _diff_line("EBV", host.ebv(phi, q), dev.ebv(phi, q), bad)
    var l4 = _diff_line("predict", host.diagnostics(phi, False, True), dev.diagnostics(phi, False, True), bad)
    var l5 = _diff_line("simulate x1", host.simulate(phi, UInt64(5), 1), dev.simulate(phi, UInt64(5), 1), bad)
    var l6 = _diff_line("simulate x2", host.simulate(phi, UInt64(5), 2), dev.simulate(phi, UInt64(5), 2), bad)
    _ = dev^
    # FOCE (its population pass first)
    var ereq = nlme_request(one_cmt_settings(METHOD_FOCE, ERROR_PROPORTIONAL))
    var ephi = _phi32(ereq.phi)
    var ehost = NlmeHost[K](ereq.spec.copy(), ereq.fs.copy(), pop.records(MODEL_ONE_CMT, True), ereq.sh.q,
                            ereq.sh.p)
    var edev = NlmeDevice[K](ereq.spec.copy(), ereq.fs.copy(), pop.records(MODEL_ONE_CMT, True), ereq.sh.q,
                             ereq.sh.p)
    var l7 = _diff_line("FOCE", ehost.evaluate(ephi, True), edev.evaluate(ephi, True), bad)
    _ = edev^
    # FO's posthoc search and diagnostics (nlme_diagnostics_kernel)
    var freq = nlme_request(one_cmt_settings(METHOD_FO, ERROR_PROPORTIONAL))
    var fphi = _phi32(freq.phi)
    var fhost = NlmeHost[K](freq.spec.copy(), freq.fs.copy(), pop.records(MODEL_ONE_CMT, True), freq.sh.q,
                            freq.sh.p)
    var fdev = NlmeDevice[K](freq.spec.copy(), freq.fs.copy(), pop.records(MODEL_ONE_CMT, True), freq.sh.q,
                             freq.sh.p)
    var l8 = _diff_line("FO", fhost.evaluate(fphi, True), fdev.evaluate(fphi, True), bad)
    var l9 = _diff_line("posthoc diagnostics", fhost.diagnostics(fphi, True, True), fdev.diagnostics(fphi, True, True),
                        bad)
    var l10 = _diff_line("posthoc eta", fhost.etas(), fdev.etas(), bad)
    _ = fdev^
    # Laplace: the directional passes' five kernels (nlme/laplace_hd_columns.mojo; with -D MOJOLEARN_NLME_LAPLACE the
    # third-order jet kernel)
    var l11 = String("")
    var lreq = nlme_request(one_cmt_settings(METHOD_LAPLACE, ERROR_PROPORTIONAL))
    var lphi = _phi32(lreq.phi)
    var lhost = NlmeHost[K](lreq.spec.copy(), lreq.fs.copy(), pop.records(MODEL_ONE_CMT, True), lreq.sh.q,
                            lreq.sh.p)
    var ldev = NlmeDevice[K](lreq.spec.copy(), lreq.fs.copy(), pop.records(MODEL_ONE_CMT, True), lreq.sh.q,
                             lreq.sh.p)
    l11 = _diff_line("Laplace", lhost.evaluate(lphi, True), ldev.evaluate(lphi, True), bad)
    _ = ldev^
    var l12 = _saem_kernels[K](pop, bad)
    print("nlme kernels: width", what, "subjects", n_sub, "|", l1, "|", l2, "|", l3, "|", l4, "|", l5, "|", l6, "|",
          l7, "|", l8, "|", l9, "|", l10, "|", l11, "|", l12)


def _every_kernel[K: Int](what: String) raises:
    var bad = 0
    _kernels_at[K](1, what, bad)
    _kernels_at[K](64, what, bad)
    require(bad == 0, String(bad) + " kernel words differ between the host and the device at width " + what
            + " (lines above)")


def test_every_kernel_launches_mk() raises:
    _every_kernel[MK]("MK")


def test_every_kernel_launches_mk3() raises:
    _every_kernel[MK3]("MK3")


def test_every_kernel_launches_mkx() raises:
    _every_kernel[MKX]("MKX")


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
