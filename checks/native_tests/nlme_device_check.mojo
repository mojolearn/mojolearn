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
from nlme.layout import METHOD_FOCE, SP_MAXINNER, MQ, MC, MK, MK3, MKX
from max.gpu import block_dim, block_idx, thread_idx
from core.host_parallel import host_parallelize
from nlme.spec import NF, NI, spec_read, subject_params
from nlme.subject import individual, _laplace_trace
from nlme.small_linalg import Vec8, mat5_zero
from nlme.host_backend import _fp, _ip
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
    # lane nlme-bits-1: every differing word (index, both words in hex), not only the first
    var bad = 0
    var lines = String("")
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            bad += 1
            lines += ("\n  word " + String(i) + ": host " + hex(bitcast[DType.uint32](a[i])) + " (" + String(a[i])
                      + ") device " + hex(bitcast[DType.uint32](b[i])) + " (" + String(b[i]) + ")")
    print("laplace same bits:", bad, "of", len(a), "words differ" + lines)
    require(bad == 0, String(bad) + " Laplace objective words differ between the host and the device" + lines)
    _ = dev^


# ------------------------------------------------------------------------------------------------ Laplace probe
# Lane nlme-bits-1 (2026-11-30): word 1 of the Laplace evaluation (dOFV / dphi[0]) differs host 0.2992201 / device
# 0.29921722 at every sha since 19ad52e31f, untouched by four forms of the third-order jet calls, while word 0 (OFV)
# and every FOCE / FOCEI word agree. The probe names the first part that parts the columns, per error model, for six
# subjects and for one, with and without the gradient: the reduced words, each subject's output row, the eta-hat, the
# per-record scratch of the final pass, and the third-order trace pass alone (nlme/subject.mojo `_laplace_trace` run
# on each column's own scratch and eta-hat with a2 = I: its u, tz and ts words).

comptime _TRW = MQ + MK + MC + 2   # u (MQ), tz (K + MC at width MK), ts (2)


@always_inline
def _trace_parts(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, scratch: NF, eta: NF, dst: NF,
                 t: Int):
    var s = spec_read[MK](sp, fs)
    var par = subject_params(s, phi, cov + t * ncov)
    var e = Vec8(0.0)
    for a in range(s.q):
        e[a] = eta[t * MQ + a]
    var ind = individual(s, par, e)
    var a2 = mat5_zero()
    for a in range(s.q):
        a2[a * MQ + a] = Float32(1.0)
    var u = Vec8(0.0)
    var tz = Array[Float32, MK + MC](fill=Float32(0.0))
    var ts = SIMD[DType.float32, 2](0.0)
    _laplace_trace(s, par, ind, rf, ri, Int(off[t]), Int(off[t + 1]), scratch, a2, u, tz, ts)
    var o = dst + t * _TRW
    for a in range(MQ):
        o[a] = u[a]
    for z in range(MK + MC):
        o[MQ + z] = tz[z]
    o[MQ + MK + MC] = ts[0]
    o[MQ + MK + MC + 1] = ts[1]


def _trace_kernel(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF, eta: NF,
                  dst: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    _trace_parts(sp, fs, phi, rf, ri, off, cov, Int(ncov), scratch, eta, dst, t)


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


def _laplace_probe(error: Int, n_sub: Int, want_grad: Bool, mut bad: Int) raises:
    var req = nlme_request(one_cmt_settings(METHOD_LAPLACE, error))
    var pop = Population(n_sub, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var host = NlmeHost(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice(req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
    var phi = _phi32(req.phi)
    var a = host.evaluate(phi, want_grad)
    var b = dev.evaluate(phi, want_grad)
    # each column's own per-subject rows, eta-hat (the trial table) and final-pass scratch
    var dout = List[Float32](length=len(host.out), fill=Float32(0.0))
    dev.ctx.enqueue_copy(dst_ptr=dout.unsafe_ptr(), src_buf=dev.d_out)
    var dscr = List[Float32](length=len(host.scratch), fill=Float32(0.0))
    dev.ctx.enqueue_copy(dst_ptr=dscr.unsafe_ptr(), src_buf=dev.d_scratch)
    var dea = List[Float32](length=len(host.eta_a), fill=Float32(0.0))
    var deb = List[Float32](length=len(host.eta_b), fill=Float32(0.0))
    dev.ctx.enqueue_copy(dst_ptr=dea.unsafe_ptr(), src_buf=dev.d_eta_a)
    dev.ctx.enqueue_copy(dst_ptr=deb.unsafe_ptr(), src_buf=dev.d_eta_b)
    dev.ctx.synchronize()
    var heta = host.eta_b.copy() if host.acc_is_a else host.eta_a.copy()
    var deta = deb.copy() if dev.acc_is_a else dea.copy()
    # the trace pass alone, a2 = I, on each column's own scratch and eta-hat
    var ns = host.rec.n_sub
    var htr = List[Float32](length=ns * _TRW, fill=Float32(0.0))
    var sp = _ip(host.spec)
    var fsp = _fp(host.fs)
    var php = _fp(host.phi)
    var rf = _fp(host.rec.rf)
    var ri = _ip(host.rec.ri)
    var off = _ip(host.rec.sub_off)
    var cov = _fp(host.rec.sub_cov)
    var ncov = host.rec.ncov
    var scr = _fp(host.scratch)
    var etp = _fp(heta)
    var trp = _fp(htr)

    def task(t: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm scr, imm etp,
                       imm trp}:
        _trace_parts(sp, fsp, php, rf, ri, off, cov, ncov, scr, etp, trp, t)

    host_parallelize(task, ns)
    var d_tr = dev.ctx.enqueue_create_buffer[DType.float32](ns * _TRW)
    var ein: NF = (dev.d_eta_b.unsafe_ptr() if dev.acc_is_a else dev.d_eta_a.unsafe_ptr()).unsafe_origin_cast[
        MutAnyOrigin]()
    var ptr: NF = d_tr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    dev.ctx.enqueue_function[_trace_kernel](
        dev.d_spec.unsafe_ptr(), dev.d_fs.unsafe_ptr(), dev.d_phi.unsafe_ptr(), dev.d_rf.unsafe_ptr(),
        dev.d_ri.unsafe_ptr(), dev.d_off.unsafe_ptr(), dev.d_cov.unsafe_ptr(), Int32(ncov),
        dev.d_scratch.unsafe_ptr(), ein, ptr, Int32(ns), grid_dim=((ns + 63) // 64, 1, 1), block_dim=(64, 1, 1),
    )
    var dtr = List[Float32](length=ns * _TRW, fill=Float32(0.0))
    dev.ctx.enqueue_copy(dst_ptr=dtr.unsafe_ptr(), src_buf=d_tr)
    dev.ctx.synchronize()
    _ = d_tr^
    var head = ("nlme laplace probe: error " + String(error) + " subjects " + String(n_sub) + " grad "
                + String(want_grad))
    var l1 = _diff_line("words", a, b, bad)
    var l2 = _diff_line("subject rows", host.out, dout, bad)
    var l3 = _diff_line("eta-hat", heta, deta, bad)
    var l4 = _diff_line("scratch", host.scratch, dscr, bad)
    var l5 = _diff_line("trace (u, tz, ts; a2 = I)", htr, dtr, bad)
    print(head, "|", l1, "|", l2, "|", l3, "|", l4, "|", l5)
    _ = heta^
    _ = htr^
    _ = dev^


def test_device_and_host_laplace_probe() raises:
    """Lane nlme-bits-1: names the first part of the Laplace evaluation where the columns part (module note above)."""
    var bad = 0
    var errors: List[Int] = [ERROR_PROPORTIONAL, ERROR_ADDITIVE, ERROR_COMBINED]
    var pops: List[Int] = [6, 1]
    for ei in range(len(errors)):
        for pi in range(len(pops)):
            _laplace_probe(errors[ei], pops[pi], True, bad)
            _laplace_probe(errors[ei], pops[pi], False, bad)
    require(bad == 0, String(bad) + " Laplace probe parts differ between the host and the device (lines above)")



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
