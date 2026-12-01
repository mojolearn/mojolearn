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
from nlme.layout import (
    METHOD_SAEM, SP_METHOD, SP_ZF, SP_Q, W_F, W_FZ, WS_STRIDE, RI_EVID, RI_STRIDE, EVID_OBS,
)
from max.gpu import block_dim, block_idx, thread_idx
from core.host_parallel import host_parallelize
from nlme.spec import NF, NI, spec_read, subject_params
from nlme.subject import individual, _laplace_trace
from nlme.small_linalg import Vec8, mat5_zero
from nlme.host_backend import _fp, _ip, host_task_arena
from nlme.driver import _phi32
from nlme.host_backend import NlmeHost
from nlme.settings import nlme_request, NlmeSettings
from nlme.layout import MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT_ORAL, MODEL_ONE_CMT_ORAL
from nlme.device_backend import NlmeDevice, nlme_thread_arena, NlmeLocalWords
from nlme.device_column import NlmeDeviceColumn
from nlme.jet import NlmeArena
from nlme.pk import NlmeArenaLayout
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
                 t: Int, ar: NlmeArena):
    var s = spec_read[MK](sp, fs)
    var par = subject_params(s, phi, cov + t * ncov)
    var e = Vec8(0.0)
    for a in range(s.q):
        e[a] = eta[t * MQ + a]
    var ind = individual(s, par, e, ar, 0)
    var a2 = mat5_zero()
    for a in range(s.q):
        a2[a * MQ + a] = Float32(1.0)
    var u = Vec8(0.0)
    var tz = Array[Float32, MK + MC](fill=Float32(0.0))
    var ts = SIMD[DType.float32, 2](0.0)
    _laplace_trace(s, par, ind, rf, ri, Int(off[t]), Int(off[t + 1]), scratch, a2, u, tz, ts, ar)
    var o = dst + t * _TRW
    for a in range(MQ):
        o[a] = u[a]
    for z in range(MK + MC):
        o[MQ + z] = tz[z]
    o[MQ + MK + MC] = ts[0]
    o[MQ + MK + MC + 1] = ts[1]


# A width parameter (always MK here) keeps this kernel out of main()'s `__functions_in_module()` walk, which
# instantiates every plain function of the module for the HOST: on the Mac that failed in thread_idx ("Current
# compilation target does not support operation: _get_intrinsic_name"); the accelerator flag alone did not fix it
# (lane nlme-fable-1, laptop compile 2026-11-30).
def _trace_kernel[K: Int](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF, eta: NF,
                  dst: NF, n_sub: Int32, arena: NF, cap: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _trace_parts(sp, fs, phi, rf, ri, off, cov, Int(ncov), scratch, eta, dst, t,
                 nlme_thread_arena[K](arena, Int(cap), t, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def _scratch_written(ri: List[Int32], n_rec: Int, zf: Int, q: Int) -> List[Bool]:
    """Lane nlme-gpu-frame-1: the per-record scratch words the Laplace objective's final pass writes at width MK
    (nlme/subject.mojo `_store_projection`): W_F, the nz = zf + q words of df/dz and rows a < q of d2f / deta_a dz,
    on observation records only. No other word is written by the pass (the host's buffer starts zeroed, the
    device's does not), so only these are compared."""
    comptime ZW = MK + MC + MQ
    comptime FEZ = W_FZ + ZW
    var m = List[Bool](length=n_rec * WS_STRIDE, fill=False)
    var nz = zf + q
    for r in range(n_rec):
        if Int(ri[r * RI_STRIDE + RI_EVID]) != EVID_OBS:
            continue
        var base = r * WS_STRIDE
        m[base + W_F] = True
        for z in range(nz):
            m[base + W_FZ + z] = True
        for a in range(q):
            for z in range(nz):
                m[base + FEZ + a * ZW + z] = True
    return m^


def _diff_line_masked(what: String, a: List[Float32], b: List[Float32], mask: List[Bool], mut bad: Int) -> String:
    """`_diff_line` over the words `mask` marks only (their count is the denominator)."""
    var n = min(min(len(a), len(b)), len(mask))
    var cnt = 0
    var cmp = 0
    var first = -1
    for i in range(n):
        if not mask[i]:
            continue
        cmp += 1
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            cnt += 1
            if first < 0:
                first = i
    if cnt == 0:
        return what + " = (" + String(cmp) + " written words)"
    bad += 1
    return (what + " " + String(cnt) + " of " + String(cmp) + " written words differ, first @" + String(first)
            + " host " + hex(bitcast[DType.uint32](a[first])) + " (" + String(a[first]) + ") device "
            + hex(bitcast[DType.uint32](b[first])) + " (" + String(b[first]) + ")")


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
        # the task's workspace (nlme/host_backend.mojo's form)
        var aw = Array[Float32, NlmeArenaLayout[MK].WORDS](uninitialized=True)
        var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        _trace_parts(sp, fsp, php, rf, ri, off, cov, ncov, scr, etp, trp, t, host_task_arena[MK](ap))
        _ = aw^

    host_parallelize(task, ns)
    var d_tr = dev.ctx.enqueue_create_buffer[DType.float32](ns * _TRW)
    var ein: NF = (dev.d_eta_b.unsafe_ptr() if dev.acc_is_a else dev.d_eta_a.unsafe_ptr()).unsafe_origin_cast[
        MutAnyOrigin]()
    var ptr: NF = d_tr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    dev.ctx.enqueue_function[_trace_kernel[MK]](
        dev.d_spec.unsafe_ptr(), dev.d_fs.unsafe_ptr(), dev.d_phi.unsafe_ptr(), dev.d_rf.unsafe_ptr(),
        dev.d_ri.unsafe_ptr(), dev.d_off.unsafe_ptr(), dev.d_cov.unsafe_ptr(), Int32(ncov),
        dev.d_scratch.unsafe_ptr(), ein, ptr, Int32(ns), dev.d_arena.unsafe_ptr(), Int32(dev.arena_cap),
        grid_dim=((ns + 63) // 64, 1, 1), block_dim=(64, 1, 1),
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
    var written = _scratch_written(host.rec.ri, host.rec.n_rec, Int(host.spec[SP_ZF]), Int(host.spec[SP_Q]))
    var l4 = _diff_line_masked("scratch", host.scratch, dscr, written, bad)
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


def _as(base: NlmeSettings, method: Int) -> NlmeSettings:
    """`base` with its method replaced (lane nlme-audit-2: one model case, every method)."""
    var st = base.copy()
    st.method = method
    return st^


def _two_oral_settings() -> NlmeSettings:
    """Lane nlme-audit-2: two compartments, oral (KA 1.2, CL 2, V1 20, Q 3, V2 40), exponential etas on CL and V1,
    no covariate: the depot modes (`PkModal` oral, the depot's rates overwrite the central ones) at width MK."""
    var st = NlmeSettings(MODEL_TWO_CMT_ORAL, METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.theta = f64s(1.2, 2.0, 20.0, 3.0, 40.0)
    st.eta_of[1] = 0
    st.eta_of[2] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    st.sigma = f64s(0.01)
    st.max_iter = 200
    st.tol = 1e-7
    return st^


def _three_oral_settings() -> NlmeSettings:
    """Lane nlme-audit-2: three compartments, oral (KA 1.5, CL 2, V1 10, Q2 3, V2 30, Q3 0.5, V3 50; four modes),
    exponential etas on CL and V1, no covariate: the width MK3's own model."""
    var st = NlmeSettings(MODEL_THREE_CMT_ORAL, METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0)
    st.eta_of[1] = 0
    st.eta_of[2] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    st.sigma = f64s(0.01)
    st.max_iter = 200
    st.tol = 1e-7
    return st^


def _lag_f_settings() -> NlmeSettings:
    """Lane nlme-audit-2: one compartment oral with ALAG1 0.4 and F1 0.8 estimated (checks/native_tests/
    nlme_gaps2_check.mojo `_oral_dose_settings`): the width MKX's own path (`SubjectDose.dose_params`,
    `PkModal.scale_first`)."""
    var st = NlmeSettings(MODEL_ONE_CMT_ORAL, METHOD_FOCEI, ERROR_PROPORTIONAL)
    st.dose_alag = True
    st.dose_f = True
    st.theta = f64s(1.2, 2.0, 20.0, 0.4, 0.8)
    st.eta_of[1] = 0
    st.eta_of[3] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    st.sigma = f64s(0.01)
    st.max_iter = 40
    st.tol = 1e-7
    return st^


def _saem_kernels[K: Int](base: NlmeSettings, model: Int, mut pop: Population, mut bad: Int) raises -> String:
    """SAEM's device kernels at width K (design, chain start, MCMC, the objective and its derivatives, the Louis
    terms, importance sampling over two blocks: `saem_is_kernel` on a workspace of its own) against SAEM's host
    column, one pass each from the same words."""
    var req = nlme_request(_as(base, METHOD_SAEM))
    var sst = saem_light()
    sst.n_chains = 1
    var cls = saem_classes(req.spec, req.sh)
    var spec = req.spec.copy()
    spec[SP_METHOD] = Int32(METHOD_FOCEI)
    var hrec = pop.records(model, True)
    # the SUBJECT count (Population.n() counts records: run of 673f09157a, the device column read past its subjects)
    var n_sub = hrec.n_sub
    var ncov = hrec.ncov
    var sh = SaemHost[K](req.spec.copy(), req.fs.copy(), saem_words(cls, sst, n_sub), hrec, req.sh.p,
                         cls.bmask.copy(), 1, UInt64(3), UInt64(4))
    var be = NlmeDevice[K](spec^, req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p)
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


def _kernels_at[K: Int](base: NlmeSettings, model: Int, dose_cmt: Float32, n_sub: Int, what: String,
                        mut bad: Int) raises:
    """Every subject kernel at width K over n_sub subjects of `model` (`base`'s settings under each method; doses
    into `dose_cmt`, 0 = the model's default), host words against device words."""
    var req = nlme_request(_as(base, METHOD_FOCEI))
    var pop = Population(n_sub, Float32(100.0), Float32(0.0), dose_cmt)
    var sim = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, UInt64(11))
    var q = req.sh.q
    var phi = _phi32(req.phi)
    # FOCEI (nlme_objective_kernel), its etas, EBV, predict and simulate (one replicate on the fit's workspace,
    # two on their own)
    var host = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p)
    var dev = NlmeDevice[K](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p)
    var l1 = _diff_line("FOCEI", host.evaluate(phi, True), dev.evaluate(phi, True), bad)
    # lane nlme-audit-2: the cross products of the gradient rows (nlme_cross_kernel, the covariance step's S)
    var p = req.sh.p
    var l1c = _diff_line("cross", host.cross_products(p), dev.cross_products(p), bad)
    host.accept()
    dev.accept()
    var l2 = _diff_line("FOCEI eta", host.etas(), dev.etas(), bad)
    var l3 = _diff_line("EBV", host.ebv(phi, q), dev.ebv(phi, q), bad)
    var l4 = _diff_line("predict", host.diagnostics(phi, False, True), dev.diagnostics(phi, False, True), bad)
    # lane nlme-audit-2: the per-subject statistics over the diagnostics just written (nlme_stats_kernel)
    var l4s = _diff_line("stats", host.stats(q), dev.stats(q), bad)
    var l5 = _diff_line("simulate x1", host.simulate(phi, UInt64(5), 1), dev.simulate(phi, UInt64(5), 1), bad)
    var l6 = _diff_line("simulate x2", host.simulate(phi, UInt64(5), 2), dev.simulate(phi, UInt64(5), 2), bad)
    _ = dev^
    # FOCE (its population pass first)
    var ereq = nlme_request(_as(base, METHOD_FOCE))
    var ephi = _phi32(ereq.phi)
    var ehost = NlmeHost[K](ereq.spec.copy(), ereq.fs.copy(), pop.records(model, True), ereq.sh.q,
                            ereq.sh.p)
    var edev = NlmeDevice[K](ereq.spec.copy(), ereq.fs.copy(), pop.records(model, True), ereq.sh.q,
                             ereq.sh.p)
    var l7 = _diff_line("FOCE", ehost.evaluate(ephi, True), edev.evaluate(ephi, True), bad)
    _ = edev^
    # FO's posthoc search and diagnostics (nlme_diagnostics_kernel)
    var freq = nlme_request(_as(base, METHOD_FO))
    var fphi = _phi32(freq.phi)
    var fhost = NlmeHost[K](freq.spec.copy(), freq.fs.copy(), pop.records(model, True), freq.sh.q,
                            freq.sh.p)
    var fdev = NlmeDevice[K](freq.spec.copy(), freq.fs.copy(), pop.records(model, True), freq.sh.q,
                             freq.sh.p)
    var l8 = _diff_line("FO", fhost.evaluate(fphi, True), fdev.evaluate(fphi, True), bad)
    var l9 = _diff_line("posthoc diagnostics", fhost.diagnostics(fphi, True, True), fdev.diagnostics(fphi, True, True),
                        bad)
    var l10 = _diff_line("posthoc eta", fhost.etas(), fdev.etas(), bad)
    _ = fdev^
    # Laplace (nlme_objective_laplace_kernel: the third-order trace pass)
    var lreq = nlme_request(_as(base, METHOD_LAPLACE))
    var lphi = _phi32(lreq.phi)
    var lhost = NlmeHost[K](lreq.spec.copy(), lreq.fs.copy(), pop.records(model, True), lreq.sh.q,
                            lreq.sh.p)
    var ldev = NlmeDevice[K](lreq.spec.copy(), lreq.fs.copy(), pop.records(model, True), lreq.sh.q,
                             lreq.sh.p)
    var l11 = _diff_line("Laplace", lhost.evaluate(lphi, True), ldev.evaluate(lphi, True), bad)
    _ = ldev^
    var l12 = _saem_kernels[K](base, model, pop, bad)
    print("nlme kernels: width", what, "subjects", n_sub, "|", l1, "|", l1c, "|", l2, "|", l3, "|", l4, "|", l4s, "|",
          l5, "|", l6, "|", l7, "|", l8, "|", l9, "|", l10, "|", l11, "|", l12)


def _every_kernel[K: Int](base: NlmeSettings, model: Int, dose_cmt: Float32, what: String) raises:
    var bad = 0
    _kernels_at[K](base, model, dose_cmt, 1, what, bad)
    _kernels_at[K](base, model, dose_cmt, 64, what, bad)
    require(bad == 0, String(bad) + " kernel words differ between the host and the device at width " + what
            + " (lines above)")


def test_every_kernel_launches_mk() raises:
    _every_kernel[MK](one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL), MODEL_ONE_CMT, Float32(0.0), "MK")


def test_every_kernel_launches_mk3() raises:
    _every_kernel[MK3](one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL), MODEL_ONE_CMT, Float32(0.0), "MK3")


def test_every_kernel_launches_mkx() raises:
    _every_kernel[MKX](one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL), MODEL_ONE_CMT, Float32(0.0), "MKX")


# Lane nlme-audit-2: each width's own model, not only the one-compartment model run at a wider K: the oral depot
# modes at MK (two compartments), the four modes of the three-compartment oral model at MK3, ALAG1 and F1 at MKX.
# Doses into CMT 1 (the depot).
def test_every_kernel_launches_mk_two_oral() raises:
    _every_kernel[MK](_two_oral_settings(), MODEL_TWO_CMT_ORAL, Float32(1.0), "MK two-cmt oral")


def test_every_kernel_launches_mk3_three_oral() raises:
    _every_kernel[MK3](_three_oral_settings(), MODEL_THREE_CMT_ORAL, Float32(1.0), "MK3 three-cmt oral")


def test_every_kernel_launches_mkx_lag_f() raises:
    _every_kernel[MKX](_lag_f_settings(), MODEL_ONE_CMT_ORAL, Float32(1.0), "MKX ALAG1 F1")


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
