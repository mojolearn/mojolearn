# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Standalone proof of the Laplace objective by directional passes (lane laplace-scratch-1, experimental;
experiments/laplace_scratch/lap.mojo): five device kernels, the same bodies run on the host, and the product's
present host Laplace (nlme/host_backend.mojo, third-order jets) as the numerical reference.

For each case (one per structural width of the product: MK, MK3, MKX) it prints
  - the present method's OFV and gradient beside the new method's (host), with the largest difference;
  - each kernel's first-launch seconds (Apple's driver compiles a kernel at first use) and the steady time of a
    whole evaluation;
  - the number of output words that differ between the device and the host (hex of each).

Serial on the host by design: this is a measurement driver for the laptop inside its core limit (one process, one
core); the product form runs the subject bodies through `host_parallelize` as nlme/host_backend.mojo does.
"""
from std.memory import bitcast
from std.time import perf_counter_ns
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, f64s
from nlme.layout import (
    MQ, MK, MK3, MKX, OUT_STRIDE, OUT_LO, METHOD_LAPLACE, ERROR_PROPORTIONAL, ERROR_COMBINED, ERROR_COMBINED1,
    MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT_ORAL,
)
from nlme.settings import NlmeSettings, nlme_request
from nlme.host_backend import NlmeHost, _fp, _ip, host_column_sums
from nlme.driver import _phi32
from nlme.jet import NlmeArena
from nlme.spec import NF, NI
from experiments.laplace_scratch.pkh import HdLayout
from experiments.laplace_scratch.hd import HW
from experiments.laplace_scratch.lap import (
    NP2, NP3, CW, lap_stage_search, lap_stage_pair, lap_stage_mid, lap_stage_trace, lap_stage_final,
)

comptime TPB = 32


# ------------------------------------------------------------------------------------------------ device kernels
# The thread's words are the kernel's own (Metal's rule, AGENTS.md part 6; 0.9 KB of numbers and the engine's
# words). The product form takes them from `nlme_thread_arena` (a device workspace on NVIDIA and AMD).

def k_search(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta_in: NF, eta_out: NF,
             n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var lw = Array[Float32, HdLayout.WORDS](uninitialized=True)
    var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    lap_stage_search(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta_in, eta_out, t, NlmeArena(lp, lp + HdLayout.E))
    _ = lw^


def k_pair(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, r2: NF, n_sub: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(n_sub) * NP2:
        return
    var lw = Array[Float32, HdLayout.WORDS](uninitialized=True)
    var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    lap_stage_pair(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, r2, g // NP2, g % NP2,
                   NlmeArena(lp, lp + HdLayout.E))
    _ = lw^


def k_mid(sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, r2: NF, carry: NF, y_out: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    lap_stage_mid(sp, fs, phi, cov, Int(ncov), eta, r2, carry, y_out, t)


def k_trace(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, eta: NF, carry: NF, r3: NF,
            n_sub: Int32):
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(n_sub) * NP3:
        return
    var lw = Array[Float32, HdLayout.WORDS](uninitialized=True)
    var lp: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    lap_stage_trace(sp, fs, phi, rf, ri, off, cov, Int(ncov), eta, carry, r3, g // NP3, g % NP3,
                    NlmeArena(lp, lp + HdLayout.E))
    _ = lw^


def k_final(sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int32, eta: NF, carry: NF, r3: NF, y_out: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    lap_stage_final(sp, fs, phi, cov, Int(ncov), eta, carry, r3, y_out, t)


def _blocks(n: Int) -> Int:
    return (n + TPB - 1) // TPB


def _secs(t0: Int) -> Float64:
    return Float64(perf_counter_ns() - t0) * 1e-9


# ------------------------------------------------------------------------------------------------ the two columns

def host_eval(mut spec: List[Int32], mut fs: List[Float32], mut phi: List[Float32], mut rf: List[Float32],
              mut ri: List[Int32], mut off: List[Int32], mut covl: List[Float32], ncov: Int,
              n_sub: Int) -> List[Float32]:
    """The five stages on the host: the same bodies in the same order."""
    var eta_in = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
    var eta = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
    var r2 = List[Float32](length=n_sub * NP2 * HW, fill=Float32(0.0))
    var r3 = List[Float32](length=n_sub * NP3 * HW, fill=Float32(0.0))
    var carry = List[Float32](length=n_sub * CW, fill=Float32(0.0))
    var y = List[Float32](length=n_sub * OUT_STRIDE, fill=Float32(0.0))
    var lw = List[Float32](length=HdLayout.WORDS, fill=Float32(0.0))
    var lp = _fp(lw)
    var ar = NlmeArena(lp, lp + HdLayout.E)
    var sp = _ip(spec)
    var fsp = _fp(fs)
    var php = _fp(phi)
    var rfp = _fp(rf)
    var rip = _ip(ri)
    var offp = _ip(off)
    var cov = _fp(covl)
    for t in range(n_sub):
        lap_stage_search(sp, fsp, php, rfp, rip, offp, cov, ncov, _fp(eta_in), _fp(eta), t, ar)
    for g in range(n_sub * NP2):
        lap_stage_pair(sp, fsp, php, rfp, rip, offp, cov, ncov, _fp(eta), _fp(r2), g // NP2, g % NP2, ar)
    for t in range(n_sub):
        lap_stage_mid(sp, fsp, php, cov, ncov, _fp(eta), _fp(r2), _fp(carry), _fp(y), t)
    for g in range(n_sub * NP3):
        lap_stage_trace(sp, fsp, php, rfp, rip, offp, cov, ncov, _fp(eta), _fp(carry), _fp(r3), g // NP3, g % NP3, ar)
    for t in range(n_sub):
        lap_stage_final(sp, fsp, php, cov, ncov, _fp(eta), _fp(carry), _fp(r3), _fp(y), t)
    _ = lw^
    return y^


def device_eval(ctx: DeviceContext, spec: List[Int32], fs: List[Float32], phi: List[Float32], rf: List[Float32],
                ri: List[Int32], off: List[Int32], covl: List[Float32], ncov: Int, n_sub: Int,
                what: String) raises -> List[Float32]:
    """The five stages on the device, twice: the first evaluation prints each kernel's first-launch seconds, the
    second the steady time of the whole evaluation. Returns the second evaluation's output words."""
    var d_spec = ctx.enqueue_create_buffer[DType.int32](len(spec))
    var d_fs = ctx.enqueue_create_buffer[DType.float32](len(fs))
    var d_phi = ctx.enqueue_create_buffer[DType.float32](len(phi))
    var d_rf = ctx.enqueue_create_buffer[DType.float32](len(rf))
    var d_ri = ctx.enqueue_create_buffer[DType.int32](len(ri))
    var d_off = ctx.enqueue_create_buffer[DType.int32](len(off))
    var d_cov = ctx.enqueue_create_buffer[DType.float32](len(covl))
    var d_eta_in = ctx.enqueue_create_buffer[DType.float32](n_sub * MQ)
    var d_eta = ctx.enqueue_create_buffer[DType.float32](n_sub * MQ)
    var d_r2 = ctx.enqueue_create_buffer[DType.float32](n_sub * NP2 * HW)
    var d_r3 = ctx.enqueue_create_buffer[DType.float32](n_sub * NP3 * HW)
    var d_carry = ctx.enqueue_create_buffer[DType.float32](n_sub * CW)
    var d_y = ctx.enqueue_create_buffer[DType.float32](n_sub * OUT_STRIDE)
    var zeros = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
    ctx.enqueue_copy(dst_buf=d_spec, src_ptr=spec.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_fs, src_ptr=fs.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_phi, src_ptr=phi.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_rf, src_ptr=rf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_ri, src_ptr=ri.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_off, src_ptr=off.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_cov, src_ptr=covl.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_eta_in, src_ptr=zeros.unsafe_ptr())
    d_r2.enqueue_fill(Float32(0.0))
    d_r3.enqueue_fill(Float32(0.0))
    ctx.synchronize()
    var y = List[Float32](length=n_sub * OUT_STRIDE, fill=Float32(0.0))
    for rep in range(2):  # driver-loop: the first (cold) and the steady evaluation
        var t_all = perf_counter_ns()
        var t0 = perf_counter_ns()
        ctx.enqueue_function[k_search](
            d_spec.unsafe_ptr(), d_fs.unsafe_ptr(), d_phi.unsafe_ptr(), d_rf.unsafe_ptr(), d_ri.unsafe_ptr(),
            d_off.unsafe_ptr(), d_cov.unsafe_ptr(), Int32(ncov), d_eta_in.unsafe_ptr(), d_eta.unsafe_ptr(),
            Int32(n_sub), grid_dim=(_blocks(n_sub), 1, 1), block_dim=(TPB, 1, 1))
        ctx.synchronize()
        var s1 = _secs(t0)
        t0 = perf_counter_ns()
        ctx.enqueue_function[k_pair](
            d_spec.unsafe_ptr(), d_fs.unsafe_ptr(), d_phi.unsafe_ptr(), d_rf.unsafe_ptr(), d_ri.unsafe_ptr(),
            d_off.unsafe_ptr(), d_cov.unsafe_ptr(), Int32(ncov), d_eta.unsafe_ptr(), d_r2.unsafe_ptr(),
            Int32(n_sub), grid_dim=(_blocks(n_sub * NP2), 1, 1), block_dim=(TPB, 1, 1))
        ctx.synchronize()
        var s2 = _secs(t0)
        t0 = perf_counter_ns()
        ctx.enqueue_function[k_mid](
            d_spec.unsafe_ptr(), d_fs.unsafe_ptr(), d_phi.unsafe_ptr(), d_cov.unsafe_ptr(), Int32(ncov),
            d_eta.unsafe_ptr(), d_r2.unsafe_ptr(), d_carry.unsafe_ptr(), d_y.unsafe_ptr(), Int32(n_sub),
            grid_dim=(_blocks(n_sub), 1, 1), block_dim=(TPB, 1, 1))
        ctx.synchronize()
        var s3 = _secs(t0)
        t0 = perf_counter_ns()
        ctx.enqueue_function[k_trace](
            d_spec.unsafe_ptr(), d_fs.unsafe_ptr(), d_phi.unsafe_ptr(), d_rf.unsafe_ptr(), d_ri.unsafe_ptr(),
            d_off.unsafe_ptr(), d_cov.unsafe_ptr(), Int32(ncov), d_eta.unsafe_ptr(), d_carry.unsafe_ptr(),
            d_r3.unsafe_ptr(), Int32(n_sub), grid_dim=(_blocks(n_sub * NP3), 1, 1), block_dim=(TPB, 1, 1))
        ctx.synchronize()
        var s4 = _secs(t0)
        t0 = perf_counter_ns()
        ctx.enqueue_function[k_final](
            d_spec.unsafe_ptr(), d_fs.unsafe_ptr(), d_phi.unsafe_ptr(), d_cov.unsafe_ptr(), Int32(ncov),
            d_eta.unsafe_ptr(), d_carry.unsafe_ptr(), d_r3.unsafe_ptr(), d_y.unsafe_ptr(), Int32(n_sub),
            grid_dim=(_blocks(n_sub), 1, 1), block_dim=(TPB, 1, 1))
        ctx.enqueue_copy(dst_ptr=y.unsafe_ptr(), src_buf=d_y)
        ctx.synchronize()
        var s5 = _secs(t0)
        print("TIME", what, "cold" if rep == 0 else "steady", "search", s1, "pair", s2, "mid", s3, "trace", s4,
              "final", s5, "total", _secs(t_all))
    return y^


def _hex(x: Float32) -> String:
    return hex(bitcast[DType.uint32](x))


def run_case[K: Int](ctx: DeviceContext, what: String, st: NlmeSettings, model: Int, cmt: Float32, n_sub: Int,
                     seed: UInt64) raises:
    var req = nlme_request(st)
    var pop = Population(n_sub, Float32(100.0), Float32(0.0), cmt)
    var sim = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, False), req.sh.q, req.sh.p)
    simulate_into(sim, pop, req, seed)
    # the present method (third-order jets) on the host: the numerical reference
    var old = NlmeHost[K](req.spec.copy(), req.fs.copy(), pop.records(model, True), req.sh.q, req.sh.p)
    var phi = _phi32(req.phi)
    var a = old.evaluate(phi.copy(), True)
    var rec = pop.records(model, True)
    var spec = req.spec.copy()
    var fs = req.fs.copy()
    var yh = host_eval(spec, fs, phi, rec.rf, rec.ri, rec.sub_off, rec.sub_cov, rec.ncov, rec.n_sub)
    var b = host_column_sums(_fp(yh), rec.n_sub, OUT_STRIDE, OUT_STRIDE, OUT_LO)
    var p = req.sh.p
    var worst = Float64(0.0)
    print("CASE", what, "subjects", rec.n_sub, "records", rec.n_rec, "q", req.sh.q, "p", p)
    print("  OFV present", Float64(a[0]) + Float64(a[OUT_LO]), "new", Float64(b[0]) + Float64(b[OUT_LO]))
    for i in range(1, 1 + p):
        var d = abs(Float64(a[i]) - Float64(b[i]))
        var rel = d / max(Float64(1.0), abs(Float64(a[i])))
        if rel > worst:
            worst = rel
        print("  grad", i - 1, "present", a[i], "new", b[i])
    print("  GRADIENT largest |present - new| / max(1, |present|):", worst)
    var yd = device_eval(ctx, spec, fs, phi, rec.rf, rec.ri, rec.sub_off, rec.sub_cov, rec.ncov, rec.n_sub, what)
    var bad = 0
    for i in range(len(yh)):
        if bitcast[DType.uint32](yh[i]) != bitcast[DType.uint32](yd[i]):
            bad += 1
            if bad <= 8:
                print("  word", i, "host", _hex(yh[i]), yh[i], "device", _hex(yd[i]), yd[i])
    print("BITS", what, bad, "of", len(yh), "output words differ between the device and the host; OFV word 0 host",
          _hex(yh[0]))


def _two_oral_settings() -> NlmeSettings:
    """Two compartments oral (KA 1.5, CL 2, V1 10, Q 3, V2 30), exponential etas on KA, CL and V1 with a full
    OMEGA, combined error."""
    var st = NlmeSettings(MODEL_TWO_CMT_ORAL, METHOD_LAPLACE, ERROR_COMBINED)
    st.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0)
    st.eta_of[0] = 0
    st.eta_of[1] = 1
    st.eta_of[2] = 2
    st.q = 3
    st.omega = f64s(0.09, 0.04, 0.04)
    st.sigma = f64s(0.01, 0.01)
    st.max_iter = 50
    st.tol = 1e-6
    return st^


def _three_oral_settings() -> NlmeSettings:
    """checks/native_tests/nlme_check.mojo `_three_settings` (oral) for Laplace."""
    var st = NlmeSettings(MODEL_THREE_CMT_ORAL, METHOD_LAPLACE, ERROR_PROPORTIONAL)
    st.theta = f64s(1.5, 2.0, 10.0, 3.0, 30.0, 0.5, 50.0)
    st.eta_of[1] = 0
    st.eta_of[2] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    st.sigma = f64s(0.01)
    st.c = 1
    st.cov_param[0] = 1
    st.cov_col[0] = 0
    st.cov_ref[0] = 70.0
    st.cov_init[0] = 0.75
    st.max_iter = 50
    st.tol = 1e-6
    return st^


def _ext_settings() -> NlmeSettings:
    """checks/native_tests/nlme_gaps2_check.mojo `_oral_dose_settings` (ALAG1 and F1 estimated) with the combined
    error whose standard deviations add: the extended width."""
    var st = NlmeSettings(MODEL_ONE_CMT_ORAL, METHOD_LAPLACE, ERROR_COMBINED1)
    st.dose_alag = True
    st.dose_f = True
    st.theta = f64s(1.2, 2.0, 20.0, 0.4, 0.8)
    st.eta_of[1] = 0
    st.eta_of[3] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    st.sigma = f64s(0.01, 0.01)
    st.max_iter = 40
    st.tol = 1e-7
    return st^


def main() raises:
    var ctx = DeviceContext()
    run_case[MK](ctx, "MK-one-cmt", one_cmt_settings(METHOD_LAPLACE, ERROR_COMBINED), MODEL_ONE_CMT, Float32(0.0), 6,
                 UInt64(11))
    run_case[MK](ctx, "MK-two-oral-q3", _two_oral_settings(), MODEL_TWO_CMT_ORAL, Float32(1.0), 6, UInt64(13))
    run_case[MK3](ctx, "MK3-three-oral", _three_oral_settings(), MODEL_THREE_CMT_ORAL, Float32(1.0), 6, UInt64(17))
    run_case[MKX](ctx, "MKX-lag-f-combined1", _ext_settings(), MODEL_ONE_CMT_ORAL, Float32(1.0), 12, UInt64(17))
