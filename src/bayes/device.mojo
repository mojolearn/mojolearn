# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The samplers on the device (lane nf-mcmc, 2026-12-01): the device column of a sampling request. The arithmetic
is the bodies of bayes/samplers.mojo and bayes/models.mojo; the host column is bayes/run.mojo `run_host`, segment
for segment, so the two columns write the same words.

ONE UPLOAD, ONE DOWNLOAD PER OUTPUT. The plan words, the two data buffers and the caller's initial points go up once
per call; every chain's workspace lives in one device buffer for the whole run.
  k_init       one thread per chain: init_body (the start, the first step-size search)
  k_segment    one thread per chain: segment_body over the segment's iterations, then the segment's event (a
               window end, the end of warmup)
  k_constrain  one thread per kept draw: constrain_body into the named outputs
  k_final      one thread per chain: final_body (position, step size, inverse mass, status)
THE HOST, per call: the precision matrix of the multivariate normal target (k x k, bayes/run.mojo `mvn_precision`),
the schedule (integers), the driver loop over the segments (`# driver-loop` below), and the chains' status words
(one per chain). No host loop over iterations inside a segment, draws or rows.

Module state: the binding's DeviceContext slot (`_BAYES_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from bayes.common import F32P, I64P, fp
from bayes.models import MODEL_MVN, MODEL_MAX_SITES, model_data_words, constrain_body
from bayes.usermodel_view import plan_model_at  # lane nf-usermodels: a user model's view names its chain's scratch
from bayes.schedule import Schedule, EVENT_WINDOW_END, EVENT_WARMUP_END
from bayes.samplers import (
    plan_read, plan_model, init_body, segment_body, window_end_body, warmup_end_body, final_body, PL_COUNT,
    EF_COUNT, EI_COUNT,
)
from bayes.run import WordReader, McmcRequest, RUN_MCMC, request_schedule, data_b, status_check

#: threads per block of every launch (a chain is a heavy thread: small blocks keep many SMs busy)
comptime BAYES_TPB = 64

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _BAYES_DEVCTX_SLOT = (
    "MojolearnXBayesContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXBayesContextFastV1"
)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(total: Int) -> Int:
    return (total + BAYES_TPB - 1) // BAYES_TPB


# ================================================================ kernels


def k_init[DENSE: Bool](plan: I64P, a: F32P, b: F32P, ws: F32P, init: F32P):
    var c = _tid()
    var pl = plan_read(plan)
    if c >= pl.chains:
        return
    init_body[DENSE](pl,plan_model_at(pl, a, b, ws.unsafe_offset(c * pl.stride)), c, ws.unsafe_offset(c * pl.stride), init)


def k_segment[DENSE: Bool](plan: I64P, a: F32P, b: F32P, ws: F32P, out_u: F32P, ef: F32P, ei: I64P, it0: Int32,
                           it1: Int32, event: Int32):
    var c = _tid()
    var pl = plan_read(plan)
    if c >= pl.chains:
        return
    var m = plan_model_at(pl, a, b, ws.unsafe_offset(c * pl.stride))
    var w = ws.unsafe_offset(c * pl.stride)
    segment_body[DENSE](pl, m, c, Int(it0), Int(it1), w, out_u, ef, ei)
    if Int(event) == EVENT_WINDOW_END:
        window_end_body[DENSE](pl, m, c, Int(it1) - 1, w)
    elif Int(event) == EVENT_WARMUP_END:
        warmup_end_body(pl, w)


def k_constrain(plan: I64P, a: F32P, b: F32P, out_u: F32P, sites: F32P, o1: Int32, o2: Int32, o3: Int32,
                draws: Int32):
    """One thread per kept draw. The four named outputs are one buffer passed ONCE (site t at word offset o_t,
    site 0 at 0): two views of one buffer are never passed as two mutable arguments of a launch."""
    var t = _tid()
    if t >= Int(draws):
        return
    var pl = plan_read(plan)
    constrain_body(plan_model(pl, a, b), out_u.unsafe_offset(t * pl.d), t, Int(draws), sites, sites.unsafe_offset(Int(o1)),
                   sites.unsafe_offset(Int(o2)), sites.unsafe_offset(Int(o3)))


def k_final(plan: I64P, ws: F32P, pos: F32P, step: F32P, invm: F32P, status: F32P):
    var c = _tid()
    var pl = plan_read(plan)
    if c >= pl.chains:
        return
    final_body(pl, c, ws.unsafe_offset(c * pl.stride), pos, step, invm, status)


# ================================================================ transfers


def _up_f(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """`n` host float32 words at `addr` (a buffer the door or the run owns for the call) in a new device buffer."""
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def _up_i(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int64]:
    return transfer_upload_ptr[DType.int64](
        ctx, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def _down_f(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], offset: Int, n: Int, addr: Int) raises:
    """Words [offset, offset + n) of `buf` into the host buffer at `addr`; waits."""
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.float32](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int64], offset: Int, n: Int, addr: Int) raises:
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.int64](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


# ================================================================ the device column


def _launch_chains[DENSE: Bool](ctx: DeviceContext, sch: Schedule, chains: Int, mut plan: DeviceBuffer[DType.int64],
                                mut a: DeviceBuffer[DType.float32], mut b: DeviceBuffer[DType.float32],
                                mut ws: DeviceBuffer[DType.float32], mut init: DeviceBuffer[DType.float32],
                                mut out_u: DeviceBuffer[DType.float32], mut ef: DeviceBuffer[DType.float32],
                                mut ei: DeviceBuffer[DType.int64]) raises:
    """Queue every chain's start, then one launch per segment. The caller owns the buffers past its waits."""
    ctx.enqueue_function[k_init[DENSE]](
        plan.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), ws.unsafe_ptr(), init.unsafe_ptr(),
        grid_dim=(_grid(chains), 1, 1), block_dim=(BAYES_TPB, 1, 1),
    )
    for s in range(len(sch.starts)):  # driver-loop: over the schedule's segments (each one launch)
        ctx.enqueue_function[k_segment[DENSE]](
            plan.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), ws.unsafe_ptr(), out_u.unsafe_ptr(), ef.unsafe_ptr(),
            ei.unsafe_ptr(), Int32(sch.starts[s]), Int32(sch.ends[s]), Int32(sch.events[s]),
            grid_dim=(_grid(chains), 1, 1), block_dim=(BAYES_TPB, 1, 1),
        )


def run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column (the GPU binding's typed table, bayes/native_entry.mojo operation 0)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op != RUN_MCMC:
        raise Error("RuntimeError: unknown sampling request " + String(op))
    var q = McmcRequest.read(reader)
    var sch = request_schedule(q)
    var pl = q.plan_view()
    var prec = List[Float32]()
    var b_addr = data_b(q, pl, prec)
    var ctx = process_ctx[_BAYES_DEVCTX_SLOT]()
    var chains = pl.chains
    var d = pl.d
    var kept = pl.kept
    var draws = chains * kept
    var plan = _up_i(ctx, Int(q.plan.unsafe_ptr()), PL_COUNT)
    var a = _up_f(ctx, q.a, model_data_words(pl.kind, pl.n, pl.p, False))
    var b = _up_f(ctx, b_addr, model_data_words(pl.kind, pl.n, pl.p, True))
    var init = _up_f(ctx, q.init, chains * d if q.init != 0 else 0)
    var ws = ctx.enqueue_create_buffer[DType.float32](max(chains * pl.stride, 1))
    var out_u = ctx.enqueue_create_buffer[DType.float32](max(draws * d, 1))
    var ef = ctx.enqueue_create_buffer[DType.float32](max(EF_COUNT * draws, 1))
    var ei = ctx.enqueue_create_buffer[DType.int64](max(EI_COUNT * draws, 1))
    if pl.dense:  # once per call: the mass matrix's form is a compile-time word of the two kernels
        _launch_chains[True](ctx, sch, chains, plan, a, b, ws, init, out_u, ef, ei)
    else:
        _launch_chains[False](ctx, sch, chains, plan, a, b, ws, init, out_u, ef, ei)
    # the named outputs: one device buffer, site t at offset off[t] (draws x size_t words each)
    var off = List[Int](length=MODEL_MAX_SITES + 1, fill=0)
    for t in range(MODEL_MAX_SITES):  # small-loop(the four sites)
        off[t + 1] = off[t] + draws * q.size[t]
    var sites = ctx.enqueue_create_buffer[DType.float32](max(off[MODEL_MAX_SITES], 1))
    if draws > 0:
        ctx.enqueue_function[k_constrain](
            plan.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), out_u.unsafe_ptr(), sites.unsafe_ptr(),
            Int32(off[1]), Int32(off[2]), Int32(off[3]), Int32(draws),
            grid_dim=(_grid(draws), 1, 1), block_dim=(BAYES_TPB, 1, 1),
        )
        for t in range(MODEL_MAX_SITES):  # small-loop(the four sites: one download each)
            if q.size[t] > 0 and q.site[t] != 0:
                _down_f(ctx, sites, off[t], draws * q.size[t], q.site[t])
        for f in range(EF_COUNT):  # small-loop(the float extra fields: one download each)
            _down_f(ctx, ef, f * draws, draws, q.ef[f])
        for f in range(EI_COUNT):  # small-loop(the integer extra fields: one download each)
            _down_i(ctx, ei, f * draws, draws, q.ei[f])
    var pos = ctx.enqueue_create_buffer[DType.float32](max(chains * d, 1))
    var step = ctx.enqueue_create_buffer[DType.float32](max(chains, 1))
    var mass_words = chains * d * (d if pl.dense else 1)  # each chain's inverse mass: its diagonal or its matrix
    var invm = ctx.enqueue_create_buffer[DType.float32](max(mass_words, 1))
    var stat = ctx.enqueue_create_buffer[DType.float32](max(chains, 1))
    ctx.enqueue_function[k_final](
        plan.unsafe_ptr(), ws.unsafe_ptr(), pos.unsafe_ptr(), step.unsafe_ptr(), invm.unsafe_ptr(), stat.unsafe_ptr(),
        grid_dim=(_grid(chains), 1, 1), block_dim=(BAYES_TPB, 1, 1),
    )
    var status = List[Float32](length=max(chains, 1), fill=Float32(0.0))
    _down_f(ctx, pos, 0, chains * d, q.out_pos)
    _down_f(ctx, step, 0, chains, q.out_step)
    _down_f(ctx, invm, 0, mass_words, q.out_invm)
    _down_f(ctx, stat, 0, chains, Int(status.unsafe_ptr()))
    status_check(fp(Int(status.unsafe_ptr())), chains)
    # every buffer a queued launch read stays named until the downloads above waited
    _ = plan^
    _ = a^
    _ = b^
    _ = init^
    _ = ws^
    _ = out_u^
    _ = ef^
    _ = ei^
    _ = sites^
    _ = pos^
    _ = step^
    _ = invm^
    _ = stat^
    _ = len(prec)
    _ = len(status)
    _ = len(q.plan)
