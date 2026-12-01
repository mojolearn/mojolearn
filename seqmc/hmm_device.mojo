# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The hidden Markov models on the device (lane nf-particle-hmm, 2026-12-01). The arithmetic is the bodies of
seqmc/hmm.mojo and seqmc/reduce.mojo; the host column is seqmc/hmm_run.mojo, step for step, so the two columns write
the same words.

ONE UPLOAD PER CALL, K-SIZED TRAFFIC PER ITERATION. The observations, the sequence bounds and the unit plan go up
once; every N-sized step runs on the device: one thread per sequence for the forward, backward and Viterbi
recursions, one per (sequence, chunk of times) for the posteriors and the counts, one per (pair, column) for each
level of the row trees, one per row for the MAP path and the centred products. THE HOST, per call: the driver loops
(EM iterations, tree levels), the K-sized tables and M-step (it uploads the tables and downloads the stats_width
count words and the one total word per iteration, the documented step of an iteration), the integer unit plan.
No host loop over rows, times or sequences.

Module state: the binding's DeviceContext slot (`_SEQ_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from seqmc.arith import F32P, I32P, f32p, i32p, dv
from seqmc.reduce import level_body, level_pairs, REDUCE_SUM
from seqmc.hmm import (
    scratch_width, stats_width, forward_body, backward_body, stats_body, viterbi_body, map_body,
)
from seqmc.hmm_run import (
    HmmRequest, HmmTables, HmmColumn, SeqPlan, em_fit, prepare_tables, HmmParams, centered_row_body,
    RUN_HMM_FIT, RUN_HMM_POSTERIOR, RUN_HMM_VITERBI,
)

#: threads per block of every launch
comptime SEQ_TPB = 256

#: this binding's process DeviceContext slot (one per tier, as every binding names its own)
comptime _SEQ_DEVCTX_SLOT = (
    "MojolearnXSeqmcContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXSeqmcContextFastV1"
)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def grid_for(total: Int) -> Int:
    return max((total + SEQ_TPB - 1) // SEQ_TPB, 1)


# ================================================================ kernels


def k_fwd(kind: Int32, k: Int32, dm: Int32, x: F32P, sym: I32P, off: I32P, lens: I32P, pi: F32P, a: F32P,
          emit: F32P, elog: F32P, econst: F32P, alpha: F32P, bsc: F32P, cs: F32P, scr: F32P, ll: F32P, dead: I32P,
          s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        forward_body(s, Int(kind), Int(k), Int(dm), x, sym, off, lens, pi, a, emit, elog, econst, alpha, bsc, cs,
                     scr, ll, dead)


def k_bwd(k: Int32, dm: Int32, off: I32P, lens: I32P, a: F32P, bsc: F32P, cs: F32P, beta: F32P, scr: F32P,
          dead: I32P, s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        backward_body(s, Int(k), Int(dm), off, lens, a, bsc, cs, beta, scr, dead)


def k_stats(kind: Int32, k: Int32, dm: Int32, x: F32P, sym: I32P, off: I32P, lens: I32P, useq: I32P, ut0: I32P,
            a: F32P, alpha: F32P, beta: F32P, bsc: F32P, cs: F32P, post: F32P, part: F32P, uscr: F32P, dead: I32P,
            counts: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        stats_body(u, Int(kind), Int(k), Int(dm), x, sym, off, lens, useq, ut0, a, alpha, beta, bsc, cs, post, part,
                   uscr, dead, counts != Int32(0))


def k_level(s: F32P, groups: Int32, n: Int32, width: Int32, step: Int32, op: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        level_body(u, s, Int(groups), Int(n), Int(width), Int(step), Int(op))


def k_viterbi(kind: Int32, k: Int32, dm: Int32, x: F32P, sym: I32P, off: I32P, lens: I32P, logpi: F32P,
              loga: F32P, emit: F32P, elog: F32P, econst: F32P, delta: F32P, psi: I32P, path: I32P, scr: F32P,
              lp: F32P, s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        viterbi_body(s, Int(kind), Int(k), Int(dm), x, sym, off, lens, logpi, loga, emit, elog, econst, delta, psi,
                     path, scr, lp)


def k_map(k: Int32, post: F32P, path: I32P, mp: F32P, n: Int32):
    var row = _tid()
    if row < Int(n):
        map_body(row, Int(k), post, path, mp)


def k_copy_f(dst: F32P, src: F32P, n: Int32):
    var i = _tid()
    if i < Int(n):
        dst[i] = src[i]


def k_centered(x: F32P, mean: F32P, d: Int32, full: Int32, dst: F32P, w: Int32, n: Int32):
    var i = _tid()
    if i < Int(n):
        centered_row_body(i, x, mean, Int(d), full != Int32(0), dst + i * Int(w))


# ================================================================ transfers


def up_f(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """`n` host float32 words at `addr` in a new device buffer (one word when there are none); waits."""
    if addr == 0 or n <= 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), n, n,
    )


def up_i(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    if addr == 0 or n <= 0:
        return ctx.enqueue_create_buffer[DType.int32](1)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), n, n,
    )


def up_list(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var out = up_f(ctx, Int(values.unsafe_ptr()), len(values))
    _ = len(values)
    return out^


def new_f(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.float32]:
    return ctx.enqueue_create_buffer[DType.float32](max(n, 1))


def new_i(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int32]:
    return ctx.enqueue_create_buffer[DType.int32](max(n, 1))


def down_f(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    """The first `n` words of `buf` into the host buffer at `addr`; waits."""
    if n <= 0 or addr == 0:
        return
    var view = buf.create_sub_buffer[DType.float32](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], n: Int, addr: Int) raises:
    if n <= 0 or addr == 0:
        return
    var view = buf.create_sub_buffer[DType.int32](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def dev_tree(ctx: DeviceContext, s: F32P, groups: Int, n: Int, width: Int, op: Int) raises:
    """seqmc/reduce.mojo's row tree: one launch per level (the same units as the host's split)."""
    var step = 1
    while step < n:  # driver-loop: over the tree's levels (log2 n)
        var units = groups * level_pairs(n, step) * width
        ctx.enqueue_function[k_level](
            s, Int32(groups), Int32(n), Int32(width), Int32(step), Int32(op), Int32(units),
            grid_dim=(grid_for(units), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        step *= 2


# ================================================================ the device column


struct DeviceHmm(HmmColumn, Movable):
    """The device column of one request: the uploaded inputs and the work buffers, made once per call."""
    var ctx: DeviceContext
    var r: HmmRequest
    var plan: SeqPlan
    var x: DeviceBuffer[DType.float32]
    var sym: DeviceBuffer[DType.int32]
    var off: DeviceBuffer[DType.int32]
    var lens: DeviceBuffer[DType.int32]
    var useq: DeviceBuffer[DType.int32]
    var ut0: DeviceBuffer[DType.int32]
    var alpha: DeviceBuffer[DType.float32]
    var beta: DeviceBuffer[DType.float32]
    var bsc: DeviceBuffer[DType.float32]
    var cs: DeviceBuffer[DType.float32]
    var scr: DeviceBuffer[DType.float32]
    var uscr: DeviceBuffer[DType.float32]
    var part: DeviceBuffer[DType.float32]
    var post: DeviceBuffer[DType.float32]
    var ll: DeviceBuffer[DType.float32]
    var total: DeviceBuffer[DType.float32]
    var dead: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, r: HmmRequest, counts: Bool) raises:
        var plan = SeqPlan(i32p(r.lens), r.s)
        var units = plan.units
        var nk = r.n * r.k
        self.useq = up_i(ctx, Int(plan.useq.unsafe_ptr()), units)
        self.ut0 = up_i(ctx, Int(plan.ut0.unsafe_ptr()), units)
        self.x = up_f(ctx, r.x, r.n * r.dm)
        self.sym = up_i(ctx, r.sym, r.n)
        self.off = up_i(ctx, r.off, r.s)
        self.lens = up_i(ctx, r.lens, r.s)
        self.alpha = new_f(ctx, nk)
        self.beta = new_f(ctx, nk)
        self.bsc = new_f(ctx, nk)
        self.cs = new_f(ctx, r.n)
        self.scr = new_f(ctx, r.s * scratch_width(r.k, r.dm))
        self.uscr = new_f(ctx, units * r.k)
        self.part = new_f(ctx, units * (stats_width(r.kind, r.k, r.dm) if counts else 1))
        self.post = new_f(ctx, nk)
        self.ll = new_f(ctx, r.s)
        self.total = new_f(ctx, r.s)
        self.dead = new_i(ctx, r.s)
        self.ctx = ctx.copy()
        self.r = r.copy()
        self.plan = plan^

    def passes(mut self, t: HmmTables, counts: Bool) raises -> Float32:
        """Forward, backward and the posteriors (and the counts' unit rows when `counts`) on the device; the total
        log-likelihood (the row tree over sequences)."""
        var r = self.r.copy()
        var ctx = self.ctx.copy()
        var pi = up_list(ctx, t.pi)
        var a = up_list(ctx, t.a)
        var emit = up_list(ctx, t.emit)
        var elog = up_list(ctx, t.elog)
        var econst = up_list(ctx, t.econst)
        var s_count = r.s
        ctx.enqueue_function[k_fwd](
            Int32(r.kind), Int32(r.k), Int32(r.dm), self.x.unsafe_ptr(), self.sym.unsafe_ptr(),
            self.off.unsafe_ptr(), self.lens.unsafe_ptr(), pi.unsafe_ptr(), a.unsafe_ptr(), emit.unsafe_ptr(),
            elog.unsafe_ptr(), econst.unsafe_ptr(), self.alpha.unsafe_ptr(), self.bsc.unsafe_ptr(),
            self.cs.unsafe_ptr(), self.scr.unsafe_ptr(), self.ll.unsafe_ptr(), self.dead.unsafe_ptr(),
            Int32(s_count), grid_dim=(grid_for(s_count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        ctx.enqueue_function[k_bwd](
            Int32(r.k), Int32(r.dm), self.off.unsafe_ptr(), self.lens.unsafe_ptr(), a.unsafe_ptr(),
            self.bsc.unsafe_ptr(), self.cs.unsafe_ptr(), self.beta.unsafe_ptr(), self.scr.unsafe_ptr(),
            self.dead.unsafe_ptr(), Int32(s_count), grid_dim=(grid_for(s_count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        var units = self.plan.units
        ctx.enqueue_function[k_stats](
            Int32(r.kind), Int32(r.k), Int32(r.dm), self.x.unsafe_ptr(), self.sym.unsafe_ptr(),
            self.off.unsafe_ptr(), self.lens.unsafe_ptr(), self.useq.unsafe_ptr(), self.ut0.unsafe_ptr(),
            a.unsafe_ptr(), self.alpha.unsafe_ptr(), self.beta.unsafe_ptr(), self.bsc.unsafe_ptr(),
            self.cs.unsafe_ptr(), self.post.unsafe_ptr(), self.part.unsafe_ptr(), self.uscr.unsafe_ptr(),
            self.dead.unsafe_ptr(), Int32(1) if counts else Int32(0), Int32(units),
            grid_dim=(grid_for(units), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        ctx.enqueue_function[k_copy_f](
            self.total.unsafe_ptr(), self.ll.unsafe_ptr(), Int32(s_count),
            grid_dim=(grid_for(s_count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, self.total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, s_count, 1, REDUCE_SUM)
        var got = List[Float32](length=1, fill=Float32(0.0))
        down_f(ctx, self.total, 1, Int(got.unsafe_ptr()))
        down_f(ctx, self.ll, s_count, r.out_loglik)
        down_f(ctx, self.total, 1, r.out_total)
        _ = pi^
        _ = a^
        _ = emit^
        _ = elog^
        _ = econst^
        return got[0]

    def estep(mut self, t: HmmTables, mut counts: List[Float32]) raises -> Float32:
        var total = self.passes(t, True)
        var w = stats_width(self.r.kind, self.r.k, self.r.dm)
        var ctx = self.ctx.copy()
        dev_tree(ctx, self.part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, self.plan.units, w, REDUCE_SUM)
        down_f(ctx, self.part, w, Int(counts.unsafe_ptr()))
        return total

    def feature_moments(mut self, full: Bool, mut mean: List[Float32], mut cov: List[Float32]) raises:
        var ctx = self.ctx.copy()
        var n = self.r.n
        var d = self.r.dm
        var slab = new_f(ctx, n * d)
        ctx.enqueue_function[k_copy_f](
            slab.unsafe_ptr(), self.x.unsafe_ptr(), Int32(n * d),
            grid_dim=(grid_for(n * d), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, slab.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, n, d, REDUCE_SUM)
        var sums = List[Float32](length=d, fill=Float32(0.0))
        down_f(ctx, slab, d, Int(sums.unsafe_ptr()))
        mean = List[Float32](length=d, fill=Float32(0.0))
        for c in range(d):  # small-loop(features)
            mean[c] = dv(sums[c], Float32(n))
        var w = d * d if full else d
        var mbuf = up_list(ctx, mean)
        var prod = new_f(ctx, n * w)
        ctx.enqueue_function[k_centered](
            self.x.unsafe_ptr(), mbuf.unsafe_ptr(), Int32(d), Int32(1) if full else Int32(0), prod.unsafe_ptr(),
            Int32(w), Int32(n), grid_dim=(grid_for(n), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, prod.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, n, w, REDUCE_SUM)
        var psum = List[Float32](length=w, fill=Float32(0.0))
        down_f(ctx, prod, w, Int(psum.unsafe_ptr()))
        var den = Float32(max(n - 1, 1))
        cov = List[Float32](length=w, fill=Float32(0.0))
        for c in range(w):  # small-loop(D or D x D words)
            cov[c] = dv(psum[c], den)
        _ = slab^
        _ = mbuf^
        _ = prod^


def hmm_device(r: HmmRequest) raises:
    """RUN of an HMM request on the device (seqmc/hmm_run.mojo `hmm_host`, step for step)."""
    var ctx = process_ctx[_SEQ_DEVCTX_SLOT]()
    if r.op == RUN_HMM_FIT:
        var col = DeviceHmm(ctx, r, True)
        em_fit(r, col)
        return
    var p = HmmParams(r)
    var t = prepare_tables(r.kind, r.k, r.dm, p)
    if r.op == RUN_HMM_POSTERIOR:
        var col = DeviceHmm(ctx, r, False)
        _ = col.passes(t, False)
        if r.want_map:
            var path = new_i(ctx, r.n)
            var mp = new_f(ctx, r.n)
            ctx.enqueue_function[k_map](
                Int32(r.k), col.post.unsafe_ptr(), path.unsafe_ptr(), mp.unsafe_ptr(), Int32(r.n),
                grid_dim=(grid_for(r.n), 1, 1), block_dim=(SEQ_TPB, 1, 1),
            )
            dev_tree(ctx, mp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, r.n, 1, REDUCE_SUM)
            down_i(ctx, path, r.n, r.out_path)
            down_f(ctx, mp, 1, r.out_mapsum)
            _ = path^
            _ = mp^
        down_f(ctx, col.post, r.n * r.k, r.out_post)
        _ = col^
        return
    if r.op == RUN_HMM_VITERBI:
        var col = DeviceHmm(ctx, r, False)
        var logpi = up_list(ctx, t.logpi)
        var loga = up_list(ctx, t.loga)
        var emit = up_list(ctx, t.emit)
        var elog = up_list(ctx, t.elog)
        var econst = up_list(ctx, t.econst)
        var delta = new_f(ctx, r.n * r.k)
        var psi = new_i(ctx, r.n * r.k)
        var path = new_i(ctx, r.n)
        var lp = new_f(ctx, r.s)
        ctx.enqueue_function[k_viterbi](
            Int32(r.kind), Int32(r.k), Int32(r.dm), col.x.unsafe_ptr(), col.sym.unsafe_ptr(), col.off.unsafe_ptr(),
            col.lens.unsafe_ptr(), logpi.unsafe_ptr(), loga.unsafe_ptr(), emit.unsafe_ptr(), elog.unsafe_ptr(),
            econst.unsafe_ptr(), delta.unsafe_ptr(), psi.unsafe_ptr(), path.unsafe_ptr(), col.scr.unsafe_ptr(),
            lp.unsafe_ptr(), Int32(r.s), grid_dim=(grid_for(r.s), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        down_i(ctx, path, r.n, r.out_path)
        down_f(ctx, lp, r.s, r.out_loglik)
        var tot = new_f(ctx, r.s)
        ctx.enqueue_function[k_copy_f](
            tot.unsafe_ptr(), lp.unsafe_ptr(), Int32(r.s), grid_dim=(grid_for(r.s), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, tot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, r.s, 1, REDUCE_SUM)
        down_f(ctx, tot, 1, r.out_total)
        _ = tot^
        _ = logpi^
        _ = loga^
        _ = emit^
        _ = elog^
        _ = econst^
        _ = delta^
        _ = psi^
        _ = path^
        _ = lp^
        _ = col^
        return
    raise Error("RuntimeError: unknown hidden Markov model request " + String(r.op))
