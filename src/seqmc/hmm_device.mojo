# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The hidden Markov models on the device (lane nf-particle-hmm, 2026-12-01). The arithmetic is the bodies of
seqmc/hmm.mojo and seqmc/reduce.mojo; the host column is seqmc/hmm_run.mojo, step for step, so the two columns write
the same words.

ONE UPLOAD PER CALL, NO TRAFFIC PER ITERATION (lane cov-nf-a, 2026-12-01, the GPU-gap round). The observations, the
sequence bounds, the unit plan and the parameter slab go up once; every step runs on the device: one thread per
sequence for the forward, backward and Viterbi recursions, one per (sequence, chunk of times) for the posteriors and
the counts, one per (pair, column) for each level of the row trees, one per row for the MAP path and the centred
products, one per state for the tables, the start and the M-step (seqmc/hmm_em.mojo), one for the iteration's
control. THE HOST: the driver loops (EM iterations, tree levels), the integer unit plan, one control word read every
HMM_STOP_CHECK iterations (to stop launching after convergence: every kernel of a stopped fit returns at once), and
the fitted parameters, history and control read once at the end. No host loop over rows, times, sequences or a
downloaded buffer.

Module state: the binding's DeviceContext slot (`_SEQ_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.atomic import Atomic
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from seqmc.arith import F32P, I32P, I64P, f32p, i32p, i64p
from seqmc.reduce import level_body, level_pairs, REDUCE_SUM
from seqmc.hmm import (
    EMIT_GAUSSIAN, scratch_width, stats_width, forward_body, backward_body, stats_body, viterbi_body, map_body,
)
from seqmc.hmm_em import (
    HMM_P_COVARS, HMM_C_STOP, HMM_C_ITER, HMM_C_CONV, HMM_C_WORDS, HMM_RUNNING, HMM_REFUSED, HMM_STOP_CHECK, prm_pi,
    prm_a, prm_emit, prm_words, tab_logpi, tab_loga, tab_elog, tab_econst, tab_words, state_scratch, hmm_div_body,
    hmm_tables_body, hmm_init_body, hmm_mstep_body, hmm_control_body, hmm_guard_body, hmm_refusal, HMM_P_EMIT,
    HMM_KMEANS_N_INIT, HMM_KMEANS_MAX_ITER, HMM_KMEANS_TOL, HMM_KMEANS_OVERSAMPLING,
)
# audit untangle2-meta (2026-12-09, OWED O10): the cluster family's resident k-means through its seam (the direct call in the
# single library; the cluster unit's, on this context and these buffers, in a split build), once per fit
from cluster.seam_kmeans_resident import seam_kmeans_fit_rows_resident
from cluster.impl.kmeans_params import INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED
from seqmc.hmm_run import (
    HmmRequest, SeqPlan, centered_row_body, slab_in, slab_out, RUN_HMM_FIT, RUN_HMM_POSTERIOR, RUN_HMM_VITERBI,
    HMM_OUT_ITER, HMM_OUT_CONVERGED,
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


def k_fwd(kind: Int32, k: Int32, dm: Int32, x: F32P, sym: I32P, off: I32P, lens: I32P, prm: F32P, tab: F32P,
          alpha: F32P, bsc: F32P, cs: F32P, scr: F32P, ll: F32P, dead: I32P, s_count: Int32, ci: I32P):
    """One sequence's forward recursion; the parameters and tables are read from their slabs (seqmc/hmm_em.mojo).
    A stopped fit (`ci`'s stop word) returns at once."""
    var s = _tid()
    if s >= Int(s_count) or ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    var kk = Int(k)
    var d = Int(dm)
    forward_body(s, Int(kind), kk, d, x, sym, off, lens, prm.unsafe_offset(prm_pi(kk, d)), prm.unsafe_offset(prm_a(kk, d)),
                 prm.unsafe_offset(prm_emit(kk, d)), tab.unsafe_offset(tab_elog(kk, d)), tab.unsafe_offset(tab_econst(kk, d)), alpha, bsc, cs, scr, ll, dead)


def k_bwd(k: Int32, dm: Int32, off: I32P, lens: I32P, prm: F32P, bsc: F32P, cs: F32P, beta: F32P, scr: F32P,
          dead: I32P, s_count: Int32, ci: I32P):
    var s = _tid()
    if s >= Int(s_count) or ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    backward_body(s, Int(k), Int(dm), off, lens, prm.unsafe_offset(prm_a(Int(k), Int(dm))), bsc, cs, beta, scr, dead)


def k_stats(kind: Int32, k: Int32, dm: Int32, x: F32P, sym: I32P, off: I32P, lens: I32P, useq: I32P, ut0: I32P,
            prm: F32P, alpha: F32P, beta: F32P, bsc: F32P, cs: F32P, post: F32P, part: F32P, uscr: F32P, dead: I32P,
            counts: Int32, units: Int32, ci: I32P):
    var u = _tid()
    if u >= Int(units) or ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    stats_body(u, Int(kind), Int(k), Int(dm), x, sym, off, lens, useq, ut0, prm.unsafe_offset(prm_a(Int(k), Int(dm))), alpha,
               beta, bsc, cs, post, part, uscr, dead, counts != Int32(0))


def k_level(s: F32P, groups: Int32, n: Int32, width: Int32, step: Int32, op: Int32, units: Int32):
    var u = _tid()
    if u < Int(units):
        level_body(u, s, Int(groups), Int(n), Int(width), Int(step), Int(op))


def k_viterbi(kind: Int32, k: Int32, dm: Int32, x: F32P, sym: I32P, off: I32P, lens: I32P, prm: F32P, tab: F32P,
              delta: F32P, psi: I32P, path: I32P, scr: F32P, lp: F32P, s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        var kk = Int(k)
        var d = Int(dm)
        viterbi_body(s, Int(kind), kk, d, x, sym, off, lens, tab.unsafe_offset(tab_logpi(kk, d)), tab.unsafe_offset(tab_loga(kk, d)),
                     prm.unsafe_offset(prm_emit(kk, d)), tab.unsafe_offset(tab_elog(kk, d)), tab.unsafe_offset(tab_econst(kk, d)), delta, psi, path, scr, lp)


def k_map(k: Int32, post: F32P, path: I32P, mp: F32P, n: Int32):
    var row = _tid()
    if row < Int(n):
        map_body(row, Int(k), post, path, mp)


def k_copy_f(dst: F32P, src: F32P, n: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i]


def k_centered(x: F32P, mean: F32P, d: Int32, full: Int32, dst: F32P, w: Int32, n: Int32):
    var i = _tid()
    if i < Int(n):
        centered_row_body(i, x, mean, Int(d), full != Int32(0), dst.unsafe_offset(i * Int(w)))


def k_div(src: F32P, dst: F32P, den: Float32, n: Int32):
    var i = _tid()
    if i < Int(n):
        hmm_div_body(i, src, dst, den)


def k_tables(kind: Int32, k: Int32, dm: Int32, prm: F32P, tab: F32P, status: I32P, ws: F32P, sw: Int32, ci: I32P):
    """One thread per state: `hmm_tables_body`. A stopped fit returns at once."""
    var j = _tid()
    if j >= Int(k) or ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    hmm_tables_body(j, Int(kind), Int(k), Int(dm), prm, tab, status, ws.unsafe_offset(j * Int(sw)))


def k_guard(k: Int32, status: I32P, ci: I32P):
    """One thread: the tables' refusal of a single call (`hmm_guard_body`)."""
    if _tid() == 0:
        hmm_guard_body(Int(k), status, ci)


def k_init(kind: Int32, k: Int32, dm: Int32, n: Int32, iflags: Int32, seed: Int64, spherical: Int32,
           min_covar: Float32, centers: F32P, cov: F32P, prm: F32P, ws: F32P, sw: Int32):
    """One thread per state: `hmm_init_body` (`centers`: the k-means means, K x D)."""
    var j = _tid()
    if j < Int(k):
        hmm_init_body(j, Int(kind), Int(k), Int(dm), Int(n), Int(iflags), UInt64(seed), spherical != Int32(0),
                      min_covar, centers, cov, prm, ws.unsafe_offset(j * Int(sw)))


def k_mstep(kind: Int32, k: Int32, dm: Int32, pflags: Int32, spherical: Int32, start_prior: Float32,
            trans_prior: Float32, emit_prior: Float32, means_prior: Float32, means_weight: Float32,
            covars_prior: Float32, covars_weight: Float32, part: F32P, prm: F32P, ws: F32P, sw: Int32, ci: I32P):
    """One thread per state: `hmm_mstep_body` from the counts' tree (row 0 of `part`). A stopped fit returns."""
    var j = _tid()
    if j >= Int(k) or ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    hmm_mstep_body(j, Int(kind), Int(k), Int(dm), Int(pflags), spherical != Int32(0), start_prior, trans_prior,
                   emit_prior, means_prior, means_weight, covars_prior, covars_weight, part, prm, ws.unsafe_offset(j * Int(sw)))


def k_control(it: Int32, n_iter: Int32, tol: Float32, k: Int32, total: F32P, status: I32P, hist: F32P, ci: I32P,
              cf: F32P):
    """One thread: the end of an iteration (`hmm_control_body`)."""
    if _tid() == 0:
        hmm_control_body(Int(it), Int(n_iter), tol, Int(k), total, status, hist, ci, cf)


# ================================================================ transfers


def up_f(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """`n` host float32 words at `addr` in a new device buffer (one word when there are none); waits."""
    if addr == 0 or n <= 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    if addr < 0:  # a hand-off slot's rows (lane w833): one copy, device to device, in stream order
        var held = ctx.enqueue_create_buffer[DType.float32](n)
        fold_x_fill(ctx, held, addr, n)
        return held^
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), n, n,
    )


def up_i(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    if addr == 0 or n <= 0:
        return ctx.enqueue_create_buffer[DType.int32](1)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), n, n,
    )


#: `k_symbols`' word for a value that is no symbol: above every symbol (below 2^24)
comptime _NO_SYMBOL = Int32(2147483647)


def k_symbols(x: F32P, dst: I32P, top: I32P, n: Int32):
    """dst[i] = the symbol of the float32 word x[i]; top[0] the largest one, `_NO_SYMBOL` when a word is no
    non-negative integer below 2^24 (seqmc/seqmc_member.mojo `seqmc_symbols`, the host rows' test)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var v = x[unsafe_offset=i]
    var s = _NO_SYMBOL
    if v >= Float32(0.0) and v < Float32(16777216.0) and Float32(Int32(v)) == v:
        s = Int32(v)
        dst[unsafe_offset=i] = s
    _ = Atomic.max(top, s)


def up_symbols(ctx: DeviceContext, word: Int, n: Int, symbols: Int) raises -> DeviceBuffer[DType.int32]:
    """A CategoricalHMM's observations out of a hand-off slot (lane w833): its float32 column as int32 symbols, made and
    tested on the device, refused in the host column's words (one word read back)."""
    var held = up_f(ctx, word, n)
    var dst = new_i(ctx, n)
    var top = new_i(ctx, 1)
    enqueue_fill(ctx, top, Int32(-1))
    ctx.enqueue_function[k_symbols](held.unsafe_ptr(), dst.unsafe_ptr(), top.unsafe_ptr(), Int32(n),
                                    grid_dim=(grid_for(n), 1, 1), block_dim=(SEQ_TPB, 1, 1))
    var found = List[Int32](length=1, fill=Int32(-1))
    down_i(ctx, top, 1, Int(found.unsafe_ptr()))
    _ = held^  # read by the launch above, which the read waited for
    _ = top^
    if found[0] == _NO_SYMBOL:
        raise Error("ValueError: CategoricalHMM: symbols must be non-negative integers below 16777216")
    if Int(found[0]) >= symbols:
        raise Error("ValueError: CategoricalHMM: Largest symbol is " + String(Int(found[0])) + " but the model only "
                    + "emits symbols up to " + String(symbols - 1))
    return dst^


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


struct DeviceHmm(Movable):
    """The device column of one request: the uploaded inputs, the parameter and table slabs and the work buffers,
    made once per call."""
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
    var prm: DeviceBuffer[DType.float32]
    var tab: DeviceBuffer[DType.float32]
    var status: DeviceBuffer[DType.int32]
    var ws: DeviceBuffer[DType.float32]
    var ci: DeviceBuffer[DType.int32]
    var cf: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, r: HmmRequest, counts: Bool) raises:
        var plan = SeqPlan(i32p(r.lens), r.s)
        var units = plan.units
        var nk = r.n * r.k
        self.useq = up_i(ctx, Int(plan.useq.unsafe_ptr()), units)
        self.ut0 = up_i(ctx, Int(plan.ut0.unsafe_ptr()), units)
        self.x = up_f(ctx, r.x, r.n * r.dm)
        self.sym = up_i(ctx, r.sym, r.n) if r.sym >= 0 else up_symbols(ctx, r.sym, r.n, r.dm)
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
        # the parameter slab (once per call), the tables, the per-state status and scratch, the control words
        var prm_list = slab_in(r)
        self.prm = up_list(ctx, prm_list)
        self.tab = new_f(ctx, tab_words(r.k, r.dm))
        self.status = new_i(ctx, r.k)
        self.ws = new_f(ctx, r.k * state_scratch(r.k, r.dm))
        var ci0 = List[Int32](length=HMM_C_WORDS, fill=Int32(0))
        if r.op == RUN_HMM_FIT and r.n_iter == 0:
            ci0[HMM_C_CONV] = Int32(1)
        self.ci = up_i(ctx, Int(ci0.unsafe_ptr()), HMM_C_WORDS)
        var cf0 = List[Float32](length=1, fill=Float32(0.0))
        self.cf = up_list(ctx, cf0)
        _ = len(prm_list)
        _ = len(ci0)
        self.ctx = ctx.copy()
        self.r = r.copy()
        self.plan = plan^

    def tables(mut self) raises:
        """The table slab of the current parameters, one thread per state (`hmm_tables_body`)."""
        var r = self.r.copy()
        self.ctx.enqueue_function[k_tables](
            Int32(r.kind), Int32(r.k), Int32(r.dm), self.prm.unsafe_ptr(), self.tab.unsafe_ptr(),
            self.status.unsafe_ptr(), self.ws.unsafe_ptr(), Int32(state_scratch(r.k, r.dm)), self.ci.unsafe_ptr(),
            grid_dim=(grid_for(r.k), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )

    def passes(mut self, counts: Bool) raises:
        """Forward, backward and the posteriors (and the counts' unit rows when `counts`) on the device, from the
        slabs; the total log-likelihood into total[0] (the row tree over sequences). Nothing is read back."""
        var r = self.r.copy()
        var ctx = self.ctx.copy()
        var s_count = r.s
        ctx.enqueue_function[k_fwd](
            Int32(r.kind), Int32(r.k), Int32(r.dm), self.x.unsafe_ptr(), self.sym.unsafe_ptr(),
            self.off.unsafe_ptr(), self.lens.unsafe_ptr(), self.prm.unsafe_ptr(), self.tab.unsafe_ptr(),
            self.alpha.unsafe_ptr(), self.bsc.unsafe_ptr(), self.cs.unsafe_ptr(), self.scr.unsafe_ptr(),
            self.ll.unsafe_ptr(), self.dead.unsafe_ptr(), Int32(s_count), self.ci.unsafe_ptr(),
            grid_dim=(grid_for(s_count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        ctx.enqueue_function[k_bwd](
            Int32(r.k), Int32(r.dm), self.off.unsafe_ptr(), self.lens.unsafe_ptr(), self.prm.unsafe_ptr(),
            self.bsc.unsafe_ptr(), self.cs.unsafe_ptr(), self.beta.unsafe_ptr(), self.scr.unsafe_ptr(),
            self.dead.unsafe_ptr(), Int32(s_count), self.ci.unsafe_ptr(),
            grid_dim=(grid_for(s_count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        var units = self.plan.units
        ctx.enqueue_function[k_stats](
            Int32(r.kind), Int32(r.k), Int32(r.dm), self.x.unsafe_ptr(), self.sym.unsafe_ptr(),
            self.off.unsafe_ptr(), self.lens.unsafe_ptr(), self.useq.unsafe_ptr(), self.ut0.unsafe_ptr(),
            self.prm.unsafe_ptr(), self.alpha.unsafe_ptr(), self.beta.unsafe_ptr(), self.bsc.unsafe_ptr(),
            self.cs.unsafe_ptr(), self.post.unsafe_ptr(), self.part.unsafe_ptr(), self.uscr.unsafe_ptr(),
            self.dead.unsafe_ptr(), Int32(1) if counts else Int32(0), Int32(units), self.ci.unsafe_ptr(),
            grid_dim=(grid_for(units), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        ctx.enqueue_function[k_copy_f](
            self.total.unsafe_ptr(), self.ll.unsafe_ptr(), Int32(s_count),
            grid_dim=(grid_for(s_count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, self.total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, s_count, 1, REDUCE_SUM)

    def refused(mut self) raises:
        """A call's refusal: the guard over the tables' status words (one thread), its control words read once, and
        the refusal raised (the host column raises before running; the outputs of a refused call are not used)."""
        var ctx = self.ctx.copy()
        ctx.enqueue_function[k_guard](
            Int32(self.r.k), self.status.unsafe_ptr(), self.ci.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        var words = List[Int32](length=HMM_C_WORDS, fill=Int32(0))
        down_i(ctx, self.ci, HMM_C_WORDS, Int(words.unsafe_ptr()))
        if words[HMM_C_STOP] == Int32(HMM_REFUSED):
            raise Error(hmm_refusal(i32p(Int(words.unsafe_ptr()))))
        _ = len(words)

    def moments(mut self, full: Bool) raises -> DeviceBuffer[DType.float32]:
        """np.cov's matrix (ddof 1) of the Gaussian observations on the device: the row tree of the rows, the means
        (`hmm_div_body`), the centred products, their row tree and the division (`hmm_div_body`). Nothing is read
        back: D or D x D words stay on the device for the start."""
        var ctx = self.ctx.copy()
        var n = self.r.n
        var d = self.r.dm
        var slab = new_f(ctx, n * d)
        ctx.enqueue_function[k_copy_f](
            slab.unsafe_ptr(), self.x.unsafe_ptr(), Int32(n * d),
            grid_dim=(grid_for(n * d), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, slab.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, n, d, REDUCE_SUM)
        var mean = new_f(ctx, d)
        ctx.enqueue_function[k_div](
            slab.unsafe_ptr(), mean.unsafe_ptr(), Float32(n), Int32(d),
            grid_dim=(grid_for(d), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        var w = d * d if full else d
        var prod = new_f(ctx, n * w)
        ctx.enqueue_function[k_centered](
            self.x.unsafe_ptr(), mean.unsafe_ptr(), Int32(d), Int32(1) if full else Int32(0), prod.unsafe_ptr(),
            Int32(w), Int32(n), grid_dim=(grid_for(n), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        dev_tree(ctx, prod.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, n, w, REDUCE_SUM)
        var cov = new_f(ctx, w)
        ctx.enqueue_function[k_div](
            prod.unsafe_ptr(), cov.unsafe_ptr(), Float32(max(n - 1, 1)), Int32(w),
            grid_dim=(grid_for(w), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        ctx.synchronize()
        _ = slab^
        _ = mean^
        _ = prod^
        return cov^


def em_fit_device(ctx: DeviceContext, r: HmmRequest) raises:
    """Baum-Welch on the device (seqmc/hmm_run.mojo `em_fit_host`, step for step, over the same bodies)."""
    var k = r.k
    var dm = r.dm
    var col = DeviceHmm(ctx, r, True)
    var sw = state_scratch(k, dm)
    var cov = new_f(ctx, 1)
    if r.kind == EMIT_GAUSSIAN and (r.iflags & HMM_P_COVARS) != 0:
        cov = col.moments(r.spherical)
    # lane design-choices (decision 6): hmmlearn's k-means means (seqmc/hmm_em.mojo HMM_KMEANS_*), once per fit, by
    # Mojolearn's device k-means (cluster/estimator.mojo, the host column's `host_kmeans_fit` twin) on the X this fit
    # already uploaded (`col.x`)
    var centers = new_f(ctx, 1)
    if r.kind == EMIT_GAUSSIAN and (r.iflags & HMM_P_EMIT) != 0:
        centers = _kmeans_centers_device(ctx, r, col.x)
    ctx.enqueue_function[k_init](
        Int32(r.kind), Int32(k), Int32(dm), Int32(r.n), Int32(r.iflags), Int64(r.seed),
        Int32(1) if r.spherical else Int32(0), Float32(r.min_covar), centers.unsafe_ptr(), cov.unsafe_ptr(),
        col.prm.unsafe_ptr(), col.ws.unsafe_ptr(), Int32(sw), grid_dim=(grid_for(k), 1, 1), block_dim=(SEQ_TPB, 1, 1),
    )
    var hist = new_f(ctx, max(r.n_iter, 1))
    var w = stats_width(r.kind, k, dm)
    var stop_word = List[Int32](length=1, fill=Int32(0))
    for it in range(r.n_iter):  # driver-loop: over the EM iterations (launches only)
        col.tables()
        col.passes(True)
        dev_tree(ctx, col.part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, col.plan.units, w, REDUCE_SUM)
        ctx.enqueue_function[k_mstep](
            Int32(r.kind), Int32(k), Int32(dm), Int32(r.pflags), Int32(1) if r.spherical else Int32(0),
            Float32(r.start_prior), Float32(r.trans_prior), Float32(r.emit_prior), Float32(r.means_prior),
            Float32(r.means_weight), Float32(r.covars_prior), Float32(r.covars_weight), col.part.unsafe_ptr(),
            col.prm.unsafe_ptr(), col.ws.unsafe_ptr(), Int32(sw), col.ci.unsafe_ptr(),
            grid_dim=(grid_for(k), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )
        ctx.enqueue_function[k_control](
            Int32(it), Int32(r.n_iter), Float32(r.tol), Int32(k), col.total.unsafe_ptr(), col.status.unsafe_ptr(),
            hist.unsafe_ptr(), col.ci.unsafe_ptr(), col.cf.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        if (it + 1) % HMM_STOP_CHECK == 0 and it + 1 < r.n_iter:
            # the launch-count decision: one control word every HMM_STOP_CHECK iterations (moves no bit)
            down_i(ctx, col.ci, 1, Int(stop_word.unsafe_ptr()))
            if stop_word[0] != Int32(HMM_RUNNING):
                break
    # the end: the control words, the history and the fitted parameters, read once
    var words = List[Int32](length=HMM_C_WORDS, fill=Int32(0))
    down_i(ctx, col.ci, HMM_C_WORDS, Int(words.unsafe_ptr()))
    if words[HMM_C_STOP] == Int32(HMM_REFUSED):
        raise Error(hmm_refusal(i32p(Int(words.unsafe_ptr()))))
    var prm_host = List[Float32](length=prm_words(k, dm), fill=Float32(0.0))
    down_f(ctx, col.prm, prm_words(k, dm), Int(prm_host.unsafe_ptr()))
    slab_out(f32p(Int(prm_host.unsafe_ptr())), r)
    down_f(ctx, hist, Int(words[HMM_C_ITER]), r.out_hist)
    var ints = i64p(r.out_ints)
    ints[unsafe_offset=HMM_OUT_ITER] = Int64(words[HMM_C_ITER])
    ints[unsafe_offset=HMM_OUT_CONVERGED] = Int64(words[HMM_C_CONV])
    _ = len(stop_word)
    _ = len(words)
    _ = len(prm_host)
    _ = cov^
    _ = centers^  # read by the queued init launch
    _ = hist^
    _ = col^


def _kmeans_centers_device(ctx: DeviceContext, r: HmmRequest,
                           mut x: DeviceBuffer[DType.float32]) raises -> DeviceBuffer[DType.float32]:
    """GaussianHMM's initial means on a GPU column (seqmc/hmm_em.mojo HMM_KMEANS_*: hmmlearn's `KMeans(n_clusters=
    n_components, random_state=random_state, n_init=10)` on every row) by Mojolearn's device k-means on the fit's X
    ALREADY ON THE DEVICE (`x`, the DeviceHmm's upload; read only): cluster/estimator.mojo `kmeans_fit_rows_resident`,
    `kmeans_fit`'s unit-weight scale and tail (the same words), the labels left on the device. Lane audit-late-a: was a
    host copy of X into a pinned buffer and a second upload of it by `kmeans_fit`, plus an n-word labels download that
    nothing read. Only the K x D centres come down (the tail's read-back) and go up for the init launch. Once per
    fit."""
    var n = r.n
    var dm = r.dm
    # `kmeans_fit`'s own refusals, in its words, before the resident fit (whose shape refusal is worded otherwise)
    if n < 1 or dm < 1 or r.k < 1:
        raise Error("kmeans_fit needs n_samples, n_features and n_clusters >= 1: got " + String(n) + ", "
            + String(dm) + ", " + String(r.k))
    if r.k > n:
        raise Error("kmeans_fit cannot form more clusters than samples: " + String(r.k) + " > " + String(n))
    var hc = List[Float32](length=r.k * dm, fill=Float32(0.0))
    var labels = ctx.enqueue_create_buffer[DType.uint32](n)
    seam_kmeans_fit_rows_resident(
        ctx, x, n, dm, r.k, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(hc.unsafe_ptr())), labels,
        max_iter=HMM_KMEANS_MAX_ITER, tol=HMM_KMEANS_TOL, seed=UInt64(r.seed), n_init=HMM_KMEANS_N_INIT,
        init=INIT_KMEANS_PLUS_PLUS, metric=METRIC_L2_EXPANDED, oversampling_factor=HMM_KMEANS_OVERSAMPLING,
    )
    var centers = up_f(ctx, Int(hc.unsafe_ptr()), r.k * dm)
    _ = len(hc)  # read by the upload above (it waits)
    _ = labels^  # written by the fit's queued launches, drained by its read-back
    return centers^


def hmm_device(r: HmmRequest) raises:
    """RUN of an HMM request on the device (seqmc/hmm_run.mojo `hmm_host`, step for step)."""
    var ctx = process_ctx[_SEQ_DEVCTX_SLOT]()
    if r.op == RUN_HMM_FIT:
        em_fit_device(ctx, r)
        return
    var col = DeviceHmm(ctx, r, False)
    col.tables()
    col.refused()
    if r.op == RUN_HMM_POSTERIOR:
        col.passes(False)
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
        down_f(ctx, col.ll, r.s, r.out_loglik)
        down_f(ctx, col.total, 1, r.out_total)
        down_f(ctx, col.post, r.n * r.k, r.out_post)
        _ = col^
        return
    if r.op == RUN_HMM_VITERBI:
        var delta = new_f(ctx, r.n * r.k)
        var psi = new_i(ctx, r.n * r.k)
        var path = new_i(ctx, r.n)
        var lp = new_f(ctx, r.s)
        ctx.enqueue_function[k_viterbi](
            Int32(r.kind), Int32(r.k), Int32(r.dm), col.x.unsafe_ptr(), col.sym.unsafe_ptr(), col.off.unsafe_ptr(),
            col.lens.unsafe_ptr(), col.prm.unsafe_ptr(), col.tab.unsafe_ptr(), delta.unsafe_ptr(), psi.unsafe_ptr(),
            path.unsafe_ptr(), col.scr.unsafe_ptr(), lp.unsafe_ptr(), Int32(r.s),
            grid_dim=(grid_for(r.s), 1, 1), block_dim=(SEQ_TPB, 1, 1),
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
        _ = delta^
        _ = psi^
        _ = path^
        _ = lp^
        _ = col^
        return
    raise Error("RuntimeError: unknown hidden Markov model request " + String(r.op))
