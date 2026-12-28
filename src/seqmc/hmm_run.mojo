# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the hidden Markov models: the requests, the parameter tables, the M-step, the Baum-Welch driver and the
host column (lane nf-particle-hmm, 2026-12-01).

ONE REQUEST, TWO COLUMNS (seqmc/words.mojo). The door (bindings/seqmc_hmm_door.mojo) admits the observations and the
model and writes one request; `run_host` runs it here, the GPU binding's typed table runs the same request through
seqmc/hmm_device.mojo. Both columns run the bodies of seqmc/hmm.mojo and seqmc/reduce.mojo, so they write the same
words. What runs on the host in either column is K-sized and stated where it is: the parameter tables (logs, the
Gaussian constants), the M-step, the convergence test, the initial parameters and the integer sequence plan.
GPU-GAP ROUND (lane cov-nf-a, 2026-12-01): those K-sized steps are now per-state bodies (seqmc/hmm_em.mojo) that the
device runs in kernels and this column loops over the states; the device keeps the parameters, the tables, the counts
and the control words resident for a whole fit (no download per iteration).

THE DRIVER (`em_fit_host` here, `em_fit_device` in seqmc/hmm_device.mojo: the same steps over the same bodies) follows
hmmlearn's `fit`: per iteration the E-step under the current parameters gives the total log-likelihood and the
expected counts, the M-step replaces the parameters named by `params`, the log-likelihood is recorded, and the loop
stops after n_iter iterations or when the gain over the previous iteration is below tol (PINNED: float32 words,
strict `<`; hmmlearn's ConvergenceMonitor, whose `converged` is also True when the iteration limit is reached).

No Python object, no module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from cluster.host.kmeans_oracle import host_kmeans_fit_ptr
from cluster.impl.kmeans_params import INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED
from seqmc.arith import (
    F32P, I32P, I64P, f32p, i32p, i64p, ml, ad, sb, dv, lg, mx, tree_sum, LOG_2PI,
)
from seqmc.reduce import level_body, level_pairs, REDUCE_SUM
from seqmc.hmm_em import (
    HMM_P_COVARS, HMM_C_STOP, HMM_C_ITER, HMM_C_CONV, HMM_C_WORDS, HMM_RUNNING, HMM_REFUSED, prm_pi, prm_a, prm_emit,
    prm_var, prm_words, tab_logpi, tab_loga, tab_elog, tab_econst, tab_words, state_scratch, hmm_div_body,
    hmm_tables_body, hmm_init_body, hmm_mstep_body, hmm_control_body, hmm_guard_body, hmm_refusal, HMM_P_EMIT,
    HMM_KMEANS_N_INIT, HMM_KMEANS_MAX_ITER, HMM_KMEANS_TOL, HMM_KMEANS_OVERSAMPLING,
)
from seqmc.words import WordReader
from seqmc.hmm import (
    EMIT_CATEGORICAL, EMIT_GAUSSIAN, SEQ_T_CHUNK, scratch_width, stats_width, col_start, col_trans, col_post,
    col_emit, forward_body, backward_body, stats_body, viterbi_body, map_body,
)

comptime RUN_HMM_FIT = 1
comptime RUN_HMM_POSTERIOR = 2
comptime RUN_HMM_VITERBI = 3
#: the `params` letters' bits and the M-step live in seqmc/hmm_em.mojo (lane cov-nf-a)

#: the fit's integer outputs
comptime HMM_OUT_ITER = 0
comptime HMM_OUT_CONVERGED = 1
comptime HMM_OUT_WORDS = 2


@always_inline
def tasks_for(n: Int, work: Int) -> Int:
    """The task count of a split of n independent units (each unit's answer is a function of its own inputs: the
    count moves no bit)."""
    var t = host_predict_task_count_work(n, work)
    return t if t > 1 else 1


struct HmmRequest(Copyable, Movable):
    """A request (module docstring): sizes, the admitted inputs, the model buffers (float32, in and out for a fit)
    and the outputs the door owns."""
    var op: Int
    var kind: Int
    var k: Int
    var dm: Int          # D features (Gaussian) or M symbols (categorical)
    var s: Int           # sequences
    var n: Int           # rows, every sequence's together
    var x: Int           # float32 N x D (Gaussian), else 0
    var sym: Int         # int32 N (categorical), else 0
    var off: Int         # int32 S
    var lens: Int        # int32 S
    var pi: Int          # float32 K
    var a: Int           # float32 K x K
    var emit: Int        # float32 K x M (categorical) or K x D means
    var var_: Int        # float32 K x D variances (Gaussian), else 0
    var out_loglik: Int  # float32 S
    var out_post: Int    # float32 N x K, or 0
    var out_path: Int    # int32 N, or 0
    var want_map: Bool
    var out_mapsum: Int  # float32 1: the sum of the MAP rows' posteriors, or 0
    var out_total: Int   # float32 1: the total log-likelihood (Viterbi: of the paths), or 0
    var n_iter: Int
    var tol: Float64
    var pflags: Int
    var iflags: Int
    var seed: Int
    var start_prior: Float64
    var trans_prior: Float64
    var emit_prior: Float64
    var means_prior: Float64
    var means_weight: Float64
    var covars_prior: Float64
    var covars_weight: Float64
    var min_covar: Float64
    var spherical: Bool
    var out_hist: Int    # float32 n_iter
    var out_ints: Int    # int64 HMM_OUT_WORDS

    def __init__(out self):
        self.op = 0
        self.kind = 0
        self.k = 0
        self.dm = 0
        self.s = 0
        self.n = 0
        self.x = 0
        self.sym = 0
        self.off = 0
        self.lens = 0
        self.pi = 0
        self.a = 0
        self.emit = 0
        self.var_ = 0
        self.out_loglik = 0
        self.out_post = 0
        self.out_path = 0
        self.want_map = False
        self.out_mapsum = 0
        self.out_total = 0
        self.n_iter = 0
        self.tol = 0.0
        self.pflags = 0
        self.iflags = 0
        self.seed = 0
        self.start_prior = 1.0
        self.trans_prior = 1.0
        self.emit_prior = 1.0
        self.means_prior = 0.0
        self.means_weight = 0.0
        self.covars_prior = 0.0
        self.covars_weight = 0.0
        self.min_covar = 0.0
        self.spherical = False
        self.out_hist = 0
        self.out_ints = 0

    @staticmethod
    def read(op: Int, mut r: WordReader) raises -> HmmRequest:
        """The fields in the order bindings/seqmc_hmm_door.mojo `_hmm_words` writes them."""
        var q = HmmRequest()
        q.op = op
        q.kind = r.int()
        q.k = r.int()
        q.dm = r.int()
        q.s = r.int()
        q.n = r.int()
        q.x = r.int()
        q.sym = r.int()
        q.off = r.int()
        q.lens = r.int()
        q.pi = r.int()
        q.a = r.int()
        q.emit = r.int()
        q.var_ = r.int()
        q.out_loglik = r.int()
        q.out_post = r.int()
        q.out_path = r.int()
        q.want_map = r.flag()
        q.out_mapsum = r.int()
        q.out_total = r.int()
        if op == RUN_HMM_FIT:
            q.n_iter = r.int()
            q.tol = r.f64()
            q.pflags = r.int()
            q.iflags = r.int()
            q.seed = r.int()
            q.start_prior = r.f64()
            q.trans_prior = r.f64()
            q.emit_prior = r.f64()
            q.means_prior = r.f64()
            q.means_weight = r.f64()
            q.covars_prior = r.f64()
            q.covars_weight = r.f64()
            q.min_covar = r.f64()
            q.spherical = r.flag()
            q.out_hist = r.int()
            q.out_ints = r.int()
        return q^


def slab_in(r: HmmRequest) -> List[Float32]:
    """The parameter slab (seqmc/hmm_em.mojo layout) from the door's buffers: pi, A, the emission table or means and,
    for a Gaussian model, the variances (K-sized words, once per call)."""
    var k = r.k
    var dm = r.dm
    var v = List[Float32](length=prm_words(k, dm), fill=Float32(0.0))
    var p = f32p(Int(v.unsafe_ptr()))
    _copy_words(r.pi, k, p.unsafe_offset(prm_pi(k, dm)))
    _copy_words(r.a, k * k, p.unsafe_offset(prm_a(k, dm)))
    _copy_words(r.emit, k * dm, p.unsafe_offset(prm_emit(k, dm)))
    if r.kind == EMIT_GAUSSIAN:
        _copy_words(r.var_, k * dm, p.unsafe_offset(prm_var(k, dm)))
    return v^


def slab_out(prm: F32P, r: HmmRequest):
    """The fitted parameters from the slab into the door's buffers."""
    var k = r.k
    var dm = r.dm
    _put_words(prm.unsafe_offset(prm_pi(k, dm)), k, r.pi)
    _put_words(prm.unsafe_offset(prm_a(k, dm)), k * k, r.a)
    _put_words(prm.unsafe_offset(prm_emit(k, dm)), k * dm, r.emit)
    if r.kind == EMIT_GAUSSIAN:
        _put_words(prm.unsafe_offset(prm_var(k, dm)), k * dm, r.var_)


def _copy_words(addr: Int, n: Int, dst: F32P):
    if addr == 0:
        return
    var p = f32p(addr)
    for i in range(n):  # small-loop(a K-sized parameter block)
        dst[unsafe_offset=i] = p[unsafe_offset=i]


def _put_words(src: F32P, n: Int, addr: Int):
    if addr == 0:
        return
    var p = f32p(addr)
    for i in range(n):  # small-loop(a K-sized parameter block)
        p[unsafe_offset=i] = src[unsafe_offset=i]


def tables_host(r: HmmRequest, prm: F32P, mut tab: List[Float32]) raises:
    """The table slab of the parameters `prm` on the host column (`hmm_tables_body` per state); a refused variance
    raises (`hmm_guard_body`, the device's rule)."""
    var k = r.k
    var dm = r.dm
    var status = List[Int32](length=max(k, 1), fill=Int32(0))
    var ci = List[Int32](length=HMM_C_WORDS, fill=Int32(0))
    var scr = List[Float32](length=state_scratch(k, dm), fill=Float32(0.0))
    var tp = f32p(Int(tab.unsafe_ptr()))
    var st = i32p(Int(status.unsafe_ptr()))
    var sp = f32p(Int(scr.unsafe_ptr()))
    for j in range(k):  # small-loop(states: one unit each, the device's threads)
        hmm_tables_body(j, r.kind, k, dm, prm, tp, st, sp)
    var cp = i32p(Int(ci.unsafe_ptr()))
    hmm_guard_body(k, st, cp)
    if ci[HMM_C_STOP] == Int32(HMM_REFUSED):
        raise Error(hmm_refusal(cp))
    _ = len(status)
    _ = len(scr)


# ================================================================ the sequence plan


struct SeqPlan(Movable):
    """The stats units: unit u covers sequence useq[u] from time ut0[u] (SEQ_T_CHUNK times at most). Integer work
    over the S sequences, made once per call."""
    var useq: List[Int32]
    var ut0: List[Int32]
    var units: Int

    def __init__(out self, lens: I32P, s: Int):
        self.useq = List[Int32]()
        self.ut0 = List[Int32]()
        for q in range(s):  # driver-loop: over the sequences (the integer unit plan)
            var n = Int(lens[unsafe_offset=q])
            var t = 0
            while t < n:  # driver-loop: over a sequence's chunks
                self.useq.append(Int32(q))
                self.ut0.append(Int32(t))
                t += SEQ_T_CHUNK
        self.units = len(self.useq)


# ================================================================ the host column


def host_tree(s: F32P, groups: Int, n: Int, width: Int, op: Int):
    """seqmc/reduce.mojo's row tree on the host cores: one parallel split per level."""
    var step = 1
    while step < n:  # driver-loop: over the tree's levels (log2 n)
        var units = groups * level_pairs(n, step) * width
        var tasks = tasks_for(units, units)
        var chunk = host_predict_chunk(units, tasks)
        var st = step

        def level(task: Int) {imm s, imm groups, imm n, imm width, imm st, imm op, imm chunk, imm units}:
            for u in range(task * chunk, min((task + 1) * chunk, units)):  # this task's units
                level_body(u, s, groups, n, width, st, op)

        host_parallelize(level, tasks)
        step *= 2


struct HostHmm(Movable):
    """The host column of one request: the admitted inputs and the work rows, allocated once per call."""
    var r: HmmRequest
    var plan: SeqPlan
    var alpha: List[Float32]
    var beta: List[Float32]
    var bsc: List[Float32]
    var cscale: List[Float32]
    var scr: List[Float32]
    var uscr: List[Float32]
    var part: List[Float32]
    var post: List[Float32]
    var loglik: List[Float32]
    var dead: List[Int32]

    def __init__(out self, r: HmmRequest, counts: Bool):
        var plan = SeqPlan(i32p(r.lens), r.s)
        var units = plan.units
        self.r = r.copy()
        self.plan = plan^
        var nk = max(r.n * r.k, 1)
        self.alpha = List[Float32](length=nk, fill=Float32(0.0))
        self.beta = List[Float32](length=nk, fill=Float32(0.0))
        self.bsc = List[Float32](length=nk, fill=Float32(0.0))
        self.cscale = List[Float32](length=max(r.n, 1), fill=Float32(0.0))
        self.scr = List[Float32](length=max(r.s * scratch_width(r.k, r.dm), 1), fill=Float32(0.0))
        self.uscr = List[Float32](length=max(units * r.k, 1), fill=Float32(0.0))
        var w = stats_width(r.kind, r.k, r.dm) if counts else 1
        self.part = List[Float32](length=max(units * w, 1), fill=Float32(0.0))
        self.post = List[Float32](length=nk if r.out_post == 0 else 1, fill=Float32(0.0))
        self.loglik = List[Float32](length=max(r.s, 1), fill=Float32(0.0))
        self.dead = List[Int32](length=max(r.s, 1), fill=Int32(0))

    def _post_ptr(self) -> F32P:
        # the address is chosen (a scalar), then one pointer is made (lane nf-integrate-1, no pointer select)
        return f32p(self.r.out_post if self.r.out_post != 0 else Int(self.post.unsafe_ptr()))

    def passes(mut self, prm: F32P, tab: F32P, counts: Bool) raises -> Float32:
        """Forward, backward and the posteriors (and the counts' unit rows when `counts`); the total
        log-likelihood (the tree over sequences)."""
        var r = self.r.copy()
        var kind = r.kind
        var k = r.k
        var dm = r.dm
        var x = f32p(r.x)
        var sym = i32p(r.sym)
        var off = i32p(r.off)
        var lens = i32p(r.lens)
        var pi = prm.unsafe_offset(prm_pi(k, dm))
        var a = prm.unsafe_offset(prm_a(k, dm))
        var emit = prm.unsafe_offset(prm_emit(k, dm))
        var elog = tab.unsafe_offset(tab_elog(k, dm))
        var econst = tab.unsafe_offset(tab_econst(k, dm))
        var alpha = f32p(Int(self.alpha.unsafe_ptr()))
        var beta = f32p(Int(self.beta.unsafe_ptr()))
        var bsc = f32p(Int(self.bsc.unsafe_ptr()))
        var cs = f32p(Int(self.cscale.unsafe_ptr()))
        var scr = f32p(Int(self.scr.unsafe_ptr()))
        var uscr = f32p(Int(self.uscr.unsafe_ptr()))
        var part = f32p(Int(self.part.unsafe_ptr()))
        var post = self._post_ptr()
        var ll = f32p(Int(self.loglik.unsafe_ptr()))
        var dead = i32p(Int(self.dead.unsafe_ptr()))
        var useq = i32p(Int(self.plan.useq.unsafe_ptr()))
        var ut0 = i32p(Int(self.plan.ut0.unsafe_ptr()))
        var s_count = r.s
        var work = r.n * k * k
        var tasks = tasks_for(s_count, work)
        var chunk = host_predict_chunk(s_count, tasks)

        def fwd(task: Int) {imm kind, imm k, imm dm, imm x, imm sym, imm off, imm lens, imm pi, imm a, imm emit,
                            imm elog, imm econst, imm alpha, imm bsc, imm cs, imm scr, imm ll, imm dead, imm chunk,
                            imm s_count}:
            for q in range(task * chunk, min((task + 1) * chunk, s_count)):  # this task's sequences
                forward_body(q, kind, k, dm, x, sym, off, lens, pi, a, emit, elog, econst, alpha, bsc, cs, scr, ll,
                             dead)

        host_parallelize(fwd, tasks)

        def bwd(task: Int) {imm k, imm dm, imm off, imm lens, imm a, imm bsc, imm cs, imm beta, imm scr, imm dead,
                            imm chunk, imm s_count}:
            for q in range(task * chunk, min((task + 1) * chunk, s_count)):  # this task's sequences
                backward_body(q, k, dm, off, lens, a, bsc, cs, beta, scr, dead)

        host_parallelize(bwd, tasks)
        var units = self.plan.units
        var u_tasks = tasks_for(units, work)
        var u_chunk = host_predict_chunk(units, u_tasks)

        def stats(task: Int) {imm kind, imm k, imm dm, imm x, imm sym, imm off, imm lens, imm useq, imm ut0, imm a,
                              imm alpha, imm beta, imm bsc, imm cs, imm post, imm part, imm uscr, imm dead,
                              imm counts, imm u_chunk, imm units}:
            for u in range(task * u_chunk, min((task + 1) * u_chunk, units)):  # this task's units
                stats_body(u, kind, k, dm, x, sym, off, lens, useq, ut0, a, alpha, beta, bsc, cs, post, part, uscr,
                           dead, counts)

        host_parallelize(stats, u_tasks)
        # the total: the tree over the sequences' log-likelihoods, on a copy (the tree works in place)
        var total = List[Float32](length=max(s_count, 1), fill=Float32(0.0))
        for q in range(s_count):  # small-loop(sequences: one word each, the copy the tree overwrites)
            total[q] = ll[unsafe_offset=q]
        var tp = f32p(Int(total.unsafe_ptr()))
        host_tree(tp, 1, s_count, 1, REDUCE_SUM)
        if r.out_loglik != 0:
            var dst = f32p(r.out_loglik)
            for q in range(s_count):  # small-loop(sequences: one word each)
                dst[unsafe_offset=q] = ll[unsafe_offset=q]
        if r.out_total != 0:
            f32p(r.out_total)[unsafe_offset=0] = total[0]
        return total[0]


def column_means_host(x: F32P, n: Int, d: Int) -> List[Float32]:
    """Each feature's mean over the N rows: the row tree on a copy, then one division."""
    var slab = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    var sp = f32p(Int(slab.unsafe_ptr()))
    var tasks = tasks_for(n, n * d)
    var chunk = host_predict_chunk(n, tasks)

    def fill(task: Int) {imm sp, imm x, imm n, imm d, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
            for c in range(d):  # small-loop(features)
                sp[unsafe_offset=i * d + c] = x[unsafe_offset=i * d + c]

    host_parallelize(fill, tasks)
    host_tree(sp, 1, n, d, REDUCE_SUM)
    var mean = List[Float32](length=d, fill=Float32(0.0))
    for c in range(d):  # small-loop(features)
        hmm_div_body(c, sp, f32p(Int(mean.unsafe_ptr())), Float32(n))
    _ = slab^  # sp is slab's address: keep slab alive past the fill, the tree and the division
    return mean^


def centered_products_host(x: F32P, n: Int, d: Int, mean: List[Float32], full: Bool) -> List[Float32]:
    """np.cov's matrix (ddof 1) from the centred rows: the diagonal (D words) or the whole D x D, the row tree of
    the products, divided by max(N - 1, 1)."""
    var w = d * d if full else d
    var slab = List[Float32](length=max(n * w, 1), fill=Float32(0.0))
    var sp = f32p(Int(slab.unsafe_ptr()))
    var mp = f32p(Int(mean.unsafe_ptr()))
    var tasks = tasks_for(n, n * w)
    var chunk = host_predict_chunk(n, tasks)

    def fill(task: Int) {imm sp, imm x, imm mp, imm n, imm d, imm w, imm full, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
            centered_row_body(i, x, mp, d, full, sp.unsafe_offset(i * w))

    host_parallelize(fill, tasks)
    host_tree(sp, 1, n, w, REDUCE_SUM)
    var den = Float32(max(n - 1, 1))
    var cov = List[Float32](length=w, fill=Float32(0.0))
    for c in range(w):  # small-loop(D or D x D words)
        hmm_div_body(c, sp, f32p(Int(cov.unsafe_ptr())), den)
    _ = len(mean)
    _ = slab^  # sp is slab's address: keep slab alive past the fill, the tree and the division
    return cov^


@always_inline
def centered_row_body(i: Int, x: F32P, mean: F32P, d: Int, full: Bool, dst: F32P):
    """Row i's centred products: (x_c - m_c)^2 per feature, or (x_a - m_a)(x_b - m_b) for every pair."""
    if not full:
        for c in range(d):  # small-loop(features)
            var r = sb(x[unsafe_offset=i * d + c], mean[unsafe_offset=c])
            dst[unsafe_offset=c] = ml(r, r)
        return
    for a in range(d):  # small-loop(features)
        var ra = sb(x[unsafe_offset=i * d + a], mean[unsafe_offset=a])
        for b in range(d):  # small-loop(features)
            dst[unsafe_offset=a * d + b] = ml(ra, sb(x[unsafe_offset=i * d + b], mean[unsafe_offset=b]))


def hmm_kmeans_centers_host(r: HmmRequest) raises -> List[Float32]:
    """GaussianHMM's initial means on the host column (seqmc/hmm_em.mojo HMM_KMEANS_*: hmmlearn's
    `KMeans(n_clusters=n_components, random_state=random_state, n_init=10)` on every row): Mojolearn's k-means
    (`host_kmeans_fit`, the device `kmeans_fit`'s twin), K x D float32 centres. Once per fit."""
    var n = r.n
    var dm = r.dm
    # care-classical (2026-12-08): X read in place through `host_kmeans_fit_ptr` (was one n x dm copy into a List
    # per fit, because host_kmeans_fit took a List); the request's X words stay alive for the whole call
    var x = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=r.x)
    var centers = List[Float32](length=max(r.k * dm, 1), fill=Float32(0.0))
    var labels = List[UInt32](length=max(n, 1), fill=UInt32(0))
    _ = host_kmeans_fit_ptr(x, n, dm, r.k, centers, labels, List[Float32](), 0, HMM_KMEANS_MAX_ITER, HMM_KMEANS_TOL,
                        UInt64(r.seed), HMM_KMEANS_N_INIT, INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED,
                        oversampling_factor=HMM_KMEANS_OVERSAMPLING)
    return centers^


def em_fit_host(r: HmmRequest) raises:
    """Baum-Welch on the host column (module docstring): the bodies of seqmc/hmm_em.mojo looped over the states, the
    E-step of seqmc/hmm.mojo over the sequences; seqmc/hmm_device.mojo `em_fit_device` runs the same steps."""
    var k = r.k
    var dm = r.dm
    var col = HostHmm(r, True)
    var prm_list = slab_in(r)
    var prm = f32p(Int(prm_list.unsafe_ptr()))
    var tab = List[Float32](length=tab_words(k, dm), fill=Float32(0.0))
    var tp = f32p(Int(tab.unsafe_ptr()))
    var sw = state_scratch(k, dm)
    var scr = List[Float32](length=max(k, 1) * sw, fill=Float32(0.0))
    var sp = f32p(Int(scr.unsafe_ptr()))
    # the start: the moments when the Gaussian variances start from the data, then each state's words
    var cov = List[Float32](length=1, fill=Float32(0.0))
    if r.kind == EMIT_GAUSSIAN and (r.iflags & HMM_P_COVARS) != 0:
        var x = f32p(r.x)
        var mean = column_means_host(x, r.n, dm)
        cov = centered_products_host(x, r.n, dm, mean, r.spherical)
    var covp = f32p(Int(cov.unsafe_ptr()))
    # lane design-choices (decision 6): hmmlearn's k-means means, once per fit (`hmm_kmeans_centers_host`)
    var centers = List[Float32](length=1, fill=Float32(0.0))
    if r.kind == EMIT_GAUSSIAN and (r.iflags & HMM_P_EMIT) != 0:
        centers = hmm_kmeans_centers_host(r)
    var cp = f32p(Int(centers.unsafe_ptr()))
    for j in range(k):  # small-loop(states: one unit each, the device's threads)
        hmm_init_body(j, r.kind, k, dm, r.n, r.iflags, UInt64(r.seed), r.spherical, Float32(r.min_covar), cp, covp,
                      prm, sp.unsafe_offset(j * sw))
    _ = len(centers)
    var hist_list = List[Float32](length=max(r.n_iter, 1), fill=Float32(0.0))
    var hist = f32p(r.out_hist) if r.out_hist != 0 else f32p(Int(hist_list.unsafe_ptr()))
    var ci = List[Int32](length=HMM_C_WORDS, fill=Int32(0))
    var cf = List[Float32](length=1, fill=Float32(0.0))
    var cip = i32p(Int(ci.unsafe_ptr()))
    var cfp = f32p(Int(cf.unsafe_ptr()))
    if r.n_iter == 0:
        ci[HMM_C_CONV] = Int32(1)
    var status = List[Int32](length=max(k, 1), fill=Int32(0))
    var st = i32p(Int(status.unsafe_ptr()))
    var w = stats_width(r.kind, k, dm)
    var total = List[Float32](length=1, fill=Float32(0.0))
    var totp = f32p(Int(total.unsafe_ptr()))
    for it in range(r.n_iter):  # driver-loop: over the EM iterations
        for j in range(k):  # small-loop(states: one unit each)
            hmm_tables_body(j, r.kind, k, dm, prm, tp, st, sp.unsafe_offset(j * sw))
        hmm_guard_body(k, st, cip)
        if ci[HMM_C_STOP] == Int32(HMM_REFUSED):
            raise Error(hmm_refusal(cip))
        total[0] = col.passes(prm, tp, True)
        var part = f32p(Int(col.part.unsafe_ptr()))
        host_tree(part, 1, col.plan.units, w, REDUCE_SUM)
        for j in range(k):  # small-loop(states: one unit each)
            hmm_mstep_body(j, r.kind, k, dm, r.pflags, r.spherical, Float32(r.start_prior), Float32(r.trans_prior),
                           Float32(r.emit_prior), Float32(r.means_prior), Float32(r.means_weight),
                           Float32(r.covars_prior), Float32(r.covars_weight), part, prm, sp.unsafe_offset(j * sw))
        hmm_control_body(it, r.n_iter, Float32(r.tol), k, totp, st, hist, cip, cfp)
        if ci[HMM_C_STOP] != Int32(HMM_RUNNING):
            break
    slab_out(prm, r)
    var ints = i64p(r.out_ints)
    ints[unsafe_offset=HMM_OUT_ITER] = Int64(ci[HMM_C_ITER])
    ints[unsafe_offset=HMM_OUT_CONVERGED] = Int64(ci[HMM_C_CONV])
    _ = len(prm_list)
    _ = len(tab)
    _ = len(scr)
    _ = len(cov)
    _ = len(hist_list)
    _ = len(ci)
    _ = len(cf)
    _ = len(status)
    _ = len(total)


def hmm_host(r: HmmRequest) raises:
    """RUN of an HMM request on the host cores."""
    if r.op == RUN_HMM_FIT:
        em_fit_host(r)
        return
    var prm_list = slab_in(r)
    var prm = f32p(Int(prm_list.unsafe_ptr()))
    var tab = List[Float32](length=tab_words(r.k, r.dm), fill=Float32(0.0))
    tables_host(r, prm, tab)
    var tp = f32p(Int(tab.unsafe_ptr()))
    if r.op == RUN_HMM_POSTERIOR:
        var col = HostHmm(r, False)
        _ = col.passes(prm, tp, False)
        if r.want_map:
            map_host(col._post_ptr(), r.n, r.k, i32p(r.out_path), r.out_mapsum)
        _ = len(prm_list)
        _ = len(tab)
        return
    if r.op == RUN_HMM_VITERBI:
        viterbi_host(r, prm, tp)
        _ = len(prm_list)
        _ = len(tab)
        return
    raise Error("RuntimeError: unknown hidden Markov model request " + String(r.op))


def map_host(post: F32P, n: Int, k: Int, path: I32P, out_mapsum: Int):
    """The MAP path and the sum of its posteriors (the row tree)."""
    var best = List[Float32](length=max(n, 1), fill=Float32(0.0))
    var mp = f32p(Int(best.unsafe_ptr()))
    var tasks = tasks_for(n, n * k)
    var chunk = host_predict_chunk(n, tasks)

    def take(task: Int) {imm post, imm n, imm k, imm path, imm mp, imm chunk}:
        for row in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
            map_body(row, k, post, path, mp)

    host_parallelize(take, tasks)
    host_tree(mp, 1, n, 1, REDUCE_SUM)
    if out_mapsum != 0:
        f32p(out_mapsum)[unsafe_offset=0] = mp[unsafe_offset=0]
    _ = len(best)


def viterbi_host(r: HmmRequest, prm: F32P, tab: F32P):
    var kind = r.kind
    var k = r.k
    var dm = r.dm
    var x = f32p(r.x)
    var sym = i32p(r.sym)
    var off = i32p(r.off)
    var lens = i32p(r.lens)
    var logpi = tab.unsafe_offset(tab_logpi(k, dm))
    var loga = tab.unsafe_offset(tab_loga(k, dm))
    var emit = prm.unsafe_offset(prm_emit(k, dm))
    var elog = tab.unsafe_offset(tab_elog(k, dm))
    var econst = tab.unsafe_offset(tab_econst(k, dm))
    var delta = List[Float32](length=max(r.n * k, 1), fill=Float32(0.0))
    var psi = List[Int32](length=max(r.n * k, 1), fill=Int32(0))
    var scr = List[Float32](length=max(r.s * scratch_width(k, dm), 1), fill=Float32(0.0))
    var dp = f32p(Int(delta.unsafe_ptr()))
    var pp = i32p(Int(psi.unsafe_ptr()))
    var sp = f32p(Int(scr.unsafe_ptr()))
    var path = i32p(r.out_path)
    var lp = f32p(r.out_loglik)
    var s_count = r.s
    var tasks = tasks_for(s_count, r.n * k * k)
    var chunk = host_predict_chunk(s_count, tasks)

    def run(task: Int) {imm kind, imm k, imm dm, imm x, imm sym, imm off, imm lens, imm logpi, imm loga, imm emit,
                        imm elog, imm econst, imm dp, imm pp, imm path, imm sp, imm lp, imm chunk, imm s_count}:
        for q in range(task * chunk, min((task + 1) * chunk, s_count)):  # this task's sequences
            viterbi_body(q, kind, k, dm, x, sym, off, lens, logpi, loga, emit, elog, econst, dp, pp, path, sp, lp)

    host_parallelize(run, tasks)
    if r.out_total != 0:
        var total = List[Float32](length=max(s_count, 1), fill=Float32(0.0))
        for q in range(s_count):  # small-loop(sequences: one word each, the copy the tree overwrites)
            total[q] = lp[unsafe_offset=q]
        var tp = f32p(Int(total.unsafe_ptr()))
        host_tree(tp, 1, s_count, 1, REDUCE_SUM)
        f32p(r.out_total)[unsafe_offset=0] = total[0]
    _ = len(delta)
    _ = len(psi)
    _ = len(scr)
