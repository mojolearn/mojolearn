# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the hidden Markov models: the requests, the parameter tables, the M-step, the Baum-Welch driver and the
host column (lane nf-particle-hmm, 2026-12-01).

ONE REQUEST, TWO COLUMNS (seqmc/words.mojo). The door (bindings/seqmc_hmm_door.mojo) admits the observations and the
model and writes one request; `run_host` runs it here, the GPU binding's `x_seqmc_run` runs the same request through
seqmc/hmm_device.mojo. Both columns run the bodies of seqmc/hmm.mojo and seqmc/reduce.mojo, so they write the same
words. What runs on the host in either column is K-sized and stated where it is: the parameter tables (logs, the
Gaussian constants), the M-step, the convergence test, the initial parameters and the integer sequence plan.

THE DRIVER (`em_fit`, generic over the column's E-step, the construction of survival/cox.mojo `cox_newton`) follows
hmmlearn's `fit`: per iteration the E-step under the current parameters gives the total log-likelihood and the
expected counts, the M-step replaces the parameters named by `params`, the log-likelihood is recorded, and the loop
stops after n_iter iterations or when the gain over the previous iteration is below tol (PINNED: float32 words,
strict `<`; hmmlearn's ConvergenceMonitor, whose `converged` is also True when the iteration limit is reached).

No Python object, no module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from seqmc.arith import (
    F32P, I32P, I64P, f32p, i32p, i64p, ml, ad, sb, dv, lg, mx, tree_sum, LOG_2PI,
)
from seqmc.reduce import level_body, level_pairs, REDUCE_SUM
from seqmc.streams import seq_uniform, seq_stream, SEQ_EMISSION
from seqmc.words import WordReader
from seqmc.hmm import (
    EMIT_CATEGORICAL, EMIT_GAUSSIAN, SEQ_T_CHUNK, scratch_width, stats_width, col_start, col_trans, col_post,
    col_emit, forward_body, backward_body, stats_body, viterbi_body, map_body,
)

comptime RUN_HMM_FIT = 1
comptime RUN_HMM_POSTERIOR = 2
comptime RUN_HMM_VITERBI = 3

#: the `params` / `init_params` letters as bits: s, t, then e (categorical) or m and c (Gaussian)
comptime HMM_P_START = 1
comptime HMM_P_TRANS = 2
comptime HMM_P_EMIT = 4    # e (categorical), m (Gaussian means)
comptime HMM_P_COVARS = 8  # c (Gaussian)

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


struct HmmTables(Copyable, Movable):
    """The parameters as the bodies read them, made once per call (once per iteration in a fit): K-sized host
    work. `emit` is the categorical table or the means; `elog` the log table or the inverse variances; `econst` the
    Gaussian constants."""
    var pi: List[Float32]
    var a: List[Float32]
    var logpi: List[Float32]
    var loga: List[Float32]
    var emit: List[Float32]
    var elog: List[Float32]
    var econst: List[Float32]

    def __init__(out self):
        self.pi = List[Float32]()
        self.a = List[Float32]()
        self.logpi = List[Float32]()
        self.loga = List[Float32]()
        self.emit = List[Float32]()
        self.elog = List[Float32]()
        self.econst = List[Float32]()


struct HmmParams(Copyable, Movable):
    """The model being fitted (float32): start, transitions, emission table or means, variances (Gaussian)."""
    var pi: List[Float32]
    var a: List[Float32]
    var emit: List[Float32]
    var var_: List[Float32]

    def __init__(out self, r: HmmRequest):
        var k = r.k
        self.pi = _copy_in(r.pi, k)
        self.a = _copy_in(r.a, k * k)
        self.emit = _copy_in(r.emit, k * r.dm)
        self.var_ = _copy_in(r.var_, k * r.dm) if r.kind == EMIT_GAUSSIAN else List[Float32]()

    def publish(self, r: HmmRequest):
        """The fitted parameters into the door's buffers."""
        _copy_out(self.pi, r.pi)
        _copy_out(self.a, r.a)
        _copy_out(self.emit, r.emit)
        if r.kind == EMIT_GAUSSIAN:
            _copy_out(self.var_, r.var_)


def _copy_in(addr: Int, n: Int) -> List[Float32]:
    var v = List[Float32](length=max(n, 0), fill=Float32(0.0))
    if addr == 0:
        return v^
    var p = f32p(addr)
    for i in range(n):  # small-loop(a K-sized parameter block)
        v[i] = p[i]
    return v^


def _copy_out(v: List[Float32], addr: Int):
    if addr == 0:
        return
    var p = f32p(addr)
    for i in range(len(v)):  # small-loop(a K-sized parameter block)
        p[i] = v[i]


def prepare_tables(kind: Int, k: Int, dm: Int, p: HmmParams) raises -> HmmTables:
    """The bodies' tables from the parameters (K-sized; refuses a non-positive variance, hmmlearn's check)."""
    var t = HmmTables()
    t.pi = p.pi.copy()
    t.a = p.a.copy()
    t.logpi = List[Float32](length=k, fill=Float32(0.0))
    t.loga = List[Float32](length=k * k, fill=Float32(0.0))
    for i in range(k):  # small-loop(states)
        t.logpi[i] = lg(p.pi[i])
    for i in range(k * k):  # small-loop(K x K transitions)
        t.loga[i] = lg(p.a[i])
    t.emit = p.emit.copy()
    if kind == EMIT_CATEGORICAL:
        t.elog = List[Float32](length=k * dm, fill=Float32(0.0))
        for i in range(k * dm):  # small-loop(K x M emission table)
            t.elog[i] = lg(p.emit[i])
        t.econst = List[Float32](length=1, fill=Float32(0.0))
        return t^
    t.elog = List[Float32](length=k * dm, fill=Float32(0.0))
    t.econst = List[Float32](length=k, fill=Float32(0.0))
    var row = List[Float32](length=max(dm, 1), fill=Float32(0.0))
    var rp = f32p(Int(row.unsafe_ptr()))
    for j in range(k):  # small-loop(states)
        for d in range(dm):  # small-loop(features)
            var v = p.var_[j * dm + d]
            if not (v > Float32(0.0)):
                raise Error("ValueError: covars must be positive (state " + String(j) + ", feature " + String(d)
                            + ")")
            t.elog[j * dm + d] = dv(Float32(1.0), v)
            rp[d] = lg(v)
        var logdet = tree_sum(rp, dm)
        t.econst[j] = ml(Float32(-0.5), ad(ml(Float32(dm), LOG_2PI), logdet))
    _ = len(row)
    return t^


def _normalize(v: F32P, n: Int, scratch: F32P):
    """v / sum(v) (the tree sum); a row that sums to 0 stays 0 (hmmlearn's `normalize`)."""
    for i in range(n):  # small-loop(a K- or M-sized row)
        scratch[i] = v[i]
    var total = tree_sum(scratch, n)
    if not (total > Float32(0.0)):
        return
    for i in range(n):  # small-loop(a K- or M-sized row)
        v[i] = dv(v[i], total)


def _dirichlet_row(v: F32P, counts: F32P, n: Int, prior: Float32, scratch: F32P):
    """hmmlearn's MAP update of a probability row: max(prior - 1 + counts, 0), normalized."""
    var shift = sb(prior, Float32(1.0))
    for i in range(n):  # small-loop(a K- or M-sized row)
        v[i] = mx(ad(shift, counts[i]), Float32(0.0))
    _normalize(v, n, scratch)


def mstep(r: HmmRequest, counts: List[Float32], mut p: HmmParams) raises:
    """hmmlearn's `_do_mstep` for the parameters `r.pflags` names (K-sized host work, the same on both columns).
    PINNED: a Gaussian state whose posterior mass is exactly 0 keeps its mean and variance (hmmlearn divides 0 by 0)."""
    var k = r.k
    var dm = r.dm
    var c = f32p(Int(counts.unsafe_ptr()))
    var scratch = List[Float32](length=max(k, dm) + 1, fill=Float32(0.0))
    var sp = f32p(Int(scratch.unsafe_ptr()))
    if (r.pflags & HMM_P_START) != 0:
        _dirichlet_row(f32p(Int(p.pi.unsafe_ptr())), c + col_start(), k, Float32(r.start_prior), sp)
    if (r.pflags & HMM_P_TRANS) != 0:
        var ap = f32p(Int(p.a.unsafe_ptr()))
        for i in range(k):  # small-loop(states)
            _dirichlet_row(ap + i * k, c + col_trans(k) + i * k, k, Float32(r.trans_prior), sp)
    var ce = col_emit(k)
    var cp = col_post(k)
    if r.kind == EMIT_CATEGORICAL:
        if (r.pflags & HMM_P_EMIT) != 0:
            var ep = f32p(Int(p.emit.unsafe_ptr()))
            for i in range(k):  # small-loop(states)
                _dirichlet_row(ep + i * dm, c + ce + i * dm, dm, Float32(r.emit_prior), sp)
        _ = len(scratch)
        return
    var mp = Float32(r.means_prior)
    var mw = Float32(r.means_weight)
    var cpr = Float32(r.covars_prior)
    var cw = Float32(r.covars_weight)
    for j in range(k):  # small-loop(states)
        var post = c[cp + j]
        if not (post > Float32(0.0)) and not (mw > Float32(0.0)):
            continue
        var den = ad(mw, post)
        if (r.pflags & HMM_P_EMIT) != 0:
            for d in range(dm):  # small-loop(features)
                p.emit[j * dm + d] = dv(ad(ml(mw, mp), c[ce + j * dm + d]), den)
        if (r.pflags & HMM_P_COVARS) != 0:
            var cd = ad(mx(sb(cw, Float32(1.0)), Float32(0.0)), post)
            cd = mx(cd, Float32(1.0e-5))
            for d in range(dm):  # small-loop(features)
                var m = p.emit[j * dm + d]
                var md = sb(m, mp)
                var obs = c[ce + j * dm + d]
                var obs2 = c[ce + k * dm + j * dm + d]
                var cn = ad(sb(ad(ml(mw, ml(md, md)), obs2), ml(ml(Float32(2.0), m), obs)), ml(ml(m, m), post))
                p.var_[j * dm + d] = dv(ad(cpr, cn), cd)
            if r.spherical:
                for d in range(dm):  # small-loop(features)
                    sp[d] = p.var_[j * dm + d]
                var mean = dv(tree_sum(sp, dm), Float32(dm))
                for d in range(dm):  # small-loop(features)
                    p.var_[j * dm + d] = mean
    _ = len(scratch)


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
            var n = Int(lens[q])
            var t = 0
            while t < n:  # driver-loop: over a sequence's chunks
                self.useq.append(Int32(q))
                self.ut0.append(Int32(t))
                t += SEQ_T_CHUNK
        self.units = len(self.useq)


# ================================================================ the E-step's contract


trait HmmColumn:
    """What the driver needs from a column (the host cores or the device)."""

    def estep(mut self, t: HmmTables, mut counts: List[Float32]) raises -> Float32:
        """Forward, backward and the expected counts under `t`: the total log-likelihood, the counts' column sums
        into `counts`."""
        ...

    def feature_moments(mut self, full: Bool, mut mean: List[Float32], mut cov: List[Float32]) raises:
        """The column means and the covariance of the Gaussian observations (np.cov's ddof = 1): D variances, or
        the D x D matrix when `full`."""
        ...


def init_params[C: HmmColumn](r: HmmRequest, mut p: HmmParams, mut col: C) raises:
    """hmmlearn's `_init` for the letters `r.iflags` names. s and t: uniform. Categorical e: a uniform draw per
    cell from the counter-based stream (seed `random_state`, stream SEQ_EMISSION, index state M + symbol), rows
    normalized: hmmlearn's meaning, not NumPy's draw. Gaussian m: the K observations at rows floor((2k + 1) N / 2K)
    (hmmlearn runs k-means here); c: the variance of each feature over every row plus min_covar (np.cov, ddof 1),
    and for 'spherical' the mean of every word of cov + min_covar I (hmmlearn's
    `distribute_covar_matrix_to_match_covariance_type`)."""
    var k = r.k
    var dm = r.dm
    var u = dv(Float32(1.0), Float32(k))
    if (r.iflags & HMM_P_START) != 0:
        for i in range(k):  # small-loop(states)
            p.pi[i] = u
    if (r.iflags & HMM_P_TRANS) != 0:
        for i in range(k * k):  # small-loop(K x K)
            p.a[i] = u
    if r.kind == EMIT_CATEGORICAL:
        if (r.iflags & HMM_P_EMIT) != 0:
            var scratch = List[Float32](length=dm, fill=Float32(0.0))
            var sp = f32p(Int(scratch.unsafe_ptr()))
            var ep = f32p(Int(p.emit.unsafe_ptr()))
            for i in range(k * dm):  # small-loop(K x M cells)
                ep[i] = seq_uniform(UInt64(r.seed), seq_stream(0, SEQ_EMISSION), UInt64(i))
            for i in range(k):  # small-loop(states)
                _normalize(ep + i * dm, dm, sp)
            _ = len(scratch)
        return
    if (r.iflags & HMM_P_EMIT) != 0:
        var x = f32p(r.x)
        for j in range(k):  # small-loop(states: one observation row each)
            var row = ((2 * j + 1) * r.n) // (2 * k)
            for d in range(dm):  # small-loop(features)
                p.emit[j * dm + d] = x[row * dm + d]
    if (r.iflags & HMM_P_COVARS) != 0:
        var mean = List[Float32]()
        var cov = List[Float32]()
        col.feature_moments(r.spherical, mean, cov)
        var mc = Float32(r.min_covar)
        if r.spherical:
            # the mean of the D x D matrix cov + min_covar I: the tree sum of its words, plus D min_covar, over D^2
            var cp = f32p(Int(cov.unsafe_ptr()))
            var total = ad(tree_sum(cp, dm * dm), ml(Float32(dm), mc))
            var v = dv(total, Float32(dm * dm))
            for i in range(k * dm):  # small-loop(K x D)
                p.var_[i] = v
        else:
            for j in range(k):  # small-loop(states)
                for d in range(dm):  # small-loop(features)
                    p.var_[j * dm + d] = ad(cov[d], mc)


def em_fit[C: HmmColumn](r: HmmRequest, mut col: C) raises:
    """Baum-Welch (module docstring): the parameters in and out through the door's buffers, the log-likelihood
    history, the iteration count and the convergence flag."""
    var p = HmmParams(r)
    init_params(r, p, col)
    var w = stats_width(r.kind, r.k, r.dm)
    var counts = List[Float32](length=w, fill=Float32(0.0))
    var hist = f32p(r.out_hist)
    var ints = i64p(r.out_ints)
    var tol = Float32(r.tol)
    var prev = Float32(0.0)
    var iterations = 0
    var converged = r.n_iter == 0
    for it in range(r.n_iter):  # driver-loop: over the EM iterations
        var tables = prepare_tables(r.kind, r.k, r.dm, p)
        var cur = col.estep(tables, counts)
        mstep(r, counts, p)
        hist[it] = cur
        iterations = it + 1
        if iterations == r.n_iter or (it > 0 and sb(cur, prev) < tol):
            converged = True
            break
        prev = cur
    p.publish(r)
    ints[HMM_OUT_ITER] = Int64(iterations)
    ints[HMM_OUT_CONVERGED] = Int64(1) if converged else Int64(0)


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


struct HostHmm(HmmColumn, Movable):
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

    def passes(mut self, t: HmmTables, counts: Bool) raises -> Float32:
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
        var pi = f32p(Int(t.pi.unsafe_ptr()))
        var a = f32p(Int(t.a.unsafe_ptr()))
        var emit = f32p(Int(t.emit.unsafe_ptr()))
        var elog = f32p(Int(t.elog.unsafe_ptr()))
        var econst = f32p(Int(t.econst.unsafe_ptr()))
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
            total[q] = ll[q]
        var tp = f32p(Int(total.unsafe_ptr()))
        host_tree(tp, 1, s_count, 1, REDUCE_SUM)
        if r.out_loglik != 0:
            var dst = f32p(r.out_loglik)
            for q in range(s_count):  # small-loop(sequences: one word each)
                dst[q] = ll[q]
        if r.out_total != 0:
            f32p(r.out_total)[0] = total[0]
        return total[0]

    def estep(mut self, t: HmmTables, mut counts: List[Float32]) raises -> Float32:
        var total = self.passes(t, True)
        var w = stats_width(self.r.kind, self.r.k, self.r.dm)
        var part = f32p(Int(self.part.unsafe_ptr()))
        host_tree(part, 1, self.plan.units, w, REDUCE_SUM)
        for c in range(w):  # small-loop(the count columns)
            counts[c] = part[c]
        return total

    def feature_moments(mut self, full: Bool, mut mean: List[Float32], mut cov: List[Float32]) raises:
        var n = self.r.n
        var d = self.r.dm
        var x = f32p(self.r.x)
        mean = column_means_host(x, n, d)
        cov = centered_products_host(x, n, d, mean, full)


def column_means_host(x: F32P, n: Int, d: Int) -> List[Float32]:
    """Each feature's mean over the N rows: the row tree on a copy, then one division."""
    var slab = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    var sp = f32p(Int(slab.unsafe_ptr()))
    var tasks = tasks_for(n, n * d)
    var chunk = host_predict_chunk(n, tasks)

    def fill(task: Int) {imm sp, imm x, imm n, imm d, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
            for c in range(d):  # small-loop(features)
                sp[i * d + c] = x[i * d + c]

    host_parallelize(fill, tasks)
    host_tree(sp, 1, n, d, REDUCE_SUM)
    var mean = List[Float32](length=d, fill=Float32(0.0))
    for c in range(d):  # small-loop(features)
        mean[c] = dv(sp[c], Float32(n))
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
            centered_row_body(i, x, mp, d, full, sp + i * w)

    host_parallelize(fill, tasks)
    host_tree(sp, 1, n, w, REDUCE_SUM)
    var den = Float32(max(n - 1, 1))
    var cov = List[Float32](length=w, fill=Float32(0.0))
    for c in range(w):  # small-loop(D or D x D words)
        cov[c] = dv(sp[c], den)
    _ = len(mean)
    return cov^


@always_inline
def centered_row_body(i: Int, x: F32P, mean: F32P, d: Int, full: Bool, dst: F32P):
    """Row i's centred products: (x_c - m_c)^2 per feature, or (x_a - m_a)(x_b - m_b) for every pair."""
    if not full:
        for c in range(d):  # small-loop(features)
            var r = sb(x[i * d + c], mean[c])
            dst[c] = ml(r, r)
        return
    for a in range(d):  # small-loop(features)
        var ra = sb(x[i * d + a], mean[a])
        for b in range(d):  # small-loop(features)
            dst[a * d + b] = ml(ra, sb(x[i * d + b], mean[b]))


def hmm_host(r: HmmRequest) raises:
    """RUN of an HMM request on the host cores."""
    if r.op == RUN_HMM_FIT:
        var col = HostHmm(r, True)
        em_fit(r, col)
        return
    var p = HmmParams(r)
    var t = prepare_tables(r.kind, r.k, r.dm, p)
    if r.op == RUN_HMM_POSTERIOR:
        var col = HostHmm(r, False)
        _ = col.passes(t, False)
        if r.want_map:
            map_host(col._post_ptr(), r.n, r.k, i32p(r.out_path), r.out_mapsum)
        return
    if r.op == RUN_HMM_VITERBI:
        viterbi_host(r, t)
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
        f32p(out_mapsum)[0] = mp[0]
    _ = len(best)


def viterbi_host(r: HmmRequest, t: HmmTables):
    var kind = r.kind
    var k = r.k
    var dm = r.dm
    var x = f32p(r.x)
    var sym = i32p(r.sym)
    var off = i32p(r.off)
    var lens = i32p(r.lens)
    var logpi = f32p(Int(t.logpi.unsafe_ptr()))
    var loga = f32p(Int(t.loga.unsafe_ptr()))
    var emit = f32p(Int(t.emit.unsafe_ptr()))
    var elog = f32p(Int(t.elog.unsafe_ptr()))
    var econst = f32p(Int(t.econst.unsafe_ptr()))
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
            total[q] = lp[q]
        var tp = f32p(Int(total.unsafe_ptr()))
        host_tree(tp, 1, s_count, 1, REDUCE_SUM)
        f32p(r.out_total)[0] = total[0]
    _ = len(delta)
    _ = len(psi)
    _ = len(scr)
