# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a sampling request (lane nf-mcmc, 2026-12-01): the request words, the host column, and the host steps
both columns share.

ONE REQUEST, TWO COLUMNS. The door (bindings/bayes_mcmc_door.mojo) admits the inputs and writes one request of
Int64 words: the plan (bayes/samplers.mojo PL_*), the addresses of the admitted data, of the caller's initial
points and of the output arrays the door owns for the call. The host column runs it here (`run_host`: one host
task per chain); the device column is the GPU binding's typed table (`x_bayes_native_api_v1` operation 0,
bayes/native_entry.mojo, bayes/device.mojo: one device thread per chain). Both run the same bodies of bayes/samplers.mojo and
bayes/models.mojo over the same segments (bayes/schedule.mojo), so they write the same words.

THE HOST STEPS of either column, each once per call: the multivariate normal's precision matrix (k x k, float64
Cholesky then rounded to float32: `mvn_precision`), the schedule, and the status check of the chains' last words.
No host loop over iterations, chains' draws or rows on the device column (bayes/device.mojo states its own).

Request words: [0] RUN_MCMC, then the fields in the order `McmcRequest.read` takes them.
Module state: none.
"""
from std.memory import bitcast, unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from cholesky.chol_cell import chol_factor64, chol_inverse64  # lane w886: the one small float64 Cholesky
from bayes.common import F32P, I64P, fp, i64p
from bayes.gram import gram_coefs, gram_pull, gram_reference, gram_sum_items, gram_sums
from bayes.models import MODEL_MVN, MODEL_MAX_SITES, ModelView, constrain_body, model_data_words
from bayes.usermodel_view import plan_model_at  # lane nf-usermodels: a user model's view names its chain's scratch
from bayes.schedule import Schedule, make_schedule, EVENT_WINDOW_END, EVENT_WARMUP_END
from bayes.samplers import (
    Plan, plan_read, plan_model, init_body, segment_body, window_end_body, warmup_end_body, final_body,
    PL_COUNT, PL_WIN_LO, PL_WIN_HI, PL_WARMUP, PL_SAMPLES, PL_ADAPT_MASS, EF_COUNT, EI_COUNT, STATUS_OK, STATUS_NO_INIT, STATUS_STEP_SEARCH,
    STATUS_BAD_INIT, STATUS_DENSE_MASS, ALGO_RWM, GROUP_TRAJECTORY, GROUP_SLICE, GROUP_STOCHASTIC, GROUP_LADDER, GROUP_SWEEP,
    PL_AUX_COUNT, PL_GRAM, PL_LANGEVIN, algo_group, own_read,
)

comptime RUN_MCMC = 1


struct Words(Movable):
    """A request being written."""
    var w: List[Int64]

    def __init__(out self, op: Int):
        self.w = List[Int64]()
        self.w.append(Int64(op))

    def put(mut self, v: Int):
        self.w.append(Int64(v))

    def put64(mut self, v: Int64):
        self.w.append(v)

    def address(self) -> Int:
        return Int(self.w.unsafe_ptr())

    def count(self) -> Int:
        return len(self.w)


struct WordReader(Movable):
    """A request being read (at the address the door passed; it stays alive for the call)."""
    var p: MutPointer[Int64, MutUntrackedOrigin]
    var count: Int
    var at: Int

    def __init__(out self, address: Int, count: Int):
        self.p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        self.count = count
        self.at = 1

    def op(self) -> Int:
        return Int(self.p[unsafe_offset=0])

    def word(mut self) raises -> Int64:
        if self.at >= self.count:
            raise Error("RuntimeError: sampling request: " + String(self.count) + " words are too few")
        var v = self.p[unsafe_offset=self.at]
        self.at += 1
        return v

    def int(mut self) raises -> Int:
        return Int(self.word())


struct McmcRequest(Movable):
    """A sampling run: the plan words, the data and initial-point addresses, and the outputs the door owns:
    site t is a float32 (chains, kept, size_t) array (address 0 when the model has no such site); the extra
    fields are two float32 and three int64 (chains, kept) arrays (samplers.mojo EF_*, EI_*); the last state is
    the positions (chains, d), step sizes (chains) and inverse mass diagonals (chains, d; the matrices (chains, d, d)
    of a dense run), float32."""
    var plan: List[Int64]
    var a: Int
    var b: Int
    var init: Int
    var site: List[Int]
    var size: List[Int]
    var ef: List[Int]
    var ei: List[Int]
    var out_pos: Int
    var out_step: Int
    var out_invm: Int

    def __init__(out self):
        self.plan = List[Int64](length=PL_COUNT, fill=Int64(0))
        self.a = 0
        self.b = 0
        self.init = 0
        self.site = List[Int](length=MODEL_MAX_SITES, fill=0)
        self.size = List[Int](length=MODEL_MAX_SITES, fill=0)
        self.ef = List[Int](length=EF_COUNT, fill=0)
        self.ei = List[Int](length=EI_COUNT, fill=0)
        self.out_pos = 0
        self.out_step = 0
        self.out_invm = 0

    def write(self) -> Words:
        var w = Words(RUN_MCMC)
        for i in range(PL_COUNT):
            w.put64(self.plan[i])
        w.put(self.a)
        w.put(self.b)
        w.put(self.init)
        for t in range(MODEL_MAX_SITES):
            w.put(self.site[t])
            w.put(self.size[t])
        for f in range(EF_COUNT):
            w.put(self.ef[f])
        for f in range(EI_COUNT):
            w.put(self.ei[f])
        w.put(self.out_pos)
        w.put(self.out_step)
        w.put(self.out_invm)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> McmcRequest:
        var q = McmcRequest()
        for i in range(PL_COUNT):
            q.plan[i] = r.word()
        q.a = r.int()
        q.b = r.int()
        q.init = r.int()
        for t in range(MODEL_MAX_SITES):
            q.site[t] = r.int()
            q.size[t] = r.int()
        for f in range(EF_COUNT):
            q.ef[f] = r.int()
        for f in range(EI_COUNT):
            q.ei[f] = r.int()
        q.out_pos = r.int()
        q.out_step = r.int()
        q.out_invm = r.int()
        return q^

    def plan_view(self) -> Plan:
        return plan_read(i64p(Int(self.plan.unsafe_ptr())))


# ================================================================ host steps both columns share


def mvn_precision(cov_addr: Int, k: Int) raises -> List[Float32]:
    """The inverse of the k x k covariance (float32 words at `cov_addr`, its lower triangle read) as float32:
    Cholesky in float64 and `chol_inverse64` (cholesky/chol_cell.mojo; symmetric word for word), then each word
    rounded to float32. Once per call, k-sized: the documented host step of the multivariate normal target
    (bayes/models.mojo). A matrix that is not positive definite is refused."""
    var a = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=cov_addr)
    var l = List[Float64](length=k * k, fill=0.0)
    for i in range(k):  # small-loop(k x k: the covariance's words)
        for j in range(k):
            l[i * k + j] = Float64(a[unsafe_offset=i * k + j])
    if chol_factor64(l, k, k) != 0:
        raise Error("ValueError: covariance_matrix must be symmetric positive definite")
    var inverse = chol_inverse64(l, k)
    var res = List[Float32](length=k * k, fill=Float32(0.0))
    for i in range(k * k):  # small-loop(k x k: the precision's words)
        res[i] = Float32(inverse[i])
    return res^


def gaussian_factor(mean: List[Float64], cov: List[Float64], d: Int) raises -> List[Float32]:
    """The constants of an elliptical slice run (bayes/samplers.mojo PL_AUX): the mean's d words, then the lower Cholesky
    factor of the d x d covariance (its lower triangle is read), row-major with zeros above, factored in float64 and
    rounded. Once per call, d-sized, as `mvn_precision`. A covariance without a factor in float32 is refused."""
    var l = cov.copy()
    if chol_factor64(l, d, d) != 0:
        raise Error("ValueError: EllipticalSliceSampler: cov must be symmetric positive definite")
    var res = List[Float32](length=d + d * d, fill=Float32(0.0))
    for i in range(d):  # small-loop(d x d: the factor's words)
        res[i] = Float32(mean[i])
        for j in range(i + 1):
            res[d + i * d + j] = Float32(l[i * d + j])
        var pivot = res[d + i * d + i]
        if not (pivot > Float32(0.0)) or pivot - pivot != Float32(0.0):
            raise Error("ValueError: EllipticalSliceSampler: cov is not positive definite in float32")
    return res^


def status_check(status: F32P, chains: Int) raises:
    """Every chain's last status word (samplers.mojo STATUS_*): the first failing chain is refused in words."""
    for c in range(chains):  # small-loop(chains: one word each)
        var s = Int(status[unsafe_offset=c])
        if s == STATUS_OK:
            continue
        if s == STATUS_NO_INIT:
            raise Error("RuntimeError: MCMC: chain " + String(c) + " found no initial point with a finite log "
                        + "density and gradient in 100 draws from uniform(-2, 2); pass init_params")
        if s == STATUS_BAD_INIT:
            raise Error("ValueError: MCMC: init_params of chain " + String(c) + " gives a non-finite log density "
                        + "or gradient")
        if s == STATUS_STEP_SEARCH:
            raise Error("RuntimeError: MCMC: chain " + String(c) + ": the step-size search left (0, 1e7); the "
                        + "posterior may be improper or its scale extreme")
        if s == STATUS_DENSE_MASS:
            raise Error("RuntimeError: MCMC: chain " + String(c) + ": the dense mass matrix of a warmup window is not "
                        + "positive definite in float32; put the parameters on comparable scales or pass "
                        + "dense_mass=False")
        raise Error("RuntimeError: MCMC: chain " + String(c) + " stopped with status " + String(s))


def request_schedule(mut q: McmcRequest) -> Schedule:
    """The run's schedule (bayes/schedule.mojo); its slow-window bounds are written into the plan words."""
    var sch = make_schedule(Int(q.plan[PL_WARMUP]), Int(q.plan[PL_SAMPLES]), q.plan[PL_ADAPT_MASS] != 0)
    q.plan[PL_WIN_LO] = Int64(sch.win_lo)
    q.plan[PL_WIN_HI] = Int64(sch.win_hi)
    return sch^


def data_b(q: McmcRequest, pl: Plan, mut prec: List[Float32]) raises -> Int:
    """The address of data buffer `b` the bodies read: the precision for the multivariate normal (formed here,
    kept in `prec` by the caller for the call), else the admitted buffer as it is."""
    if pl.kind == MODEL_MVN:
        prec = mvn_precision(q.b, pl.p)
        return Int(prec.unsafe_ptr())
    return q.b


# ================================================================ the host column


def _density_work(pl: Plan) -> Int:
    """One log density and its gradient, in scalar operations (core/host_predict_threads.mojo's unit), from the plan's
    sizes: a row's linear predictor and its share of the gradient, one link function, the parameters' priors; the
    normal model's quadratic form. A user model's own steps are not in the plan: a row counts as the built-in ones do.
    It sets how many chains run at once, never a draw: a chain reads its own stream and state."""
    if pl.kind == MODEL_MVN:
        return pl.d * (2 * pl.d + 16)
    return pl.n * (4 * pl.p + 40) + 16 * pl.d


def _gram_host(pl: Plan, a_addr: Int, b_addr: Int, at: Int, planp: Int):
    """A Gibbs run's sufficient statistics of a linear regression into the room behind the sweep's constants, word `at` of
    data buffer `a` (bayes/gram.mojo): the device column's three launches, one host task an entry. Once per run."""
    var c = gram_coefs(pl.p, pl.intercept)
    var items = gram_sum_items(c)

    def sums(t: Int) {imm a_addr, imm b_addr, imm at, imm planp}:
        gram_sums(plan_model(plan_read(i64p(planp)), fp(a_addr), fp(b_addr)), fp(a_addr).unsafe_offset(at), t)

    host_parallelize(sums, items, 2 * items * pl.n)
    gram_reference(plan_model(pl, fp(a_addr), fp(b_addr)), fp(a_addr).unsafe_offset(at))

    def pulls(t: Int) {imm a_addr, imm b_addr, imm at, imm planp}:
        gram_pull(plan_model(plan_read(i64p(planp)), fp(a_addr), fp(b_addr)), fp(a_addr).unsafe_offset(at), t)

    host_parallelize(pulls, c + 1, 2 * (c + 1) * pl.n * c)


def _chain_segment[DENSE: Bool, GROUP: Int](pl: Plan, plan: I64P, m: ModelView, c: Int, it0: Int, it1: Int, event: Int, w: F32P,
                                            up: F32P, efp: F32P, eip: I64P):
    """One chain's task of a segment: its iterations, then the segment's event (the other groups tune nothing at one)."""
    segment_body[DENSE, GROUP](pl, own_read[GROUP](plan), m, c, it0, it1, w, up, efp, eip)
    comptime if GROUP == GROUP_TRAJECTORY:
        if event == EVENT_WINDOW_END:
            window_end_body[DENSE](pl, m, c, it1 - 1, w)
        elif event == EVENT_WARMUP_END:
            warmup_end_body(pl, w)


def run_host(address: Int, count: Int) raises:
    """RUN of a request on the host column: one host task per chain for the start, each segment, each window end
    and the end of warmup; one task per block of draws for the outputs."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op != RUN_MCMC:
        raise Error("RuntimeError: unknown sampling request " + String(op))
    var q = McmcRequest.read(reader)
    var sch = request_schedule(q)
    var pl = q.plan_view()
    var prec = List[Float32]()
    var b_addr = data_b(q, pl, prec)
    var a_addr = q.a
    var chains = pl.chains
    var d = pl.d
    var kept = pl.kept
    var ws = List[Float32](length=chains * pl.stride, fill=Float32(0.0))
    var out_u = List[Float32](length=max(chains * kept * d, 1), fill=Float32(0.0))
    var ef = List[Float32](length=max(EF_COUNT * chains * kept, 1), fill=Float32(0.0))
    var ei = List[Int64](length=max(EI_COUNT * chains * kept, 1), fill=Int64(0))
    var planp = Int(q.plan.unsafe_ptr())
    var wsp = Int(ws.unsafe_ptr())
    var up = Int(out_u.unsafe_ptr())
    var efp = Int(ef.unsafe_ptr())
    var eip = Int(ei.unsafe_ptr())
    var initp = q.init if q.init != 0 else wsp

    def start(c: Int) {imm planp, imm a_addr, imm b_addr, imm wsp, imm initp}:
        var tp = plan_read(i64p(planp))
        var w = fp(wsp).unsafe_offset(c * tp.stride)
        var m = plan_model_at(tp, fp(a_addr), fp(b_addr), w)
        if tp.dense:  # once per chain: the mass matrix's form is a compile-time word of the bodies
            init_body[True](tp, m, c, w, fp(initp))
        elif algo_group(tp.algo) == GROUP_LADDER:
            init_body[False, True](tp, m, c, w, fp(initp))
        else:
            init_body[False](tp, m, c, w, fp(initp))

    var gram = q.plan[PL_GRAM] != 0
    if gram:
        _gram_host(pl, a_addr, b_addr, model_data_words(pl.kind, pl.n, pl.p, False) + Int(q.plan[PL_AUX_COUNT]), planp)
    var density = _density_work(pl)
    host_parallelize(start, chains, 2 * chains * density)  # an initial point: a density and its gradient, or a few
    # an iteration: a transition's densities (`nsteps`, which the member writes for every sampler that knows it: leapfrog
    # steps, a sweep's coordinates, a ladder's replicas; eight where the trajectory or the slice finds its length)
    if gram:  # (a sweep's density reads d x d words, no row)
        density = pl.d * (4 * pl.d + 40)
    var iteration = chains * density * (1 if pl.algo == ALGO_RWM else (pl.nsteps if pl.nsteps > 0 else 8))
    for s in range(len(sch.starts)):  # driver-loop: over the schedule's segments
        var it0 = sch.starts[s]
        var it1 = sch.ends[s]
        var event = sch.events[s]

        def seg(c: Int) {imm planp, imm a_addr, imm b_addr, imm wsp, imm up, imm efp, imm eip, imm it0, imm it1,
                         imm event}:
            var tp = plan_read(i64p(planp))
            var m = plan_model_at(tp, fp(a_addr), fp(b_addr), fp(wsp).unsafe_offset(c * tp.stride))
            var w = fp(wsp).unsafe_offset(c * tp.stride)
            var group = algo_group(tp.algo)
            if tp.dense:  # once per chain and segment
                _chain_segment[True, GROUP_TRAJECTORY](tp, i64p(planp), m, c, it0, it1, event, w, fp(up), fp(efp), i64p(eip))
            elif group == GROUP_TRAJECTORY:
                _chain_segment[False, GROUP_TRAJECTORY](tp, i64p(planp), m, c, it0, it1, event, w, fp(up), fp(efp), i64p(eip))
            elif group == GROUP_SLICE:
                _chain_segment[False, GROUP_SLICE](tp, i64p(planp), m, c, it0, it1, event, w, fp(up), fp(efp), i64p(eip))
            elif group == GROUP_STOCHASTIC:
                _chain_segment[False, GROUP_STOCHASTIC](tp, i64p(planp), m, c, it0, it1, event, w, fp(up), fp(efp), i64p(eip))
            elif group == GROUP_SWEEP:
                _chain_segment[False, GROUP_SWEEP](tp, i64p(planp), m, c, it0, it1, event, w, fp(up), fp(efp), i64p(eip))
            else:
                _chain_segment[False, GROUP_LADDER](tp, i64p(planp), m, c, it0, it1, event, w, fp(up), fp(efp), i64p(eip))

        host_parallelize(seg, chains, (it1 - it0) * iteration)
    # the outputs: the named sites of every kept draw, then the extra fields and the last state
    var draws = chains * kept
    var s0 = q.site[0] if q.site[0] != 0 else up
    var s1 = q.site[1] if q.site[1] != 0 else up
    var s2 = q.site[2] if q.site[2] != 0 else up
    var s3 = q.site[3] if q.site[3] != 0 else up
    var units = host_predict_task_count_work(draws, draws * d)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(draws, units)

    def sites(unit: Int) {imm planp, imm a_addr, imm b_addr, imm up, imm s0, imm s1, imm s2, imm s3, imm chunk,
                          imm draws}:
        var tp = plan_read(i64p(planp))
        var m = plan_model(tp, fp(a_addr), fp(b_addr))
        for t in range(unit * chunk, min((unit + 1) * chunk, draws)):  # this task's draws
            constrain_body(m, fp(up).unsafe_offset(t * tp.d), t, draws, fp(s0), fp(s1), fp(s2), fp(s3))

    if draws > 0:
        host_parallelize(sites, units)
    for f in range(EF_COUNT):  # small-loop(the two float extra fields: one copy each)
        if draws > 0:
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.ef[f]),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=efp + 4 * f * draws),
                          count=draws)
    for f in range(EI_COUNT):  # small-loop(the three integer extra fields: one copy each)
        if draws > 0:
            unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q.ei[f]),
                          src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=eip + 8 * f * draws),
                          count=draws)
    var status = List[Float32](length=chains, fill=Float32(0.0))
    var stp = Int(status.unsafe_ptr())
    var posp = q.out_pos
    var epsp = q.out_step
    var invp = q.out_invm
    var langevin = q.plan[PL_LANGEVIN] != 0

    def last(c: Int) {imm planp, imm wsp, imm posp, imm epsp, imm invp, imm stp, imm langevin}:
        var tp = plan_read(i64p(planp))
        var w = fp(wsp).unsafe_offset(c * tp.stride)
        if langevin:  # once per chain: a MALA run states its step in its own words
            final_body[True](tp, c, w, fp(posp), fp(epsp), fp(invp), fp(stp))
        else:
            final_body[False](tp, c, w, fp(posp), fp(epsp), fp(invp), fp(stp))

    host_parallelize(last, chains, 8 * chains * d)
    status_check(fp(stp), chains)
    _ = len(ws)
    _ = len(out_u)
    _ = len(ef)
    _ = len(ei)
    _ = len(prec)
    _ = len(status)
    _ = len(q.plan)
