# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the particle filters: the request, the model's parameter block, the step order and the host column (lane
nf-particle-hmm, 2026-12-01).

ONE REQUEST, TWO COLUMNS (seqmc/words.mojo). The door (bindings/seqmc_pf_door.mojo) admits the observations and
the model and writes one request; `pf_host` runs it here, seqmc/pf_device.mojo `pf_device` runs the same request on
the device. Both build the same parameter block (`pf_prepare`, host work of a few dozen words) and run `pf_drive`,
the one order of the steps of seqmc/pf.mojo, so both columns write the same words. The host column runs every unit
step as one parallel split over its units and every reduction as seqmc/reduce.mojo's row tree.

No Python object, no module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from seqmc.arith import F32P, I64P, f32p, i32p, i64p, ml, ad, sb, dv, lg, sq, tree_sum, neg_inf32, LOG_2PI
from seqmc.words import WordReader
from seqmc.reduce import level_body, level_pairs, chunk_count, REDUCE_SUM, REDUCE_MAX
from seqmc.hmm_run import tasks_for
from seqmc.pf import (
    SEQ_PF_DIM, PF_SCRATCH, OBS_LINEAR, OBS_SV, OBS_BEARING, OBS_USER, PF_C, PF_F, PF_LX, PF_MU0, PF_L0, PF_G, PF_LY,
    PF_OCONST, PF_SX, PF_SY, PF_WORDS, PT_B, PT_N, PT_T, PT_DX, PT_DY, PT_OBS, PT_AUX, PT_SCHEME, PT_SEED, PT_ESSMIN,
    PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_E, PT_CDF, PT_TOT, PT_ANC, PT_SLAB, PT_MX, PT_LA, PT_RS, PT_LOGLT, PT_INC,
    PT_SP, PT_MEAN, PT_Y, PT_MP, PT_SCR, PT_OUT_LOGLTS, PT_OUT_ESS, PT_OUT_RS, PT_OUT_MEANS, PT_OUT_VARS, PT_OUT_X,
    PT_OUT_LW, PT_WORDS, PT_UT, PT_UO, PT_USCR, PT_UW, PT_HAS_UT, PT_HAS_UO, pf_tab, PF_OP_INIT, PF_OP_AUX, PF_OP_TAKE, PF_OP_WEIGHTS, PF_OP_DECIDE, PF_OP_SCAN_CHUNK,
    PT_OUT_ANC, PF_OP_KEEP_ANC,
    PF_OP_SCAN_OFFSETS, PF_OP_SCAN_APPLY, PF_OP_RESAMPLE, PF_OP_PROPAGATE, PF_OP_EXPW, PF_OP_INC, PF_OP_NORM,
    PF_OP_MEAN, PF_OP_VAR, PF_OP_VARTAKE, PF_OP_FINAL, pf_unit, PT_QSORT, RESAMPLE_QMC,
)
from seqmc.pf_qmc import (
    pf_qmc_unit, qsort_passes, QSORT_WORDS, PQ_OP_INIT, PQ_OP_KEYS, PQ_OP_MERGE, PQ_OP_WEIGHTS, PQ_OP_RESAMPLE,
    PQ_OP_PROPAGATE,
)
from randstreams.qmc import QmcTable, QMC_SOBOL, sobol_table

comptime RUN_PF_FILTER = 11

#: the model words the door writes (float32 each, row stride SEQ_PF_DIM): c, F, cov_X, mu_0, cov_0, G, cov_Y, then
#: the bearings sensor (s_x, s_y)
comptime PM_C = 0
comptime PM_F = 4
comptime PM_COVX = 20
comptime PM_MU0 = 36
comptime PM_COV0 = 40
comptime PM_G = 56
comptime PM_COVY = 72
comptime PM_SX = 88
comptime PM_SY = 89
comptime PM_WORDS = 92


struct PfRequest(Copyable, Movable):
    """A filtering request: B filters of N particles over T steps; the model words; the outputs the door owns."""
    var b: Int
    var t: Int
    var n: Int
    var dx: Int
    var dy: Int
    var obs: Int
    var factor_x: Bool  # the model's cov_X words already hold its lower factor (BearingsOnly)
    var aux: Bool
    var scheme: Int
    var essmin: Float64
    var seed: Int
    var y: Int           # float32 B x T x dy
    var model: Int       # float32 PM_WORDS
    var out_loglts: Int  # float32 B x T
    var out_ess: Int     # float32 B x T
    var out_rs: Int      # int32 B x T
    var out_means: Int   # float32 B x T x dx
    var out_vars: Int    # float32 B x T x dx
    var out_x: Int       # float32 B x N x dx
    var out_lw: Int      # float32 B x N
    var user_t: Int      # float32 plan words of the user transition (0: built in)
    var user_tn: Int
    var user_o: Int      # float32 plan words of the user observation (OBS_USER)
    var user_on: Int
    var user_w: Int      # the user programs' scratch words per particle
    var out_anc: Int     # int32 B x T x N: store_history's ancestors (task T17); 0: not kept, nothing written

    def __init__(out self):
        self.b = 0
        self.t = 0
        self.n = 0
        self.dx = 0
        self.dy = 0
        self.obs = 0
        self.factor_x = False
        self.aux = False
        self.scheme = 0
        self.essmin = 0.5
        self.seed = 0
        self.y = 0
        self.model = 0
        self.out_loglts = 0
        self.out_ess = 0
        self.out_rs = 0
        self.out_means = 0
        self.out_vars = 0
        self.out_x = 0
        self.out_lw = 0
        self.user_t = 0
        self.user_tn = 0
        self.user_o = 0
        self.user_on = 0
        self.user_w = 0
        self.out_anc = 0

    @staticmethod
    def read(mut r: WordReader) raises -> PfRequest:
        """The fields in the order bindings/seqmc_pf_door.mojo writes them."""
        var q = PfRequest()
        q.b = r.int()
        q.t = r.int()
        q.n = r.int()
        q.dx = r.int()
        q.dy = r.int()
        q.obs = r.int()
        q.factor_x = r.flag()
        q.aux = r.flag()
        q.scheme = r.int()
        q.essmin = r.f64()
        q.seed = r.int()
        q.y = r.int()
        q.model = r.int()
        q.out_loglts = r.int()
        q.out_ess = r.int()
        q.out_rs = r.int()
        q.out_means = r.int()
        q.out_vars = r.int()
        q.out_x = r.int()
        q.out_lw = r.int()
        q.user_t = r.int()
        q.user_tn = r.int()
        q.user_o = r.int()
        q.user_on = r.int()
        q.user_w = r.int()
        q.out_anc = r.int()  # task T17: the last word (seqmc/seqmc_member.mojo `seqmc_pf_filter` writes it last)
        return q^


def chol_body(a: F32P, l: F32P, n: Int, semidefinite: Bool, scr: F32P) raises:
    """The lower Cholesky factor of the n x n matrix a (row stride SEQ_PF_DIM) into l, in the family's float32
    arithmetic: each pivot's and each entry's earlier products summed by the tree. A zero pivot is a zero column
    when `semidefinite` (a covariance with a deterministic direction); a negative pivot, or a zero one otherwise,
    is refused."""
    for i in range(SEQ_PF_DIM * SEQ_PF_DIM):  # small-loop(the 4 x 4 block)
        l[unsafe_offset=i] = Float32(0.0)
    for j in range(n):  # small-loop(columns)
        for k in range(j):  # small-loop(earlier columns)
            var v = l[unsafe_offset=j * SEQ_PF_DIM + k]
            scr[unsafe_offset=k] = ml(v, v)
        var s = sb(a[unsafe_offset=j * SEQ_PF_DIM + j], tree_sum(scr, j))
        if s < Float32(0.0) or (s == Float32(0.0) and not semidefinite):
            raise Error("ValueError: a covariance matrix of the model is not positive definite")
        if s == Float32(0.0):
            continue
        var d = sq(s)
        l[unsafe_offset=j * SEQ_PF_DIM + j] = d
        for i in range(j + 1, n):  # small-loop(rows below the pivot)
            for k in range(j):  # small-loop(earlier columns)
                scr[unsafe_offset=k] = ml(l[unsafe_offset=i * SEQ_PF_DIM + k], l[unsafe_offset=j * SEQ_PF_DIM + k])
            l[unsafe_offset=i * SEQ_PF_DIM + j] = dv(sb(a[unsafe_offset=i * SEQ_PF_DIM + j], tree_sum(scr, j)), d)


def pf_prepare(r: PfRequest) raises -> List[Float32]:
    """The parameter block of seqmc/pf.mojo from the model words: c, F, the Cholesky factors of cov_X and cov_0
    (semi-definite allowed; cov_X's words are the factor itself when `factor_x`), G and the factor of cov_Y
    (definite), the observation's constant and the sensor."""
    var w = f32p(r.model)
    var p = List[Float32](length=PF_WORDS, fill=Float32(0.0))
    var pp = f32p(Int(p.unsafe_ptr()))
    var scratch = List[Float32](length=SEQ_PF_DIM, fill=Float32(0.0))
    var sp = f32p(Int(scratch.unsafe_ptr()))
    for i in range(SEQ_PF_DIM):  # small-loop(state dimensions)
        pp[unsafe_offset=PF_C + i] = w[unsafe_offset=PM_C + i]
        pp[unsafe_offset=PF_MU0 + i] = w[unsafe_offset=PM_MU0 + i]
    for i in range(SEQ_PF_DIM * SEQ_PF_DIM):  # small-loop(the 4 x 4 blocks)
        pp[unsafe_offset=PF_F + i] = w[unsafe_offset=PM_F + i]
        pp[unsafe_offset=PF_G + i] = w[unsafe_offset=PM_G + i]
    if r.factor_x:
        for i in range(SEQ_PF_DIM * SEQ_PF_DIM):  # small-loop(the 4 x 4 block)
            pp[unsafe_offset=PF_LX + i] = w[unsafe_offset=PM_COVX + i]
    else:
        chol_body(w.unsafe_offset(PM_COVX), pp.unsafe_offset(PF_LX), r.dx, True, sp)
    chol_body(w.unsafe_offset(PM_COV0), pp.unsafe_offset(PF_L0), r.dx, True, sp)
    pp[unsafe_offset=PF_SX] = w[unsafe_offset=PM_SX]
    pp[unsafe_offset=PF_SY] = w[unsafe_offset=PM_SY]
    if r.obs == OBS_SV or r.obs == OBS_USER:
        pp[unsafe_offset=PF_OCONST] = Float32(0.0)
    elif r.obs == OBS_BEARING:
        var sigma = sq(w[unsafe_offset=PM_COVY])
        if not (sigma > Float32(0.0)):
            raise Error("ValueError: BearingsOnly: sigmaY must be positive")
        pp[unsafe_offset=PF_LY] = sigma
        pp[unsafe_offset=PF_OCONST] = sb(ml(Float32(-0.5), LOG_2PI), lg(sigma))
    else:
        chol_body(w.unsafe_offset(PM_COVY), pp.unsafe_offset(PF_LY), r.dy, False, sp)
        for i in range(r.dy):  # small-loop(observation dimensions)
            sp[unsafe_offset=i] = lg(pp[unsafe_offset=PF_LY + i * SEQ_PF_DIM + i])
        var logdet_half = tree_sum(sp, r.dy)
        pp[unsafe_offset=PF_OCONST] = sb(ml(Float32(-0.5), ml(Float32(r.dy), LOG_2PI)), logdet_half)
    _ = len(scratch)
    return p^


# ================================================================ the step order


trait PfColumn:
    """What the driver needs from a column: run every unit of a step, and the row tree of the slab."""

    def units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        ...

    def tree(mut self, width: Int, op: Int) raises:
        ...

    def qmc_units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        """`units` of a quasi-Monte Carlo step (seqmc/pf_qmc.mojo `pf_qmc_unit`)."""
        ...


def pf_drive[C: PfColumn](mut col: C, r: PfRequest) raises:
    """THE ONE ORDER of the filter's steps (seqmc/pf.mojo module docstring), the same on both columns. A quasi-Monte
    Carlo filter (`RESAMPLE_QMC`) replaces the draws, the resampling and the move by seqmc/pf_qmc.mojo's steps."""
    var nb = r.b
    var n = r.n
    var units = nb * n
    var cur = 0
    var qmc = r.scheme == RESAMPLE_QMC
    var passes = qsort_passes(n)
    var last = passes & 1  # the buffer of sorted entries the last pass writes
    if qmc:
        col.qmc_units(PQ_OP_INIT, units, 0, cur)
    else:
        col.units(PF_OP_INIT, units, 0, cur)
    for t in range(r.t):  # driver-loop: over the time steps (the filter is sequential in time by nature)
        col.units(PF_OP_AUX, units, t, cur)
        col.tree(1, REDUCE_MAX)
        col.units(PF_OP_TAKE, nb, t, cur)
        col.units(PF_OP_WEIGHTS, units, t, cur)
        col.tree(2, REDUCE_SUM)
        col.units(PF_OP_DECIDE, nb, t, cur)
        var points = qmc and t > 0  # this step resamples and moves by quasi-Monte Carlo points
        if points:
            col.qmc_units(PQ_OP_KEYS, units, t, cur)
            for p in range(passes):  # driver-loop: over the merge sort's passes (log2 N)
                col.qmc_units(PQ_OP_MERGE, units, p, cur)
            col.qmc_units(PQ_OP_WEIGHTS, units, t, last)
        if t > 0:
            col.units(PF_OP_SCAN_CHUNK, nb * chunk_count(n), t, cur)
            col.units(PF_OP_SCAN_OFFSETS, nb, t, cur)
            col.units(PF_OP_SCAN_APPLY, units, t, cur)
        if points:
            col.qmc_units(PQ_OP_RESAMPLE, units, t, last)
        else:
            col.units(PF_OP_RESAMPLE, units, t, cur)
        if r.out_anc != 0:
            # task T17 (store_history=True): this step's ancestors into the history; a request that does not keep
            # them launches nothing more (one compare per step on the driver)
            col.units(PF_OP_KEEP_ANC, units, t, cur)
        if points:
            col.qmc_units(PQ_OP_PROPAGATE, units, t, cur)
        else:
            col.units(PF_OP_PROPAGATE, units, t, cur)
        cur = 1 - cur
        col.tree(1, REDUCE_MAX)
        col.units(PF_OP_TAKE, nb, t, cur)
        col.units(PF_OP_EXPW, units, t, cur)
        col.tree(1, REDUCE_SUM)
        col.units(PF_OP_INC, nb, t, cur)
        col.units(PF_OP_NORM, units, t, cur)
        col.tree(r.dx, REDUCE_SUM)
        col.units(PF_OP_MEAN, nb, t, cur)
        col.units(PF_OP_VAR, units, t, cur)
        col.tree(r.dx, REDUCE_SUM)
        col.units(PF_OP_VARTAKE, nb, t, cur)
    col.units(PF_OP_FINAL, units, r.t, cur)


def pf_table_sizes(r: PfRequest, mut tab: List[Int64]):
    """The table's size and option words (the addresses are each column's)."""
    tab[PT_B] = Int64(r.b)
    tab[PT_N] = Int64(r.n)
    tab[PT_T] = Int64(r.t)
    tab[PT_DX] = Int64(r.dx)
    tab[PT_DY] = Int64(r.dy)
    tab[PT_OBS] = Int64(r.obs)
    tab[PT_AUX] = Int64(1) if r.aux else Int64(0)
    tab[PT_SCHEME] = Int64(r.scheme)
    tab[PT_SEED] = Int64(r.seed)
    # a quasi-Monte Carlo filter resamples at every step after the first: a threshold no size reaches
    var essmin = -neg_inf32() if r.scheme == RESAMPLE_QMC else Float32(r.essmin)
    tab[PT_ESSMIN] = Int64(Int(bitcast[DType.uint32](essmin)))
    tab[PT_UW] = Int64(r.user_w)
    # whether each user program is present: a flag of its own, as a place (an offset on the device) may be 0
    tab[PT_HAS_UT] = Int64(1) if r.user_t != 0 else Int64(0)
    tab[PT_HAS_UO] = Int64(1) if r.user_o != 0 else Int64(0)


def pf_sobol(r: PfRequest) raises -> QmcTable:
    """The request's scrambled Sobol table: one dimension for the ancestors and one per state coordinate; an empty
    table for a filter that draws from the stream. Once per request, a few dozen words a dimension."""
    if r.scheme != RESAMPLE_QMC:
        return QmcTable(QMC_SOBOL, 0, List[UInt32](), UInt64(0))
    return sobol_table(r.dx + 1, True, UInt64(r.seed))


def pf_sorted_words(r: PfRequest) -> Int:
    """The int32 words of the two buffers of sorted entries (none but for a quasi-Monte Carlo filter)."""
    return 2 * r.b * r.n * QSORT_WORDS if r.scheme == RESAMPLE_QMC else 0


# ================================================================ the host column


struct PfHost(PfColumn, Movable):
    """The host column of one request: the work buffers and the table of their host addresses."""
    var r: PfRequest
    var sobol: QmcTable
    var sorted: List[Int32]
    var bufs: List[List[Float32]]
    var anc: List[Int32]
    var rs: List[Int32]
    var params: List[Float32]
    var uscr: List[Float32]
    var tab: List[Int64]

    def __init__(out self, r: PfRequest) raises:
        var units = r.b * r.n
        var params = pf_prepare(r)
        var bufs = List[List[Float32]]()
        var anc = List[Int32](length=max(units, 1), fill=Int32(0))
        var rs = List[Int32](length=max(r.b, 1), fill=Int32(0))
        var tab = List[Int64](length=PT_WORDS, fill=Int64(0))
        pf_table_sizes(r, tab)
        var width = max(2, r.dx)
        # the work buffers, in slot order: X0, X1, LW, A, LETA, E, CDF, TOT, SLAB, MX, LA, LOGLT, INC, SP, MEAN, SCR
        var sizes: List[Int] = [units * r.dx, units * r.dx, units, units, units, units, units,
                                r.b * chunk_count(r.n), units * width, r.b, r.b, r.b, r.b, r.b, r.b * r.dx,
                                units * PF_SCRATCH]
        var slots: List[Int] = [PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_E, PT_CDF, PT_TOT, PT_SLAB, PT_MX, PT_LA,
                                PT_LOGLT, PT_INC, PT_SP, PT_MEAN, PT_SCR]
        for i in range(len(sizes)):  # small-loop(the sixteen work buffers)
            bufs.append(List[Float32](length=max(sizes[i], 1), fill=Float32(0.0)))
        # each inner list's storage stays where it is when the outer list moves into self below
        for i in range(len(slots)):  # small-loop(the sixteen work buffers)
            tab[slots[i]] = Int64(Int(bufs[i].unsafe_ptr()))
        tab[PT_ANC] = Int64(Int(anc.unsafe_ptr()))
        tab[PT_RS] = Int64(Int(rs.unsafe_ptr()))
        tab[PT_Y] = Int64(r.y)
        tab[PT_MP] = Int64(Int(params.unsafe_ptr()))
        tab[PT_OUT_LOGLTS] = Int64(r.out_loglts)
        tab[PT_OUT_ESS] = Int64(r.out_ess)
        tab[PT_OUT_RS] = Int64(r.out_rs)
        tab[PT_OUT_MEANS] = Int64(r.out_means)
        tab[PT_OUT_VARS] = Int64(r.out_vars)
        tab[PT_OUT_X] = Int64(r.out_x)
        tab[PT_OUT_LW] = Int64(r.out_lw)
        tab[PT_OUT_ANC] = Int64(r.out_anc)  # task T17: read only by PF_OP_KEEP_ANC, launched only when kept
        # the user programs (UserStateSpace): the door's plan words, and one scratch area per particle
        var uscr = List[Float32](length=max(units * r.user_w, 1), fill=Float32(0.0))
        tab[PT_UT] = Int64(r.user_t)
        tab[PT_UO] = Int64(r.user_o)
        tab[PT_USCR] = Int64(Int(uscr.unsafe_ptr()))
        var sorted = List[Int32](length=max(pf_sorted_words(r), 1), fill=Int32(0))
        tab[PT_QSORT] = Int64(Int(sorted.unsafe_ptr()))
        self.sobol = pf_sobol(r)
        self.sorted = sorted^
        self.r = r.copy()
        self.bufs = bufs^
        self.uscr = uscr^
        self.anc = anc^
        self.rs = rs^
        self.params = params^
        self.tab = tab^

    def units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        var tab = i64p(Int(self.tab.unsafe_ptr()))
        var tasks = tasks_for(count, count * self.r.dx * 8)
        var chunk = host_predict_chunk(count, tasks)

        def step(task: Int) {imm tab, imm op, imm t, imm cur, imm count, imm chunk}:
            # the host table holds host addresses: the slab pointers are not read here (seqmc/pf.mojo `PfTab`)
            var ht = pf_tab(tab, f32p(0), i32p(0))
            for u in range(task * chunk, min((task + 1) * chunk, count)):  # this task's units
                pf_unit(op, u, t, cur, ht)

        host_parallelize(step, tasks)

    def qmc_units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        var tab = i64p(Int(self.tab.unsafe_ptr()))
        var tasks = tasks_for(count, count * (self.r.dx + 1) * 40)  # a point's coordinate: 32 words of its table
        var chunk = host_predict_chunk(count, tasks)
        var sobol = self.sobol.at()

        def step(task: Int) {imm tab, imm op, imm t, imm cur, imm count, imm chunk, imm sobol}:
            var ht = pf_tab(tab, f32p(0), i32p(0))
            for u in range(task * chunk, min((task + 1) * chunk, count)):  # this task's units
                pf_qmc_unit(op, u, t, cur, ht, sobol)

        host_parallelize(step, tasks)
        _ = self.sobol.size()  # its words are read through `sobol` above

    def tree(mut self, width: Int, op: Int) raises:
        var s = f32p(Int(self.tab[PT_SLAB]))
        var nb = self.r.b
        var n = self.r.n
        var step = 1
        while step < n:  # driver-loop: over the tree's levels (log2 N)
            var count = nb * level_pairs(n, step) * width
            var tasks = tasks_for(count, count)
            var chunk = host_predict_chunk(count, tasks)
            var st = step

            def level(task: Int) {imm s, imm nb, imm n, imm width, imm st, imm op, imm count, imm chunk}:
                for u in range(task * chunk, min((task + 1) * chunk, count)):  # this task's units
                    level_body(u, s, nb, n, width, st, op)

            host_parallelize(level, tasks)
            step *= 2


def pf_host(r: PfRequest) raises:
    """RUN of a filtering request on the host cores."""
    var col = PfHost(r)
    pf_drive(col, r)
