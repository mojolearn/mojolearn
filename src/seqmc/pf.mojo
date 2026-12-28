# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Particle filters: the bodies every column runs (lane nf-particle-hmm, 2026-12-01).

THE MODELS (built in; seqmc/pf_run.mojo `pf_prepare` makes the parameter block, PF_WORDS float32 words, once per
call). The state is dx <= SEQ_PF_DIM numbers, the observation dy <= SEQ_PF_DIM.
  transition   x_t = c + F x_{t-1} + L_X z,  z standard normal (L_X the lower Cholesky factor of cov_X; a
               positive semi-definite cov_X is allowed: a zero pivot gives a zero column)
  initial      x_0 = mu_0 + L_0 z
  observation  OBS_LINEAR    y = G x + L_Y v (log-density through L_Y's forward substitution)
               OBS_SV        y ~ N(0, exp(x_0)) (stochastic volatility)
               OBS_BEARING   y = atan2(x_1 - s_y, x_0 - s_x) + sigma_Y v, the residual wrapped into (-pi, pi]
               OBS_USER      log p(y | x) is the user's observation program (inputs x, y; one output)
  user transition  (PT_UT set) x_t = the user's transition program (inputs x_{t-1} and z, the same standard
               normal draws as the built-in move; dx outputs); the auxiliary look-ahead point is it at z = 0
               (lane nf-leftovers, 2026-12-02: UserStateSpace; usermodel/eval.mojo, the one body, one particle per
               thread or task, its 2 S scratch words at PT_USCR + u PT_UW)
LinearGauss, MVLinearGauss, StochVol and BearingsOnly (python/mojolearn/_seqmc_pf.py) are parameter sets of these.

THE FILTER (B independent filters of N particles; seqmc/pf_run.mojo `pf_drive` orders the steps, the same on both
columns). The log-weights lw are kept normalized (log-sum-exp 0). At step t:
  a_j    = lw_j + log eta_j, with log eta_j = log p(y_t | c + F x_j) for the auxiliary filter and 0 for the
           bootstrap filter (and 0 at t = 0)
  decide the effective sample size of a, ESS = (sum e)^2 / sum e^2 with e = exp(a - max a), against ESSrmin N
  ancestors when resampling: the inclusive prefix sums of e (seqmc/reduce.mojo's blocked scan) and, for particle j,
           the smallest index i with cdf_i > u_j cdf_{N-1}; u_j = (j + U) / N (systematic: one U per filter and
           step; stratified: one U_j per particle); else the particle's own index
  move   x'_j = transition(x_{A_j}) (no move at t = 0, the particles of the initial draw)
  weight lw'_j = base_j + log p(y_t | x'_j) - log eta_{A_j}; base_j = L_a - log N after resampling (L_a = max a +
           log sum e), else a_j
  record the increment log sum exp(lw') (the log-likelihood estimate's step; lw' renormalized by it), the
           weighted mean and variance of the state (two passes)
Every sum over particles is the row tree of seqmc/reduce.mojo over B groups of N rows (the family's pairwise order).

PINNED DECISIONS (the family's hazard rows; docs/families/seqmc.md):
  resample index  the smallest i with cdf_i > target (strict `>`, a binary search over the blocked-scan prefix sums,
                  the same words on every device), clamped to N - 1; the target is u_j times the scan's LAST word
                  (not the tree sum), so every target lies inside the scan
  resample or not ESS < ESSrmin N, strict, on float32 words; never at t = 0
  bearing wrap    seqmc/arith.mojo `wrap_angle`: d > pi subtracts 2 pi, d <= -pi adds 2 pi
  draws           seqmc/streams.mojo: initial (filter, SEQ_INIT, j dx + d), move (filter, SEQ_MOVE, (t N + j) dx + d),
                  resampling (filter, SEQ_RESAMPLE, t) systematic or t N + j stratified

ONE DISPATCHER, ONE TABLE. `pf_unit(op, u, t, cur, tab)` runs unit u of step `op`; `tab` (`PfTab`) is the Int64
table of sizes, options and buffer places (PT_* below), so the host's split and the device's one kernel call the same
bodies. A buffer's place is its host address on the host column; on the device it is the buffer's WORD OFFSET in the
column's one float32 slab or one int32 slab, whose pointers are kernel arguments (`PfTab.fb`, `PfTab.ib`). A device
pointer is never rebuilt from an Int: in a kernel that is an inttoptr into the generic address space, which Metal's
AIR does not have, and on the Apple GPU every table read hit the wrong memory (lane tfix3-a, 2026-12-06; the
weights came out flat, log N, and the GPU and CPU columns disagreed; x_linear/team.mojo `Team` has the same rule).

Typed Mojo only; no Python, no allocation, no launch.
"""
from std.memory import bitcast
from std.sys.info import is_gpu
from seqmc.arith import (
    F32P, I32P, I64P, f32p, i32p, ml, ad, sb, dv, ex, lg, sq, at2, wrap_angle, tree_sum, mx, LOG_2PI,
)
from seqmc.streams import seq_uniform, seq_normal, seq_stream, SEQ_INIT, SEQ_MOVE, SEQ_RESAMPLE
from seqmc.reduce import scan_chunk_body, scan_offsets_body, scan_apply_body, chunk_count
from usermodel.eval import um_outputs, um_value

#: the largest state and observation dimension
comptime SEQ_PF_DIM = 4
#: scratch words per particle
comptime PF_SCRATCH = 16

comptime OBS_LINEAR = 0
comptime OBS_SV = 1
comptime OBS_BEARING = 2
comptime OBS_USER = 3

comptime RESAMPLE_SYSTEMATIC = 0
comptime RESAMPLE_STRATIFIED = 1
#: ParticleFilter(qmc=True): every step resamples by its quasi-Monte Carlo points (seqmc/pf_qmc.mojo)
comptime RESAMPLE_QMC = 2

#: the parameter block (row stride SEQ_PF_DIM for every matrix)
comptime PF_C = 0
comptime PF_F = 4
comptime PF_LX = 20
comptime PF_MU0 = 36
comptime PF_L0 = 40
comptime PF_G = 56
comptime PF_LY = 72
comptime PF_OCONST = 88
comptime PF_SX = 89
comptime PF_SY = 90
comptime PF_WORDS = 92

#: the table's words: sizes and options, then addresses
comptime PT_B = 0
comptime PT_N = 1
comptime PT_T = 2
comptime PT_DX = 3
comptime PT_DY = 4
comptime PT_OBS = 5
comptime PT_AUX = 6
comptime PT_SCHEME = 7
comptime PT_SEED = 8
comptime PT_ESSMIN = 9     # the float32 bits of ESSrmin
comptime PT_UT = 10        # the user transition plan's place (read only when PT_HAS_UT)
comptime PT_UO = 11        # the user observation plan's place (OBS_USER)
comptime PT_USCR = 12      # the user programs' scratch (PT_UW words per particle)
comptime PT_UW = 13
comptime PT_HAS_UT = 14    # 1: a user transition program (PT_UT), 0: the built-in transition
comptime PT_HAS_UO = 15    # 1: a user observation program (PT_UO)
comptime PT_X0 = 16
comptime PT_X1 = 17
comptime PT_LW = 18
comptime PT_A = 19
comptime PT_LETA = 20
comptime PT_E = 21
comptime PT_CDF = 22
comptime PT_TOT = 23
comptime PT_ANC = 24
comptime PT_SLAB = 25
comptime PT_MX = 26
comptime PT_LA = 27
comptime PT_RS = 28
comptime PT_LOGLT = 29
comptime PT_INC = 30
comptime PT_SP = 31
comptime PT_MEAN = 32
comptime PT_Y = 33
comptime PT_MP = 34
comptime PT_SCR = 35
comptime PT_OUT_LOGLTS = 36
comptime PT_OUT_ESS = 37
comptime PT_OUT_RS = 38
comptime PT_OUT_MEANS = 39
comptime PT_OUT_VARS = 40
comptime PT_OUT_X = 41
comptime PT_OUT_LW = 42
#: task T17 (2026-12-22): store_history=True's output, the ancestors of every step (int32 B x T x N), written by
#: PF_OP_KEEP_ANC, which the driver launches only for a request that keeps them (word 43 was the table's spare word)
comptime PT_OUT_ANC = 43
#: the quasi-Monte Carlo steps' two buffers of sorted entries (seqmc/pf_qmc.mojo), of the int32 slab; one word for any
#: other filter
comptime PT_QSORT = 44
comptime PT_WORDS = 45

#: the unit steps of `pf_unit`
comptime PF_OP_INIT = 0         # B N
comptime PF_OP_AUX = 1          # B N
comptime PF_OP_TAKE = 2         # B
comptime PF_OP_WEIGHTS = 3      # B N
comptime PF_OP_DECIDE = 4       # B
comptime PF_OP_SCAN_CHUNK = 5   # B chunks
comptime PF_OP_SCAN_OFFSETS = 6 # B
comptime PF_OP_SCAN_APPLY = 7   # B N
comptime PF_OP_RESAMPLE = 8     # B N
comptime PF_OP_PROPAGATE = 9    # B N
comptime PF_OP_EXPW = 10        # B N
comptime PF_OP_INC = 11         # B
comptime PF_OP_NORM = 12        # B N
comptime PF_OP_MEAN = 13        # B
comptime PF_OP_VAR = 14         # B N
comptime PF_OP_VARTAKE = 15     # B
comptime PF_OP_FINAL = 16       # B N
comptime PF_OP_KEEP_ANC = 17    # B N (task T17: store_history's ancestors; launched only when kept)


@fieldwise_init
struct PfTab(ImplicitlyCopyable, Movable):
    """The table of one request and, on the device, the two slabs its buffer places are offsets into (the module
    docstring). Fields hold MutUntrackedOrigin pointers (a struct field cannot expose AnyOrigin, AGENTS.md part 6);
    on the host column `fb` and `ib` are never read."""
    var t: MutPointer[Int64, MutUntrackedOrigin]
    var fb: MutPointer[Float32, MutUntrackedOrigin]
    var ib: MutPointer[Int32, MutUntrackedOrigin]

    @always_inline
    def __getitem__(self, slot: Int) -> Int64:
        return self.t[unsafe_offset=slot]


@always_inline
def pf_tab(tab: I64P, fb: F32P, ib: I32P) -> PfTab:
    """The table of a launch: the table words and the two slabs (kernel arguments on the device; on the host any
    pointers, unread)."""
    return PfTab(tab.unsafe_origin_cast[MutUntrackedOrigin](), fb.unsafe_origin_cast[MutUntrackedOrigin](),
                 ib.unsafe_origin_cast[MutUntrackedOrigin]())


@always_inline
def _fp(tab: PfTab, slot: Int) -> F32P:
    """Buffer `slot`: the slab pointer plus its word offset on a GPU (no pointer rebuilt from an Int in a kernel),
    its host address on the host."""
    comptime if is_gpu():
        return (tab.fb.unsafe_offset(Int(tab.t[unsafe_offset=slot]))).unsafe_origin_cast[MutAnyOrigin]()
    else:
        return f32p(Int(tab.t[unsafe_offset=slot]))


@always_inline
def _ip(tab: PfTab, slot: Int) -> I32P:
    comptime if is_gpu():
        return (tab.ib.unsafe_offset(Int(tab.t[unsafe_offset=slot]))).unsafe_origin_cast[MutAnyOrigin]()
    else:
        return i32p(Int(tab.t[unsafe_offset=slot]))


@always_inline
def _ti(tab: PfTab, slot: Int) -> Int:
    return Int(tab[slot])


# ================================================================ the model bodies


@always_inline
def lin_body(dst: F32P, base: F32P, mat: F32P, v: F32P, n: Int, scr: F32P):
    """dst_d = base_d + tree_k(mat[d, k] v_k) for d < n (row stride SEQ_PF_DIM; base may be null-free zeros)."""
    for d in range(n):  # small-loop(state dimensions)
        for k in range(n):  # small-loop(state dimensions)
            scr[unsafe_offset=k] = ml(mat[unsafe_offset=d * SEQ_PF_DIM + k], v[unsafe_offset=k])
        dst[unsafe_offset=d] = ad(base[unsafe_offset=d], tree_sum(scr, n))


@always_inline
def move_body[GIVEN: Bool = False](xin: F32P, xout: F32P, mp: F32P, dx: Int, seed: UInt64, stream: UInt64,
                                   first: UInt64, scr: F32P):
    """x' = c + F x + L_X z: z_d is draw first + d of the stream (`GIVEN`: the scratch word 8 + d as it is); F x and
    L_X z are trees over the state."""
    var z = scr.unsafe_offset(8)
    var fx = scr.unsafe_offset(12)
    comptime if not GIVEN:
        for d in range(dx):  # small-loop(state dimensions)
            z[unsafe_offset=d] = seq_normal(seed, stream, first + UInt64(d))
    lin_body(fx, mp.unsafe_offset(PF_C), mp.unsafe_offset(PF_F), xin, dx, scr)
    for d in range(dx):  # small-loop(state dimensions)
        for k in range(dx):  # small-loop(state dimensions)
            scr[unsafe_offset=k] = ml(mp[unsafe_offset=PF_LX + d * SEQ_PF_DIM + k], z[unsafe_offset=k])
        xout[unsafe_offset=d] = ad(fx[unsafe_offset=d], tree_sum(scr, dx))


@always_inline
def mean_body(xin: F32P, dst: F32P, mp: F32P, dx: Int, scr: F32P):
    """The transition's mean c + F x (the auxiliary filter's look-ahead point)."""
    lin_body(dst, mp.unsafe_offset(PF_C), mp.unsafe_offset(PF_F), xin, dx, scr)


@always_inline
def obs_logp_body(x: F32P, y: F32P, mp: F32P, obs: Int, dx: Int, dy: Int, scr: F32P) -> Float32:
    """log p(y | x) of the observation model (module docstring); scratch words 0..7."""
    if obs == OBS_SV:
        var h = x[unsafe_offset=0]
        var q = ml(ml(y[unsafe_offset=0], y[unsafe_offset=0]), ex(sb(Float32(0.0), h)))
        return ml(Float32(-0.5), ad(ad(LOG_2PI, h), q))
    if obs == OBS_BEARING:
        var pred = at2(sb(x[unsafe_offset=1], mp[unsafe_offset=PF_SY]), sb(x[unsafe_offset=0], mp[unsafe_offset=PF_SX]))
        var v = dv(wrap_angle(sb(y[unsafe_offset=0], pred)), mp[unsafe_offset=PF_LY])
        return ad(mp[unsafe_offset=PF_OCONST], ml(Float32(-0.5), ml(v, v)))
    # OBS_LINEAR: r = y - G x, L_Y v = r by forward substitution (each row's earlier terms a tree), quad = |v|^2
    var v = scr.unsafe_offset(4)
    for i in range(dy):  # small-loop(observation dimensions)
        for k in range(dx):  # small-loop(state dimensions)
            scr[unsafe_offset=k] = ml(mp[unsafe_offset=PF_G + i * SEQ_PF_DIM + k], x[unsafe_offset=k])
        var r = sb(y[unsafe_offset=i], tree_sum(scr, dx))
        for k in range(i):  # small-loop(earlier observation dimensions)
            scr[unsafe_offset=k] = ml(mp[unsafe_offset=PF_LY + i * SEQ_PF_DIM + k], v[unsafe_offset=k])
        v[unsafe_offset=i] = dv(sb(r, tree_sum(scr, i)), mp[unsafe_offset=PF_LY + i * SEQ_PF_DIM + i])
    for i in range(dy):  # small-loop(observation dimensions)
        scr[unsafe_offset=i] = ml(v[unsafe_offset=i], v[unsafe_offset=i])
    return ad(mp[unsafe_offset=PF_OCONST], ml(Float32(-0.5), tree_sum(scr, dy)))


@always_inline
def search_body(cdf: F32P, n: Int, target: Float32) -> Int:
    """The smallest i < n with cdf[i] > target (cdf non-decreasing), else n - 1. PINNED: strict `>`."""
    var lo = 0
    var hi = n - 1
    while lo < hi:  # small-loop(binary search, log2 n steps)
        var mid = (lo + hi) // 2
        if cdf[unsafe_offset=mid] > target:
            hi = mid
        else:
            lo = mid + 1
    return lo


@always_inline
def _user_scr(tab: PfTab, u: Int) -> F32P:
    return _fp(tab, PT_USCR).unsafe_offset(u * _ti(tab, PT_UW))


@always_inline
def user_move_body[GIVEN: Bool = False](xin: F32P, xout: F32P, dx: Int, seed: UInt64, stream: UInt64, first: UInt64,
                                        draw: Bool, scr: F32P, tab: PfTab, u: Int):
    """x' = the user's transition program at (x, z): z_d is draw first + d of the stream (the built-in move's
    words), or 0 for the look-ahead point; the inputs are staged in scr[0, 2 dx). `GIVEN`: z_d is the scratch word
    8 + d (2 dx <= 8: the inputs do not reach it)."""
    comptime if GIVEN:
        for d in range(dx):  # small-loop(state dimensions)
            scr[unsafe_offset=d] = xin[unsafe_offset=d]
            scr[unsafe_offset=dx + d] = scr[unsafe_offset=8 + d]
        um_outputs(_fp(tab, PT_UT), _user_scr(tab, u), scr, xout)
        return
    for d in range(dx):  # small-loop(state dimensions)
        scr[unsafe_offset=d] = xin[unsafe_offset=d]
        scr[unsafe_offset=dx + d] = seq_normal(seed, stream, first + UInt64(d)) if draw else Float32(0.0)
    um_outputs(_fp(tab, PT_UT), _user_scr(tab, u), scr, xout)


@always_inline
def model_logp(x: F32P, y: F32P, mp: F32P, dx: Int, dy: Int, scr: F32P, tab: PfTab, u: Int) -> Float32:
    """log p(y | x): the user's observation program (OBS_USER; inputs staged in scr[0, dx + dy)) or the built-in
    `obs_logp_body`."""
    var obs = _ti(tab, PT_OBS)
    if obs == OBS_USER:
        for d in range(dx):  # small-loop(state dimensions)
            scr[unsafe_offset=d] = x[unsafe_offset=d]
        for i in range(dy):  # small-loop(observation dimensions)
            scr[unsafe_offset=dx + i] = y[unsafe_offset=i]
        return um_value(_fp(tab, PT_UO), _user_scr(tab, u), scr)
    return obs_logp_body(x, y, mp, obs, dx, dy, scr)


@always_inline
def init_body(xout: F32P, mp: F32P, dx: Int, scr: F32P):
    """An initial particle mu_0 + L_0 z, z the scratch words 8 .. 8 + dx."""
    var z = scr.unsafe_offset(8)
    for d in range(dx):  # small-loop(state dimensions)
        for k in range(dx):  # small-loop(state dimensions)
            scr[unsafe_offset=k] = ml(mp[unsafe_offset=PF_L0 + d * SEQ_PF_DIM + k], z[unsafe_offset=k])
        xout[unsafe_offset=d] = ad(mp[unsafe_offset=PF_MU0 + d], tree_sum(scr, dx))


@always_inline
def propagate_body[GIVEN: Bool = False](u: Int, t: Int, b: Int, j: Int, n: Int, dx: Int, dy: Int, seed: UInt64,
                                        log_n: Float32, mp: F32P, xc: F32P, xn: F32P, aw: F32P, leta: F32P,
                                        lw: F32P, slab: F32P, scr: F32P, y: F32P, tab: PfTab):
    """Particle u moves from its ancestor and is weighted by the observation. `GIVEN`: the move's standard normals are
    the scratch words 8 .. 8 + dx (the quasi-Monte Carlo steps, seqmc/pf_qmc.mojo), not draws of the stream."""
    var a_idx = Int(_ip(tab, PT_ANC)[unsafe_offset=u])
    var src = xc.unsafe_offset((b * n + a_idx) * dx)
    var dst = xn.unsafe_offset(u * dx)
    if t == 0:
        for d in range(dx):  # small-loop(state dimensions)
            dst[unsafe_offset=d] = src[unsafe_offset=d]
    elif tab[PT_HAS_UT] != Int64(0):
        user_move_body[GIVEN](src, dst, dx, seed, seq_stream(b, SEQ_MOVE), UInt64((t * n + j) * dx), True, scr, tab, u)
    else:
        move_body[GIVEN](src, dst, mp, dx, seed, seq_stream(b, SEQ_MOVE), UInt64((t * n + j) * dx), scr)
    var base = aw[unsafe_offset=u]
    if _ip(tab, PT_RS)[unsafe_offset=b] != Int32(0):
        base = sb(_fp(tab, PT_LA)[unsafe_offset=b], log_n)
    var lp = model_logp(dst, y, mp, dx, dy, scr, tab, u)
    var w = sb(ad(base, lp), leta[unsafe_offset=b * n + a_idx])
    lw[unsafe_offset=u] = w
    slab[unsafe_offset=u] = w


# ================================================================ the steps


@always_inline
def pf_unit(op: Int, u: Int, t: Int, cur: Int, tab: PfTab):
    """Unit u of step `op` at time t; `cur` (0 or 1) names the particle buffer holding the current particles."""
    var nb = _ti(tab, PT_B)
    var n = _ti(tab, PT_N)
    var dx = _ti(tab, PT_DX)
    var dy = _ti(tab, PT_DY)
    var seed = UInt64(tab[PT_SEED])
    var mp = _fp(tab, PT_MP)
    # the slot is chosen (a scalar), then one pointer is read: no conditional expression between two pointers
    # (lane nf-integrate-1, the Metal pointer-select defect)
    var xc = _fp(tab, PT_X1 if cur == 1 else PT_X0)
    var xn = _fp(tab, PT_X0 if cur == 1 else PT_X1)
    var lw = _fp(tab, PT_LW)
    var aw = _fp(tab, PT_A)
    var leta = _fp(tab, PT_LETA)
    var e = _fp(tab, PT_E)
    var slab = _fp(tab, PT_SLAB)
    var log_n = lg(Float32(n))
    if op == PF_OP_SCAN_CHUNK:
        if u < nb * chunk_count(n):
            scan_chunk_body(u, e, _fp(tab, PT_CDF), _fp(tab, PT_TOT), nb, n)
        return
    if op == PF_OP_SCAN_OFFSETS:
        scan_offsets_body(u, _fp(tab, PT_TOT), nb, n)
        return
    if op == PF_OP_SCAN_APPLY:
        if u < nb * n:
            scan_apply_body(u, _fp(tab, PT_CDF), _fp(tab, PT_TOT), nb, n)
        return
    if op == PF_OP_TAKE or op == PF_OP_DECIDE or op == PF_OP_INC or op == PF_OP_MEAN or op == PF_OP_VARTAKE:
        if u >= nb:
            return
        _filter_step(op, u, t, tab, n, dx, slab, log_n)
        return
    if u >= nb * n:
        return
    var b = u // n
    var j = u % n
    var scr = _fp(tab, PT_SCR).unsafe_offset(u * PF_SCRATCH)
    var y = _fp(tab, PT_Y).unsafe_offset((b * _ti(tab, PT_T) + t) * dy)
    if op == PF_OP_INIT:
        var z = scr.unsafe_offset(8)
        for d in range(dx):  # small-loop(state dimensions)
            z[unsafe_offset=d] = seq_normal(seed, seq_stream(b, SEQ_INIT), UInt64(j * dx + d))
        init_body(xc.unsafe_offset(u * dx), mp, dx, scr)
        lw[unsafe_offset=u] = sb(Float32(0.0), log_n)
        return
    if op == PF_OP_AUX:
        var le = Float32(0.0)
        if t > 0 and tab[PT_AUX] != Int64(0):
            var m = scr.unsafe_offset(12)
            if tab[PT_HAS_UT] != Int64(0):
                user_move_body(xc.unsafe_offset(u * dx), m, dx, seed, UInt64(0), UInt64(0), False, scr, tab, u)
            else:
                mean_body(xc.unsafe_offset(u * dx), m, mp, dx, scr)
            le = model_logp(m, y, mp, dx, dy, scr, tab, u)
        leta[unsafe_offset=u] = le
        var a = ad(lw[unsafe_offset=u], le)
        aw[unsafe_offset=u] = a
        slab[unsafe_offset=u] = a
        return
    if op == PF_OP_WEIGHTS:
        var w = ex(sb(aw[unsafe_offset=u], _fp(tab, PT_MX)[unsafe_offset=b]))
        e[unsafe_offset=u] = w
        slab[unsafe_offset=u * 2] = w
        slab[unsafe_offset=u * 2 + 1] = ml(w, w)
        return
    if op == PF_OP_RESAMPLE:
        var anc = _ip(tab, PT_ANC)
        if _ip(tab, PT_RS)[unsafe_offset=b] == Int32(0):
            anc[unsafe_offset=u] = Int32(j)
            return
        var cdf = _fp(tab, PT_CDF).unsafe_offset(b * n)
        var stream = seq_stream(b, SEQ_RESAMPLE)
        var uu = seq_uniform(seed, stream, UInt64(t))
        if _ti(tab, PT_SCHEME) == RESAMPLE_STRATIFIED:
            uu = seq_uniform(seed, stream, UInt64(t * n + j))
        var frac = dv(ad(Float32(j), uu), Float32(n))
        var target = ml(frac, cdf[unsafe_offset=n - 1])
        anc[unsafe_offset=u] = Int32(search_body(cdf, n, target))
        return
    if op == PF_OP_KEEP_ANC:
        # task T17 (store_history=True): this step's ancestor of particle j (the resampled index, or j itself when
        # the step did not resample), the word PROPAGATE reads, into row (b, t) of the history
        _ip(tab, PT_OUT_ANC)[unsafe_offset=(b * _ti(tab, PT_T) + t) * n + j] = _ip(tab, PT_ANC)[unsafe_offset=u]
        return
    if op == PF_OP_PROPAGATE:
        propagate_body(u, t, b, j, n, dx, dy, seed, log_n, mp, xc, xn, aw, leta, lw, slab, scr, y, tab)
        return
    if op == PF_OP_EXPW:
        var w = ex(sb(lw[unsafe_offset=u], _fp(tab, PT_MX)[unsafe_offset=b]))
        e[unsafe_offset=u] = w
        slab[unsafe_offset=u] = w
        return
    if op == PF_OP_NORM:
        lw[unsafe_offset=u] = sb(lw[unsafe_offset=u], _fp(tab, PT_INC)[unsafe_offset=b])
        var wn = dv(e[unsafe_offset=u], _fp(tab, PT_SP)[unsafe_offset=b])
        for d in range(dx):  # small-loop(state dimensions)
            slab[unsafe_offset=u * dx + d] = ml(wn, xc[unsafe_offset=u * dx + d])
        return
    if op == PF_OP_VAR:
        var wn = dv(e[unsafe_offset=u], _fp(tab, PT_SP)[unsafe_offset=b])
        var mean = _fp(tab, PT_MEAN).unsafe_offset(b * dx)
        for d in range(dx):  # small-loop(state dimensions)
            var r = sb(xc[unsafe_offset=u * dx + d], mean[unsafe_offset=d])
            slab[unsafe_offset=u * dx + d] = ml(wn, ml(r, r))
        return
    if op == PF_OP_FINAL:
        var ox = _fp(tab, PT_OUT_X)
        for d in range(dx):  # small-loop(state dimensions)
            ox[unsafe_offset=u * dx + d] = xc[unsafe_offset=u * dx + d]
        _fp(tab, PT_OUT_LW)[unsafe_offset=u] = lw[unsafe_offset=u]
        return


@always_inline
def _filter_step(op: Int, b: Int, t: Int, tab: PfTab, n: Int, dx: Int, slab: F32P, log_n: Float32):
    """The per-filter steps: each reads row 0 of its group of the slab (the row tree's result)."""
    var nt = _ti(tab, PT_T)
    if op == PF_OP_TAKE:
        _fp(tab, PT_MX)[unsafe_offset=b] = slab[unsafe_offset=b * n]
        return
    if op == PF_OP_DECIDE:
        var s1 = slab[unsafe_offset=b * n * 2]
        var s2 = slab[unsafe_offset=b * n * 2 + 1]
        var ess = dv(ml(s1, s1), s2)
        var thr = ml(bitcast[DType.float32](UInt32(Int(tab[PT_ESSMIN]))), Float32(n))
        var rs = t > 0 and ess < thr
        _ip(tab, PT_RS)[unsafe_offset=b] = Int32(1) if rs else Int32(0)
        _fp(tab, PT_LA)[unsafe_offset=b] = ad(_fp(tab, PT_MX)[unsafe_offset=b], lg(s1))
        _fp(tab, PT_OUT_ESS)[unsafe_offset=b * nt + t] = ess
        _ip(tab, PT_OUT_RS)[unsafe_offset=b * nt + t] = Int32(1) if rs else Int32(0)
        return
    if op == PF_OP_INC:
        var s = slab[unsafe_offset=b * n]
        var inc = ad(_fp(tab, PT_MX)[unsafe_offset=b], lg(s))
        _fp(tab, PT_INC)[unsafe_offset=b] = inc
        _fp(tab, PT_SP)[unsafe_offset=b] = s
        var total = ad(_fp(tab, PT_LOGLT)[unsafe_offset=b], inc)
        if t == 0:
            total = inc
        _fp(tab, PT_LOGLT)[unsafe_offset=b] = total
        _fp(tab, PT_OUT_LOGLTS)[unsafe_offset=b * nt + t] = total
        return
    if op == PF_OP_MEAN:
        var mean = _fp(tab, PT_MEAN).unsafe_offset(b * dx)
        var om = _fp(tab, PT_OUT_MEANS).unsafe_offset((b * nt + t) * dx)
        for d in range(dx):  # small-loop(state dimensions)
            mean[unsafe_offset=d] = slab[unsafe_offset=b * n * dx + d]
            om[unsafe_offset=d] = mean[unsafe_offset=d]
        return
    if op == PF_OP_VARTAKE:
        var ov = _fp(tab, PT_OUT_VARS).unsafe_offset((b * nt + t) * dx)
        for d in range(dx):  # small-loop(state dimensions)
            ov[unsafe_offset=d] = slab[unsafe_offset=b * n * dx + d]
        return
