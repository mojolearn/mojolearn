# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Baum-Welch's K-sized steps as per-state bodies (lane cov-nf-a, 2026-12-01, the GPU-gap round): the parameter
tables, the initial parameters, the M-step and the iteration's control, ONE body each (AGENTS.md "One body per
operation"). seqmc/hmm_device.mojo runs them one device thread per state (the control: one thread), seqmc/hmm_run.mojo
loops the same bodies over the states on the host column, so the two columns write the same words.

WHY (Andrew, 2026-12-01: every method gets a GPU path; a host step between GPU steps moves into a kernel). Before,
each EM iteration downloaded the stats_width count words, ran the M-step and the table logs on the host and uploaded
the tables again. Now the parameters, the tables, the counts and the control words stay on the device for the whole
fit: the driver only launches, and reads one control word every HMM_STOP_CHECK iterations (to stop launching after
convergence) and the fitted parameters once at the end.

THE SLABS (float32, one per call):
  parameters  pi (K) | A (K x K) | emission table or means (K x M or K x D) | variances (K x D)   `prm_*` offsets
  tables      log pi (K) | log A (K x K) | log table or inverse variances (K x M or K x D) | Gaussian constants (K)
  control     int32 words HMM_C_*: stop (0 running, 1 done, 2 refused), iterations, converged, the refused state
              and feature; float32 word 0: the previous iteration's total log-likelihood
  status      int32, one word per state: 0, or 1 + the first feature whose variance is not positive (the tables body)

PINNED (unchanged from the host M-step of lane nf-particle-hmm): each state's words in ascending order, every sum the
family's tree; a state of zero posterior mass keeps its mean and variance; the convergence test is the float32 gain,
strict `<`, after the M-step of the same iteration; the refusal names the lowest state, then its lowest feature.

Typed Mojo only; no Python, no allocation, no launch.
"""
from seqmc.arith import F32P, I32P, ml, ad, sb, dv, lg, mx, tree_sum, LOG_2PI
from seqmc.streams import seq_uniform, seq_stream, SEQ_EMISSION, SEQ_INIT, SEQ_MOVE, SEQ_PURPOSES
from randstreams.stream import rs_stream, rs_gamma_consts, rs_dirichlet_row
from seqmc.hmm import EMIT_CATEGORICAL, col_start, col_trans, col_post, col_emit

#: the `params` / `init_params` letters as bits: s, t, then e (categorical) or m and c (Gaussian)
comptime HMM_P_START = 1
comptime HMM_P_TRANS = 2
comptime HMM_P_EMIT = 4    # e (categorical), m (Gaussian means)
comptime HMM_P_COVARS = 8  # c (Gaussian)

#: the control words (int32)
comptime HMM_C_STOP = 0
comptime HMM_C_ITER = 1
comptime HMM_C_CONV = 2
comptime HMM_C_BAD_STATE = 3
comptime HMM_C_BAD_FEATURE = 4
comptime HMM_C_WORDS = 5

#: the stop words
comptime HMM_RUNNING = 0
comptime HMM_DONE = 1
comptime HMM_REFUSED = 2

#: the device driver reads the stop word once per this many iterations (a launch-count decision only: the iterations
#: after convergence are skipped by every kernel, so this moves no bit)
comptime HMM_STOP_CHECK = 16


# ================================================================ the slab layouts


@always_inline
def prm_pi(k: Int, dm: Int) -> Int:
    return 0


@always_inline
def prm_a(k: Int, dm: Int) -> Int:
    return k


@always_inline
def prm_emit(k: Int, dm: Int) -> Int:
    return k + k * k


@always_inline
def prm_var(k: Int, dm: Int) -> Int:
    return k + k * k + k * dm


@always_inline
def prm_words(k: Int, dm: Int) -> Int:
    return k + k * k + 2 * k * dm


@always_inline
def tab_logpi(k: Int, dm: Int) -> Int:
    return 0


@always_inline
def tab_loga(k: Int, dm: Int) -> Int:
    return k


@always_inline
def tab_elog(k: Int, dm: Int) -> Int:
    return k + k * k


@always_inline
def tab_econst(k: Int, dm: Int) -> Int:
    return k + k * k + k * dm


@always_inline
def tab_words(k: Int, dm: Int) -> Int:
    return k + k * k + k * dm + k


@always_inline
def state_scratch(k: Int, dm: Int) -> Int:
    """Scratch words of one state's unit: a K- or M-sized row, or the D x D covariance copy of the spherical start;
    at least 3 (the Dirichlet start's alpha and gamma consts, `_dirichlet_draw`; lane w530-t18)."""
    return max(max(max(k, dm), dm * dm) + 1, 3)


# ================================================================ rows


@always_inline
def _normalize(v: F32P, n: Int, scratch: F32P):
    """v / sum(v) (the tree sum); a row that sums to 0 stays 0 (hmmlearn's `normalize`)."""
    for i in range(n):  # small-loop(a K- or M-sized row)
        scratch[unsafe_offset=i] = v[unsafe_offset=i]
    var total = tree_sum(scratch, n)
    if not (total > Float32(0.0)):
        return
    for i in range(n):  # small-loop(a K- or M-sized row)
        v[unsafe_offset=i] = dv(v[unsafe_offset=i], total)


#: Lane design-choices (decision 6): the streams of hmmlearn's random start (BaseHMM._init's two Dirichlet draws).
#: An HMM fit uses unit 0's SEQ_EMISSION stream for the categorical emission start; these are unit 1's (no HMM has a
#: second unit), so no existing draw moves
comptime HMM_STREAM_START = UInt64(1 * SEQ_PURPOSES + SEQ_INIT)
comptime HMM_STREAM_TRANS = UInt64(1 * SEQ_PURPOSES + SEQ_MOVE)


@always_inline
def _dirichlet_draw(v: F32P, n: Int, alpha: Float32, seed: UInt64, stream: UInt64, first: UInt64, scratch: F32P):
    """A Dirichlet(alpha, ..., alpha) row of `n` cells, row `first / n` of `stream`: randstreams' Dirichlet sampler
    (randstreams/stream.mojo `rs_dirichlet_row`, the ONE body RandomStream.dirichlet runs; lane w530-t18, task T18:
    the private gamma-and-divide copy that stood here is folded onto it, recoverable at lane/w506), not NumPy's
    MT19937 sequence: a sequential Mersenne stream cannot give the same bits on every vendor and thread. Cell i is
    gamma draw first + i, as before; the row is formed from the draws' logs, so alpha 1/K with K large no longer
    underflows to the uniform row the copy fell back to. scratch[0 .. 3) holds alpha and its gamma consts (the body's
    stride 0; state_scratch counts them). Bits change on every column together."""
    scratch[unsafe_offset=0] = alpha
    var dc = rs_gamma_consts(alpha)
    scratch[unsafe_offset=1] = dc[0]
    scratch[unsafe_offset=2] = dc[1]
    rs_dirichlet_row(rs_stream(seed, stream), first // UInt64(n), n, scratch, scratch.unsafe_offset(1), 0, v)
    return


@always_inline
def _dirichlet_row(v: F32P, counts: F32P, n: Int, prior: Float32, scratch: F32P):
    """hmmlearn's MAP update of a probability row: max(prior - 1 + counts, 0), normalized."""
    var shift = sb(prior, Float32(1.0))
    for i in range(n):  # small-loop(a K- or M-sized row)
        v[unsafe_offset=i] = mx(ad(shift, counts[unsafe_offset=i]), Float32(0.0))
    _normalize(v, n, scratch)


# ================================================================ the bodies


@always_inline
def hmm_div_body(i: Int, src: F32P, dst: F32P, den: Float32):
    """dst[i] = src[i] / den: the means (den = N) and np.cov's ddof-1 entries (den = max(N - 1, 1)) of the start."""
    dst[unsafe_offset=i] = dv(src[unsafe_offset=i], den)


@always_inline
def hmm_tables_body(j: Int, kind: Int, k: Int, dm: Int, prm: F32P, tab: F32P, status: I32P, scr: F32P):
    """State j's table words from the parameters: log pi_j, log A row j, the log emission row (categorical) or the
    inverse variances and the Gaussian constant -(1/2) (D log 2 pi + sum_d log v_jd) (the tree over d, on `scr`).
    status[j] = 1 + the first feature whose variance is not positive (hmmlearn's refusal), else 0."""
    var pi = prm.unsafe_offset(prm_pi(k, dm))
    var a = prm.unsafe_offset(prm_a(k, dm))
    var emit = prm.unsafe_offset(prm_emit(k, dm))
    var vr = prm.unsafe_offset(prm_var(k, dm))
    var logpi = tab.unsafe_offset(tab_logpi(k, dm))
    var loga = tab.unsafe_offset(tab_loga(k, dm))
    var elog = tab.unsafe_offset(tab_elog(k, dm))
    var econst = tab.unsafe_offset(tab_econst(k, dm))
    logpi[unsafe_offset=j] = lg(pi[unsafe_offset=j])
    for i in range(k):  # small-loop(successor states)
        loga[unsafe_offset=j * k + i] = lg(a[unsafe_offset=j * k + i])
    if kind == EMIT_CATEGORICAL:
        for m in range(dm):  # small-loop(symbols)
            elog[unsafe_offset=j * dm + m] = lg(emit[unsafe_offset=j * dm + m])
        econst[unsafe_offset=j] = Float32(0.0)
        status[unsafe_offset=j] = Int32(0)
        return
    var bad = 0
    for d in range(dm):  # small-loop(features)
        var v = vr[unsafe_offset=j * dm + d]
        if not (v > Float32(0.0)) and bad == 0:
            bad = d + 1
        elog[unsafe_offset=j * dm + d] = dv(Float32(1.0), v)
        scr[unsafe_offset=d] = lg(v)
    var logdet = tree_sum(scr, dm)
    econst[unsafe_offset=j] = ml(Float32(-0.5), ad(ml(Float32(dm), LOG_2PI), logdet))
    status[unsafe_offset=j] = Int32(bad)


#: Lane design-choices (decision 6): hmmlearn's GaussianHMM `_init` means, `cluster.KMeans(n_clusters=n_components,
#: random_state=random_state, n_init=10).fit(X).cluster_centers_` with scikit-learn's KMeans defaults otherwise
#: (init "k-means++", the greedy seeding; max_iter 300; tol 1e-4; Lloyd). Run by Mojolearn's own k-means
#: (cluster/estimator.mojo `kmeans_fit` on a GPU column, cluster/host/kmeans_oracle.mojo `host_kmeans_fit` on the CPU
#: column, the same words on every column), its classic greedy k-means++ seeding (oversampling 0.0, as the GMM's
#: kmeans init: DEVIATION 3133). The draws: the same RULE as scikit-learn, Mojolearn's counter-based stream keyed by
#: random_state, not NumPy's MT19937 sequence (a sequential Mersenne stream cannot give the same bits on every vendor
#: and every thread count), so the centres are hmmlearn's at the same converged partition, not its seed's draws.
comptime HMM_KMEANS_N_INIT = 10
comptime HMM_KMEANS_MAX_ITER = 300
comptime HMM_KMEANS_TOL = Float64(1.0e-4)
comptime HMM_KMEANS_OVERSAMPLING = Float64(0.0)


@always_inline
def hmm_init_body(j: Int, kind: Int, k: Int, dm: Int, n: Int, iflags: Int, seed: UInt64, spherical: Bool,
                  min_covar: Float32, centers: F32P, cov: F32P, prm: F32P, scr: F32P):
    """hmmlearn's `_init` for state j, for the letters `iflags` names. s and t: uniform. Categorical e: a uniform draw
    per cell from the counter-based stream (seed `random_state`, stream SEQ_EMISSION, index state M + symbol), the row
    normalized: hmmlearn's meaning, not NumPy's draw. Gaussian m: k-means centre j (`centers`, K x D: hmmlearn's
    `kmeans.cluster_centers_`, computed once per fit before this body: HMM_KMEANS_*; lane design-choices, decision 6:
    was the observation at row floor((2 j + 1) N / 2K)); c: the variance of each feature over every row plus min_covar
    (`cov`: np.cov, ddof 1), and for 'spherical' the mean of every word of cov + min_covar I (hmmlearn's
    `distribute_covar_matrix_to_match_covariance_type`; every state computes the same tree on its own copy)."""
    var pi = prm.unsafe_offset(prm_pi(k, dm))
    var a = prm.unsafe_offset(prm_a(k, dm))
    var emit = prm.unsafe_offset(prm_emit(k, dm))
    var vr = prm.unsafe_offset(prm_var(k, dm))
    var u = dv(Float32(1.0), Float32(k))
    # lane design-choices (decision 6): hmmlearn's BaseHMM._init draws startprob_ ~ Dirichlet(1/K, ..., 1/K) and each
    # transmat_ row ~ Dirichlet(1/K, ...) from random_state (was: uniform 1/K). Same rule, Mojolearn's stream
    # (`_dirichlet_draw`): state 0 draws the start row, state j its transition row
    if (iflags & HMM_P_START) != 0 and j == 0:
        _dirichlet_draw(pi, k, u, seed, HMM_STREAM_START, 0, scr)
    if (iflags & HMM_P_TRANS) != 0:
        _dirichlet_draw(a.unsafe_offset(j * k), k, u, seed, HMM_STREAM_TRANS, UInt64(j * k), scr)
    if kind == EMIT_CATEGORICAL:
        if (iflags & HMM_P_EMIT) != 0:
            for m in range(dm):  # small-loop(symbols)
                emit[unsafe_offset=j * dm + m] = seq_uniform(seed, seq_stream(0, SEQ_EMISSION), UInt64(j * dm + m))
            _normalize(emit.unsafe_offset(j * dm), dm, scr)
        return
    if (iflags & HMM_P_EMIT) != 0:
        for d in range(dm):  # small-loop(features)
            emit[unsafe_offset=j * dm + d] = centers[unsafe_offset=j * dm + d]
    if (iflags & HMM_P_COVARS) != 0:
        if spherical:
            for i in range(dm * dm):  # small-loop(D x D words, this state's copy the tree overwrites)
                scr[unsafe_offset=i] = cov[unsafe_offset=i]
            var total = ad(tree_sum(scr, dm * dm), ml(Float32(dm), min_covar))
            var v = dv(total, Float32(dm * dm))
            for d in range(dm):  # small-loop(features)
                vr[unsafe_offset=j * dm + d] = v
        else:
            for d in range(dm):  # small-loop(features)
                vr[unsafe_offset=j * dm + d] = ad(cov[unsafe_offset=d], min_covar)


@always_inline
def hmm_mstep_body(j: Int, kind: Int, k: Int, dm: Int, pflags: Int, spherical: Bool, start_prior: Float32,
                   trans_prior: Float32, emit_prior: Float32, means_prior: Float32, means_weight: Float32,
                   covars_prior: Float32, covars_weight: Float32, c: F32P, prm: F32P, scr: F32P):
    """hmmlearn's `_do_mstep` for state j and the parameters `pflags` names, from the summed counts `c` (row 0 of the
    counts' tree): transition row j, the emission row or the Gaussian mean and variance of state j; state 0 also
    updates the start distribution (one row). PINNED: a Gaussian state whose posterior mass is exactly 0 keeps its
    mean and variance (hmmlearn divides 0 by 0)."""
    var pi = prm.unsafe_offset(prm_pi(k, dm))
    var a = prm.unsafe_offset(prm_a(k, dm))
    var emit = prm.unsafe_offset(prm_emit(k, dm))
    var vr = prm.unsafe_offset(prm_var(k, dm))
    if j == 0 and (pflags & HMM_P_START) != 0:
        _dirichlet_row(pi, c.unsafe_offset(col_start()), k, start_prior, scr)
    if (pflags & HMM_P_TRANS) != 0:
        _dirichlet_row(a.unsafe_offset(j * k), c.unsafe_offset(col_trans(k)).unsafe_offset(j * k), k, trans_prior, scr)
    var ce = col_emit(k)
    var cp = col_post(k)
    if kind == EMIT_CATEGORICAL:
        if (pflags & HMM_P_EMIT) != 0:
            _dirichlet_row(emit.unsafe_offset(j * dm), c.unsafe_offset(ce).unsafe_offset(j * dm), dm, emit_prior, scr)
        return
    var mp = means_prior
    var mw = means_weight
    var post = c[unsafe_offset=cp + j]
    if not (post > Float32(0.0)) and not (mw > Float32(0.0)):
        return
    var den = ad(mw, post)
    if (pflags & HMM_P_EMIT) != 0:
        for d in range(dm):  # small-loop(features)
            emit[unsafe_offset=j * dm + d] = dv(ad(ml(mw, mp), c[unsafe_offset=ce + j * dm + d]), den)
    if (pflags & HMM_P_COVARS) != 0:
        var cd = ad(mx(sb(covars_weight, Float32(1.0)), Float32(0.0)), post)
        cd = mx(cd, Float32(1.0e-5))
        for d in range(dm):  # small-loop(features)
            var m = emit[unsafe_offset=j * dm + d]
            var md = sb(m, mp)
            var obs = c[unsafe_offset=ce + j * dm + d]
            var obs2 = c[unsafe_offset=ce + k * dm + j * dm + d]
            var cn = ad(sb(ad(ml(mw, ml(md, md)), obs2), ml(ml(Float32(2.0), m), obs)), ml(ml(m, m), post))
            vr[unsafe_offset=j * dm + d] = dv(ad(covars_prior, cn), cd)
        if spherical:
            for d in range(dm):  # small-loop(features)
                scr[unsafe_offset=d] = vr[unsafe_offset=j * dm + d]
            var mean = dv(tree_sum(scr, dm), Float32(dm))
            for d in range(dm):  # small-loop(features)
                vr[unsafe_offset=j * dm + d] = mean


@always_inline
def hmm_guard_body(k: Int, status: I32P, ci: I32P):
    """The tables' refusal (one unit): the lowest state with a status word, and its feature, stop the fit or the call
    as REFUSED (the door raises `hmm_refusal`)."""
    for j in range(k):  # small-loop(states, ascending: the lowest refused state is named)
        if status[unsafe_offset=j] != Int32(0):
            ci[unsafe_offset=HMM_C_STOP] = Int32(HMM_REFUSED)
            ci[unsafe_offset=HMM_C_BAD_STATE] = Int32(j)
            ci[unsafe_offset=HMM_C_BAD_FEATURE] = status[unsafe_offset=j] - Int32(1)
            return


@always_inline
def hmm_control_body(it: Int, n_iter: Int, tol: Float32, k: Int, total: F32P, status: I32P, hist: F32P, ci: I32P,
                     cf: F32P):
    """The end of iteration `it` (one unit): a refused table (the lowest state with a status word, its feature) stops
    the fit as REFUSED; else the total log-likelihood is recorded and the fit stops after n_iter iterations or when
    the float32 gain over the previous iteration is below tol (strict; hmmlearn's ConvergenceMonitor, whose
    `converged` is also True at the iteration limit). Nothing is written once the fit has stopped."""
    if ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    hmm_guard_body(k, status, ci)
    if ci[unsafe_offset=HMM_C_STOP] != Int32(HMM_RUNNING):
        return
    var cur = total[unsafe_offset=0]
    hist[unsafe_offset=it] = cur
    ci[unsafe_offset=HMM_C_ITER] = Int32(it + 1)
    if it + 1 == n_iter or (it > 0 and sb(cur, cf[unsafe_offset=0]) < tol):
        ci[unsafe_offset=HMM_C_CONV] = Int32(1)
        ci[unsafe_offset=HMM_C_STOP] = Int32(HMM_DONE)
        return
    cf[unsafe_offset=0] = cur


@always_inline
def hmm_refusal(ci: I32P) -> String:
    """The refusal text of a REFUSED fit or call (hmmlearn's check of the variances)."""
    return ("ValueError: covars must be positive (state " + String(Int(ci[unsafe_offset=HMM_C_BAD_STATE])) + ", feature "
            + String(Int(ci[unsafe_offset=HMM_C_BAD_FEATURE])) + ")")
