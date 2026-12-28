# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Hidden Markov models: the bodies every column runs (lane nf-particle-hmm, 2026-12-01).

THE MODEL. K hidden states, a start distribution pi (K), a transition matrix A (K x K, row i the distribution of the
next state after i), and an emission per state: categorical (a K x M table of symbol probabilities; observations are
int32 symbols) or Gaussian with a diagonal covariance (K x D means and variances; observations are float32 rows).
A batch is S sequences laid end to end: sequence s owns rows off[s] .. off[s] + len[s] of the observations.

ONE BODY PER OPERATION. Each function below is the math of one step, `@always_inline`, taking typed values and
pointers; seqmc/hmm_run.mojo runs it per unit on the host cores, seqmc/hmm_device.mojo one unit per device thread.
The units:
  forward_body    one sequence: the scaled forward recursion (time is sequential by nature)
  backward_body   one sequence: the scaled backward recursion
  stats_body      one (sequence, chunk of SEQ_T_CHUNK times): the posteriors of its times and its share of the
                  expected counts, summed ascending over its times; the shares are then summed over every unit by
                  the row tree of seqmc/reduce.mojo
  viterbi_body    one sequence: the max-product recursion and the back-trace
  map_body        one row: the most probable state of its posterior

THE SCALED RECURSION. At time t the emission log-densities lb_k are shifted by their largest value m_t among the
states with predicted mass (b_k = exp(lb_k - m_t); b_k = 0 for a state with none: `forward_body`, REACHABLE SHIFT),
the predicted mass sum_i alpha_{t-1}(i) A_ij (pi_j at t = 0) is multiplied by b_j, and the row is
divided by its sum c_t. The sequence's log-likelihood is the compensated sum (seqmc/arith.mojo CSum), ascending in t,
of m_t + log c_t. Backward: beta_{T-1} = 1, beta_t(i) = sum_j A_ij b_j(t+1) beta_{t+1}(j) / c_{t+1}. Every sum over
states is `tree_sum` (the family's pairwise tree), every product a pinned product.

PINNED DECISIONS (the family's hazard rows; docs/families/seqmc.md):
  Viterbi argmax   the scan over predecessor states is ascending with a strict `>`: on equal scores the LOWEST state
                   index wins (numpy.argmax's rule, hmmlearn's); the final state likewise
  MAP argmax       the most probable posterior state, ties to the lowest index
  zero probability a sequence whose row of emission densities is all zero (m_t = -inf) or whose scaled mass c_t is
                   not positive is DEAD: its log-likelihood is -inf, its posteriors the canonical NaN word, its
                   counts zero (no vendor's NaN payload reaches an output)
  empty state      the M-step keeps a state's mean and variance when its posterior mass is exactly 0 (hmmlearn
                   divides 0 by 0)
  convergence      seqmc/hmm_run.mojo: stop when the float32 gain of the total log-likelihood is below tol (strict)

Typed Mojo only; no Python, no allocation, no launch.
"""
from seqmc.arith import (
    F32P, I32P, ml, ad, sb, dv, ex, lg, mx, tree_sum, tree_max, CSum, cadd, cvalue, nan32, neg_inf32, is_neg_inf,
    LOG_2PI,
)

comptime EMIT_CATEGORICAL = 0
comptime EMIT_GAUSSIAN = 1

#: times per stats unit
comptime SEQ_T_CHUNK = 64


@always_inline
def scratch_width(k: Int, d: Int) -> Int:
    """Scratch words per sequence unit: two state rows and one feature row."""
    return 2 * k + d


@always_inline
def stats_width(kind: Int, k: Int, dm: Int) -> Int:
    """Columns of a unit's expected counts: start (K), transitions (K K), posterior mass (K), then the emission's:
    categorical K M symbol masses, Gaussian K D first and K D second moments."""
    if kind == EMIT_CATEGORICAL:
        return k + k * k + k + k * dm
    return k + k * k + k + 2 * k * dm


@always_inline
def col_start() -> Int:
    return 0


@always_inline
def col_trans(k: Int) -> Int:
    return k


@always_inline
def col_post(k: Int) -> Int:
    return k + k * k


@always_inline
def col_emit(k: Int) -> Int:
    return k + k * k + k


@always_inline
def emit_log_body(k: Int, row: Int, kind: Int, dm: Int, x: F32P, sym: I32P, emit: F32P, elog: F32P, econst: F32P,
                  scr: F32P) -> Float32:
    """The emission log-density of state k at observation `row`. Categorical: elog = log of the K x M table.
    Gaussian: econst_k - (1/2) sum_d (x_d - mu_kd)^2 / v_kd, with elog = 1 / v and econst_k = -(1/2) (D log 2 pi +
    sum_d log v_kd) (seqmc/hmm_run.mojo `prepare_tables`); the sum over features is the tree, on `scr` (D words)."""
    if kind == EMIT_CATEGORICAL:
        return elog[unsafe_offset=k * dm + Int(sym[unsafe_offset=row])]
    for d in range(dm):  # small-loop(features)
        var r = sb(x[unsafe_offset=row * dm + d], emit[unsafe_offset=k * dm + d])
        scr[unsafe_offset=d] = ml(ml(r, r), elog[unsafe_offset=k * dm + d])
    var q = tree_sum(scr, dm)
    return ad(econst[unsafe_offset=k], ml(Float32(-0.5), q))


@always_inline
def forward_body(s: Int, kind: Int, k: Int, dm: Int, x: F32P, sym: I32P, off: I32P, lens: I32P, pi: F32P, a: F32P,
                 emit: F32P, elog: F32P, econst: F32P, alpha: F32P, bsc: F32P, cscale: F32P, scr: F32P,
                 loglik: F32P, dead: I32P):
    """Sequence s: alpha (scaled, rows of K), the shifted emissions b (rows of K), the scales c_t, the log-likelihood
    and the dead flag (module docstring)."""
    var o = Int(off[unsafe_offset=s])
    var n = Int(lens[unsafe_offset=s])
    var sw = scratch_width(k, dm)
    var r0 = scr.unsafe_offset(s * sw)          # K words: a state row for the trees
    var fs = scr.unsafe_offset(s * sw).unsafe_offset(2 * k)  # D words: the emission's feature row
    var acc = CSum(Float32(0.0), Float32(0.0))
    var is_dead = False
    for t in range(n):  # driver-loop: over the sequence's times (the recursion is sequential by nature)
        var row = o + t
        # the predicted mass first (alpha's row holds it until the emissions multiply it in)
        for j in range(k):  # small-loop(states)
            var pred = pi[unsafe_offset=j]
            if t > 0:
                for i in range(k):  # small-loop(predecessor states)
                    r0[unsafe_offset=i] = ml(alpha[unsafe_offset=(row - 1) * k + i], a[unsafe_offset=i * k + j])
                pred = tree_sum(r0, k)
            alpha[unsafe_offset=row * k + j] = pred
        # REACHABLE SHIFT (lane SFIX2, 2026-12-06): m_t is the largest log-density among the states with predicted
        # mass (pred_j > 0), and an unreachable state's b is 0. Before, m_t was the largest over every state: when an
        # EM fit drove a start or transition probability to exactly 0 (GaussianHMM on two separated groups: startprob
        # (1, 0)), a sequence whose first row belongs to the unreachable state shifted the reachable state's
        # density (-2500 below it) to exp(-2500) = 0 in float32, c_t was 0 and the sequence was scored -inf, where
        # hmmlearn's log-space forward (implementation='log') gives the finite log-likelihood. The likelihood, the
        # posteriors and the counts are unchanged in every other case (an unreachable state carries no forward mass;
        # beta of a predecessor with mass reads it through A_ij = 0); the bits change only where m_t moves.
        for j in range(k):  # small-loop(states)
            var lb = emit_log_body(j, row, kind, dm, x, sym, emit, elog, econst, fs)
            bsc[unsafe_offset=row * k + j] = lb
            r0[unsafe_offset=j] = lb if alpha[unsafe_offset=row * k + j] > Float32(0.0) else neg_inf32()
        var m = tree_max(r0, k)
        if is_neg_inf(m) or m != m:
            is_dead = True
            break
        for j in range(k):  # small-loop(states)
            if alpha[unsafe_offset=row * k + j] > Float32(0.0):
                bsc[unsafe_offset=row * k + j] = ex(sb(bsc[unsafe_offset=row * k + j], m))
            else:
                bsc[unsafe_offset=row * k + j] = Float32(0.0)
        for j in range(k):  # small-loop(states)
            alpha[unsafe_offset=row * k + j] = ml(alpha[unsafe_offset=row * k + j], bsc[unsafe_offset=row * k + j])
        for j in range(k):  # small-loop(states)
            r0[unsafe_offset=j] = alpha[unsafe_offset=row * k + j]
        var c = tree_sum(r0, k)
        if not (c > Float32(0.0)):
            is_dead = True
            break
        cscale[unsafe_offset=row] = c
        for j in range(k):  # small-loop(states)
            alpha[unsafe_offset=row * k + j] = dv(alpha[unsafe_offset=row * k + j], c)
        acc = cadd(acc, ad(m, lg(c)))
    loglik[unsafe_offset=s] = neg_inf32() if is_dead else cvalue(acc)
    dead[unsafe_offset=s] = Int32(1) if is_dead else Int32(0)


@always_inline
def backward_body(s: Int, k: Int, dm: Int, off: I32P, lens: I32P, a: F32P, bsc: F32P, cscale: F32P, beta: F32P,
                  scr: F32P, dead: I32P):
    """Sequence s: beta (scaled, rows of K). A dead sequence writes nothing (its posteriors are written NaN by
    `stats_body`)."""
    if dead[unsafe_offset=s] != Int32(0):
        return
    var o = Int(off[unsafe_offset=s])
    var n = Int(lens[unsafe_offset=s])
    var sw = scratch_width(k, dm)
    var r0 = scr.unsafe_offset(s * sw)
    var r1 = scr.unsafe_offset(s * sw).unsafe_offset(k)
    for j in range(k):  # small-loop(states)
        beta[unsafe_offset=(o + n - 1) * k + j] = Float32(1.0)
    var t = n - 2
    while t >= 0:  # driver-loop: over the sequence's times, descending (sequential by nature)
        var row = o + t
        var nx = row + 1
        for j in range(k):  # small-loop(states)
            r1[unsafe_offset=j] = ml(bsc[unsafe_offset=nx * k + j], beta[unsafe_offset=nx * k + j])
        var cn = cscale[unsafe_offset=nx]
        for i in range(k):  # small-loop(states)
            for j in range(k):  # small-loop(successor states)
                r0[unsafe_offset=j] = ml(a[unsafe_offset=i * k + j], r1[unsafe_offset=j])
            beta[unsafe_offset=row * k + i] = dv(tree_sum(r0, k), cn)
        t -= 1


@always_inline
def stats_body(u: Int, kind: Int, k: Int, dm: Int, x: F32P, sym: I32P, off: I32P, lens: I32P, useq: I32P,
               ut0: I32P, a: F32P, alpha: F32P, beta: F32P, bsc: F32P, cscale: F32P, post: F32P, part: F32P,
               uscr: F32P, dead: I32P, want_counts: Bool):
    """Unit u = (sequence useq[u], times ut0[u] .. + SEQ_T_CHUNK): the normalized posteriors of its times into `post`
    and, when `want_counts`, its share of the expected counts into row u of `part` (stats_width columns, zeroed
    here, summed ascending over its times). `uscr` holds K words per unit."""
    var s = Int(useq[unsafe_offset=u])
    var o = Int(off[unsafe_offset=s])
    var n = Int(lens[unsafe_offset=s])
    var t0 = Int(ut0[unsafe_offset=u])
    var t1 = min(t0 + SEQ_T_CHUNK, n)
    var w = stats_width(kind, k, dm)
    var pr = part.unsafe_offset(u * w)
    var r0 = uscr.unsafe_offset(u * k)
    if want_counts:
        for c in range(w):  # small-loop(the unit's count columns)
            pr[unsafe_offset=c] = Float32(0.0)
    if dead[unsafe_offset=s] != Int32(0):
        for t in range(t0, t1):  # small-loop(the unit's times)
            for j in range(k):  # small-loop(states)
                post[unsafe_offset=(o + t) * k + j] = nan32()
        return
    var ct = col_trans(k)
    var cp = col_post(k)
    var ce = col_emit(k)
    for t in range(t0, t1):  # small-loop(the unit's times, ascending: the pinned count order)
        var row = o + t
        for j in range(k):  # small-loop(states)
            r0[unsafe_offset=j] = ml(alpha[unsafe_offset=row * k + j], beta[unsafe_offset=row * k + j])
        var z = tree_sum(r0, k)
        for j in range(k):  # small-loop(states)
            post[unsafe_offset=row * k + j] = dv(ml(alpha[unsafe_offset=row * k + j], beta[unsafe_offset=row * k + j]), z)
        if not want_counts:
            continue
        for j in range(k):  # small-loop(states)
            var g = post[unsafe_offset=row * k + j]
            if t == 0:
                pr[unsafe_offset=j] = ad(pr[unsafe_offset=j], g)
            pr[unsafe_offset=cp + j] = ad(pr[unsafe_offset=cp + j], g)
            if kind == EMIT_CATEGORICAL:
                var c = ce + j * dm + Int(sym[unsafe_offset=row])
                pr[unsafe_offset=c] = ad(pr[unsafe_offset=c], g)
            else:
                for d in range(dm):  # small-loop(features)
                    var xv = x[unsafe_offset=row * dm + d]
                    var gx = ml(g, xv)
                    pr[unsafe_offset=ce + j * dm + d] = ad(pr[unsafe_offset=ce + j * dm + d], gx)
                    pr[unsafe_offset=ce + k * dm + j * dm + d] = ad(pr[unsafe_offset=ce + k * dm + j * dm + d], ml(gx, xv))
        if t + 1 < n:
            var nx = row + 1
            var cn = cscale[unsafe_offset=nx]
            for i in range(k):  # small-loop(states)
                var ai = alpha[unsafe_offset=row * k + i]
                for j in range(k):  # small-loop(successor states)
                    var v = dv(ml(ml(ml(ai, a[unsafe_offset=i * k + j]), bsc[unsafe_offset=nx * k + j]), beta[unsafe_offset=nx * k + j]), cn)
                    pr[unsafe_offset=ct + i * k + j] = ad(pr[unsafe_offset=ct + i * k + j], v)


@always_inline
def viterbi_body(s: Int, kind: Int, k: Int, dm: Int, x: F32P, sym: I32P, off: I32P, lens: I32P, logpi: F32P,
                 loga: F32P, emit: F32P, elog: F32P, econst: F32P, delta: F32P, psi: I32P, path: I32P, scr: F32P,
                 logprob: F32P):
    """Sequence s: the max-product recursion in logs, delta_t(j) = max_i (delta_{t-1}(i) + log A_ij) + lb_j(t), the
    arg-max table psi, the path (int32 states) and its log-probability. PINNED: the scan over i is ascending with a
    strict `>`, so equal scores keep the lowest state index; the final state likewise."""
    var o = Int(off[unsafe_offset=s])
    var n = Int(lens[unsafe_offset=s])
    var sw = scratch_width(k, dm)
    var fs = scr.unsafe_offset(s * sw).unsafe_offset(2 * k)
    for t in range(n):  # driver-loop: over the sequence's times (the recursion is sequential by nature)
        var row = o + t
        for j in range(k):  # small-loop(states)
            var lb = emit_log_body(j, row, kind, dm, x, sym, emit, elog, econst, fs)
            if t == 0:
                delta[unsafe_offset=row * k + j] = ad(logpi[unsafe_offset=j], lb)
                psi[unsafe_offset=row * k + j] = Int32(0)
                continue
            var best = ad(delta[unsafe_offset=(row - 1) * k], loga[unsafe_offset=j])
            var arg = 0
            for i in range(1, k):  # small-loop(predecessor states, ascending: ties keep the lowest index)
                var v = ad(delta[unsafe_offset=(row - 1) * k + i], loga[unsafe_offset=i * k + j])
                if v > best:
                    best = v
                    arg = i
            delta[unsafe_offset=row * k + j] = ad(best, lb)
            psi[unsafe_offset=row * k + j] = Int32(arg)
    var last = o + n - 1
    var top = delta[unsafe_offset=last * k]
    var top_arg = 0
    for j in range(1, k):  # small-loop(states, ascending: ties keep the lowest index)
        if delta[unsafe_offset=last * k + j] > top:
            top = delta[unsafe_offset=last * k + j]
            top_arg = j
    logprob[unsafe_offset=s] = top
    path[unsafe_offset=last] = Int32(top_arg)
    var tb = n - 1
    while tb > 0:  # driver-loop: the back-trace over the sequence's times
        var st = Int(path[unsafe_offset=o + tb])
        path[unsafe_offset=o + tb - 1] = psi[unsafe_offset=(o + tb) * k + st]
        tb -= 1


@always_inline
def map_body(row: Int, k: Int, post: F32P, path: I32P, mp: F32P):
    """Row `row`: the state of largest posterior, ties to the lowest index (a NaN row of a dead sequence: state 0),
    and that posterior into mp[row] (hmmlearn's MAP log_prob is their sum)."""
    var best = post[unsafe_offset=row * k]
    var arg = 0
    for j in range(1, k):  # small-loop(states, ascending)
        if post[unsafe_offset=row * k + j] > best:
            best = post[unsafe_offset=row * k + j]
            arg = j
    path[unsafe_offset=row] = Int32(arg)
    mp[unsafe_offset=row] = best
