# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weighted log-rank test of k groups (lane survival-1, 2026-11-29), as lifelines 0.30.3
`statistics.multivariate_logrank_test` (`logrank_test` is its two-group case; checked against statistics.py:776-852
by lane api-gaps-tab).

At every unique time t_j (the durations sorted by time, then by subject index) with d_gj the weighted events and
n_gj the weighted subjects at risk of group g, N_j and D_j their sums over the groups:
  Z_g = sum_j w_j (d_gj - n_gj D_j / N_j),
  V_ab = sum_j w_j^2 D_j (N_j - D_j) / (N_j - 1) / N_j^2 n_aj (delta_ab N_j - n_bj)   ((N_j - D_j) / (N_j - 1) is 1
         where N_j = 1, lifelines' replacement of the undefined ratio; a time with weighted N_j < 1 adds nothing,
         lifelines' NaN square root filled with 0),
and the statistic is Z' V'^- Z' over the first k - 1 groups (V'^- a generalized inverse; Z lies in the range of V, so
the quadratic form equals lifelines' pseudo-inverse one), chi-square with k - 1 degrees of freedom.
The weights w_j:
  "logrank" (None): 1;  "wilcoxon" (Gehan-Breslow): N_j;  "tarone-ware": sqrt(N_j);
  "peto" (Peto-Peto): prod_{u <= j} (1 - D_u / (N_u + 1));
  "fleming-harrington": S(t_j-)^p (1 - S(t_j-))^q, S the pooled Kaplan-Meier estimate just before t_j, fitted
                        without the case weights (lifelines fits it on the durations and flags only).
With t_0 >= 0 every duration past t_0 is censored at t_0 (lifelines' truncation).

PARALLEL PLAN. The sort and the segment starts split across the cores (survival/common.mojo); every unique time is
a unit of the per-group counts and of the totals and weights' terms; every group is a unit of the at-risk scan and of
Z; every entry of V is a unit. The Peto and Fleming-Harrington weights are prefix products over the unique times
(serial by nature: one ascending fold, O(times)), and the k - 1 dimensional solve is a small dense elimination
(k groups, at most k^3 / 3 steps, no data dimension).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, mul, sqrtd, powd, logd, expd, tasks_for, sort_ids, segments, chi2_sf

comptime LR_LOGRANK = 0
comptime LR_WILCOXON = 1
comptime LR_TARONE_WARE = 2
comptime LR_PETO = 3
comptime LR_FLEMING_HARRINGTON = 4

#: a pivot at or below this fraction of the largest diagonal entry is a null direction of V (dropped)
comptime _PIVOT_TOL = 1.0e-12


@fieldwise_init
struct LogrankResult(Copyable, Movable):
    var statistic: Float64
    var p_value: Float64
    var dof: Int


def logrank(dur: F64P, ev: F64P, wt: F64P, codes: I32P, n: Int, k: Int, t0: Float64, weighting: Int,
            p: Float64, q: Float64) raises -> LogrankResult:
    """The test of `n` subjects in `k` groups (int32 `codes` in [0, k)); `t0` < 0 is no truncation."""
    if n < 1 or k < 2:
        raise Error("ValueError: the log-rank test needs at least two groups and one subject")
    # the (truncated) durations and event flags, one task unit per subject
    var times = List[Float64](length=n, fill=0.0)
    var events = List[Float64](length=n, fill=0.0)
    var tp = F64P(unsafe_from_address=Int(times.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(events.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def prep(unit: Int) {imm chunk, imm n, imm dur, imm ev, imm tp, imm ep, imm t0}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            var t = dur[i]
            var e = 1.0 if ev[i] != 0.0 else 0.0
            if t0 >= 0.0 and t > t0:
                t = t0
                e = 0.0
            tp[i] = t
            ep[i] = e

    host_parallelize(prep, units)
    var ids = sort_ids(tp, n)
    var starts = segments(tp, ids)
    var s_count = len(starts) - 1
    # per unique time and group: the weighted events and removals (s_count x k, row-major)
    var d = List[Float64](length=s_count * k, fill=0.0)
    var r = List[Float64](length=s_count * k, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(d.unsafe_ptr()))
    var rp = F64P(unsafe_from_address=Int(r.unsafe_ptr()))
    var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))
    var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(starts.unsafe_ptr()))
    var s_units = tasks_for(s_count, n)
    var s_chunk = host_predict_chunk(s_count, s_units)

    def count(unit: Int) {imm s_chunk, imm s_count, imm k, imm ip, imm sp, imm ep, imm wt, imm codes, imm dp, imm rp}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
            for j in range(sp[s], sp[s + 1]):  # the time's subjects, ascending index
                var i = ip[j]
                var g = Int(codes[i])
                var w = wt[i]
                rp[s * k + g] += w
                if ep[i] != 0.0:
                    dp[s * k + g] += w

    host_parallelize(count, s_units)
    # at risk per group: the group's whole weight minus its removals before the time, one task per group
    var at = List[Float64](length=s_count * k, fill=0.0)
    var ap = F64P(unsafe_from_address=Int(at.unsafe_ptr()))
    var g_units = tasks_for(k, s_count * k)
    var g_chunk = host_predict_chunk(k, g_units)

    def risk(unit: Int) {imm g_chunk, imm k, imm s_count, imm rp, imm ap}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, k)):  # this task's groups
            var total = 0.0
            for s in range(s_count):  # the group's removals, ascending time
                total += rp[s * k + g]
            var left = 0.0
            for s in range(s_count):  # the group's at-risk scan, ascending time
                ap[s * k + g] = total - left
                left += rp[s * k + g]

    host_parallelize(risk, g_units)
    # per time: N, D, the weight and the variance factor w^2 D (N - D) / (N - 1) / N^2
    var big_n = List[Float64](length=s_count, fill=0.0)
    var big_d = List[Float64](length=s_count, fill=0.0)
    var weight = List[Float64](length=s_count, fill=1.0)
    var factor = List[Float64](length=s_count, fill=0.0)
    var np_ = F64P(unsafe_from_address=Int(big_n.unsafe_ptr()))
    var dd = F64P(unsafe_from_address=Int(big_d.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(weight.unsafe_ptr()))
    var fp = F64P(unsafe_from_address=Int(factor.unsafe_ptr()))

    def totals(unit: Int) {imm s_chunk, imm s_count, imm k, imm dp, imm ap, imm np_, imm dd, imm wp, imm weighting}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
            var nn = 0.0
            var de = 0.0
            for g in range(k):  # small-loop(groups: one fixed order)
                nn += ap[s * k + g]
                de += dp[s * k + g]
            np_[s] = nn
            dd[s] = de
            if weighting == LR_WILCOXON:
                wp[s] = nn
            elif weighting == LR_TARONE_WARE:
                wp[s] = sqrtd(nn)

    host_parallelize(totals, s_units)
    if weighting == LR_PETO:
        var running = 1.0
        for s in range(s_count):  # serial by nature: the Peto prefix product (module docstring)
            running = mul(running, 1.0 - big_d[s] / (big_n[s] + 1.0))
            weight[s] = running
    elif weighting == LR_FLEMING_HARRINGTON:
        # lifelines 0.30.3 statistics.py:821-823: S is KaplanMeierFitter().fit(durations, event_observed), the
        # pooled curve WITHOUT the case weights (its flags read as integers, utils/__init__.py:913), read just
        # before each time; one task unit per unique time counts its subjects and events
        var cn = List[Float64](length=s_count, fill=0.0)
        var ce = List[Float64](length=s_count, fill=0.0)
        var cnp = F64P(unsafe_from_address=Int(cn.unsafe_ptr()))
        var cep = F64P(unsafe_from_address=Int(ce.unsafe_ptr()))

        def plain(unit: Int) {imm s_chunk, imm s_count, imm ip, imm sp, imm ev, imm ep, imm cnp, imm cep}:
            for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
                var e = 0.0
                for j in range(sp[s], sp[s + 1]):  # the time's subjects
                    var i = ip[j]
                    if ep[i] != 0.0 and (ev[i] >= 1.0 or ev[i] <= -1.0):
                        e += 1.0
                cnp[s] = Float64(sp[s + 1] - sp[s])
                cep[s] = e

        host_parallelize(plain, s_units)
        var at_risk = Float64(n)
        var log_before = 0.0
        var dead = False
        for s in range(s_count):  # serial by nature: the pooled Kaplan-Meier prefix (log sum, as survival/km.mojo)
            var before = 0.0 if dead else expd(log_before)
            weight[s] = mul(powd(before, p), powd(1.0 - before, q))
            if ce[s] > 0.0:
                var rest = at_risk - ce[s]
                if rest > 0.0:
                    log_before += logd(rest) - logd(at_risk)
                else:
                    dead = True
            at_risk -= cn[s]

    def factors(unit: Int) {imm s_chunk, imm s_count, imm np_, imm dd, imm wp, imm fp}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
            var nn = np_[s]
            var de = dd[s]
            # statistics.py:837-839: the ratio's inf / NaN at N = 1 is 1; for N < 1 the factor is negative, its
            # square root NaN, and lifelines' fillna(0) drops the time from V
            if nn >= 1.0 and de > 0.0:
                var ratio = (nn - de) / (nn - 1.0) if nn != 1.0 else 1.0
                fp[s] = mul(mul(mul(wp[s], wp[s]), ratio), de) / mul(nn, nn)

    host_parallelize(factors, s_units)
    # Z over the groups and V over the (k - 1)^2 entries, one task unit each, every sum in ascending time
    var km1 = k - 1
    var z = List[Float64](length=k, fill=0.0)
    var v = List[Float64](length=km1 * km1, fill=0.0)
    var zp = F64P(unsafe_from_address=Int(z.unsafe_ptr()))
    var vp = F64P(unsafe_from_address=Int(v.unsafe_ptr()))

    def zsum(unit: Int) {imm g_chunk, imm k, imm s_count, imm dp, imm ap, imm np_, imm dd, imm wp, imm zp}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, k)):  # this task's groups
            var acc = 0.0
            for s in range(s_count):  # ascending time
                var nn = np_[s]
                if nn > 0.0 and dd[s] > 0.0:
                    acc += mul(wp[s], dp[s * k + g] - mul(ap[s * k + g], dd[s] / nn))
            zp[g] = acc

    host_parallelize(zsum, g_units)
    var e_units = tasks_for(km1 * km1, km1 * km1 * s_count)
    var e_chunk = host_predict_chunk(km1 * km1, e_units)

    def vsum(unit: Int) {imm e_chunk, imm km1, imm k, imm s_count, imm ap, imm np_, imm fp, imm vp}:
        for e in range(unit * e_chunk, min((unit + 1) * e_chunk, km1 * km1)):  # this task's entries of V
            var a = e // km1
            var b = e - a * km1
            var acc = 0.0
            for s in range(s_count):  # ascending time
                var f = fp[s]
                if f != 0.0:
                    var na = ap[s * k + a]
                    var cross = (np_[s] if a == b else 0.0) - ap[s * k + b]
                    acc += mul(mul(f, na), cross)
            vp[e] = acc

    host_parallelize(vsum, e_units)
    var stat = quadratic_ginv(v, z, km1)
    _ = len(times)
    _ = len(events)
    _ = len(ids)
    _ = len(starts)
    _ = len(d)
    _ = len(r)
    _ = len(at)
    _ = len(big_n)
    _ = len(big_d)
    _ = len(weight)
    _ = len(factor)
    return LogrankResult(stat, chi2_sf(stat, km1), km1)


def quadratic_ginv(v: List[Float64], z: List[Float64], m: Int) -> Float64:
    """z[:m]' V^- z[:m] for the symmetric positive semi-definite m x m `v` (row-major): symmetric Gaussian
    elimination in index order, a pivot at or below _PIVOT_TOL of the largest diagonal entry dropped (its row and
    column are a null direction), so the form equals the pseudo-inverse one for z in the range of V. Small and
    dense: m is the group count less one."""
    var a = v.copy()
    var y = List[Float64](length=m, fill=0.0)
    for i in range(m):  # small-loop(groups)
        y[i] = z[i]
    var scale = 0.0
    for i in range(m):  # small-loop(groups)
        if a[i * m + i] > scale:
            scale = a[i * m + i]
    var stat = 0.0
    if not (scale > 0.0):
        return 0.0
    for c in range(m):  # small-loop(groups: the elimination columns)
        var piv = a[c * m + c]
        if not (piv > mul(_PIVOT_TOL, scale)):
            continue
        stat += mul(y[c], y[c]) / piv
        for r in range(c + 1, m):  # small-loop(groups)
            var f = a[r * m + c] / piv
            if f == 0.0:
                continue
            y[r] = y[r] - mul(f, y[c])
            for cc in range(c, m):  # small-loop(groups)
                a[r * m + cc] = a[r * m + cc] - mul(f, a[c * m + cc])
    return stat
