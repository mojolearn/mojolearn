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
Z; every entry of V is a unit. The at-risk scans, Z, V and the Peto and Fleming-Harrington prefix products run over
the unique times as blocked scans in fixed chunks (survival/common.mojo THE BLOCKED SCANS, lane devices-gaps-a: one
rounding order on every machine; at most one chunk of times folds as the one ascending pass did), and the k - 1
dimensional solve is a small dense elimination (k groups, at most k^3 / 3 steps, no data dimension).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import (
    F64P, I32P, mul, sqrtd, powd, logd, expd, tasks_for, sort_ids, segments, chi2_sf, SURV_SCAN_CHUNK, scan_chunks,
)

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
    # at risk per group: the group's whole weight minus its removals before the time, a blocked scan per group
    # (survival/common.mojo THE BLOCKED SCANS; lane devices-gaps-a: was one serial pass per group, so the two-group
    # test ran on two cores): one unit per (group, chunk) folds its removals, one short pass per group forms the
    # whole weight and each chunk's offset in chunk order, then one unit per (group, chunk) scans
    var at = List[Float64](length=s_count * k, fill=0.0)
    var ap = F64P(unsafe_from_address=Int(at.unsafe_ptr()))
    var g_units = tasks_for(k, s_count * k)
    var g_chunk = host_predict_chunk(k, g_units)
    var nc = scan_chunks(s_count)
    var rtot = List[Float64](length=k * nc, fill=0.0)
    var roff = List[Float64](length=k * nc, fill=0.0)
    var gtotal = List[Float64](length=k, fill=0.0)
    var rtp = F64P(unsafe_from_address=Int(rtot.unsafe_ptr()))
    var rop = F64P(unsafe_from_address=Int(roff.unsafe_ptr()))
    var gtp = F64P(unsafe_from_address=Int(gtotal.unsafe_ptr()))

    def risk_part(unit: Int) {imm nc, imm k, imm s_count, imm rp, imm rtp}:
        var g = unit // nc
        var c = unit - g * nc
        var acc = 0.0
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
            acc += rp[s * k + g]
        rtp[unit] = acc

    host_parallelize(risk_part, k * nc)

    def risk_offsets(unit: Int) {imm g_chunk, imm k, imm nc, imm rtp, imm rop, imm gtp}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, k)):  # this task's groups
            var total = 0.0
            for c in range(nc):  # driver-loop: over the scan chunks (the group's whole weight, chunk order)
                rop[g * nc + c] = total
                total += rtp[g * nc + c]
            gtp[g] = total

    host_parallelize(risk_offsets, g_units)

    def risk(unit: Int) {imm nc, imm k, imm s_count, imm rp, imm ap, imm rop, imm gtp}:
        var g = unit // nc
        var c = unit - g * nc
        var total = gtp[g]
        var left = rop[unit]
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
            ap[s * k + g] = total - left
            left += rp[s * k + g]

    host_parallelize(risk, k * nc)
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
        # the Peto product of 1 - D / (N + 1) as a blocked product (THE BLOCKED SCANS; lane devices-gaps-a: was one
        # serial pass): each chunk's product, the offsets in chunk order, each chunk's scan
        var ptot = List[Float64](length=nc, fill=1.0)
        var poff = List[Float64](length=nc, fill=1.0)
        var ptp = F64P(unsafe_from_address=Int(ptot.unsafe_ptr()))
        var pop = F64P(unsafe_from_address=Int(poff.unsafe_ptr()))

        def prod_part(c: Int) {imm s_count, imm np_, imm dd, imm ptp}:
            var acc = 1.0
            for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
                acc = mul(acc, 1.0 - dd[s] / (np_[s] + 1.0))
            ptp[c] = acc

        host_parallelize(prod_part, nc)
        var off = 1.0
        for c in range(nc):  # driver-loop: over the scan chunks (each chunk's offset, chunk order)
            poff[c] = off
            off = mul(off, ptot[c])

        def prod_scan(c: Int) {imm s_count, imm np_, imm dd, imm wp, imm pop}:
            var running = pop[c]
            for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
                running = mul(running, 1.0 - dd[s] / (np_[s] + 1.0))
                wp[s] = running

        host_parallelize(prod_scan, nc)
        _ = len(ptot)
        _ = len(poff)
    elif weighting == LR_FLEMING_HARRINGTON:
        # lifelines 0.30.3 statistics.py:821-823: S is KaplanMeierFitter().fit(durations, event_observed), the
        # pooled curve WITHOUT the case weights (its flags read as integers, utils/__init__.py:913), read just
        # before each time; one task unit per unique time counts its subjects and events (lane api-gaps-tab)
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
        # the unweighted at-risk count n - (subjects removed before the time), the log terms log(n - e) - log(n)
        # of the times with events and survivors, and the first time whose events take every subject at risk (the
        # curve is 0 after it), as blocked scans (THE BLOCKED SCANS; merge-wave-11 carried api-gaps-tab's serial
        # prefix into devices-gaps-a's form): the counts are exact integers in float64, so their chunked prefix
        # equals the serial one; the log sum folds ascending within each chunk and in chunk order across them
        var ctot = List[Float64](length=nc, fill=0.0)
        var ltot = List[Float64](length=nc, fill=0.0)
        var loff = List[Float64](length=nc, fill=0.0)
        var lterm = List[Float64](length=s_count, fill=0.0)
        var cdead = List[Int](length=nc, fill=s_count)
        var ctp = F64P(unsafe_from_address=Int(ctot.unsafe_ptr()))
        var ltp = F64P(unsafe_from_address=Int(ltot.unsafe_ptr()))
        var lop = F64P(unsafe_from_address=Int(loff.unsafe_ptr()))
        var lsp = F64P(unsafe_from_address=Int(lterm.unsafe_ptr()))
        var cdp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(cdead.unsafe_ptr()))

        def count_part(c: Int) {imm s_count, imm cnp, imm ctp}:
            var acc = 0.0
            for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
                acc += cnp[s]
            ctp[c] = acc

        host_parallelize(count_part, nc)
        var removed = 0.0
        for c in range(nc):  # driver-loop: over the scan chunks (each chunk's removals before it, chunk order)
            lop[c] = removed
            removed += ctot[c]
        var n_all = Float64(n)

        def log_terms(c: Int) {imm s_count, imm n_all, imm cnp, imm cep, imm lop, imm lsp, imm ltp, imm cdp}:
            var at_risk = n_all - lop[c]
            var acc = 0.0
            for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
                if cep[s] > 0.0:
                    var rest = at_risk - cep[s]
                    if rest > 0.0:
                        lsp[s] = logd(rest) - logd(at_risk)
                        acc += lsp[s]
                    elif cdp[c] == s_count:
                        cdp[c] = s
                at_risk -= cnp[s]
            ltp[c] = acc

        host_parallelize(log_terms, nc)
        var dead_at = s_count
        var lsum = 0.0
        for c in range(nc):  # driver-loop: over the scan chunks (the first dead time, each chunk's log offset)
            if cdead[c] < dead_at:
                dead_at = cdead[c]
            lop[c] = lsum
            lsum += ltot[c]

        def fh_scan(c: Int) {imm s_count, imm dead_at, imm cep, imm lsp, imm lop, imm wp, imm p, imm q}:
            var log_before = lop[c]
            for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
                var before = 0.0 if s > dead_at else expd(log_before)
                wp[s] = mul(powd(before, p), powd(1.0 - before, q))
                if cep[s] > 0.0:
                    log_before += lsp[s]

        host_parallelize(fh_scan, nc)
        _ = len(cn)
        _ = len(ce)
        _ = len(ctot)
        _ = len(ltot)
        _ = len(loff)
        _ = len(lterm)
        _ = len(cdead)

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

    # Z and V as blocked sums (THE BLOCKED SCANS; lane devices-gaps-a: was one serial pass per group and per entry,
    # so the two-group test's V ran on one core): one unit per (group or entry, chunk), then each total over its
    # chunks in chunk order
    var zpart = List[Float64](length=k * nc, fill=0.0)
    var zpp = F64P(unsafe_from_address=Int(zpart.unsafe_ptr()))

    def zsum(unit: Int) {imm nc, imm k, imm s_count, imm dp, imm ap, imm np_, imm dd, imm wp, imm zpp}:
        var g = unit // nc
        var c = unit - g * nc
        var acc = 0.0
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
            var nn = np_[s]
            if nn > 0.0 and dd[s] > 0.0:
                acc += mul(wp[s], dp[s * k + g] - mul(ap[s * k + g], dd[s] / nn))
        zpp[unit] = acc

    host_parallelize(zsum, k * nc)
    for g in range(k):  # small-loop(groups)
        var acc = 0.0
        for c in range(nc):  # driver-loop: over the scan chunks (chunk order)
            acc += zpart[g * nc + c]
        z[g] = acc
    var ne = km1 * km1
    var vpart = List[Float64](length=ne * nc, fill=0.0)
    var vpp = F64P(unsafe_from_address=Int(vpart.unsafe_ptr()))

    def vsum(unit: Int) {imm nc, imm km1, imm k, imm s_count, imm ap, imm np_, imm fp, imm vpp}:
        var e = unit // nc
        var c = unit - e * nc
        var a = e // km1
        var b = e - a * km1
        var acc = 0.0
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
            var f = fp[s]
            if f != 0.0:
                var na = ap[s * k + a]
                var cross = (np_[s] if a == b else 0.0) - ap[s * k + b]
                acc += mul(mul(f, na), cross)
        vpp[unit] = acc

    host_parallelize(vsum, ne * nc)
    for e in range(ne):  # small-loop(entries of V: (groups - 1)^2)
        var acc = 0.0
        for c in range(nc):  # driver-loop: over the scan chunks (chunk order)
            acc += vpart[e * nc + c]
        v[e] = acc
    _ = len(zpart)
    _ = len(vpart)
    _ = len(rtot)
    _ = len(roff)
    _ = len(gtotal)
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
