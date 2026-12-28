# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

ONE BODY, TWO COLUMNS (lane cov-audit-all, 2026-12-01). Every step below is a body of survival/logrank_bodies.mojo
over binary64 words; the host runs them across the cores (`logrank_zv_host`), the device one unit per thread
(survival/survival_device.mojo `logrank_zv_device`), then both finish on the host with the k-sized solve and the
chi-square tail (`logrank_finish`). Bits change on the host column only through the word arithmetic of the Peto,
Fleming-Harrington and variance terms where it differs from the old host spelling (none in `identical`: the host word
operations are the IEEE double operations it used, and its products were already pinned).

PARALLEL PLAN. The sort and the segment starts split across the cores (survival/common.mojo); every unique time is
a unit of the per-group counts and of the totals and weights' terms; every group is a unit of the at-risk scan and of
Z; every entry of V is a unit. The at-risk scans, Z, V and the Peto and Fleming-Harrington prefix products run over
the unique times as blocked scans in fixed chunks (survival/common.mojo THE BLOCKED SCANS, lane devices-gaps-a: one
rounding order on every machine; at most one chunk of times folds as the one ascending pass did), and the k - 1
dimensional solve is a small dense elimination (k groups, at most k^3 / 3 steps, no data dimension).
THE WORK each split states is counted as survival/km.mojo's is (a word is the host's own binary64 value).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import (
    F64P, I32P, mul, tasks_for, sort_ids, segments, SURV_SCAN_CHUNK, scan_chunks,
)
from survival.w64 import f2w, wp, ip, wint
from core.tails64 import chi2_sf  # the one tail body (survival/common.mojo's alias removed)
from survival.logrank_bodies import (
    lr_prep_body, lr_count_body, lr_risk_part_body, lr_risk_offsets_body, lr_risk_body, lr_totals_body,
    lr_peto_part_body, lr_peto_offsets_body, lr_peto_scan_body, lr_fh_plain_body, lr_fh_count_part_body,
    lr_fh_removed_body, lr_fh_log_terms_body, lr_fh_offsets_body, lr_fh_scan_body, lr_factors_body, lr_z_part_body,
    lr_z_total_body, lr_v_part_body, lr_v_total_body,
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


def logrank_zv_host(dur: F64P, ev: F64P, wt: F64P, codes: I32P, n: Int, k: Int, t0: Float64, weighting: Int,
                    p: Float64, q: Float64, z_out: F64P, v_out: F64P) raises:
    """Z (k words) and V ((k - 1)^2 words, row-major) of the test on the host cores: every step a body of
    survival/logrank_bodies.mojo, one unit per call (lane cov-audit-all, 2026-12-01: the device column,
    survival/survival_device.mojo `logrank_zv_device`, launches the same bodies one unit per thread)."""
    var has_t0 = t0 >= 0.0
    var t0w = f2w(t0)
    var durw = wp(Int(dur))
    var evw = wp(Int(ev))
    var wtw = wp(Int(wt))
    var cw = ip(Int(codes))
    # the (truncated) durations and event flags, one unit per subject
    var times = List[Float64](length=n, fill=0.0)
    var events = List[Float64](length=n, fill=0.0)
    var tp = wp(Int(times.unsafe_ptr()))
    var ep = wp(Int(events.unsafe_ptr()))
    var units = tasks_for(n, 8 * n)
    var chunk = host_predict_chunk(n, units)

    def prep(unit: Int) {imm chunk, imm n, imm durw, imm evw, imm tp, imm ep, imm has_t0, imm t0w}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            lr_prep_body(i, durw, evw, has_t0, t0w, tp, ep)

    host_parallelize(prep, units)
    var ids64 = sort_ids(F64P(unsafe_from_address=Int(times.unsafe_ptr())), n)
    var starts64 = segments(F64P(unsafe_from_address=Int(times.unsafe_ptr())), ids64)
    var s_count = len(starts64) - 1
    # the sorted order and the segment starts as Int32 words, the bodies' index form (one pass each)
    var ids = List[Int32](length=n, fill=Int32(0))
    var starts = List[Int32](length=s_count + 1, fill=Int32(0))
    var i64p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids64.unsafe_ptr()))
    var s64p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(starts64.unsafe_ptr()))
    var idp = ip(Int(ids.unsafe_ptr()))
    var stp = ip(Int(starts.unsafe_ptr()))

    def narrow(unit: Int) {imm chunk, imm n, imm s_count, imm i64p, imm s64p, imm idp, imm stp}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            idp[unsafe_offset=j] = Int32(i64p[unsafe_offset=j])
        if unit == 0:
            for s in range(s_count + 1):  # small-loop(segment starts: one copy)
                stp[unsafe_offset=s] = Int32(s64p[unsafe_offset=s])

    host_parallelize(narrow, units)
    # per unique time and group: the weighted events and removals (s_count x k, row-major)
    var d = List[Float64](length=s_count * k, fill=0.0)
    var r = List[Float64](length=s_count * k, fill=0.0)
    var dp = wp(Int(d.unsafe_ptr()))
    var rp = wp(Int(r.unsafe_ptr()))
    # the heaviest of the splits over the unique times: the counts, eight operations a subject; the totals and the factors
    # add theirs a time
    var s_units = tasks_for(s_count, 8 * n + s_count * (2 * k + 32))
    var s_chunk = host_predict_chunk(s_count, s_units)

    def count(unit: Int) {imm s_chunk, imm s_count, imm k, imm idp, imm stp, imm ep, imm wtw, imm cw, imm dp, imm rp}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
            lr_count_body(s, k, idp, stp, ep, wtw, cw, dp, rp)

    host_parallelize(count, s_units)
    # at risk per group: a blocked scan per group (survival/common.mojo THE BLOCKED SCANS)
    var at = List[Float64](length=s_count * k, fill=0.0)
    var ap = wp(Int(at.unsafe_ptr()))
    var nc = scan_chunks(s_count)
    var rtot = List[Float64](length=k * nc, fill=0.0)
    var roff = List[Float64](length=k * nc, fill=0.0)
    var gtotal = List[Float64](length=k, fill=0.0)
    var rtp = wp(Int(rtot.unsafe_ptr()))
    var rop = wp(Int(roff.unsafe_ptr()))
    var gtp = wp(Int(gtotal.unsafe_ptr()))

    def risk_part(unit: Int) {imm nc, imm k, imm s_count, imm rp, imm rtp}:
        lr_risk_part_body(unit, nc, k, s_count, rp, rtp)

    host_parallelize(risk_part, k * nc, 2 * k * s_count)

    def risk_offsets(g: Int) {imm nc, imm rtp, imm rop, imm gtp}:
        lr_risk_offsets_body(g, nc, rtp, rop, gtp)

    host_parallelize(risk_offsets, k, 4 * k * nc)

    def risk(unit: Int) {imm nc, imm k, imm s_count, imm rp, imm ap, imm rop, imm gtp}:
        lr_risk_body(unit, nc, k, s_count, rp, ap, rop, gtp)

    host_parallelize(risk, k * nc, 6 * k * s_count)
    # per time: N, D, the weight and the variance factor
    var big_n = List[Float64](length=s_count, fill=0.0)
    var big_d = List[Float64](length=s_count, fill=0.0)
    var weight = List[Float64](length=s_count, fill=1.0)
    var factor = List[Float64](length=s_count, fill=0.0)
    var np_ = wp(Int(big_n.unsafe_ptr()))
    var dd = wp(Int(big_d.unsafe_ptr()))
    var wq = wp(Int(weight.unsafe_ptr()))
    var fq = wp(Int(factor.unsafe_ptr()))

    def totals(unit: Int) {imm s_chunk, imm s_count, imm k, imm weighting, imm dp, imm ap, imm np_, imm dd, imm wq}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
            lr_totals_body(s, k, weighting, dp, ap, np_, dd, wq)

    host_parallelize(totals, s_units)
    # the scratch of the Peto and Fleming-Harrington weights (one chunk-sized table each, unused otherwise)
    var ptot = List[Float64](length=nc, fill=1.0)
    var poff = List[Float64](length=nc, fill=1.0)
    var cn = List[Float64](length=s_count, fill=0.0)
    var ce = List[Float64](length=s_count, fill=0.0)
    var ctot = List[Float64](length=nc, fill=0.0)
    var ltot = List[Float64](length=nc, fill=0.0)
    var loff = List[Float64](length=nc, fill=0.0)
    var lterm = List[Float64](length=s_count, fill=0.0)
    var cdead = List[Int32](length=nc, fill=Int32(s_count))
    var dead = List[Int32](length=1, fill=Int32(s_count))
    var ptp = wp(Int(ptot.unsafe_ptr()))
    var pop = wp(Int(poff.unsafe_ptr()))
    var cnp = wp(Int(cn.unsafe_ptr()))
    var cep = wp(Int(ce.unsafe_ptr()))
    var ctp = wp(Int(ctot.unsafe_ptr()))
    var ltp = wp(Int(ltot.unsafe_ptr()))
    var lop = wp(Int(loff.unsafe_ptr()))
    var lsp = wp(Int(lterm.unsafe_ptr()))
    var cdp = ip(Int(cdead.unsafe_ptr()))
    var deadp = ip(Int(dead.unsafe_ptr()))
    var pw = f2w(p)
    var qw = f2w(q)
    if weighting == LR_PETO:

        def peto_part(c: Int) {imm s_count, imm np_, imm dd, imm ptp}:
            lr_peto_part_body(c, s_count, np_, dd, ptp)

        host_parallelize(peto_part, nc, 16 * s_count)
        lr_peto_offsets_body(nc, ptp, pop)

        def peto_scan(c: Int) {imm s_count, imm np_, imm dd, imm wq, imm pop}:
            lr_peto_scan_body(c, s_count, np_, dd, wq, pop)

        host_parallelize(peto_scan, nc, 16 * s_count)
    elif weighting == LR_FLEMING_HARRINGTON:
        # lifelines 0.30.3 statistics.py:821-823: S is the pooled Kaplan-Meier curve WITHOUT the case weights, read
        # just before each time (lane api-gaps-tab)

        def fh_plain(unit: Int) {imm s_chunk, imm s_count, imm idp, imm stp, imm evw, imm ep, imm cnp, imm cep}:
            for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
                lr_fh_plain_body(s, idp, stp, evw, ep, cnp, cep)

        host_parallelize(fh_plain, s_units)

        def fh_count(c: Int) {imm s_count, imm cnp, imm ctp}:
            lr_fh_count_part_body(c, s_count, cnp, ctp)

        host_parallelize(fh_count, nc, 2 * s_count)
        lr_fh_removed_body(nc, ctp, lop)
        var n_all = wint(n)

        def fh_logs(c: Int) {imm s_count, imm n_all, imm cnp, imm cep, imm lop, imm lsp, imm ltp, imm cdp}:
            lr_fh_log_terms_body(c, s_count, n_all, cnp, cep, lop, lsp, ltp, cdp)

        host_parallelize(fh_logs, nc, 80 * s_count)  # two logarithms and the sums
        lr_fh_offsets_body(nc, s_count, ltp, lop, cdp, deadp)
        var dead_at = Int(dead[0])

        def fh_scan(c: Int) {imm s_count, imm dead_at, imm cep, imm lsp, imm lop, imm wq, imm pw, imm qw}:
            lr_fh_scan_body(c, s_count, dead_at, cep, lsp, lop, wq, pw, qw)

        host_parallelize(fh_scan, nc, 192 * s_count)  # an exponential and two powers

    def factors(unit: Int) {imm s_chunk, imm s_count, imm np_, imm dd, imm wq, imm fq}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's unique times
            lr_factors_body(s, np_, dd, wq, fq)

    host_parallelize(factors, s_units)
    # Z and V as blocked sums: one unit per (group or entry, chunk), then each total over its chunks in chunk order
    var km1 = k - 1
    var ne = km1 * km1
    var zpart = List[Float64](length=k * nc, fill=0.0)
    var vpart = List[Float64](length=ne * nc, fill=0.0)
    var zpp = wp(Int(zpart.unsafe_ptr()))
    var vpp = wp(Int(vpart.unsafe_ptr()))
    var zo = wp(Int(z_out))
    var vo = wp(Int(v_out))

    def zsum(unit: Int) {imm nc, imm k, imm s_count, imm dp, imm ap, imm np_, imm dd, imm wq, imm zpp}:
        lr_z_part_body(unit, nc, k, s_count, dp, ap, np_, dd, wq, zpp)

    host_parallelize(zsum, k * nc, 16 * k * s_count)

    def ztotal(g: Int) {imm nc, imm zpp, imm zo}:
        lr_z_total_body(g, nc, zpp, zo)

    host_parallelize(ztotal, k, 2 * k * nc)
    if ne > 0:

        def vsum(unit: Int) {imm nc, imm km1, imm k, imm s_count, imm ap, imm np_, imm fq, imm vpp}:
            lr_v_part_body(unit, nc, km1, k, s_count, ap, np_, fq, vpp)

        host_parallelize(vsum, ne * nc, 8 * ne * s_count)

        def vtotal(e: Int) {imm nc, imm vpp, imm vo}:
            lr_v_total_body(e, nc, vpp, vo)

        host_parallelize(vtotal, ne, 2 * ne * nc)
    # every List read or written through a pointer lives to here
    _ = len(times)
    _ = len(events)
    _ = len(ids64)
    _ = len(starts64)
    _ = len(ids)
    _ = len(starts)
    _ = len(d)
    _ = len(r)
    _ = len(at)
    _ = len(rtot)
    _ = len(roff)
    _ = len(gtotal)
    _ = len(big_n)
    _ = len(big_d)
    _ = len(weight)
    _ = len(factor)
    _ = len(ptot)
    _ = len(poff)
    _ = len(cn)
    _ = len(ce)
    _ = len(ctot)
    _ = len(ltot)
    _ = len(loff)
    _ = len(lterm)
    _ = len(cdead)
    _ = len(dead)
    _ = len(zpart)
    _ = len(vpart)


def logrank_finish(z: List[Float64], v: List[Float64], k: Int) -> LogrankResult:
    """The statistic Z' V'^- Z' over the first k - 1 groups and its chi-square tail: the k-sized final step, on the
    host in both columns (the device column downloads Z and V, k + (k - 1)^2 words)."""
    var km1 = k - 1
    var stat = quadratic_ginv(v, z, km1)
    return LogrankResult(stat, chi2_sf(stat, km1), km1)


def logrank(dur: F64P, ev: F64P, wt: F64P, codes: I32P, n: Int, k: Int, t0: Float64, weighting: Int,
            p: Float64, q: Float64) raises -> LogrankResult:
    """The test of `n` subjects in `k` groups (int32 `codes` in [0, k)); `t0` < 0 is no truncation. The host column:
    `logrank_zv_host`, then `logrank_finish`."""
    if n < 1 or k < 2:
        raise Error("ValueError: the log-rank test needs at least two groups and one subject")
    var z = List[Float64](length=k, fill=0.0)
    var v = List[Float64](length=(k - 1) * (k - 1), fill=0.0)
    logrank_zv_host(dur, ev, wt, codes, n, k, t0, weighting, p, q, F64P(unsafe_from_address=Int(z.unsafe_ptr())),
                    F64P(unsafe_from_address=Int(v.unsafe_ptr())))
    return logrank_finish(z, v, k)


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
