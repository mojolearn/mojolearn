# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Aalen-Johansen estimator of the cumulative incidence of one cause among competing risks (lane nf-survx,
2026-12-01), as lifelines' `AalenJohansenFitter`.

THE TABLE. The Kaplan-Meier event table of survival/km.mojo `km_event_table` (lane cov-nf-b, GPU-gap round,
2026-12-01: survx's own word bodies, the same statements in the same order, so the host words are the ones
`km_event_table` wrote): one row per unique time of the durations and entry times (without entry times one more key
at min(0, the smallest duration), the row whose entrance is every subject), with `at_risk`, `removed`, `entrance`,
`censored`, `observed` = the weight of the subjects with an event of ANY cause at that time, and `observed_k` (the
cause of interest) from the same rows in the same pass. The at-risk weights are km's blocked scan (chunks of
SURV_SCAN_CHUNK rows, the chunk offsets in chunk order).

THE ESTIMATE. S is the all-cause Kaplan-Meier curve of survival/km.mojo `km_fit` on the table rows (lifelines'
rules for the population and for a row that empties the risk set; the same log terms, blocked scan and first-empty
row, as survx bodies). With the population n_u of row u (its at-risk
weight less its entrants, except on the first row: the rule `km_fit` uses), d_u its all-cause events and k_u its
events of the cause of interest,
    F(t_u) = sum over rows v <= u of S(t_{v-1}) k_v / n_v           (S(t_{-1}) = 1; a row with n_v <= 0 adds 0)
a prefix sum over the rows in the fixed order of survival/scan.mojo (survx/common.mojo `prefix_columns`).
TIES ARE EXACT. lifelines jitters event times that two causes share (its `jitter_level`, `seed`): here a row's
events of every cause are counted at their own time, which is the estimator's definition at a tie; nothing is drawn.

THE VARIANCE (the delta method of Marubini and Valsecchi, the form lifelines states):
    Var F(t) = sum_{v <= u} (F(t) - F(t_v))^2 d_v / (n_v (n_v - d_v))
             + sum_{v <= u} S(t_{v-1})^2 k_v (n_v - k_v) / n_v^3
             - 2 sum_{v <= u} (F(t) - F(t_v)) S(t_{v-1}) k_v / n_v^2
A first-sum term with n_v <= d_v is 0 (the curve is flat from there on, so its factor (F(t) - F(t_v)) is 0); a term
with n_v <= 0 is 0. The squares are expanded so every sum is a prefix over the rows (six columns, one blocked scan,
O(T) words, not lifelines' O(T^2) double sum):
    Var = F^2 A - 2 F B + C + D - 2 F E + 2 G,
    A = sum a, B = sum F a, C = sum F^2 a, D = sum b, E = sum c, G = sum F c  (a, b, c the three terms' factors).
PINNED: a variance word below 0 (the expansion's rounding near F(t_v) = F(t)) is written as 0.

THE BAND at level 1 - alpha, z the normal quantile of 1 - alpha / 2, se = sqrt(Var), on the log(-log) scale:
    lower = F ^ exp(-z se / (F log F)),  upper = F ^ exp(z se / (F log F))
(F log F < 0, so the lower exponent is above 1 and the upper below 1); where F is 0 or 1, or se is 0, the band is
[F, F]. Powers are exp(e log F) through the portable exp and log.

PARALLEL PLAN AND THE TWO COLUMNS. Every pass is ONE body over binary64 words and Int32 indices, run one unit per
task by `aj_fit` (host) and one unit per thread by survx/survx_device.mojo `aj_fit_device`: the keys, the smallest
duration (a minimum, exact in any order), the order by (key, index) (core/host_sort64.mojo; on the device
core/device_sort64.mojo, the same order) and its unique-key segments, one table row per unit, the blocked scans one
chunk per unit with their chunk-order offsets as one unit, the cumulative incidence and the variance terms one row per
unit with survival/scan.mojo's fixed-order prefixes (`dev_seg_scan` on the device), one output time per unit. No
module state.
"""
from std.memory import bitcast, unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, dadd, dsub, dmul, ddiv, dexp, dlog, dsqrt, dlt, dle, dgt, dge, deq, dneg,
    dfrom_int, dto_int,
)
from survival.common import F64P, tasks_for, segments, normal_quantile, SURV_SCAN_CHUNK, scan_chunks, mul
from survival.scan import I8P, seg_scan
from survival.w64 import WP64, IP32, wp, ip, w_last_at_or_before
from survival.km import KmTable
from survival.km_words import km_log_term
from survx.common import as_i32 as _as_i32  # lane dedup-core: the one body

#: the event-table columns of `aj_table_rows` (time, removed, observed, observed_k, censored, entrance, at_risk)
comptime AJ_TABLE_COLUMNS = 7

#: the work columns of the variance pass (a, F a, F^2 a, b, c, F c)
comptime AJ_VAR_COLUMNS = 6

#: the chunk of the smallest-duration minimum (one unit each)
comptime AJ_MIN_CHUNK = 256


struct AjFit(Movable):
    """The fitted estimate: the event table, then the curve, its variance and band on the output timeline."""
    var table: KmTable
    var observed_k: List[Float64]
    var timeline: List[Float64]
    var cif: List[Float64]
    var variance: List[Float64]
    var lower: List[Float64]
    var upper: List[Float64]

    def __init__(out self):
        self.table = KmTable()
        self.observed_k = List[Float64]()
        self.timeline = List[Float64]()
        self.cif = List[Float64]()
        self.variance = List[Float64]()
        self.lower = List[Float64]()
        self.upper = List[Float64]()

    def allocate(mut self, t_count: Int, m: Int):
        self.table.times = List[Float64](length=t_count, fill=0.0)
        self.table.removed = List[Float64](length=t_count, fill=0.0)
        self.table.observed = List[Float64](length=t_count, fill=0.0)
        self.table.censored = List[Float64](length=t_count, fill=0.0)
        self.table.entrance = List[Float64](length=t_count, fill=0.0)
        self.table.at_risk = List[Float64](length=t_count, fill=0.0)
        self.observed_k = List[Float64](length=t_count, fill=0.0)
        self.timeline = List[Float64](length=max(m, 1), fill=0.0)
        self.cif = List[Float64](length=max(m, 1), fill=0.0)
        self.variance = List[Float64](length=max(m, 1), fill=0.0)
        self.lower = List[Float64](length=max(m, 1), fill=0.0)
        self.upper = List[Float64](length=max(m, 1), fill=0.0)


# ================================================================ the table bodies (both columns)


@always_inline
def aj_keys_body(i: Int, dur: WP64, entry: WP64, has_entry: Bool, n: Int, keys: WP64):
    """Subject i's keys: its duration, and its entry time when there are entry times."""
    keys[unsafe_offset=i] = dur[unsafe_offset=i]
    if has_entry:
        keys[unsafe_offset=n + i] = entry[unsafe_offset=i]


@always_inline
def aj_min_chunk_body(c: Int, dur: WP64, n: Int, part: WP64):
    """The smallest duration of chunk c (a minimum: exact in any order)."""
    var lo = c * AJ_MIN_CHUNK
    var hi = min(lo + AJ_MIN_CHUNK, n)
    var best = dur[unsafe_offset=lo]
    for i in range(lo, hi):  # small-loop(one chunk's durations)
        if dlt(dur[unsafe_offset=i], best):
            best = dur[unsafe_offset=i]
    part[unsafe_offset=c] = best


@always_inline
def aj_base_body(part: WP64, chunks: Int, keys: WP64, n: Int):
    """The base key min(0, the smallest duration) at keys[n] (survival/km.mojo: the row whose entrance is every
    subject when there are no entry times)."""
    var base = D64_ZERO
    for c in range(chunks):  # small-loop(the minimum's chunks, chunk order)
        if dlt(part[unsafe_offset=c], base):
            base = part[unsafe_offset=c]
    keys[unsafe_offset=n] = base


@always_inline
def aj_rows_body(s: Int, ids: IP32, starts: IP32, keys: WP64, n: Int, has_entry: Bool, wt: WP64, codes: WP64,
                 cause: D64, tp: WP64, rp: WP64, op: WP64, kp: WP64, cp: WP64, ep: WP64, base_seg: IP32):
    """Table row s: its time, the weight removed, observed (any cause), observed of the cause, censored (the whole
    part of removed less observed, km's rule) and entering; the base key's row is marked."""
    var removed = D64_ZERO
    var observed = D64_ZERO
    var observed_k = D64_ZERO
    var entrance = D64_ZERO
    for j in range(Int(starts[unsafe_offset=s]), Int(starts[unsafe_offset=s + 1])):  # the row's keys, ascending (key, index)
        var k = Int(ids[unsafe_offset=j])
        if k < n:
            var w = wt[unsafe_offset=k]
            removed = dadd(removed, w)
            if not deq(codes[unsafe_offset=k], D64_ZERO):
                observed = dadd(observed, w)
            if deq(codes[unsafe_offset=k], cause):
                observed_k = dadd(observed_k, w)
        elif has_entry:
            entrance = dadd(entrance, wt[unsafe_offset=k - n])
        else:
            base_seg[unsafe_offset=0] = Int32(s)
    tp[unsafe_offset=s] = keys[unsafe_offset=Int(ids[unsafe_offset=Int(starts[unsafe_offset=s])])]
    rp[unsafe_offset=s] = removed
    op[unsafe_offset=s] = observed
    kp[unsafe_offset=s] = observed_k
    cp[unsafe_offset=s] = dfrom_int(dto_int(dsub(removed, observed)))
    ep[unsafe_offset=s] = entrance


@always_inline
def aj_removed_part_body(c: Int, s_count: Int, rp: WP64, tots: WP64):
    var acc = D64_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
        acc = dadd(acc, rp[unsafe_offset=s])
    tots[unsafe_offset=2 * c + 1] = acc


@always_inline
def aj_base_entrance_body(nc: Int, tots: WP64, ep: WP64, base_seg: IP32):
    """Without entry times: the base row's entrance is the total removed weight, summed in chunk order."""
    var total = D64_ZERO
    for c in range(nc):  # small-loop(the scan chunks, chunk order)
        total = dadd(total, tots[unsafe_offset=2 * c + 1])
    ep[unsafe_offset=Int(base_seg[unsafe_offset=0])] = total


@always_inline
def aj_entrance_part_body(c: Int, s_count: Int, ep: WP64, tots: WP64):
    var acc = D64_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
        acc = dadd(acc, ep[unsafe_offset=s])
    tots[unsafe_offset=2 * c] = acc


@always_inline
def aj_offsets_body(nc: Int, tots: WP64, offs: WP64):
    """Each chunk's entered and left offsets, in chunk order."""
    var e_off = D64_ZERO
    var l_off = D64_ZERO
    for c in range(nc):  # small-loop(the scan chunks, chunk order)
        offs[unsafe_offset=2 * c] = e_off
        offs[unsafe_offset=2 * c + 1] = l_off
        e_off = dadd(e_off, tots[unsafe_offset=2 * c])
        l_off = dadd(l_off, tots[unsafe_offset=2 * c + 1])


@always_inline
def aj_risk_body(c: Int, s_count: Int, rp: WP64, ep: WP64, offs: WP64, arp: WP64):
    """Chunk c's at-risk weights: entered so far less left so far."""
    var entered = offs[unsafe_offset=2 * c]
    var left = offs[unsafe_offset=2 * c + 1]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
        entered = dadd(entered, ep[unsafe_offset=s])
        arp[unsafe_offset=s] = dsub(entered, left)
        left = dadd(left, rp[unsafe_offset=s])


@always_inline
def aj_km_terms_body(c: Int, s_count: Int, obp: WP64, atp: WP64, enp: WP64, ltp: WP64, lsum: WP64,
                     first_dead: IP32):
    """Chunk c's Kaplan-Meier log terms log((n - d) / n), their sum and the chunk's first row that empties the
    risk set (survival/km.mojo `km_fit`)."""
    var acc = D64_ZERO
    first_dead[unsafe_offset=c] = Int32(s_count)
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
        ltp[unsafe_offset=s] = D64_ZERO
        var d = obp[unsafe_offset=s]
        if dgt(d, D64_ZERO):
            var at = dsub(atp[unsafe_offset=s], enp[unsafe_offset=s]) if s > 0 else atp[unsafe_offset=s]
            var emptied = False
            ltp[unsafe_offset=s] = km_log_term(at, d, emptied)
            acc = dadd(acc, ltp[unsafe_offset=s])
            if emptied and Int(first_dead[unsafe_offset=c]) == s_count:
                first_dead[unsafe_offset=c] = Int32(s)
    lsum[unsafe_offset=c] = acc


@always_inline
def aj_km_offsets_body(nc: Int, s_count: Int, lsum: WP64, first_dead: IP32, loffs: WP64, dead: IP32):
    """The first row that empties the risk set and each chunk's log offset, in chunk order."""
    var dead_at = s_count
    var l_off = D64_ZERO
    for c in range(nc):  # small-loop(the scan chunks, chunk order)
        if Int(first_dead[unsafe_offset=c]) < dead_at:
            dead_at = Int(first_dead[unsafe_offset=c])
        loffs[unsafe_offset=c] = l_off
        l_off = dadd(l_off, lsum[unsafe_offset=c])
    dead[unsafe_offset=0] = Int32(dead_at)


@always_inline
def aj_km_scan_body(c: Int, s_count: Int, dead: IP32, obp: WP64, ltp: WP64, loffs: WP64, rsp: WP64):
    """Chunk c's curve S = exp(the running log sum); 0 from the first row that empties the risk set."""
    var log_s = loffs[unsafe_offset=c]
    var dead_at = Int(dead[unsafe_offset=0])
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
        if dgt(obp[unsafe_offset=s], D64_ZERO):
            log_s = dadd(log_s, ltp[unsafe_offset=s])
        rsp[unsafe_offset=s] = D64_ZERO if s >= dead_at else dexp(log_s)


# ================================================================ the estimate bodies (both columns)


@always_inline
def aj_population(s: Int, at_risk: WP64, entrance: WP64) -> D64:
    """Row s's population: its at-risk weight less its entrants, except on the first row (survival/km.mojo
    `km_fit`, lifelines utils/__init__.py:873-881)."""
    return dsub(at_risk[unsafe_offset=s], entrance[unsafe_offset=s] if s > 0 else D64_ZERO)


@always_inline
def aj_increment_body(s: Int, at_risk: WP64, entrance: WP64, obs_k: WP64, surv: WP64, dst: WP64):
    """Row s's term of the cumulative incidence: S(t_{s-1}) k_s / n_s (0 when n_s <= 0)."""
    var nn = aj_population(s, at_risk, entrance)
    var lag = surv[unsafe_offset=s - 1] if s > 0 else D64_ONE
    if dgt(nn, D64_ZERO) and not deq(obs_k[unsafe_offset=s], D64_ZERO):
        dst[unsafe_offset=s] = dmul(lag, ddiv(obs_k[unsafe_offset=s], nn))
    else:
        dst[unsafe_offset=s] = D64_ZERO


@always_inline
def aj_var_terms_body(s: Int, at_risk: WP64, entrance: WP64, obs: WP64, obs_k: WP64, surv: WP64, cif: WP64,
                      dst: WP64):
    """Row s's six variance factors (module docstring THE VARIANCE): a, F a, F^2 a, b, c, F c."""
    var nn = aj_population(s, at_risk, entrance)
    var d = obs[unsafe_offset=s]
    var k = obs_k[unsafe_offset=s]
    var lag = surv[unsafe_offset=s - 1] if s > 0 else D64_ONE
    var f = cif[unsafe_offset=s]
    var a = D64_ZERO
    var b = D64_ZERO
    var c = D64_ZERO
    if dgt(nn, D64_ZERO):
        if dgt(nn, d) and not deq(d, D64_ZERO):
            a = ddiv(d, dmul(nn, dsub(nn, d)))
        if not deq(k, D64_ZERO):
            var n2 = dmul(nn, nn)
            b = ddiv(dmul(dmul(lag, lag), dmul(k, dsub(nn, k))), dmul(n2, nn))
            c = ddiv(dmul(lag, k), n2)
    var row = s * AJ_VAR_COLUMNS
    dst[unsafe_offset=row] = a
    dst[unsafe_offset=row + 1] = dmul(f, a)
    dst[unsafe_offset=row + 2] = dmul(f, dmul(f, a))
    dst[unsafe_offset=row + 3] = b
    dst[unsafe_offset=row + 4] = c
    dst[unsafe_offset=row + 5] = dmul(f, c)


@always_inline
def aj_variance_at(f: D64, sums: WP64, s: Int) -> D64:
    """Var F(t_s) from the six prefix sums of row s (module docstring), the terms added left to right."""
    var row = s * AJ_VAR_COLUMNS
    var v = dadd(dadd(dsub(dmul(f, dmul(f, sums[unsafe_offset=row])), dmul(D64_TWO, dmul(f, sums[unsafe_offset=row + 1]))), sums[unsafe_offset=row + 2]),
                 sums[unsafe_offset=row + 3])
    v = dadd(dsub(v, dmul(D64_TWO, dmul(f, sums[unsafe_offset=row + 4]))), dmul(D64_TWO, sums[unsafe_offset=row + 5]))
    if not dgt(v, D64_ZERO):
        return D64_ZERO  # PINNED: rounding below 0 (or an exact 0) is 0
    return v


@always_inline
def aj_out_body(j: Int, given: Bool, timeline: WP64, ttp: WP64, t_count: Int, rfp: WP64, wkp: WP64, z: D64,
                otp: WP64, ofp: WP64, ovp: WP64, olp: WP64, oup: WP64):
    """Output time j: the time, F, Var F and the log(-log) band (module docstring THE BAND)."""
    var t = timeline[unsafe_offset=j] if given else ttp[unsafe_offset=j]
    var at = j if not given else w_last_at_or_before(ttp, t_count, t)
    var f = D64_ZERO
    var v = D64_ZERO
    if at >= 0:
        f = rfp[unsafe_offset=at]
        v = aj_variance_at(f, wkp, at)
    otp[unsafe_offset=j] = t
    ofp[unsafe_offset=j] = f
    ovp[unsafe_offset=j] = v
    if not (dgt(f, D64_ZERO) and dlt(f, D64_ONE) and dgt(v, D64_ZERO)):
        olp[unsafe_offset=j] = f
        oup[unsafe_offset=j] = f
        return
    var lf = dlog(f)
    var r = ddiv(dmul(z, dsqrt(v)), dmul(f, lf))  # < 0
    olp[unsafe_offset=j] = dexp(dmul(dexp(dneg(r)), lf))
    oup[unsafe_offset=j] = dexp(dmul(dexp(r), lf))


# ================================================================ the host column


# _as_i32: deleted by lane dedup-core (2026-12-10); the one body is survx/common.mojo `as_i32`, imported as `_as_i32`.


def aj_fit(dur: F64P, codes: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool, cause: Float64, timeline: F64P,
           n_timeline: Int, alpha: Float64) -> AjFit:
    """The Aalen-Johansen estimate of the cause `cause` from durations `dur`, event codes `codes` (0 censored, k the
    cause), weights `wt` and entry times (when `has_entry`); on the table times when `n_timeline` is 0, else on the
    caller's ascending `timeline`. The host column of survx/aj.mojo's bodies."""
    var dw = wp(Int(dur))
    var cw = wp(Int(codes))
    var ww = wp(Int(wt))
    var ew = wp(Int(entry))
    var cause_w = bitcast[DType.uint64](cause)
    # the keys (and the base key without entry times)
    var ne = n if has_entry else 1
    var mk = n + ne
    var keys = List[Float64](length=mk, fill=0.0)
    var kw = wp(Int(keys.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def fill(unit: Int) {imm chunk, imm n, imm dw, imm ew, imm has_entry, imm kw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            aj_keys_body(i, dw, ew, has_entry, n, kw)

    host_parallelize(fill, units)
    if not has_entry:
        var mchunks = (n + AJ_MIN_CHUNK - 1) // AJ_MIN_CHUNK
        var part = List[Float64](length=max(mchunks, 1), fill=0.0)
        var pw = wp(Int(part.unsafe_ptr()))

        def low(c: Int) {imm dw, imm n, imm pw}:
            aj_min_chunk_body(c, dw, n, pw)

        host_parallelize(low, mchunks, 2 * n)
        aj_base_body(pw, mchunks, kw, n)
        _ = len(part)
    # the order by (key, index) and its unique-key rows
    var kp = F64P(unsafe_from_address=Int(keys.unsafe_ptr()))
    var sorted_ids = host_sort_ids64(kp, mk)
    var seg = segments(kp, sorted_ids)
    var t_count = len(seg) - 1
    var ids = _as_i32(sorted_ids)
    var starts = _as_i32(seg)
    var m = t_count if n_timeline == 0 else n_timeline
    var fit = AjFit()
    fit.allocate(t_count, m)
    var tp = wp(Int(fit.table.times.unsafe_ptr()))
    var rp = wp(Int(fit.table.removed.unsafe_ptr()))
    var obp = wp(Int(fit.table.observed.unsafe_ptr()))
    var okp = wp(Int(fit.observed_k.unsafe_ptr()))
    var cp = wp(Int(fit.table.censored.unsafe_ptr()))
    var enp = wp(Int(fit.table.entrance.unsafe_ptr()))
    var atp = wp(Int(fit.table.at_risk.unsafe_ptr()))
    var base_seg = List[Int32](length=1, fill=Int32(0))
    var bsw = ip(Int(base_seg.unsafe_ptr()))
    var idw = ip(Int(ids.unsafe_ptr()))
    var stw = ip(Int(starts.unsafe_ptr()))
    # (the work of every split here is counted as survival/km.mojo's is: a word is the host's own binary64 value)
    var s_units = tasks_for(t_count, 12 * mk)  # a key: its index, its weight and code, three sums
    var s_chunk = host_predict_chunk(t_count, s_units)

    def rows(unit: Int) {imm s_chunk, imm t_count, imm idw, imm stw, imm kw, imm n, imm has_entry, imm ww, imm cw,
                         imm cause_w, imm tp, imm rp, imm obp, imm okp, imm cp, imm enp, imm bsw}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, t_count)):  # this task's table rows
            aj_rows_body(s, idw, stw, kw, n, has_entry, ww, cw, cause_w, tp, rp, obp, okp, cp, enp, bsw)

    host_parallelize(rows, s_units)
    # the at-risk weights: km's blocked scan
    var nc = scan_chunks(t_count)
    var tots = List[Float64](length=2 * nc, fill=0.0)
    var offs = List[Float64](length=2 * nc, fill=0.0)
    var tsw = wp(Int(tots.unsafe_ptr()))
    var osw = wp(Int(offs.unsafe_ptr()))

    def removed_part(c: Int) {imm t_count, imm rp, imm tsw}:
        aj_removed_part_body(c, t_count, rp, tsw)

    host_parallelize(removed_part, nc, 2 * t_count)
    if not has_entry:
        aj_base_entrance_body(nc, tsw, enp, bsw)

    def entrance_part(c: Int) {imm t_count, imm enp, imm tsw}:
        aj_entrance_part_body(c, t_count, enp, tsw)

    host_parallelize(entrance_part, nc, 2 * t_count)
    aj_offsets_body(nc, tsw, osw)

    def risk(c: Int) {imm t_count, imm rp, imm enp, imm osw, imm atp}:
        aj_risk_body(c, t_count, rp, enp, osw, atp)

    host_parallelize(risk, nc, 8 * t_count)
    # the all-cause curve on the table rows
    var lt = List[Float64](length=max(t_count, 1), fill=0.0)
    var row_s = List[Float64](length=max(t_count, 1), fill=0.0)
    var lsum = List[Float64](length=nc, fill=0.0)
    var loffs = List[Float64](length=nc, fill=0.0)
    var first_dead = List[Int32](length=nc, fill=Int32(0))
    var dead = List[Int32](length=1, fill=Int32(0))
    var ltw = wp(Int(lt.unsafe_ptr()))
    var rsw = wp(Int(row_s.unsafe_ptr()))
    var lsw = wp(Int(lsum.unsafe_ptr()))
    var low_ = wp(Int(loffs.unsafe_ptr()))
    var fdw = ip(Int(first_dead.unsafe_ptr()))
    var ddw = ip(Int(dead.unsafe_ptr()))

    def km_terms(c: Int) {imm t_count, imm obp, imm atp, imm enp, imm ltw, imm lsw, imm fdw}:
        aj_km_terms_body(c, t_count, obp, atp, enp, ltw, lsw, fdw)

    host_parallelize(km_terms, nc, 80 * t_count)  # two logarithms and the sums
    aj_km_offsets_body(nc, t_count, lsw, fdw, low_, ddw)

    def km_scan(c: Int) {imm t_count, imm ddw, imm obp, imm ltw, imm low_, imm rsw}:
        aj_km_scan_body(c, t_count, ddw, obp, ltw, low_, rsw)

    host_parallelize(km_scan, nc, 40 * t_count)  # an exponential and a sum
    # the cumulative incidence on the table rows: one term per row, then the fixed-order prefix
    var row_f = List[Float64](length=max(t_count, 1), fill=0.0)
    var rfw = wp(Int(row_f.unsafe_ptr()))
    var r_units = tasks_for(t_count, t_count * 32)  # the increments' division, the variance terms' three and products
    var r_chunk = host_predict_chunk(t_count, r_units)

    def incs(unit: Int) {imm r_chunk, imm t_count, imm atp, imm enp, imm okp, imm rsw, imm rfw}:
        for s in range(unit * r_chunk, min((unit + 1) * r_chunk, t_count)):  # this task's table rows
            aj_increment_body(s, atp, enp, okp, rsw, rfw)

    host_parallelize(incs, r_units)
    var first = List[Int8](length=max(t_count, 1), fill=Int8(0))
    first[0] = Int8(1)
    var fp8 = I8P(unsafe_from_address=Int(first.unsafe_ptr()))
    seg_scan(F64P(unsafe_from_address=Int(row_f.unsafe_ptr())), t_count, 1, 0, 1, fp8)
    # the variance's six prefix sums
    var work = List[Float64](length=max(t_count, 1) * AJ_VAR_COLUMNS, fill=0.0)
    var wkw = wp(Int(work.unsafe_ptr()))

    def var_terms(unit: Int) {imm r_chunk, imm t_count, imm atp, imm enp, imm obp, imm okp, imm rsw, imm rfw,
                              imm wkw}:
        for s in range(unit * r_chunk, min((unit + 1) * r_chunk, t_count)):  # this task's table rows
            aj_var_terms_body(s, atp, enp, obp, okp, rsw, rfw, wkw)

    host_parallelize(var_terms, r_units)
    seg_scan(F64P(unsafe_from_address=Int(work.unsafe_ptr())), t_count, AJ_VAR_COLUMNS, 0, AJ_VAR_COLUMNS, fp8)
    # the output timeline: the table's times, or the caller's read as a right-continuous step (0 before the first)
    var given = n_timeline > 0
    # w95-census-c (2026-12-14): the product pinned on both columns (census sites aj_fit / aj_fit_device 1/0)
    var z = bitcast[DType.uint64](normal_quantile(1.0 - mul(0.5, alpha)))
    var tlw = wp(Int(timeline))
    var otw = wp(Int(fit.timeline.unsafe_ptr()))
    var ofw = wp(Int(fit.cif.unsafe_ptr()))
    var ovw = wp(Int(fit.variance.unsafe_ptr()))
    var olw = wp(Int(fit.lower.unsafe_ptr()))
    var ouw = wp(Int(fit.upper.unsafe_ptr()))
    var o_units = tasks_for(m, m * 224)  # the band: a logarithm, four exponentials, a root, a division; the variance
    var o_chunk = host_predict_chunk(m, o_units)

    def read(unit: Int) {imm o_chunk, imm m, imm given, imm tlw, imm tp, imm t_count, imm rfw, imm wkw, imm z,
                         imm otw, imm ofw, imm ovw, imm olw, imm ouw}:
        for j in range(unit * o_chunk, min((unit + 1) * o_chunk, m)):  # this task's output times
            aj_out_body(j, given, tlw, tp, t_count, rfw, wkw, z, otw, ofw, ovw, olw, ouw)

    host_parallelize(read, o_units)
    _ = len(keys)
    _ = len(ids)
    _ = len(starts)
    _ = len(base_seg)
    _ = len(tots)
    _ = len(offs)
    _ = len(lt)
    _ = len(row_s)
    _ = len(lsum)
    _ = len(loffs)
    _ = len(first_dead)
    _ = len(dead)
    _ = len(row_f)
    _ = len(first)
    _ = len(work)
    return fit^


def aj_table_rows(fit: AjFit) -> List[Float64]:
    """The event table as T x AJ_TABLE_COLUMNS rows: time, removed, observed (any cause), observed of the cause,
    censored, entrance, at risk; each row one task unit (a copy for the published `event_table_`)."""
    var t_count = fit.table.count()
    var out = List[Float64](length=max(t_count, 1) * AJ_TABLE_COLUMNS, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var tp = F64P(unsafe_from_address=Int(fit.table.times.unsafe_ptr()))
    var rp = F64P(unsafe_from_address=Int(fit.table.removed.unsafe_ptr()))
    var bp = F64P(unsafe_from_address=Int(fit.table.observed.unsafe_ptr()))
    var kp = F64P(unsafe_from_address=Int(fit.observed_k.unsafe_ptr()))
    var cp = F64P(unsafe_from_address=Int(fit.table.censored.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(fit.table.entrance.unsafe_ptr()))
    var ap = F64P(unsafe_from_address=Int(fit.table.at_risk.unsafe_ptr()))
    var units = tasks_for(t_count, t_count * AJ_TABLE_COLUMNS)
    var chunk = host_predict_chunk(t_count, units)

    def copy_rows(unit: Int) {imm chunk, imm t_count, imm op, imm tp, imm rp, imm bp, imm kp, imm cp, imm ep, imm ap}:
        for s in range(unit * chunk, min((unit + 1) * chunk, t_count)):  # this task's rows
            var r = s * AJ_TABLE_COLUMNS
            op[unsafe_offset=r] = tp[unsafe_offset=s]
            op[unsafe_offset=r + 1] = rp[unsafe_offset=s]
            op[unsafe_offset=r + 2] = bp[unsafe_offset=s]
            op[unsafe_offset=r + 3] = kp[unsafe_offset=s]
            op[unsafe_offset=r + 4] = cp[unsafe_offset=s]
            op[unsafe_offset=r + 5] = ep[unsafe_offset=s]
            op[unsafe_offset=r + 6] = ap[unsafe_offset=s]

    host_parallelize(copy_rows, units)
    return out^


def aj_band_rows(fit: AjFit) -> List[Float64]:
    """The band as m x 2 rows (lower, upper) on the output timeline, each time one task unit."""
    var m = len(fit.timeline)
    var out = List[Float64](length=max(2 * m, 1), fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var lp = F64P(unsafe_from_address=Int(fit.lower.unsafe_ptr()))
    var up = F64P(unsafe_from_address=Int(fit.upper.unsafe_ptr()))
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def copy_rows(unit: Int) {imm chunk, imm m, imm op, imm lp, imm up}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's times
            op[unsafe_offset=2 * j] = lp[unsafe_offset=j]
            op[unsafe_offset=2 * j + 1] = up[unsafe_offset=j]

    host_parallelize(copy_rows, units)
    return out^


# ================================================================ the fit request of the survx GPU image's table

#: The request words of an Aalen-Johansen fit run by `x_survx_native_api_v1` (the GPU image: survx/survx_device.mojo
#: `aj_fit_device`; the host column is the door's own `aj_fit`). The door owns every buffer: the seven table columns hold
#: n + max(n, 1) rows (the most keys there can be), the five output columns max(m, 1) words with m the caller's
#: timeline length or that same bound; the row count comes back in AJW_OSCALARS.
comptime RUN_AJ_FIT = 7
comptime AJW_OP = 0
comptime AJW_N = 1
comptime AJW_HAS_ENTRY = 2
comptime AJW_DUR = 3
comptime AJW_CODES = 4
comptime AJW_WT = 5
comptime AJW_ENTRY = 6
comptime AJW_CAUSE = 7  # a binary64 word
comptime AJW_TIMELINE = 8
comptime AJW_NT = 9
comptime AJW_ALPHA = 10  # a binary64 word
comptime AJW_TIMES = 11  # out: the table (seven columns)
comptime AJW_REMOVED = 12
comptime AJW_OBSERVED = 13
comptime AJW_OBSERVED_K = 14
comptime AJW_CENSORED = 15
comptime AJW_ENTRANCE = 16
comptime AJW_AT_RISK = 17
comptime AJW_OTIME = 18  # out: the output timeline (five columns)
comptime AJW_OCIF = 19
comptime AJW_OVAR = 20
comptime AJW_OLOWER = 21
comptime AJW_OUPPER = 22
comptime AJW_OSCALARS = 23  # out: the table's row count (one Int word)
comptime AJW_LEN = 24


# TOMBSTONE: `_put`, `aj_fit_run_host` and `aj_publish` (the host column of an AJ fit REQUEST, reached only through
# the host image's by-name `x_survx_run` mirror, which no door read: the door fits the host column in-image with
# `aj_fit`, bindings/survx_aj_door.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 5 with that mirror; code
# recoverable at b3f99d47dd.


def _take(src: List[Float64], mut dst: List[Float64], count: Int):
    """The first `count` words of a published column into a fit column (one copy, no host loop over the rows)."""
    if count > 0:
        unsafe_memcpy(dest=F64P(unsafe_from_address=Int(dst.unsafe_ptr())),
                      src=F64P(unsafe_from_address=Int(src.unsafe_ptr())), count=count)


def aj_read_back(cols: List[List[Float64]], t_count: Int, m: Int) -> AjFit:
    """The fit the GPU image published (the door's side): its twelve columns, cut to t_count and m words."""
    var fit = AjFit()
    fit.allocate(t_count, m)
    # lane audit-e-rest: one copy per column (was a host loop over the downloaded rows, tagged driver-loop)
    _take(cols[0], fit.table.times, t_count)
    _take(cols[1], fit.table.removed, t_count)
    _take(cols[2], fit.table.observed, t_count)
    _take(cols[3], fit.observed_k, t_count)
    _take(cols[4], fit.table.censored, t_count)
    _take(cols[5], fit.table.entrance, t_count)
    _take(cols[6], fit.table.at_risk, t_count)
    _take(cols[7], fit.timeline, m)
    _take(cols[8], fit.cif, m)
    _take(cols[9], fit.variance, m)
    _take(cols[10], fit.lower, m)
    _take(cols[11], fit.upper, m)
    return fit^
