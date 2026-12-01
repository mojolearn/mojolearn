# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Kaplan-Meier estimator (lane survival-1, 2026-11-29), as lifelines 0.30.3 `KaplanMeierFitter.fit` and
`lifelines.utils.survival_table_from_events` (checked against the source, lane api-gaps-tab).

THE EVENT TABLE. One row per unique time of the durations and of the entry times (left truncation; without entry
every subject enters at min(0, the smallest duration), lifelines' birth time): `removed` the weight of the subjects
whose duration is that time, `observed` the weight of those among them with an event (a flag counts as an event
when its integer part is non-zero, lifelines' `.astype(int)`), `censored` = the integer part of removed - observed,
`entrance` the weight entering at that time, and `at_risk` = the entrance up to and including the time minus the
removals strictly before it.

THE ESTIMATE. With n_u the row's population, its at-risk count less the subjects entering at that time (except on
the first row; lifelines utils/__init__.py:873-881, issue 497), log S(t) = sum over table rows u <= t of
log(n_u - d_u) - log(n_u) (rows with an event and n_u > 0; lifelines `_additive_estimate`), S = exp(log S); the
Greenwood sum V(t) = sum d_u / (floor(n_u) (floor(n_u) - d_u)) (kaplan_meier_fitter.py:537-540: the integer part of
the population; an infinite or undefined term adds nothing). A row where every subject of the population has the
event (n_u = d_u) makes S = 0 from there on. The curve is read on the output timeline (the table's times, or the
caller's sorted `timeline`) as a right-continuous step: the last table row at or before the time, S = 1 and V = 0
before the first.

CONFIDENCE BANDS at level 1 - alpha, z the normal quantile of 1 - alpha / 2, on the Greenwood variance:
  "log-log" (lifelines' exponential Greenwood, the default): v = log S < 0, lower = exp(-exp(log(-v) - z sqrt(V) / v)),
            upper = exp(-exp(log(-v) + z sqrt(V) / v));
  "log":    S exp(-z sqrt(V)) and S exp(z sqrt(V)), clipped to [0, 1];
  "plain":  S -+ z S sqrt(V) (Greenwood's standard error of S), clipped to [0, 1].
Where S = 1 the band is [1, 1]; where S = 0 it is [0, 0] (lifelines kaplan_meier_fitter.py:531: the same values,
its NaN at S = 1 filled with 1).

PARALLEL PLAN. The sort and the segment starts split across the cores (survival/common.mojo); every table row is
one task unit (its sums run over its own sorted rows, ascending); every output time is a unit of the timeline read
and of the band. The passes from row to row (the at-risk counts and the running log sum and Greenwood sum) are
prefix recurrences over the unique times, run as blocked scans in fixed chunks of times (survival/common.mojo THE
BLOCKED SCANS, lane devices-gaps-a): one rounding order on every machine, a table of one chunk folded as the single
ascending pass did.
"""
from std.math import inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import (
    F64P, mul, logd, expd, sqrtd, canon_nan, tasks_for, sort_ids, segments, last_at_or_before, first_at_or_below,
    normal_quantile, SURV_SCAN_CHUNK, scan_chunks,
)

comptime KM_CI_LOGLOG = 0
comptime KM_CI_LOG = 1
comptime KM_CI_PLAIN = 2

comptime KM_AT_SURVIVAL = 0
comptime KM_AT_CDF = 1
comptime KM_AT_PERCENTILE = 2
comptime KM_AT_RISK_COUNTS = 3


struct KmTable(Movable):
    """The event table, one entry per unique time, ascending."""
    var times: List[Float64]
    var removed: List[Float64]
    var observed: List[Float64]
    var censored: List[Float64]
    var entrance: List[Float64]
    var at_risk: List[Float64]

    def __init__(out self):
        self.times = List[Float64]()
        self.removed = List[Float64]()
        self.observed = List[Float64]()
        self.censored = List[Float64]()
        self.entrance = List[Float64]()
        self.at_risk = List[Float64]()

    def count(self) -> Int:
        return len(self.times)


struct KmFit(Movable):
    """The fitted curve on the output timeline and its medians."""
    var table: KmTable
    var timeline: List[Float64]
    var survival: List[Float64]
    var variance: List[Float64]
    var lower: List[Float64]
    var upper: List[Float64]
    var median: Float64
    var median_lower: Float64
    var median_upper: Float64

    def __init__(out self):
        self.table = KmTable()
        self.timeline = List[Float64]()
        self.survival = List[Float64]()
        self.variance = List[Float64]()
        self.lower = List[Float64]()
        self.upper = List[Float64]()
        self.median = 0.0
        self.median_lower = 0.0
        self.median_upper = 0.0


def km_event_table(dur: F64P, ev: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool) -> KmTable:
    """The event table of n subjects: durations `dur`, event flags `ev` (non-zero: the event was observed), weights
    `wt` and, when `has_entry`, entry times `entry` (each at most its duration; the door refuses others)."""
    var table = KmTable()
    if n < 1:
        return table^
    var ne = n if has_entry else 1
    var m = n + ne
    # the keys: the n durations, then the n entry times (or the one common birth time)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var base = 0.0
    if not has_entry:
        # the smallest duration: one exact minimum per task, then over the tasks (order-free)
        var lows = List[Float64](length=units, fill=0.0)
        var lp = F64P(unsafe_from_address=Int(lows.unsafe_ptr()))

        def low(unit: Int) {imm chunk, imm n, imm dur, imm lp}:
            var lo = unit * chunk
            var hi = min(lo + chunk, n)
            var best = dur[lo] if lo < hi else 0.0
            for i in range(lo, hi):  # this task's durations
                if dur[i] < best:
                    best = dur[i]
            lp[unit] = best

        host_parallelize(low, units)
        for u in range(units):  # small-loop(tasks: at most the core count)
            if lows[u] < base:
                base = lows[u]
        _ = len(lows)
    var keys = List[Float64](length=m, fill=base)
    var kp = F64P(unsafe_from_address=Int(keys.unsafe_ptr()))

    def fill(unit: Int) {imm chunk, imm n, imm kp, imm dur, imm entry, imm has_entry}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            kp[i] = dur[i]
            if has_entry:
                kp[n + i] = entry[i]

    host_parallelize(fill, units)
    var ids = sort_ids(kp, m)
    var starts = segments(kp, ids)
    var s_count = len(starts) - 1
    table.times = List[Float64](length=s_count, fill=0.0)
    table.removed = List[Float64](length=s_count, fill=0.0)
    table.observed = List[Float64](length=s_count, fill=0.0)
    table.censored = List[Float64](length=s_count, fill=0.0)
    table.entrance = List[Float64](length=s_count, fill=0.0)
    table.at_risk = List[Float64](length=s_count, fill=0.0)
    var tp = F64P(unsafe_from_address=Int(table.times.unsafe_ptr()))
    var rp = F64P(unsafe_from_address=Int(table.removed.unsafe_ptr()))
    var op = F64P(unsafe_from_address=Int(table.observed.unsafe_ptr()))
    var cp = F64P(unsafe_from_address=Int(table.censored.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(table.entrance.unsafe_ptr()))
    var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))
    var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(starts.unsafe_ptr()))
    # the one segment that holds the common birth time (no entry): its entrance is the whole weight
    var base_seg = List[Int](length=1, fill=-1)
    var bp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(base_seg.unsafe_ptr()))
    var s_units = tasks_for(s_count, m)
    var s_chunk = host_predict_chunk(s_count, s_units)

    def rows(unit: Int) {imm s_chunk, imm s_count, imm n, imm ip, imm sp, imm kp, imm tp, imm rp, imm op, imm cp,
                         imm ep, imm bp, imm wt, imm ev, imm has_entry}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's table rows
            var removed = 0.0
            var observed = 0.0
            var entrance = 0.0
            for j in range(sp[s], sp[s + 1]):  # the row's subjects, ascending (time, index)
                var k = ip[j]
                if k < n:
                    var w = wt[k]
                    removed += w
                    # lifelines utils/__init__.py:913 reads the KM flags with `.astype(int)` (0.5 is censored)
                    if ev[k] >= 1.0 or ev[k] <= -1.0:
                        observed += w
                elif has_entry:
                    entrance += wt[k - n]
                else:
                    bp[0] = s
            tp[s] = kp[ip[sp[s]]]
            rp[s] = removed
            op[s] = observed
            # utils/__init__.py:526: `(removed - observed).astype(int)` (truncated for fractional weights)
            cp[s] = Float64(Int(removed - observed))
            ep[s] = entrance

    host_parallelize(rows, s_units)
    # the at-risk recurrence as a blocked scan (survival/common.mojo THE BLOCKED SCANS; lane devices-gaps-a: was one
    # serial pass over the unique times)
    var nc = scan_chunks(s_count)
    var tots = List[Float64](length=2 * nc, fill=0.0)
    var offs = List[Float64](length=2 * nc, fill=0.0)
    var tsp = F64P(unsafe_from_address=Int(tots.unsafe_ptr()))
    var osp = F64P(unsafe_from_address=Int(offs.unsafe_ptr()))
    var arp = F64P(unsafe_from_address=Int(table.at_risk.unsafe_ptr()))

    def removed_part(c: Int) {imm s_count, imm rp, imm tsp}:
        var acc = 0.0
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
            acc += rp[s]
        tsp[2 * c + 1] = acc

    host_parallelize(removed_part, nc)
    if not has_entry:
        # the whole weight: the chunks' removals in chunk order
        var total = 0.0
        for c in range(nc):  # driver-loop: over the scan chunks (s_count / SURV_SCAN_CHUNK)
            total += tots[2 * c + 1]
        table.entrance[base_seg[0]] = total

    def entrance_part(c: Int) {imm s_count, imm ep, imm tsp}:
        var acc = 0.0
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
            acc += ep[s]
        tsp[2 * c] = acc

    host_parallelize(entrance_part, nc)
    var e_off = 0.0
    var l_off = 0.0
    for c in range(nc):  # driver-loop: over the scan chunks (each chunk's offsets, chunk order)
        offs[2 * c] = e_off
        offs[2 * c + 1] = l_off
        e_off += tots[2 * c]
        l_off += tots[2 * c + 1]

    def risk_scan(c: Int) {imm s_count, imm rp, imm ep, imm osp, imm arp}:
        var entered = osp[2 * c]
        var left = osp[2 * c + 1]
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
            entered += ep[s]
            arp[s] = entered - left
            left += rp[s]

    host_parallelize(risk_scan, nc)
    _ = len(tots)
    _ = len(offs)
    _ = len(keys)
    _ = len(ids)
    _ = len(starts)
    _ = len(base_seg)
    return table^


def km_fit(dur: F64P, ev: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool, timeline: F64P, n_timeline: Int,
           alpha: Float64, ci: Int) -> KmFit:
    """The estimate, its Greenwood variance and band on the output timeline (the table's times when
    `n_timeline` is 0, else the caller's ascending timeline), and the median of the curve and of the two band
    curves (+inf where the curve never reaches 0.5)."""
    var fit = KmFit()
    fit.table = km_event_table(dur, ev, wt, entry, n, has_entry)
    var s_count = fit.table.count()
    # the estimate on the table rows
    var row_s = List[Float64](length=s_count, fill=1.0)
    var row_v = List[Float64](length=s_count, fill=0.0)
    # the running log sum and Greenwood sum as a blocked scan (survival/common.mojo THE BLOCKED SCANS; lane
    # devices-gaps-a: was one serial pass): each row's two terms under api-gaps-tab's lifelines rules (merge-wave-11
    # carried them from the serial pass into this form), the first row whose events take its whole population (from
    # it on the curve is 0; the Greenwood sum goes on, an infinite term adding nothing), then the chunks' scans from
    # their offsets. A row adds a log term only when it has events and a positive population with survivors, and a
    # Greenwood term only when that term is finite: the serial pass's additions, in the same ascending order.
    var nc = scan_chunks(s_count)
    var lt = List[Float64](length=s_count, fill=0.0)
    var gt = List[Float64](length=s_count, fill=0.0)
    var tots = List[Float64](length=2 * nc, fill=0.0)
    var first_dead = List[Int](length=nc, fill=s_count)
    var obp = F64P(unsafe_from_address=Int(fit.table.observed.unsafe_ptr()))
    var atp = F64P(unsafe_from_address=Int(fit.table.at_risk.unsafe_ptr()))
    var enp = F64P(unsafe_from_address=Int(fit.table.entrance.unsafe_ptr()))
    var ltp = F64P(unsafe_from_address=Int(lt.unsafe_ptr()))
    var gtp = F64P(unsafe_from_address=Int(gt.unsafe_ptr()))
    var tsp = F64P(unsafe_from_address=Int(tots.unsafe_ptr()))
    var fdp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(first_dead.unsafe_ptr()))

    def terms(c: Int) {imm s_count, imm obp, imm atp, imm enp, imm ltp, imm gtp, imm tsp, imm fdp}:
        var lsum = 0.0
        var gsum = 0.0
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
            var d = obp[s]
            if d > 0.0:
                # lifelines 0.30.3 utils/__init__.py:873-881: the population of a row is its at-risk count less the
                # subjects entering at that time (except the first row, whose entrants precede its deaths)
                var at = atp[s] - (enp[s] if s > 0 else 0.0)
                var rest = at - d
                if at > 0.0:
                    if rest > 0.0:
                        ltp[s] = logd(rest) - logd(at)
                        lsum += ltp[s]
                    elif rest == 0.0 and fdp[c] == s_count:
                        fdp[c] = s
                # kaplan_meier_fitter.py:537-540: d / (n (n - d)) on the integer part of n, an infinite term read
                # as 0 and an undefined one skipped (NaN skipped by the cumulative sum, then forward-filled)
                var whole = Float64(Int(at)) if at >= 0.0 else at
                var term = d / mul(whole, whole - d)
                if term == term and abs(term) < inf[DType.float64]():
                    gtp[s] = term
                    gsum += term
        tsp[2 * c] = lsum
        tsp[2 * c + 1] = gsum

    host_parallelize(terms, nc)
    var dead_at = s_count
    var l_offs = List[Float64](length=nc, fill=0.0)
    var g_offs = List[Float64](length=nc, fill=0.0)
    var l_off = 0.0
    var g_off = 0.0
    for c in range(nc):  # driver-loop: over the scan chunks (the first dead row, each chunk's offsets, chunk order)
        if first_dead[c] < dead_at:
            dead_at = first_dead[c]
        l_offs[c] = l_off
        g_offs[c] = g_off
        l_off += tots[2 * c]
        g_off += tots[2 * c + 1]
    var lop = F64P(unsafe_from_address=Int(l_offs.unsafe_ptr()))
    var gop = F64P(unsafe_from_address=Int(g_offs.unsafe_ptr()))
    var rsp0 = F64P(unsafe_from_address=Int(row_s.unsafe_ptr()))
    var rvp0 = F64P(unsafe_from_address=Int(row_v.unsafe_ptr()))

    def scan(c: Int) {imm s_count, imm dead_at, imm obp, imm ltp, imm gtp, imm lop, imm gop, imm rsp0, imm rvp0}:
        var log_s = lop[c]
        var green = gop[c]
        for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's rows, ascending
            if obp[s] > 0.0:
                log_s += ltp[s]
                green += gtp[s]
            rsp0[s] = 0.0 if s >= dead_at else expd(log_s)
            rvp0[s] = green

    host_parallelize(scan, nc)
    _ = len(lt)
    _ = len(gt)
    _ = len(tots)
    _ = len(first_dead)
    _ = len(l_offs)
    _ = len(g_offs)
    var m = s_count if n_timeline == 0 else n_timeline
    fit.timeline = List[Float64](length=m, fill=0.0)
    fit.survival = List[Float64](length=m, fill=1.0)
    fit.variance = List[Float64](length=m, fill=0.0)
    fit.lower = List[Float64](length=m, fill=1.0)
    fit.upper = List[Float64](length=m, fill=1.0)
    var z = normal_quantile(1.0 - 0.5 * alpha)
    var ttp = F64P(unsafe_from_address=Int(fit.table.times.unsafe_ptr()))
    var rsp = F64P(unsafe_from_address=Int(row_s.unsafe_ptr()))
    var rvp = F64P(unsafe_from_address=Int(row_v.unsafe_ptr()))
    var otp = F64P(unsafe_from_address=Int(fit.timeline.unsafe_ptr()))
    var osp = F64P(unsafe_from_address=Int(fit.survival.unsafe_ptr()))
    var ovp = F64P(unsafe_from_address=Int(fit.variance.unsafe_ptr()))
    var olp = F64P(unsafe_from_address=Int(fit.lower.unsafe_ptr()))
    var oup = F64P(unsafe_from_address=Int(fit.upper.unsafe_ptr()))
    var given = n_timeline > 0
    var units = tasks_for(m, m * 8)
    var chunk = host_predict_chunk(m, units)

    def read(unit: Int) {imm chunk, imm m, imm given, imm timeline, imm ttp, imm rsp, imm rvp, imm s_count, imm otp,
                         imm osp, imm ovp, imm olp, imm oup, imm z, imm ci}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's output times
            var t = timeline[j] if given else ttp[j]
            var at = j if not given else last_at_or_before(ttp, s_count, t)
            var sv = 1.0
            var vv = 0.0
            if at >= 0:
                sv = rsp[at]
                vv = rvp[at]
            otp[j] = t
            osp[j] = sv
            ovp[j] = vv
            var band = km_band(sv, vv, z, ci)
            olp[j] = band[0]
            oup[j] = band[1]

    host_parallelize(read, units)
    fit.median = km_quantile_time(otp, osp, m, 0.5)
    fit.median_lower = km_quantile_time(otp, olp, m, 0.5)
    fit.median_upper = km_quantile_time(otp, oup, m, 0.5)
    _ = len(row_s)
    _ = len(row_v)
    return fit^


@always_inline
def km_band(sv: Float64, vv: Float64, z: Float64, ci: Int) -> Tuple[Float64, Float64]:
    """(lower, upper) of the band at survival `sv`, Greenwood variance `vv` (module docstring). A negative Greenwood
    sum (fractional weights: lifelines' integer part of the population) has no standard error: the band is NaN where
    lifelines' is, always the one NaN word (survival/common.mojo `canon_nan`; lane diverge-survival-1, 2026-12-01:
    the x86-64 and arm64 hosts wrote two NaN words, so fn-survival-km's weighted parts differed between them)."""
    if sv >= 1.0:
        return (1.0, 1.0)
    if sv <= 0.0:
        return (0.0, 0.0)
    var se = sqrtd(vv)
    if ci == KM_CI_LOGLOG:
        var v = logd(sv)
        var a = logd(0.0 - v)
        var shift = mul(z, se) / v  # negative: v = log S < 0
        return (canon_nan(expd(0.0 - expd(a - shift))), canon_nan(expd(0.0 - expd(a + shift))))
    if ci == KM_CI_LOG:
        var up = mul(sv, expd(mul(z, se)))
        return (canon_nan(mul(sv, expd(0.0 - mul(z, se)))), up if up < 1.0 else 1.0)
    var half = mul(mul(z, sv), se)
    var lo = sv - half
    var hi = sv + half
    return (lo if lo > 0.0 else 0.0, hi if hi < 1.0 else 1.0)


def km_quantile_time(times: F64P, curve: F64P, count: Int, q: Float64) -> Float64:
    """lifelines `qth_survival_time`: +inf when the curve's last value is above q, else the time of the first value
    at or below q."""
    if count < 1 or curve[count - 1] > q:
        return inf[DType.float64]()
    var at = first_at_or_below(curve, count, q)
    if at >= count:
        return inf[DType.float64]()
    return times[at]


#: the columns of the published event table (`event_table_`), one row per unique time
comptime KM_TABLE_COLUMNS = 6
comptime KM_COL_TIME = 0
comptime KM_COL_REMOVED = 1
comptime KM_COL_OBSERVED = 2
comptime KM_COL_CENSORED = 3
comptime KM_COL_ENTRANCE = 4
comptime KM_COL_AT_RISK = 5


def km_at(kind: Int, times: F64P, curve: F64P, count: Int, interpolate: Bool, xs: F64P, n_x: Int, dst: F64P,
          table: F64P, table_count: Int):
    """A fitted curve read at `n_x` points into `dst`, each point one task unit:
      KM_AT_SURVIVAL / KM_AT_CDF: S(x) (or 1 - S(x)) on the step curve (`times`, `curve`): the value of the last
        time at or before x, S = 1 before the first; with `interpolate`, linear between the two times around x
        (the last value after the last time);
      KM_AT_PERCENTILE: the time where the curve first reaches the probability x (`km_quantile_time`);
      KM_AT_RISK_COUNTS: three words per point from the event table (`table`, KM_TABLE_COLUMNS words per row):
        the subjects at risk just after x (entered at or before x and not yet removed), the censored and the
        observed weight at or before x (lifelines `add_at_risk_counts`' columns)."""
    var units = tasks_for(n_x, n_x * 16)
    var chunk = host_predict_chunk(n_x, units)
    # perf-audit-12: the at-risk counts' running sums over the table, once per call (3 words per row, the same
    # ascending chain each point summed from row 0 before: the same partial sums, so the same words); each point
    # then finds its last row at or before x by a binary search over the ascending table times
    var pre_n = table_count if kind == KM_AT_RISK_COUNTS else 0
    var pre = List[Float64](length=max(3 * pre_n, 1), fill=0.0)
    var pp = F64P(unsafe_from_address=Int(pre.unsafe_ptr()))
    if pre_n > 0:
        var entered = 0.0
        var left = 0.0
        var seen = 0.0
        for s in range(pre_n):  # serial by nature: one running sum over the table rows (the points' shared prefix)
            var row = table + s * KM_TABLE_COLUMNS
            entered += row[KM_COL_ENTRANCE]
            left += row[KM_COL_REMOVED]
            seen += row[KM_COL_OBSERVED]
            pp[3 * s] = entered
            pp[3 * s + 1] = left
            pp[3 * s + 2] = seen

    def unit_read(unit: Int) {imm chunk, imm n_x, imm kind, imm times, imm curve, imm count, imm interpolate, imm xs,
                              imm dst, imm table, imm table_count, imm pp}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n_x)):  # this task's points
            var x = xs[j]
            if kind == KM_AT_PERCENTILE:
                dst[j] = km_quantile_time(times, curve, count, x)
                continue
            if kind == KM_AT_RISK_COUNTS:
                # rows [0, lo) have time <= x (ascending times): the first row after x by a binary search
                var lo = 0
                var hi = table_count
                while lo < hi:  # small-loop(log2 table rows: a binary search)
                    var mid = (lo + hi) // 2
                    if table[mid * KM_TABLE_COLUMNS + KM_COL_TIME] > x:
                        hi = mid
                    else:
                        lo = mid + 1
                var entered = 0.0
                var left = 0.0
                var seen = 0.0
                if lo > 0:
                    entered = pp[3 * (lo - 1)]
                    left = pp[3 * (lo - 1) + 1]
                    seen = pp[3 * (lo - 1) + 2]
                dst[3 * j] = entered - left
                dst[3 * j + 1] = left - seen
                dst[3 * j + 2] = seen
                continue
            var at = last_at_or_before(times, count, x)
            var sv = 1.0
            if at >= 0:
                sv = curve[at]
                if interpolate and at + 1 < count and x > times[at]:
                    var span = times[at + 1] - times[at]
                    var frac = (x - times[at]) / span
                    sv = sv + mul(frac, curve[at + 1] - sv)
            dst[j] = sv if kind == KM_AT_SURVIVAL else 1.0 - sv

    host_parallelize(unit_read, units)
    _ = len(pre)  # read by every task above


def km_table_rows(table: KmTable) -> List[Float64]:
    """The event table as KM_TABLE_COLUMNS words per row (time, removed, observed, censored, entrance, at risk),
    each row one task unit (a copy of the columns, for the published `event_table_`)."""
    var s_count = table.count()
    var out_rows = List[Float64](length=s_count * KM_TABLE_COLUMNS, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out_rows.unsafe_ptr()))
    var tp = F64P(unsafe_from_address=Int(table.times.unsafe_ptr()))
    var rp = F64P(unsafe_from_address=Int(table.removed.unsafe_ptr()))
    var bp = F64P(unsafe_from_address=Int(table.observed.unsafe_ptr()))
    var cp = F64P(unsafe_from_address=Int(table.censored.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(table.entrance.unsafe_ptr()))
    var ap = F64P(unsafe_from_address=Int(table.at_risk.unsafe_ptr()))
    var units = tasks_for(s_count, s_count * KM_TABLE_COLUMNS)
    var chunk = host_predict_chunk(s_count, units)

    def copy_rows(unit: Int) {imm chunk, imm s_count, imm op, imm tp, imm rp, imm bp, imm cp, imm ep, imm ap}:
        for s in range(unit * chunk, min((unit + 1) * chunk, s_count)):  # this task's rows
            var row = op + s * KM_TABLE_COLUMNS
            row[KM_COL_TIME] = tp[s]
            row[KM_COL_REMOVED] = rp[s]
            row[KM_COL_OBSERVED] = bp[s]
            row[KM_COL_CENSORED] = cp[s]
            row[KM_COL_ENTRANCE] = ep[s]
            row[KM_COL_AT_RISK] = ap[s]

    host_parallelize(copy_rows, units)
    return out_rows^


def km_band_rows(fit: KmFit) -> List[Float64]:
    """The band as two words per timeline point (lower, upper), each point one task unit."""
    var m = len(fit.timeline)
    var out_rows = List[Float64](length=2 * m, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out_rows.unsafe_ptr()))
    var lp = F64P(unsafe_from_address=Int(fit.lower.unsafe_ptr()))
    var up = F64P(unsafe_from_address=Int(fit.upper.unsafe_ptr()))
    var units = tasks_for(m, 2 * m)
    var chunk = host_predict_chunk(m, units)

    def copy_band(unit: Int) {imm chunk, imm m, imm op, imm lp, imm up}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's points
            op[2 * j] = lp[j]
            op[2 * j + 1] = up[j]

    host_parallelize(copy_band, units)
    return out_rows^


def km_cdf_band_rows(fit: KmFit) -> List[Float64]:
    """lifelines' `confidence_interval_cumulative_density_` (kaplan_meier_fitter.py:392-394: 1 - the band, the
    columns swapped): (1 - upper, 1 - lower) per timeline point, each point one task unit."""
    var m = len(fit.timeline)
    var out_rows = List[Float64](length=2 * m, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out_rows.unsafe_ptr()))
    var lp = F64P(unsafe_from_address=Int(fit.lower.unsafe_ptr()))
    var up = F64P(unsafe_from_address=Int(fit.upper.unsafe_ptr()))
    var units = tasks_for(m, 2 * m)
    var chunk = host_predict_chunk(m, units)

    def flip_band(unit: Int) {imm chunk, imm m, imm op, imm lp, imm up}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's points
            op[2 * j] = 1.0 - up[j]
            op[2 * j + 1] = 1.0 - lp[j]

    host_parallelize(flip_band, units)
    return out_rows^


def km_entry_exhausted(table: KmTable) -> Int:
    """lifelines' left-truncation check (kaplan_meier_fitter.py:368-379): the first of the first int(rows / 2) table
    rows where the cumulative entrance less removals is 0 (its index), else -1. Serial by nature: one prefix sum
    over the table rows, O(rows), once per fit with `entry`."""
    var half = table.count() // 2
    var net = 0.0
    var best = -1
    var low = 0.0
    for s in range(half):  # serial by nature: the prefix sum of the table's first half
        net += table.entrance[s] - table.removed[s]
        if best < 0 or net < low:
            low = net
            best = s
    if best >= 0 and low == 0.0:
        return best
    return -1


def km_cdf(fit: KmFit) -> List[Float64]:
    """1 - S on the timeline (lifelines `cumulative_density_`), each point one task unit."""
    var m = len(fit.survival)
    var out_rows = List[Float64](length=m, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out_rows.unsafe_ptr()))
    var sp = F64P(unsafe_from_address=Int(fit.survival.unsafe_ptr()))
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def one_minus(unit: Int) {imm chunk, imm m, imm op, imm sp}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's points
            op[j] = 1.0 - sp[j]

    host_parallelize(one_minus, units)
    return out_rows^


def km_sorted(values: F64P, n: Int) -> List[Float64]:
    """The n values ascending (a caller's timeline), each output word one task unit after the parallel sort."""
    var ids = sort_ids(values, n)
    var out_rows = List[Float64](length=n, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out_rows.unsafe_ptr()))
    var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def gather(unit: Int) {imm chunk, imm n, imm op, imm ip, imm values}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[j] = values[ip[j]]

    host_parallelize(gather, units)
    _ = len(ids)
    return out_rows^
