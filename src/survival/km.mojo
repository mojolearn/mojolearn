# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
THE WORK each split states (core/host_predict_threads.mojo's unit, one scalar operation) is counted from its unit's
body: a word here is a binary64 value of the host's own unit (survival/w64.mojo), so an addition is one operation, a
division eight, a logarithm or an exponential 32. The count sets how many threads walk the units and never a word: a
chunk is fixed and a row reads its own inputs.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, tasks_for, sort_ids, segments, normal_quantile, scan_chunks
from survival.w64 import WP64, W_ZERO, f2w, w2f
# lane gpu-owed (2026-12-02): THE ONE BODY. Every step below is a unit of survival/km_words.mojo, the device column's
# bodies (survival/km_device.mojo); the constants are its words.
from survival.km_words import (
    IP64, km_chunks, km_min_unit, km_base, km_key_unit, km_row_unit, km_sum_unit, km_base_entrance, km_risk_offsets,
    km_risk_scan_unit, km_terms_unit, km_scan_offsets, km_curve_scan_unit, km_read_unit, km_quantile,
    km_quantile_strided, km_exhaust_part_unit, km_exhaust_pick, km_at_part_unit, km_at_offsets,
    km_at_scan_unit, km_at_unit,
    KM_CI_LOGLOG as _W_CI_LOGLOG, KM_CI_LOG as _W_CI_LOG, KM_CI_PLAIN as _W_CI_PLAIN,
    KM_AT_SURVIVAL as _W_AT_SURVIVAL, KM_AT_CDF as _W_AT_CDF, KM_AT_PERCENTILE as _W_AT_PERCENTILE,
    KM_AT_RISK_COUNTS as _W_AT_RISK_COUNTS, KM_TABLE_COLUMNS as _W_TABLE_COLUMNS, KM_COL_TIME as _W_COL_TIME,
    KM_COL_REMOVED as _W_COL_REMOVED, KM_COL_OBSERVED as _W_COL_OBSERVED, KM_COL_CENSORED as _W_COL_CENSORED,
    KM_COL_ENTRANCE as _W_COL_ENTRANCE, KM_COL_AT_RISK as _W_COL_AT_RISK,
)

comptime KM_CI_LOGLOG = _W_CI_LOGLOG
comptime KM_CI_LOG = _W_CI_LOG
comptime KM_CI_PLAIN = _W_CI_PLAIN

comptime KM_AT_SURVIVAL = _W_AT_SURVIVAL
comptime KM_AT_CDF = _W_AT_CDF
comptime KM_AT_PERCENTILE = _W_AT_PERCENTILE
comptime KM_AT_RISK_COUNTS = _W_AT_RISK_COUNTS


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
    """The fitted curve on the output timeline and its medians; `band` and `cdf_band` hold two words per point
    ((lower, upper) and lifelines' (1 - upper, 1 - lower)), `cdf` is 1 - S (lane gpu-owed: written by
    `km_read_unit`, so PACK copies them as they are)."""
    var table: KmTable
    var timeline: List[Float64]
    var survival: List[Float64]
    var variance: List[Float64]
    var band: List[Float64]
    var cdf: List[Float64]
    var cdf_band: List[Float64]
    var median: Float64
    var median_lower: Float64
    var median_upper: Float64

    def __init__(out self):
        self.table = KmTable()
        self.timeline = List[Float64]()
        self.survival = List[Float64]()
        self.variance = List[Float64]()
        self.band = List[Float64]()
        self.cdf = List[Float64]()
        self.cdf_band = List[Float64]()
        self.median = 0.0
        self.median_lower = 0.0
        self.median_upper = 0.0


def _w(addr: Int) -> WP64:
    return WP64(unsafe_from_address=addr)


def _i64(addr: Int) -> IP64:
    return IP64(unsafe_from_address=addr)


def km_event_table(dur: F64P, ev: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool) -> KmTable:
    """The event table of n subjects: durations `dur`, event flags `ev` (non-zero: the event was observed), weights
    `wt` and, when `has_entry`, entry times `entry` (each at most its duration; the door refuses others). lane
    gpu-owed (2026-12-02): every step is a unit of survival/km_words.mojo (the device column's bodies)."""
    var table = KmTable()
    if n < 1:
        return table^
    var ne = n if has_entry else 1
    var m = n + ne
    var dw_ = _w(Int(dur))
    var ew = _w(Int(entry))
    var base = W_ZERO
    if not has_entry:
        var nmin = km_chunks(n)
        var lows = List[UInt64](length=nmin, fill=0)
        var lp = _w(Int(lows.unsafe_ptr()))

        def low(c: Int) {imm dw_, imm n, imm lp}:
            km_min_unit(c, dw_, n, lp)

        host_parallelize(low, nmin, 2 * n)
        base = km_base(nmin, lp)
        _ = len(lows)
    var keys = List[Float64](length=m, fill=0.0)
    var kp = F64P(unsafe_from_address=Int(keys.unsafe_ptr()))
    var kw = _w(Int(keys.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def fill(unit: Int) {imm chunk, imm n, imm kw, imm dw_, imm ew, imm has_entry, imm base}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            km_key_unit(i, n, dw_, ew, has_entry, base, kw)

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
    var tp = _w(Int(table.times.unsafe_ptr()))
    var rp = _w(Int(table.removed.unsafe_ptr()))
    var op = _w(Int(table.observed.unsafe_ptr()))
    var cp = _w(Int(table.censored.unsafe_ptr()))
    var ep = _w(Int(table.entrance.unsafe_ptr()))
    var arp = _w(Int(table.at_risk.unsafe_ptr()))
    var ip = _i64(Int(ids.unsafe_ptr()))
    var sp = _i64(Int(starts.unsafe_ptr()))
    var wtw = _w(Int(wt))
    var evw = _w(Int(ev))
    var base_seg = List[Int64](length=1, fill=-1)
    var bp = _i64(Int(base_seg.unsafe_ptr()))
    var s_units = tasks_for(s_count, 8 * m)  # a key: its index, its weight and flag, two sums
    var s_chunk = host_predict_chunk(s_count, s_units)

    def rows(unit: Int) {imm s_chunk, imm s_count, imm n, imm ip, imm sp, imm kw, imm tp, imm rp, imm op, imm cp,
                         imm ep, imm bp, imm wtw, imm evw, imm has_entry}:
        for s in range(unit * s_chunk, min((unit + 1) * s_chunk, s_count)):  # this task's table rows
            km_row_unit(s, n, ip, sp, kw, wtw, evw, has_entry, tp, rp, op, cp, ep, bp)

    host_parallelize(rows, s_units)
    # the at-risk recurrence as a blocked scan (survival/common.mojo THE BLOCKED SCANS)
    var nc = scan_chunks(s_count)
    var tots = List[UInt64](length=2 * nc, fill=0)
    var offs = List[UInt64](length=2 * nc, fill=0)
    var tsp = _w(Int(tots.unsafe_ptr()))
    var osp = _w(Int(offs.unsafe_ptr()))

    def removed_part(c: Int) {imm s_count, imm rp, imm tsp}:
        km_sum_unit(c, s_count, rp, tsp.unsafe_offset(2 * c).unsafe_offset(1))

    host_parallelize(removed_part, nc, 2 * s_count)
    if not has_entry:
        km_base_entrance(nc, tsp, bp, ep)

    def entrance_part(c: Int) {imm s_count, imm ep, imm tsp}:
        km_sum_unit(c, s_count, ep, tsp.unsafe_offset(2 * c))

    host_parallelize(entrance_part, nc, 2 * s_count)
    km_risk_offsets(nc, tsp, osp)

    def risk_scan(c: Int) {imm s_count, imm rp, imm ep, imm osp, imm arp}:
        km_risk_scan_unit(c, s_count, rp, ep, osp, arp)

    host_parallelize(risk_scan, nc, 8 * s_count)
    _ = len(tots)
    _ = len(offs)
    _ = len(keys)
    _ = len(ids)
    _ = len(starts)
    _ = len(base_seg)
    return table^


def km_fit(dur: F64P, ev: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool, timeline: F64P, n_timeline: Int,
           alpha: Float64, ci: Int) -> KmFit:
    """`km_fit_z` at level 1 - alpha (z the normal quantile of 1 - alpha / 2)."""
    return km_fit_z(dur, ev, wt, entry, n, has_entry, timeline, n_timeline, normal_quantile(1.0 - 0.5 * alpha), ci)


def km_fit_z(dur: F64P, ev: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool, timeline: F64P, n_timeline: Int,
             z_value: Float64, ci: Int) -> KmFit:
    """The estimate, its Greenwood variance and band on the output timeline (the table's times when
    `n_timeline` is 0, else the caller's ascending timeline), and the median of the curve and of the two band
    curves (+inf where the curve never reaches 0.5). lane gpu-owed: survival/km_words.mojo's units."""
    var fit = KmFit()
    fit.table = km_event_table(dur, ev, wt, entry, n, has_entry)
    var s_count = fit.table.count()
    var row_s = List[Float64](length=s_count, fill=1.0)
    var row_v = List[Float64](length=s_count, fill=0.0)
    var nc = scan_chunks(s_count)
    var lt = List[Float64](length=s_count, fill=0.0)
    var gt = List[Float64](length=s_count, fill=0.0)
    var tots = List[UInt64](length=2 * nc, fill=0)
    var offs = List[UInt64](length=2 * nc, fill=0)
    var first_dead = List[Int64](length=nc, fill=Int64(s_count))
    var dead = List[Int64](length=1, fill=Int64(s_count))
    var obp = _w(Int(fit.table.observed.unsafe_ptr()))
    var atp = _w(Int(fit.table.at_risk.unsafe_ptr()))
    var enp = _w(Int(fit.table.entrance.unsafe_ptr()))
    var ltp = _w(Int(lt.unsafe_ptr()))
    var gtp = _w(Int(gt.unsafe_ptr()))
    var tsp = _w(Int(tots.unsafe_ptr()))
    var osp = _w(Int(offs.unsafe_ptr()))
    var fdp = _i64(Int(first_dead.unsafe_ptr()))

    def terms(c: Int) {imm s_count, imm obp, imm atp, imm enp, imm ltp, imm gtp, imm tsp, imm fdp}:
        km_terms_unit(c, s_count, obp, atp, enp, ltp, gtp, tsp, fdp)

    host_parallelize(terms, nc, 96 * s_count)  # two logarithms, a division and the sums
    km_scan_offsets(nc, s_count, tsp, fdp, osp, _i64(Int(dead.unsafe_ptr())))
    var dead_at = Int(dead[0])
    var rsp = _w(Int(row_s.unsafe_ptr()))
    var rvp = _w(Int(row_v.unsafe_ptr()))

    def scan(c: Int) {imm s_count, imm dead_at, imm obp, imm ltp, imm gtp, imm osp, imm rsp, imm rvp}:
        km_curve_scan_unit(c, s_count, dead_at, obp, ltp, gtp, osp, rsp, rvp)

    host_parallelize(scan, nc, 40 * s_count)  # an exponential and two sums
    var m = s_count if n_timeline == 0 else n_timeline
    fit.timeline = List[Float64](length=m, fill=0.0)
    fit.survival = List[Float64](length=m, fill=1.0)
    fit.variance = List[Float64](length=m, fill=0.0)
    fit.band = List[Float64](length=2 * m, fill=1.0)
    fit.cdf = List[Float64](length=m, fill=0.0)
    fit.cdf_band = List[Float64](length=2 * m, fill=0.0)
    var z = f2w(z_value)
    var ttp = _w(Int(fit.table.times.unsafe_ptr()))
    var tlw = _w(Int(timeline))
    var otp = _w(Int(fit.timeline.unsafe_ptr()))
    var oss = _w(Int(fit.survival.unsafe_ptr()))
    var ovp = _w(Int(fit.variance.unsafe_ptr()))
    var obd = _w(Int(fit.band.unsafe_ptr()))
    var ocd = _w(Int(fit.cdf.unsafe_ptr()))
    var ocb = _w(Int(fit.cdf_band.unsafe_ptr()))
    var given = n_timeline > 0
    # an output time: the two band ends, each two logarithms and two exponentials (log-log), or one exponential, or none;
    # a root and a division each; a binary search on a given timeline
    var units = tasks_for(m, m * (320 if ci == KM_CI_LOGLOG else (128 if ci == KM_CI_LOG else 64)))
    var chunk = host_predict_chunk(m, units)

    def read(unit: Int) {imm chunk, imm m, imm given, imm tlw, imm ttp, imm rsp, imm rvp, imm s_count, imm z, imm ci,
                         imm otp, imm oss, imm ovp, imm obd, imm ocd, imm ocb}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's output times
            km_read_unit(j, given, tlw, ttp, rsp, rvp, s_count, z, ci, otp, oss, ovp, obd, ocd, ocb)

    host_parallelize(read, units)
    var half = f2w(0.5)
    fit.median = w2f(km_quantile(otp, oss, m, half))
    fit.median_lower = w2f(km_quantile_strided(otp, obd, 2, m, half))
    fit.median_upper = w2f(km_quantile_strided(otp, obd.unsafe_offset(1), 2, m, half))
    _ = len(lt)
    _ = len(gt)
    _ = len(tots)
    _ = len(offs)
    _ = len(first_dead)
    _ = len(dead)
    _ = len(row_s)
    _ = len(row_v)
    return fit^


#: the columns of the published event table (`event_table_`), one row per unique time
comptime KM_TABLE_COLUMNS = _W_TABLE_COLUMNS
comptime KM_COL_TIME = _W_COL_TIME
comptime KM_COL_REMOVED = _W_COL_REMOVED
comptime KM_COL_OBSERVED = _W_COL_OBSERVED
comptime KM_COL_CENSORED = _W_COL_CENSORED
comptime KM_COL_ENTRANCE = _W_COL_ENTRANCE
comptime KM_COL_AT_RISK = _W_COL_AT_RISK


def km_at(kind: Int, times: F64P, curve: F64P, count: Int, interpolate: Bool, xs: F64P, n_x: Int, dst: F64P,
          table: F64P, table_count: Int):
    """A fitted curve read at `n_x` points into `dst`, each point one task unit (survival/km_words.mojo
    `km_at_unit`):
      KM_AT_SURVIVAL / KM_AT_CDF: S(x) (or 1 - S(x)) on the step curve (`times`, `curve`): the value of the last
        time at or before x, S = 1 before the first; with `interpolate`, linear between the two times around x
        (the last value after the last time);
      KM_AT_PERCENTILE: the time where the curve first reaches the probability x;
      KM_AT_RISK_COUNTS: three words per point from the event table (`table`, KM_TABLE_COLUMNS words per row):
        the subjects at risk just after x (entered at or before x and not yet removed), the censored and the
        observed weight at or before x (lifelines `add_at_risk_counts`' columns)."""
    var units = tasks_for(n_x, n_x * 64)  # a point: a binary search over the curve's times and the read
    var chunk = host_predict_chunk(n_x, units)
    var pre_n = table_count if kind == KM_AT_RISK_COUNTS else 0
    var pre = List[UInt64](length=max(3 * pre_n, 1), fill=0)
    var pp = _w(Int(pre.unsafe_ptr()))
    var tw = _w(Int(table))
    # the at-risk prefix as a blocked scan (survival/common.mojo THE BLOCKED SCANS), the device column's units
    var pc = km_chunks(pre_n)
    var ptots = List[UInt64](length=3 * pc, fill=0)
    var poffs = List[UInt64](length=3 * pc, fill=0)
    var ptp = _w(Int(ptots.unsafe_ptr()))
    var pop = _w(Int(poffs.unsafe_ptr()))

    def at_part(c: Int) {imm tw, imm pre_n, imm ptp}:
        km_at_part_unit(c, tw, pre_n, ptp)

    def at_scan(c: Int) {imm tw, imm pre_n, imm pop, imm pp}:
        km_at_scan_unit(c, tw, pre_n, pop, pp)

    if pre_n > 0:
        host_parallelize(at_part, pc, 6 * pre_n)
        km_at_offsets(pc, ptp, pop)
        host_parallelize(at_scan, pc, 12 * pre_n)
    _ = len(ptots)
    _ = len(poffs)
    var tiw = _w(Int(times))
    var cw = _w(Int(curve))
    var xw = _w(Int(xs))
    var dw_ = _w(Int(dst))

    def unit_read(unit: Int) {imm chunk, imm n_x, imm kind, imm tiw, imm cw, imm count, imm interpolate, imm xw,
                              imm dw_, imm tw, imm table_count, imm pp}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n_x)):  # this task's points
            km_at_unit(j, kind, tiw, cw, count, interpolate, xw, dw_, tw, table_count, pp)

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
            var row = op.unsafe_offset(s * KM_TABLE_COLUMNS)
            row[unsafe_offset=KM_COL_TIME] = tp[unsafe_offset=s]
            row[unsafe_offset=KM_COL_REMOVED] = rp[unsafe_offset=s]
            row[unsafe_offset=KM_COL_OBSERVED] = bp[unsafe_offset=s]
            row[unsafe_offset=KM_COL_CENSORED] = cp[unsafe_offset=s]
            row[unsafe_offset=KM_COL_ENTRANCE] = ep[unsafe_offset=s]
            row[unsafe_offset=KM_COL_AT_RISK] = ap[unsafe_offset=s]

    host_parallelize(copy_rows, units)
    return out_rows^


def km_entry_exhausted(table: KmTable) -> Int:
    """lifelines' left-truncation check (survival/km_words.mojo `km_exhaust_part_unit`, `km_exhaust_pick`): one unit
    per chunk of the table's first half, then the chunks in order."""
    var half = table.count() // 2
    var nc = km_chunks(half)
    var low = List[UInt64](length=nc, fill=0)
    var at = List[Int64](length=nc, fill=Int64(-1))
    var lp = _w(Int(low.unsafe_ptr()))
    var ap = _i64(Int(at.unsafe_ptr()))
    var arp = _w(Int(table.at_risk.unsafe_ptr()))
    var rp = _w(Int(table.removed.unsafe_ptr()))

    def part(c: Int) {imm half, imm arp, imm rp, imm lp, imm ap}:
        km_exhaust_part_unit(c, half, arp, rp, lp, ap)

    host_parallelize(part, nc, 4 * half)
    var gone = km_exhaust_pick(nc, lp, ap)
    _ = len(low)
    _ = len(at)
    return gone


# REMOVED (lane gpu-owed, 2026-12-02; not an experiment): `km_band`, `km_quantile_time`, `km_band_rows`,
# `km_cdf_band_rows` and `km_cdf`. The band, the cumulative density and its band are written per point by
# survival/km_words.mojo `km_read_unit` (KmFit.band, .cdf, .cdf_band), the medians by `km_quantile_strided`.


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
            op[unsafe_offset=j] = values[unsafe_offset=ip[unsafe_offset=j]]

    host_parallelize(gather, units)
    _ = len(ids)
    return out_rows^
