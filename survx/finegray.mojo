# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Fine-Gray subdistribution hazard model's data (lane nf-survx, 2026-12-01): the weighted counting-process rows
whose Cox fit is the Fine-Gray estimate (Fine and Gray 1999; the construction of R's `survival::finegray`).

WHY ROWS. Fine-Gray keeps a subject who had a COMPETING event at T_i in the risk set after T_i, with the
inverse-probability-of-censoring weight w_i(t) = G(t-) / G(T_i-), G the Kaplan-Meier curve of the censoring times.
w_i(t) is a step function of t that changes only where G jumps, so the subject is written as rows (start, stop] with
one constant weight each, and the Fine-Gray partial likelihood is the weighted Cox partial likelihood of those rows
with left truncation at `start`. The fit itself is the survival family's Cox model, called unchanged
(survival/run.mojo `cox_fit_host` through its door, bindings/survival_cox_door.mojo `survival_cox_fit`): its risk-set
order (stratum, time descending, row index ascending), its tie rule (Breslow or Efron), its Newton schedule and its
stopping test are the ones pinned there.

THE CENSORING CURVE G (case weights w): over the unique durations t_s ascending, with n_s the weight of the subjects
whose duration is >= t_s and c_s the weight censored (code 0) at t_s,
    log G(t_s) = sum over s' <= s of (log(n_s' - c_s') - log(n_s'))   (rows with c_s' > 0 and n_s' > c_s'),
G(t_s) = 0 from the first row with c_s >= n_s > 0 on. TIE RULE (pinned): an event of any cause at t precedes a
censoring at t, so a subject observed at T_i was uncensored at T_i: its denominator is G(T_i-) = G(t_{s_i - 1})
(1 before the first time), and the censorings at T_i itself are in G(T_i).

THE ROWS of subject i (duration T_i, code c_i, weight w_i), cause of interest k, t_max the largest duration with
code k (after it no event of interest occurs, so no row is needed):
  * (0, T_i], status 1 if c_i = k else 0, weight w_i;
  * if c_i is another cause and T_i < t_max: one row per interval (lo, hi] of the cut points T_i < J_1 < ... < J_m <
    t_max, the censoring jump times (rows with c_s > 0) strictly between T_i and t_max, and hi = t_max last; status 0,
    weight w_i * (G(lo) / G(T_i-)): on (lo, hi] the curve before t, G(t-), is G(lo). A row whose weight would be 0
    (G(lo) = 0) and every later one is not written (no event follows a G of 0).
Durations must be positive (the first row starts at 0 and the Cox door requires start < stop).

PARALLEL PLAN. The sort and the segments are survival/common.mojo's; the censoring table is one task per unique
time and two fixed-order prefixes (survx/common.mojo `prefix_columns`); the row counts are one task per subject, their
offsets an integer prefix, and the rows are written one subject per task unit at its offset. MEMORY: one row per
subject plus, for each competing-event subject before t_max, one row per censoring jump after its time: at most
n + (competing subjects) x (jumps); every row carries its p covariates. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, WP, mul, logd, expd, tasks_for, sort_ids, segments
from survival.scan import I8P, flag_starts
from survx.common import prefix_columns, int_offsets, largest_where


struct FgRows(Movable):
    """The expanded rows: covariates (count x p), start, stop, status, weight and the subject of every row."""
    var count: Int
    var p: Int
    var x: List[Float64]
    var start: List[Float64]
    var stop: List[Float64]
    var status: List[Float64]
    var weight: List[Float64]
    var subject: List[Float64]
    var t_max: Float64
    var jumps: Int

    def __init__(out self):
        self.count = 0
        self.p = 0
        self.x = List[Float64]()
        self.start = List[Float64]()
        self.stop = List[Float64]()
        self.status = List[Float64]()
        self.weight = List[Float64]()
        self.subject = List[Float64]()
        self.t_max = 0.0
        self.jumps = 0


@always_inline
def _first_jump_after(jp: WP, n_jumps: Int, s: Int) -> Int:
    """The first index q of the ascending jump segments with jp[q] > s, or n_jumps."""
    var lo = 0
    var hi = n_jumps
    while lo < hi:  # small-loop(log2 jumps: a binary search)
        var mid = (lo + hi) // 2
        if jp[mid] <= s:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def fg_interval_count(s_i: Int, g_seg: F64P, jp: WP, q_first: Int, q_max: Int) -> Int:
    """The number of extra rows of a competing-event subject in segment s_i (module docstring THE ROWS): intervals
    from T_i over the jumps q_first .. q_max - 1, then to t_max, stopping where G(lo) is 0."""
    var count = 0
    var lo_seg = s_i
    var q = q_first
    while True:  # small-loop(the subject's censoring jumps before t_max)
        if not (g_seg[lo_seg] > 0.0):
            break
        count += 1
        if q >= q_max:
            break
        lo_seg = jp[q]
        q += 1
    return count


@always_inline
def fg_rows_body(i: Int, dur: F64P, codes: F64P, wt: F64P, x: F64P, p: Int, cause: Float64, t_max: Float64,
                 seg_of: WP, seg_t: F64P, g_seg: F64P, jp: WP, n_jumps: Int, q_max: Int, offs: WP, dst_x: F64P,
                 dst_start: F64P, dst_stop: F64P, dst_status: F64P, dst_weight: F64P, dst_subject: F64P):
    """Subject i's rows at its offset (module docstring THE ROWS)."""
    var r = offs[i]
    var c = codes[i]
    dst_start[r] = 0.0
    dst_stop[r] = dur[i]
    dst_status[r] = 1.0 if c == cause else 0.0
    dst_weight[r] = wt[i]
    dst_subject[r] = Float64(i)
    for j in range(p):  # covariates
        dst_x[r * p + j] = x[i * p + j]
    if c == 0.0 or c == cause or not (dur[i] < t_max):
        return
    var s_i = seg_of[i]
    var g_before = g_seg[s_i - 1] if s_i > 0 else 1.0
    var lo_seg = s_i
    var q = _first_jump_after(jp, n_jumps, s_i)
    while True:  # small-loop(the subject's censoring jumps before t_max)
        var g_lo = g_seg[lo_seg]
        if not (g_lo > 0.0):
            break
        r += 1
        var hi = seg_t[jp[q]] if q < q_max else t_max
        dst_start[r] = seg_t[lo_seg]
        dst_stop[r] = hi
        dst_status[r] = 0.0
        dst_weight[r] = mul(wt[i], g_lo / g_before)
        dst_subject[r] = Float64(i)
        for j in range(p):  # covariates
            dst_x[r * p + j] = x[i * p + j]
        if q >= q_max:
            break
        lo_seg = jp[q]
        q += 1


def fg_expand(dur: F64P, codes: F64P, wt: F64P, x: F64P, n: Int, p: Int, cause: Float64) raises -> FgRows:
    """The Fine-Gray rows of n subjects (module docstring); raises when no subject has the cause of interest."""
    var out = FgRows()
    out.p = p
    var t_max = largest_where(dur, codes, n, cause)
    if not (t_max > 0.0):
        raise Error("ValueError: FineGrayFitter: no subject has an event of the cause of interest")
    out.t_max = t_max
    var ids = sort_ids(dur, n)
    var starts = segments(dur, ids)
    var u_count = len(starts) - 1
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var stp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var seg_of = List[Int](length=n, fill=0)
    var sop = WP(unsafe_from_address=Int(seg_of.unsafe_ptr()))
    var seg_t = List[Float64](length=u_count, fill=0.0)
    var cen = List[Float64](length=u_count, fill=0.0)
    var rem = List[Float64](length=u_count, fill=0.0)
    # column 0: the removals shifted down one row (its prefix is the exclusive prefix of the removals)
    var shifted = List[Float64](length=u_count, fill=0.0)
    var sgt = F64P(unsafe_from_address=Int(seg_t.unsafe_ptr()))
    var cnp = F64P(unsafe_from_address=Int(cen.unsafe_ptr()))
    var rmp = F64P(unsafe_from_address=Int(rem.unsafe_ptr()))
    var shp = F64P(unsafe_from_address=Int(shifted.unsafe_ptr()))
    var u_units = tasks_for(u_count, n)
    var u_chunk = host_predict_chunk(u_count, u_units)

    def table(unit: Int) {imm u_chunk, imm u_count, imm idp, imm stp, imm sop, imm sgt, imm cnp, imm rmp, imm dur,
                          imm codes, imm wt}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            var removed = 0.0
            var censored = 0.0
            for j in range(stp[s], stp[s + 1]):  # the time's subjects, ascending (time, index)
                var k = idp[j]
                sop[k] = s
                removed += wt[k]
                if codes[k] == 0.0:
                    censored += wt[k]
            sgt[s] = dur[idp[stp[s]]]
            rmp[s] = removed
            cnp[s] = censored

    host_parallelize(table, u_units)

    def shift(unit: Int) {imm u_chunk, imm u_count, imm rmp, imm shp}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            shp[s] = rmp[s - 1] if s > 0 else 0.0

    host_parallelize(shift, u_units)
    prefix_columns(shp, u_count, 1)
    var total = shifted[u_count - 1] + rem[u_count - 1]
    # the censoring curve: log terms and zero flags, one prefix of two columns
    var lg = List[Float64](length=2 * u_count, fill=0.0)
    var lgp = F64P(unsafe_from_address=Int(lg.unsafe_ptr()))

    def terms(unit: Int) {imm u_chunk, imm u_count, imm shp, imm cnp, imm lgp, imm total}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            var at = total - shp[s]
            var c = cnp[s]
            if c > 0.0 and at > 0.0:
                if at > c:
                    lgp[2 * s] = logd(at - c) - logd(at)
                else:
                    lgp[2 * s + 1] = 1.0  # every subject still at risk is censored here: G = 0 from here on

    host_parallelize(terms, u_units)
    prefix_columns(lgp, u_count, 2)
    var g_seg = List[Float64](length=u_count, fill=0.0)
    var gsp = F64P(unsafe_from_address=Int(g_seg.unsafe_ptr()))

    def curve(unit: Int) {imm u_chunk, imm u_count, imm lgp, imm gsp}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            gsp[s] = 0.0 if lgp[2 * s + 1] > 0.0 else expd(lgp[2 * s])

    host_parallelize(curve, u_units)
    # the censoring jumps, ascending segment indices, then u_count
    var flags = List[Int8](length=u_count, fill=Int8(0))
    for s in range(u_count):  # small-loop(unique durations: one flag byte each, from the table above)
        if cen[s] > 0.0:
            flags[s] = Int8(1)
    var jumps = flag_starts(I8P(unsafe_from_address=Int(flags.unsafe_ptr())), u_count)
    var n_jumps = len(jumps) - 1
    out.jumps = n_jumps
    var jp = WP(unsafe_from_address=Int(jumps.unsafe_ptr()))
    # q_max: the first jump at or after t_max (jumps are ascending in time)
    var q_max = 0
    var lo = 0
    var hi = n_jumps
    while lo < hi:  # small-loop(log2 jumps: a binary search)
        var mid = (lo + hi) // 2
        if seg_t[jumps[mid]] < t_max:
            lo = mid + 1
        else:
            hi = mid
    q_max = lo
    # the rows per subject, their offsets, then the rows
    var counts = List[Int](length=n, fill=1)
    var cop = WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var units = tasks_for(n, n * 4)
    var chunk = host_predict_chunk(n, units)

    def count_rows(unit: Int) {imm chunk, imm n, imm dur, imm codes, imm cause, imm t_max, imm sop, imm gsp, imm jp,
                               imm n_jumps, imm q_max, imm cop}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            var c = codes[i]
            if c != 0.0 and c != cause and dur[i] < t_max:
                var s_i = sop[i]
                cop[i] = 1 + fg_interval_count(s_i, gsp, jp, _first_jump_after(jp, n_jumps, s_i), q_max)

    host_parallelize(count_rows, units)
    var offs = int_offsets(counts)
    var r_count = offs[n]
    out.count = r_count
    out.x = List[Float64](length=max(r_count * p, 1), fill=0.0)
    out.start = List[Float64](length=r_count, fill=0.0)
    out.stop = List[Float64](length=r_count, fill=0.0)
    out.status = List[Float64](length=r_count, fill=0.0)
    out.weight = List[Float64](length=r_count, fill=0.0)
    out.subject = List[Float64](length=r_count, fill=0.0)
    var ofp = WP(unsafe_from_address=Int(offs.unsafe_ptr()))
    var dxp = F64P(unsafe_from_address=Int(out.x.unsafe_ptr()))
    var dsp = F64P(unsafe_from_address=Int(out.start.unsafe_ptr()))
    var dtp = F64P(unsafe_from_address=Int(out.stop.unsafe_ptr()))
    var dep = F64P(unsafe_from_address=Int(out.status.unsafe_ptr()))
    var dwp = F64P(unsafe_from_address=Int(out.weight.unsafe_ptr()))
    var dbp = F64P(unsafe_from_address=Int(out.subject.unsafe_ptr()))

    def fill(unit: Int) {imm chunk, imm n, imm dur, imm codes, imm wt, imm x, imm p, imm cause, imm t_max, imm sop,
                         imm sgt, imm gsp, imm jp, imm n_jumps, imm q_max, imm ofp, imm dxp, imm dsp, imm dtp, imm dep,
                         imm dwp, imm dbp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            fg_rows_body(i, dur, codes, wt, x, p, cause, t_max, sop, sgt, gsp, jp, n_jumps, q_max, ofp, dxp, dsp,
                         dtp, dep, dwp, dbp)

    host_parallelize(fill, units)
    _ = len(ids)
    _ = len(starts)
    _ = len(seg_of)
    _ = len(seg_t)
    _ = len(cen)
    _ = len(rem)
    _ = len(shifted)
    _ = len(lg)
    _ = len(g_seg)
    _ = len(flags)
    _ = len(jumps)
    _ = len(counts)
    _ = len(offs)
    return out^


def fg_one_minus(src: F64P, count: Int, dst: F64P):
    """dst[j] = 1 - src[j] (a cumulative incidence from a survival-scale curve), one word per task unit."""
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def body(unit: Int) {imm chunk, imm count, imm src, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            dst[j] = 1.0 - src[j]

    host_parallelize(body, units)
