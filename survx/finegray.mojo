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

PARALLEL PLAN AND THE TWO COLUMNS (lane cov-nf-b, GPU-gap round, 2026-12-01). Every pass is ONE body over binary64
words (core/d64_words.mojo) and Int32 indices, run one unit per task here (`fg_expand`) and one unit per thread on
the device (survx/survx_device.mojo `fg_expand_device`): the order by (duration, index) (survival/common.mojo
`sort_ids`; on the device the survival family's `Sorter`) and its unique-time segments; the censoring table, one
unique time per unit (`fg_table_body`, its subjects in sorted order); the shift, the two fixed-order prefixes
(survival/scan.mojo `seg_scan`; on the device `dev_seg_scan`, the same tree); the curve; the censoring jumps (the
flag starts); t_max (a maximum, exact in any order) and q_max (a binary search); the row counts one subject per
unit, their offsets an integer prefix, and the rows one subject per unit at its offset (`fg_rows_body`). MEMORY: one row per
subject plus, for each competing-event subject before t_max, one row per censoring jump after its time: at most
n + (competing subjects) x (jumps); every row carries its p covariates. No module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import D64, D64_ZERO, D64_ONE, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dgt, deq, dneg, dfrom_int
from survival.common import F64P, tasks_for, sort_ids, segments
from survival.scan import I8P, flag_starts, seg_scan
from survival.w64 import WP64, IP32, BP8, wp, ip, bp
from survx.common import largest_where, int_offsets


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

    def allocate(mut self, count: Int, p: Int):
        """Room for `count` rows."""
        self.count = count
        self.p = p
        self.x = List[Float64](length=max(count * p, 1), fill=0.0)
        self.start = List[Float64](length=max(count, 1), fill=0.0)
        self.stop = List[Float64](length=max(count, 1), fill=0.0)
        self.status = List[Float64](length=max(count, 1), fill=0.0)
        self.weight = List[Float64](length=max(count, 1), fill=0.0)
        self.subject = List[Float64](length=max(count, 1), fill=0.0)


# ================================================================ the bodies (both columns)


@always_inline
def fg_table_body(s: Int, ids: IP32, starts: IP32, dur: WP64, codes: WP64, wt: WP64, seg_of: IP32, seg_t: WP64,
                  rem: WP64, cen: WP64):
    """Unique time s: its subjects' segment, the time, the weight removed and the weight censored (the subjects in
    sorted (time, index) order)."""
    var removed = D64_ZERO
    var censored = D64_ZERO
    for j in range(Int(starts[s]), Int(starts[s + 1])):  # the time's subjects, ascending (time, index)
        var k = Int(ids[j])
        seg_of[k] = Int32(s)
        removed = dadd(removed, wt[k])
        if deq(codes[k], D64_ZERO):
            censored = dadd(censored, wt[k])
    seg_t[s] = dur[Int(ids[Int(starts[s])])]
    rem[s] = removed
    cen[s] = censored


@always_inline
def fg_shift_body(s: Int, rem: WP64, shifted: WP64):
    """The removals shifted down one row (their prefix is the exclusive prefix of the removals)."""
    shifted[s] = rem[s - 1] if s > 0 else D64_ZERO


@always_inline
def fg_total_body(shifted: WP64, rem: WP64, u_count: Int, tot: WP64):
    """The total weight: the last exclusive prefix plus the last removal."""
    tot[0] = dadd(shifted[u_count - 1], rem[u_count - 1])


@always_inline
def fg_terms_body(s: Int, shifted: WP64, cen: WP64, lg: WP64, tot: WP64):
    """Unique time s's log term of the censoring curve and its zero flag (module docstring THE CENSORING CURVE)."""
    lg[2 * s] = D64_ZERO
    lg[2 * s + 1] = D64_ZERO
    var at = dsub(tot[0], shifted[s])
    var c = cen[s]
    if dgt(c, D64_ZERO) and dgt(at, D64_ZERO):
        if dgt(at, c):
            lg[2 * s] = dsub(dlog(dsub(at, c)), dlog(at))
        else:
            lg[2 * s + 1] = D64_ONE  # every subject still at risk is censored here: G = 0 from here on


@always_inline
def fg_curve_body(s: Int, lg: WP64, g_seg: WP64):
    g_seg[s] = D64_ZERO if dgt(lg[2 * s + 1], D64_ZERO) else dexp(lg[2 * s])


@always_inline
def fg_flag_body(s: Int, cen: WP64, flags: BP8):
    """Whether unique time s is a censoring jump."""
    flags[s] = Int8(1) if dgt(cen[s], D64_ZERO) else Int8(0)


@always_inline
def fg_qmax_body(jp: IP32, n_jumps: Int, seg_t: WP64, t_max: D64) -> Int:
    """The first jump at or after t_max (jumps are ascending in time): a binary search."""
    var lo = 0
    var hi = n_jumps
    while lo < hi:  # small-loop(log2 jumps: a binary search)
        var mid = (lo + hi) // 2
        if dlt(seg_t[Int(jp[mid])], t_max):
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _first_jump_after(jp: IP32, n_jumps: Int, s: Int) -> Int:
    """The first index q of the ascending jump segments with jp[q] > s, or n_jumps."""
    var lo = 0
    var hi = n_jumps
    while lo < hi:  # small-loop(log2 jumps: a binary search)
        var mid = (lo + hi) // 2
        if Int(jp[mid]) <= s:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def fg_interval_count(s_i: Int, g_seg: WP64, jp: IP32, q_first: Int, q_max: Int) -> Int:
    """The number of extra rows of a competing-event subject in segment s_i (module docstring THE ROWS): intervals
    from T_i over the jumps q_first .. q_max - 1, then to t_max, stopping where G(lo) is 0."""
    var count = 0
    var lo_seg = s_i
    var q = q_first
    while True:  # small-loop(the subject's censoring jumps before t_max)
        if not dgt(g_seg[lo_seg], D64_ZERO):
            break
        count += 1
        if q >= q_max:
            break
        lo_seg = Int(jp[q])
        q += 1
    return count


@always_inline
def fg_count_body(i: Int, dur: WP64, codes: WP64, cause: D64, t_max: D64, seg_of: IP32, g_seg: WP64, jp: IP32,
                  n_jumps: Int, q_max: Int, counts: IP32):
    """Subject i's row count: 1, plus its intervals when it had a competing event before t_max."""
    var c = codes[i]
    var count = 1
    if not deq(c, D64_ZERO) and not deq(c, cause) and dlt(dur[i], t_max):
        var s_i = Int(seg_of[i])
        count = 1 + fg_interval_count(s_i, g_seg, jp, _first_jump_after(jp, n_jumps, s_i), q_max)
    counts[i] = Int32(count)


@always_inline
def fg_rows_body(i: Int, dur: WP64, codes: WP64, wt: WP64, x: WP64, p: Int, cause: D64, t_max: D64, seg_of: IP32,
                 seg_t: WP64, g_seg: WP64, jp: IP32, n_jumps: Int, q_max: Int, offs: IP32, dst_x: WP64,
                 dst_start: WP64, dst_stop: WP64, dst_status: WP64, dst_weight: WP64, dst_subject: WP64):
    """Subject i's rows at its offset (module docstring THE ROWS)."""
    var r = Int(offs[i])
    var c = codes[i]
    dst_start[r] = D64_ZERO
    dst_stop[r] = dur[i]
    dst_status[r] = D64_ONE if deq(c, cause) else D64_ZERO
    dst_weight[r] = wt[i]
    dst_subject[r] = dfrom_int(i)
    for j in range(p):  # covariates
        dst_x[r * p + j] = x[i * p + j]
    if deq(c, D64_ZERO) or deq(c, cause) or not dlt(dur[i], t_max):
        return
    var s_i = Int(seg_of[i])
    var g_before = g_seg[s_i - 1] if s_i > 0 else D64_ONE
    var lo_seg = s_i
    var q = _first_jump_after(jp, n_jumps, s_i)
    while True:  # small-loop(the subject's censoring jumps before t_max)
        var g_lo = g_seg[lo_seg]
        if not dgt(g_lo, D64_ZERO):
            break
        r += 1
        var hi = seg_t[Int(jp[q])] if q < q_max else t_max
        dst_start[r] = seg_t[lo_seg]
        dst_stop[r] = hi
        dst_status[r] = D64_ZERO
        dst_weight[r] = dmul(wt[i], ddiv(g_lo, g_before))
        dst_subject[r] = dfrom_int(i)
        for j in range(p):  # covariates
            dst_x[r * p + j] = x[i * p + j]
        if q >= q_max:
            break
        lo_seg = Int(jp[q])
        q += 1


# ================================================================ the host column


def _as_i32(src: List[Int]) -> List[Int32]:
    """The Int indices as the Int32 words both columns' bodies read, one task per chunk."""
    var n = len(src)
    var out = List[Int32](length=max(n, 1), fill=Int32(0))
    var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(src.unsafe_ptr())).unsafe_origin_cast[
        MutAnyOrigin]()
    var op = ip(Int(out.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm sp, imm op}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[i] = Int32(sp[i])

    host_parallelize(body, units)
    return out^


def _as_int(src: List[Int32], n: Int) -> List[Int]:
    """The first n Int32 counts as Int words (survx/common.mojo `int_offsets` reads Int), one task per chunk."""
    var out = List[Int](length=n, fill=0)
    var sp = ip(Int(src.unsafe_ptr()))
    var op = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())).unsafe_origin_cast[
        MutAnyOrigin]()
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm sp, imm op}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[i] = Int(sp[i])

    host_parallelize(body, units)
    return out^


def fg_expand(dur: F64P, codes: F64P, wt: F64P, x: F64P, n: Int, p: Int, cause: Float64) raises -> FgRows:
    """The Fine-Gray rows of n subjects on the host column (module docstring); raises when no subject has the cause
    of interest."""
    var out = FgRows()
    out.p = p
    var t_max = largest_where(dur, codes, n, cause)
    if not (t_max > 0.0):
        raise Error("ValueError: FineGrayFitter: no subject has an event of the cause of interest")
    out.t_max = t_max
    var dw = wp(Int(dur))
    var cw = wp(Int(codes))
    var ww = wp(Int(wt))
    var xw = wp(Int(x))
    var tmw = bitcast[DType.uint64](t_max)
    var cause_w = bitcast[DType.uint64](cause)
    var sorted_ids = sort_ids(dur, n)
    var seg_starts = segments(dur, sorted_ids)
    var u_count = len(seg_starts) - 1
    var ids = _as_i32(sorted_ids)
    var starts = _as_i32(seg_starts)
    var idw = ip(Int(ids.unsafe_ptr()))
    var stw = ip(Int(starts.unsafe_ptr()))
    var seg_of = List[Int32](length=max(n, 1), fill=Int32(0))
    var sow = ip(Int(seg_of.unsafe_ptr()))
    var seg_t = List[Float64](length=u_count, fill=0.0)
    var cen = List[Float64](length=u_count, fill=0.0)
    var rem = List[Float64](length=u_count, fill=0.0)
    var shifted = List[Float64](length=u_count, fill=0.0)
    var sgt = wp(Int(seg_t.unsafe_ptr()))
    var cnw = wp(Int(cen.unsafe_ptr()))
    var rmw = wp(Int(rem.unsafe_ptr()))
    var shw = wp(Int(shifted.unsafe_ptr()))
    var u_units = tasks_for(u_count, n)
    var u_chunk = host_predict_chunk(u_count, u_units)

    def table(unit: Int) {imm u_chunk, imm u_count, imm idw, imm stw, imm dw, imm cw, imm ww, imm sow, imm sgt,
                          imm rmw, imm cnw}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            fg_table_body(s, idw, stw, dw, cw, ww, sow, sgt, rmw, cnw)

    host_parallelize(table, u_units)

    def shift(unit: Int) {imm u_chunk, imm u_count, imm rmw, imm shw}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            fg_shift_body(s, rmw, shw)

    host_parallelize(shift, u_units)
    var first = List[Int8](length=max(u_count, 1), fill=Int8(0))
    first[0] = Int8(1)
    seg_scan(F64P(unsafe_from_address=Int(shifted.unsafe_ptr())), u_count, 1, 0, 1,
             I8P(unsafe_from_address=Int(first.unsafe_ptr())))
    var tot = List[Float64](length=1, fill=0.0)
    var tw = wp(Int(tot.unsafe_ptr()))
    fg_total_body(shw, rmw, u_count, tw)
    var lg = List[Float64](length=2 * u_count, fill=0.0)
    var lgw = wp(Int(lg.unsafe_ptr()))

    def terms(unit: Int) {imm u_chunk, imm u_count, imm shw, imm cnw, imm lgw, imm tw}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            fg_terms_body(s, shw, cnw, lgw, tw)

    host_parallelize(terms, u_units)
    seg_scan(F64P(unsafe_from_address=Int(lg.unsafe_ptr())), u_count, 2, 0, 2,
             I8P(unsafe_from_address=Int(first.unsafe_ptr())))
    var g_seg = List[Float64](length=u_count, fill=0.0)
    var gsw = wp(Int(g_seg.unsafe_ptr()))
    var flags = List[Int8](length=max(u_count, 1), fill=Int8(0))
    var flw = bp(Int(flags.unsafe_ptr()))

    def curve(unit: Int) {imm u_chunk, imm u_count, imm lgw, imm gsw, imm cnw, imm flw}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            fg_curve_body(s, lgw, gsw)
            fg_flag_body(s, cnw, flw)

    host_parallelize(curve, u_units)
    # the censoring jumps, ascending segment indices, then u_count
    var jump_list = flag_starts(I8P(unsafe_from_address=Int(flags.unsafe_ptr())), u_count)
    var n_jumps = len(jump_list) - 1
    out.jumps = n_jumps
    var jumps = _as_i32(jump_list)
    var jpw = ip(Int(jumps.unsafe_ptr()))
    var q_max = fg_qmax_body(jpw, n_jumps, sgt, tmw)
    # the rows per subject, their offsets, then the rows
    var counts = List[Int32](length=max(n, 1), fill=Int32(1))
    var cow = ip(Int(counts.unsafe_ptr()))
    var units = tasks_for(n, n * 4)
    var chunk = host_predict_chunk(n, units)

    def count_rows(unit: Int) {imm chunk, imm n, imm dw, imm cw, imm cause_w, imm tmw, imm sow, imm gsw, imm jpw,
                               imm n_jumps, imm q_max, imm cow}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            fg_count_body(i, dw, cw, cause_w, tmw, sow, gsw, jpw, n_jumps, q_max, cow)

    host_parallelize(count_rows, units)
    var offs = _as_i32(int_offsets(_as_int(counts, n)))
    var total = Int(offs[n])
    out.allocate(total, p)
    out.t_max = t_max
    out.jumps = n_jumps
    var ofw = ip(Int(offs.unsafe_ptr()))
    var dxw = wp(Int(out.x.unsafe_ptr()))
    var dsw = wp(Int(out.start.unsafe_ptr()))
    var dtw = wp(Int(out.stop.unsafe_ptr()))
    var dew = wp(Int(out.status.unsafe_ptr()))
    var dww = wp(Int(out.weight.unsafe_ptr()))
    var dbw = wp(Int(out.subject.unsafe_ptr()))

    def fill(unit: Int) {imm chunk, imm n, imm dw, imm cw, imm ww, imm xw, imm p, imm cause_w, imm tmw, imm sow,
                         imm sgt, imm gsw, imm jpw, imm n_jumps, imm q_max, imm ofw, imm dxw, imm dsw, imm dtw, imm dew,
                         imm dww, imm dbw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            fg_rows_body(i, dw, cw, ww, xw, p, cause_w, tmw, sow, sgt, gsw, jpw, n_jumps, q_max, ofw, dxw, dsw,
                         dtw, dew, dww, dbw)

    host_parallelize(fill, units)
    _ = len(ids)
    _ = len(starts)
    _ = len(seg_of)
    _ = len(seg_t)
    _ = len(cen)
    _ = len(rem)
    _ = len(shifted)
    _ = len(tot)
    _ = len(lg)
    _ = len(g_seg)
    _ = len(flags)
    _ = len(first)
    _ = len(jumps)
    _ = len(counts)
    _ = len(offs)
    return out^


# ================================================================ the row request of the survx GPU image's table

#: The request words of a Fine-Gray row expansion run by `x_survx_native_api_v1` (the GPU image: survx/survx_device.mojo
#: `fg_expand_device`; the host binding: `fg_expand_run_host`). The door owns every buffer for the call. The output
#: buffers hold FGW_CAP rows; when the expansion has more, only the scalars are written (the row count first) and the
#: door calls again with that capacity (a second expansion, once per fit, only when the first room was short).
comptime RUN_FG_ROWS = 6
comptime FGW_OP = 0
comptime FGW_N = 1
comptime FGW_P = 2
comptime FGW_DUR = 3
comptime FGW_CODES = 4
comptime FGW_WT = 5
comptime FGW_X = 6
comptime FGW_CAUSE = 7  # a binary64 word
comptime FGW_CAP = 8
comptime FGW_OX = 9
comptime FGW_OSTART = 10
comptime FGW_OSTOP = 11
comptime FGW_OSTATUS = 12
comptime FGW_OWEIGHT = 13
comptime FGW_OSUBJECT = 14
comptime FGW_OSCALARS = 15  # out: row count, t_max, censoring jumps (binary64 words)
comptime FGW_LEN = 16


def _copy_words(src: List[Float64], dst_addr: Int, count: Int):
    var d = F64P(unsafe_from_address=dst_addr)
    for k in range(count):  # driver-loop: one copy of a column of the rows into the door's buffer
        d[k] = src[k]


def fg_expand_run_host(r: MutPointer[Int, MutAnyOrigin]) raises:
    """A row request on the host column (the host binding's `x_survx_run`): `fg_expand`, then the rows into the
    door's buffers when they fit."""
    var n = r[FGW_N]
    var p = r[FGW_P]
    var rows = fg_expand(F64P(unsafe_from_address=r[FGW_DUR]), F64P(unsafe_from_address=r[FGW_CODES]),
                         F64P(unsafe_from_address=r[FGW_WT]), F64P(unsafe_from_address=r[FGW_X]), n, p,
                         bitcast[DType.float64](Int64(r[FGW_CAUSE])))
    var sc = F64P(unsafe_from_address=r[FGW_OSCALARS])
    sc[0] = Float64(rows.count)
    sc[1] = rows.t_max
    sc[2] = Float64(rows.jumps)
    if rows.count > r[FGW_CAP]:
        return
    _copy_words(rows.x, r[FGW_OX], rows.count * p)
    _copy_words(rows.start, r[FGW_OSTART], rows.count)
    _copy_words(rows.stop, r[FGW_OSTOP], rows.count)
    _copy_words(rows.status, r[FGW_OSTATUS], rows.count)
    _copy_words(rows.weight, r[FGW_OWEIGHT], rows.count)
    _copy_words(rows.subject, r[FGW_OSUBJECT], rows.count)
