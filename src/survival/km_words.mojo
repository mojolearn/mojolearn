# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE KAPLAN-MEIER UNITS over binary64 words, one body for the host cores and every GPU kernel (lane gpu-owed,
2026-12-02). survival/km.mojo (the host column) and survival/km_device.mojo (the device column) run these units;
before, the estimator ran on the host only and device='gpu' was refused by name.

The arithmetic is survival/w64.mojo's (the binary64 unit on the host, NVIDIA and AMD with every product pinned and
exp / log the portable functions; soft binary64 on Apple), each unit the statement-for-statement word form of the
host loop it replaced (survival/km.mojo before this lane: `mul` = `wmul`, `logd` / `expd` = `wlog` / `wexp`, `sqrtd`
= `_ksqrt`, `canon_nan` = `_kcanon`), so the host column keeps its words and the device columns equal them.

THE UNITS (module docstring of survival/km.mojo has the estimator; SURV_SCAN_CHUNK rows per scan chunk):
  km_min_unit / km_base       the common birth time min(0, min durations) (exact: any split gives the word)
  km_key_unit                 the sort keys: the durations, then the entry times (or the one birth time)
  km_row_unit                 one table row (unique time): removed, observed, censored, entrance, the time
  km_sum_unit                 one chunk's ascending sum of a column (removed, entrance)
  km_base_entrance            the whole weight into the birth row's entrance (no entry; the chunks in order)
  km_risk_offsets             each chunk's entered / left offsets (chunk order)
  km_risk_scan_unit           one chunk's at-risk counts
  km_terms_unit               one chunk's log and Greenwood terms, their sums, its first dead row
  km_scan_offsets             each chunk's log / Greenwood offsets and the first dead row
  km_curve_scan_unit          one chunk's survival and Greenwood values on the table rows
  km_read_unit                one output time: the step read, the band, the cumulative density and its band
  km_quantile                 a curve's q time (lifelines `qth_survival_time`)
  km_exhaust_part_unit / km_exhaust_pick  lifelines' left-truncation check (each chunk's lowest net row, then the
                              chunks in order)
  km_at_part_unit / km_at_offsets / km_at_scan_unit / km_at_unit  a fitted curve read at points (the at-risk
                              prefix as a blocked scan, then one point per unit)
No module state. Nothing here allocates, launches or reads Python.
"""
from core.d64_words import dto_int
from survival.common import SURV_SCAN_CHUNK, SURV_NAN_WORD
from survival.w64 import (
    WP64, W_ZERO, W_ONE, W_SIGN, W_INF, wadd, wsub, wmul, wdiv, wexp, wlog, wsqrt, wlt, wle, wgt, weq, wint,
    w_between, w_last_at_or_before,
)

comptime IP64 = MutPointer[Int64, MutAnyOrigin]

comptime KM_CI_LOGLOG = 0
comptime KM_CI_LOG = 1
comptime KM_CI_PLAIN = 2

comptime KM_AT_SURVIVAL = 0
comptime KM_AT_CDF = 1
comptime KM_AT_PERCENTILE = 2
comptime KM_AT_RISK_COUNTS = 3

#: the columns of the published event table (`event_table_`), one row per unique time
comptime KM_TABLE_COLUMNS = 6
comptime KM_COL_TIME = 0
comptime KM_COL_REMOVED = 1
comptime KM_COL_OBSERVED = 2
comptime KM_COL_CENSORED = 3
comptime KM_COL_ENTRANCE = 4
comptime KM_COL_AT_RISK = 5

comptime _W_NEG_ONE = UInt64(0xBFF0000000000000)


@always_inline
def km_chunks(n: Int) -> Int:
    return max(1, (n + SURV_SCAN_CHUNK - 1) // SURV_SCAN_CHUNK)


@always_inline
def _kisnan(w: UInt64) -> Bool:
    return (w & ~W_SIGN) > W_INF


@always_inline
def _kcanon(w: UInt64) -> UInt64:
    """survival/common.mojo `canon_nan`: the one NaN word."""
    return SURV_NAN_WORD if _kisnan(w) else w


@always_inline
def _ksqrt(w: UInt64) -> UInt64:
    """survival/common.mojo `sqrtd`: the IEEE square root, the one NaN word for a negative or NaN operand."""
    if _kisnan(w) or wlt(w, W_ZERO):
        return SURV_NAN_WORD
    return wsqrt(w)


@always_inline
def _ktrunc(w: UInt64) -> UInt64:
    """Float64(Int(x)): the integer part, toward zero (|x| < 2^53)."""
    return wint(dto_int(w))


# ---------------------------------------------------------------- the event table


@always_inline
def km_min_unit(c: Int, dur: WP64, n: Int, part: WP64):
    """Chunk c's smallest duration."""
    var lo = c * SURV_SCAN_CHUNK
    var hi = min(lo + SURV_SCAN_CHUNK, n)
    var best = dur[unsafe_offset=lo]
    for i in range(lo, hi):  # the chunk's durations
        if wlt(dur[unsafe_offset=i], best):
            best = dur[unsafe_offset=i]
    part[unsafe_offset=c] = best


def km_base(nc: Int, part: WP64) -> UInt64:
    """min(0, every chunk's smallest duration): lifelines' birth time (one unit over the chunks)."""
    var base = W_ZERO
    for c in range(nc):  # the chunks
        if wlt(part[unsafe_offset=c], base):
            base = part[unsafe_offset=c]
    return base


@always_inline
def km_key_unit(i: Int, n: Int, dur: WP64, entry: WP64, has_entry: Bool, base: UInt64, keys: WP64):
    """Subject i's keys: its duration at i, its entry time at n + i (without entry, subject 0 writes the one birth
    time at n)."""
    keys[unsafe_offset=i] = dur[unsafe_offset=i]
    if has_entry:
        keys[unsafe_offset=n + i] = entry[unsafe_offset=i]
    elif i == 0:
        keys[unsafe_offset=n] = base


@always_inline
def km_row_unit(s: Int, n: Int, ids: IP64, starts: IP64, keys: WP64, wt: WP64, ev: WP64, has_entry: Bool,
                times: WP64, removed: WP64, observed: WP64, censored: WP64, entrance: WP64, base_seg: IP64):
    """Table row s (the sorted positions [starts[s], starts[s + 1]), ascending (time, index)): its time, the removed
    and observed weight, the censored count (the integer part of removed - observed, lifelines utils/__init__.py:526),
    the entering weight; the row holding the birth key (no entry) writes its index to base_seg[0]."""
    var rem = W_ZERO
    var obs = W_ZERO
    var ent = W_ZERO
    for j in range(Int(starts[unsafe_offset=s]), Int(starts[unsafe_offset=s + 1])):  # the row's subjects, ascending (time, index)
        var k = Int(ids[unsafe_offset=j])
        if k < n:
            var w = wt[unsafe_offset=k]
            rem = wadd(rem, w)
            # lifelines utils/__init__.py:913 reads the KM flags with `.astype(int)` (0.5 is censored)
            if wle(W_ONE, ev[unsafe_offset=k]) or wle(ev[unsafe_offset=k], _W_NEG_ONE):
                obs = wadd(obs, w)
        elif has_entry:
            ent = wadd(ent, wt[unsafe_offset=k - n])
        else:
            base_seg[unsafe_offset=0] = Int64(s)
    times[unsafe_offset=s] = keys[unsafe_offset=Int(ids[unsafe_offset=Int(starts[unsafe_offset=s])])]
    removed[unsafe_offset=s] = rem
    observed[unsafe_offset=s] = obs
    censored[unsafe_offset=s] = _ktrunc(wsub(rem, obs))
    entrance[unsafe_offset=s] = ent


@always_inline
def km_sum_unit(c: Int, count: Int, col: WP64, dst: WP64):
    """Chunk c's ascending sum of `col` into dst[0]."""
    var acc = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, count)):  # the chunk's rows, ascending
        acc = wadd(acc, col[unsafe_offset=s])
    dst[unsafe_offset=0] = acc


def km_base_entrance(nc: Int, tots: WP64, base_seg: IP64, entrance: WP64):
    """No entry: the whole weight (the chunks' removals, chunk order) enters at the birth row."""
    var total = W_ZERO
    for c in range(nc):  # the scan chunks
        total = wadd(total, tots[unsafe_offset=2 * c + 1])
    entrance[unsafe_offset=Int(base_seg[unsafe_offset=0])] = total


@always_inline
def km_risk_offsets(nc: Int, tots: WP64, offs: WP64):
    """Each chunk's entered and left offsets (chunk order). Inlined: Aalen-Johansen's kernel and host pass, which read
    this body since lane w1029, had their own copy inlined (audit w1029a)."""
    var e_off = W_ZERO
    var l_off = W_ZERO
    for c in range(nc):  # the scan chunks
        offs[unsafe_offset=2 * c] = e_off
        offs[unsafe_offset=2 * c + 1] = l_off
        e_off = wadd(e_off, tots[unsafe_offset=2 * c])
        l_off = wadd(l_off, tots[unsafe_offset=2 * c + 1])


@always_inline
def km_risk_scan_unit(c: Int, count: Int, removed: WP64, entrance: WP64, offs: WP64, at_risk: WP64):
    var entered = offs[unsafe_offset=2 * c]
    var left = offs[unsafe_offset=2 * c + 1]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, count)):  # the chunk's rows, ascending
        entered = wadd(entered, entrance[unsafe_offset=s])
        at_risk[unsafe_offset=s] = wsub(entered, left)
        left = wadd(left, removed[unsafe_offset=s])


# ---------------------------------------------------------------- the curve on the table rows


@always_inline
def km_log_term(at_risk: UInt64, deaths: UInt64, mut emptied: Bool) -> UInt64:
    """log((n - d) / n) as log(n - d) - log(n), a time's step of the logarithm of the product-limit curve; 0 with nobody at risk,
    and 0 with `emptied` set where the deaths take the whole risk set. The one body of the Kaplan-Meier fit and of the
    Aalen-Johansen estimator's overall survival (survx/aj.mojo; lane w886)."""
    var rest = wsub(at_risk, deaths)
    if not wgt(at_risk, W_ZERO):
        return W_ZERO
    if wgt(rest, W_ZERO):
        return wsub(wlog(rest), wlog(at_risk))
    if weq(rest, W_ZERO):
        emptied = True
    return W_ZERO


@always_inline
def km_terms_unit(c: Int, count: Int, observed: WP64, at_risk: WP64, entrance: WP64, lt: WP64, gt: WP64, tots: WP64,
                  first_dead: IP64):
    """Chunk c's log terms log(n - d) - log(n) and Greenwood terms d / (floor(n) (floor(n) - d)) (survival/km.mojo
    THE ESTIMATE), their sums, and its first row whose events take its whole population."""
    var lsum = W_ZERO
    var gsum = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, count)):  # the chunk's rows, ascending
        var d = observed[unsafe_offset=s]
        if wgt(d, W_ZERO):
            # lifelines 0.30.3 utils/__init__.py:873-881: the population less the subjects entering at that time
            # (except the first row)
            var at = wsub(at_risk[unsafe_offset=s], entrance[unsafe_offset=s] if s > 0 else W_ZERO)
            var emptied = False
            lt[unsafe_offset=s] = km_log_term(at, d, emptied)
            lsum = wadd(lsum, lt[unsafe_offset=s])
            if emptied and Int(first_dead[unsafe_offset=c]) == count:
                first_dead[unsafe_offset=c] = Int64(s)
            # kaplan_meier_fitter.py:537-540: an infinite term read as 0 and an undefined one skipped
            var whole = _ktrunc(at) if wle(W_ZERO, at) else at
            var term = wdiv(d, wmul(whole, wsub(whole, d)))
            if (term & ~W_SIGN) < W_INF:
                gt[unsafe_offset=s] = term
                gsum = wadd(gsum, term)
    tots[unsafe_offset=2 * c] = lsum
    tots[unsafe_offset=2 * c + 1] = gsum


def km_scan_offsets(nc: Int, count: Int, tots: WP64, first_dead: IP64, offs: WP64, dead_at: IP64):
    """Each chunk's log and Greenwood offsets (chunk order) and the first dead row of the table."""
    var dead = count
    var l_off = W_ZERO
    var g_off = W_ZERO
    for c in range(nc):  # the scan chunks
        if Int(first_dead[unsafe_offset=c]) < dead:
            dead = Int(first_dead[unsafe_offset=c])
        offs[unsafe_offset=2 * c] = l_off
        offs[unsafe_offset=2 * c + 1] = g_off
        l_off = wadd(l_off, tots[unsafe_offset=2 * c])
        g_off = wadd(g_off, tots[unsafe_offset=2 * c + 1])
    dead_at[unsafe_offset=0] = Int64(dead)


@always_inline
def km_curve_scan_unit(c: Int, count: Int, dead_at: Int, observed: WP64, lt: WP64, gt: WP64, offs: WP64, row_s: WP64,
                       row_v: WP64):
    var log_s = offs[unsafe_offset=2 * c]
    var green = offs[unsafe_offset=2 * c + 1]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, count)):  # the chunk's rows, ascending
        if wgt(observed[unsafe_offset=s], W_ZERO):
            log_s = wadd(log_s, lt[unsafe_offset=s])
            green = wadd(green, gt[unsafe_offset=s])
        row_s[unsafe_offset=s] = W_ZERO if s >= dead_at else wexp(log_s)
        row_v[unsafe_offset=s] = green


# ---------------------------------------------------------------- the output timeline


@always_inline
def km_band_lower(sv: UInt64, vv: UInt64, z: UInt64, ci: Int) -> UInt64:
    """The band's lower word at survival sv, Greenwood variance vv (survival/km.mojo `km_band`)."""
    if wle(W_ONE, sv):
        return W_ONE
    if wle(sv, W_ZERO):
        return W_ZERO
    var se = _ksqrt(vv)
    if ci == KM_CI_LOGLOG:
        var v = wlog(sv)
        var a = wlog(wsub(W_ZERO, v))
        var shift = wdiv(wmul(z, se), v)
        return _kcanon(wexp(wsub(W_ZERO, wexp(wsub(a, shift)))))
    if ci == KM_CI_LOG:
        return _kcanon(wmul(sv, wexp(wsub(W_ZERO, wmul(z, se)))))
    var lo = wsub(sv, wmul(wmul(z, sv), se))
    return lo if wgt(lo, W_ZERO) else W_ZERO


@always_inline
def km_band_upper(sv: UInt64, vv: UInt64, z: UInt64, ci: Int) -> UInt64:
    if wle(W_ONE, sv):
        return W_ONE
    if wle(sv, W_ZERO):
        return W_ZERO
    var se = _ksqrt(vv)
    if ci == KM_CI_LOGLOG:
        var v = wlog(sv)
        var a = wlog(wsub(W_ZERO, v))
        var shift = wdiv(wmul(z, se), v)
        return _kcanon(wexp(wsub(W_ZERO, wexp(wadd(a, shift)))))
    if ci == KM_CI_LOG:
        var up = wmul(sv, wexp(wmul(z, se)))
        return up if wlt(up, W_ONE) else W_ONE
    var hi = wadd(sv, wmul(wmul(z, sv), se))
    return hi if wlt(hi, W_ONE) else W_ONE


@always_inline
def km_read_unit(j: Int, given: Bool, timeline: WP64, times: WP64, row_s: WP64, row_v: WP64, count: Int, z: UInt64,
                 ci: Int, out_t: WP64, out_s: WP64, out_v: WP64, out_band: WP64, out_cdf: WP64, out_cdf_band: WP64):
    """Output time j: the right-continuous step read (S = 1, V = 0 before the first row), the band as (lower,
    upper), the cumulative density 1 - S and its band (1 - upper, 1 - lower) (kaplan_meier_fitter.py:392-394)."""
    var t = timeline[unsafe_offset=j] if given else times[unsafe_offset=j]
    var at = j if not given else w_last_at_or_before(times, count, t)
    var sv = W_ONE
    var vv = W_ZERO
    if at >= 0:
        sv = row_s[unsafe_offset=at]
        vv = row_v[unsafe_offset=at]
    var lo = km_band_lower(sv, vv, z, ci)
    var hi = km_band_upper(sv, vv, z, ci)
    out_t[unsafe_offset=j] = t
    out_s[unsafe_offset=j] = sv
    out_v[unsafe_offset=j] = vv
    out_band[unsafe_offset=2 * j] = lo
    out_band[unsafe_offset=2 * j + 1] = hi
    out_cdf[unsafe_offset=j] = wsub(W_ONE, sv)
    out_cdf_band[unsafe_offset=2 * j] = wsub(W_ONE, hi)
    out_cdf_band[unsafe_offset=2 * j + 1] = wsub(W_ONE, lo)


@always_inline
def km_first_at_or_below(values: WP64, stride: Int, count: Int, q: UInt64) -> Int:
    """survival/common.mojo `first_at_or_below` over words values[i * stride]."""
    var lo = 0
    var hi = count
    while lo < hi:  # log2 count: a binary search
        var mid = (lo + hi) // 2
        if wgt(values[unsafe_offset=mid * stride], q):
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def km_quantile_strided(times: WP64, curve: WP64, stride: Int, count: Int, q: UInt64) -> UInt64:
    """lifelines `qth_survival_time` of the curve curve[i * stride]: +inf when its last value is above q, else the
    time of the first value at or below q (survival/km.mojo `km_quantile_time`)."""
    if count < 1 or wgt(curve[unsafe_offset=(count - 1) * stride], q):
        return W_INF
    var at = km_first_at_or_below(curve, stride, count, q)
    if at >= count:
        return W_INF
    return times[unsafe_offset=at]


@always_inline
def km_quantile(times: WP64, curve: WP64, count: Int, q: UInt64) -> UInt64:
    return km_quantile_strided(times, curve, 1, count, q)


@always_inline
def km_exhaust_part_unit(c: Int, half: Int, at_risk: WP64, removed: WP64, low: WP64, at: IP64):
    """Chunk c of the table's first `half` rows for lifelines' left-truncation check (kaplan_meier_fitter.py:368-379):
    its lowest net weight (at_risk - removed: what entered at or before the row less what left at or before it) and
    the first row holding it (-1 for an empty chunk). One unit per chunk on both columns (lane audit-e-rest: was one
    prefix over half the table on one GPU thread); the net is read from the at-risk scan, so no new fold."""
    var best = -1
    var lo = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, half)):  # the chunk's rows, ascending
        var net = wsub(at_risk[unsafe_offset=s], removed[unsafe_offset=s])
        if best < 0 or wlt(net, lo):
            lo = net
            best = s
    low[unsafe_offset=c] = lo
    at[unsafe_offset=c] = Int64(best)


def km_exhaust_pick(nc: Int, low: WP64, at: IP64) -> Int:
    """lifelines' left-truncation check from the chunks (chunk order; a strict < keeps the first row): the first of
    the first int(rows / 2) table rows where the cumulative entrance less removals is lowest, when that lowest is 0;
    else -1. Comparisons only, so the chunking never moves the answer."""
    var best = -1
    var lo = W_ZERO
    for c in range(nc):  # the scan chunks
        var b = Int(at[unsafe_offset=c])
        if b >= 0 and (best < 0 or wlt(low[unsafe_offset=c], lo)):
            lo = low[unsafe_offset=c]
            best = b
    if best >= 0 and weq(lo, W_ZERO):
        return best
    return -1


# ---------------------------------------------------------------- a fitted curve read at points


@always_inline
def km_at_part_unit(c: Int, table: WP64, table_count: Int, tots: WP64):
    """Chunk c of the published table (3 words per chunk: entered, left, seen), each an ascending sum of its rows.
    One unit per chunk on both columns (lane audit-e-rest: was one running sum over the whole table on one GPU
    thread)."""
    var entered = W_ZERO
    var left = W_ZERO
    var seen = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, table_count)):  # the chunk's rows, ascending
        var row = table.unsafe_offset(s * KM_TABLE_COLUMNS)
        entered = wadd(entered, row[unsafe_offset=KM_COL_ENTRANCE])
        left = wadd(left, row[unsafe_offset=KM_COL_REMOVED])
        seen = wadd(seen, row[unsafe_offset=KM_COL_OBSERVED])
    tots[unsafe_offset=3 * c] = entered
    tots[unsafe_offset=3 * c + 1] = left
    tots[unsafe_offset=3 * c + 2] = seen


def km_at_offsets(nc: Int, tots: WP64, offs: WP64):
    """Each chunk's entered, left and seen offsets (chunk order)."""
    var entered = W_ZERO
    var left = W_ZERO
    var seen = W_ZERO
    for c in range(nc):  # the scan chunks
        offs[unsafe_offset=3 * c] = entered
        offs[unsafe_offset=3 * c + 1] = left
        offs[unsafe_offset=3 * c + 2] = seen
        entered = wadd(entered, tots[unsafe_offset=3 * c])
        left = wadd(left, tots[unsafe_offset=3 * c + 1])
        seen = wadd(seen, tots[unsafe_offset=3 * c + 2])


@always_inline
def km_at_scan_unit(c: Int, table: WP64, table_count: Int, offs: WP64, pre: WP64):
    """Chunk c's at-risk running sums over the published table (3 words per row: entered, left, seen), from the
    chunk's offsets."""
    var entered = offs[unsafe_offset=3 * c]
    var left = offs[unsafe_offset=3 * c + 1]
    var seen = offs[unsafe_offset=3 * c + 2]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, table_count)):  # the chunk's rows, ascending
        var row = table.unsafe_offset(s * KM_TABLE_COLUMNS)
        entered = wadd(entered, row[unsafe_offset=KM_COL_ENTRANCE])
        left = wadd(left, row[unsafe_offset=KM_COL_REMOVED])
        seen = wadd(seen, row[unsafe_offset=KM_COL_OBSERVED])
        pre[unsafe_offset=3 * s] = entered
        pre[unsafe_offset=3 * s + 1] = left
        pre[unsafe_offset=3 * s + 2] = seen


@always_inline
def km_at_unit(j: Int, kind: Int, times: WP64, curve: WP64, count: Int, interpolate: Bool, xs: WP64, dst: WP64,
               table: WP64, table_count: Int, pre: WP64):
    """Point j of a fitted curve's read (survival/km.mojo `km_at` has the kinds)."""
    var x = xs[unsafe_offset=j]
    if kind == KM_AT_PERCENTILE:
        dst[unsafe_offset=j] = km_quantile(times, curve, count, x)
        return
    if kind == KM_AT_RISK_COUNTS:
        var lo = 0
        var hi = table_count
        while lo < hi:  # log2 table rows: the first row after x
            var mid = (lo + hi) // 2
            if wgt(table[unsafe_offset=mid * KM_TABLE_COLUMNS + KM_COL_TIME], x):
                hi = mid
            else:
                lo = mid + 1
        var entered = W_ZERO
        var left = W_ZERO
        var seen = W_ZERO
        if lo > 0:
            entered = pre[unsafe_offset=3 * (lo - 1)]
            left = pre[unsafe_offset=3 * (lo - 1) + 1]
            seen = pre[unsafe_offset=3 * (lo - 1) + 2]
        dst[unsafe_offset=3 * j] = wsub(entered, left)
        dst[unsafe_offset=3 * j + 1] = wsub(left, seen)
        dst[unsafe_offset=3 * j + 2] = seen
        return
    var at = w_last_at_or_before(times, count, x)
    var sv = W_ONE
    if at >= 0:
        sv = w_between(times, curve, count, at, x) if interpolate else curve[unsafe_offset=at]
    dst[unsafe_offset=j] = sv if kind == KM_AT_SURVIVAL else wsub(W_ONE, sv)
