# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The log-rank test's unit bodies over binary64 words, one body per step for the host column and the device column
(lane cov-audit-all, 2026-12-01, the GPU-gap round: AGENTS.md "One body per operation").

survival/logrank.mojo runs these bodies across the host cores (host_parallelize, one unit per call of a body);
survival/survival_device.mojo launches them one unit per device thread. Each body is the statement of the host
closure it replaced, with every float operation through survival/w64.mojo (the host's IEEE double operation on the
bitcast word, `pinned_mul_f64` for products, portable exp / log / pow; on the Apple GPU core/soft_f64.mojo's correctly
rounded integer arithmetic), so the two columns write the same words. Integer indices are Int32 words (at most
2^31 - 1 subjects, as the device sort assumes).

The steps (logrank.mojo's module note has the formulas):
  prep          one subject: the duration and the event flag truncated at t_0
  count         one unique time: the weighted removals and events per group, the time's subjects in sorted order
  risk_part     one (group, chunk): the chunk's removals
  risk_offsets  one group: each chunk's offset and the group's whole weight, chunk order
  risk          one (group, chunk): the weight at risk at each time
  totals        one unique time: N, D and the Wilcoxon / Tarone-Ware weight
  peto_part, peto_offsets, peto_scan            the Peto weights' blocked product
  fh_plain, fh_count_part, fh_removed, fh_log_terms, fh_offsets, fh_scan     the Fleming-Harrington weights
  factors       one unique time: w^2 D (N - D) / (N - 1) / N^2
  z_part, z_total, v_part, v_total              Z and V as blocked sums
A body with "offsets" or "total" in its name folds over the chunks in chunk order: one unit per group (or entry), or
the single unit 0; the chunk count is the number of unique times over SURV_SCAN_CHUNK, a size, never a data value.
No module state, no GPU import: the host binding compiles this file unchanged.
"""
from survival.common import SURV_SCAN_CHUNK
from survival.w64 import (
    WP64, IP32, W_ZERO, W_ONE, wadd, wsub, wmul, wdiv, wexp, wlog, wsqrt, wpow, wlt, wle, wgt, weq, wint,
)

comptime LRB_LOGRANK = 0
comptime LRB_WILCOXON = 1
comptime LRB_TARONE_WARE = 2
comptime LRB_PETO = 3
comptime LRB_FLEMING_HARRINGTON = 4


@always_inline
def lr_nonzero(w: UInt64) -> Bool:
    """x != 0.0 for a non-NaN word (+0 and -0 are zero)."""
    return not weq(w, W_ZERO)


@always_inline
def lr_powd(x: UInt64, p: UInt64) -> UInt64:
    """survival/common.mojo `powd` over words: 0^0 = 1, 0^p = 0, x^1 = x, else the portable pow."""
    if weq(p, W_ZERO):
        return W_ONE
    if wle(x, W_ZERO):
        return W_ZERO
    if weq(p, W_ONE):
        return x
    return wpow(x, p)


@always_inline
def lr_prep_body(i: Int, dur: WP64, ev: WP64, has_t0: Bool, t0: UInt64, tp: WP64, ep: WP64):
    var t = dur[unsafe_offset=i]
    var e = W_ONE if lr_nonzero(ev[unsafe_offset=i]) else W_ZERO
    if has_t0 and wgt(t, t0):
        t = t0
        e = W_ZERO
    tp[unsafe_offset=i] = t
    ep[unsafe_offset=i] = e


@always_inline
def lr_count_body(s: Int, k: Int, ids: IP32, starts: IP32, ep: WP64, wt: WP64, codes: IP32, dp: WP64, rp: WP64):
    for j in range(Int(starts[unsafe_offset=s]), Int(starts[unsafe_offset=s + 1])):  # the time's subjects, ascending index
        var i = Int(ids[unsafe_offset=j])
        var g = Int(codes[unsafe_offset=i])
        var w = wt[unsafe_offset=i]
        rp[unsafe_offset=s * k + g] = wadd(rp[unsafe_offset=s * k + g], w)
        if lr_nonzero(ep[unsafe_offset=i]):
            dp[unsafe_offset=s * k + g] = wadd(dp[unsafe_offset=s * k + g], w)


@always_inline
def lr_risk_part_body(unit: Int, nc: Int, k: Int, s_count: Int, rp: WP64, rtp: WP64):
    var g = unit // nc
    var c = unit - g * nc
    var acc = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
        acc = wadd(acc, rp[unsafe_offset=s * k + g])
    rtp[unsafe_offset=unit] = acc


@always_inline
def lr_risk_offsets_body(g: Int, nc: Int, rtp: WP64, rop: WP64, gtp: WP64):
    var total = W_ZERO
    for c in range(nc):  # driver-loop: over the scan chunks (the group's whole weight, chunk order)
        rop[unsafe_offset=g * nc + c] = total
        total = wadd(total, rtp[unsafe_offset=g * nc + c])
    gtp[unsafe_offset=g] = total


@always_inline
def lr_risk_body(unit: Int, nc: Int, k: Int, s_count: Int, rp: WP64, ap: WP64, rop: WP64, gtp: WP64):
    var g = unit // nc
    var c = unit - g * nc
    var total = gtp[unsafe_offset=g]
    var left = rop[unsafe_offset=unit]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
        ap[unsafe_offset=s * k + g] = wsub(total, left)
        left = wadd(left, rp[unsafe_offset=s * k + g])


@always_inline
def lr_totals_body(s: Int, k: Int, weighting: Int, dp: WP64, ap: WP64, np_: WP64, dd: WP64, wp_: WP64):
    var nn = W_ZERO
    var de = W_ZERO
    for g in range(k):  # small-loop(groups: one fixed order)
        nn = wadd(nn, ap[unsafe_offset=s * k + g])
        de = wadd(de, dp[unsafe_offset=s * k + g])
    np_[unsafe_offset=s] = nn
    dd[unsafe_offset=s] = de
    if weighting == LRB_WILCOXON:
        wp_[unsafe_offset=s] = nn
    elif weighting == LRB_TARONE_WARE:
        wp_[unsafe_offset=s] = wsqrt(nn)


@always_inline
def _peto_term(dd: WP64, np_: WP64, s: Int) -> UInt64:
    """1 - D / (N + 1) at time s."""
    return wsub(W_ONE, wdiv(dd[unsafe_offset=s], wadd(np_[unsafe_offset=s], W_ONE)))


@always_inline
def lr_peto_part_body(c: Int, s_count: Int, np_: WP64, dd: WP64, ptp: WP64):
    var acc = W_ONE
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
        acc = wmul(acc, _peto_term(dd, np_, s))
    ptp[unsafe_offset=c] = acc


@always_inline
def lr_peto_offsets_body(nc: Int, ptp: WP64, pop: WP64):
    var off = W_ONE
    for c in range(nc):  # driver-loop: over the scan chunks (each chunk's offset, chunk order)
        pop[unsafe_offset=c] = off
        off = wmul(off, ptp[unsafe_offset=c])


@always_inline
def lr_peto_scan_body(c: Int, s_count: Int, np_: WP64, dd: WP64, wp_: WP64, pop: WP64):
    var running = pop[unsafe_offset=c]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
        running = wmul(running, _peto_term(dd, np_, s))
        wp_[unsafe_offset=s] = running


@always_inline
def lr_fh_plain_body(s: Int, ids: IP32, starts: IP32, ev: WP64, ep: WP64, cnp: WP64, cep: WP64):
    """The time's subjects and its unweighted events (an event flag of magnitude at least one: lifelines reads the
    flags as integers)."""
    var e = W_ZERO
    for j in range(Int(starts[unsafe_offset=s]), Int(starts[unsafe_offset=s + 1])):  # the time's subjects
        var i = Int(ids[unsafe_offset=j])
        if lr_nonzero(ep[unsafe_offset=i]) and (wle(W_ONE, ev[unsafe_offset=i]) or wle(ev[unsafe_offset=i], UInt64(0xBFF0000000000000))):
            e = wadd(e, W_ONE)
    cnp[unsafe_offset=s] = wint(Int(starts[unsafe_offset=s + 1]) - Int(starts[unsafe_offset=s]))
    cep[unsafe_offset=s] = e


@always_inline
def lr_fh_count_part_body(c: Int, s_count: Int, cnp: WP64, ctp: WP64):
    var acc = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
        acc = wadd(acc, cnp[unsafe_offset=s])
    ctp[unsafe_offset=c] = acc


@always_inline
def lr_fh_removed_body(nc: Int, ctp: WP64, lop: WP64):
    var removed = W_ZERO
    for c in range(nc):  # driver-loop: over the scan chunks (each chunk's removals before it, chunk order)
        lop[unsafe_offset=c] = removed
        removed = wadd(removed, ctp[unsafe_offset=c])


@always_inline
def lr_fh_log_terms_body(c: Int, s_count: Int, n_all: UInt64, cnp: WP64, cep: WP64, lop: WP64, lsp: WP64,
                         ltp: WP64, cdp: IP32):
    var at_risk = wsub(n_all, lop[unsafe_offset=c])
    var acc = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
        if wgt(cep[unsafe_offset=s], W_ZERO):
            var rest = wsub(at_risk, cep[unsafe_offset=s])
            if wgt(rest, W_ZERO):
                lsp[unsafe_offset=s] = wsub(wlog(rest), wlog(at_risk))
                acc = wadd(acc, lsp[unsafe_offset=s])
            elif Int(cdp[unsafe_offset=c]) == s_count:
                cdp[unsafe_offset=c] = Int32(s)
        at_risk = wsub(at_risk, cnp[unsafe_offset=s])
    ltp[unsafe_offset=c] = acc


@always_inline
def lr_fh_offsets_body(nc: Int, s_count: Int, ltp: WP64, lop: WP64, cdp: IP32, dead: IP32):
    """The first time whose events take every subject at risk (into dead[0]) and each chunk's log offset (into lop,
    over the removals it held)."""
    var dead_at = s_count
    var lsum = W_ZERO
    for c in range(nc):  # driver-loop: over the scan chunks (the first dead time, each chunk's log offset)
        if Int(cdp[unsafe_offset=c]) < dead_at:
            dead_at = Int(cdp[unsafe_offset=c])
        lop[unsafe_offset=c] = lsum
        lsum = wadd(lsum, ltp[unsafe_offset=c])
    dead[unsafe_offset=0] = Int32(dead_at)


@always_inline
def lr_fh_scan_body(c: Int, s_count: Int, dead_at: Int, cep: WP64, lsp: WP64, lop: WP64, wp_: WP64, p: UInt64,
                    q: UInt64):
    var log_before = lop[unsafe_offset=c]
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times
        var before = W_ZERO if s > dead_at else wexp(log_before)
        wp_[unsafe_offset=s] = wmul(lr_powd(before, p), lr_powd(wsub(W_ONE, before), q))
        if wgt(cep[unsafe_offset=s], W_ZERO):
            log_before = wadd(log_before, lsp[unsafe_offset=s])


@always_inline
def lr_factors_body(s: Int, np_: WP64, dd: WP64, wp_: WP64, fp_: WP64):
    var nn = np_[unsafe_offset=s]
    var de = dd[unsafe_offset=s]
    # statistics.py:837-839: the ratio's inf / NaN at N = 1 is 1; for N < 1 the factor is negative, its square root
    # NaN, and lifelines' fillna(0) drops the time from V
    if wle(W_ONE, nn) and wgt(de, W_ZERO):
        var ratio = wdiv(wsub(nn, de), wsub(nn, W_ONE)) if not weq(nn, W_ONE) else W_ONE
        fp_[unsafe_offset=s] = wdiv(wmul(wmul(wmul(wp_[unsafe_offset=s], wp_[unsafe_offset=s]), ratio), de), wmul(nn, nn))


@always_inline
def lr_z_part_body(unit: Int, nc: Int, k: Int, s_count: Int, dp: WP64, ap: WP64, np_: WP64, dd: WP64, wp_: WP64,
                   zpp: WP64):
    var g = unit // nc
    var c = unit - g * nc
    var acc = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
        var nn = np_[unsafe_offset=s]
        if wgt(nn, W_ZERO) and wgt(dd[unsafe_offset=s], W_ZERO):
            acc = wadd(acc, wmul(wp_[unsafe_offset=s], wsub(dp[unsafe_offset=s * k + g], wmul(ap[unsafe_offset=s * k + g], wdiv(dd[unsafe_offset=s], nn)))))
    zpp[unsafe_offset=unit] = acc


@always_inline
def lr_z_total_body(g: Int, nc: Int, zpp: WP64, zp: WP64):
    var acc = W_ZERO
    for c in range(nc):  # driver-loop: over the scan chunks (chunk order)
        acc = wadd(acc, zpp[unsafe_offset=g * nc + c])
    zp[unsafe_offset=g] = acc


@always_inline
def lr_v_part_body(unit: Int, nc: Int, km1: Int, k: Int, s_count: Int, ap: WP64, np_: WP64, fp_: WP64, vpp: WP64):
    var e = unit // nc
    var c = unit - e * nc
    var a = e // km1
    var b = e - a * km1
    var acc = W_ZERO
    for s in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, s_count)):  # the chunk's times, ascending
        var f = fp_[unsafe_offset=s]
        if lr_nonzero(f):
            var na = ap[unsafe_offset=s * k + a]
            var cross = wsub(np_[unsafe_offset=s] if a == b else W_ZERO, ap[unsafe_offset=s * k + b])
            acc = wadd(acc, wmul(wmul(f, na), cross))
    vpp[unsafe_offset=unit] = acc


@always_inline
def lr_v_total_body(e: Int, nc: Int, vpp: WP64, vp: WP64):
    var acc = W_ZERO
    for c in range(nc):  # driver-loop: over the scan chunks (chunk order)
        acc = wadd(acc, vpp[unsafe_offset=e * nc + c])
    vp[unsafe_offset=e] = acc
