# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTIPLE-TESTING CORRECTIONS OVER FLOAT64 WORDS, one body for the host cores and every GPU kernel (lane
gpu-owed, 2026-12-02): `false_discovery_control` and `multipletests` on the device. Before, both ran in the door on
the host and device='gpu' was refused by name (lane stats-kit-2's core/padjust64.mojo, lane api-gaps-tab's
core/multitest64.mojo).

Every value is a float64 WORD (core/d64_words.mojo: the native double on the host, soft binary64 in a kernel, the
same IEEE word for add, sub, mul, div; `dlog1p` / `dexpm1` below and core/d64_math.mojo `dpow` are core/tails64.mojo's
`log1p64` / `expm1_64` and checks/numerics.mojo's `identical_pow64` statement for statement). The expressions are
core/padjust64.mojo's `_form` / `_step` and core/multitest64.mojo's, operation for operation, so the host column
keeps the words it made (core/padjust64.mojo and core/multitest64.mojo now call these bodies) and every device
column equals them.

THE UNITS (each independent, so the host splits them across the cores and a kernel runs one per thread):
  pj_form_unit         one sorted position's value before the running extremum
  pj_extremum_unit     one chunk's extremum (min for BH / BY, max for Holm / Holm-Sidak)
  pj_starts            the chunks' starts (one unit: a pass over m / PJ_CHUNK words)
  pj_scan_unit         one chunk's running extremum from its start (min and max are exact: the serial pass's words)
  pj_last_at           a value's last sorted position (a binary search; a tied run shares one corrected value)
  pj_set_serial        one whole set in one unit (a set per thread when there are many sets): gather, a bottom-up
                       merge sort (the sorted sequence of the set is unique, so any sort gives the host sort's
                       words), the step, the scatter
  mt_hommel_c_unit,
  mt_hommel_fold_unit  hommel's two passes (one unit per mm, then one per position)
  mt_form_unit, mt_scan_unit, mt_cut_unit, mt_cut_fold, mt_ts_first, mt_ts_stage, mt_decide_unit
                       multipletests' corrected values and reject flags on the sorted set in stages (lane gpu-owed-2,
                       2026-12-02: the running extrema and the step-up / step-down decisions as blocked scans and
                       searches, one unit per position or chunk; was `mt_sorted_words`, one unit per set)
No module state. Nothing here allocates, launches or reads Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, dadd, dsub, dmul, ddiv, dlt, dle, dgt, dneg, dfrom_int, deq, dexp, dlog,
)
from core.d64_math import dpow

comptime PW = MutPointer[UInt64, MutAnyOrigin]
comptime PB = MutPointer[UInt8, MutAnyOrigin]

comptime ADJ_BONFERRONI = 0
comptime ADJ_SIDAK = 1
comptime ADJ_HOLM = 2
comptime ADJ_HOLM_SIDAK = 3
comptime ADJ_BH = 4
comptime ADJ_BY = 5
comptime MT_SIMES_HOCHBERG = 6
comptime MT_HOMMEL = 7
comptime MT_FDR_TSBH = 8
comptime MT_FDR_TSBKY = 9
comptime MT_FDR_GBS = 10

#: multipletests' status words (the state word MT_ST_STATUS)
comptime MT_OK = 0
#: statsmodels' "oops - should not be here" (a two-stage count that went down)
comptime MT_OOPS = 1

#: positions per chunk of the one-wide-set stages (core/padjust64.mojo PADJ_CHUNK)
comptime PJ_CHUNK = 16384


@always_inline
def dlog1p(x: D64) -> D64:
    """log(1 + x) for x > -1: core/tails64.mojo `log1p64` statement for statement (Goldberg: log(u) x / (u - 1),
    u = 1 + x rounded, exact where u == 1; lane gpu-owed, 2026-12-02)."""
    var u = dadd(D64_ONE, x)
    if deq(u, D64_ONE):
        return x
    return dmul(dlog(u), ddiv(x, dsub(u, D64_ONE)))


@always_inline
def dexpm1(x: D64) -> D64:
    """exp(x) - 1: core/tails64.mojo `expm1_64` statement for statement (Kahan: (u - 1) x / log(u), u = exp(x),
    exact where u == 1; lane gpu-owed, 2026-12-02)."""
    var u = dexp(x)
    if deq(u, D64_ONE):
        return x
    var um = dsub(u, D64_ONE)
    if deq(um, dneg(D64_ONE)):
        return dneg(D64_ONE)
    return dmul(um, ddiv(x, dlog(u)))



@always_inline
def pj_chunks(m: Int) -> Int:
    return max(1, (m + PJ_CHUNK - 1) // PJ_CHUNK)


@always_inline
def pj_sidak(p: D64, k: Int) -> D64:
    """1 - (1 - p)^k as -expm1(k log1p(-p)) (statsmodels' spelling), exact near p = 0."""
    return dneg(dexpm1(dmul(dfrom_int(k), dlog1p(dneg(p)))))


@always_inline
def pj_form(method: Int, p: D64, l: Int, m: Int, cm: D64) -> D64:
    """The value at sorted position l before the running extremum (core/padjust64.mojo's forms)."""
    if method == ADJ_BH or method == ADJ_BY:
        var e = ddiv(dfrom_int(l + 1), dfrom_int(m))
        if method == ADJ_BY:
            e = ddiv(e, cm)
        return ddiv(p, e)
    if method == ADJ_HOLM:
        return dmul(p, dfrom_int(m - l))
    if method == ADJ_HOLM_SIDAK:
        return pj_sidak(p, m - l)
    if method == ADJ_BONFERRONI:
        var v = dmul(p, dfrom_int(m))
        return v if dlt(v, D64_ONE) else D64_ONE
    return pj_sidak(p, m)


def pj_step(srt: PW, m: Int, method: Int, cm: D64, q: PW):
    """The corrected value at each of the m ascending positions `srt` into q, serially (core/padjust64.mojo
    `_step`): BH / BY's running minimum from the top (starting at 1), Holm / Holm-Sidak's running maximum from the
    bottom clipped to 1, the positionless forms as they are."""
    if method == ADJ_BH or method == ADJ_BY:
        var running = D64_ONE
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum of one set (pj_scan_unit is the chunked form)
            var v = pj_form(method, srt[l], l, m, cm)
            if dlt(v, running):
                running = v
            q[l] = running
            l -= 1
        return
    if method == ADJ_HOLM or method == ADJ_HOLM_SIDAK:
        var running = D64_ZERO
        for l in range(m):  # serial by nature: the running maximum of one set
            var v = pj_form(method, srt[l], l, m, cm)
            if dgt(v, running):
                running = v
            q[l] = running if dlt(running, D64_ONE) else D64_ONE
        return
    for l in range(m):  # the positionless forms of one set
        q[l] = pj_form(method, srt[l], l, m, cm)


@always_inline
def pj_down(method: Int) -> Bool:
    """The running extremum's direction: a minimum from the top (BH, BY)."""
    return method == ADJ_BH or method == ADJ_BY


@always_inline
def pj_positionless(method: Int) -> Bool:
    return method == ADJ_BONFERRONI or method == ADJ_SIDAK


@always_inline
def pj_form_unit(l: Int, srt: PW, m: Int, method: Int, cm: D64, q: PW):
    q[l] = pj_form(method, srt[l], l, m, cm)


@always_inline
def pj_extremum_unit(c: Int, m: Int, q: PW, ext: PW, down: Bool):
    """Chunk c's extremum of the forms (a minimum when `down`, else a maximum)."""
    var lo = c * PJ_CHUNK
    var hi = min(lo + PJ_CHUNK, m)
    var e = q[lo]
    for l in range(lo + 1, hi):  # the chunk's positions
        if down:
            if dlt(q[l], e):
                e = q[l]
        elif dgt(q[l], e):
            e = q[l]
    ext[c] = e


def pj_starts(nc: Int, ext: PW, starts: PW, down: Bool):
    """Each chunk's start: the extremum of every chunk on its far side (BH from the top starting at 1; Holm from
    the bottom starting at 0). One unit: a pass over the nc = m / PJ_CHUNK chunk words."""
    if down:
        var running = D64_ONE
        var c = nc - 1
        while c >= 0:  # the chunks, from the top
            starts[c] = running
            if dlt(ext[c], running):
                running = ext[c]
            c -= 1
    else:
        var running = D64_ZERO
        for c in range(nc):  # the chunks, from the bottom
            starts[c] = running
            if dgt(ext[c], running):
                running = ext[c]


@always_inline
def pj_scan_unit(c: Int, m: Int, q: PW, starts: PW, down: Bool):
    """Chunk c's running extremum from its start (Holm's clipped to 1)."""
    var lo = c * PJ_CHUNK
    var hi = min(lo + PJ_CHUNK, m)
    var running = starts[c]
    if down:
        var l = hi - 1
        while l >= lo:  # the chunk's positions, from the top
            if dlt(q[l], running):
                running = q[l]
            q[l] = running
            l -= 1
    else:
        for l in range(lo, hi):  # the chunk's positions, from the bottom
            if dgt(q[l], running):
                running = q[l]
            q[l] = running if dlt(running, D64_ONE) else D64_ONE


@always_inline
def pj_last_at(srt: PW, m: Int, v: D64) -> Int:
    """The last sorted position holding v (a binary search; v is one of the m ascending words)."""
    var lo = 0
    var hi = m
    while lo < hi:  # log2 m: the binary search
        var mid = (lo + hi) // 2
        if dle(srt[mid], v):
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def pj_merge_sort(a: PW, b: PW, m: Int) -> Bool:
    """Ascending order of the m words in a (b: m words of scratch), a bottom-up merge sort (stable; the left run's
    word first on a tie). Returns True when the result is in b, False when in a."""
    var src = a
    var dst = b
    var in_b = False
    var width = 1
    while width < m:  # log2 m passes
        var lo = 0
        while lo < m:  # the pass's run pairs
            var mid = min(lo + width, m)
            var hi = min(lo + 2 * width, m)
            var i = lo
            var j = mid
            for k in range(lo, hi):  # the merged run's words
                if i < mid and (j >= hi or dle(src[i], src[j])):
                    dst[k] = src[i]
                    i += 1
                else:
                    dst[k] = src[j]
                    j += 1
            lo = hi
        var t = src
        src = dst
        dst = t
        in_b = not in_b
        width *= 2
    return in_b


@always_inline
def pj_set_words(m: Int) -> Int:
    """Scratch words of one `pj_set_serial` set: the gathered values, two sort buffers, the corrected values."""
    return 4 * m


def pj_set_serial(src: PW, stride: Int, m: Int, method: Int, cm: D64, dst: PW, dstride: Int, work: PW):
    """One set in one unit (false_discovery_control's many-set form; core/padjust64.mojo `padjust_set` in the input's
    order): the m p-values src[i * stride] (-0 read as +0) corrected into dst[i * dstride]."""
    var vals = work
    var a = work + m
    var b = work + 2 * m
    var q = work + 3 * m
    for i in range(m):  # the set's p-values: the gather
        vals[i] = dadd(src[i * stride], D64_ZERO)
    if pj_positionless(method):
        pj_step(vals, m, method, cm, q)
        for i in range(m):  # the set's p-values: the scatter
            dst[i * dstride] = q[i]
        return
    for i in range(m):  # the sort's input
        a[i] = vals[i]
    var srt = b if pj_merge_sort(a, b, m) else a
    pj_step(srt, m, method, cm, q)
    for i in range(m):  # the set's p-values: each value's last sorted position
        dst[i * dstride] = q[pj_last_at(srt, m, vals[i])]


# ---------------------------------------------------------------- multipletests (statsmodels 0.15.0 multitest.py)


@always_inline
def mt_hommel_c_unit(mm: Int, srt: PW, m: Int, cim: PW):
    """c[mm] = min over j = 1 .. mm of mm p_(m - mm + j - 1) / j (one unit per mm = 2 .. m)."""
    var fmm = dfrom_int(mm)
    var best = ddiv(dmul(fmm, srt[m - mm]), D64_ONE)
    for j in range(2, mm + 1):  # the mm terms
        var v = ddiv(dmul(fmm, srt[m - mm + j - 1]), dfrom_int(j))
        if dlt(v, best):
            best = v
    cim[mm] = best


@always_inline
def mt_hommel_fold_unit(l: Int, srt: PW, m: Int, cim: PW, q: PW):
    """Position l's hommel value: max over the stages mm = 2 .. m (max is exact: any order gives the same word)."""
    var a = srt[l]
    for mm in range(2, m + 1):  # the stages
        var c = cim[mm]
        if l >= m - mm:
            if dgt(c, a):
                a = c
        else:
            var v = dmul(dfrom_int(mm), srt[l])
            var t = v if dlt(v, c) else c
            if dgt(t, a):
                a = t
    q[l] = a


# multipletests IN STAGES (lane gpu-owed-2, 2026-12-02). Before, `mt_sorted_words` took every step-up / step-down
# decision, every running extremum and the two-stage iterations in one unit (one device thread), against AGENTS.md
# "The GPU path". Now each stage is units over positions or chunks, the device kernels' and the host tasks' one body:
#   mt_form_unit       one position's value before the running extremum (pj_form; Simes-Hochberg's (m - l) p;
#                      fdr_gbs' (m + 1 - i) / i p / (1 - p); the two-stage methods' BH form)
#   pj_extremum_unit, pj_starts, mt_scan_unit
#                      the running extremum as a blocked scan (pj's: each chunk's extremum, one pass over the m /
#                      PJ_CHUNK chunk words for the starts, each chunk's scan). A minimum and a maximum are exact and
#                      every value is admitted in [0, 1] (fdr_gbs' forms in [0, inf]), so each word is the serial
#                      pass's. Simes-Hochberg's minimum starts at 1, not at its top value: the serial pass's clip to 1
#                      afterwards gives the same words.
#   mt_cut_unit, mt_cut_fold
#                      a step decision as a blocked search: each chunk's last passing position (step-up) or first
#                      failing one (step-down), then one pass over the chunk words for the cutoff; positions below
#                      the cutoff are rejected. An index search is exact: the serial pass's cutoff.
#   mt_ts_first, mt_ts_stage
#                      the two-stage FDR iterations, one fold per stage over the chunk words (the stages are a
#                      driver loop: each depends on the last count)
#   mt_decide_unit     one position's reject flag and final value (fdr_gbs' second running minimum is the first
#                      pass's running maximum itself: a minimum from the top of a non-decreasing sequence)
# The state words (MT_ST_*) carry the cut's alpha, the cutoff and the two-stage counters between the stages, so the
# device runs every stage without a read of the host.

#: the running extremum of a method's forms
comptime MT_SCAN_NONE = 0
#: a minimum from the top, starting at 1 (BH, BY, Simes-Hochberg, the two-stage methods)
comptime MT_SCAN_MIN_TOP = 1
#: a maximum from the bottom, starting at 0, written clipped to 1 (Holm, Holm-Sidak)
comptime MT_SCAN_MAX_CLIP = 2
#: a maximum from the bottom, starting at 0, unclipped (fdr_gbs)
comptime MT_SCAN_MAX = 3

#: the step decision of a method
comptime MT_CUT_NONE = 0
#: step-up: positions up to the last p_(l) <= (l + 1) / m [/ cm] a (fdrcorrection :423-426)
comptime MT_CUT_UP = 1
#: step-up: positions up to the last p_(l) <= a / (m - l) (Simes-Hochberg)
comptime MT_CUT_SH = 2
#: step-down: positions before the first p_(l) > a / (m - l) (Holm)
comptime MT_CUT_HOLM = 3
#: step-down: positions before the first p_(l) > 1 - (1 - a)^(1 / (m - l)) (Holm-Sidak)
comptime MT_CUT_HS = 4

#: the state words (UInt64 each: a float64 word or a count)
comptime MT_ST_A = 0
comptime MT_ST_CUTOFF = 1
comptime MT_ST_RI_OLD = 2
comptime MT_ST_IT = 3
comptime MT_ST_DONE = 4
comptime MT_ST_STATUS = 5
comptime MT_ST_NTESTS0 = 6
#: the two-stage methods' finish: 0 times fact (r1 = 0 or m), 1 times ntests0 / m [times 1 + alpha]
comptime MT_ST_MODE = 7
comptime MT_ST_WORDS = 8


@always_inline
def mt_two_stage(method: Int) -> Bool:
    return method == MT_FDR_TSBH or method == MT_FDR_TSBKY


@always_inline
def mt_scan_kind(method: Int) -> Int:
    if method == ADJ_BH or method == ADJ_BY or method == MT_SIMES_HOCHBERG or mt_two_stage(method):
        return MT_SCAN_MIN_TOP
    if method == ADJ_HOLM or method == ADJ_HOLM_SIDAK:
        return MT_SCAN_MAX_CLIP
    if method == MT_FDR_GBS:
        return MT_SCAN_MAX
    return MT_SCAN_NONE


@always_inline
def mt_cut_kind(method: Int) -> Int:
    if method == ADJ_BH or method == ADJ_BY or mt_two_stage(method):
        return MT_CUT_UP
    if method == MT_SIMES_HOCHBERG:
        return MT_CUT_SH
    if method == ADJ_HOLM:
        return MT_CUT_HOLM
    if method == ADJ_HOLM_SIDAK:
        return MT_CUT_HS
    return MT_CUT_NONE


@always_inline
def mt_cut_cm(method: Int, cm: D64) -> D64:
    """The step-up's factor: BY's cm; 1 for BH and the two-stage methods (statsmodels calls fdrcorrection there
    with method 'indep')."""
    return cm if method == ADJ_BY else D64_ONE


@always_inline
def mt_form_unit(l: Int, srt: PW, m: Int, method: Int, cm: D64, q: PW):
    """Position l's value before the running extremum. MT_HOMMEL: q holds `mt_hommel_fold_unit`'s value already."""
    if method <= ADJ_BY:
        q[l] = pj_form(method, srt[l], l, m, cm)
    elif method == MT_SIMES_HOCHBERG:
        q[l] = dmul(dfrom_int(m - l), srt[l])
    elif method == MT_FDR_GBS:
        var i = dfrom_int(l + 1)
        q[l] = ddiv(dmul(ddiv(dsub(dadd(dfrom_int(m), D64_ONE), i), i), srt[l]), dsub(D64_ONE, srt[l]))
    elif mt_two_stage(method):
        q[l] = pj_form(ADJ_BH, srt[l], l, m, D64_ONE)


@always_inline
def mt_scan_unit(c: Int, m: Int, q: PW, starts: PW, kind: Int):
    """Chunk c's running extremum from its start (`pj_scan_unit`; MT_SCAN_MAX unclipped)."""
    if kind == MT_SCAN_MAX:
        var lo = c * PJ_CHUNK
        var hi = min(lo + PJ_CHUNK, m)
        var running = starts[c]
        for l in range(lo, hi):  # the chunk's positions, from the bottom
            if dgt(q[l], running):
                running = q[l]
            q[l] = running
        return
    pj_scan_unit(c, m, q, starts, kind == MT_SCAN_MIN_TOP)


@always_inline
def mt_cut_up(kind: Int) -> Bool:
    return kind == MT_CUT_UP or kind == MT_CUT_SH


@always_inline
def mt_cut_hit(kind: Int, srt: PW, l: Int, m: Int, a: D64, cm: D64) -> Bool:
    """Position l passes a step-up's test, or fails a step-down's (the serial rules' expressions, operation for
    operation)."""
    if kind == MT_CUT_UP:
        var e = ddiv(dfrom_int(l + 1), dfrom_int(m))
        if not deq(cm, D64_ONE):
            e = ddiv(e, cm)
        return dle(srt[l], dmul(e, a))
    if kind == MT_CUT_SH:
        return dle(srt[l], ddiv(a, dfrom_int(m - l)))
    var k = dfrom_int(m - l)
    var level: D64
    if kind == MT_CUT_HOLM:
        level = ddiv(a, k)
    else:
        level = dsub(D64_ONE, dpow(dsub(D64_ONE, a), ddiv(D64_ONE, k)))
    return dgt(srt[l], level)


@always_inline
def mt_cut_unit(c: Int, kind: Int, srt: PW, m: Int, cm: D64, st: PW, cut: PW):
    """Chunk c's cut word under the state's alpha: a step-up's last passing position plus one (0: none), searched
    from the chunk's top; a step-down's first failing position (m: none). Nothing once the state is done."""
    if st[MT_ST_DONE] != 0:
        return
    var a = st[MT_ST_A]
    var lo = c * PJ_CHUNK
    var hi = min(lo + PJ_CHUNK, m)
    if mt_cut_up(kind):
        var w = UInt64(0)
        var l = hi - 1
        while l >= lo:  # the chunk's positions, from the top, to the first pass
            if mt_cut_hit(kind, srt, l, m, a, cm):
                w = UInt64(l + 1)
                break
            l -= 1
        cut[c] = w
    else:
        var w = UInt64(m)
        for l in range(lo, hi):  # the chunk's positions, from the bottom, to the first failure
            if mt_cut_hit(kind, srt, l, m, a, cm):
                w = UInt64(l)
                break
        cut[c] = w


def mt_cut_fold(nc: Int, cut: PW, up: Bool) -> Int:
    """The cutoff from the nc chunk words: the largest step-up word, the smallest step-down word. One unit: a pass
    over m / PJ_CHUNK words."""
    var w = cut[0]
    for c in range(1, nc):  # the chunk words
        if up:
            if cut[c] > w:
                w = cut[c]
        elif cut[c] < w:
            w = cut[c]
    return Int(w)


@always_inline
def mt_ts_alpha_prime(method: Int, alpha: D64) -> D64:
    """fdrcorrection_twostage's first-stage alpha: alpha / (1 + alpha) for 'bky', alpha for 'bh'."""
    return ddiv(alpha, dadd(D64_ONE, alpha)) if method == MT_FDR_TSBKY else alpha


def mt_state_init(st: PW, method: Int, alpha: D64):
    """The state before the first cut: the cut's alpha (alpha' for the two-stage methods), nothing done."""
    for i in range(MT_ST_WORDS):  # the state words
        st[i] = UInt64(0)
    st[MT_ST_A] = mt_ts_alpha_prime(method, alpha) if mt_two_stage(method) else alpha


def mt_cut_finish(nc: Int, cut: PW, kind: Int, st: PW):
    """One-cut methods: the cutoff into the state (one unit, `mt_cut_fold`)."""
    st[MT_ST_CUTOFF] = UInt64(mt_cut_fold(nc, cut, mt_cut_up(kind)))
    st[MT_ST_DONE] = UInt64(1)


@always_inline
def _mt_ts_next(st: PW, m: Int, alpha_prime: D64):
    """The next stage's ntests0 and alpha* (fdrcorrection_twostage :714-716)."""
    var fm = dfrom_int(m)
    var ntests0 = dsub(fm, dfrom_int(Int(st[MT_ST_RI_OLD])))
    st[MT_ST_NTESTS0] = ntests0
    st[MT_ST_A] = ddiv(dmul(alpha_prime, fm), ntests0)


def mt_ts_first(nc: Int, cut: PW, st: PW, m: Int, maxiter: Int, alpha_prime: D64):
    """The two-stage methods after the first step-up (alpha'): r1 = 0 or m finishes (times fact); else the stages
    begin from ri_old = r1 (no stage when maxiter < 1: ntests0 = m). One unit."""
    var r1 = mt_cut_fold(nc, cut, True)
    st[MT_ST_CUTOFF] = UInt64(r1)
    st[MT_ST_NTESTS0] = dfrom_int(m)
    if r1 == 0 or r1 == m:
        st[MT_ST_MODE] = UInt64(0)
        st[MT_ST_DONE] = UInt64(1)
        return
    st[MT_ST_MODE] = UInt64(1)
    st[MT_ST_RI_OLD] = UInt64(r1)
    st[MT_ST_IT] = UInt64(0)
    if maxiter < 1:
        st[MT_ST_DONE] = UInt64(1)
        return
    _mt_ts_next(st, m, alpha_prime)


def mt_ts_stage(nc: Int, cut: PW, st: PW, m: Int, maxiter: Int, alpha_prime: D64):
    """One two-stage iteration after its step-up (alpha*): the count, the stop rules and statsmodels' assertion
    (fdrcorrection_twostage :717-728). Nothing once the state is done. One unit."""
    if st[MT_ST_DONE] != 0:
        return
    var ri = mt_cut_fold(nc, cut, True)
    var ri_old = Int(st[MT_ST_RI_OLD])
    var it = Int(st[MT_ST_IT])
    st[MT_ST_CUTOFF] = UInt64(ri)
    if it >= maxiter - 1 or ri == ri_old:
        st[MT_ST_DONE] = UInt64(1)
        return
    if ri < ri_old:
        st[MT_ST_STATUS] = UInt64(MT_OOPS)
        st[MT_ST_DONE] = UInt64(1)
        return
    st[MT_ST_RI_OLD] = UInt64(ri)
    st[MT_ST_IT] = UInt64(it + 1)
    _mt_ts_next(st, m, alpha_prime)


@always_inline
def mt_decide_unit(l: Int, srt: PW, m: Int, method: Int, alpha: D64, sidak_level: D64, bonf_level: D64, st: PW,
                   q: PW, reject: PB):
    """Position l's reject flag and final corrected value (the clip to 1 of the methods past BY, as statsmodels
    :312-313; the two-stage methods' scale first)."""
    var r: Bool
    if method == ADJ_BONFERRONI:
        r = dle(srt[l], bonf_level)
    elif method == ADJ_SIDAK:
        r = dle(srt[l], sidak_level)
    elif method == MT_HOMMEL or method == MT_FDR_GBS:
        r = dle(q[l], alpha)
    else:
        r = l < Int(st[MT_ST_CUTOFF])
    reject[l] = UInt8(1) if r else UInt8(0)
    if method <= ADJ_BY:
        return
    var v = q[l]
    if mt_two_stage(method):
        var bky = method == MT_FDR_TSBKY
        if st[MT_ST_MODE] == 0:
            v = dmul(v, dadd(D64_ONE, alpha) if bky else D64_ONE)
        else:
            v = dmul(v, ddiv(dmul(st[MT_ST_NTESTS0], D64_ONE), dfrom_int(m)))
            if bky:
                v = dmul(v, dadd(D64_ONE, alpha))
    q[l] = D64_ONE if dgt(v, D64_ONE) else v
