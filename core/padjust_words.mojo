# SPDX-License-Identifier: Apache-2.0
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
  mt_sorted_words      multipletests' corrected values and reject flags on the sorted set (the step-up / step-down
                       decisions are serial by nature: one unit per set; hommel's O(m^2) part is the two passes above)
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

#: mt_sorted_words' status words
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


def mt_step_up(srt: PW, m: Int, alpha: D64, cm: D64, reject: PB) -> Int:
    """fdrcorrection's rule (:423-426): the last p_(l) <= ecdffactor_l alpha, ecdffactor = (l + 1) / m [/ cm], and
    every position before it rejected. Returns the rejection count."""
    var fm = dfrom_int(m)
    var last = -1
    for l in range(m):  # serial by nature: the step-up's last passing position (one set)
        var e = ddiv(dfrom_int(l + 1), fm)
        if not deq(cm, D64_ONE):
            e = ddiv(e, cm)
        if dle(srt[l], dmul(e, alpha)):
            last = l
    for l in range(m):  # the set's positions: the decisions
        reject[l] = UInt8(1) if l <= last else UInt8(0)
    return last + 1


@always_inline
def mt_clip(q: PW, m: Int):
    for l in range(m):  # the set's positions: statsmodels :312-313
        if dgt(q[l], D64_ONE):
            q[l] = D64_ONE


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


def mt_sorted_words(srt: PW, m: Int, method: Int, alpha: D64, maxiter: Int, cm: D64, sidak_level: D64,
                    bonf_level: D64, q: PW, reject: PB) -> Int:
    """statsmodels' `multipletests` on the m ascending p-values `srt` (core/multitest64.mojo's rules): the corrected
    values into q, the reject flags into `reject`. MT_HOMMEL: q holds `mt_hommel_fold_unit`'s values on entry (the
    two passes ran first). Returns MT_OK, or MT_OOPS for statsmodels' two-stage assertion."""
    if m == 0:
        return MT_OK
    var fm = dfrom_int(m)
    if method <= ADJ_BY:
        pj_step(srt, m, method, cm, q)
        if method == ADJ_BONFERRONI or method == ADJ_SIDAK:
            var level = bonf_level if method == ADJ_BONFERRONI else sidak_level
            for l in range(m):  # the set's positions
                reject[l] = UInt8(1) if dle(srt[l], level) else UInt8(0)
        elif method == ADJ_HOLM or method == ADJ_HOLM_SIDAK:
            var stop = m
            for l in range(m):  # serial by nature: the step-down's first non-rejection (one set)
                var k = dfrom_int(m - l)
                var level: D64
                if method == ADJ_HOLM:
                    level = ddiv(alpha, k)
                else:
                    level = dsub(D64_ONE, dpow(dsub(D64_ONE, alpha), ddiv(D64_ONE, k)))
                if dgt(srt[l], level):
                    stop = l
                    break
            for l in range(m):  # the set's positions: the decisions
                reject[l] = UInt8(1) if l < stop else UInt8(0)
        else:
            _ = mt_step_up(srt, m, alpha, cm, reject)
        return MT_OK
    if method == MT_SIMES_HOCHBERG:
        var last = -1
        for l in range(m):  # serial by nature: the step-up's last passing position (one set)
            if dle(srt[l], ddiv(alpha, dfrom_int(m - l))):
                last = l
        var running = D64_ZERO
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum from the top (one set)
            var v = dmul(dfrom_int(m - l), srt[l])
            running = v if (l == m - 1 or dlt(v, running)) else running
            q[l] = running
            reject[l] = UInt8(1) if l <= last else UInt8(0)
            l -= 1
        mt_clip(q, m)
        return MT_OK
    if method == MT_HOMMEL:
        for l in range(m):  # the set's positions: the decisions, before the clip as :267
            reject[l] = UInt8(1) if dle(q[l], alpha) else UInt8(0)
        mt_clip(q, m)
        return MT_OK
    if method == MT_FDR_GBS:
        var running = D64_ZERO
        for l in range(m):  # serial by nature: the running maximum from the bottom (one set)
            var i = dfrom_int(l + 1)
            var v = ddiv(dmul(ddiv(dsub(dadd(fm, D64_ONE), i), i), srt[l]), dsub(D64_ONE, srt[l]))
            running = v if (l == 0 or dgt(v, running)) else running
            q[l] = running
        var low = D64_ZERO
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum from the top (one set)
            low = q[l] if (l == m - 1 or dlt(q[l], low)) else low
            q[l] = low
            reject[l] = UInt8(1) if dle(low, alpha) else UInt8(0)
            l -= 1
        mt_clip(q, m)
        return MT_OK
    # the two-stage FDR methods (fdrcorrection_twostage :682-751): BH's corrected values do not depend on alpha
    var bky = method == MT_FDR_TSBKY
    var fact = dadd(D64_ONE, alpha) if bky else D64_ONE
    var alpha_prime = ddiv(alpha, fact) if bky else alpha
    pj_step(srt, m, ADJ_BH, D64_ONE, q)
    var r1 = mt_step_up(srt, m, alpha_prime, D64_ONE, reject)
    if r1 == 0 or r1 == m:
        for l in range(m):  # the set's positions
            q[l] = dmul(q[l], fact)
    else:
        var ri_old = r1
        var ri = r1
        var ntests0 = fm
        var it = 0
        while it < maxiter:  # driver-loop: over the procedure's stages (at most maxiter)
            ntests0 = dsub(fm, dfrom_int(ri_old))
            var alpha_star = ddiv(dmul(alpha_prime, fm), ntests0)
            ri = mt_step_up(srt, m, alpha_star, D64_ONE, reject)
            if it >= maxiter - 1 or ri == ri_old:
                break
            if ri < ri_old:
                return MT_OOPS
            ri_old = ri
            it += 1
        var shrink = ddiv(dmul(ntests0, D64_ONE), fm)
        for l in range(m):  # the set's positions
            q[l] = dmul(q[l], shrink)
            if bky:
                q[l] = dmul(q[l], dadd(D64_ONE, alpha))
    mt_clip(q, m)
    return MT_OK
