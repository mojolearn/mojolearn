# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""multipletests(method='lfdr') OVER FLOAT64 WORDS: the local false discovery rate of each p-value (statsmodels 0.15.0
stats/multitest.py `local_fdr_correction`, null_proportion 1, is_sorted): 1 over Grenander's density estimate there, the
left-hand slope of the least concave majorant of the p-values' empirical distribution function, at most 1. One body for the
host cores (x_prep/host/padjust_host.mojo) and every GPU kernel (x_prep/padjust_device.mojo), as core/padjust_words.mojo's.

THE POINTS are the origin and, of each run of equal p-values, (the value, how many p-values are at most it); a point is named
by that count k (0: the origin). statsmodels fits a weighted isotonic regression, one pass from the left; the majorant's
corners are the upper hull of the points, found here in units:

  lf_hull_unit    one chunk of PJ_CHUNK positions: the upper hull of its own points
  lf_keep_unit    one chunk: the corners of its hull that are the whole set's: those between where the lowest of its common
                  tangents with the chunks on its left touches it and where the highest of those with the chunks on its right
                  does, or none (Miller and Stout 1988, "Efficient parallel convex hull algorithms"); a tangent is a binary
                  search over binary searches
  lf_link         one unit over the chunk words: the corner before each chunk's first and after its last
  lf_value_unit   one sorted position: m (x_t - x_s) / (t - s) for the corners s and t on both sides of it

THE CHUNK WORDS W are five of nc words: LF_COUNT the size of each chunk's hull, LF_FIRST and LF_LAST the kept corners' places
in it (first past last: none), LF_BEFORE and LF_AFTER the corners `lf_link` writes. HULL holds the hulls, PJ_CHUNK + 1 places
a chunk. Every loop ends whatever the words are (a tangent's search halves its range). No state, no allocation."""
from core.d64_words import D64, D64_ZERO, ddiv, dfrom_int, dgt, dle, dlt, dmul, dsub
from core.padjust_words import PJ_CHUNK, PW

comptime LF_COUNT = 0
comptime LF_FIRST = 1
comptime LF_LAST = 2
comptime LF_BEFORE = 3
comptime LF_AFTER = 4
comptime LF_CHUNK_WORDS = 5


@always_inline
def lf_hull_words(m: Int, nc: Int) -> Int:
    """The places of every chunk's hull: its positions, and one for the origin."""
    return m + nc


@always_inline
def _lf_x(srt: PW, k: Int) -> D64:
    return D64_ZERO if k == 0 else srt[unsafe_offset=k - 1]


@always_inline
def _lf_slope(srt: PW, s: Int, t: Int) -> D64:
    """The slope from point s to point t (s < t), times m."""
    return ddiv(dfrom_int(t - s), dsub(_lf_x(srt, t), _lf_x(srt, s)))


@always_inline
def _lf_at(hull: PW, c: Int, i: Int) -> Int:
    return Int(hull[unsafe_offset=c * (PJ_CHUNK + 1) + i])


@always_inline
def lf_hull_unit(c: Int, srt: PW, m: Int, hull: PW, w: PW, nc: Int):
    """Chunk c's upper hull: each point pops the corners it leaves on or below the line (Andrew's monotone chain)."""
    var h = 0
    var base = c * (PJ_CHUNK + 1)
    if c == 0:
        hull[unsafe_offset=0] = UInt64(0)
        h = 1
    for k in range(c * PJ_CHUNK + 1, min((c + 1) * PJ_CHUNK, m) + 1):  # the chunk's positions
        if k < m and not dlt(srt[unsafe_offset=k - 1], srt[unsafe_offset=k]):
            continue  # (not the last of its run of equal p-values)
        while h >= 2:  # (each corner is popped once)
            var last = Int(hull[unsafe_offset=base + h - 1])
            if dgt(_lf_slope(srt, Int(hull[unsafe_offset=base + h - 2]), last), _lf_slope(srt, last, k)):
                break
            h -= 1
        hull[unsafe_offset=base + h] = UInt64(k)
        h += 1
    w[unsafe_offset=LF_COUNT * nc + c] = UInt64(h)


@always_inline
def _lf_reach(srt: PW, hull: PW, u: Int, d: Int, h: Int) -> Int:
    """The corner of chunk d's hull (h > 0 of them) that the steepest line from point u, on its left, touches."""
    var lo = 0
    var hi = h - 1
    while lo < hi:  # log2 h: the slopes from u rise to one corner and fall after it
        var mid = (lo + hi) // 2
        var a = _lf_at(hull, d, mid)
        if dgt(_lf_slope(srt, a, _lf_at(hull, d, mid + 1)), _lf_slope(srt, u, a)):
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _lf_bridge(srt: PW, hull: PW, c: Int, hc: Int, d: Int, hd: Int, mut left: Int, mut right: Int):
    """The common tangent of the hulls of chunks c < d: the corners it touches."""
    var lo = 0
    var hi = hc - 1
    while lo < hi:  # log2 hc: the first corner whose next edge is no steeper than its line to d
        var mid = (lo + hi) // 2
        var u = _lf_at(hull, c, mid)
        var v = _lf_at(hull, d, _lf_reach(srt, hull, u, d, hd))
        if dgt(_lf_slope(srt, u, _lf_at(hull, c, mid + 1)), _lf_slope(srt, u, v)):
            lo = mid + 1
        else:
            hi = mid
    left = lo
    right = _lf_reach(srt, hull, _lf_at(hull, c, lo), d, hd)


@always_inline
def lf_keep_unit(c: Int, nc: Int, srt: PW, hull: PW, w: PW):
    """Chunk c's corners of the whole majorant (module note)."""
    w[unsafe_offset=LF_FIRST * nc + c] = UInt64(1)
    w[unsafe_offset=LF_LAST * nc + c] = UInt64(0)
    var h = Int(w[unsafe_offset=LF_COUNT * nc + c])
    if h == 0:
        return
    var enter = 0
    var leave = h - 1
    var rise = D64_ZERO  # the lowest tangent's slope from the left, the highest one's to the right
    var fall = D64_ZERO
    var before = False
    var after = False
    for d in range(nc):  # the other chunks
        var hd = Int(w[unsafe_offset=LF_COUNT * nc + d])
        if d == c or hd == 0:
            continue
        var i = 0
        var j = 0
        if d < c:
            _lf_bridge(srt, hull, d, hd, c, h, i, j)
            var s = _lf_slope(srt, _lf_at(hull, d, i), _lf_at(hull, c, j))
            if not before or dlt(s, rise):
                rise = s
                enter = j
                before = True
        else:
            _lf_bridge(srt, hull, c, h, d, hd, i, j)
            var s = _lf_slope(srt, _lf_at(hull, c, i), _lf_at(hull, d, j))
            if not after or dgt(s, fall):
                fall = s
                leave = i
                after = True
    if enter > leave or (enter == leave and before and after and dle(rise, fall)):
        return
    w[unsafe_offset=LF_FIRST * nc + c] = UInt64(enter)
    w[unsafe_offset=LF_LAST * nc + c] = UInt64(leave)


def lf_link(nc: Int, m: Int, hull: PW, w: PW):
    """The corner before each chunk's own and the one after them. One unit: two passes over m / PJ_CHUNK chunk words."""
    var before = 0
    for c in range(nc):  # the chunks, from the left
        w[unsafe_offset=LF_BEFORE * nc + c] = UInt64(before)
        if w[unsafe_offset=LF_FIRST * nc + c] <= w[unsafe_offset=LF_LAST * nc + c]:
            before = _lf_at(hull, c, Int(w[unsafe_offset=LF_LAST * nc + c]))
    var after = m
    var at = nc - 1
    while at >= 0:  # the chunks, from the right
        w[unsafe_offset=LF_AFTER * nc + at] = UInt64(after)
        if w[unsafe_offset=LF_FIRST * nc + at] <= w[unsafe_offset=LF_LAST * nc + at]:
            after = _lf_at(hull, at, Int(w[unsafe_offset=LF_FIRST * nc + at]))
        at -= 1


@always_inline
def lf_value_unit(l: Int, srt: PW, m: Int, hull: PW, w: PW, nc: Int, q: PW):
    """Sorted position l's local false discovery rate, before the clip to 1 (core/padjust_words.mojo `mt_decide_unit`)."""
    var c = l // PJ_CHUNK
    var first = Int(w[unsafe_offset=LF_FIRST * nc + c])
    var last = Int(w[unsafe_offset=LF_LAST * nc + c])
    var lo = first
    var hi = last + 1
    while lo < hi:  # log2 PJ_CHUNK: the first kept corner at or past the position
        var mid = (lo + hi) // 2
        if _lf_at(hull, c, mid) > l:
            hi = mid
        else:
            lo = mid + 1
    var t = _lf_at(hull, c, lo) if lo <= last else Int(w[unsafe_offset=LF_AFTER * nc + c])
    var s = _lf_at(hull, c, lo - 1) if lo > first else Int(w[unsafe_offset=LF_BEFORE * nc + c])
    q[unsafe_offset=l] = ddiv(dmul(dfrom_int(m), dsub(_lf_x(srt, t), _lf_x(srt, s))), dfrom_int(t - s))
