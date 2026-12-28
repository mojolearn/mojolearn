# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of every causal step that has a device twin (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap
round). Each function here is `@always_inline`, holds no Float64 (the float64 values are UInt64 words of
core/d64_words.mojo) and is called by the host loop (causal/common.mojo, propensity.mojo, ipw.mojo, uplift.mojo,
matching.mojo) AND by a kernel (causal/device.mojo, causal/device_fold.mojo). On the host every word operation is the
native IEEE double operation on the bitcast word, so the host column keeps the bits it had before this round; in a
kernel it is core/soft_f64.mojo, the same IEEE word. A row body writes row i's words through pointers; a chunk body
folds one chunk of THE FIXED FOLD (causal/common.mojo) ascending from +0.0.

THE PINNED DECISIONS (every compare is a word compare of core/d64_words.mojo; +0 == -0, false for NaN):
  clip         v < lo -> lo, then v > hi -> hi (a bound is kept as it is)
  trim         keep when lower <= e <= upper
  crump        no trimming when gmax <= 2 mean g; k* the largest k with g_(k) <= 2 S_k / k
  curve point  at the last row of every run of equal uplift (sorted position r with u(r) != u(r + 1))
  match        THE TIE RULE (distance, control row); a control proposed by several treated rows in one round accepts
               the smallest (distance, visit position) (causal/matching.mojo)

No module state; nothing allocates, launches or reads Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, dlt, dle, dgt,
    dge, deq, dneg, dexp, dfrom_int, dfrom_f32, disnan,
)
from core.special_d64 import sd_expit_core
from core.step_words import StepUInt64s, StepWords
from core.trapezoid_body import tz_term

comptime WP64 = MutPointer[UInt64, MutAnyOrigin]
comptime WPF = MutPointer[Float32, MutAnyOrigin]
comptime WPI = MutPointer[Int64, MutAnyOrigin]
comptime WPB = MutPointer[UInt8, MutAnyOrigin]
comptime WPU = MutPointer[UInt32, MutAnyOrigin]

#: THE FIXED FOLD's chunk (causal/common.mojo CAUSAL_CHUNK; one constant for both columns).
comptime FOLD_CHUNK = 1024
comptime D64_QUARTER = UInt64(0x3FD0000000000000)


@always_inline
def w64(address: Int) -> WP64:
    """A word pointer at a host or device address (a Float64 array's storage read as its words)."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def wf32(address: Int) -> WPF:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def wi64(address: Int) -> WPI:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def wu8(address: Int) -> WPB:
    return MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def wu32(address: Int) -> WPU:
    return MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def fold_chunks(n: Int) -> Int:
    """The fold's chunk count over n terms (at least one; causal/common.mojo `chunks_of`)."""
    return max(1, (n + FOLD_CHUNK - 1) // FOLD_CHUNK)


# ---------------------------------------------------------------- THE FIXED FOLD


@always_inline
def chunk_fold(p: WP64, n: Int, c: Int) -> D64:
    """Chunk c of the n words at p, folded ascending from +0.0."""
    var acc = D64_ZERO
    for i in range(c * FOLD_CHUNK, min(n, (c + 1) * FOLD_CHUNK)):  # the chunk's terms, ascending
        acc = dadd(acc, p[unsafe_offset=i])
    return acc


@always_inline
def totals_fold(parts: WP64, chunks: Int) -> D64:
    """The chunk totals folded ascending in chunk order from +0.0."""
    var acc = D64_ZERO
    for c in range(chunks):  # small-loop(the chunk totals, in chunk order)
        acc = dadd(acc, parts[unsafe_offset=c])
    return acc


@always_inline
def offsets_fold(parts: WP64, chunks: Int, offs: WP64):
    """offs[c] = the fold of the totals of chunks 0 .. c-1 (the prefix's chunk offsets)."""
    var running = D64_ZERO
    for c in range(chunks):  # small-loop(the chunk offsets, in chunk order)
        offs[unsafe_offset=c] = running
        running = dadd(running, parts[unsafe_offset=c])


@always_inline
def chunk_scan(p: WP64, n: Int, c: Int, offset: D64, dst: WP64):
    """Chunk c scanned, then placed at its offset: dst[i] = offset + (p[first] + ... + p[i]), the chunk's own sum
    folded ascending from +0.0 as `chunk_fold` folds it. So the chunk's last word is offset + its chunk total, the
    step `totals_fold` takes: the prefix ends at THE FIXED FOLD's total word for word (causal/checks/ipw_check.mojo
    test_fixed_fold_order). The earlier body started the running sum at the offset, which rounds differently."""
    var acc = D64_ZERO
    for i in range(c * FOLD_CHUNK, min(n, (c + 1) * FOLD_CHUNK)):  # the chunk scanned, then offset
        acc = dadd(acc, p[unsafe_offset=i])
        dst[unsafe_offset=i] = dadd(offset, acc)


# ---------------------------------------------------------------- arithmetic shared by several steps


@always_inline
def sqrt_canon(a: D64) -> D64:
    """The IEEE square root (core/d64_words.mojo `dsqrt`); a negative or NaN argument gives the one NaN word."""
    if not dge(a, D64_ZERO):
        return D64_NAN
    return dsqrt(a)


@always_inline
def nan_canon(a: D64) -> D64:
    """causal/common.mojo `canon_nan`."""
    return D64_NAN if disnan(a) else a


@always_inline
def clip_word(v: D64, lo: D64, hi: D64) -> D64:
    """THE CLIP RULE."""
    var r = v
    if dlt(r, lo):
        r = lo
    if dgt(r, hi):
        r = hi
    return r


@always_inline
def proba_word(z: Float32) -> D64:
    """LogisticRegression.predict_proba's second column from the float32 decision z: 1 / (1 + exp(-z)) in float64
    (core/special_d64.mojo `sd_expit_core`, `host_qn_sigmoid_into`'s body)."""
    return sd_expit_core(dfrom_f32(z))


# ---------------------------------------------------------------- propensity: Crump and trimming


@always_inline
def crump_term(e: D64) -> D64:
    """g = 1 / (e (1 - e))."""
    return ddiv(D64_ONE, dmul(e, dsub(D64_ONE, e)))


@always_inline
def crump_inside(g_sorted: D64, prefix: D64, k: Int) -> Bool:
    """THE CRUMP RULE's test at k: g_(k) <= 2 S_k / k (equality inside)."""
    return dle(g_sorted, ddiv(dmul(D64_TWO, prefix), dfrom_int(k)))


@always_inline
def crump_trims(gmax: D64, total: D64, n: Int) -> Bool:
    """Whether the Crump search runs: max g > 2 mean g."""
    return not dle(gmax, dmul(D64_TWO, ddiv(total, dfrom_int(n))))


@always_inline
def crump_alpha_word(prefix_k: D64, kstar: Int) -> D64:
    """gamma = 2 S_k* / k*, alpha = 1/2 - sqrt(1/4 - 1 / gamma)."""
    var gamma = ddiv(dmul(D64_TWO, prefix_k), dfrom_int(kstar))
    return dsub(D64_HALF, sqrt_canon(dsub(D64_QUARTER, ddiv(D64_ONE, gamma))))


@always_inline
def trim_keep(e: D64, lower: D64, upper: D64) -> Bool:
    """THE TRIM TIE RULE."""
    return dge(e, lower) and dle(e, upper)


@always_inline
def arm_weight(e: D64, treated: Bool) -> D64:
    """The ATE weight of a row of the arm: 1 / e treated, 1 / (1 - e) control."""
    return ddiv(D64_ONE, e) if treated else ddiv(D64_ONE, dsub(D64_ONE, e))


@always_inline
def smd_word(mean1: D64, mean0: D64, var1: D64, var0: D64) -> D64:
    """(m1 - m0) / sqrt((v1 + v0) / 2), NaN canonical."""
    var pooled = sqrt_canon(dmul(D64_HALF, dadd(var1, var0)))
    return nan_canon(ddiv(dsub(mean1, mean0), pooled))


# ---------------------------------------------------------------- inverse probability weighting


@always_inline
def ipw_terms_row(i: Int, y: WP64, t: WP64, e: WP64, keep: WPB, has_keep: Bool, att: Bool, n: Int, terms: WP64):
    """Row i's six terms, each in its own vector of n words of `terms` (zeroed by the caller): w1, w0, w1 Y, w0 Y,
    kept, T (causal/ipw.mojo)."""
    if has_keep and keep[unsafe_offset=i] == UInt8(0):
        return
    var ti = t[unsafe_offset=i]
    var ei = e[unsafe_offset=i]
    var w1 = D64_ZERO
    var w0 = D64_ZERO
    if deq(ti, D64_ONE):
        w1 = D64_ONE if att else ddiv(D64_ONE, ei)
    else:
        w0 = ddiv(ei, dsub(D64_ONE, ei)) if att else ddiv(D64_ONE, dsub(D64_ONE, ei))
    terms[unsafe_offset=i] = w1
    terms[unsafe_offset=n + i] = w0
    terms[unsafe_offset=2 * n + i] = dmul(w1, y[unsafe_offset=i])
    terms[unsafe_offset=3 * n + i] = dmul(w0, y[unsafe_offset=i])
    terms[unsafe_offset=4 * n + i] = D64_ONE
    terms[unsafe_offset=5 * n + i] = ti


#: The IPW statistics vector (`ipw_stats`): the six sums, then mu1, mu0, tau, and the share m1 / m.
comptime IS_M = 0
comptime IS_M1 = 1
comptime IS_S1 = 2
comptime IS_S0 = 3
comptime IS_Y1 = 4
comptime IS_Y0 = 5
comptime IS_MU1 = 6
comptime IS_MU0 = 7
comptime IS_TAU = 8
comptime IS_SHARE = 9
comptime IS_SE = 10
comptime IS_COUNT = 11


@always_inline
def ipw_stats(st: WP64, att: Bool, ht: Bool):
    """From the six sums in st[0..6): mu1, mu0, tau and the share."""
    var m = st[unsafe_offset=IS_M]
    var m1 = st[unsafe_offset=IS_M1]
    var mu1 = ddiv(st[unsafe_offset=IS_Y1], st[unsafe_offset=IS_S1])
    var mu0 = ddiv(st[unsafe_offset=IS_Y0], st[unsafe_offset=IS_S0])
    var tau = dsub(mu1, mu0)
    if ht:
        tau = ddiv(dsub(st[unsafe_offset=IS_Y1], st[unsafe_offset=IS_Y0]), m1 if att else m)
    st[unsafe_offset=IS_MU1] = mu1
    st[unsafe_offset=IS_MU0] = mu0
    st[unsafe_offset=IS_TAU] = tau
    st[unsafe_offset=IS_SHARE] = ddiv(m1, m)


@always_inline
def ipw_influence_row(i: Int, y: WP64, terms: WP64, n: Int, st: WP64, att: Bool, ht: Bool, dst: WP64):
    """psi_i^2 of a kept row (0 otherwise) into dst[i] (zeroed by the caller)."""
    if deq(terms[unsafe_offset=4 * n + i], D64_ZERO):
        return
    var b1 = terms[unsafe_offset=2 * n + i]
    var b0 = terms[unsafe_offset=3 * n + i]
    var v = D64_ZERO
    if ht and not att:
        v = dsub(dsub(b1, b0), st[unsafe_offset=IS_TAU])
    elif ht:
        v = dmul(ddiv(st[unsafe_offset=IS_M], st[unsafe_offset=IS_M1]), dsub(dsub(b1, b0), dmul(st[unsafe_offset=IS_TAU], terms[unsafe_offset=5 * n + i])))
    else:
        var r1 = ddiv(dmul(terms[unsafe_offset=i], dsub(y[unsafe_offset=i], st[unsafe_offset=IS_MU1])), st[unsafe_offset=IS_S1])
        var r0 = ddiv(dmul(terms[unsafe_offset=n + i], dsub(y[unsafe_offset=i], st[unsafe_offset=IS_MU0])), st[unsafe_offset=IS_S0])
        v = dmul(st[unsafe_offset=IS_M], dsub(r1, r0))
    dst[unsafe_offset=i] = dmul(v, v)


@always_inline
def ipw_report_row(i: Int, terms: WP64, n: Int, share: D64, stab: Bool, att: Bool, dst: WP64):
    """The reported weight of row i (0 for a trimmed row) into dst[i] (zeroed by the caller)."""
    if deq(terms[unsafe_offset=4 * n + i], D64_ZERO):
        return
    var treated = deq(terms[unsafe_offset=5 * n + i], D64_ONE)
    var w = terms[unsafe_offset=i] if treated else terms[unsafe_offset=n + i]
    if stab:
        if att:
            if not treated:
                w = dmul(w, ddiv(dsub(D64_ONE, share), share))
        else:
            w = dmul(w, share if treated else dsub(D64_ONE, share))
    dst[unsafe_offset=i] = w


# ---------------------------------------------------------------- uplift curves


@always_inline
def curve_place_row(r: Int, n: Int, order: WPU, y: WP64, t: WP64, u: WP64, cols: WP64):
    """Sorted position r: treated flag, treated outcome, control outcome and the last-of-run flag, each in its own
    vector of n words of `cols` (zeroed by the caller)."""
    var i = Int(order[unsafe_offset=r])
    if deq(t[unsafe_offset=i], D64_ONE):
        cols[unsafe_offset=r] = D64_ONE
        cols[unsafe_offset=n + r] = y[unsafe_offset=i]
    else:
        cols[unsafe_offset=2 * n + r] = y[unsafe_offset=i]
    var last = r == n - 1
    if not last:
        last = not deq(u[unsafe_offset=i], u[unsafe_offset=Int(order[unsafe_offset=r + 1])])
    cols[unsafe_offset=3 * n + r] = D64_ONE if last else D64_ZERO


@always_inline
def curve_point(r: Int, cnt: D64, s1: D64, s0: D64, qini: Bool) -> D64:
    """The curve's value after the first r + 1 sorted rows (causal/uplift.mojo)."""
    var k = dfrom_int(r + 1)
    var nc = dsub(k, cnt)
    if qini:
        var ratio = D64_ZERO if deq(nc, D64_ZERO) else ddiv(cnt, nc)
        return dsub(s1, dmul(s0, ratio))
    var a = D64_ZERO if deq(cnt, D64_ZERO) else ddiv(s1, cnt)
    var b = D64_ZERO if deq(nc, D64_ZERO) else ddiv(s0, nc)
    return dmul(dsub(a, b), k)


@always_inline
def counts_row(i: Int, n: Int, y: WP64, t: WP64, cols: WP64):
    """Row i's tallies of the perfect curves, five vectors of n words (zeroed by the caller): T, control
    responder, treated non-responder, treated outcome, control outcome."""
    cols[unsafe_offset=i] = t[unsafe_offset=i]
    if deq(t[unsafe_offset=i], D64_ONE):
        cols[unsafe_offset=3 * n + i] = y[unsafe_offset=i]
        cols[unsafe_offset=2 * n + i] = D64_ONE if deq(y[unsafe_offset=i], D64_ZERO) else D64_ZERO
    else:
        cols[unsafe_offset=4 * n + i] = y[unsafe_offset=i]
        cols[unsafe_offset=n + i] = D64_ONE if deq(y[unsafe_offset=i], D64_ONE) else D64_ZERO


@always_inline
def perfect_uplift_value(y: D64, t: D64, use_y: Bool) -> D64:
    """2 (y == t) + (y if use_y else t)."""
    var same = D64_TWO if deq(y, t) else D64_ZERO
    return dadd(same, y if use_y else t)


@always_inline
def perfect_qini_r(n: Int, n1: D64, y1: D64, y0: D64) -> D64:
    """r = sum_t y - n_t sum_c y / n_c."""
    var n0 = dsub(dfrom_int(n), n1)
    return dsub(y1, ddiv(dmul(n1, y0), n0))


@always_inline
def trapezoid(x0: D64, x1: D64, y0: D64, y1: D64) -> D64:
    """(x1 - x0) (y0 + y1) / 2: core/trapezoid_body.mojo `tz_term`, the one trapezoid of scipy.integrate and
    metrics.auc (lane w530-t15 folded the copy that lived here; the same operations, the same words)."""
    return tz_term(dsub(x1, x0), y0, y1)


@always_inline
def auc_score(area: D64, perfect_area: D64, px: D64, py: D64) -> D64:
    """(area - baseline) / (perfect area - baseline), the baseline px py / 2."""
    var baseline = ddiv(dmul(px, py), D64_TWO)
    return nan_canon(ddiv(dsub(area, baseline), dsub(perfect_area, baseline)))


# ---------------------------------------------------------------- matching


@always_inline
def tie_better(da: D64, ra: Int, db: D64, rb: Int) -> Bool:
    """THE TIE RULE: (distance, row) ascending."""
    return dlt(da, db) or (deq(da, db) and ra < rb)


@always_inline
def lower_bound_word(s: WP64, nc: Int, v: D64) -> Int:
    """The first sorted position whose score is >= v (nc when none)."""
    var lo = 0
    var hi = nc
    while lo < hi:  # binary search
        var mid = (lo + hi) // 2
        if dlt(s[unsafe_offset=mid], v):
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def nearest_body(v: D64, s: WP64, rows: WPI, nc: Int, want: Int, caliper: D64, taken: WPB, use_taken: Bool,
                 pick_pos: WPI, pick_dist: WP64) -> Int:
    """The `want` best controls of score v by THE TIE RULE within the caliper (the bound inclusive), over the sorted
    controls (scores s, rows `rows`) that are free (taken[j] == 0 when `use_taken`): their sorted positions in
    pick_pos[0 .. count) and their distances in pick_dist, in (distance, row) order. Walks outward from v over the
    free controls, distances non-decreasing on each side; a candidate enters the kept list by insertion when the list
    is short or it beats the list's last; the walk stops when the next distance exceeds the caliper, or the list is
    full and the next distance exceeds its last (a tie at that distance is still read, so the smaller row wins)."""
    var count = 0
    var start = lower_bound_word(s, nc, v)
    var left = start - 1
    var right = start
    while True:  # one candidate per step
        if use_taken:
            while left >= 0 and taken[unsafe_offset=left] != UInt8(0):  # skip the taken controls on the left
                left -= 1
            while right < nc and taken[unsafe_offset=right] != UInt8(0):  # skip the taken controls on the right
                right += 1
        var has_l = left >= 0
        var has_r = right < nc
        if not has_l and not has_r:
            break
        var dl = D64_INF
        var dr = D64_INF
        if has_l:
            dl = dsub(v, s[unsafe_offset=left])
        if has_r:
            dr = dsub(s[unsafe_offset=right], v)
        var take_left = has_l and (not has_r or dle(dl, dr))
        var dn = dl if take_left else dr
        if dgt(dn, caliper):
            break
        if count >= want and dgt(dn, pick_dist[unsafe_offset=want - 1]):
            break
        var pos = left if take_left else right
        if take_left:
            left -= 1
        else:
            right += 1
        var row = Int(rows[unsafe_offset=pos])
        if count >= want:
            if not tie_better(dn, row, pick_dist[unsafe_offset=want - 1], Int(rows[unsafe_offset=Int(pick_pos[unsafe_offset=want - 1])])):
                continue
            count = want - 1  # the last leaves; the candidate is inserted below
        var b = count - 1
        while b >= 0 and tie_better(dn, row, pick_dist[unsafe_offset=b], Int(rows[unsafe_offset=Int(pick_pos[unsafe_offset=b])])):  # insertion by THE TIE RULE
            pick_pos[unsafe_offset=b + 1] = pick_pos[unsafe_offset=b]
            pick_dist[unsafe_offset=b + 1] = pick_dist[unsafe_offset=b]
            b -= 1
        pick_pos[unsafe_offset=b + 1] = Int64(pos)
        pick_dist[unsafe_offset=b + 1] = dn
        count += 1
    return count


@always_inline
def sq_dev(x: D64, mean: D64) -> D64:
    """(x - mean)^2, the product pinned."""
    var e = dsub(x, mean)
    return dmul(e, e)


@always_inline
def propose_row(r: Int, v: D64, s: WP64, rows: WPI, nc: Int, caliper: D64, taken: WPB, active: WPI,
                prop_pos: WPI, prop_dist: WP64):
    """A round of matching without replacement, treated visit position r: an active row proposes its nearest free
    control by THE TIE RULE within the caliper; a row with none becomes inactive for good (controls only leave the
    pool). No proposal: position -1 and distance +inf."""
    prop_pos[unsafe_offset=r] = Int64(-1)
    prop_dist[unsafe_offset=r] = D64_INF
    if active[unsafe_offset=r] == Int64(0):
        return
    var got = nearest_body(v, s, rows, nc, 1, caliper, taken, True, prop_pos.unsafe_offset(r), prop_dist.unsafe_offset(r))
    if got == 0:
        active[unsafe_offset=r] = Int64(0)
        prop_pos[unsafe_offset=r] = Int64(-1)
        prop_dist[unsafe_offset=r] = D64_INF


@always_inline
def control_key(prop_pos: WPI, ids1: WPU, q: Int, nc: Int) -> D64:
    """The second sort's key of rank q of the (distance, visit position) order: the proposed control's sorted
    position (nc for no proposal)."""
    var p = Int(prop_pos[unsafe_offset=Int(ids1[unsafe_offset=q])])
    return dfrom_int(p if p >= 0 else nc)


@always_inline
def accept_row(q2: Int, ids1: WPU, ids2: WPU, prop_pos: WPI, prop_dist: WP64, ratio: Int, counts: WPI,
               active: WPI, taken: WPB, picks: WPI, dists: WP64):
    """Rank q2 of the (control, distance, visit position) order: the first proposal of each control wins (THE
    ACCEPT RULE: the smallest (distance, visit position)); the winner takes the control, which leaves the pool."""
    var r = Int(ids1[unsafe_offset=Int(ids2[unsafe_offset=q2])])
    var pos = prop_pos[unsafe_offset=r]
    if pos < Int64(0):
        return
    if q2 > 0 and prop_pos[unsafe_offset=Int(ids1[unsafe_offset=Int(ids2[unsafe_offset=q2 - 1])])] == pos:
        return
    var c = Int(counts[unsafe_offset=r])
    picks[unsafe_offset=r * ratio + c] = pos
    dists[unsafe_offset=r * ratio + c] = prop_dist[unsafe_offset=r]
    counts[unsafe_offset=r] = Int64(c + 1)
    taken[unsafe_offset=Int(pos)] = UInt8(1)
    if c + 1 >= ratio:
        active[unsafe_offset=r] = Int64(0)


@always_inline
def emit_row(r: Int, counts: WPI, picks: WPI, ratio: Int, srow: WPI, visit: WPI, starts: WPI, mstart: WPI,
             y: WP64, has_y: Bool, out_t: WPI, out_c: WPI, yeff: WP64):
    """Treated visit position r's pairs at starts[r] (in pick order) and, with an outcome, its effect y_t minus the
    mean of its controls' outcomes (summed in pick order) at its matched rank mstart[r]."""
    var got = Int(counts[unsafe_offset=r])
    if got == 0:
        return
    var mean_c = D64_ZERO
    for c in range(got):  # small-loop(at most ratio picks, in pick order)
        var row = srow[unsafe_offset=Int(picks[unsafe_offset=r * ratio + c])]
        out_t[unsafe_offset=Int(starts[unsafe_offset=r]) + c] = visit[unsafe_offset=r]
        out_c[unsafe_offset=Int(starts[unsafe_offset=r]) + c] = row
        if has_y:
            mean_c = dadd(mean_c, y[unsafe_offset=Int(row)])
    if has_y:
        yeff[unsafe_offset=Int(mstart[unsafe_offset=r])] = dsub(y[unsafe_offset=Int(visit[unsafe_offset=r])], ddiv(mean_c, dfrom_int(got)))


# ---------------------------------------------------------------- the doubly robust learner (causal/dr.mojo)

#: The DR statistics vector: the folds of phi, T and the ATT terms, of the two squared spreads, then the estimates.
comptime DRS_PHI = 0
comptime DRS_N1 = 1
comptime DRS_A = 2
comptime DRS_SQ = 3
comptime DRS_SQ2 = 4
comptime DRS_ATE = 5
comptime DRS_ATT = 6
comptime DRS_ATE_SE = 7
comptime DRS_ATT_SE = 8
comptime DRS_COUNT = 9


@always_inline
def dr_vectors(arms: Int) -> Int:
    """The vectors of n words THE TABLE of one cross-fitting iteration holds for K = `arms` treatments, arm 0 the control's:
    K clipped propensities, K outcome predictions, K doubly robust outcomes and the K - 1 treatments' ATT terms."""
    return 4 * arms - 1


@always_inline
def dr_propensity_row[two: Bool](i: Int, n: Int, arms: Int, scores: StepWords[DType.float32], at: Int, lo: D64, hi: D64,
                                 table: StepUInt64s):
    """Row i's K propensities from the propensity model's float32 decisions, the row's first at `at` (`two` arms: one decision, the
    logistic; more: K, the softmax), each clipped to [lo, hi] and none scaled again: the first K vectors of THE TABLE. `two` is
    compile-time, chosen once a launch, so a kernel holds one exponential and one division (AGENTS.md part 6, the inlined size)."""
    comptime if two:
        var p = proba_word(scores.load(at))
        table.store(i, clip_word(dsub(D64_ONE, p), lo, hi))
        table.store(n + i, clip_word(p, lo, hi))
    else:
        var most = dfrom_f32(scores.load(at))
        for a in range(1, arms):  # the row's decisions
            var other = dfrom_f32(scores.load(at + a))
            if dgt(other, most):
                most = other
        var total = D64_ZERO
        for a in range(arms):  # the row's decisions
            var e = dexp(dsub(dfrom_f32(scores.load(at + a)), most))
            total = dadd(total, e)
            table.store(a * n + i, e)
        for a in range(arms):  # the row's propensities
            table.store(a * n + i, clip_word(ddiv(table.load(a * n + i), total), lo, hi))


@always_inline
def dr_arms_row(i: Int, n: Int, arms: Int, y: StepUInt64s, t: StepUInt64s, table: StepUInt64s):
    """Row i's doubly robust words, from the propensities p and predictions mu of THE TABLE into the rest of it: each arm's
    outcome mu_a + 1(T = a) (Y - mu_a) / p_a, and each treatment's ATT term, Y - mu_0 on its own rows,
    -(p_j / p_0) (Y - mu_0) on the control's and 0 on the others'."""
    var own = t.load(i)
    var away = dsub(y.load(i), table.load(arms * n + i))
    for a in range(arms):  # the arms
        var mine = deq(own, dfrom_int(a))
        var outcome = table.load((arms + a) * n + i)
        if mine:
            outcome = dadd(outcome, ddiv(dsub(y.load(i), outcome), table.load(a * n + i)))
        table.store((2 * arms + a) * n + i, outcome)
        if a > 0:
            var term = D64_ZERO
            if mine:
                term = away
            elif deq(own, D64_ZERO):
                term = dneg(dmul(ddiv(table.load(a * n + i), table.load(i)), away))
            table.store((3 * arms + a - 1) * n + i, term)


@always_inline
def dr_cross_row(i: Int, one: StepUInt64s, two: StepUInt64s, ate_one: D64, ate_two: D64, weights: StepUInt64s, weighted: Bool,
                 dst: StepUInt64s):
    """Row i's term of two treatments' covariance, (phi_j - ATE_j) (phi_k - ATE_k), of weighted columns
    (w phi_j - w ATE_j) (w phi_k - w ATE_k)."""
    var a = ate_one
    var b = ate_two
    if weighted:
        a = dmul(weights.load(i), a)
        b = dmul(weights.load(i), b)
    dst.store(i, dmul(dsub(one.load(i), a), dsub(two.load(i), b)))


@always_inline
def dr_estimates(st: WP64, n: Int):
    """ATE = fold(phi) / n, ATT = fold(a) / fold(T)."""
    st[unsafe_offset=DRS_ATE] = ddiv(st[unsafe_offset=DRS_PHI], dfrom_int(n))
    st[unsafe_offset=DRS_ATT] = ddiv(st[unsafe_offset=DRS_A], st[unsafe_offset=DRS_N1])


@always_inline
def dr_spread_row(i: Int, cols: WP64, n: Int, st: WP64, sq: WP64):
    """(phi - ATE)^2 and psi^2, psi = (n / n1) (a - ATT T), into two vectors of n words of `sq`."""
    var dv = dsub(cols[unsafe_offset=i], st[unsafe_offset=DRS_ATE])
    sq[unsafe_offset=i] = dmul(dv, dv)
    var psi = dmul(ddiv(dfrom_int(n), st[unsafe_offset=DRS_N1]), dsub(cols[unsafe_offset=n + i], dmul(st[unsafe_offset=DRS_ATT], cols[unsafe_offset=2 * n + i])))
    sq[unsafe_offset=n + i] = dmul(psi, psi)


@always_inline
def dr_weigh_row(i: Int, cols: WP64, w: WP64, n: Int, wc: WP64):
    """SAMPLE WEIGHTS (causal/dr.mojo): row i's phi, a and T times its weight, three vectors of n words of `wc`; w sums
    to n, so `dr_estimates` of their folds gives the weighted ATE and ATT."""
    var weight = StepUInt64s(w).load(i)
    for c in range(3):  # the three columns
        StepUInt64s(wc).store(c * n + i, dmul(weight, StepUInt64s(cols).load(c * n + i)))


@always_inline
def dr_spread_weighted_row(i: Int, wc: WP64, w: WP64, n: Int, st: WP64, sq: WP64):
    """`dr_spread_row` of the weighted columns: (w phi - w ATE)^2, and psi^2 as there."""
    dr_spread_row(i, wc, n, st, sq)
    var dv = dsub(StepUInt64s(wc).load(i), dmul(StepUInt64s(w).load(i), StepUInt64s(st).load(DRS_ATE)))
    StepUInt64s(sq).store(i, dmul(dv, dv))


@always_inline
def dr_errors(st: WP64, n: Int):
    """se(ATE) = sqrt(fold((phi - ATE)^2) / (n - 1) / n), se(ATT) = sqrt(fold(psi^2)) / n."""
    st[unsafe_offset=DRS_ATE_SE] = sqrt_canon(ddiv(ddiv(st[unsafe_offset=DRS_SQ], dfrom_int(n - 1)), dfrom_int(n)))
    st[unsafe_offset=DRS_ATT_SE] = ddiv(sqrt_canon(st[unsafe_offset=DRS_SQ2]), dfrom_int(n))


# ---------------------------------------------------------------- models of any class (causal/given_models.mojo): their own
# answers, float32, in the place of a linear model's decisions


@always_inline
def given_propensity_word(given: StepWords[DType.float32], at: Int, lo: D64, hi: D64) -> D64:
    """A classifier's probability at `at`, clipped to [lo, hi] (causal/propensity.mojo THE CLIP RULE)."""
    return clip_word(dfrom_f32(given.load(at)), lo, hi)


@always_inline
def dr_given_row(r: Int, row: Int, n: Int, arms: Int, given: StepWords[DType.float32], lo: D64, hi: D64, table: StepUInt64s):
    """Row `row`'s K propensities into THE TABLE (`dr_vectors`), from row r of a fold's n x K probabilities: each clipped and
    none scaled again, as `dr_propensity_row`'s."""
    for a in range(arms):  # the row's propensities
        table.store(a * n + row, given_propensity_word(given, r * arms + a, lo, hi))


@always_inline
def x_given_word(given: StepWords[DType.float32], first: Int, n: Int, i: Int) -> D64:
    """Row i's effect of one treatment's X-learner over the control, from its models' answers from word `first` on: the n of
    tau0, the n of tau1 and the propensity classifier's n x 2 probabilities."""
    return x_blend_word(dfrom_f32(given.load(first + 2 * n + 2 * i + 1)), dfrom_f32(given.load(first + i)),
                        dfrom_f32(given.load(first + n + i)))


@always_inline
def x_given_effect[two: Bool](given: StepWords[DType.float32], n: Int, i: Int, turned: Bool) -> D64:
    """Row i's effect by the answers of one treatment's learner, or its opposite (`turned`); of `two`, the first's less the
    second's, each over the control."""
    comptime if two:
        return dsub(x_given_word(given, 0, n, i), x_given_word(given, 4 * n, n, i))
    else:
        var effect = x_given_word(given, 0, n, i)
        return dneg(effect) if turned else effect


# ---------------------------------------------------------------- the meta-learners (causal/meta.mojo)


@always_inline
def x_impute_row(i: Int, y: WP64, t: WP64, z0: WPF, z1: WPF, dst: WP64):
    """The X-learner's imputed effect of row i: Y - mu0(x) treated, mu1(x) - Y control (mu the float32 decision
    widened)."""
    if deq(t[unsafe_offset=i], D64_ONE):
        dst[unsafe_offset=i] = dsub(y[unsafe_offset=i], dfrom_f32(z0[unsafe_offset=i]))
    else:
        dst[unsafe_offset=i] = dsub(dfrom_f32(z1[unsafe_offset=i]), y[unsafe_offset=i])


@always_inline
def x_blend_word(g: D64, tau0: D64, tau1: D64) -> D64:
    """g tau0 + (1 - g) tau1, products pinned."""
    return dadd(dmul(g, tau0), dmul(dsub(D64_ONE, g), tau1))
