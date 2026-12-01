# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nearest-neighbour and caliper matching on the propensity score (lane nf-causal, 2026-12-01): causalml's
NearestNeighborMatch on one score column.

THE CALIPER. causalml measures the caliper in standard deviations of the score: the absolute caliper is
caliper * std(score) (all rows, ddof 0, the fixed fold of causal/common.mojo); None is no caliper. A control is
eligible for a treated row when |score_t - score_c| <= caliper (THE CALIPER RULE: the bound is inclusive).

THE TIE RULE (pinned). The controls are sorted by (score, row). A treated row's matches are its `ratio` eligible
controls with the smallest (distance, control row): equal distances, on either side of the treated score or within a
run of equal control scores, go to the smaller control row. The distance is the float64 difference of the two
scores, larger minus smaller.

THE TREATED ORDER. shuffle=True visits the treated rows in the counter-based stream's order (causal/folds.mojo
`stream_order` under `random_state` and the family's match kind byte); shuffle=False in row order. The order
matters only without replacement.

WITH REPLACEMENT every treated row is matched on its own, so the treated rows are split across the host cores. WITHOUT
REPLACEMENT the matching is greedy and sequential by nature (a control taken by one treated row is no longer
available to the next): the treated rows are visited one after another in THE TREATED ORDER, each taking its
`ratio` best available controls, which then leave the pool. The available controls are found through two
path-compressed skip lists over the sorted controls (the next available to the right and to the left), so a visit
costs about the log of the pool, not a scan.

THE EFFECT ON THE TREATED. With an outcome, each matched treated row's effect is y_t minus the mean outcome of its
matched controls (summed in match order); the ATT is the fixed-fold mean over the matched treated rows and its
standard error sd / sqrt(m) (ddof 1), the paired-difference error that ignores the reuse of controls.

No module state.
"""
from std.math import inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from causal.common import (
    F64P, WP, mul, sqrtd, fixed_sum, tasks_for, ptr64, ptri, rows_where, gather_f64, Inference, inference, nan_word,
)
from causal.folds import stream_order, CAUSAL_KIND_MATCH_ORDER


struct MatchResult(Movable):
    """The matched pairs in THE TREATED ORDER (each treated row's controls in (distance, row) order), the matched
    treated count, the absolute caliper and, with an outcome, the ATT with its inference."""
    var treated: List[Int]
    var control: List[Int]
    var n_matched: Int
    var caliper: Float64
    var att: Inference

    def __init__(out self):
        self.treated = List[Int]()
        self.control = List[Int]()
        self.n_matched = 0
        self.caliper = 0.0
        self.att = inference(0.0, 0.0, 0.05)


@always_inline
def _better(da: Float64, ra: Int, db: Float64, rb: Int) -> Bool:
    """THE TIE RULE: (distance, control row) ascending."""
    return da < db or (da == db and ra < rb)


def _find_right(nxt: WP, start: Int, nc: Int, compress: Bool) -> Int:
    """The first available sorted position at or after `start` (nc: none)."""
    var j = start
    while j < nc and nxt[j] != j:  # the skip chain (path-compressed below when the pool changes)
        j = nxt[j]
    if compress:
        var k = start
        while k < nc and nxt[k] != k:  # point the chain at its end
            var following = nxt[k]
            nxt[k] = j
            k = following
    return j


def _find_left(prv: WP, start: Int, compress: Bool) -> Int:
    """The last available sorted position at or before `start` (-1: none)."""
    var j = start
    while j >= 0 and prv[j] != j:  # the skip chain (path-compressed below when the pool changes)
        j = prv[j]
    if compress:
        var k = start
        while k >= 0 and prv[k] != k:  # point the chain at its end
            var following = prv[k]
            prv[k] = j
            k = following
    return j


def _lower_bound(s: F64P, nc: Int, v: Float64) -> Int:
    """The first sorted position whose score is >= v (nc when none)."""
    var lo = 0
    var hi = nc
    while lo < hi:  # binary search
        var mid = (lo + hi) // 2
        if s[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _nearest(v: Float64, s: F64P, rows: WP, nc: Int, ratio: Int, caliper: Float64, nxt: WP, prv: WP,
             compress: Bool, pick_pos: WP, pick_dist: F64P) -> Int:
    """The `ratio` best available controls of score v by THE TIE RULE within the caliper: their sorted positions in
    pick_pos[0 .. count) in (distance, row) order. Walks outward from v over the available controls, collecting every
    candidate up to the ratio-th distance (all ties at that distance included), then orders the candidates."""
    var cand_pos = List[Int]()
    var cand_d = List[Float64]()
    var start = _lower_bound(s, nc, v)
    var left = _find_left(prv, start - 1, compress)
    var right = _find_right(nxt, start, nc, compress)
    while True:  # one candidate per step, distances non-decreasing
        var dl = inf[DType.float64]()
        var dr = inf[DType.float64]()
        if left >= 0:
            dl = v - s[left]
        if right < nc:
            dr = s[right] - v
        var dn = dl if dl <= dr else dr
        if dn == inf[DType.float64]() or dn > caliper:
            break
        if len(cand_pos) >= ratio and dn > cand_d[ratio - 1]:
            break
        if dl <= dr:
            cand_pos.append(left)
            cand_d.append(dl)
            left = _find_left(prv, left - 1, compress)
        else:
            cand_pos.append(right)
            cand_d.append(dr)
            right = _find_right(nxt, right + 1, nc, compress)
    var m = len(cand_pos)
    for a in range(1, m):  # insertion sort of the few candidates by THE TIE RULE
        var p = cand_pos[a]
        var d = cand_d[a]
        var b = a - 1
        while b >= 0 and _better(d, rows[p], cand_d[b], rows[cand_pos[b]]):
            cand_pos[b + 1] = cand_pos[b]
            cand_d[b + 1] = cand_d[b]
            b -= 1
        cand_pos[b + 1] = p
        cand_d[b + 1] = d
    var count = m if m < ratio else ratio
    for c in range(count):  # small-loop(at most ratio picks)
        pick_pos[c] = cand_pos[c]
        pick_dist[c] = cand_d[c]
    return count


def score_std(score: F64P, n: Int) -> Float64:
    """std(score) with ddof 0 (numpy's np.std), in the fixed fold."""
    var mean = fixed_sum(score, n) / Float64(n)
    var sq = List[Float64](length=n, fill=0.0)
    var sp = ptr64(sq)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def dev(unit: Int) {imm chunk, imm n, imm score, imm sp, imm mean}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var e = score[i] - mean
            sp[i] = mul(e, e)

    host_parallelize(dev, units)
    var sd = sqrtd(fixed_sum(sp, n) / Float64(n))
    _ = len(sq)
    return sd


def nn_match(score: F64P, t: F64P, n: Int, caliper_sd: Float64, has_caliper: Bool, replace: Bool, ratio: Int,
             shuffle: Bool, seed: UInt64, y: F64P, has_y: Bool, alpha: Float64) -> MatchResult:
    """The matching of the module docstring."""
    var res = MatchResult()
    var caliper = inf[DType.float64]()
    if has_caliper:
        caliper = mul(caliper_sd, score_std(score, n))
    res.caliper = caliper
    var ctrl = rows_where(t, n, 0.0)
    var trt = rows_where(t, n, 1.0)
    var nc = len(ctrl)
    var n1 = len(trt)
    var cs = List[Float64](length=nc, fill=0.0)
    gather_f64(score, ctrl, ptr64(cs))
    var order = host_sort_ids64(ptr64(cs), nc)
    var s = List[Float64](length=nc, fill=0.0)
    var srow = List[Int](length=nc, fill=0)
    var visit = List[Int](length=n1, fill=0)
    var nxt = List[Int](length=nc + 1, fill=0)
    var prv = List[Int](length=nc + 1, fill=0)
    var perm = stream_order(seed, CAUSAL_KIND_MATCH_ORDER, n1) if shuffle else List[Int]()
    var csp = ptr64(cs)
    var op = ptri(order)
    var ctp = ptri(ctrl)
    var trp = ptri(trt)
    var pmp = ptri(perm)
    var sp0 = ptr64(s)
    var srp0 = ptri(srow)
    var vp0 = ptri(visit)
    var np0 = ptri(nxt)
    var pp0 = ptri(prv)
    var big = max(nc + 1, n1)
    var units0 = tasks_for(big, big)
    var chunk0 = host_predict_chunk(big, units0)

    def prepare(unit: Int) {imm chunk0, imm big, imm nc, imm n1, imm csp, imm op, imm ctp, imm trp, imm pmp,
                            imm shuffle, imm sp0, imm srp0, imm vp0, imm np0, imm pp0}:
        for j in range(unit * chunk0, min((unit + 1) * chunk0, big)):  # this task's positions
            if j < nc:
                sp0[j] = csp[op[j]]  # the sorted controls' scores and rows
                srp0[j] = ctp[op[j]]
            if j <= nc:
                np0[j] = j  # every control available: each points at itself
                pp0[j] = j
            if j < n1:
                vp0[j] = trp[pmp[j]] if shuffle else trp[j]  # THE TREATED ORDER

    host_parallelize(prepare, units0)
    var counts = List[Int](length=n1, fill=0)
    var picks = List[Int](length=n1 * ratio, fill=0)
    var dists = List[Float64](length=n1 * ratio, fill=0.0)
    var sp = ptr64(s)
    var srp = ptri(srow)
    var vp = ptri(visit)
    var np_ = ptri(nxt)
    var pp_ = ptri(prv)
    var cp = ptri(counts)
    var kp = ptri(picks)
    var dp = ptr64(dists)
    if replace:
        var units = tasks_for(n1, n1 * 16)
        var chunk = host_predict_chunk(n1, units)

        def each(unit: Int) {imm chunk, imm n1, imm vp, imm score, imm sp, imm srp, imm nc, imm ratio, imm caliper,
                             imm np_, imm pp_, imm cp, imm kp, imm dp}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n1)):  # this task's treated rows
                cp[r] = _nearest(score[vp[r]], sp, srp, nc, ratio, caliper, np_, pp_, False, kp + r * ratio,
                                 dp + r * ratio)

        host_parallelize(each, units)
    else:
        for r in range(n1):  # driver-loop: over the treated rows, greedy without replacement (sequential by nature)
            var got = _nearest(score[visit[r]], sp, srp, nc, ratio, caliper, np_, pp_, True, kp + r * ratio,
                               dp + r * ratio)
            counts[r] = got
            for c in range(got):  # small-loop(at most ratio picks leave the pool)
                var j = picks[r * ratio + c]
                nxt[j] = j + 1
                prv[j] = j - 1
    var starts = List[Int](length=n1 + 1, fill=0)
    var matched = 0
    for r in range(n1):  # the offsets scan of the pairs (one integer add per treated row, in the treated order)
        starts[r + 1] = starts[r] + counts[r]
        if counts[r] > 0:
            matched += 1
    res.n_matched = matched
    var total = starts[n1]
    res.treated = List[Int](length=total, fill=0)
    res.control = List[Int](length=total, fill=0)
    var mrow = List[Int](length=n1 + 1, fill=0)
    for r in range(n1):  # the offsets scan of the matched rows (one integer add per treated row)
        mrow[r + 1] = mrow[r] + (1 if counts[r] > 0 else 0)
    var yt_eff = List[Float64](length=matched, fill=0.0)
    var stp = ptri(starts)
    var mrp = ptri(mrow)
    var rtp = ptri(res.treated)
    var rcp = ptri(res.control)
    var yep = ptr64(yt_eff)
    var units1 = tasks_for(n1, n1 * ratio)
    var chunk1 = host_predict_chunk(n1, units1)

    def emit(unit: Int) {imm chunk1, imm n1, imm cp, imm kp, imm srp, imm vp, imm stp, imm mrp, imm rtp, imm rcp,
                         imm yep, imm y, imm has_y, imm ratio}:
        for r in range(unit * chunk1, min((unit + 1) * chunk1, n1)):  # this task's treated rows
            var got = cp[r]
            if got == 0:
                continue
            var mean_c = Float64(0.0)
            for c in range(got):  # small-loop(at most ratio picks, in (distance, row) order)
                var row = srp[kp[r * ratio + c]]
                rtp[stp[r] + c] = vp[r]
                rcp[stp[r] + c] = row
                if has_y:
                    mean_c += y[row]
            if has_y:
                yep[mrp[r]] = y[vp[r]] - mean_c / Float64(got)

    host_parallelize(emit, units1)
    _ = len(starts)
    _ = len(mrow)
    if has_y:
        var m = len(yt_eff)
        if m > 0:
            var ep = ptr64(yt_eff)
            var att = fixed_sum(ep, m) / Float64(m)
            var sq = List[Float64](length=m, fill=0.0)
            var sqp = ptr64(sq)
            var units2 = tasks_for(m, m)
            var chunk2 = host_predict_chunk(m, units2)

            def dev(unit: Int) {imm chunk2, imm m, imm ep, imm sqp, imm att}:
                for i in range(unit * chunk2, min((unit + 1) * chunk2, m)):  # this task's matched treated rows
                    var dv = ep[i] - att
                    sqp[i] = mul(dv, dv)

            host_parallelize(dev, units2)
            var se = nan_word()
            if m > 1:
                se = sqrtd(fixed_sum(ptr64(sq), m) / Float64(m - 1) / Float64(m))
            res.att = inference(att, se, alpha)
            _ = len(sq)
        else:
            res.att = inference(nan_word(), nan_word(), alpha)
    _ = len(cs)
    _ = len(ctrl)  # ctp and trp read them in prepare above
    _ = len(trt)
    _ = len(yt_eff)  # yep and ep read it in emit and dev above
    _ = len(order)
    _ = len(perm)
    _ = len(s)
    _ = len(srow)
    _ = len(visit)
    _ = len(nxt)
    _ = len(prv)
    _ = len(counts)
    _ = len(picks)
    _ = len(dists)
    return res^
