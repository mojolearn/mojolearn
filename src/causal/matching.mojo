# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nearest-neighbour and caliper matching on the propensity score (lane nf-causal, 2026-12-01): causalml's
NearestNeighborMatch on one score column.

THE CALIPER. causalml measures the caliper in standard deviations of the score: the absolute caliper is
caliper * std(score) (all rows, ddof 0, the fixed fold of causal/common.mojo); None is no caliper. A control is
eligible for a treated row when |score_t - score_c| <= caliper (THE CALIPER RULE: the bound is inclusive).

THE TIE RULE (pinned). The controls are sorted by (score, row). A treated row's matches are its `ratio` eligible
controls with the smallest (distance, control row): equal distances, on either side of the treated score or within a
run of equal control scores, go to the smaller control row. The distance is the float64 difference of the two
scores, larger minus smaller (causal/bodies.mojo `nearest_body`).

THE TREATED ORDER. shuffle=True visits the treated rows in the counter-based stream's order (causal/folds.mojo
`stream_order` under `random_state` and the family's match kind byte); shuffle=False in row order. The order
matters only without replacement.

WITH REPLACEMENT every treated row is matched on its own (its `ratio` best controls by THE TIE RULE), so the treated
rows are split across the host cores, one device thread each on the GPU.

WITHOUT REPLACEMENT: THE ROUNDS (pinned; lane cov-nf-c-gpu-causal, 2026-12-01, BITS CHANGE against the earlier
greedy visit). A control taken by one treated row leaves the pool. Each round, every treated row that still needs a
control and still has an eligible free one PROPOSES its nearest free control by THE TIE RULE (within the caliper);
THE ACCEPT RULE: a control proposed by several rows accepts the proposer with the smallest (distance, visit position
in THE TREATED ORDER) and leaves the pool; the other proposers propose again next round. A row stops at `ratio`
controls, or when no free control lies within its caliper. The matching ends with the first round in which no row
proposes (each round with a proposal accepts at least one, so it ends). The proposals of a round are independent
(one task or device thread per treated row) and the accept is a sort of the proposals by (control, distance, visit
position), so both columns take the same pairs. A treated row's controls are listed in the order it was given them
(their rounds), its effect sums its controls' outcomes in that order.

THE EFFECT ON THE TREATED. With an outcome, each matched treated row's effect is y_t minus the mean outcome of its
matched controls (summed in match order); the ATT is the fixed-fold mean over the matched treated rows and its
standard error sd / sqrt(m) (ddof 1), the paired-difference error that ignores the reuse of controls.

No module state.
"""
from std.math import inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from std.memory import bitcast
from causal.common import (
    F64P, WP, mul, fixed_sum, tasks_for, ptr64, ptri, rows_where, gather_f64, Inference, inference, nan_word,
)
from core.d64_words import D64_INF, dmul, ddiv, dfrom_int
from causal.bodies import (
    w64, wi64, wu8, wu32, nearest_body, propose_row, control_key, accept_row, emit_row, sq_dev, sqrt_canon,
)
from causal.folds import stream_order, CAUSAL_KIND_MATCH_ORDER


struct MatchResult(Movable):
    """The matched pairs in THE TREATED ORDER (each treated row's controls in the order it was given them), the
    matched treated count, the absolute caliper and, with an outcome, the ATT with its inference."""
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


def _u32_of(order: List[Int]) -> List[UInt32]:
    """A sort's indices as the bodies' u32 words, split across the host cores (fewer than 2^32 rows)."""
    var n = len(order)
    var out = List[UInt32](length=n, fill=UInt32(0))
    var ow = wu32(Int(out.unsafe_ptr()))
    var op = ptri(order)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm op, imm ow}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            ow[unsafe_offset=r] = UInt32(op[unsafe_offset=r])

    host_parallelize(run, units)
    return out^


def score_caliper(score: F64P, n: Int, caliper_sd: Float64) -> Float64:
    """caliper_sd * std(score) (ddof 0, numpy's np.std), in the fixed fold (the device's `km_sq` / `km_caliper`)."""
    var mean = ddiv(bitcast[DType.uint64](fixed_sum(score, n)), dfrom_int(n))
    var sq = List[Float64](length=n, fill=0.0)
    var qw = w64(Int(sq.unsafe_ptr()))
    var sw = w64(Int(score))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def dev(unit: Int) {imm chunk, imm n, imm sw, imm qw, imm mean}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            qw[unsafe_offset=i] = sq_dev(sw[unsafe_offset=i], mean)

    host_parallelize(dev, units)
    var sd = sqrt_canon(ddiv(bitcast[DType.uint64](fixed_sum(ptr64(sq), n)), dfrom_int(n)))
    _ = len(sq)
    return bitcast[DType.float64](dmul(bitcast[DType.uint64](caliper_sd), sd))


def nn_match(score: F64P, t: F64P, n: Int, caliper_sd: Float64, has_caliper: Bool, replace: Bool, ratio: Int,
             shuffle: Bool, seed: UInt64, y: F64P, has_y: Bool, alpha: Float64) -> MatchResult:
    """The matching of the module docstring (the host column; causal/device_match.mojo is the device's)."""
    var res = MatchResult()
    var caliper = inf[DType.float64]()
    if has_caliper:
        caliper = score_caliper(score, n, caliper_sd)
    res.caliper = caliper
    var cal = bitcast[DType.uint64](caliper)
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
    var perm = stream_order(seed, CAUSAL_KIND_MATCH_ORDER, n1) if shuffle else List[Int]()
    var csp = ptr64(cs)
    var op = ptri(order)
    var ctp = ptri(ctrl)
    var trp = ptri(trt)
    var pmp = ptri(perm)
    var sp0 = ptr64(s)
    var srp0 = ptri(srow)
    var vp0 = ptri(visit)
    var big = max(nc, n1)
    var units0 = tasks_for(big, big)
    var chunk0 = host_predict_chunk(big, units0)

    def prepare(unit: Int) {imm chunk0, imm big, imm nc, imm n1, imm csp, imm op, imm ctp, imm trp, imm pmp,
                            imm shuffle, imm sp0, imm srp0, imm vp0}:
        for j in range(unit * chunk0, min((unit + 1) * chunk0, big)):  # this task's positions
            if j < nc:
                sp0[unsafe_offset=j] = csp[unsafe_offset=op[unsafe_offset=j]]  # the sorted controls' scores and rows
                srp0[unsafe_offset=j] = ctp[unsafe_offset=op[unsafe_offset=j]]
            if j < n1:
                vp0[unsafe_offset=j] = trp[unsafe_offset=pmp[unsafe_offset=j]] if shuffle else trp[unsafe_offset=j]  # THE TREATED ORDER

    host_parallelize(prepare, units0)
    var counts = List[Int](length=n1, fill=0)
    var active = List[Int](length=n1, fill=1)
    var taken = List[UInt8](length=max(nc, 1), fill=UInt8(0))
    var picks = List[Int](length=n1 * ratio, fill=0)
    var dists = List[Float64](length=n1 * ratio, fill=0.0)
    var scw = w64(Int(score))
    var sw = w64(Int(s.unsafe_ptr()))
    var srw = wi64(Int(srow.unsafe_ptr()))
    var vw = wi64(Int(visit.unsafe_ptr()))
    var cw = wi64(Int(counts.unsafe_ptr()))
    var aw = wi64(Int(active.unsafe_ptr()))
    var tkw = wu8(Int(taken.unsafe_ptr()))
    var kw = wi64(Int(picks.unsafe_ptr()))
    var dw_ = w64(Int(dists.unsafe_ptr()))
    var units = tasks_for(n1, n1 * 16)
    var chunk = host_predict_chunk(n1, units)
    if replace:

        def each(unit: Int) {imm chunk, imm n1, imm vw, imm scw, imm sw, imm srw, imm nc, imm ratio, imm cal,
                             imm tkw, imm cw, imm kw, imm dw_}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n1)):  # this task's treated rows
                cw[unsafe_offset=r] = Int64(nearest_body(scw[unsafe_offset=Int(vw[unsafe_offset=r])], sw, srw, nc, ratio, cal, tkw, False, kw.unsafe_offset(r * ratio),
                                           dw_.unsafe_offset(r * ratio)))

        host_parallelize(each, units)
    else:
        var prop_pos = List[Int](length=n1, fill=-1)
        var prop_dist = List[Float64](length=n1, fill=0.0)
        var ckeys = List[Float64](length=n1, fill=0.0)
        var flags = List[Int](length=units, fill=0)
        var ppw = wi64(Int(prop_pos.unsafe_ptr()))
        var pdw = w64(Int(prop_dist.unsafe_ptr()))
        var ckw = w64(Int(ckeys.unsafe_ptr()))
        var fp = ptri(flags)
        while True:  # driver-loop: over THE ROUNDS (each a parallel proposal, a sort and a parallel accept)

            def propose(unit: Int) {imm chunk, imm n1, imm vw, imm scw, imm sw, imm srw, imm nc, imm cal, imm tkw,
                                    imm aw, imm ppw, imm pdw, imm fp}:
                var hit = 0
                for r in range(unit * chunk, min((unit + 1) * chunk, n1)):  # this task's treated rows
                    propose_row(r, scw[unsafe_offset=Int(vw[unsafe_offset=r])], sw, srw, nc, cal, tkw, aw, ppw, pdw)
                    if ppw[unsafe_offset=r] >= Int64(0):
                        hit = 1
                fp[unsafe_offset=unit] = hit

            host_parallelize(propose, units)
            var proposed = False
            for u in range(units):  # small-loop(one flag per task)
                if flags[u] != 0:
                    proposed = True
            if not proposed:
                break
            var ids1 = _u32_of(host_sort_ids64(ptr64(prop_dist), n1))  # (distance, visit position)
            var i1 = wu32(Int(ids1.unsafe_ptr()))

            def keys(unit: Int) {imm chunk, imm n1, imm ppw, imm i1, imm nc, imm ckw}:
                for q in range(unit * chunk, min((unit + 1) * chunk, n1)):  # this task's ranks
                    ckw[unsafe_offset=q] = control_key(ppw, i1, q, nc)

            host_parallelize(keys, units)
            var ids2 = _u32_of(host_sort_ids64(ptr64(ckeys), n1))  # (control, distance, visit position)
            var i2 = wu32(Int(ids2.unsafe_ptr()))

            def accept(unit: Int) {imm chunk, imm n1, imm i1, imm i2, imm ppw, imm pdw, imm ratio, imm cw, imm aw,
                                   imm tkw, imm kw, imm dw_}:
                for q2 in range(unit * chunk, min((unit + 1) * chunk, n1)):  # this task's ranks (distinct rows)
                    accept_row(q2, i1, i2, ppw, pdw, ratio, cw, aw, tkw, kw, dw_)

            host_parallelize(accept, units)
            _ = len(ids1)
            _ = len(ids2)
        _ = len(prop_pos)
        _ = len(prop_dist)
        _ = len(ckeys)
        _ = len(flags)
    var starts = List[Int](length=n1 + 1, fill=0)
    var mrow = List[Int](length=n1 + 1, fill=0)
    var matched = 0
    for r in range(n1):  # the offsets scans of the pairs and of the matched rows (one integer add each per row)
        starts[r + 1] = starts[r] + counts[r]
        mrow[r + 1] = mrow[r] + (1 if counts[r] > 0 else 0)
        if counts[r] > 0:
            matched += 1
    res.n_matched = matched
    var total = starts[n1]
    res.treated = List[Int](length=total, fill=0)
    res.control = List[Int](length=total, fill=0)
    var yt_eff = List[Float64](length=matched, fill=0.0)
    var stw = wi64(Int(starts.unsafe_ptr()))
    var mrw = wi64(Int(mrow.unsafe_ptr()))
    var rtw = wi64(Int(res.treated.unsafe_ptr()))
    var rcw = wi64(Int(res.control.unsafe_ptr()))
    var yew = w64(Int(yt_eff.unsafe_ptr()))
    var yw = w64(Int(y))

    def emit(unit: Int) {imm chunk, imm n1, imm cw, imm kw, imm ratio, imm srw, imm vw, imm stw, imm mrw, imm yw,
                         imm has_y, imm rtw, imm rcw, imm yew}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n1)):  # this task's treated rows
            emit_row(r, cw, kw, ratio, srw, vw, stw, mrw, yw, has_y, rtw, rcw, yew)

    host_parallelize(emit, units)
    if has_y:
        var m = len(yt_eff)
        if m > 0:
            var ep = ptr64(yt_eff)
            var att = ddiv(bitcast[DType.uint64](fixed_sum(ep, m)), dfrom_int(m))
            var sq = List[Float64](length=m, fill=0.0)
            var sqw = w64(Int(sq.unsafe_ptr()))
            var units2 = tasks_for(m, m)
            var chunk2 = host_predict_chunk(m, units2)

            def dev(unit: Int) {imm chunk2, imm m, imm yew, imm sqw, imm att}:
                for i in range(unit * chunk2, min((unit + 1) * chunk2, m)):  # this task's matched treated rows
                    sqw[unsafe_offset=i] = sq_dev(yew[unsafe_offset=i], att)

            host_parallelize(dev, units2)
            var se = nan_word()
            if m > 1:
                se = bitcast[DType.float64](sqrt_canon(ddiv(ddiv(bitcast[DType.uint64](fixed_sum(ptr64(sq), m)),
                                                                 dfrom_int(m - 1)), dfrom_int(m))))
            res.att = inference(bitcast[DType.float64](att), se, alpha)
            _ = len(sq)
        else:
            res.att = inference(nan_word(), nan_word(), alpha)
    _ = len(cs)
    _ = len(ctrl)  # ctp and trp read them in prepare above
    _ = len(trt)
    _ = len(yt_eff)  # yew and ep read it in emit and dev above
    _ = len(order)
    _ = len(perm)
    _ = len(s)
    _ = len(srow)
    _ = len(visit)
    _ = len(counts)
    _ = len(active)
    _ = len(taken)
    _ = len(picks)
    _ = len(dists)
    _ = len(starts)
    _ = len(mrow)
    return res^
