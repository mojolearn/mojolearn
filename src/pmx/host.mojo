# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column of the pharmacometric simulation diagnostics: pmx/device.mojo's runs on the host, the independent
units (a replicate and unit, a segment, a subject, an observation range) split across every core
(core/host_parallel.mojo), each unit through the same pmx/words.mojo body as its kernel, so the column's bits are
the device's.

THE SEGMENTED QUANTILE here is a bucket pass (one counting pass and one placement pass over the values, in index
order) and then one sort per segment, in parallel, of (value key, index) pairs: the order the device's two stable
radix sorts give (ascending value, ties by index), so every quantile, censored count and bin mean reads the same
words in the same order. The folds are core/device_fold.mojo `host_sum_f32_fixed`, the device's fold order.
Typed Mojo only: no Python.
"""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from core.device_fold import host_sum_f32_fixed
from checks.numerics import identical_ndtri, _nd_nan, _nd_inf, _nd_div
from pmx.words import (
    PF, PI, PU, PMX_ERR_NONFINITE, PMX_ERR_NOT_PD, PMX_ERR_PRED_LB,
    PMX_ERR_SUBJECT_SIZE, PMX_MAX_SUBJECT_OBS, PMX_SUM_X, PMX_SUM_D2, PMX_SUM_D3, PMX_SUM_D4, PMX_SUM_MTM,
    PMX_SUM_AY, PMX_SUM_SLOTS, PMX_TEST_SLOTS,
    pmx_is_finite, pmx_order_key, pmx_type7_position, pmx_type7_value,
    pmx_censor, pmx_pred_correct, pmx_bin_of, pmx_bin_mid, pmx_pd_value, pmx_subject_scratch, pmx_npde_subject,
    pmx_moment_terms, pmx_sw_term, pmx_tests_finish,
    PMX_CENS_OMIT, PMX_CENS_CDF, PMX_CENS_IPRED, PMX_CENS_PPRED, PMX_CENS_LIMIT, PMX_DRAW_PDE, PMX_DRAW_PD, pmx_draw,
    pmx_smooth_value, pmx_below_list, pmx_censored_value, pmx_simulated_value,
)
from pmx.request import PmxVpcArgs, PMX_FLAGS, pmx_count_probs


def _pf(addr: Int) -> PF:
    return PF(unsafe_from_address=addr)


def _pi(addr: Int) -> PI:
    return PI(unsafe_from_address=addr)


def _pu(addr: Int) -> PU:
    return PU(unsafe_from_address=addr)


def _lowest(flags: List[Int32]) -> Int:
    for i in range(1, len(flags)):  # small-loop(over the fixed status words)
        if flags[i] != Int32(0):
            return i
    return 0


def _flag_nonfinite(v: PF, n: Int, flags: PI):
    """flags[PMX_ERR_NONFINITE] = 1 when v[0:n] holds a NaN or an infinity (every task stores only 1)."""
    var tasks = host_predict_task_count_work(n, 2 * n)
    var chunk = host_predict_chunk(n, tasks)

    def body(c: Int) {imm v, imm n, imm chunk, imm flags}:
        for i in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's values
            if not pmx_is_finite(v.unsafe_load(i)):
                flags.unsafe_store(PMX_ERR_NONFINITE, Int32(1))
                return

    host_parallelize(body, tasks)


struct HostSegq(Movable):
    """The sorted order and the bounds of one host segmented quantile."""
    var order: List[UInt32]
    var start: List[Int32]
    var cnt: List[Int32]
    var cens: List[Int32]

    def __init__(out self, var order: List[UInt32], var start: List[Int32], var cnt: List[Int32], var cens: List[Int32]):
        self.order = order^
        self.start = start^
        self.cnt = cnt^
        self.cens = cens^


def pmx_segq_host(vals: PF, segs: PU, n: Int, n_seg: Int, probs: PF, n_p: Int, q: PF) -> HostSegq:
    """pmx/device.mojo `pmx_segq_device` on the CPU column (module note)."""
    # lane audit-devices (2026-11-29): the bucket pass is a stable counting sort split over the host's cores (were
    # two serial walks over the n values): each task counts its chunk's members per segment, the (segment, task)
    # exclusive prefix gives every task its first slot in every segment, and each task places its members in index
    # order. Members keep index order within a segment, so `order` is the serial walk's (the device's sort order).
    var ns = max(1, n_seg)
    # the per-task tables cost pt x n_seg words: at most about n (a task per n_seg values), so the split never
    # costs more than the walk it splits (many small segments run as one task, the serial walk's work)
    var pt = max(1, min(host_predict_task_count_work(n, 4 * n), n // ns))
    var pc = host_predict_chunk(n, pt)
    var tcount = List[Int32](length=max(1, pt * ns), fill=Int32(0))
    var tcp = _pi(Int(tcount.unsafe_ptr()))

    def count_task(c: Int) {imm segs, imm tcp, imm n, imm n_seg, imm ns, imm pc}:
        for i in range(c * pc, min(n, (c + 1) * pc)):  # driver-loop: over one task's values
            var s = Int(segs.unsafe_load(i))
            if s < n_seg:
                tcp.unsafe_store(c * ns + s, tcp.unsafe_load(c * ns + s) + Int32(1))

    host_parallelize(count_task, pt)
    var cnt = List[Int32](length=ns, fill=Int32(0))
    var start = List[Int32](length=ns, fill=Int32(0))
    var cntp = _pi(Int(cnt.unsafe_ptr()))
    var stp = _pi(Int(start.unsafe_ptr()))
    var st_tasks = host_predict_task_count_work(n_seg, 2 * n_seg * pt)
    var st_chunk = host_predict_chunk(n_seg, st_tasks)

    def seg_totals(c: Int) {imm tcp, imm cntp, imm n_seg, imm ns, imm pt, imm st_chunk}:
        for s in range(c * st_chunk, min(n_seg, (c + 1) * st_chunk)):  # driver-loop: over one task's segments
            var m = Int32(0)
            for t in range(pt):  # driver-loop: over the counting tasks (at most one per core)
                m += tcp.unsafe_load(t * ns + s)
            cntp.unsafe_store(s, m)

    host_parallelize(seg_totals, st_tasks)
    var total = 0
    for s in range(n_seg):  # driver-loop: over the segments' offsets (a scan over segments, parameter-sized)
        start[s] = Int32(total)
        total += Int(cnt[s])

    def task_starts(c: Int) {imm tcp, imm stp, imm n_seg, imm ns, imm pt, imm st_chunk}:
        for s in range(c * st_chunk, min(n_seg, (c + 1) * st_chunk)):  # driver-loop: over one task's segments
            var at = stp.unsafe_load(s)
            for t in range(pt):  # driver-loop: over the counting tasks, in index order
                var m = tcp.unsafe_load(t * ns + s)
                tcp.unsafe_store(t * ns + s, at)
                at += m

    host_parallelize(task_starts, st_tasks)
    var order = List[UInt32](length=max(1, total), fill=UInt32(0))
    var odp = _pu(Int(order.unsafe_ptr()))

    def place_task(c: Int) {imm segs, imm tcp, imm odp, imm n, imm n_seg, imm ns, imm pc}:
        for i in range(c * pc, min(n, (c + 1) * pc)):  # driver-loop: over one task's values, index order
            var s = Int(segs.unsafe_load(i))
            if s < n_seg:
                var at = Int(tcp.unsafe_load(c * ns + s))
                odp.unsafe_store(at, UInt32(i))
                tcp.unsafe_store(c * ns + s, Int32(at + 1))

    host_parallelize(place_task, pt)
    _ = len(tcount)  # read and written by every task above
    var cens = List[Int32](length=max(1, n_seg), fill=Int32(0))
    var op = _pu(Int(order.unsafe_ptr()))
    var sp = _pi(Int(start.unsafe_ptr()))
    var cp = _pi(Int(cnt.unsafe_ptr()))
    var ep = _pi(Int(cens.unsafe_ptr()))
    var tasks = host_predict_task_count_work(n_seg, 32 * n + 16 * n_seg * n_p)
    var chunk = host_predict_chunk(n_seg, tasks)
    # lane devices-gaps-a (2026-11-29): a segment of at least PMX_WIDE_SEG values (vpc's single segment of
    # equal-count edges) sorts across the cores before the per-segment tasks: its members' order keys as exact
    # float64 words through the host's parallel stable sort (core/host_sort64.mojo; ties by the member's place, which
    # is index order, so the order is the serial sort of (key, index)), its censored count folded per chunk. The
    # same order, so the same words; smaller segments sort in their task as before.
    var wide = List[Int32](length=max(1, n_seg), fill=Int32(0))
    for s in range(n_seg):  # driver-loop: over the segments (parameter-sized): the wide ones only
        var m = Int(cnt[s])
        if m < PMX_WIDE_SEG:
            continue
        wide[s] = Int32(1)
        _wide_segment(vals, op.unsafe_offset(Int(start[s])), m, ep.unsafe_offset(s))
    var wp = _pi(Int(wide.unsafe_ptr()))

    def body(c: Int) {imm vals, imm op, imm sp, imm cp, imm ep, imm wp, imm probs, imm n_p, imm q, imm n_seg,
                      imm chunk}:
        var ninf = -_nd_inf()
        for s in range(c * chunk, min(n_seg, (c + 1) * chunk)):  # driver-loop: over one task's segments
            var base = Int(sp.unsafe_load(s))
            var m = Int(cp.unsafe_load(s))
            if wp.unsafe_load(s) == Int32(0):
                var keys = List[UInt64](capacity=m)
                for i in range(m):  # driver-loop: over one segment's members
                    var o = op.unsafe_load(base + i)
                    keys.append((UInt64(pmx_order_key(vals.unsafe_load(Int(o)))) << 32) | UInt64(o))
                sort(keys)
                var ncens = 0
                for i in range(m):  # driver-loop: over one segment's members, sorted
                    var o = UInt32(keys[i] & UInt64(0xFFFFFFFF))
                    op.unsafe_store(base + i, o)
                    if vals.unsafe_load(Int(o)) == ninf:
                        ncens += 1
                ep.unsafe_store(s, Int32(ncens))
            for p in range(n_p):  # driver-loop: over the requested probabilities
                if m == 0:
                    q.unsafe_store(s * n_p + p, _nd_nan())
                    continue
                var pos = pmx_type7_position(m, probs.unsafe_load(p))
                var j = pos[0]
                var lo = vals.unsafe_load(Int(op.unsafe_load(base + j)))
                var hi = vals.unsafe_load(Int(op.unsafe_load(base + min(j + 1, m - 1))))
                var value = pmx_type7_value(lo, hi, pos[1])
                q.unsafe_store(s * n_p + p, value)

    host_parallelize(body, tasks)
    _ = len(wide)
    return HostSegq(order^, start^, cnt^, cens^)


#: lane devices-gaps-a: from this many values a segment sorts across the cores (`_wide_segment`); values per task of
#: its passes
comptime PMX_WIDE_SEG = 1 << 15
comptime _WIDE_CHUNK = 8192


def _wide_segment(vals: PF, members: PU, m: Int, cens: PI):
    """One segment's m members (value indices, index order) sorted by (order key, index) across the host cores, in
    place, and its censored (-inf) count into cens[0]: the per-segment task's words (see the caller)."""
    var keys = List[Float64](length=m, fill=0.0)
    var kp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(keys.unsafe_ptr()))
    var nch = (m + _WIDE_CHUNK - 1) // _WIDE_CHUNK

    def key_task(c: Int) {imm vals, imm members, imm kp, imm m}:
        for i in range(c * _WIDE_CHUNK, min(m, (c + 1) * _WIDE_CHUNK)):  # driver-loop: over one task's members
            # the order key is a 32-bit word: exact in a float64, so the float order is the key order
            kp[unsafe_offset=i] = Float64(Int(pmx_order_key(vals.unsafe_load(Int(members.unsafe_load(i))))))

    host_parallelize(key_task, nch, 8 * m)
    var ids = host_sort_ids64(kp, m)
    var sorted = List[UInt32](length=m, fill=UInt32(0))
    var parts = List[Int32](length=nch, fill=Int32(0))
    var srp = _pu(Int(sorted.unsafe_ptr()))
    var ptp = _pi(Int(parts.unsafe_ptr()))
    var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))

    def gather_task(c: Int) {imm vals, imm members, imm srp, imm ptp, imm ip, imm m}:
        var ninf = -_nd_inf()
        var nc = 0
        for i in range(c * _WIDE_CHUNK, min(m, (c + 1) * _WIDE_CHUNK)):  # driver-loop: over one task's positions
            var o = members.unsafe_load(ip[unsafe_offset=i])
            srp.unsafe_store(i, o)
            if vals.unsafe_load(Int(o)) == ninf:
                nc += 1
        ptp.unsafe_store(c, Int32(nc))

    host_parallelize(gather_task, nch, 8 * m)

    def copy_task(c: Int) {imm members, imm srp, imm m}:
        for i in range(c * _WIDE_CHUNK, min(m, (c + 1) * _WIDE_CHUNK)):  # driver-loop: over one task's positions
            members.unsafe_store(i, srp.unsafe_load(i))

    host_parallelize(copy_task, nch, 2 * m)
    var total = 0
    for c in range(nch):  # driver-loop: over the passes' tasks (m / _WIDE_CHUNK): an exact integer sum
        total += Int(parts[c])
    cens.unsafe_store(0, Int32(total))
    _ = len(keys)
    _ = len(ids)
    _ = len(sorted)
    _ = len(parts)


# ---------------------------------------------------------------------------------------------- the runs ----


def pmx_strata_host(codes: Int, n: Int) raises -> Int:
    """max(codes) + 1, or -1 when a code is negative (pmx/device.mojo `pmx_strata_device`)."""
    var p = _pi(codes)
    # lane audit-devices (2026-11-29): the integer max and min folded per task across the host's cores, then over
    # the tasks (was one serial walk over the n codes); an exact integer fold, so any split gives the same answer
    var tasks = host_predict_task_count_work(n, 4 * n)
    var chunk = host_predict_chunk(n, tasks)
    var parts = List[Int32](length=2 * max(1, tasks), fill=Int32(0))
    var pp = _pi(Int(parts.unsafe_ptr()))

    def fold(c: Int) {imm p, imm pp, imm n, imm chunk}:
        var thi = Int32(-1)
        var tlo = Int32(0)
        for i in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's codes
            var v = p.unsafe_load(i)
            if v > thi:
                thi = v
            if v < tlo:
                tlo = v
        pp.unsafe_store(2 * c, thi)
        pp.unsafe_store(2 * c + 1, tlo)

    host_parallelize(fold, tasks)
    var hi = Int32(-1)
    var lo = Int32(0)
    for c in range(tasks):  # driver-loop: over the tasks' partial folds (at most one per core)
        if parts[2 * c] > hi:
            hi = parts[2 * c]
        if parts[2 * c + 1] < lo:
            lo = parts[2 * c + 1]
    if lo < Int32(0):
        return -1
    return Int(hi) + 1


def pmx_vpc_host(a: PmxVpcArgs) raises -> Int:
    """pmx/device.mojo `pmx_vpc_device` on the CPU column, the same steps in the same order."""
    var flags = List[Int32](length=PMX_FLAGS, fill=Int32(0))
    var fp = _pi(Int(flags.unsafe_ptr()))
    var n = a.n
    var R = a.n_rep
    var B = a.n_bins
    var G = a.n_strata * B
    var P = a.n_pi
    var C = a.n_ci
    var x = _pf(a.x)
    var y = _pf(a.y)
    var sim = _pf(a.sim)
    var pred = _pf(a.pred)
    _flag_nonfinite(x, n, fp)
    _flag_nonfinite(y, n, fp)
    _flag_nonfinite(sim, R * n, fp)
    if a.correct:
        _flag_nonfinite(pred, n, fp)
        var lower = a.lower
        var tasks = host_predict_task_count_work(n, 2 * n)
        var chunk = host_predict_chunk(n, tasks)

        def check_pred(c: Int) {imm pred, imm n, imm chunk, imm lower, imm fp}:
            for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's predictions
                if not (pred.unsafe_load(j) > lower):
                    fp.unsafe_store(PMX_ERR_PRED_LB, Int32(1))
                    return

        host_parallelize(check_pred, tasks)
    var code = _lowest(flags)
    if code != 0:
        return code
    var edges = _pf(a.edges_out)
    if a.explicit_edges:
        for b in range(B + 1):  # driver-loop: over the bin edges (a parameter)
            edges.unsafe_store(b, _pf(a.edges_in).unsafe_load(b))
    else:
        var one = List[UInt32](length=max(1, n), fill=UInt32(0))
        var probs = pmx_count_probs(B)
        var eq = pmx_segq_host(x, _pu(Int(one.unsafe_ptr())), n, 1, _pf(Int(probs.unsafe_ptr())), B + 1, edges)
        _ = eq^
        _ = probs^
        _ = one^
    var seg = List[UInt32](length=max(1, n), fill=UInt32(0))
    var segp = _pu(Int(seg.unsafe_ptr()))
    var strata = _pi(a.strata)
    var has_strata = a.n_strata > 1
    var tasks = host_predict_task_count_work(n, 64 * n)
    var chunk = host_predict_chunk(n, tasks)

    def bins(c: Int) {imm x, imm edges, imm B, imm strata, imm has_strata, imm n, imm G, imm segp, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            var b = pmx_bin_of(x.unsafe_load(j), edges, B)
            var s = Int(strata.unsafe_load(j)) if has_strata else 0
            segp.unsafe_store(j, UInt32(G) if b < 0 else UInt32(s * B + b))

    host_parallelize(bins, tasks)
    var pred_bin = _pf(a.pred_bin_out)
    if a.correct:
        var half: List[Float32] = [Float32(0.5)]
        var pq = pmx_segq_host(pred, segp, n, G, _pf(Int(half.unsafe_ptr())), 1, pred_bin)
        _ = pq^
        _ = half^
    else:
        for g in range(G):  # driver-loop: over the bins (strata times bins, parameters)
            pred_bin.unsafe_store(g, _nd_nan())
    var yv = List[Float32](length=max(1, n), fill=Float32(0))
    var sv = List[Float32](length=max(1, R * n), fill=Float32(0))
    var yvp = _pf(Int(yv.unsafe_ptr()))
    var svp = _pf(Int(sv.unsafe_ptr()))
    var correct = a.correct
    var lower = a.lower
    var lloq = a.lloq
    var uloq = a.uloq

    _vpc_values(y, n, n, pred, pred_bin, segp, G, correct, lower, lloq, uloq, yvp)
    _vpc_values(sim, R * n, n, pred, pred_bin, segp, G, correct, lower, lloq, uloq, svp)
    var obs_q = _pf(a.obs_q_out)
    var oq = pmx_segq_host(yvp, segp, n, G, _pf(a.pi), P, obs_q)
    var count = _pi(a.count_out)
    var mid = _pf(a.mid_out)
    var obs_blq = _pf(a.obs_blq_out)
    var mode = a.mid_mode
    # perf-audit-12: the bins are independent units (the device column runs one thread per bin), so their midpoint
    # folds run across the host cores, each bin's fold in its sorted order as before (was one serial pass over n)
    var o_ord = _pu(Int(oq.order.unsafe_ptr()))
    var o_cnt = _pi(Int(oq.cnt.unsafe_ptr()))
    var o_start = _pi(Int(oq.start.unsafe_ptr()))
    var o_cens = _pi(Int(oq.cens.unsafe_ptr()))
    var gt = host_predict_task_count_work(G, 4 * n + 16 * G)
    var gc = host_predict_chunk(G, gt)

    def bin_stats(t: Int) {imm o_ord, imm o_cnt, imm o_start, imm o_cens, imm count, imm mid, imm obs_blq, imm x,
                      imm edges, imm mode, imm B, imm G, imm gc}:
        for g in range(t * gc, min(G, (t + 1) * gc)):  # driver-loop: over one task's bins (strata times bins)
            var c = Int(o_cnt.unsafe_load(g))
            count.unsafe_store(g, Int32(c))
            var b = g % B
            mid.unsafe_store(g, pmx_bin_mid(x, o_ord, Int(o_start.unsafe_load(g)), c,
                                            edges.unsafe_load(b), edges.unsafe_load(b + 1), mode))
            obs_blq.unsafe_store(g, _frac(Int(o_cens.unsafe_load(g)), c))

    host_parallelize(bin_stats, gt)
    _ = len(oq.order)
    var sseg = List[UInt32](length=max(1, R * n), fill=UInt32(0))
    var ssp = _pu(Int(sseg.unsafe_ptr()))
    var rn = R * n
    var st = host_predict_task_count_work(rn, 16 * rn)
    var sc = host_predict_chunk(rn, st)

    def sim_segments(c: Int) {imm segp, imm ssp, imm n, imm R, imm G, imm rn, imm sc}:
        for t in range(c * sc, min(rn, (c + 1) * sc)):  # driver-loop: over one task's simulated values
            var g = Int(segp.unsafe_load(t % n))
            ssp.unsafe_store(t, UInt32(G * R) if g >= G else UInt32((t // n) * G + g))

    host_parallelize(sim_segments, st)
    var sim_q = _pf(a.sim_q_out)
    var sq = pmx_segq_host(svp, ssp, rn, R * G, _pf(a.pi), P, sim_q)
    var sim_blq = List[Float32](length=max(1, R * G), fill=Float32(0))
    # lane audit-devices (2026-11-29): the (replicate, bin) segments' fractions across the host's cores (was a
    # serial loop over the R x G segments); one word each, the same words
    var rg = R * G
    var bt = host_predict_task_count_work(rg, 16 * rg)
    var bc = host_predict_chunk(rg, bt)
    var sbw = _pf(Int(sim_blq.unsafe_ptr()))
    var sqc = _pi(Int(sq.cens.unsafe_ptr()))
    var sqn = _pi(Int(sq.cnt.unsafe_ptr()))

    def fractions(c: Int) {imm sbw, imm sqc, imm sqn, imm rg, imm bc}:
        for s in range(c * bc, min(rg, (c + 1) * bc)):  # driver-loop: over one task's segments
            sbw.unsafe_store(s, _frac(Int(sqc.unsafe_load(s)), Int(sqn.unsafe_load(s))))

    host_parallelize(fractions, bt)
    var cseg = List[UInt32](length=max(1, R * G * P), fill=UInt32(0))
    _replicate_segments(sim_q, R * G * P, G * P, _pu(Int(cseg.unsafe_ptr())))
    var cq = pmx_segq_host(sim_q, _pu(Int(cseg.unsafe_ptr())), R * G * P, G * P, _pf(a.ci), C, _pf(a.ci_q_out))
    var bseg = List[UInt32](length=max(1, R * G), fill=UInt32(0))
    var sbp = _pf(Int(sim_blq.unsafe_ptr()))
    _replicate_segments(sbp, R * G, G, _pu(Int(bseg.unsafe_ptr())))
    var bq = pmx_segq_host(sbp, _pu(Int(bseg.unsafe_ptr())), R * G, G, _pf(a.ci), C, _pf(a.blq_ci_out))
    _ = bq^
    _ = bseg^
    _ = cq^
    _ = cseg^
    _ = sim_blq^
    _ = sq^
    _ = sseg^
    _ = oq^
    _ = sv^
    _ = yv^
    _ = seg^
    _ = flags^
    return 0


def _vpc_values(src: PF, total: Int, n: Int, pred: PF, pred_bin: PF, segp: PU, G: Int, correct: Bool,
                lower: Float32, lloq: Float32, uloq: Float32, dst: PF):
    """pmx/device.mojo `pmx_vpc_value_kernel` on the CPU column: dst[t] = the censored (raw scale), then
    prediction-corrected value of src[t], column t % n; split across the cores."""
    var tasks = host_predict_task_count_work(total, 32 * total)
    var chunk = host_predict_chunk(total, tasks)

    def body(c: Int) {imm src, imm total, imm dst, imm chunk, imm n, imm pred, imm pred_bin, imm segp, imm G,
                      imm correct, imm lower, imm lloq, imm uloq}:
        for t in range(c * chunk, min(total, (c + 1) * chunk)):  # driver-loop: over one task's values
            var j = t % n
            var yy = src.unsafe_load(t)
            var cc = pmx_censor(yy, lloq, uloq)
            if pmx_is_finite(cc) and correct:
                var g = Int(segp.unsafe_load(j))
                if g < G:
                    cc = pmx_pred_correct(yy, pred.unsafe_load(j), pred_bin.unsafe_load(g), lower)
            dst.unsafe_store(t, cc)

    host_parallelize(body, tasks)


def _frac(cens: Int, cnt: Int) -> Float32:
    """pmx/device.mojo `pmx_fraction_kernel`'s word."""
    return _nd_nan() if cnt == 0 else _nd_div(Float32(cens), Float32(cnt))


def _replicate_segments(vals: PF, total: Int, period: Int, dst: PU):
    """pmx/device.mojo `pmx_replicate_segment_kernel` on the CPU column."""
    var tasks = host_predict_task_count_work(total, 16 * total)
    var chunk = host_predict_chunk(total, tasks)

    def body(c: Int) {imm vals, imm total, imm period, imm dst, imm chunk}:
        for t in range(c * chunk, min(total, (c + 1) * chunk)):  # driver-loop: over one task's values
            var v = vals.unsafe_load(t)
            dst.unsafe_store(t, UInt32(period) if v != v else UInt32(t % period))

    host_parallelize(body, tasks)


def _tests_host(v: PF, n: Int, dst: PF):
    """pmx/device.mojo `_tests_device` on the CPU column: the same terms, the same fold order."""
    # lane audit-devices (2026-11-29): every elementwise pass below runs across the host's cores (were five serial
    # loops over the values); each writes its own element, and the folds are `host_sum_f32_fixed`'s, unchanged
    var seg = List[UInt32](length=max(1, n), fill=UInt32(0))
    var segw = _pu(Int(seg.unsafe_ptr()))
    var vt = host_predict_task_count_work(n, 2 * n)
    var vc = host_predict_chunk(n, vt)

    def split(c: Int) {imm v, imm segw, imm n, imm vc}:
        for j in range(c * vc, min(n, (c + 1) * vc)):  # driver-loop: over one task's values (finite / non-finite)
            segw.unsafe_store(j, UInt32(0) if pmx_is_finite(v.unsafe_load(j)) else UInt32(1))

    host_parallelize(split, vt)
    var none = List[Float32](length=1, fill=Float32(0))
    var qnone = List[Float32](length=1, fill=Float32(0))
    var sq = pmx_segq_host(v, _pu(Int(seg.unsafe_ptr())), n, 1, _pf(Int(none.unsafe_ptr())), 0, _pf(Int(qnone.unsafe_ptr())))
    var nf = Int(sq.cnt[0])
    var d1 = List[Float32](length=max(1, n), fill=Float32(0))
    var d2 = List[Float32](length=max(1, n), fill=Float32(0))
    var d3 = List[Float32](length=max(1, n), fill=Float32(0))
    var d4 = List[Float32](length=max(1, n), fill=Float32(0))
    var terms = List[Float32](length=max(1, n), fill=Float32(0))
    var sums = List[Float32](length=PMX_SUM_SLOTS, fill=Float32(0))
    var p1 = _pf(Int(d1.unsafe_ptr()))
    var p2 = _pf(Int(d2.unsafe_ptr()))
    var p3 = _pf(Int(d3.unsafe_ptr()))
    var p4 = _pf(Int(d4.unsafe_ptr()))
    var pterm = _pf(Int(terms.unsafe_ptr()))
    var sop = _pu(Int(sq.order.unsafe_ptr()))
    var ft = host_predict_task_count_work(nf, 64 * nf)
    var fc = host_predict_chunk(nf, ft)

    def gather(c: Int) {imm v, imm sop, imm p1, imm nf, imm fc}:
        for i in range(c * fc, min(nf, (c + 1) * fc)):  # driver-loop: over one task's sorted finite values
            p1.unsafe_store(i, v.unsafe_load(Int(sop.unsafe_load(i))))

    host_parallelize(gather, ft)
    sums[PMX_SUM_X] = host_sum_f32_fixed(d1, n)
    var sx = sums[PMX_SUM_X]

    def moments(c: Int) {imm p1, imm p2, imm p3, imm p4, imm sx, imm nf, imm fc}:
        for i in range(c * fc, min(nf, (c + 1) * fc)):  # driver-loop: over one task's sorted finite values
            var t = pmx_moment_terms(p1.unsafe_load(i), sx, nf)
            p1.unsafe_store(i, t[0])
            p2.unsafe_store(i, t[1])
            p3.unsafe_store(i, t[2])
            p4.unsafe_store(i, t[3])

    host_parallelize(moments, ft)
    sums[PMX_SUM_D2] = host_sum_f32_fixed(d2, n)
    sums[PMX_SUM_D3] = host_sum_f32_fixed(d3, n)
    sums[PMX_SUM_D4] = host_sum_f32_fixed(d4, n)

    def sw_terms0(c: Int) {imm p1, imm pterm, imm nf, imm fc}:
        for i in range(c * fc, min(nf, (c + 1) * fc)):  # driver-loop: over one task's sorted finite values
            pterm.unsafe_store(i, pmx_sw_term(i, nf, 0, Float32(0), p1.unsafe_load(i)))

    host_parallelize(sw_terms0, ft)
    sums[PMX_SUM_MTM] = host_sum_f32_fixed(terms, n)
    var mtm = sums[PMX_SUM_MTM]

    def sw_terms1(c: Int) {imm p1, imm pterm, imm mtm, imm nf, imm fc}:
        for i in range(c * fc, min(nf, (c + 1) * fc)):  # driver-loop: over one task's sorted finite values
            pterm.unsafe_store(i, pmx_sw_term(i, nf, 1, mtm, p1.unsafe_load(i)))

    host_parallelize(sw_terms1, ft)
    sums[PMX_SUM_AY] = host_sum_f32_fixed(terms, n)
    pmx_tests_finish(nf, _pf(Int(sums.unsafe_ptr())), dst)
    _ = sums^
    _ = terms^
    _ = d4^
    _ = d3^
    _ = d2^
    _ = d1^
    _ = sq^
    _ = qnone^
    _ = none^
    _ = seg^


def _filled_host[CENS: Int](y: PF, sim: PF, n: Int, k: Int, lloq: Float32, ipred: PF, rows: PI, count: PI, lo: UInt32,
                            hi: UInt32, filled: PF, tasks: Int, chunk: Int):
    """pmx/device.mojo `pmx_filled_kernel` on the CPU column."""

    def body(c: Int) {imm y, imm sim, imm n, imm k, imm lloq, imm ipred, imm rows, imm count, imm lo, imm hi, imm filled,
                      imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            var v = y.unsafe_load(j)
            if v < lloq:
                v = pmx_censored_value[CENS](sim, n, k, j, lloq, ipred, rows, count, lo, hi)
            filled.unsafe_store(j, v)

    host_parallelize(body, tasks)


def _censored_host(cens: Int, y: PF, sim: PF, n: Int, k: Int, lloq: Float32, ipred: PF, rows: PI, count: PI, seed: Int,
                   filled: PF, drawn: PF, tasks: Int, chunk: Int):
    """The observations under the limit with their values, into `filled`; for PMX_CENS_CDF the replicates with theirs, into
    `drawn`, by the lists `rows` and `count` made here."""
    var lo = UInt32(seed & 0xFFFFFFFF)
    var hi = UInt32((seed >> 32) & 0xFFFFFFFF)
    if cens == PMX_CENS_IPRED:
        _filled_host[PMX_CENS_IPRED](y, sim, n, k, lloq, ipred, rows, count, lo, hi, filled, tasks, chunk)
        return
    if cens == PMX_CENS_PPRED:
        _filled_host[PMX_CENS_PPRED](y, sim, n, k, lloq, ipred, rows, count, lo, hi, filled, tasks, chunk)
        return
    if cens == PMX_CENS_LIMIT:
        _filled_host[PMX_CENS_LIMIT](y, sim, n, k, lloq, ipred, rows, count, lo, hi, filled, tasks, chunk)
        return

    def lists(c: Int) {imm sim, imm n, imm k, imm lloq, imm rows, imm count, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            count.unsafe_store(j, Int32(pmx_below_list(sim, n, k, j, lloq, rows)))

    host_parallelize(lists, tasks)
    _filled_host[PMX_CENS_CDF](y, sim, n, k, lloq, ipred, rows, count, lo, hi, filled, tasks, chunk)
    var total = k * n
    var draws = host_predict_task_count_work(total, 16 * total)
    var each = host_predict_chunk(total, draws)

    def replicates(c: Int) {imm sim, imm n, imm lloq, imm rows, imm count, imm lo, imm hi, imm drawn, imm total, imm each}:
        for t in range(c * each, min(total, (c + 1) * each)):  # driver-loop: over one task's simulated values
            drawn.unsafe_store(t, pmx_simulated_value(sim, n, t, lloq, rows, count, lo, hi))

    host_parallelize(replicates, draws)


def _smoothed_host(p: PF, y: PF, lloq: Float32, every: Bool, n: Int, k: Int, seed: Int, stream: UInt32, tasks: Int,
                   chunk: Int):
    """pmx/device.mojo `pmx_smooth_kernel` on the CPU column."""
    var lo = UInt32(seed & 0xFFFFFFFF)
    var hi = UInt32((seed >> 32) & 0xFFFFFFFF)

    def body(c: Int) {imm p, imm y, imm lloq, imm every, imm n, imm k, imm lo, imm hi, imm stream, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            var v = p.unsafe_load(j)
            if v == v and (every or y.unsafe_load(j) < lloq):
                p.unsafe_store(j, pmx_smooth_value(v, k, pmx_draw(lo, hi, stream, j)))

    host_parallelize(body, tasks)


def pmx_npde_host(y_addr: Int, sim_addr: Int, ids_addr: Int, n: Int, k: Int, method: Int, lloq: Float32,
                  pd_out: Int, pde_out: Int, npd_out: Int, npde_out: Int, tests_out: Int, cens: Int = 0,
                  ipred_addr: Int = 0, ties: Bool = True, seed: Int = 0) raises -> Int:
    """pmx/device.mojo `pmx_npde_device` on the CPU column: the subjects in parallel."""
    var flags = List[Int32](length=PMX_FLAGS, fill=Int32(0))
    var fp = _pi(Int(flags.unsafe_ptr()))
    var y = _pf(y_addr)
    var sim = _pf(sim_addr)
    var ids = _pi(ids_addr)
    _flag_nonfinite(y, n, fp)
    _flag_nonfinite(sim, k * n, fp)
    var code = _lowest(flags)
    if code != 0:
        return code
    var keep = List[Int32](length=max(1, n), fill=Int32(0))
    var kp = _pi(Int(keep.unsafe_ptr()))
    var pde = _pf(pde_out)
    var pd = _pf(pd_out)
    var tasks = host_predict_task_count_work(n, n * (16 * k + 128))
    var chunk = host_predict_chunk(n, tasks)
    # the observations under the limit with their values, every one of them kept (lane w1091)
    var given = y
    var kept_from = lloq
    var filled = List[Float32]()
    var drawn = List[Float32]()
    var below_rows = List[Int32]()
    var below_count = List[Int32]()
    if cens != PMX_CENS_OMIT:
        kept_from = -_nd_inf()
        var own = _pf(ipred_addr if cens == PMX_CENS_IPRED else y_addr)
        if cens == PMX_CENS_IPRED:
            _flag_nonfinite(own, n, fp)
            code = _lowest(flags)
            if code != 0:
                return code
        filled = List[Float32](length=max(1, n), fill=Float32(0))
        var cells = max(1, k * n) if cens == PMX_CENS_CDF else 1
        drawn = List[Float32](length=cells, fill=Float32(0))
        below_rows = List[Int32](length=cells, fill=Int32(0))
        below_count = List[Int32](length=max(1, n), fill=Int32(0))
        _censored_host(cens, y, sim, n, k, lloq, own, _pi(Int(below_rows.unsafe_ptr())),
                       _pi(Int(below_count.unsafe_ptr())), seed, _pf(Int(filled.unsafe_ptr())),
                       _pf(Int(drawn.unsafe_ptr())), tasks, chunk)
        y = _pf(Int(filled.unsafe_ptr()))
        if cens == PMX_CENS_CDF:
            sim = _pf(Int(drawn.unsafe_ptr()))

    def keep_rows(c: Int) {imm y, imm n, imm kept_from, imm kp, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            kp.unsafe_store(j, Int32(0) if y.unsafe_load(j) < kept_from else Int32(1))

    host_parallelize(keep_rows, tasks)

    def subjects(c: Int) {imm y, imm sim, imm ids, imm n, imm k, imm kp, imm method, imm pde, imm fp, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's rows, a subject at each first row
            var me = ids.unsafe_load(j)
            if j > 0 and ids.unsafe_load(j - 1) == me:
                continue
            var e = j + 1
            while e < n and ids.unsafe_load(e) == me and e - j <= PMX_MAX_SUBJECT_OBS:  # driver-loop: over one subject's rows
                e += 1
            var n_i = e - j
            if n_i > PMX_MAX_SUBJECT_OBS:
                fp.unsafe_store(PMX_ERR_SUBJECT_SIZE, Int32(1))
                continue
            for o in range(j, e):  # driver-loop: over one subject's rows
                pde.unsafe_store(o, _nd_nan())
            var scratch = List[Float32](length=pmx_subject_scratch(n_i), fill=Float32(0))
            var idx = List[Int32](length=n_i, fill=Int32(0))
            var status = pmx_npde_subject(y, sim, n, k, j, n_i, kp, method, _pf(Int(scratch.unsafe_ptr())),
                                          _pi(Int(idx.unsafe_ptr())), pde)
            if status != 0:
                fp.unsafe_store(status, Int32(1))
            _ = scratch^
            _ = idx^

    host_parallelize(subjects, tasks)
    code = _lowest(flags)
    if code != 0:
        return code

    sim = _pf(sim_addr)  # a discrepancy is a rank among the replicates as they were given

    def pds(c: Int) {imm y, imm sim, imm n, imm k, imm kp, imm pd, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            if kp.unsafe_load(j) == Int32(0):
                pd.unsafe_store(j, _nd_nan())
                continue
            var yj = y.unsafe_load(j)
            var below = 0
            for r in range(k):  # driver-loop: over the replicates of one observation
                if sim.unsafe_load(r * n + j) < yj:
                    below += 1
            pd.unsafe_store(j, pmx_pd_value(below, k))

    host_parallelize(pds, tasks)
    if not ties:
        _smoothed_host(pde, given, lloq, True, n, k, seed, PMX_DRAW_PDE, tasks, chunk)
    if not ties or cens == PMX_CENS_CDF:
        _smoothed_host(pd, given, lloq, not ties, n, k, seed, PMX_DRAW_PD, tasks, chunk)
    _ = len(filled)  # read through y up to here, as the draws' tables are through sim
    _ = len(drawn)
    _ = len(below_rows)
    _ = len(below_count)
    var npde = _pf(npde_out)
    var npd = _pf(npd_out)

    def scores(c: Int) {imm pde, imm pd, imm npde, imm npd, imm n, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            npde.unsafe_store(j, identical_ndtri(pde.unsafe_load(j)))
            npd.unsafe_store(j, identical_ndtri(pd.unsafe_load(j)))

    host_parallelize(scores, tasks)
    _tests_host(npde, n, _pf(tests_out))
    _tests_host(npd, n, _pf(tests_out + 4 * PMX_TEST_SLOTS))
    _ = keep^
    _ = flags^
    return 0
