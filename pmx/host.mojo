# SPDX-License-Identifier: Apache-2.0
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
from std.memory import bitcast
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count
from core.device_fold import host_sum_f32_fixed
from checks.numerics import identical_ndtri, _nd_nan, _nd_inf, _nd_div
from pmx.words import (
    PF, PI, PU, PMX_KIND_ETA, PMX_KIND_EPS, PMX_ERR_NONFINITE, PMX_ERR_NOT_PD, PMX_ERR_PRED_LB,
    PMX_ERR_SUBJECT_SIZE, PMX_MAX_SUBJECT_OBS, PMX_SUM_X, PMX_SUM_D2, PMX_SUM_D3, PMX_SUM_D4, PMX_SUM_MTM,
    PMX_SUM_AY, PMX_SUM_SLOTS, PMX_TEST_SLOTS,
    pmx_is_finite, pmx_cholesky, pmx_correlated_draw, pmx_order_key, pmx_type7_position, pmx_type7_value,
    pmx_censor, pmx_pred_correct, pmx_bin_of, pmx_bin_mid, pmx_pd_value, pmx_subject_scratch, pmx_npde_subject,
    pmx_moment_terms, pmx_sw_term, pmx_tests_finish,
)
from pmx.request import PmxVpcArgs, PMX_FLAGS, pmx_count_probs

#: The host binding's negative control (MOJOLEARN_HOST_SABOTAGE, the CPU column's sabotage arm of every expansion
#: lane): every finite segmented quantile moves by one ulp, so the vpc lanes' host column must disagree.
comptime PMX_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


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
    var tasks = host_predict_task_count(n)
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
    var cnt = List[Int32](length=max(1, n_seg), fill=Int32(0))
    for i in range(n):  # driver-loop: the bucket pass's one counting walk (the device's sort is this order)
        var s = Int(segs.unsafe_load(i))
        if s < n_seg:
            cnt[s] += Int32(1)
    var start = List[Int32](length=max(1, n_seg), fill=Int32(0))
    var total = 0
    for s in range(n_seg):  # driver-loop: over the segments' offsets
        start[s] = Int32(total)
        total += Int(cnt[s])
    var place = start.copy()
    var order = List[UInt32](length=max(1, total), fill=UInt32(0))
    for i in range(n):  # driver-loop: the bucket pass's one placement walk, index order
        var s = Int(segs.unsafe_load(i))
        if s < n_seg:
            order[Int(place[s])] = UInt32(i)
            place[s] += Int32(1)
    var cens = List[Int32](length=max(1, n_seg), fill=Int32(0))
    var op = _pu(Int(order.unsafe_ptr()))
    var sp = _pi(Int(start.unsafe_ptr()))
    var cp = _pi(Int(cnt.unsafe_ptr()))
    var ep = _pi(Int(cens.unsafe_ptr()))
    var tasks = host_predict_task_count(n_seg)
    var chunk = host_predict_chunk(n_seg, tasks)

    def body(c: Int) {imm vals, imm op, imm sp, imm cp, imm ep, imm probs, imm n_p, imm q, imm n_seg, imm chunk}:
        var ninf = -_nd_inf()
        for s in range(c * chunk, min(n_seg, (c + 1) * chunk)):  # driver-loop: over one task's segments
            var base = Int(sp.unsafe_load(s))
            var m = Int(cp.unsafe_load(s))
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
                comptime if PMX_HOST_SABOTAGE:
                    # the host column's negative control: one ulp on every finite quantile
                    if pmx_is_finite(value):
                        value = bitcast[DType.float32](bitcast[DType.uint32](value) + UInt32(1))
                q.unsafe_store(s * n_p + p, value)

    host_parallelize(body, tasks)
    return HostSegq(order^, start^, cnt^, cens^)


# ---------------------------------------------------------------------------------------------- the runs ----


def pmx_draws_host(omega: Int, k: Int, sigma: Int, m: Int, n_subjects: Int, n_obs: Int, n_rep: Int, seed: UInt64,
                   eta_out: Int, eps_out: Int) raises -> Int:
    """pmx/device.mojo `pmx_draws_device` on the CPU column."""
    var om = List[Float32](length=max(1, k * k), fill=Float32(0))
    var sg = List[Float32](length=max(1, m * m), fill=Float32(0))
    for i in range(k * k):  # driver-loop: over the parameter matrix (a parameter, not the data)
        om[i] = _pf(omega).unsafe_load(i)
    for i in range(m * m):  # driver-loop: over the parameter matrix (a parameter, not the data)
        sg[i] = _pf(sigma).unsafe_load(i)
    var omp = _pf(Int(om.unsafe_ptr()))
    var sgp = _pf(Int(sg.unsafe_ptr()))
    if k > 0 and not pmx_cholesky(omp, k, k):
        return PMX_ERR_NOT_PD
    if m > 0 and not pmx_cholesky(sgp, m, m):
        return PMX_ERR_NOT_PD
    var eta = _pf(eta_out)
    var eps = _pf(eps_out)
    var n_eta = n_rep * n_subjects
    var n_eps = n_rep * n_obs
    if k > 0 and n_eta > 0:
        var tasks = host_predict_task_count(n_eta)
        var chunk = host_predict_chunk(n_eta, tasks)

        def draw_eta(c: Int) {imm omp, imm k, imm eta, imm n_subjects, imm seed, imm n_eta, imm chunk}:
            for t in range(c * chunk, min(n_eta, (c + 1) * chunk)):  # driver-loop: over one task's (replicate, subject) units
                pmx_correlated_draw(seed, t // n_subjects, t % n_subjects, PMX_KIND_ETA, omp, k, eta + t * k)

        host_parallelize(draw_eta, tasks)
    if m > 0 and n_eps > 0:
        var tasks = host_predict_task_count(n_eps)
        var chunk = host_predict_chunk(n_eps, tasks)

        def draw_eps(c: Int) {imm sgp, imm m, imm eps, imm n_obs, imm seed, imm n_eps, imm chunk}:
            for t in range(c * chunk, min(n_eps, (c + 1) * chunk)):  # driver-loop: over one task's (replicate, observation) units
                pmx_correlated_draw(seed, t // n_obs, t % n_obs, PMX_KIND_EPS, sgp, m, eps + t * m)

        host_parallelize(draw_eps, tasks)
    _ = om^
    _ = sg^
    return 0


def pmx_strata_host(codes: Int, n: Int) raises -> Int:
    """max(codes) + 1, or -1 when a code is negative (pmx/device.mojo `pmx_strata_device`)."""
    var p = _pi(codes)
    var hi = Int32(-1)
    var lo = Int32(0)
    for i in range(n):  # driver-loop: one exact integer fold over the stratum codes
        var c = p.unsafe_load(i)
        if c > hi:
            hi = c
        if c < lo:
            lo = c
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
        var tasks = host_predict_task_count(n)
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
    var tasks = host_predict_task_count(n)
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

    def values(src: PF, total: Int, dst: PF) {imm n, imm pred, imm pred_bin, imm segp, imm G, imm correct, imm lower, imm lloq, imm uloq}:
        var vt = host_predict_task_count(total)
        var vc = host_predict_chunk(total, vt)

        def body(c: Int) {imm src, imm total, imm dst, imm vc, imm n, imm pred, imm pred_bin, imm segp, imm G, imm correct, imm lower, imm lloq, imm uloq}:
            for t in range(c * vc, min(total, (c + 1) * vc)):  # driver-loop: over one task's values
                var j = t % n
                var yy = src.unsafe_load(t)
                var cc = pmx_censor(yy, lloq, uloq)
                if pmx_is_finite(cc) and correct:
                    var g = Int(segp.unsafe_load(j))
                    if g < G:
                        cc = pmx_pred_correct(yy, pred.unsafe_load(j), pred_bin.unsafe_load(g), lower)
                dst.unsafe_store(t, cc)

        host_parallelize(body, vt)

    values(y, n, yvp)
    values(sim, R * n, svp)
    var obs_q = _pf(a.obs_q_out)
    var oq = pmx_segq_host(yvp, segp, n, G, _pf(a.pi), P, obs_q)
    var count = _pi(a.count_out)
    var mid = _pf(a.mid_out)
    var obs_blq = _pf(a.obs_blq_out)
    var mode = a.mid_mode
    for g in range(G):  # driver-loop: over the bins (strata times bins, parameters)
        var c = Int(oq.cnt[g])
        count.unsafe_store(g, Int32(c))
        var b = g % B
        mid.unsafe_store(g, pmx_bin_mid(x, _pu(Int(oq.order.unsafe_ptr())), Int(oq.start[g]), c,
                                        edges.unsafe_load(b), edges.unsafe_load(b + 1), mode))
        obs_blq.unsafe_store(g, _frac(Int(oq.cens[g]), c))
    var sseg = List[UInt32](length=max(1, R * n), fill=UInt32(0))
    var ssp = _pu(Int(sseg.unsafe_ptr()))
    var rn = R * n
    var st = host_predict_task_count(rn)
    var sc = host_predict_chunk(rn, st)

    def sim_segments(c: Int) {imm segp, imm ssp, imm n, imm R, imm G, imm rn, imm sc}:
        for t in range(c * sc, min(rn, (c + 1) * sc)):  # driver-loop: over one task's simulated values
            var g = Int(segp.unsafe_load(t % n))
            ssp.unsafe_store(t, UInt32(G * R) if g >= G else UInt32((t // n) * G + g))

    host_parallelize(sim_segments, st)
    var sim_q = _pf(a.sim_q_out)
    var sq = pmx_segq_host(svp, ssp, rn, R * G, _pf(a.pi), P, sim_q)
    var sim_blq = List[Float32](length=max(1, R * G), fill=Float32(0))
    for s in range(R * G):  # driver-loop: over the (replicate, bin) segments
        sim_blq[s] = _frac(Int(sq.cens[s]), Int(sq.cnt[s]))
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


def _frac(cens: Int, cnt: Int) -> Float32:
    """pmx/device.mojo `pmx_fraction_kernel`'s word."""
    return _nd_nan() if cnt == 0 else _nd_div(Float32(cens), Float32(cnt))


def _replicate_segments(vals: PF, total: Int, period: Int, dst: PU):
    """pmx/device.mojo `pmx_replicate_segment_kernel` on the CPU column."""
    var tasks = host_predict_task_count(total)
    var chunk = host_predict_chunk(total, tasks)

    def body(c: Int) {imm vals, imm total, imm period, imm dst, imm chunk}:
        for t in range(c * chunk, min(total, (c + 1) * chunk)):  # driver-loop: over one task's values
            var v = vals.unsafe_load(t)
            dst.unsafe_store(t, UInt32(period) if v != v else UInt32(t % period))

    host_parallelize(body, tasks)


def _tests_host(v: PF, n: Int, dst: PF):
    """pmx/device.mojo `_tests_device` on the CPU column: the same terms, the same fold order."""
    var seg = List[UInt32](length=max(1, n), fill=UInt32(0))
    for j in range(n):  # driver-loop: over the values (the finite / non-finite split)
        seg[j] = UInt32(0) if pmx_is_finite(v.unsafe_load(j)) else UInt32(1)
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
    for i in range(nf):  # driver-loop: over the sorted finite values
        d1[i] = v.unsafe_load(Int(sq.order[i]))
    sums[PMX_SUM_X] = host_sum_f32_fixed(d1, n)
    for i in range(nf):  # driver-loop: over the sorted finite values
        var t = pmx_moment_terms(d1[i], sums[PMX_SUM_X], nf)
        d1[i] = t[0]
        d2[i] = t[1]
        d3[i] = t[2]
        d4[i] = t[3]
    sums[PMX_SUM_D2] = host_sum_f32_fixed(d2, n)
    sums[PMX_SUM_D3] = host_sum_f32_fixed(d3, n)
    sums[PMX_SUM_D4] = host_sum_f32_fixed(d4, n)
    for i in range(nf):  # driver-loop: over the sorted finite values
        terms[i] = pmx_sw_term(i, nf, 0, Float32(0), d1[i])
    sums[PMX_SUM_MTM] = host_sum_f32_fixed(terms, n)
    for i in range(nf):  # driver-loop: over the sorted finite values
        terms[i] = pmx_sw_term(i, nf, 1, sums[PMX_SUM_MTM], d1[i])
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


def pmx_npde_host(y_addr: Int, sim_addr: Int, ids_addr: Int, n: Int, k: Int, method: Int, lloq: Float32,
                  pd_out: Int, pde_out: Int, npd_out: Int, npde_out: Int, tests_out: Int) raises -> Int:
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
    var tasks = host_predict_task_count(n)
    var chunk = host_predict_chunk(n, tasks)

    def keep_rows(c: Int) {imm y, imm n, imm lloq, imm kp, imm chunk}:
        for j in range(c * chunk, min(n, (c + 1) * chunk)):  # driver-loop: over one task's observations
            kp.unsafe_store(j, Int32(0) if y.unsafe_load(j) < lloq else Int32(1))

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
