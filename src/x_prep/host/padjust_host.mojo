# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column of the multiple-testing corrections (lane gpu-owed, 2026-12-02): SC_OP_PADJUST
(`false_discovery_control`) and SC_OP_MULTITEST (`multipletests`) of the x_prep scorecard table, run by
x_prep/host/scorecard_host.mojo's entry. The units are core/padjust_words.mojo's, the device kernels' bodies
(x_prep/padjust_device.mojo), split across the host cores; before, the same work ran in the door
(bindings/stats_tests_native_door.mojo) and device='gpu' was refused by name.

  SC_OP_PADJUST    below PADJ_SPLIT_SETS sets each set runs across the cores (core/padjust64.mojo ONE WIDE SET), from
                   it one serial set per task (core/padjust64.mojo `padjust_set`); the same words either way
  SC_OP_MULTITEST  the gather, the sort (core/host_sort64.mojo, the one parallel stable sort; the sorted words are
                   unique, so the device's radix sort gives the same sequence) and the scatter in chunks of
                   MT_CHUNK hypotheses across the cores; hommel's two passes one unit per mm and per position; the
                   forms, the running extrema and the step decisions in chunks of PJ_CHUNK positions (lane
                   gpu-owed-2: blocked scans and searches, the device kernels' units)
No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from core.d64_words import D64_ZERO, dadd, dv
from core.padjust64 import padjust_set, padjust_set_wide
from core.padjust_words import (
    PW, PB, MT_HOMMEL, MT_OK, PJ_CHUNK, MT_SCAN_NONE, MT_SCAN_MIN_TOP, MT_CUT_NONE, MT_ST_WORDS, MT_ST_DONE,
    MT_ST_STATUS, mt_hommel_c_unit, mt_hommel_fold_unit, pj_last_at, pj_chunks, pj_extremum_unit, pj_starts,
    mt_two_stage, mt_scan_kind, mt_cut_kind, mt_cut_cm, mt_form_unit, mt_scan_unit, mt_cut_unit, mt_cut_finish,
    mt_ts_alpha_prime, mt_ts_first, mt_ts_stage, mt_state_init, mt_decide_unit, MT_LFDR,
)
from core.lfdr_words import LF_CHUNK_WORDS, lf_hull_unit, lf_hull_words, lf_keep_unit, lf_link, lf_value_unit

#: below this many sets each set runs across the cores, from it one serial set per task (the door's former
#: _FDR_SPLIT_SETS, lane devices-gaps-a)
comptime PADJ_SPLIT_SETS = 8
#: hypotheses per task of multipletests' gather, sort placement and scatter
comptime MT_CHUNK = 16384

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def sc_padjust_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]):
    """SC_OP_PADJUST: a [src, dst] (float64, the input's layout), p [m, d, si, sc, method, cm bits]."""
    var m = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var si = p[unsafe_offset=2]
    var sc = p[unsafe_offset=3]
    var method = p[unsafe_offset=4]
    var cm = dv(UInt64(p[unsafe_offset=5]))
    var src = _F64P(unsafe_from_address=a[unsafe_offset=0])
    var dst = _F64P(unsafe_from_address=a[unsafe_offset=1])
    if d < PADJ_SPLIT_SETS:
        for c in range(d):  # driver-loop: over a few sets (below PADJ_SPLIT_SETS), each across the cores
            padjust_set_wide(src.unsafe_offset(c * sc), si, m, method, cm, dst.unsafe_offset(c * sc), si, False, False, dst, 0)
        return

    def task(c: Int) {imm src, imm dst, imm m, imm si, imm sc, imm method, imm cm}:
        padjust_set(src.unsafe_offset(c * sc), si, m, method, cm, dst.unsafe_offset(c * sc), si, False, False, dst, 0)

    host_parallelize(task, d, 128 * d * m)


def _multitest_stages(sp: PW, m: Int, method: Int, maxiter: Int, alpha: UInt64, cm: UInt64, sidak: UInt64,
                      bonf: UInt64, qp: PW, rp: PB, status: MutPointer[Int64, MutUntrackedOrigin]):
    """multipletests' stages on the sorted set across the cores (core/padjust_words.mojo IN STAGES; the device
    column's kernels run the same units): the forms, the blocked running extremum, the blocked step decision (the
    two-stage methods' iterations a driver loop over that decision), the decisions and final values. MT_HOMMEL: qp
    holds the fold's values on entry. Before (lane gpu-owed): `mt_sorted_words`, all of it on one core."""
    var nc = pj_chunks(m)
    var st = List[UInt64](length=MT_ST_WORDS, fill=0)
    var stp = PW(unsafe_from_address=Int(st.unsafe_ptr()))
    mt_state_init(stp, method, alpha)
    if method != MT_HOMMEL:

        def forms(c: Int) {imm sp, imm m, imm method, imm cm, imm qp}:
            for l in range(c * PJ_CHUNK, min((c + 1) * PJ_CHUNK, m)):  # the chunk's positions
                mt_form_unit(l, sp, m, method, cm, qp)

        host_parallelize(forms, nc, 256 * m)
    var ext = List[UInt64](length=nc, fill=0)
    var ep = PW(unsafe_from_address=Int(ext.unsafe_ptr()))
    var starts = List[UInt64](length=nc, fill=0)
    var ssp = PW(unsafe_from_address=Int(starts.unsafe_ptr()))
    var kind = mt_scan_kind(method)
    if kind != MT_SCAN_NONE:
        var down = kind == MT_SCAN_MIN_TOP

        def extremum(c: Int) {imm m, imm qp, imm ep, imm down}:
            pj_extremum_unit(c, m, qp, ep, down)

        host_parallelize(extremum, nc, 16 * m)
        pj_starts(nc, ep, ssp, down)

        def scan(c: Int) {imm m, imm qp, imm ssp, imm kind}:
            mt_scan_unit(c, m, qp, ssp, kind)

        host_parallelize(scan, nc, 32 * m)
    var cut = List[UInt64](length=nc, fill=0)
    var cutp = PW(unsafe_from_address=Int(cut.unsafe_ptr()))
    var cut_kind = mt_cut_kind(method)
    var ccm = mt_cut_cm(method, cm)
    if cut_kind != MT_CUT_NONE:

        def cuts(c: Int) {imm cut_kind, imm sp, imm m, imm ccm, imm stp, imm cutp}:
            mt_cut_unit(c, cut_kind, sp, m, ccm, stp, cutp)

        host_parallelize(cuts, nc, 32 * m)
        if mt_two_stage(method):
            var alpha_prime = mt_ts_alpha_prime(method, alpha)
            mt_ts_first(nc, cutp, stp, m, maxiter, alpha_prime)
            while stp[unsafe_offset=MT_ST_DONE] == 0:  # driver-loop: over the two-stage procedure's stages (at most maxiter)
                host_parallelize(cuts, nc, 32 * m)
                mt_ts_stage(nc, cutp, stp, m, maxiter, alpha_prime)
        else:
            mt_cut_finish(nc, cutp, cut_kind, stp)
    status[unsafe_offset=0] = Int64(stp[unsafe_offset=MT_ST_STATUS])
    if status[unsafe_offset=0] == Int64(MT_OK):

        def decide(c: Int) {imm sp, imm m, imm method, imm alpha, imm sidak, imm bonf, imm stp, imm qp, imm rp}:
            for l in range(c * PJ_CHUNK, min((c + 1) * PJ_CHUNK, m)):  # the chunk's positions
                mt_decide_unit(l, sp, m, method, alpha, sidak, bonf, stp, qp, rp)

        host_parallelize(decide, nc, 32 * m)
    _ = len(st)
    _ = len(ext)
    _ = len(starts)
    _ = len(cut)


def _lfdr_stages(sp: PW, m: Int, qp: PW):
    """method='lfdr' on the sorted set across the cores (core/lfdr_words.mojo; the device column's kernels run the same
    units): each chunk's hull, its corners of the whole majorant, their neighbours, each position's value into qp."""
    var nc = pj_chunks(m)
    var hull = List[UInt64](length=lf_hull_words(m, nc), fill=0)
    var hp = PW(unsafe_from_address=Int(hull.unsafe_ptr()))
    var words = List[UInt64](length=LF_CHUNK_WORDS * nc, fill=0)
    var wp = PW(unsafe_from_address=Int(words.unsafe_ptr()))

    def hulls(c: Int) {imm sp, imm m, imm hp, imm wp, imm nc}:
        lf_hull_unit(c, sp, m, hp, wp, nc)

    host_parallelize(hulls, nc, 64 * m)

    def keep(c: Int) {imm nc, imm sp, imm hp, imm wp}:
        lf_keep_unit(c, nc, sp, hp, wp)

    # a tangent is up to 15 x 15 steps of two slopes, about 40 operations each
    host_parallelize(keep, nc, 9000 * nc * nc)
    lf_link(nc, m, hp, wp)

    def values(c: Int) {imm sp, imm m, imm hp, imm wp, imm nc, imm qp}:
        for l in range(c * PJ_CHUNK, min((c + 1) * PJ_CHUNK, m)):  # the chunk's positions
            lf_value_unit(l, sp, m, hp, wp, nc, qp)

    host_parallelize(values, nc, 64 * m)
    _ = len(hull)
    _ = len(words)


def sc_multitest_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]):
    """SC_OP_MULTITEST: a [src (f64 m), corrected (f64 m, out), reject (u8 m, out), status (i64 1, out)],
    p [m, method, maxiter, flags (1 is_sorted, 2 returnsorted), alpha, cm, sidak level, bonferroni level (float64
    bits)]."""
    var m = p[unsafe_offset=0]
    var method = p[unsafe_offset=1]
    var maxiter = p[unsafe_offset=2]
    var is_sorted = (p[unsafe_offset=3] & 1) != 0
    var in_sorted = (p[unsafe_offset=3] & 3) != 0
    var src = PW(unsafe_from_address=a[unsafe_offset=0])
    var dst = PW(unsafe_from_address=a[unsafe_offset=1])
    var mask = PB(unsafe_from_address=a[unsafe_offset=2])
    var status = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
    status[unsafe_offset=0] = Int64(MT_OK)
    if m < 1:
        return
    var chunks = (m + MT_CHUNK - 1) // MT_CHUNK
    var vals = List[UInt64](length=m, fill=0)
    var vp = PW(unsafe_from_address=Int(vals.unsafe_ptr()))

    def gather(c: Int) {imm m, imm src, imm vp}:
        for i in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, m)):  # the chunk's p-values, -0 read as +0
            vp[unsafe_offset=i] = dadd(src[unsafe_offset=i], D64_ZERO)

    host_parallelize(gather, chunks, 16 * m)
    var srt = List[UInt64](length=1 if is_sorted else m, fill=0)
    var sp = vp if is_sorted else PW(unsafe_from_address=Int(srt.unsafe_ptr()))
    var ids = List[Int]()
    if not is_sorted:
        ids = host_sort_ids64(_F64P(unsafe_from_address=Int(vp)), m)
        var idp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))

        def place(c: Int) {imm m, imm vp, imm sp, imm idp}:
            for l in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, m)):  # the chunk's sorted positions
                sp[unsafe_offset=l] = vp[unsafe_offset=idp[unsafe_offset=l]]

        host_parallelize(place, chunks, 4 * m)
    var q = List[UInt64](length=m, fill=0)
    var qp = PW(unsafe_from_address=Int(q.unsafe_ptr()))
    var rej = List[UInt8](length=m, fill=0)
    var rp = PB(unsafe_from_address=Int(rej.unsafe_ptr()))
    var cim = List[UInt64](length=m + 1 if method == MT_HOMMEL else 1, fill=0)
    if method == MT_HOMMEL:
        var cp = PW(unsafe_from_address=Int(cim.unsafe_ptr()))
        if m > 1:
            # m^2 / 2 terms, each a binary64 product, a division and a comparison (about 320 operations on 64-bit words)
            var units = max(1, host_predict_task_count_work(m - 1, 160 * m * m))
            var chunk = host_predict_chunk(m - 1, units)

            def mins(unit: Int) {imm cp, imm sp, imm m, imm chunk}:
                for u in range(unit * chunk, min((unit + 1) * chunk, m - 1)):  # this task's mm = u + 2
                    mt_hommel_c_unit(u + 2, sp, m, cp)

            host_parallelize(mins, units)
        # m stages a position: two comparisons, and a binary64 product for half of them
        var p_units = max(1, host_predict_task_count_work(m, 40 * m * m))
        var p_chunk = host_predict_chunk(m, p_units)

        def fold(unit: Int) {imm cp, imm sp, imm qp, imm m, imm p_chunk}:
            for l in range(unit * p_chunk, min((unit + 1) * p_chunk, m)):  # this task's positions
                mt_hommel_fold_unit(l, sp, m, cp, qp)

        host_parallelize(fold, p_units)
    if method == MT_LFDR:
        _lfdr_stages(sp, m, qp)
    _multitest_stages(sp, m, method, maxiter, UInt64(p[unsafe_offset=4]), UInt64(p[unsafe_offset=5]), UInt64(p[unsafe_offset=6]), UInt64(p[unsafe_offset=7]), qp, rp,
                      status)

    def scatter(c: Int) {imm m, imm in_sorted, imm vp, imm sp, imm qp, imm rp, imm dst, imm mask}:
        for i in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, m)):  # the chunk's hypotheses
            var at = i if in_sorted else pj_last_at(sp, m, vp[unsafe_offset=i])
            dst[unsafe_offset=i] = qp[unsafe_offset=at]
            mask[unsafe_offset=i] = rp[unsafe_offset=at]

    host_parallelize(scatter, chunks, 64 * m)
    _ = len(vals)
    _ = len(srt)
    _ = len(ids)
    _ = len(q)
    _ = len(rej)
    _ = len(cim)
