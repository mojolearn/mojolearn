# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column of the scorecard operations (lane scorecard-1, 2026-11-29): each stage of
x_prep/scorecard_device.mojo on the host, its independent units (features, elements, rows, columns, chunks) cut into
contiguous ranges across the host cores (`host_parallelize`, the calling thread's floating-point environment),
joined before the next stage. The units are the device's threads and run the same bodies (x_prep/scorecard.mojo),
so the words are the device's at every task count. No accelerator import, so the CPU-only host binding compiles it.
Every scratch word lives in a List of this call and is named again after its last stage (Mojo frees a local at its
last named use)."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_prep.host.padjust_host import sc_padjust_host, sc_multitest_host
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_POINTS, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, SC_OP_IV_SELECT, SC_OP_PADJUST,
    SC_OP_MULTITEST, SC_OP_MLOGIT, sc_ops_check_spans,
)
from core.step_words import StepInt32s
from x_prep.scorecard_mlogit import (
    ScInts, ScReals, sc_mlogit_call, sc_mlogit_factor_unit, sc_mlogit_leverage_unit, sc_mlogit_part_unit, sc_mlogit_row_unit,
    sc_mlogit_solve_unit, sc_mlogit_stride, sc_mlogit_units,
)
from x_prep.scorecard import (
    ScF, ScI, ScU, SCQ_WORDS, SC_METRIC_SCORE, SC_COV_NONROBUST, sc_wi_stride, sc_wf_stride, sc_bin_fit_unit,
    sc_apply_unit, sc_score_unit, sc_points_scale_unit, sc_points_unit, sc_psi_unit, sc_ks_unit, sc_logit_entries,
    sc_logit_chunks, sc_logit_row_unit, sc_logit_part_unit, sc_logit_fold_unit, sc_logit_solve_unit, SC_LOGIT_ROW,
    SC_COV_HC2, sc_logit_factor_unit, sc_logit_leverage_unit,
    SC_KS_OI, SC_KS_EXACT, SC_KS_TILE, sc_ks_exact_live, sc_ks_exact_tiles, sc_ks_exact_init_unit, sc_ks_exact_tile_unit, sc_ks_exact_end_unit,
    SCF_IV, sc_of_stride, sc_iv_count_unit, _sc_iv_kept,
)
from x_prep.ks_record import sc_ks_tail_asked
from x_prep.host.seam_ks_tail import seam_ks_tail_host
from x_prep.host.seam_score_tail import seam_gamma_tail_host
from core.host_sort64 import host_sort_ids64


@always_inline
def _f(address: Int) -> ScF:
    return ScF(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> ScI:
    return ScI(unsafe_from_address=address)


def sc_bin_fit_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                    f: MutPointer[Float64, MutUntrackedOrigin]):
    """SC_OP_BIN_FIT: one unit per feature over the host cores."""
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var mm = p[unsafe_offset=4]
    var bmax = p[unsafe_offset=9]
    var has_cat = p[unsafe_offset=14]
    var q_words = List[Int32](length=SCQ_WORDS, fill=Int32(0))
    for w in range(SCQ_WORDS):  # small-loop(plan words: fixed count)
        q_words[w] = Int32(p[unsafe_offset=w])
    var qf_words: List[Float32] = [Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3])]  # the SCQF_WORDS
    var u_words = List[UInt64](length=max(d * n, 1), fill=UInt64(0))
    var wi_words = List[Int32](length=max(d * sc_wi_stride(n, bmax, mm, has_cat), 1), fill=Int32(0))
    var wf_words = List[Float32](length=max(d * sc_wf_stride(n, bmax, mm), 1), fill=Float32(0))
    var x = _f(a[unsafe_offset=0])
    var y = _i(a[unsafe_offset=1])
    var kinds = _i(a[unsafe_offset=2])
    var special = _f(a[unsafe_offset=3])
    var outi = _i(a[unsafe_offset=4])
    var outf = _f(a[unsafe_offset=5])
    var cv = _f(a[unsafe_offset=6])
    var cb = _i(a[unsafe_offset=7])
    var q = _i(Int(q_words.unsafe_ptr()))
    var qf = _f(Int(qf_words.unsafe_ptr()))
    var u = ScU(unsafe_from_address=Int(u_words.unsafe_ptr()))
    var wi = _i(Int(wi_words.unsafe_ptr()))
    var wf = _f(Int(wf_words.unsafe_ptr()))
    # a feature: its rows' sort and counts; then for each of up to four trends, group counts and pairs of prebins (a, b) the best
    # of the starts before a: nb mm^3 / 6 steps of about 24 operations a trend
    var tasks = host_predict_task_count_work(d, d * (64 * n + 16 * min(bmax, mm) * mm * mm * mm))
    var chunk = host_predict_chunk(d, tasks)

    def features(c: Int) {imm x, imm y, imm kinds, imm special, imm q, imm qf, imm u, imm wi, imm wf, imm outi,
                          imm outf, imm cv, imm cb, imm chunk, imm d}:
        var lo = c * chunk
        for j in range(lo, min(lo + chunk, d)):
            sc_bin_fit_unit(j, x, y, kinds, special, q, qf, u, wi, wf, outi, outf, cv, cb)

    host_parallelize(features, tasks)
    _ = q_words^
    _ = qf_words^
    _ = u_words^
    _ = wi_words^
    _ = wf_words^


def sc_bin_apply_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                      f: MutPointer[Float64, MutUntrackedOrigin]):
    """SC_OP_BIN_APPLY: one unit per element (or per row for the score) over the host cores."""
    var rows = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var s = p[unsafe_offset=2]
    var bmax = p[unsafe_offset=3]
    var cstride = p[unsafe_offset=4]
    var metric = p[unsafe_offset=5]
    var spec_const = p[unsafe_offset=6] != 0
    var miss_const = p[unsafe_offset=7] != 0
    var spec_val = Float32(f[unsafe_offset=0])
    var miss_val = Float32(f[unsafe_offset=1])
    var base_pts = Float32(f[unsafe_offset=2])
    var x = _f(a[unsafe_offset=0])
    var kinds = _i(a[unsafe_offset=1])
    var special = _f(a[unsafe_offset=2])
    var bi = _i(a[unsafe_offset=3])
    var bf = _f(a[unsafe_offset=4])
    var cv = _f(a[unsafe_offset=5])
    var cb = _i(a[unsafe_offset=6])
    var points = _f(a[unsafe_offset=7])
    var out_f = _f(a[unsafe_offset=8])
    var out_i = _i(a[unsafe_offset=9])
    var units = rows if metric == SC_METRIC_SCORE else rows * d
    var tasks = host_predict_task_count_work(units, 64 * rows * d)
    var chunk = host_predict_chunk(units, tasks)

    def elements(c: Int) {imm x, imm kinds, imm special, imm bi, imm bf, imm cv, imm cb, imm points, imm out_f,
                          imm out_i, imm chunk, imm units, imm d, imm s, imm bmax, imm cstride, imm metric,
                          imm spec_const, imm miss_const, imm spec_val, imm miss_val, imm base_pts}:
        var lo = c * chunk
        for t in range(lo, min(lo + chunk, units)):
            if metric == SC_METRIC_SCORE:
                sc_score_unit(t, x, d, bmax, cstride, s, kinds, special, bi, bf, cv, cb, points, base_pts, out_f)
            else:
                sc_apply_unit(t, x, d, metric, spec_const, spec_val, miss_const, miss_val, bmax, cstride, s, kinds,
                              special, bi, bf, cv, cb, out_f, out_i)

    host_parallelize(elements, tasks)


def sc_points_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                   f: MutPointer[Float64, MutUntrackedOrigin]):
    """SC_OP_POINTS: the scaling unit, then one unit per feature over the host cores."""
    var d = p[unsafe_offset=0]
    var bmax = p[unsafe_offset=1]
    var method = p[unsafe_offset=2]
    var ibased = p[unsafe_offset=3] != 0
    var reverse = p[unsafe_offset=4] != 0
    var rounding = p[unsafe_offset=5] != 0
    var intercept = Float32(f[unsafe_offset=0])
    var bi = _i(a[unsafe_offset=1])
    var bf = _f(a[unsafe_offset=2])
    var coef = _f(a[unsafe_offset=3])
    var points = _f(a[unsafe_offset=4])
    var scale = _f(a[unsafe_offset=5])
    sc_points_scale_unit(d, bmax, method, ibased, reverse, rounding, intercept, Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]),
                         Float32(f[unsafe_offset=3]), Float32(f[unsafe_offset=4]), Float32(f[unsafe_offset=5]), coef, bi, bf, scale)
    var tasks = host_predict_task_count_work(d, 64 * d * bmax)
    var chunk = host_predict_chunk(d, tasks)

    def features(c: Int) {imm bi, imm bf, imm coef, imm points, imm scale, imm chunk, imm d, imm bmax, imm ibased,
                          imm reverse, imm rounding, imm intercept, imm method}:
        var lo = c * chunk
        for j in range(lo, min(lo + chunk, d)):
            sc_points_unit(j, d, bmax, ibased, reverse, rounding, intercept, coef, bi, bf, scale, points, method)

    host_parallelize(features, tasks)


def sc_psi_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin], eps: Float32):
    """SC_OP_PSI: one unit per column over the host cores."""
    var ne = p[unsafe_offset=0]
    var na = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var nb = p[unsafe_offset=3]
    var method = p[unsafe_offset=4]
    var ngiven = p[unsafe_offset=5]
    var u_words = List[UInt64](length=max(d * ne, 1), fill=UInt64(0))
    var u = ScU(unsafe_from_address=Int(u_words.unsafe_ptr()))
    var e = _f(a[unsafe_offset=0])
    var act = _f(a[unsafe_offset=1])
    var given = _f(a[unsafe_offset=2])
    var outi = _i(a[unsafe_offset=3])
    var outf = _f(a[unsafe_offset=4])
    var tasks = host_predict_task_count_work(d, 64 * d * (ne + na))
    var chunk = host_predict_chunk(d, tasks)

    def columns(c: Int) {imm e, imm act, imm given, imm outi, imm outf, imm u, imm chunk, imm d, imm ne, imm na,
                         imm nb, imm method, imm ngiven, imm eps}:
        var lo = c * chunk
        for j in range(lo, min(lo + chunk, d)):
            sc_psi_unit(j, e, ne, act, na, d, nb, method, given, ngiven, eps, u, outi, outf)

    host_parallelize(columns, tasks)
    _ = u_words^


def sc_ks_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    """SC_OP_KS: the statistic one unit per column over the host cores; then the exact p-value's tiles, one
    anti-diagonal of tiles after another, each diagonal's (column, tile) units over the host cores (lane
    gbdt-gaps-1: the recurrence was one serial walk per column); then, for a call that can hold one, the asymptotic
    two-sided p-value's stage (x_prep/ks_tail.mojo)."""
    var n1 = p[unsafe_offset=0]
    var n2 = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var alternative = p[unsafe_offset=3]
    var method = p[unsafe_offset=4]
    var labelled = p[unsafe_offset=5] != 0
    var omit = p[unsafe_offset=6] != 0
    var lines = p[unsafe_offset=7] != 0
    var total = n1 + n2
    # per column, the exact p-value's edge row and column: n1 + n2 + 2 words (sc_ks_exact_words; labelled has the
    # split of its one column's rows into events and non-events only after its unit, the total is known here)
    var stride = total + 2
    var u_words = List[UInt64](length=max(d * total, 1), fill=UInt64(0))
    var w_words = List[Float32](length=max(d * stride, 1), fill=Float32(0))
    var u = ScU(unsafe_from_address=Int(u_words.unsafe_ptr()))
    var w = _f(Int(w_words.unsafe_ptr()))
    var s1 = _f(a[unsafe_offset=0])
    var s2 = _f(a[unsafe_offset=1])
    var ylab = _i(a[unsafe_offset=1])
    var outi = _i(a[unsafe_offset=2])
    var outf = _f(a[unsafe_offset=3])
    var tasks = host_predict_task_count_work(d, 64 * d * total)
    var chunk = host_predict_chunk(d, tasks)

    def columns(c: Int) {imm s1, imm s2, imm ylab, imm outi, imm outf, imm u, imm chunk, imm d, imm n1,
                         imm n2, imm alternative, imm method, imm labelled, imm omit, imm lines}:
        var lo = c * chunk
        for j in range(lo, min(lo + chunk, d)):
            sc_ks_unit(j, s1, s2, ylab, n1, n2, d, alternative, method, labelled, omit, lines, u, outi, outf)

    host_parallelize(columns, tasks)
    # the exact p-value: only when a column owes it (the lattice size is every column's: labelled has one column)
    var rows_t = 0
    var cols_t = 0
    var owed = False
    for j in range(d):  # small-loop(columns: the method words just written)
        var oi = outi.unsafe_offset(j * SC_KS_OI)
        if Int(oi[unsafe_offset=1]) == SC_KS_EXACT:
            owed = True
        if sc_ks_exact_live(oi):
            rows_t = max(rows_t, sc_ks_exact_tiles(Int(oi[unsafe_offset=2])))
            cols_t = max(cols_t, sc_ks_exact_tiles(Int(oi[unsafe_offset=3])))

    def edges(c: Int) {imm outi, imm w, imm chunk, imm d, imm stride, imm alternative}:
        var lo = c * chunk
        for j in range(lo, min(lo + chunk, d)):
            sc_ks_exact_init_unit(j, alternative, outi, w, stride)

    def ends(c: Int) {imm outi, imm outf, imm w, imm chunk, imm d, imm stride}:
        var lo = c * chunk
        for j in range(lo, min(lo + chunk, d)):
            sc_ks_exact_end_unit(j, outi, outf, w, stride)

    if owed:
        host_parallelize(edges, tasks, 8 * d * stride)
    if owed and rows_t > 0 and cols_t > 0:
        for diag in range(rows_t + cols_t - 1):  # driver-loop: over the lattice's tile anti-diagonals (each waits on the last)
            var a_lo = max(0, diag - (cols_t - 1))
            var a_hi = min(diag, rows_t - 1)
            var per = a_hi - a_lo + 1
            var units = d * per
            # a point of the lattice: the boundary's test, two divisions, two products and a sum
            var tile_tasks = host_predict_task_count_work(units, 24 * units * SC_KS_TILE * SC_KS_TILE)
            var tile_chunk = host_predict_chunk(units, tile_tasks)

            def tiles(c: Int) {imm outi, imm w, imm tile_chunk, imm units, imm per, imm a_lo, imm diag, imm stride,
                               imm alternative}:
                var lo = c * tile_chunk
                for q in range(lo, min(lo + tile_chunk, units)):
                    var a_ = a_lo + q % per
                    sc_ks_exact_tile_unit(q // per, a_, diag - a_, alternative, outi, w, stride)

            host_parallelize(tiles, tile_tasks)
    if owed:
        host_parallelize(ends, tasks, 16 * d)  # (one word a column)
    if d > 0 and sc_ks_tail_asked(n1, n2, alternative, method):
        seam_ks_tail_host(d, outf, outi)
    _ = u_words^
    _ = w_words^


def sc_logit_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                  f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    """SC_OP_LOGIT: the row stage, the chunk partials and the entry folds over the host cores, then the solve and the tails of
    its statistics (x_prep/score_tail.mojo)."""
    var n = p[unsafe_offset=0]
    var pf = p[unsafe_offset=1]
    var icpt = p[unsafe_offset=2]
    var cov_type = p[unsafe_offset=3]
    var robust = cov_type != SC_COV_NONROBUST
    var lam = Float32(f[unsafe_offset=0])
    var alpha = Float32(f[unsafe_offset=1])
    var k = pf + icpt
    var ne = sc_logit_entries(k)
    var nch = sc_logit_chunks(n)
    # HC2 and HC3 weigh the meat by the leverages, which need H's factor: their meat (the entries ne .. 2 ne - 1) is a second
    # pass, and the first sums what a nonrobust fit does
    var levered = cov_type >= SC_COV_HC2
    var once = robust and not levered
    var nent = ne + (ne if once else 0) + 2
    var x = _f(a[unsafe_offset=0])
    var y = _i(a[unsafe_offset=1])
    var beta = _f(a[unsafe_offset=2])
    var out_vec = _f(a[unsafe_offset=3])
    var out_cov = _f(a[unsafe_offset=4])
    var sc = _f(a[unsafe_offset=5])
    var status = _i(a[unsafe_offset=6])
    var row_words = List[Float32](length=max(SC_LOGIT_ROW * n, 1), fill=Float32(0))
    var part_words = List[Float32](length=max(nent * nch, 2 * ne * nch if levered else 1), fill=Float32(0))
    var ipart_words = List[Int32](length=max(nch, 2), fill=Int32(0))
    var h_words = List[Float32](length=max(k * k, 1), fill=Float32(0))
    var m_words = List[Float32](length=max(k * k, 1), fill=Float32(0))
    var work_words = List[Float32](length=max(3 * k * k, 1), fill=Float32(0))
    var wrow = _f(Int(row_words.unsafe_ptr()))
    var part = _f(Int(part_words.unsafe_ptr()))
    var ipart = _i(Int(ipart_words.unsafe_ptr()))
    var hmat = _f(Int(h_words.unsafe_ptr()))
    var mmat = _f(Int(m_words.unsafe_ptr()))
    var work = _f(Int(work_words.unsafe_ptr()))
    var t1 = host_predict_task_count_work(n, n * (2 * pf + 64))
    var c1 = host_predict_chunk(n, t1)

    def rows(c: Int) {imm x, imm y, imm beta, imm wrow, imm c1, imm n, imm pf, imm icpt}:
        var lo = c * c1
        for i in range(lo, min(lo + c1, n)):
            sc_logit_row_unit(i, x, y, beta, pf, icpt, wrow)

    host_parallelize(rows, t1)
    var units = nent * nch
    var t2 = host_predict_task_count_work(units, 4 * n * nent)
    var c2 = host_predict_chunk(units, t2)

    def parts(c: Int) {imm x, imm y, imm wrow, imm part, imm ipart, imm c2, imm units, imm pf, imm icpt, imm n,
                       imm once}:
        var lo = c * c2
        for t in range(lo, min(lo + c2, units)):
            sc_logit_part_unit(t, x, y, pf, icpt, n, once, wrow, part, ipart)

    host_parallelize(parts, t2)
    var t3 = host_predict_task_count_work(nent, 4 * nent * nch)
    var c3 = host_predict_chunk(nent, t3)

    def folds(c: Int) {imm part, imm ipart, imm hmat, imm mmat, imm sc, imm c3, imm nent, imm pf, imm icpt, imm n,
                       imm once}:
        var lo = c * c3
        for ent in range(lo, min(lo + c3, nent)):
            sc_logit_fold_unit(ent, pf, icpt, n, once, part, ipart, hmat, mmat, sc)

    host_parallelize(folds, t3)
    if levered:
        sc_logit_factor_unit(pf, icpt, lam, hmat, work, status)
        var t4 = host_predict_task_count_work(n, n * (k * k + 32))
        var c4 = host_predict_chunk(n, t4)

        def leverages(c: Int) {imm x, imm work, imm wrow, imm c4, imm n, imm pf, imm icpt, imm cov_type}:
            var lo = c * c4
            for i in range(lo, min(lo + c4, n)):
                sc_logit_leverage_unit(i, x, pf, icpt, cov_type, work, wrow)

        host_parallelize(leverages, t4)
        # one task a meat entry: its partials, then their fold
        var t5 = host_predict_task_count_work(ne, 4 * n * ne)
        var c5 = host_predict_chunk(ne, t5)

        def meat(c: Int) {imm x, imm y, imm wrow, imm part, imm ipart, imm hmat, imm mmat, imm sc, imm c5, imm ne, imm nch,
                          imm pf, imm icpt, imm n}:
            var lo = c * c5
            for ent in range(ne + lo, ne + min(lo + c5, ne)):
                for t in range(ent * nch, (ent + 1) * nch):
                    sc_logit_part_unit(t, x, y, pf, icpt, n, True, wrow, part, ipart)
                sc_logit_fold_unit(ent, pf, icpt, n, True, part, ipart, hmat, mmat, sc)

        host_parallelize(meat, t5)
    # (the chunks' counts are folded: the solve leaves the degrees of freedom of its two kinds of statistic in their words)
    sc_logit_solve_unit(pf, icpt, n, cov_type, lam, alpha, beta, hmat, mmat, work, out_vec, out_cov, sc, status, ipart)
    if status[unsafe_offset=0] == Int32(0):  # (a Hessian that is not positive definite leaves no statistic)
        seam_gamma_tail_host(k, out_vec.unsafe_offset(3 * k), ipart)
        if k > 1:
            seam_gamma_tail_host(1, sc.unsafe_offset(3), ipart.unsafe_offset(1))
    _ = row_words^
    _ = part_words^
    _ = ipart_words^
    _ = h_words^
    _ = m_words^
    _ = work_words^


@always_inline
def _held[dt: DType](words: List[Scalar[dt]]) -> Int:
    """The address of a call's own scratch; the list is named again after the last task that reads it."""
    return Int(words.unsafe_ptr())


def sc_mlogit_host(a: ScInts, p: ScInts, f: ScReals) raises:
    """SC_OP_MLOGIT (lane w1047): `sc_logit_host`'s four stages with x_prep/scorecard_mlogit.mojo's units: the records, the
    chunk partials and the entry folds over the host cores, then the solve and the tails of its statistics. HC2 and HC3 of two
    classes sum their meat in a second pass, as that function does."""
    var call = sc_mlogit_call(a, p, f)
    var n = call.n
    var pf = call.pf
    var icpt = call.icpt
    var rows_of = call.rows_of
    var cov_type = call.cov_type
    var levered = cov_type >= SC_COV_HC2
    var robust = cov_type != SC_COV_NONROBUST and not levered  # the meat in the first pass
    var m = rows_of * (pf + icpt)
    var ne = sc_logit_entries(m)
    var nch = sc_logit_chunks(n)
    var nent = sc_mlogit_units(m, n, robust)
    var x = _f(call.x)
    var y = _i(call.y)
    var beta = _f(call.beta)
    var weights = _f(call.weights)
    var sc = _f(call.scalars)
    var status = _i(call.status)
    var stride = sc_mlogit_stride(rows_of)
    var row_words = List[Float32](length=max(stride * n, 1), fill=Float32(0))
    var part_words = List[Float32](length=max(nent * nch, 2 * ne * nch if levered else 1), fill=Float32(0))
    var free_words = List[Int32](length=2, fill=Int32(0))
    var h_words = List[Float32](length=max(m * m, 1), fill=Float32(0))
    var m_words = List[Float32](length=max(m * m, 1), fill=Float32(0))
    var work_words = List[Float32](length=max(3 * m * m, 1), fill=Float32(0))
    var wrow = _f(_held(row_words))
    var part = _f(_held(part_words))
    var freedom = _i(_held(free_words))
    var hmat = _f(_held(h_words))
    var mmat = _f(_held(m_words))
    var t1 = host_predict_task_count_work(n, n * rows_of * (2 * pf + 64))
    var c1 = host_predict_chunk(n, t1)

    def rows(c: Int) {imm x, imm y, imm beta, imm weights, imm wrow, imm c1, imm n, imm pf, imm icpt, imm rows_of}:
        var lo = c * c1
        for i in range(lo, min(lo + c1, n)):
            sc_mlogit_row_unit(i, x, y, beta, weights, pf, icpt, rows_of, wrow)

    host_parallelize(rows, t1)
    var units = nent * nch
    var t2 = host_predict_task_count_work(units, 4 * n * nent)
    var c2 = host_predict_chunk(units, t2)

    def parts(c: Int) {imm x, imm wrow, imm part, imm c2, imm units, imm pf, imm icpt, imm n, imm rows_of, imm robust}:
        var lo = c * c2
        for t in range(lo, min(lo + c2, units)):
            sc_mlogit_part_unit(t, x, pf, icpt, n, rows_of, robust, wrow, part)

    host_parallelize(parts, t2)
    var t3 = host_predict_task_count_work(nent, 4 * nent * nch)
    var c3 = host_predict_chunk(nent, t3)

    def folds(c: Int) {imm part, imm freedom, imm hmat, imm mmat, imm sc, imm c3, imm nent, imm m, imm n, imm robust}:
        var lo = c * c3
        for ent in range(lo, min(lo + c3, nent)):
            sc_logit_fold_unit(ent, m, 0, n, robust, part, freedom, hmat, mmat, sc)

    host_parallelize(folds, t3)
    var work = _f(_held(work_words))
    if levered:
        sc_mlogit_factor_unit(pf, icpt, rows_of, call.lam_same, call.lam_cross, hmat, work, status)
        var t4 = host_predict_task_count_work(n, n * (m * m + 32))
        var c4 = host_predict_chunk(n, t4)

        def leverages(c: Int) {imm x, imm work, imm wrow, imm c4, imm n, imm pf, imm icpt, imm cov_type}:
            var lo = c * c4
            for i in range(lo, min(lo + c4, n)):
                sc_mlogit_leverage_unit(i, x, pf, icpt, cov_type, work, wrow)

        host_parallelize(leverages, t4)
        # one task a meat entry: its partials, then their fold
        var t5 = host_predict_task_count_work(ne, 4 * n * ne)
        var c5 = host_predict_chunk(ne, t5)

        def meat(c: Int) {imm x, imm wrow, imm part, imm freedom, imm hmat, imm mmat, imm sc, imm c5, imm ne, imm nch, imm pf,
                          imm icpt, imm m, imm n, imm rows_of}:
            var lo = c * c5
            for ent in range(ne + lo, ne + min(lo + c5, ne)):
                for t in range(ent * nch, (ent + 1) * nch):
                    sc_mlogit_part_unit(t, x, pf, icpt, n, rows_of, True, wrow, part)
                sc_logit_fold_unit(ent, m, 0, n, True, part, freedom, hmat, mmat, sc)

        host_parallelize(meat, t5)
    sc_mlogit_solve_unit(pf, icpt, n, rows_of, cov_type, call.lam_same, call.lam_cross, call.alpha, call.llnull, beta, hmat,
                         mmat, work, _f(call.vec), _f(call.cov), sc, status, freedom)
    if StepInt32s(status).load(0) == Int32(0):  # (a Hessian that is not positive definite leaves no statistic)
        seam_gamma_tail_host(m, _f(call.vec + 4 * 3 * m), freedom)
        if pf + icpt > 1:
            seam_gamma_tail_host(1, _f(call.scalars + 4 * 3), _i(_held(free_words) + 4))
    _ = row_words^
    _ = part_words^
    _ = free_words^
    _ = h_words^
    _ = m_words^
    _ = work_words^


def sc_iv_select_host(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]):
    """SC_OP_IV_SELECT on the host: the count unit, then the kept features (the device's `_sc_iv_kept` test) ordered
    by the parallel stable sort of their negated IV totals (core/host_sort64.mojo: (key, index) ascending, so the
    highest IV first and a tie by the lower feature index). That is the place `sc_iv_rank_unit` gives each kept
    feature on the device (`vi > vj`, or equal and `i < j`; the float32 totals widen to float64 exactly and the kept
    test drops NaN), so `order` holds the same integers.

    Lane care-review-classical (2026-12-02): lane gpu-owed ran the device's rank unit per feature on the host too,
    d kept tests and compares per feature, O(d^2) over the host cores, where the host had one O(d log d) parallel sort
    (perf-audit-12 had removed the O(d^2) insertion sort). The device keeps the rank units (one thread per feature)."""
    var d = p[unsafe_offset=0]
    var bmax = p[unsafe_offset=1]
    var has_hi = p[unsafe_offset=2] != 0
    var lo = UInt64(p[unsafe_offset=3])
    var hi = UInt64(p[unsafe_offset=4])
    var bf = _f(a[unsafe_offset=0])
    var order = _i(a[unsafe_offset=1])
    sc_iv_count_unit(d, bmax, bf, lo, hi, has_hi, _i(a[unsafe_offset=2]))
    var keep = List[Int](capacity=max(d, 1))
    for j in range(d):  # small-loop(features: the binning's IV totals, model-sized; one kept test each)
        if _sc_iv_kept(j, bmax, bf, lo, hi, has_hi):
            keep.append(j)
    var kept = len(keep)
    if kept < 1:
        return
    var neg = List[Float64](length=kept, fill=0.0)
    var stride = sc_of_stride(bmax)
    for k in range(kept):  # small-loop(features: the kept IV totals, gathered once)
        neg[k] = -Float64(bf[unsafe_offset=keep[k] * stride + SCF_IV])
    var ids = host_sort_ids64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(neg.unsafe_ptr())), kept)
    for k in range(kept):  # small-loop(features: the kept features in selection order)
        order[unsafe_offset=k] = Int32(keep[ids[k]])
    _ = len(neg)


# ---------------------------------------------------------------- the table entry


def scorecard_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        sc_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        if operation == SC_OP_BIN_FIT:
            sc_bin_fit_host(a, p, f)
        elif operation == SC_OP_BIN_APPLY:
            sc_bin_apply_host(a, p, f)
        elif operation == SC_OP_POINTS:
            sc_points_host(a, p, f)
        elif operation == SC_OP_PSI:
            sc_psi_host(a, p, Float32(f[unsafe_offset=0]))
        elif operation == SC_OP_KS:
            sc_ks_host(a, p)
        elif operation == SC_OP_IV_SELECT:
            sc_iv_select_host(a, p)
        elif operation == SC_OP_PADJUST:
            sc_padjust_host(a, p)
        elif operation == SC_OP_MULTITEST:
            sc_multitest_host(a, p)
        elif operation == SC_OP_MLOGIT:
            sc_mlogit_host(a, p, f)
        else:
            sc_logit_host(a, p, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct ScorecardOpsHostAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(scorecard_ops_host_v1)


comptime _OPS_SLOT = "MojolearnScorecardOpsHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnScorecardOpsHostFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime SCORECARD_OPS_HOST_API = SharedSlot[ScorecardOpsHostAPI, _OPS_SLOT]
