# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RidgeCV's k-fold scores on the host column (x_linear/ridgecv.mojo is the module note and holds every body the device
runs too). Lane w1086e2 moved the fit here from that file, which GPU-reachable modules import, so that its passes run
across the host's cores as the device's run across its threads; until then every one of them was one serial chain on the
calling thread. A unit of a pass (a fold's column mean, a fold's row of Gram cells, one alpha's solve, one alpha's
prediction of one row, one leaf of the R^2) writes its own words and reads only what the pass before it wrote, so the
split moves no bit: the words are the serial loop's.

Serial by nature: the folds (each adds its score to every alpha's sum, folds ascending) and a leaf table's tree fold, a
few additions."""
from core.classical_identical_controls.linear_controls import C13_FOLD_STATS
from core.d64_words import D64, D64_ZERO, dadd, ddiv, dfrom_int
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from x_decomp.ops import FP, IP, ld, ldi, st
from x_linear.classical_fold_stats import fold_stat_words, kfold_combine_unit, kfold_gram_cell, kfold_mean_cell
from x_linear.ops_host import par_rows
from x_linear.ridge import ridge_ff_unit, ridge_ff_units
from x_linear.ridgecv import (
    kf_cross, kf_end, kf_ff_solve, kf_leaves_fold, kf_mean, kf_mean_leaf, kf_pred, kf_score_word, kf_solve, kf_sq_leaf,
    kf_start,
)
from x_metrics.tail import st64
from x_metrics.wsum import WSUM_BLOCK, wsum_blocks


def ridge_kfold_fit(x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP):
    """ip: [k, fit_intercept, n_alphas]; fp: alphas. res: the mean score of
    each alpha, a float64 word (two result words). fw: means d + 1 | G d*d | X'y d | w na*d | intercepts na | the held-out
    predictions, n // k + 1 an alpha."""
    var k = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var na = ldi(ip, 2)
    var xm = fw
    var ymp = xm.unsafe_offset(d)
    var g = ymp.unsafe_offset(1)
    var xty = g.unsafe_offset(d * d)
    var w = xty.unsafe_offset(d)
    var bb = w.unsafe_offset(na * d)
    var p = bb.unsafe_offset(na)
    var stride = n // k + 1
    var sums = List[D64](length=na, fill=D64_ZERO)
    # one list: the held-out leaves, the mean's then each alpha's | whether an alpha's float32 factor was refused (1) | a
    # d x d factor for each solving task
    var leaves = wsum_blocks(stride)
    var solve_work = na * (d * d * d // 3 + 4 * d * d)
    var solvers = host_predict_task_count_work(na, solve_work)
    var solve_chunk = host_predict_chunk(na, solvers)
    var words = List[Float32](length=4 * leaves * (1 + na) + na + solvers * d * d, fill=Float32(0))
    var means_at = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var slots_at = means_at.unsafe_offset(4 * leaves)
    var refused = slots_at.unsafe_offset(4 * leaves * na)
    var factors = refused.unsafe_offset(na)
    # C13: one immutable compensated cache for the disjoint contiguous folds.
    # Default ON in IDENTICAL since lane/ridgecv-c13 (2026-10-07): full Taxi
    # 0.09x and full Istella 0.80-0.86x of the incumbent on NVIDIA and AMD with
    # equal r2/rmse and equal NVIDIA/AMD output hashes. The _OFF switch was
    # deleted 2026-10-08 (grid ge123e6f9: off 1.19x/1.11x istella, 19.5x/18.0x
    # taxi slower NV/AMD, quality same; main bc10b8b56): the per-fold passes
    # below are the FAST route only (linear_controls.mojo).
    var fold_words = List[Float32](length=k * fold_stat_words(d) if C13_FOLD_STATS else 1, fill=Float32(0))
    var fold_cache = FP(unsafe_from_address=Int(fold_words.unsafe_ptr()))
    comptime if C13_FOLD_STATS:

        def fold_means(u: Int) {imm x, imm y, imm n, imm d, imm k, imm fi, imm fold_cache}:
            var f = u // (d + 1)
            kfold_mean_cell(x, y, n, d, k, f, u - f * (d + 1), fi, fold_cache)

        # an item a (fold, row of the Gram matrix): the rows shorten towards the diagonal, and the pool's counter
        # hands the next one to the next free core
        def fold_cells(u: Int) {imm x, imm y, imm n, imm d, imm k, imm fold_cache}:
            var f = u // (d + 1)
            var i = u - f * (d + 1)
            for j in range(i, d + 1):
                kfold_gram_cell(x, y, n, d, k, f, i, j, fold_cache)

        host_parallelize(fold_means, k * (d + 1), 4 * n * (d + 1))
        host_parallelize(fold_cells, k * (d + 1), 4 * n * (d + 1) * (d + 2))
    for f in range(k):  # driver-loop: over the folds
        var s = kf_start(n, k, f)
        var e = kf_end(n, k, f)

        def means(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm s, imm e, imm fi, imm xm, imm ymp}:
            for j in range(lo, hi):
                if j < d:
                    st(xm, j, kf_mean(x, d, j, n, s, e) if fi else Float32(0))
                else:
                    st(ymp, 0, kf_mean(y, 1, 0, n, s, e) if fi else Float32(0))

        def cells(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm s, imm e, imm xm, imm ymp, imm g, imm xty}:
            for j in range(lo, hi):
                var mj = ld(xm, j)
                for c in range(j, d):
                    var v = kf_cross(x, d, j, mj, x, d, c, ld(xm, c), n, s, e)
                    st(g, j * d + c, v)
                    st(g, c * d + j, v)
                st(xty, j, kf_cross(x, d, j, mj, y, 1, 0, ld(ymp, 0), n, s, e))

        def combined(lo: Int, hi: Int) {imm fold_cache, imm d, imm k, imm f, imm xm, imm g, imm xty}:
            for u in range(lo, hi):
                kfold_combine_unit(u, fold_cache, d, k, f, xm, g, xty)

        comptime if C13_FOLD_STATS:
            var units = d + 1 + d * d + d
            par_rows(combined, units, work=8 * k * units)
        else:
            par_rows(means, d + 1, 1, work=4 * n * (d + 1))
            par_rows(cells, d, 1, work=4 * n * d * (d + 1))

        def solved(task: Int) {imm g, imm xty, imm xm, imm ymp, imm d, imm fp, imm fi, imm factors, imm w, imm bb,
                               imm refused, imm solve_chunk, imm na}:
            for a in range(task * solve_chunk, min((task + 1) * solve_chunk, na)):
                var r = kf_solve(g, xty, xm, ld(ymp, 0), d, ld(fp, a), fi, factors.unsafe_offset(task * d * d),
                                 w.unsafe_offset(a * d))
                st(bb, a, r[0])
                st(refused, a, Float32(0) if r[1] else Float32(1))

        host_parallelize(solved, solvers, solve_work)
        var again = List[Int]()
        for a in range(na):  # small-loop(na: the alphas): one flag each
            if ld(refused, a) != 0:
                again.append(a)
        if len(again) > 0:
            # lane/neural-pass93: these alphas in float-float over the fold's training rows
            _kf_ff_alphas(x, y, n, d, fi, s, e, fp, again, w, bb)
        var held = e - s
        var nb = wsum_blocks(held)

        def mean_leaves(lo: Int, hi: Int) {imm y, imm s, imm e, imm means_at}:
            for b in range(lo, hi):
                kf_mean_leaf(b, y, s, e, means_at)

        # a unit is one alpha's prediction of one held-out row, the alphas one after another
        def predicted(lo: Int, hi: Int) {imm x, imm d, imm s, imm held, imm stride, imm w, imm bb, imm p}:
            var u = lo
            while u < hi:
                var a = u // held
                var first = u - a * held
                var last = min(held, first + hi - u)
                var row_of = p.unsafe_offset(a * stride)
                var beta = w.unsafe_offset(a * d)
                var b = ld(bb, a)
                for i in range(first, last):
                    st(row_of, i, kf_pred(x, s + i, d, beta, b))
                u += last - first

        def square_leaves(lo: Int, hi: Int) {imm y, imm p, imm s, imm e, imm stride, imm nb, imm means_at, imm slots_at}:
            for u in range(lo, hi):
                var a = u // nb
                kf_sq_leaf(u - a * nb, y, p.unsafe_offset(a * stride), s, e, means_at, slots_at.unsafe_offset(4 * nb * a))

        par_rows(mean_leaves, nb, 1, work=8 * held)
        kf_leaves_fold(means_at, nb)
        par_rows(predicted, na * held, work=2 * na * held * (d + 1))
        par_rows(square_leaves, na * nb, 1, work=8 * na * nb * WSUM_BLOCK)
        for a in range(na):  # small-loop(na: the alphas): each its leaves' fold
            var own = slots_at.unsafe_offset(4 * nb * a)
            kf_leaves_fold(own, nb)
            sums[a] = dadd(sums[a], kf_score_word(own))
    for a in range(na):
        st64(res, 2 * a, ddiv(sums[a], dfrom_int(k)))
    _ = len(words)  # read and written through its address above
    _ = fold_words^


def _kf_ff_alphas(x: FP, y: FP, n: Int, d: Int, fi: Bool, s: Int, e: Int, fp: FP, alphas: List[Int], w: FP, bb: FP):
    """The alphas (their indices) whose float32 factor was refused, solved in float-float over the rows outside [s, e):
    ridge_ff_unit's statistics once, the same words as the device's float-float statistics, then a solve an alpha."""
    var ffw = d + 1 + d * d + d
    var count = len(alphas)
    var solve_work = 20 * count * (d * d * d // 3 + 4 * d * d)
    var tasks = host_predict_task_count_work(count, solve_work)
    var chunk = host_predict_chunk(count, tasks)
    var own = 2 * d + 2 * d * d + d + 1  # a task's words: b hi | lo, factor hi | lo, the answer d + 1
    var words = List[Float32](length=2 * ffw + tasks * own, fill=Float32(0))
    var sh = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var sl = sh.unsafe_offset(ffw)
    var scratch = sl.unsafe_offset(ffw)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 5ff76a71a1.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    var cell_count = ridge_ff_units(n, d, 1) - (d + 1)

    def means(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm fi, imm sh, imm sl, imm s, imm e}:
        for u in range(lo, hi):
            ridge_ff_unit(u, x, y, n, d, 1, fi, False, n, sh, sl, s, e)

    def cells(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm fi, imm sh, imm sl, imm s, imm e}:
        for u in range(lo, hi):
            ridge_ff_unit(d + 1 + u, x, y, n, d, 1, fi, False, n, sh, sl, s, e)

    def solved(task: Int) {imm alphas, imm chunk, imm count, imm d, imm fi, imm fp, imm sh, imm sl, imm scratch, imm own,
                           imm w, imm bb}:
        var bh = scratch.unsafe_offset(task * own)
        var bl = bh.unsafe_offset(d)
        var fh = bl.unsafe_offset(d)
        var fl = fh.unsafe_offset(d * d)
        var answer = fl.unsafe_offset(d * d)
        for q in range(task * chunk, min((task + 1) * chunk, count)):
            var a = alphas[q]
            st(bb, a, kf_ff_solve(d, fi, ld(fp, a), sh, sl, bh, bl, fh, fl, answer, w.unsafe_offset(a * d)))

    par_rows(means, d + 1, 1, work=16 * (d + 1) * n)
    par_rows(cells, cell_count, 1, work=16 * cell_count * n)
    host_parallelize(solved, tasks, solve_work)
    _ = len(words)  # read and written through its address above
