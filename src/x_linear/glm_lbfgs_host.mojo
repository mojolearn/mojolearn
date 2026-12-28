# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PoissonRegressor / GammaRegressor / TweedieRegressor with solver='lbfgs' on the host column (the CPU library,
through x_linear/glm_host.mojo `glm_fit`'s solver word; lane w749a, 2026-12-23).

The minimizer is x_linear/lbfgs.mojo `lbfgs`; the objective's statements are x_linear/glm_lbfgs.mojo's, the ones
a GPU column runs (x_linear/glm_lbfgs_grid.mojo): the same values in the same order, so the same bits.

PARALLEL: both passes over the data run on the host pool (`par_rows`): the rows' map (each row writes its own two
slots) and the block sums (each FOLD_BLOCK of rows writes its own partials, every accumulator from zero, rows
ascending). The partials are then folded blocks ascending on the calling thread: (d + 2) short folds of
n / FOLD_BLOCK words. The L-BFGS vector algebra is sequential over the history pairs by nature (the two-loop
recursion) and is d + 1 words wide.

The block sums take the row-wise form (`axpy_acc`: the d gradient accumulators of a block updated a row at a
time, each still its own fmad chain over the block's rows ascending), which is `glm_lb_part`'s chain for every
cell: the host form x_linear/huber_host.mojo and x_linear/glm_host.mojo use for the same reason (a row of X stays
in cache). No host module here is reachable from a GPU library: a device fit runs the grid.
"""
from x_linear.tops import FOLD_BLOCK, fold_blocks, fold_fa
from x_linear.ops_host import par_rows
from x_decomp.ops import FP, IP, axpy_acc, copy, fa, fill, i2f, ld, ldi, row_dots, st
from x_linear.lbfgs import lbfgs, lbfgs_work
from x_linear.team import Team, team_at
from x_linear.glm import glm_den, glm_start
from x_linear.glm_lbfgs import glm_lb_row_terms, glm_lb_finish_t


def glm_lbfgs_host_words(n: Int, d: Int) -> Int:
    """The float work words of `glm_lbfgs_fit`: the L-BFGS work (d + 1 parameters at most) | den 1 | loss terms n |
    d loss / d eta n | the block partials ((d + 2) a block: the gradient cells, the intercept's, the loss)."""
    return lbfgs_work(d + 1) + 1 + 2 * n + (d + 2) * max(fold_blocks(n), 1)


def glm_lb_objective(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, th: FP, toff: Int, g: FP, goff: Int,
                     sc: FP) -> Float32:
    """x_linear/lbfgs.mojo's objective contract: f at theta, the gradient into g[goff:]. sc: den 1 | loss terms n |
    d loss / d eta n | block partials (the layout of `glm_lbfgs_host_words`). Map, then fold."""
    var fi = ldi(ip, 1) != 0
    var link = ldi(ip, 2)
    var sw = ldi(ip, 3) != 0
    var power = ld(fp, 0)
    var alpha = ld(fp, 1)
    var cells = d + 1 if fi else d
    var b = ld(th, toff + d) if fi else Float32(0)
    var den = ld(sc, 0)
    var lt = sc.unsafe_offset(1)
    var gr = lt.unsafe_offset(n)
    var pp = gr.unsafe_offset(n)
    var nb = fold_blocks(n)
    var words = d + 2

    def rows_map(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm th, imm toff, imm b, imm power, imm link,
                                     imm sw, imm lt, imm gr}:
        row_dots(x, lo, hi, d, th, toff, lt)
        for i in range(lo, hi):
            glm_lb_row_terms(i, y, n, fa(ld(lt, i), b), power, link, sw, lt, gr)

    par_rows(rows_map, n, work=2 * n * (d + 64))

    def blocks_fold(lo: Int, hi: Int) {imm x, imm n, imm d, imm fi, imm lt, imm gr, imm pp, imm words}:
        for bk in range(lo, hi):
            var pb = pp.unsafe_offset(bk * words)
            var b0 = bk * FOLD_BLOCK
            var b1 = min(n, b0 + FOLD_BLOCK)
            fill(pb, 0, words, Float32(0))
            for i in range(b0, b1):
                var gi = ld(gr, i)
                axpy_acc(pb, 0, gi, x, i * d, d)
                if fi:
                    st(pb, d, fa(ld(pb, d), gi))
            st(pb, d + 1, fold_fa(lt, b0, 1, b1 - b0))

    par_rows(blocks_fold, nb, 1, work=2 * n * (d + 4))
    # each accumulator's partials folded blocks ascending (`fold_parts`' sequence over the device's layout)
    for q in range(cells):
        var acc = Float32(0)
        for bk in range(nb):
            acc = fa(acc, ld(pp, bk * words + q))
        st(g, goff + q, acc)
    var loss = Float32(0)
    for bk in range(nb):
        loss = fa(loss, ld(pp, bk * words + d + 1))
    return glm_lb_finish_t(team_at(0, 1, g, 0, 0, 0), g, goff, th, toff, d, cells, alpha, den, loss, g)


def glm_lbfgs_fit(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP):
    """ip: [max_iter, fit_intercept, link, sample_weight, warm, solver]; fp: [power, alpha, tol | the start's d + 1
    words] (x_linear/glm_host.mojo glm_fit's request). res: coef d | intercept 1 | n_iter 1 | converged 1: the
    parameters are minimized in place in res[0:m] (m = d + 1 with an intercept, else d). fw:
    `glm_lbfgs_host_words(n, d)` words. The start is glm_fit's: zero coefficients and the intercept at the link of
    the mean target, or the warm start's words. converged is 1 unless max_iter ended the fit."""
    var fi = ldi(ip, 1) != 0
    var link = ldi(ip, 2)
    var sw = ldi(ip, 3) != 0
    var warm = ldi(ip, 4) != 0
    var m = d + 1 if fi else d
    var sc = fw.unsafe_offset(lbfgs_work(d + 1))
    var den = i2f(n)
    if sw:
        den = Float32(0)
        if t.lead():
            den = glm_den(y, n, sw)
        den = t.bcast(den)
    if t.lead():
        fill(res, 0, d + 3, Float32(0))
        if warm:
            copy(res, 0, fp, 3, d + 1)  # the previous fit's coef | intercept (0 without an intercept)
        elif fi:
            st(res, d, glm_start(y, n, den, link, sw))
        st(sc, 0, den)
    t.sync()
    var it = lbfgs[glm_lb_objective](t, x, y, n, d, ip, fp, res, 0, m, ldi(ip, 0), ld(fp, 2), fw, 0, sc)
    if t.lead():
        if not fi:
            st(res, d, Float32(0))
        st(res, d + 1, i2f(it if it >= 0 else -it))
        st(res, d + 2, Float32(1) if it >= 0 else Float32(0))
