# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE MULTI-TASK PATH PROBLEM ON A TEAM (lane w550-a4): MultiTaskElasticNet / MultiTaskLasso's fit (a path of one
alpha on the all-rows split), and MultiTaskElasticNetCV / MultiTaskLassoCV's per-fold paths (warm-started along the
alpha grid, scikit-learn's _path_residuals) and their refit, as ElasticNetCV runs them (x_linear/cd.mojo
`enetcv_fit`). The device runs one problem per block (x_linear/linext_device.mojo), the host one problem per worker
with a team of one (x_linear/linext_host.mojo): the same statements, so the same words.

A PROBLEM DESCRIPTOR (MT_DESC int32 words): [0] split s, [1] l1_ratio index r, [2] the word offset of its first alpha
in the workspace, [3] its alpha count, [4] its slot (where its W, Qw, gap and intercepts live), [5] flags: bit 0 (1)
when it scores its split's test rows after each alpha (a fold), bit 1 (MT_FLAG_WARM, lane w659) when its slot's W
already holds the starting coefficients (MultiTaskElasticNet / MultiTaskLasso warm_start=True: the driver put them
there), else W starts from zero, bit 2 (MT_FLAG_RANDOM, lane w689) when the sweeps draw their coordinates
(selection='random'), bit 3 (MT_FLAG_PATH, lane w1107) when every alpha's coefficients are kept (enet_path and
lasso_path of several targets), [6] the draws' seed word (unread without bit 2).

WORKSPACE OFFSETS (`MtLayout`, float32 words of `ws`): sb the split blocks (x_linear/linext_cells.mojo), ro the
l1_ratios (R), po the problem slots (MT_SLOT_WORDS(d, T) each: W d*T | Qw d*T | old 2T | gap 1 | intercepts T | n_iter
1), mo mse_path (R x A x F, scikit-learn's (n_l1_ratio, n_alphas, n_folds) order)."""
from x_decomp.ops import FP, IP, fa, fs, fm, fd, fmad, ld, st, ldi, i2f
from x_linear.team import Team
from x_linear.linext_cells import (
    lx_split_words, lx_sb_g, lx_sb_xty, lx_sb_cnt, lx_yn2_total, lx_intercept_cell, lx_test_row_sse, lx_test,
)
from solver.impl.cd_gram_rows import gram_cd_team

comptime MT_DESC = 7
#: descriptor word 5's warm bit (lane w659): the slot's W is the start, not zeroed (`mt_problem`)
comptime MT_FLAG_WARM = 2
#: descriptor word 5's selection bit (lane w689, scikit-learn's selection='random'): the problem's sweeps draw their
#: block coordinates (solver/impl/cd_gram_rows.mojo's RANDOM instantiation) from the seed in descriptor word 6 (the
#: seed's low 32 bits as an Int32, solver/impl/cd_selection.mojo `cd_seed_word`), alpha a of the path with call a
comptime MT_FLAG_RANDOM = 4
#: descriptor word 5's path bit (lane w1107, scikit-learn's enet_path of several targets): after each alpha its W, its
#: duality gap and its sweep count are copied into the record at `mo` (`mt_record_words` a point). Never with bit 0,
#: whose mse_path lives there
comptime MT_FLAG_PATH = 8


@always_inline
def mt_record_words(d: Int, tn: Int) -> Int:
    """One alpha's record of a kept path: W d*T | gap 1 | n_iter 1."""
    return d * tn + 2


@always_inline
def mt_slot_words(d: Int, tn: Int) -> Int:
    """W d*T | Qw d*T | old 2T | gap 1 | intercepts T | n_iter 1."""
    return 2 * d * tn + 3 * tn + 2


@fieldwise_init
struct MtLayout(ImplicitlyCopyable, Movable):
    var n: Int
    var d: Int
    var tn: Int
    var sb: Int
    var ro: Int
    var po: Int
    var mo: Int
    var a_n: Int
    var f_n: Int
    var max_iter: Int
    var tol: Float32
    var center: Bool


@always_inline
def mt_slot(lay: MtLayout, slot: Int) -> Int:
    return lay.po + slot * mt_slot_words(lay.d, lay.tn)


def mt_problem(t: Team, x: FP, y: FP, sw: FP, has_w: Bool, roles: FP, ws: FP, desc: IP, lay: MtLayout, prob: Int):
    """Problem `prob`'s path: W from zero (or, with MT_FLAG_WARM, from the words the driver put in its slot: the sweep
    recomputes Qw = G W from them at entry, `gram_cd_team`), then for each of its alphas the multi-task sweep from the previous alpha's
    W (l1 = alpha l1_ratio n_s, l2 = alpha (1 - l1_ratio) n_s, n_s the split's training rows, as scikit-learn's path
    on that fold's rows); a fold scores its test rows after each alpha (intercept ym - xm W of its own training rows),
    mse = sum_i sum_t residual^2 / (n_test T) (the lead's fold over rows ascending). At the end the intercepts and the
    last alpha's sweep count are left in the slot."""
    var d = lay.d
    var tn = lay.tn
    var n = lay.n
    var s = ldi(desc, prob * MT_DESC)
    var r = ldi(desc, prob * MT_DESC + 1)
    var aoff = ldi(desc, prob * MT_DESC + 2)
    var acount = ldi(desc, prob * MT_DESC + 3)
    var slot = ldi(desc, prob * MT_DESC + 4)
    var flags = ldi(desc, prob * MT_DESC + 5)
    var scores = (flags & 1) != 0
    var warm = (flags & MT_FLAG_WARM) != 0  # lane w659: read once per problem
    var random = (flags & MT_FLAG_RANDOM) != 0  # lane w689: read once per problem, with its seed word
    var seed = ldi(desc, prob * MT_DESC + 6) & 0xFFFFFFFF
    var keeps = (flags & MT_FLAG_PATH) != 0  # lane w1107: read once per problem
    var base = lay.sb + s * lx_split_words(d, tn)
    var gg = base + lx_sb_g(d, tn)
    var q = base + lx_sb_xty(d, tn)
    var nrows = ld(ws, base + lx_sb_cnt(d, tn))
    var yn2 = lx_yn2_total(ws, lay.sb, s, d, tn)
    var w = mt_slot(lay, slot)
    var qw = w + d * tn
    var old = qw + d * tn
    var gap = old + 2 * tn
    var bb = gap + 1
    var niter = bb + tn
    if not warm:
        for c in range(t.tid, d * tn, t.nt):
            st(ws, w + c, Float32(0))
    t.sync()
    var l1r = ld(ws, lay.ro + r)
    var it = 0
    for a in range(acount):  # driver-loop: over the path's alphas (model structure), warm-started
        var alpha = ld(ws, aoff + a)
        var l1 = fm(fm(alpha, l1r), nrows)
        var l2 = fm(fm(alpha, fs(Float32(1), l1r)), nrows)
        if random:
            # lane w689 (selection='random'): the drawing instantiation, alpha a's own order (call a); one Bool per
            # alpha, outside the sweeps
            it = gram_cd_team[0, True](t, ws, gg, q, qw, w, old, d, tn, yn2, l1, l2, lay.max_iter, lay.tol, False, gap,
                                       seed, a)
        else:
            it = gram_cd_team[0](t, ws, gg, q, qw, w, old, d, tn, yn2, l1, l2, lay.max_iter, lay.tol, False, gap)
        t.sync()
        for tt in range(t.tid, tn, t.nt):
            st(ws, bb + tt, lx_intercept_cell(ws, lay.sb, s, d, tn, ws, w, True, tt) if lay.center else Float32(0))
        t.sync()
        if scores:
            var rowbuf = t.row(0)
            for i in range(t.tid, n, t.nt):
                st(rowbuf, i, lx_test_row_sse(x, y, roles, n, d, tn, s, ws, w, ws, bb, i))
            t.sync()
            if t.lead():
                # with weights, scikit-learn's np.average(residues ** 2, weights=sw_test, axis=0) then the mean over
                # targets: sum_i w_i sum_t r^2 / (T sum_i w_i); without, the plain mean over rows and targets
                var sse = Float32(0)
                var den = Float32(0)
                for i in range(n):
                    if lx_test(roles, s, n, i):
                        if has_w:
                            sse = fmad(ld(sw, i), ld(rowbuf, i), sse)
                            den = fa(den, ld(sw, i))
                        else:
                            sse = fa(sse, ld(rowbuf, i))
                            den = fa(den, Float32(1))
                var mse = fd(sse, fm(den, i2f(tn))) if den > 0 else Float32(0)
                st(ws, lay.mo + (r * lay.a_n + a) * lay.f_n + s, mse)
            t.sync()
        if keeps:
            # lane w1107: this alpha's record, a copy of words outside the sweeps (one Bool per alpha for the others)
            var rec = lay.mo + a * mt_record_words(d, tn)
            for c in range(t.tid, d * tn, t.nt):
                st(ws, rec + c, ld(ws, w + c))
            if t.lead():
                st(ws, rec + d * tn, ld(ws, gap))
                st(ws, rec + d * tn + 1, i2f(it))
            t.sync()
    if t.lead():
        st(ws, niter, i2f(it))
    t.sync()
