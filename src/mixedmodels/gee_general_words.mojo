# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE WITH WEIGHTS, A CONSTRAINT, A NESTED WORKING CORRELATION OR A STATED SCALE (lane w988, 2026-12-28): the one body
of every step over float64 words, run by mixedmodels/gee_general.mojo on the host cores and by
mixedmodels/gee_general_device.mojo as kernels. A plain fit runs mixedmodels/gee_words.mojo, untouched by this file.

WITH W the rows' weights (1 without), S = [x~, r~] the group's scaled rows and Pearson residuals (mixedmodels/gee.mojo
THE ALGEBRA) and T = R^-1 W S, as statsmodels weighs the derivative and the residual it hands to the working covariance:
    B_i = X~_i' R_i^-1 W_i X~_i,    u_i = X~_i' R_i^-1 W_i r~_i.
(statsmodels 0.15 genmod/generalized_estimating_equations.py `_update_mean_params`.) B is not symmetric when the weights
differ inside a group of an AR(1) or Nested structure, so it is solved by elimination; the sandwich then is
B^-1 M B^-T, the variance of the root of sum u_i(beta) = 0 whose derivative is -B (Liang and Zeger 1986). statsmodels
writes B^-1 M B^-1 there, which is the same for every symmetric B and no covariance for another.

THE CONSTRAINT L beta = R (statsmodels' `constraint=(L, R)`): Q's columns are an orthonormal basis of L's null space
(p x r, r = p - rows of L), beta = beta0 + Q g, and a step is Q (Q' B Q)^-1 Q' u with the score norm |Q' u|: the fit of
the transformed design statsmodels makes, without transforming the rows. Without one Q is the identity.

THE DEPENDENCE PARAMETERS. Exchangeable, with f_i the one weight of group i's rows (weights that differ inside a group
are refused: statsmodels' moments, genmod/cov_struct.py `Exchangeable.update`, are f_i times a sum over the group's
pairs and have no meaning for a pair of two weights), m_i its rows and N the rows:
phi = sum f_i ss_i / (sum f_i m_i (N - ddof) / N),
alpha = (sum f_i pairs_i / phi) / (sum f_i m_i (m_i - 1) / 2 (P - ddof) / P), P the pairs.
AR(1) and Nested do not weigh their moments (statsmodels warns the same). Nested (statsmodels' `Nested`, `dep_data` the N x K labels): the products r~_j r~_k of the pairs of a group,
regressed on the number of labels two rows share: the mean product of the pairs that share k labels is the sum of the
first k + 1 components; the components are clipped at 0, and the correlation of such a pair is their sum over
phi = sum r~^2 / (N - r). A count no pair has shares its step with the next count that has one (the least-squares
solution of least norm). A group's correlation without a Cholesky factor is projected on one that has
(mixedmodels/gee_project_words.mojo; twenty tries, then the identity, as statsmodels).

THE SCALE. phi_w = sum w r~^2 / (sum w (N - ddof) / N) for the Gaussian family or scale 'X2', 1 for the binomial and
Poisson families, or the number given; it multiplies the naive covariance.

THE UNITS (lane w1005a). The scaled rows S are made once a point, a thread a row. A group's sums (mixedmodels/gee_words.mojo
THE GROUP'S SUMS, and the residual sums GR_*) are then folded over its rows by mixedmodels/blocks_words.mojo's fold: a thread
an element of a block of rows, a thread an element of a group for its blocks. A leaf of groups is one thread, which closes
each group's sums; the leaves are folded by the fixed tree, and one thread makes a step. So no thread holds more than a block
of rows, however long a group is. A plain fit with long groups runs here too (mixedmodels/gee_general.mojo
`GeePlainRequest`). Nested's residual sums, its B and its u are made by mixedmodels/gee_nested_words.mojo's units instead, for
its factor costs m^3 / 3 a group of m rows; its parameters, the step and the covariances are this file's.

THE WORKSPACE'S BOUND. The groups are taken in batches whose sums (whose factors, for Nested) fit the column's budget together,
at most GG_LAUNCH_WORDS (1 GiB) on a device. The workspace of one nested group is known before anything is allocated, and
one above GG_LAUNCH_WORDS is refused in words (`gee_general.mojo` `GeeGeneral`). No word depends on the batches.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_NAN, dadd, dsub, dmul, ddiv, dsqrt, dneg, dlt, dgt, deq, dcanon, dfrom_int, disnan,
)
from mixedmodels.gee_words import (
    WP, SP, MMW_LEAF_GROUPS, MMW_COV_EXCHANGEABLE, MMW_COV_AR1, MMW_FAMILY_GAUSSIAN, MMW_ALPHA_HI, MMW_ALPHA_GAP,
    GEE_ST_SCORE, GEE_ST_CONVERGED, GEE_ST_SINGULAR, GEE_ST_ALPHA, gee_sums_width, gee_diagonal_w, gee_beside_w, gee_close_w,
    mmw_chol, mmw_lsolve, mmw_ltsolve,
)
from mixedmodels.blocks_words import RowBlock, mmw_block_fold_w
from mixedmodels.lmm_words import mmw_gj_inverse

#: the Nested working correlation (mixedmodels/gee.mojo's codes go on to 2)
comptime MMW_COV_NESTED = 3
#: how the scale is taken: the family's rule, the Pearson estimate, the number given
comptime GEE_SCALE_DEFAULT = 0
comptime GEE_SCALE_PEARSON = 1
comptime GEE_SCALE_GIVEN = 2

#: a residual partial: sum w r~^2, sum w, sum f ss, sum f m, sum f pairs, sum f m (m - 1) / 2, the pairs, the AR(1) lag-1
#: and lag-0 means, sum r~^2; then per count of shared labels the products' sum and the pairs
comptime GG_WSS = 0
comptime GG_WSUM = 1
comptime GG_FSS = 2
comptime GG_FROWS = 3
comptime GG_FPROD = 4
comptime GG_FPAIRS = 5
comptime GG_PAIRS = 6
comptime GG_LAG1 = 7
comptime GG_LAG0 = 8
comptime GG_SS = 9
comptime GG_HEAD = 10

#: the most words the workspaces of one device launch hold together (module note, THE WORKSPACE'S BOUND): 1 GiB
comptime GG_LAUNCH_WORDS = 1 << 27


@always_inline
def ggw_resid_width(levels: Int) -> Int:
    return GG_HEAD + 2 * (levels + 1)


@always_inline
def ggw_dep_width(levels: Int) -> Int:
    """Words of the Nested parameters: the correlation and the component of each count of shared labels."""
    return 2 * (levels + 1)


@always_inline
def ggw_step_work(p: Int) -> Int:
    """Words of a step's workspace: Q' B Q and its inverse, B Q, g and the final covariances' three p x p blocks."""
    return 6 * p * p + 2 * p


@always_inline
def ggw_shared(nest: WP, levels: Int, j: Int, k: Int) -> Int:
    """How many labels rows j and k share."""
    var c = 0
    for l in range(levels):  # small-loop(the label columns)
        if deq(nest[unsafe_offset=j * levels + l], nest[unsafe_offset=k * levels + l]):
            c += 1
    return c


# ---------------------------------------------------------------- the blocks of rows

#: a block's residual sums, and a group's: sum r~^2, sum r~, sum r~_(j-1) r~_j (j past the group's first row), sum w r~^2,
#: sum w
comptime GR_SS = 0
comptime GR_SR = 1
comptime GR_BESIDE = 2
comptime GR_WSS = 3
comptime GR_WSUM = 4
comptime GR_LEN = 5

#: the steps of a batch of groups (`ggw_block_unit`)
comptime GB_RESID = 0  # a block: its residual sums
comptime GB_RESID_LEAF = 1  # a leaf: its groups' residual sums closed, ascending
comptime GB_SUM = 2  # an element of a block's sums (mixedmodels/gee_words.mojo THE GROUP'S SUMS)
comptime GB_SUM_LEAF = 3  # a leaf: its groups' B, u and u u', ascending
comptime GB_FOLD = 4  # an element of a group's sums: its blocks
comptime GB_BIAS_LEAF = 5  # a leaf: its groups' terms of the bias-reduced covariance, ascending


@always_inline
def ggw_resid_unit(unit: Int, base: Int, count: Int, p: Int, starts: SP, cut: SP, w: WP, weighted: Bool, scaled: WP, ws: WP):
    """GB_RESID: the residual sums (GR_*) of one block at ws[unit GR_LEN]."""
    var b = RowBlock(Int(cut[unsafe_offset=base]) + unit, base, count, starts, cut)
    var c = p + 1
    var ss = D64_ZERO
    var sr = D64_ZERO
    var beside = D64_ZERO
    var wss = D64_ZERO
    var wsum = D64_ZERO
    for j in range(b.j0, b.j1):  # the block's rows, in order
        var r = scaled[unsafe_offset=j * c + p]
        var rr = dmul(r, r)
        ss = dadd(ss, rr)
        sr = dadd(sr, r)
        if j > b.r0:
            beside = dadd(beside, dmul(scaled[unsafe_offset=(j - 1) * c + p], r))
        if weighted:
            wss = dadd(wss, dmul(w[unsafe_offset=j], rr))
            wsum = dadd(wsum, w[unsafe_offset=j])
    var at = unit * GR_LEN
    ws[unsafe_offset=at + GR_SS] = ss
    ws[unsafe_offset=at + GR_SR] = sr
    ws[unsafe_offset=at + GR_BESIDE] = beside
    ws[unsafe_offset=at + GR_WSS] = wss if weighted else ss
    ws[unsafe_offset=at + GR_WSUM] = wsum if weighted else dfrom_int(b.j1 - b.j0)


@always_inline
def ggw_resid_group(m: Int, f: D64, ws: WP, at: Int, acc: WP, aat: Int):
    """A group of m rows of weight f from its residual sums at ws[at], added into acc[aat] (GG_*, but those of the shared
    labels)."""
    var ss = ws[unsafe_offset=at + GR_SS]
    var sr = ws[unsafe_offset=at + GR_SR]
    var adj = ws[unsafe_offset=at + GR_BESIDE]
    var wss = ws[unsafe_offset=at + GR_WSS]
    var wsum = ws[unsafe_offset=at + GR_WSUM]
    var pairs = dfrom_int((m * (m - 1)) // 2)
    acc[unsafe_offset=aat + GG_WSS] = dadd(acc[unsafe_offset=aat + GG_WSS], wss)
    acc[unsafe_offset=aat + GG_WSUM] = dadd(acc[unsafe_offset=aat + GG_WSUM], wsum)
    acc[unsafe_offset=aat + GG_FSS] = dadd(acc[unsafe_offset=aat + GG_FSS], dmul(f, ss))
    acc[unsafe_offset=aat + GG_FROWS] = dadd(acc[unsafe_offset=aat + GG_FROWS], dmul(f, dfrom_int(m)))
    acc[unsafe_offset=aat + GG_FPROD] = dadd(
        acc[unsafe_offset=aat + GG_FPROD], dmul(f, dmul(D64_HALF, dsub(dmul(sr, sr), ss))))
    acc[unsafe_offset=aat + GG_FPAIRS] = dadd(acc[unsafe_offset=aat + GG_FPAIRS], dmul(f, pairs))
    acc[unsafe_offset=aat + GG_PAIRS] = dadd(acc[unsafe_offset=aat + GG_PAIRS], pairs)
    acc[unsafe_offset=aat + GG_SS] = dadd(acc[unsafe_offset=aat + GG_SS], ss)
    if m > 1:
        acc[unsafe_offset=aat + GG_LAG1] = dadd(acc[unsafe_offset=aat + GG_LAG1], ddiv(adj, dfrom_int(m - 1)))
        acc[unsafe_offset=aat + GG_LAG0] = dadd(acc[unsafe_offset=aat + GG_LAG0], ddiv(ss, dfrom_int(m)))


@always_inline
def ggw_resid_leaf(unit: Int, base: Int, count: Int, levels: Int, starts: SP, cut: SP, w: WP, weighted: Bool, ws: WP,
                   parts: WP):
    """GB_RESID_LEAF: leaf base // MMW_LEAF_GROUPS + unit's residual sums (a batch begins at a leaf): zeroed, then its
    groups in ascending order."""
    var leaf = base // MMW_LEAF_GROUPS + unit
    var width = ggw_resid_width(levels)
    var to = leaf * width
    for k in range(width):  # small-loop(the partial's words)
        parts[unsafe_offset=to + k] = D64_ZERO
    var before = Int(cut[unsafe_offset=base])
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, base + count)):  # small-loop(the leaf's groups)
        var r0 = Int(starts[unsafe_offset=g])
        var f = w[unsafe_offset=r0] if weighted else D64_ONE  # read for Exchangeable only, whose groups have one weight
        ggw_resid_group(Int(starts[unsafe_offset=g + 1]) - r0, f, ws, (Int(cut[unsafe_offset=g]) - before) * GR_LEN, parts,
                        to)


@always_inline
def _weighed[WEIGHTED: Bool](w: WP, j: Int, v: D64) -> D64:
    """w_j v; v itself without weights."""
    comptime if WEIGHTED:
        return dmul(w[unsafe_offset=j], v)
    else:
        return v


@always_inline
def _row_before(b: RowBlock, j: Int) -> Bool:
    """Whether row j of an AR(1) group has a row before it, which for a block's first row is the block before's."""
    return j > b.r0


@always_inline
def _line_lead[WEIGHTED: Bool, AR1: Bool](b: RowBlock, interior: D64, w: WP, j: Int, sk: D64) -> D64:
    """d_j w_j s_jk, the factor that row j's terms of line k share."""
    comptime if AR1:
        return dmul(gee_diagonal_w(MMW_COV_AR1, interior, j, b.r0, b.r1), _weighed[WEIGHTED](w, j, sk))
    else:
        return _weighed[WEIGHTED](w, j, sk)


@always_inline
def _row_term[WEIGHTED: Bool, BESIDE: Bool](v: D64, lead: D64, alpha: D64, scaled: WP, c: Int, w: WP, j: Int, k: Int,
                                            l: Int) -> D64:
    """v with row j's term of element (k, l); BESIDE: and those of its row before (AR(1))."""
    var sl = scaled[unsafe_offset=j * c + l]
    var sum = dadd(v, dmul(lead, sl))
    comptime if BESIDE:
        sum = gee_beside_w(sum, alpha, scaled[unsafe_offset=(j - 1) * c + k], _weighed[WEIGHTED](w, j, sl),
                           scaled[unsafe_offset=j * c + k],
                           _weighed[WEIGHTED](w, j - 1, scaled[unsafe_offset=(j - 1) * c + l]))
    return sum


@always_inline
def _sum_element[WEIGHTED: Bool, AR1: Bool](b: RowBlock, alpha: D64, c: Int, k: Int, l: Int, w: WP, scaled: WP) -> D64:
    """Element (k, l) of a block's E, its rows in order."""
    var interior = dadd(D64_ONE, dmul(alpha, alpha))
    var v = D64_ZERO
    for j in range(b.j0, b.j1):  # the block's rows, in order
        var lead = _line_lead[WEIGHTED, AR1](b, interior, w, j, scaled[unsafe_offset=j * c + k])
        comptime if AR1:
            if _row_before(b, j):
                v = _row_term[WEIGHTED, True](v, lead, alpha, scaled, c, w, j, k, l)
                continue
        v = _row_term[WEIGHTED, False](v, lead, alpha, scaled, c, w, j, k, l)
    return v


@always_inline
def ggw_sum_unit(unit: Int, base: Int, count: Int, cov: Int, alpha: D64, p: Int, starts: SP, cut: SP, w: WP,
                 weighted: Bool, scaled: WP, ws: WP):
    """GB_SUM: element unit % width of block unit // width's sums, at ws[unit]. An element under the diagonal that
    `gee_close_w` does not read is not made. The weights and the structure are the call's: read once, not a row."""
    var width = gee_sums_width(p, cov, weighted)
    var c = p + 1
    var e = unit % width
    var k = e // c
    var l = e % c
    if k < p and l < k and not (weighted and cov == MMW_COV_AR1):
        return
    var b = RowBlock(Int(cut[unsafe_offset=base]) + unit // width, base, count, starts, cut)
    var v = D64_ZERO
    if k > p:  # a column's weighed sum
        for j in range(b.j0, b.j1):  # the block's rows, in order
            v = dadd(v, _weighed[True](w, j, scaled[unsafe_offset=j * c + l]))
    elif k == p:  # a column's sum
        for j in range(b.j0, b.j1):  # the block's rows, in order
            v = dadd(v, scaled[unsafe_offset=j * c + l])
    elif cov == MMW_COV_AR1:
        if weighted:
            v = _sum_element[True, True](b, alpha, c, k, l, w, scaled)
        else:
            v = _sum_element[False, True](b, alpha, c, k, l, w, scaled)
    elif weighted:
        v = _sum_element[True, False](b, alpha, c, k, l, w, scaled)
    else:
        v = _sum_element[False, False](b, alpha, c, k, l, w, scaled)
    ws[unsafe_offset=unit] = v


@always_inline
def _sum_block[WEIGHTED: Bool, AR1: Bool](b: RowBlock, columns: Bool, alpha: D64, p: Int, w: WP, scaled: WP, ws: WP, at: Int):
    """Every element of a block's sums, added into ws[at] in one pass over its rows (`columns`: the columns' sums too)."""
    var c = p + 1
    var interior = dadd(D64_ONE, dmul(alpha, alpha))
    for j in range(b.j0, b.j1):  # the block's rows, in order
        for k in range(p):  # small-loop(E's lines)
            var lead = _line_lead[WEIGHTED, AR1](b, interior, w, j, scaled[unsafe_offset=j * c + k])
            var line = at + k * c
            var from_l = 0 if WEIGHTED and AR1 else k
            comptime if AR1:
                if _row_before(b, j):
                    for l in range(from_l, c):  # small-loop
                        ws[unsafe_offset=line + l] = _row_term[WEIGHTED, True](
                            ws[unsafe_offset=line + l], lead, alpha, scaled, c, w, j, k, l)
                    continue
            for l in range(from_l, c):  # small-loop
                ws[unsafe_offset=line + l] = _row_term[WEIGHTED, False](
                    ws[unsafe_offset=line + l], lead, alpha, scaled, c, w, j, k, l)
        if columns:
            var line = at + p * c
            for l in range(c):  # small-loop
                ws[unsafe_offset=line + l] = dadd(ws[unsafe_offset=line + l], scaled[unsafe_offset=j * c + l])
            comptime if WEIGHTED:
                for l in range(c):  # small-loop
                    ws[unsafe_offset=line + c + l] = dadd(
                        ws[unsafe_offset=line + c + l], _weighed[True](w, j, scaled[unsafe_offset=j * c + l]))


@always_inline
def ggw_sum_block(unit: Int, base: Int, count: Int, cov: Int, alpha: D64, p: Int, starts: SP, cut: SP, w: WP,
                  weighted: Bool, scaled: WP, ws: WP):
    """All of `ggw_sum_unit`'s elements of block `unit`, each the same chain of the same terms: a host task's unit, whose one
    thread reads a row once and adds along it."""
    var width = gee_sums_width(p, cov, weighted)
    var b = RowBlock(Int(cut[unsafe_offset=base]) + unit, base, count, starts, cut)
    var at = unit * width
    for e in range(width):  # small-loop(the sums' words)
        ws[unsafe_offset=at + e] = D64_ZERO
    var columns = cov == MMW_COV_EXCHANGEABLE
    if cov == MMW_COV_AR1:
        if weighted:
            _sum_block[True, True](b, columns, alpha, p, w, scaled, ws, at)
        else:
            _sum_block[False, True](b, columns, alpha, p, w, scaled, ws, at)
    elif weighted:
        _sum_block[True, False](b, columns, alpha, p, w, scaled, ws, at)
    else:
        _sum_block[False, False](b, columns, alpha, p, w, scaled, ws, at)


@always_inline
def ggw_sum_leaf(unit: Int, base: Int, count: Int, cov: Int, alpha: D64, p: Int, starts: SP, cut: SP, weighted: Bool,
                 meat: Bool, ws: WP, parts: WP):
    """GB_SUM_LEAF: leaf base // MMW_LEAF_GROUPS + unit's B, u and, when `meat`, u u': zeroed, then its groups in ascending
    order."""
    var leaf = base // MMW_LEAF_GROUPS + unit
    var width = p * p + p + (p * p if meat else 0)
    var to = leaf * width
    for k in range(width):  # small-loop(the partial's words)
        parts[unsafe_offset=to + k] = D64_ZERO
    var before = Int(cut[unsafe_offset=base])
    var own = gee_sums_width(p, cov, weighted)
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, base + count)):  # small-loop(the leaf's groups)
        gee_close_w(cov, alpha, p, Int(starts[unsafe_offset=g + 1] - starts[unsafe_offset=g]), weighted, meat, ws,
                    (Int(cut[unsafe_offset=g]) - before) * own, parts, to)


@always_inline
def gee_bias_held(p: Int, r: Int, leaves: Int) -> Int:
    """The words `gee_bias_add_w` reads beside a group's own: the fit's B (p x p) and, under a constraint (r < p free
    directions), their basis Q (p x r) and p words of work a leaf."""
    return p * p + (p * r + leaves * p if r < p else 0)


@always_inline
def _bias_turn(total: WP, p: Int, r: Int, work: Int, group: WP, at: Int):
    """B - B_g at group[at] and u_g after it, in the free directions: Q' (B - B_g) Q, r x r and packed, and Q' u_g."""
    var q = p * p
    for i in range(p):  # small-loop(rows: C Q)
        for j in range(r):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(group[unsafe_offset=at + i * p + k], total[unsafe_offset=q + k * r + j]))
            total[unsafe_offset=work + j] = s
        for j in range(r):  # small-loop
            group[unsafe_offset=at + i * p + j] = total[unsafe_offset=work + j]
    for j in range(r + 1):  # small-loop(columns: Q' of each, then of u)
        var from_ = at + j if j < r else at + p * p
        var by = p if j < r else 1
        for i in range(r):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(total[unsafe_offset=q + k * r + i], group[unsafe_offset=from_ + k * by]))
            total[unsafe_offset=work + i] = s
        for i in range(r):  # small-loop
            group[unsafe_offset=from_ + i * by] = total[unsafe_offset=work + i]
    for i in range(1, r):  # small-loop(the rows side by side: each moves back)
        for j in range(r):  # small-loop
            group[unsafe_offset=at + i * r + j] = group[unsafe_offset=at + i * p + j]


@always_inline
def gee_bias_add_w(total: WP, p: Int, r: Int, leaf: Int, group: WP, at: Int, sums: WP, to: Int):
    """A group's term of the bias-reduced covariance (Mancl and DeRouen 2001) into sums[to] (p x p), from its B_g and u_g
    at group[at] (overwritten) and the fit's B at total[0] (`gee_bias_held`; its work words are the leaf's).

    A constraint with r < p free directions Q fits the design X Q: the same term there, then w = Q (Q' (B - B_g) Q)^-1
    Q' u_g back in the coefficients, as statsmodels' `_handle_constraint` expands it.

    Their residuals (I - H_g)^-1 r_g, H_g = D_g B^-1 D_g' V_g^-1, give the score D_g' V_g^-1 (I - H_g)^-1 r_g =
    (I - B_g B^-1)^-1 u_g, and B^-1 (I - B_g B^-1)^-1 = (B - B_g)^-1: the term is w w', w = (B - B_g)^-1 u_g, a solve of
    p unknowns whatever the group's rows. A group without which the others do not determine the coefficients (a pivot not
    above 0) leaves NaN, which the driver refuses."""
    var u = at + p * p
    for k in range(p * p):  # small-loop(B - B_g)
        group[unsafe_offset=at + k] = dsub(total[unsafe_offset=k], group[unsafe_offset=at + k])
    var work = p * p + p * r + leaf * p
    if r < p:
        _bias_turn(total, p, r, work, group, at)
    if mmw_chol(group, at, r):
        mmw_lsolve(group, at, r, group, u)
        mmw_ltsolve(group, at, r, group, u)
        if r < p:  # Q times the solution
            for k in range(p):  # small-loop(coefficients)
                var s = D64_ZERO
                for j in range(r):  # small-loop
                    s = dadd(s, dmul(total[unsafe_offset=p * p + k * r + j], group[unsafe_offset=u + j]))
                total[unsafe_offset=work + k] = s
            for k in range(p):  # small-loop(coefficients)
                group[unsafe_offset=u + k] = total[unsafe_offset=work + k]
    else:
        for k in range(p):  # small-loop(coefficients)
            group[unsafe_offset=u + k] = D64_NAN
    for k in range(p):  # small-loop(coefficients)
        for l in range(p):  # small-loop(coefficients)
            sums[unsafe_offset=to + k * p + l] = dadd(
                sums[unsafe_offset=to + k * p + l], dmul(group[unsafe_offset=u + k], group[unsafe_offset=u + l]))


@always_inline
def gee_bias_final_w(last: WP, p: Int, scaling: D64, dst: WP):
    """The bias-reduced covariance from leaf 0's sums: scaling sum w w' (one NaN word)."""
    for k in range(p * p):  # small-loop(the covariance)
        dst[unsafe_offset=k] = dcanon(dmul(scaling, last[unsafe_offset=p * p + p + k]))


@always_inline
def ggw_bias_leaf(unit: Int, base: Int, count: Int, cov: Int, alpha: D64, p: Int, r: Int, starts: SP, cut: SP, total: WP,
                  ws: WP, parts: WP):
    """GB_BIAS_LEAF: leaf base // MMW_LEAF_GROUPS + unit's sum of `gee_bias_add_w`, its groups in ascending order, at the
    place of u u'; the words before it hold a group's B and u in turn. No case weights."""
    var leaf = base // MMW_LEAF_GROUPS + unit
    var lead = p * p + p
    var to = leaf * (lead + p * p)
    for k in range(p * p):  # small-loop(the sum)
        parts[unsafe_offset=to + lead + k] = D64_ZERO
    var before = Int(cut[unsafe_offset=base])
    var own = gee_sums_width(p, cov, False)
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, base + count)):  # small-loop(the leaf's groups)
        for k in range(lead):  # small-loop(one group's B and u)
            parts[unsafe_offset=to + k] = D64_ZERO
        gee_close_w(cov, alpha, p, Int(starts[unsafe_offset=g + 1] - starts[unsafe_offset=g]), False, False, ws,
                    (Int(cut[unsafe_offset=g]) - before) * own, parts, to)
        gee_bias_add_w(total, p, r, leaf, parts, to, parts, to + lead)


@always_inline
def ggw_block_unit[STEP: Int](unit: Int, base: Int, count: Int, width: Int, cov: Int, alpha: D64, p: Int, levels: Int,
                              weighted: Bool, meat: Bool, starts: SP, cut: SP, w: WP, scaled: WP, ws: WP, parts: WP):
    """Unit `unit` of a step of the groups base .. base + count - 1. `width`: the words of a block's partial (GB_FOLD)."""
    comptime if STEP == GB_RESID:
        ggw_resid_unit(unit, base, count, p, starts, cut, w, weighted, scaled, ws)
    elif STEP == GB_RESID_LEAF:
        ggw_resid_leaf(unit, base, count, levels, starts, cut, w, weighted, ws, parts)
    elif STEP == GB_SUM:
        ggw_sum_unit(unit, base, count, cov, alpha, p, starts, cut, w, weighted, scaled, ws)
    elif STEP == GB_SUM_LEAF:
        ggw_sum_leaf(unit, base, count, cov, alpha, p, starts, cut, weighted, meat, ws, parts)
    elif STEP == GB_BIAS_LEAF:
        # (a fit without case weights: `w` holds the fit's B, GeeColumn.hold_total; `width` the free directions)
        ggw_bias_leaf(unit, base, count, cov, alpha, p, width, starts, cut, w, ws, parts)
    else:
        mmw_block_fold_w(unit, base, width, cut, ws)


# ---------------------------------------------------------------- the per-iteration steps (one thread)


@always_inline
def ggw_dep(sums: WP, n: Int, ddof: Int, free: Int, cov: Int, max_size: Int, levels: Int, state: WP, dep: WP):
    """The working correlation's parameters from the residual sums (module note): alpha into state[GEE_ST_ALPHA],
    Nested's correlations and components into dep. A zero or negative denominator gives 0."""
    state[unsafe_offset=GEE_ST_ALPHA] = D64_ZERO
    if cov == MMW_COV_NESTED:
        var c = levels + 1
        for k in range(2 * c):  # small-loop(the counts of shared labels)
            dep[unsafe_offset=k] = D64_ZERO
        var phi = ddiv(sums[unsafe_offset=GG_SS], dfrom_int(n - free))
        if n <= free or not dgt(phi, D64_ZERO):
            return
        var before = D64_ZERO  # the mean product at the last count that has pairs
        var first = 0  # the first count after it
        for k in range(c):  # small-loop(the counts of shared labels)
            var pairs = sums[unsafe_offset=GG_HEAD + c + k]
            if not dgt(pairs, D64_ZERO):
                continue
            var mean = ddiv(sums[unsafe_offset=GG_HEAD + k], pairs)
            var part = ddiv(dsub(mean, before), dfrom_int(k + 1 - first))
            for l in range(first, k + 1):  # small-loop(the counts since the last one that has pairs)
                dep[unsafe_offset=c + l] = part if dgt(part, D64_ZERO) else D64_ZERO
            before = mean
            first = k + 1
        var total = D64_ZERO
        for k in range(c):  # small-loop(the counts of shared labels)
            total = dadd(total, dep[unsafe_offset=c + k])
            dep[unsafe_offset=k] = ddiv(total, phi)
        state[unsafe_offset=GEE_ST_ALPHA] = dep[unsafe_offset=0]
        return
    var a = D64_ZERO
    var lo = dneg(MMW_ALPHA_HI)
    if cov == MMW_COV_AR1:
        if not dgt(sums[unsafe_offset=GG_LAG0], D64_ZERO):
            return
        a = ddiv(sums[unsafe_offset=GG_LAG1], sums[unsafe_offset=GG_LAG0])
    else:
        var part = ddiv(dfrom_int(n - ddof), dfrom_int(n))
        var phi = ddiv(sums[unsafe_offset=GG_FSS], dmul(sums[unsafe_offset=GG_FROWS], part))
        var pairs = sums[unsafe_offset=GG_PAIRS]
        var left = dsub(pairs, dfrom_int(ddof))
        if not dgt(left, D64_ZERO) or not dgt(phi, D64_ZERO):
            return
        a = ddiv(ddiv(sums[unsafe_offset=GG_FPROD], phi), dmul(sums[unsafe_offset=GG_FPAIRS], ddiv(left, pairs)))
        if max_size > 1:
            lo = dadd(ddiv(dneg(D64_ONE), dfrom_int(max_size - 1)), MMW_ALPHA_GAP)
    if disnan(a):
        return
    if dgt(a, MMW_ALPHA_HI):
        a = MMW_ALPHA_HI
    if dlt(a, lo):
        a = lo
    state[unsafe_offset=GEE_ST_ALPHA] = a


@always_inline
def _projected(tot: WP, p: Int, basis: WP, r: Int, work: WP) -> Bool:
    """Q' B Q's inverse at work[p p] (r x r) through work[0] and work[2 p p]; False when it is singular."""
    var bq = 2 * p * p
    for i in range(p):  # small-loop(B Q)
        for j in range(r):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(tot[unsafe_offset=i * p + k], basis[unsafe_offset=k * r + j]))
            work[unsafe_offset=bq + i * r + j] = s
    for i in range(r):  # small-loop(Q' (B Q))
        for j in range(r):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(basis[unsafe_offset=k * r + i], work[unsafe_offset=bq + k * r + j]))
            work[unsafe_offset=i * r + j] = s
    return mmw_gj_inverse(work, 0, r, work, p * p)


@always_inline
def ggw_step(tot: WP, p: Int, basis: WP, r: Int, beta: WP, work: WP, ctol: D64, state: WP):
    """One scoring step: g = Q' u, beta += Q (Q' B Q)^-1 g; state: the norm of g, converged (< ctol), singular (beta
    untouched)."""
    var g_at = 6 * p * p
    var norm2 = D64_ZERO
    for j in range(r):  # small-loop(the free directions)
        var s = D64_ZERO
        for k in range(p):  # small-loop
            s = dadd(s, dmul(basis[unsafe_offset=k * r + j], tot[unsafe_offset=p * p + k]))
        work[unsafe_offset=g_at + j] = s
        norm2 = dadd(norm2, dmul(s, s))
    if not _projected(tot, p, basis, r, work):
        state[unsafe_offset=GEE_ST_SINGULAR] = D64_ONE
        return
    for i in range(r):  # small-loop
        var s = D64_ZERO
        for k in range(r):  # small-loop
            s = dadd(s, dmul(work[unsafe_offset=p * p + i * r + k], work[unsafe_offset=g_at + k]))
        work[unsafe_offset=g_at + p + i] = s
    for k in range(p):  # small-loop(coefficients)
        var s = D64_ZERO
        for j in range(r):  # small-loop
            s = dadd(s, dmul(basis[unsafe_offset=k * r + j], work[unsafe_offset=g_at + p + j]))
        beta[unsafe_offset=k] = dadd(beta[unsafe_offset=k], s)
    var score = dsqrt(norm2)
    state[unsafe_offset=GEE_ST_SCORE] = score
    state[unsafe_offset=GEE_ST_CONVERGED] = D64_ONE if dlt(score, ctol) else D64_ZERO


@always_inline
def ggw_final(last: WP, sums: WP, p: Int, basis: WP, r: Int, n: Int, ddof: Int, family: Int, scale_mode: Int,
              scale_given: D64, scaling: D64, work: WP, robust: WP, naive: WP, scale_out: WP, state: WP):
    """The covariances at the final point: P = Q (Q' B Q)^-1 Q', naive = scaling scale P, robust = scaling P M P'."""
    var scale = D64_ONE
    if scale_mode == GEE_SCALE_GIVEN:
        scale = scale_given
    elif scale_mode == GEE_SCALE_PEARSON or family == MMW_FAMILY_GAUSSIAN:
        scale = ddiv(sums[unsafe_offset=GG_WSS],
                     dmul(sums[unsafe_offset=GG_WSUM], ddiv(dfrom_int(n - ddof), dfrom_int(n))))
    scale_out[unsafe_offset=0] = dcanon(scale)
    if not _projected(last, p, basis, r, work):
        state[unsafe_offset=GEE_ST_SINGULAR] = D64_ONE
        return
    var half = 3 * p * p
    var full = 4 * p * p
    var left = 5 * p * p
    for i in range(p):  # small-loop(Q (Q' B Q)^-1)
        for j in range(r):  # small-loop
            var s = D64_ZERO
            for k in range(r):  # small-loop
                s = dadd(s, dmul(basis[unsafe_offset=i * r + k], work[unsafe_offset=p * p + k * r + j]))
            work[unsafe_offset=half + i * r + j] = s
    for i in range(p):  # small-loop(P)
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(r):  # small-loop
                s = dadd(s, dmul(work[unsafe_offset=half + i * r + k], basis[unsafe_offset=j * r + k]))
            work[unsafe_offset=full + i * p + j] = s
    var mat = p * p + p
    for i in range(p):  # small-loop(P M)
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(work[unsafe_offset=full + i * p + k], last[unsafe_offset=mat + k * p + j]))
            work[unsafe_offset=left + i * p + j] = s
    for i in range(p):  # small-loop(P M P')
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(work[unsafe_offset=left + i * p + k], work[unsafe_offset=full + j * p + k]))
            robust[unsafe_offset=i * p + j] = dmul(scaling, s)
            naive[unsafe_offset=i * p + j] = dmul(scaling, dmul(scale, work[unsafe_offset=full + i * p + j]))
    for i in range(p):  # small-loop(the sandwich is symmetric: its lower triangle copied up)
        for j in range(i + 1, p):  # small-loop
            robust[unsafe_offset=i * p + j] = robust[unsafe_offset=j * p + i]
