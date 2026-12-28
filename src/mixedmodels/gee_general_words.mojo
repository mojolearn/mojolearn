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
alpha = (sum f_i pairs_i / phi) / (sum f_i m_i (m_i - 1) / 2 (P - ddof) / P), P the pairs. AR(1) and Nested do not weigh their moments (statsmodels warns
the same). Nested (statsmodels' `Nested`, `dep_data` the N x K labels): the products r~_j r~_k of the pairs of a group,
regressed on the number of labels two rows share: the mean product of the pairs that share k labels is the sum of the
first k + 1 components; the components are clipped at 0, and the correlation of such a pair is their sum over
phi = sum r~^2 / (N - r). A count no pair has shares its step with the next count that has one (the least-squares
solution of least norm). PINNED: a group's correlation without a Cholesky factor has its off-diagonal halved until it
has one (twenty times, then the identity).

THE SCALE. phi_w = sum w r~^2 / (sum w (N - ddof) / N) for the Gaussian family or scale 'X2', 1 for the binomial and
Poisson families, or the number given; it multiplies the naive covariance.

THE UNITS are mixedmodels/gee_words.mojo's: a leaf of groups a thread, the fixed tree, one thread for a step. A leaf's
workspace holds the largest group's S and T, and for Nested its m x m correlation, whose factor costs m^3 / 3.

THE WORKSPACE'S BOUND. A workspace is `ggw_group_work` words, known before anything is allocated. A fit whose one
workspace is above GG_LAUNCH_WORDS is refused in words (`gee_general.mojo` `GeeGeneral`); else a device launch takes
GG_LAUNCH_WORDS // work leaves, so its workspaces are together at most GG_LAUNCH_WORDS (1 GiB), whatever the group
sizes and the group count; the host keeps one workspace a task. A leaf's words do not depend on the workspace it had.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dsqrt, dneg, dlt, dgt, deq, dcanon, dfrom_int, disnan,
)
from cholesky.chol_cell import chol_forward_d64, chol_backward_d64
from mixedmodels.gee_words import (
    WP, SP, MMW_LEAF_GROUPS, MMW_COV_EXCHANGEABLE, MMW_COV_AR1, MMW_FAMILY_GAUSSIAN, MMW_ALPHA_HI, MMW_ALPHA_GAP,
    GEE_ST_SCORE, GEE_ST_CONVERGED, GEE_ST_SINGULAR, GEE_ST_ALPHA, mmw_dot, mmw_sqrt, mmw_mean, mmw_variance, mmw_chol,
)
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

comptime _SHRINKS = 20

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
def ggw_group_work(p: Int, max_size: Int, nested: Bool) -> Int:
    """Words of a leaf's workspace: S and T (m x (p + 1) each), the column sums (p + 1), u (p), and the correlation."""
    return 2 * max_size * (p + 1) + 2 * p + 1 + (max_size * max_size if nested else 0)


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


@always_inline
def _residual(family: Int, y: WP, x: WP, off: WP, p: Int, beta: WP, j: Int, mut s: D64) -> D64:
    """Row j's Pearson residual, and the root of its variance in s."""
    var mu = mmw_mean(family, dadd(mmw_dot(x, j * p, beta, 0, p), off[unsafe_offset=j]))
    s = mmw_sqrt(mmw_variance(family, mu))
    return ddiv(dsub(y[unsafe_offset=j], mu), s)


@always_inline
def ggw_resid_body(family: Int, cov: Int, y: WP, x: WP, off: WP, p: Int, r0: Int, r1: Int, beta: WP, w: WP,
                   weighted: Bool, nest: WP, levels: Int, ws: WP, wat: Int, acc: WP, aat: Int):
    """One group's residual sums (GG_*) added into acc[aat]. ws[wat] holds the group's residuals for Nested."""
    var ss = D64_ZERO
    var wss = D64_ZERO
    var wsum = D64_ZERO
    var sr = D64_ZERO
    var adj = D64_ZERO
    var prev = D64_ZERO
    var m = r1 - r0
    for j in range(r0, r1):  # the group's rows, in order
        var s = D64_ZERO
        var r = _residual(family, y, x, off, p, beta, j, s)
        var wj = w[unsafe_offset=j] if weighted else D64_ONE
        var rr = dmul(r, r)
        ss = dadd(ss, rr)
        wss = dadd(wss, dmul(wj, rr))
        wsum = dadd(wsum, wj)
        sr = dadd(sr, r)
        if j > r0:
            adj = dadd(adj, dmul(prev, r))
        prev = r
        ws[unsafe_offset=wat + j - r0] = r
    var f = w[unsafe_offset=r0] if weighted else D64_ONE  # read for Exchangeable only, whose groups have one weight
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
    if cov != MMW_COV_NESTED:
        return
    for j in range(1, m):  # the group's pairs: the later row, then the earlier ones, ascending
        for k in range(j):
            var at = aat + GG_HEAD + ggw_shared(nest, levels, r0 + j, r0 + k)
            acc[unsafe_offset=at] = dadd(acc[unsafe_offset=at],
                                         dmul(ws[unsafe_offset=wat + j], ws[unsafe_offset=wat + k]))
            acc[unsafe_offset=at + levels + 1] = dadd(acc[unsafe_offset=at + levels + 1], D64_ONE)


@always_inline
def _correlation(nest: WP, levels: Int, dep: WP, r0: Int, m: Int, shrink: D64, ws: WP, at: Int):
    """The group's Nested correlation, its off-diagonal times `shrink`, m x m at ws[at]."""
    for j in range(m):  # the group's rows
        for k in range(m):  # the group's rows
            ws[unsafe_offset=at + j * m + k] = D64_ONE if j == k else dmul(
                shrink, dep[unsafe_offset=ggw_shared(nest, levels, r0 + j, r0 + k)])


@always_inline
def ggw_group_body(family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int, r0: Int, r1: Int, beta: WP, w: WP,
                   weighted: Bool, nest: WP, levels: Int, dep: WP, meat: Bool, ws: WP, wat: Int, max_size: Int,
                   acc: WP, aat: Int):
    """One group's B (p x p, full), u (p) and, when `meat`, u u' added into acc[aat]."""
    var m = r1 - r0
    var c = p + 1
    var s_at = wat
    var t_at = s_at + max_size * c
    var sum_at = t_at + max_size * c
    var u_at = sum_at + c
    var r_at = u_at + p
    for j in range(m):  # the group's rows, in order: S and W S
        var s = D64_ZERO
        var r = _residual(family, y, x, off, p, beta, r0 + j, s)
        var wj = w[unsafe_offset=r0 + j] if weighted else D64_ONE
        for k in range(p):  # small-loop(coefficients)
            ws[unsafe_offset=s_at + j * c + k] = dmul(s, x[unsafe_offset=(r0 + j) * p + k])
        ws[unsafe_offset=s_at + j * c + p] = r
        for k in range(c):  # small-loop(the columns of S)
            ws[unsafe_offset=t_at + j * c + k] = dmul(wj, ws[unsafe_offset=s_at + j * c + k])
    if cov == MMW_COV_EXCHANGEABLE:
        var c1 = ddiv(D64_ONE, dsub(D64_ONE, alpha))
        var share = ddiv(alpha, dadd(dsub(D64_ONE, alpha), dmul(dfrom_int(m), alpha)))
        for k in range(c):  # small-loop(the columns of S)
            var total = D64_ZERO
            for j in range(m):  # the group's rows, in order
                total = dadd(total, ws[unsafe_offset=t_at + j * c + k])
            var less = dmul(share, total)
            for j in range(m):  # the group's rows
                ws[unsafe_offset=t_at + j * c + k] = dmul(c1, dsub(ws[unsafe_offset=t_at + j * c + k], less))
    elif cov == MMW_COV_AR1 and m > 1:
        var c1 = ddiv(D64_ONE, dsub(D64_ONE, dmul(alpha, alpha)))
        var interior = dadd(D64_ONE, dmul(alpha, alpha))
        for k in range(c):  # small-loop(the columns of S)
            var before = D64_ZERO
            for j in range(m):  # the group's rows, in order: T is written behind the rows it still reads
                var here = ws[unsafe_offset=t_at + j * c + k]
                var v = dmul(interior, here) if j > 0 and j < m - 1 else here
                if j > 0:
                    v = dsub(v, dmul(alpha, before))
                if j < m - 1:
                    v = dsub(v, dmul(alpha, ws[unsafe_offset=t_at + (j + 1) * c + k]))
                ws[unsafe_offset=t_at + j * c + k] = dmul(c1, v)
                before = here
    elif cov == MMW_COV_NESTED and m > 1:
        var shrink = D64_ONE
        var found = False
        for _ in range(_SHRINKS):  # small-loop(the pinned halvings)
            _correlation(nest, levels, dep, r0, m, shrink, ws, r_at)
            if mmw_chol(ws, r_at, m):
                found = True
                break
            shrink = dmul(shrink, D64_HALF)
        if found:
            for k in range(c):  # small-loop(the columns of S)
                chol_forward_d64(ws, r_at, m, ws, t_at + k, c, t_at + k, c)
                chol_backward_d64(ws, r_at, m, ws, t_at + k, c, t_at + k, c)
    for k in range(p):  # small-loop(coefficients)
        for l in range(c):  # small-loop(the columns of T: B's row k, then u_k)
            var v = D64_ZERO
            for j in range(m):  # the group's rows, in order
                v = dadd(v, dmul(ws[unsafe_offset=s_at + j * c + k], ws[unsafe_offset=t_at + j * c + l]))
            if l < p:
                acc[unsafe_offset=aat + k * p + l] = dadd(acc[unsafe_offset=aat + k * p + l], v)
            else:
                ws[unsafe_offset=u_at + k] = v
                acc[unsafe_offset=aat + p * p + k] = dadd(acc[unsafe_offset=aat + p * p + k], v)
    if meat:
        var mat = aat + p * p + p
        for k in range(p):  # small-loop(coefficients)
            for l in range(p):  # small-loop(coefficients)
                acc[unsafe_offset=mat + k * p + l] = dadd(
                    acc[unsafe_offset=mat + k * p + l],
                    dmul(ws[unsafe_offset=u_at + k], ws[unsafe_offset=u_at + l]))


@always_inline
def ggw_resid_leaf(leaf: Int, slot: Int, g_count: Int, family: Int, cov: Int, y: WP, x: WP, off: WP, p: Int, starts: SP,
                   beta: WP, w: WP, weighted: Bool, nest: WP, levels: Int, ws: WP, wsize: Int, parts: WP):
    """Leaf `leaf`'s residual sums: zeroed, then its groups in ascending order, in workspace `slot`."""
    var width = ggw_resid_width(levels)
    var at = leaf * width
    for k in range(width):  # small-loop(the partial's words)
        parts[unsafe_offset=at + k] = D64_ZERO
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, g_count)):  # the leaf's groups, ascending
        ggw_resid_body(family, cov, y, x, off, p, Int(starts[unsafe_offset=g]), Int(starts[unsafe_offset=g + 1]), beta,
                       w, weighted, nest, levels, ws, slot * wsize, parts, at)


@always_inline
def ggw_full_leaf(leaf: Int, slot: Int, g_count: Int, family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int,
                  starts: SP, beta: WP, w: WP, weighted: Bool, nest: WP, levels: Int, dep: WP, meat: Bool, ws: WP,
                  wsize: Int, max_size: Int, parts: WP, width: Int):
    """Leaf `leaf`'s B, u and u u': zeroed, then its groups in ascending order, in workspace `slot`."""
    var at = leaf * width
    for k in range(width):  # small-loop(the partial's words)
        parts[unsafe_offset=at + k] = D64_ZERO
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, g_count)):  # the leaf's groups, ascending
        ggw_group_body(family, cov, alpha, y, x, off, p, Int(starts[unsafe_offset=g]), Int(starts[unsafe_offset=g + 1]),
                       beta, w, weighted, nest, levels, dep, meat, ws, slot * wsize, max_size, parts, at)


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
