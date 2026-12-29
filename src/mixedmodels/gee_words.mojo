# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of every GEE step (GPU-gap round, lane cov-nf-b, 2026-12-01), over float64 words
(core/d64_words.mojo: the native IEEE double on the host, `core/soft_f64.mojo` in a kernel, the same bits). The host
column (mixedmodels/gee.mojo) and the device column (mixedmodels/gee_device.mojo) both call these bodies, so the two
columns compute the same words by construction; nothing here allocates, launches or reads Python.

THE HOST BITS DO NOT CHANGE. Each body is the statement-for-statement transcription of the float64 code it replaced
(git history of mixedmodels/gee.mojo and mixedmodels/common.mojo): `mul` is `dmul` (identical_mul64 on the host),
`expd` is `dexp` (identical_exp64), `/`, `+`, `-` and the square root are the IEEE operations, the comparisons are
the same tests on the same words, and the folds keep their order (inside a group: rows in order, coefficients
ascending; across groups: leaves of MM_LEAF_GROUPS ascending, then the fixed pairwise tree `mmw_tree_pair`).

THE UNITS. A leaf (MM_LEAF_GROUPS consecutive groups) is one thread on the device and one unit of a host task: it
writes its own partial (zeroed first, then its groups added in ascending order). A level of the tree is one launch
on the device (one thread per pair) and one loop on the host. The step, the dependence parameter and the
covariances are one thread on the device (p x p, once per iteration) and one call on the host.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_NAN, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dneg, dlt, dgt, dge,
    dcanon, dfrom_int, disnan,
)
from cholesky.chol_cell import chol_factor_d64, chol_forward_d64, chol_backward_d64  # lane w886: the one small Cholesky
from core.special_d64 import sd_expit_core

comptime WP = MutPointer[UInt64, MutAnyOrigin]
comptime SP = MutPointer[Int64, MutAnyOrigin]

#: the family and covariance codes (mixedmodels/common.mojo MM_FAMILY_*, mixedmodels/gee.mojo MM_COV_*)
comptime MMW_FAMILY_GAUSSIAN = 0
comptime MMW_FAMILY_BINOMIAL = 1
comptime MMW_FAMILY_POISSON = 2
comptime MMW_COV_EXCHANGEABLE = 1
comptime MMW_COV_AR1 = 2

#: the words of the pinned constants (mixedmodels/common.mojo MM_ETA_CAP 30, MM_POISSON_ETA_CAP 700;
#: mixedmodels/gee.mojo GEE_ALPHA_HI 0.999, GEE_ALPHA_GAP 1e-6)
comptime MMW_ETA_CAP = UInt64(0x403E000000000000)
comptime MMW_POISSON_ETA_CAP = UInt64(0x4085E00000000000)
comptime MMW_ALPHA_HI = UInt64(0x3FEFF7CED916872B)
comptime MMW_ALPHA_GAP = UInt64(0x3EB0C6F7A0B5ED8D)

#: the state words of a GEE fit (one buffer, read by the driver after each step): the score norm, whether the
#: score test stopped the fit (1 or 0, an integer word), whether the information matrix was singular, alpha.
comptime GEE_ST_SCORE = 0
comptime GEE_ST_CONVERGED = 1
comptime GEE_ST_SINGULAR = 2
comptime GEE_ST_ALPHA = 3
comptime GEE_ST_LEN = 4

#: the leaves of the fold (mixedmodels/common.mojo MM_LEAF_GROUPS: the same constant)
comptime MMW_LEAF_GROUPS = 32


@always_inline
def mmw_leaf_count(groups: Int) -> Int:
    return max(1, (groups + MMW_LEAF_GROUPS - 1) // MMW_LEAF_GROUPS)


@always_inline
def mmw_dot(a: WP, aat: Int, b: WP, bat: Int, n: Int) -> D64:
    """sum_k a[aat + k] b[bat + k], k ascending (mm_dot)."""
    var s = D64_ZERO
    for k in range(n):  # small-loop(coefficients)
        s = dadd(s, dmul(a[unsafe_offset=aat + k], b[unsafe_offset=bat + k]))
    return s


@always_inline
def mmw_sqrt(x: D64) -> D64:
    """sqrtd: the IEEE root; a negative or NaN x gives the one NaN word."""
    if not dge(x, D64_ZERO):
        return D64_NAN
    return dsqrt(x)


@always_inline
def mmw_mean(family: Int, eta: D64) -> D64:
    """mm_mean_body: identity, logistic (clamped at +-30), exp (clamped at 700)."""
    if family == MMW_FAMILY_BINOMIAL:
        var e = eta
        if dgt(e, MMW_ETA_CAP):
            e = MMW_ETA_CAP
        if dlt(e, dneg(MMW_ETA_CAP)):
            e = dneg(MMW_ETA_CAP)
        return sd_expit_core(e)
    if family == MMW_FAMILY_POISSON:
        var e = eta
        if dgt(e, MMW_POISSON_ETA_CAP):
            e = MMW_POISSON_ETA_CAP
        return dexp(e)
    return eta


@always_inline
def mmw_variance(family: Int, mu: D64) -> D64:
    """mm_variance_body: 1, mu (1 - mu), mu."""
    if family == MMW_FAMILY_BINOMIAL:
        return dmul(mu, dsub(D64_ONE, mu))
    if family == MMW_FAMILY_POISSON:
        return mu
    return D64_ONE


# ---------------------------------------------------------------- one group


@always_inline
def gee_resid_body_w(family: Int, cov: Int, y: WP, x: WP, off: WP, p: Int, r0: Int, r1: Int, beta: WP, acc: WP,
                     aat: Int):
    """One group's residual sums at beta added into acc[aat] (sum r~^2), acc[aat + 1] and acc[aat + 2]: for the
    exchangeable structure the pair sum and the pair count (an integer word); for AR(1) statsmodels'
    `Autoregressive(grid=True)` moments, the group's lag-1 mean sum_j r~_j r~_j+1 / (m - 1) and its lag-0 mean
    sum r~^2 / m (groups of one row add nothing)."""
    var ss = D64_ZERO
    var sr = D64_ZERO
    var adj = D64_ZERO
    var prev = D64_ZERO
    for j in range(r0, r1):  # the group's rows, in order
        var eta = dadd(mmw_dot(x, j * p, beta, 0, p), off[unsafe_offset=j])
        var mu = mmw_mean(family, eta)
        var s = mmw_sqrt(mmw_variance(family, mu))
        var r = ddiv(dsub(y[unsafe_offset=j], mu), s)
        ss = dadd(ss, dmul(r, r))
        sr = dadd(sr, r)
        if j > r0:
            adj = dadd(adj, dmul(prev, r))
        prev = r
    var pairs = D64_ZERO
    var count = 0
    var m = r1 - r0
    if cov == MMW_COV_EXCHANGEABLE:
        pairs = dmul(D64_HALF, dsub(dmul(sr, sr), ss))
        count = (m * (m - 1)) // 2
    elif cov == MMW_COV_AR1:
        # ORACLE FIX (2026-12-04, lane oracle-G4b): statsmodels' moment estimator of the AR(1) parameter
        # (`Autoregressive._update_grid`) averages within each group before pooling: lag1 = sum_i mean_j
        # r~_j r~_j+1, lag0 = sum_i mean_j r~_j^2, alpha = lag1 / lag0 (the scale cancels). The old pooled form
        # sum r~_j r~_j+1 / phi / (N - groups - ddof) matched neither of statsmodels' estimators.
        if m > 1:
            acc[unsafe_offset=aat] = dadd(acc[unsafe_offset=aat], ss)
            acc[unsafe_offset=aat + 1] = dadd(acc[unsafe_offset=aat + 1], ddiv(adj, dfrom_int(m - 1)))
            acc[unsafe_offset=aat + 2] = dadd(acc[unsafe_offset=aat + 2], ddiv(ss, dfrom_int(m)))
        else:
            acc[unsafe_offset=aat] = dadd(acc[unsafe_offset=aat], ss)
        return
    acc[unsafe_offset=aat] = dadd(acc[unsafe_offset=aat], ss)
    acc[unsafe_offset=aat + 1] = dadd(acc[unsafe_offset=aat + 1], pairs)
    acc[unsafe_offset=aat + 2] = dadd(acc[unsafe_offset=aat + 2], dfrom_int(count))


# THE GROUP'S SUMS (lane w1005a). With s_j = [x~_j, r~_j] the scaled row and the Pearson residual, c = p + 1 numbers, w_j the
# row's weight (1 without) and T = R^-1 W S, B and u are the columns of X~' T, and for the structures in closed form they come
# from sums over the group's rows alone, held as p rows of c words, B's row k and then u_k:
#   E[k, l] = sum_j d_j w_j s_jk s_jl, d_j AR(1)'s diagonal, for AR(1) less alpha sum_(j > first) (s_(j-1)k w_j s_jl
#             + s_jk w_(j-1) s_(j-1)l), and for the exchangeable structure the column sums sum_j s_jk and sum_j w_j s_jl.
# `gee_close_w` makes B and u of them. Two forms sum: `gee_group_body_w` a whole short group in one thread, a row after a row;
# mixedmodels/gee_general_words.mojo `ggw_sum_unit` one element of a block of rows a thread. Both take these functions.


@always_inline
def gee_sums_width(p: Int, cov: Int, weighted: Bool) -> Int:
    """Words of a group's sums: E (p x c), then the exchangeable structure's column sums (and the weighed ones)."""
    var c = p + 1
    if cov != MMW_COV_EXCHANGEABLE:
        return p * c
    return p * c + (2 * c if weighted else c)


@always_inline
def gee_work_width(p: Int) -> Int:
    """Words of `gee_group_body_w`'s workspace: the sums, the current and the previous scaled row."""
    return (p + 1) * (p + 3)


@always_inline
def gee_scaled_row_w(family: Int, y: WP, x: WP, off: WP, p: Int, beta: WP, j: Int, dst: WP, to: Int):
    """Row j's s_j = [x~_j, r~_j] into dst[to], c words."""
    var mu = mmw_mean(family, dadd(mmw_dot(x, j * p, beta, 0, p), off[unsafe_offset=j]))
    var s = mmw_sqrt(mmw_variance(family, mu))
    for k in range(p):  # small-loop(coefficients)
        dst[unsafe_offset=to + k] = dmul(s, x[unsafe_offset=j * p + k])
    dst[unsafe_offset=to + p] = ddiv(dsub(y[unsafe_offset=j], mu), s)


# THE START of a binomial or Poisson fit without start_params (lane w1045): one iteratively reweighted least-squares step
# from means that come from the responses themselves (McCullagh and Nelder 1989, 2.5), where statsmodels starts from its GLM
# fit. Each row's mean is its response moved inside the family's range, mu0 = (y + 1/2) / 2 or y + 1/10, with the linear
# predictor eta0 = g(mu0): the step's residual is s0 (eta0 - eta(beta)) + (y - mu0) / s0, so one scoring step at alpha = 0
# lands on the weighted least-squares fit of the working response, whatever beta it starts at. From beta = 0 itself the
# Poisson family needs about one step for every unit of the largest count's excess over 1.
comptime MMW_TENTH = UInt64(0x3FB999999999999A)


@always_inline
def gee_start_row_w(family: Int, y: WP, x: WP, off: WP, p: Int, beta: WP, j: Int, dst: WP, to: Int):
    """`gee_scaled_row_w` of the start's step (THE START)."""
    var yj = y[unsafe_offset=j]
    var mu = dadd(yj, MMW_TENTH)
    var odds = mu
    if family == MMW_FAMILY_BINOMIAL:
        mu = dmul(D64_HALF, dadd(yj, D64_HALF))
        odds = ddiv(mu, dsub(D64_ONE, mu))
    var s = mmw_sqrt(mmw_variance(family, mu))
    for k in range(p):  # small-loop(coefficients)
        dst[unsafe_offset=to + k] = dmul(s, x[unsafe_offset=j * p + k])
    var away = dsub(dlog(odds), dadd(mmw_dot(x, j * p, beta, 0, p), off[unsafe_offset=j]))
    dst[unsafe_offset=to + p] = dadd(dmul(s, away), ddiv(dsub(yj, mu), s))


@always_inline
def gee_diagonal_w(cov: Int, interior: D64, j: Int, r0: Int, r1: Int) -> D64:
    """d_j: `interior` = 1 + alpha^2 for a row of an AR(1) group that has one on each side, else 1."""
    return interior if cov == MMW_COV_AR1 and j > r0 and j < r1 - 1 else D64_ONE


@always_inline
def gee_beside_w(v: D64, alpha: D64, pk: D64, sl: D64, sk: D64, pl: D64) -> D64:
    """v less AR(1)'s entries beside the diagonal, alpha (p_k s_l + s_k p_l), p the row before (s_l and p_l weighed)."""
    return dsub(v, dmul(alpha, dadd(dmul(pk, sl), dmul(sk, pl))))


@always_inline
def gee_close_w(cov: Int, alpha: D64, p: Int, m: Int, weighted: Bool, meat: Bool, ws: WP, at: Int, acc: WP, aat: Int):
    """A group of m rows from its sums at ws[at] (overwritten): B, u and, when `meat`, u u' added into acc[aat]. B is
    symmetric but for AR(1) with weights: E's upper triangle is read and mirrored, or all of it."""
    var c = p + 1
    var whole = weighted and cov == MMW_COV_AR1
    var sx_at = at + p * c
    var wx_at = sx_at + c if weighted else sx_at
    if cov == MMW_COV_EXCHANGEABLE:
        var c1 = ddiv(D64_ONE, dsub(D64_ONE, alpha))
        var share = ddiv(alpha, dadd(dsub(D64_ONE, alpha), dmul(dfrom_int(m), alpha)))
        for k in range(p):  # small-loop
            for l in range(k, c):  # small-loop
                var t = dsub(ws[unsafe_offset=at + k * c + l],
                             dmul(share, dmul(ws[unsafe_offset=sx_at + k], ws[unsafe_offset=wx_at + l])))
                ws[unsafe_offset=at + k * c + l] = dmul(c1, t)
    elif cov == MMW_COV_AR1 and m > 1:
        var c1 = ddiv(D64_ONE, dsub(D64_ONE, dmul(alpha, alpha)))
        for k in range(p):  # small-loop
            for l in range(0 if whole else k, c):  # small-loop
                ws[unsafe_offset=at + k * c + l] = dmul(c1, ws[unsafe_offset=at + k * c + l])
    for k in range(p):  # small-loop
        for l in range(0 if whole else k, p):  # small-loop
            var v = ws[unsafe_offset=at + k * c + l]
            acc[unsafe_offset=aat + k * p + l] = dadd(acc[unsafe_offset=aat + k * p + l], v)
            if l != k and not whole:
                acc[unsafe_offset=aat + l * p + k] = dadd(acc[unsafe_offset=aat + l * p + k], v)
        acc[unsafe_offset=aat + p * p + k] = dadd(acc[unsafe_offset=aat + p * p + k], ws[unsafe_offset=at + k * c + p])
    if meat:
        var mat = aat + p * p + p
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                var v = dmul(ws[unsafe_offset=at + k * c + p], ws[unsafe_offset=at + l * c + p])
                acc[unsafe_offset=mat + k * p + l] = dadd(acc[unsafe_offset=mat + k * p + l], v)
                if l != k:
                    acc[unsafe_offset=mat + l * p + k] = dadd(acc[unsafe_offset=mat + l * p + k], v)


@always_inline
def gee_group_body_w[START: Bool = False](family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int, r0: Int, r1: Int,
                                          beta: WP, meat: Bool, ws: WP, wat: Int, acc: WP, aat: Int):
    """One group's B (p x p), u (p) and, when `meat`, u u' added into acc[aat]: B, then u, then u u' (`START`: of THE
    START's step). The workspace at ws[wat] is `gee_work_width` words. A fit whose groups are long or many rows a leaf takes the blocks instead
    (mixedmodels/blocks.mojo THE RULE)."""
    var c = p + 1
    var sx_at = wat + p * c
    var cur_at = sx_at + c
    var prv_at = cur_at + c
    for k in range(p * c + c):  # small-loop
        ws[unsafe_offset=wat + k] = D64_ZERO
    var interior = dadd(D64_ONE, dmul(alpha, alpha))
    for j in range(r0, r1):  # the group's rows, in order
        comptime if START:
            gee_start_row_w(family, y, x, off, p, beta, j, ws, cur_at)
        else:
            gee_scaled_row_w(family, y, x, off, p, beta, j, ws, cur_at)
        var d = gee_diagonal_w(cov, interior, j, r0, r1)
        var beside = cov == MMW_COV_AR1 and j > r0
        for k in range(p):  # small-loop(the upper triangle and u)
            var sk = ws[unsafe_offset=cur_at + k]
            var ck = dmul(d, sk)
            if beside:  # read once a line, never by each of its words
                for l in range(k, c):  # small-loop
                    var v = dadd(ws[unsafe_offset=wat + k * c + l], dmul(ck, ws[unsafe_offset=cur_at + l]))
                    ws[unsafe_offset=wat + k * c + l] = gee_beside_w(v, alpha, ws[unsafe_offset=prv_at + k],
                                                                     ws[unsafe_offset=cur_at + l], sk, ws[unsafe_offset=prv_at + l])
            else:
                for l in range(k, c):  # small-loop
                    ws[unsafe_offset=wat + k * c + l] = dadd(ws[unsafe_offset=wat + k * c + l], dmul(ck, ws[unsafe_offset=cur_at + l]))
        if cov == MMW_COV_EXCHANGEABLE:
            for k in range(c):  # small-loop
                ws[unsafe_offset=sx_at + k] = dadd(ws[unsafe_offset=sx_at + k], ws[unsafe_offset=cur_at + k])
        if cov == MMW_COV_AR1:
            for k in range(c):  # small-loop
                ws[unsafe_offset=prv_at + k] = ws[unsafe_offset=cur_at + k]
    gee_close_w(cov, alpha, p, r1 - r0, False, meat, ws, wat, acc, aat)


# ---------------------------------------------------------------- one leaf, one tree pair


@always_inline
def gee_resid_leaf_w(leaf: Int, g_count: Int, family: Int, cov: Int, y: WP, x: WP, off: WP, p: Int, starts: SP,
                     beta: WP, parts: WP):
    """Leaf `leaf`'s partial (3 words at parts[3 leaf]): zeroed, then its groups in ascending order."""
    var at = leaf * 3
    for k in range(3):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        gee_resid_body_w(family, cov, y, x, off, p, Int(starts[unsafe_offset=g]), Int(starts[unsafe_offset=g + 1]), beta, parts, at)


@always_inline
def gee_full_leaf_w[START: Bool = False](leaf: Int, g_count: Int, family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP,
                                         p: Int, starts: SP, beta: WP, meat: Bool, ws: WP, parts: WP, width: Int):
    """Leaf `leaf`'s partial (`width` words at parts[width leaf]): zeroed, then its groups in ascending order; its
    workspace is ws[leaf gee_work_width]."""
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var wsize = gee_work_width(p)
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        gee_group_body_w[START](family, cov, alpha, y, x, off, p, Int(starts[unsafe_offset=g]),
                                Int(starts[unsafe_offset=g + 1]), beta, meat, ws, leaf * wsize, parts, at)


@always_inline
def mmw_tree_pair(parts: WP, width: Int, a_leaf: Int, b_leaf: Int):
    """One pair of the fixed pairwise tree (mm_tree_fold): leaf a += leaf b, word by word."""
    var a = a_leaf * width
    var b = b_leaf * width
    for j in range(width):  # small-loop(the partial's words)
        parts[unsafe_offset=a + j] = dadd(parts[unsafe_offset=a + j], parts[unsafe_offset=b + j])


def mmw_tree_fold_host(parts: WP, leaves: Int, width: Int):
    """The tree on the host: at stride s = 1, 2, 4, ..., leaf i (a multiple of 2 s) adds leaf i + s. The device runs
    the same pairs, one launch per level (mixedmodels/gee_device.mojo)."""
    var stride = 1
    while stride < leaves:  # driver-loop: over the levels of the fixed tree
        var i = 0
        while i + stride < leaves:  # small-loop(the pairs of this level)
            mmw_tree_pair(parts, width, i, i + stride)
            i += 2 * stride
        stride *= 2


# ---------------------------------------------------------------- small dense algebra (row-major, one thread)


@always_inline
def mmw_chol(a: WP, at: Int, n: Int) -> Bool:
    """The lower Cholesky factor in place (cholesky/chol_cell.mojo `chol_factor_d64`: the upper triangle is zeroed); False
    when a pivot is not > 0 (PINNED, on the pivot word)."""
    return chol_factor_d64(a, at, at, n) == 0


@always_inline
def mmw_lsolve(l: WP, lat: Int, n: Int, b: WP, bat: Int):
    """b <- L^-1 b."""
    chol_forward_d64(l, lat, n, b, bat, 1, bat, 1)


@always_inline
def mmw_ltsolve(l: WP, lat: Int, n: Int, b: WP, bat: Int):
    """b <- L^-T b."""
    chol_backward_d64(l, lat, n, b, bat, 1, bat, 1)


# ---------------------------------------------------------------- the per-iteration steps (one thread)


@always_inline
def gee_alpha_w(sums: WP, n: Int, ddof: Int, cov: Int, max_size: Int, state: WP):
    """gee_alpha: the working correlation's parameter from the residual sums into state[GEE_ST_ALPHA] (clamps
    PINNED; a zero or negative denominator, or a non-positive phi, gives 0). AR(1): lag1 / lag0 of the grouped
    means (gee_resid_body_w), statsmodels `Autoregressive(grid=True)`; ddof does not enter."""
    var a: D64
    if cov == MMW_COV_AR1:
        if not dgt(sums[unsafe_offset=2], D64_ZERO):
            state[unsafe_offset=GEE_ST_ALPHA] = D64_ZERO
            return
        a = ddiv(sums[unsafe_offset=1], sums[unsafe_offset=2])
    else:
        var phi = ddiv(sums[unsafe_offset=0], dfrom_int(n - ddof))
        var denom = dsub(sums[unsafe_offset=2], dfrom_int(ddof))
        if not dgt(denom, D64_ZERO) or not dgt(phi, D64_ZERO):
            state[unsafe_offset=GEE_ST_ALPHA] = D64_ZERO
            return
        a = ddiv(ddiv(sums[unsafe_offset=1], phi), denom)
    if disnan(a):
        state[unsafe_offset=GEE_ST_ALPHA] = D64_ZERO
        return
    var hi = MMW_ALPHA_HI
    var lo = dneg(MMW_ALPHA_HI)
    if cov == MMW_COV_EXCHANGEABLE:
        lo = dadd(ddiv(dneg(D64_ONE), dfrom_int(max_size - 1)), MMW_ALPHA_GAP) if max_size > 1 else dneg(MMW_ALPHA_HI)
    if dgt(a, hi):
        a = hi
    if dlt(a, lo):
        a = lo
    state[unsafe_offset=GEE_ST_ALPHA] = a


@always_inline
def gee_step_w(tot: WP, p: Int, beta: WP, work: WP, ctol: D64, state: WP):
    """One scoring step: the score norm of u = tot[p p ..], then beta += (sum B)^-1 u by the Cholesky factor of B =
    tot[0 .. p p] (work: p p + p words). state: the score norm, converged = (norm < ctol, PINNED strict on the
    word), singular (beta untouched)."""
    var norm2 = D64_ZERO
    for k in range(p):  # small-loop
        var u = tot[unsafe_offset=p * p + k]
        norm2 = dadd(norm2, dmul(u, u))
        work[unsafe_offset=p * p + k] = u
    for k in range(p * p):  # small-loop
        work[unsafe_offset=k] = tot[unsafe_offset=k]
    if not mmw_chol(work, 0, p):
        state[unsafe_offset=GEE_ST_SINGULAR] = D64_ONE
        return
    mmw_lsolve(work, 0, p, work, p * p)
    mmw_ltsolve(work, 0, p, work, p * p)
    for k in range(p):  # small-loop
        beta[unsafe_offset=k] = dadd(beta[unsafe_offset=k], work[unsafe_offset=p * p + k])
    var score = dsqrt(norm2)
    state[unsafe_offset=GEE_ST_SCORE] = score
    state[unsafe_offset=GEE_ST_CONVERGED] = D64_ONE if dlt(score, ctol) else D64_ZERO


@always_inline
def gee_final_w(last: WP, sums: WP, p: Int, n: Int, ddof: Int, family: Int, scaling: D64, work: WP, robust: WP,
                naive: WP, scale_out: WP, state: WP):
    """The covariances at the final point (gee_fit's tail): binv = (sum B)^-1 (Cholesky, one solve per unit vector,
    the lower triangle computed then mirrored), naive = scaling scale binv, robust = scaling binv M binv ((binv M)
    first, each sum ascending, then the lower triangle copied up); scale_out[0] is the reported scale (phi for the
    Gaussian family, else 1; one NaN word). work: 3 p p + p words. Singular: state[GEE_ST_SINGULAR]."""
    var f_at = 0
    var inv_at = p * p
    var left_at = 2 * p * p
    var col_at = 3 * p * p
    for k in range(p * p):  # small-loop
        work[unsafe_offset=f_at + k] = last[unsafe_offset=k]
    if not mmw_chol(work, f_at, p):
        state[unsafe_offset=GEE_ST_SINGULAR] = D64_ONE
        return
    for j in range(p):  # small-loop(columns of the inverse)
        for i in range(p):  # small-loop
            work[unsafe_offset=col_at + i] = D64_ONE if i == j else D64_ZERO
        mmw_lsolve(work, f_at, p, work, col_at)
        mmw_ltsolve(work, f_at, p, work, col_at)
        for i in range(j, p):  # small-loop(the lower triangle of column j)
            work[unsafe_offset=inv_at + i * p + j] = work[unsafe_offset=col_at + i]
    for i in range(p):  # small-loop(mirror)
        for j in range(i + 1, p):  # small-loop
            work[unsafe_offset=inv_at + i * p + j] = work[unsafe_offset=inv_at + j * p + i]
    var phi = ddiv(sums[unsafe_offset=0], dfrom_int(n - ddof))
    var scale = phi if family == MMW_FAMILY_GAUSSIAN else D64_ONE
    var mat = p * p + p
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(work[unsafe_offset=inv_at + i * p + k], last[unsafe_offset=mat + k * p + j]))
            work[unsafe_offset=left_at + i * p + j] = s
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(work[unsafe_offset=left_at + i * p + k], work[unsafe_offset=inv_at + k * p + j]))
            robust[unsafe_offset=i * p + j] = dmul(scaling, s)
            naive[unsafe_offset=i * p + j] = dmul(scaling, dmul(scale, work[unsafe_offset=inv_at + i * p + j]))
    for i in range(p):  # small-loop
        for j in range(i + 1, p):  # small-loop
            robust[unsafe_offset=i * p + j] = robust[unsafe_offset=j * p + i]
    scale_out[unsafe_offset=0] = dcanon(scale)


@always_inline
def gee_row_w(i: Int, family: Int, x: WP, off: WP, y: WP, p: Int, beta: WP, mu: WP, resid: WP):
    """Row i's mean g^-1(x_i . beta + off_i) and residual y_i - mu_i (input order; mm_means, mm_resid)."""
    var m = mmw_mean(family, dadd(mmw_dot(x, i * p, beta, 0, p), off[unsafe_offset=i]))
    mu[unsafe_offset=i] = m
    resid[unsafe_offset=i] = dsub(y[unsafe_offset=i], m)
