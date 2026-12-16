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
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_NAN, dadd, dsub, dmul, ddiv, dsqrt, dexp, dneg, dlt, dgt, dge,
    dcanon, dfrom_int, disnan,
)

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
        s = dadd(s, dmul(a[aat + k], b[bat + k]))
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
        return ddiv(D64_ONE, dadd(D64_ONE, dexp(dneg(e))))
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
        var eta = dadd(mmw_dot(x, j * p, beta, 0, p), off[j])
        var mu = mmw_mean(family, eta)
        var s = mmw_sqrt(mmw_variance(family, mu))
        var r = ddiv(dsub(y[j], mu), s)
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
            acc[aat] = dadd(acc[aat], ss)
            acc[aat + 1] = dadd(acc[aat + 1], ddiv(adj, dfrom_int(m - 1)))
            acc[aat + 2] = dadd(acc[aat + 2], ddiv(ss, dfrom_int(m)))
        else:
            acc[aat] = dadd(acc[aat], ss)
        return
    acc[aat] = dadd(acc[aat], ss)
    acc[aat + 1] = dadd(acc[aat + 1], pairs)
    acc[aat + 2] = dadd(acc[aat + 2], dfrom_int(count))


@always_inline
def gee_group_body_w(family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int, r0: Int, r1: Int, beta: WP,
                     meat: Bool, ws: WP, wat: Int, acc: WP, aat: Int):
    """One group's B (p x p), u (p) and, when `meat`, u u' added into acc[aat]: B, then u, then u u'. The workspace
    at ws[wat] holds B, u, the column sums, the current and the previous scaled row (p p + 4 p words)."""
    var b_at = wat
    var u_at = wat + p * p
    var sx_at = u_at + p
    var cur_at = sx_at + p
    var prv_at = cur_at + p
    for k in range(p * p):  # small-loop
        ws[b_at + k] = D64_ZERO
    for k in range(p):  # small-loop
        ws[u_at + k] = D64_ZERO
        ws[sx_at + k] = D64_ZERO
    var sr = D64_ZERO
    var prev_r = D64_ZERO
    var m = r1 - r0
    var interior = dadd(D64_ONE, dmul(alpha, alpha))
    for j in range(r0, r1):  # the group's rows, in order
        var eta = dadd(mmw_dot(x, j * p, beta, 0, p), off[j])
        var mu = mmw_mean(family, eta)
        var s = mmw_sqrt(mmw_variance(family, mu))
        var r = ddiv(dsub(y[j], mu), s)
        for k in range(p):  # small-loop
            ws[cur_at + k] = dmul(s, x[j * p + k])
        var d = D64_ONE
        if cov == MMW_COV_AR1 and j > r0 and j < r1 - 1:
            d = interior
        for k in range(p):  # small-loop(the upper triangle)
            var ck = dmul(d, ws[cur_at + k])
            for l in range(k, p):  # small-loop
                ws[b_at + k * p + l] = dadd(ws[b_at + k * p + l], dmul(ck, ws[cur_at + l]))
            ws[u_at + k] = dadd(ws[u_at + k], dmul(ck, r))
        if cov == MMW_COV_EXCHANGEABLE:
            for k in range(p):  # small-loop
                ws[sx_at + k] = dadd(ws[sx_at + k], ws[cur_at + k])
            sr = dadd(sr, r)
        if cov == MMW_COV_AR1 and j > r0:
            for k in range(p):  # small-loop
                for l in range(k, p):  # small-loop
                    var cross = dadd(dmul(ws[prv_at + k], ws[cur_at + l]), dmul(ws[cur_at + k], ws[prv_at + l]))
                    ws[b_at + k * p + l] = dsub(ws[b_at + k * p + l], dmul(alpha, cross))
                var cu = dadd(dmul(ws[prv_at + k], r), dmul(ws[cur_at + k], prev_r))
                ws[u_at + k] = dsub(ws[u_at + k], dmul(alpha, cu))
        for k in range(p):  # small-loop
            ws[prv_at + k] = ws[cur_at + k]
        prev_r = r
    if cov == MMW_COV_EXCHANGEABLE:
        var c1 = ddiv(D64_ONE, dsub(D64_ONE, alpha))
        var c = ddiv(alpha, dadd(dsub(D64_ONE, alpha), dmul(dfrom_int(m), alpha)))
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                var t = dsub(ws[b_at + k * p + l], dmul(c, dmul(ws[sx_at + k], ws[sx_at + l])))
                ws[b_at + k * p + l] = dmul(c1, t)
            ws[u_at + k] = dmul(c1, dsub(ws[u_at + k], dmul(c, dmul(ws[sx_at + k], sr))))
    elif cov == MMW_COV_AR1 and m > 1:
        var c1 = ddiv(D64_ONE, dsub(D64_ONE, dmul(alpha, alpha)))
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                ws[b_at + k * p + l] = dmul(c1, ws[b_at + k * p + l])
            ws[u_at + k] = dmul(c1, ws[u_at + k])
    for k in range(p):  # small-loop(add, the lower triangle mirrored)
        for l in range(k, p):  # small-loop
            var v = ws[b_at + k * p + l]
            acc[aat + k * p + l] = dadd(acc[aat + k * p + l], v)
            if l != k:
                acc[aat + l * p + k] = dadd(acc[aat + l * p + k], v)
        acc[aat + p * p + k] = dadd(acc[aat + p * p + k], ws[u_at + k])
    if meat:
        var mat = aat + p * p + p
        for k in range(p):  # small-loop
            for l in range(k, p):  # small-loop
                var v = dmul(ws[u_at + k], ws[u_at + l])
                acc[mat + k * p + l] = dadd(acc[mat + k * p + l], v)
                if l != k:
                    acc[mat + l * p + k] = dadd(acc[mat + l * p + k], v)


# ---------------------------------------------------------------- one leaf, one tree pair


@always_inline
def gee_resid_leaf_w(leaf: Int, g_count: Int, family: Int, cov: Int, y: WP, x: WP, off: WP, p: Int, starts: SP,
                     beta: WP, parts: WP):
    """Leaf `leaf`'s partial (3 words at parts[3 leaf]): zeroed, then its groups in ascending order."""
    var at = leaf * 3
    for k in range(3):  # small-loop
        parts[at + k] = D64_ZERO
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        gee_resid_body_w(family, cov, y, x, off, p, Int(starts[g]), Int(starts[g + 1]), beta, parts, at)


@always_inline
def gee_full_leaf_w(leaf: Int, g_count: Int, family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int,
                    starts: SP, beta: WP, meat: Bool, ws: WP, parts: WP, width: Int):
    """Leaf `leaf`'s partial (`width` words at parts[width leaf]): zeroed, then its groups in ascending order; its
    workspace is ws[leaf (p p + 4 p)]."""
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[at + k] = D64_ZERO
    var wsize = p * p + 4 * p
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        gee_group_body_w(family, cov, alpha, y, x, off, p, Int(starts[g]), Int(starts[g + 1]), beta, meat, ws,
                         leaf * wsize, parts, at)


@always_inline
def mmw_tree_pair(parts: WP, width: Int, a_leaf: Int, b_leaf: Int):
    """One pair of the fixed pairwise tree (mm_tree_fold): leaf a += leaf b, word by word."""
    var a = a_leaf * width
    var b = b_leaf * width
    for j in range(width):  # small-loop(the partial's words)
        parts[a + j] = dadd(parts[a + j], parts[b + j])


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
    """mm_chol: the lower Cholesky factor in place; False when a pivot is not > 0 (PINNED, on the pivot word)."""
    for j in range(n):  # small-loop(columns of the factor)
        var s = a[at + j * n + j]
        for k in range(j):  # small-loop
            s = dsub(s, dmul(a[at + j * n + k], a[at + j * n + k]))
        if not dgt(s, D64_ZERO):
            return False
        var root = dsqrt(s)
        a[at + j * n + j] = root
        for i in range(j + 1, n):  # small-loop
            var v = a[at + i * n + j]
            for k in range(j):  # small-loop
                v = dsub(v, dmul(a[at + i * n + k], a[at + j * n + k]))
            a[at + i * n + j] = ddiv(v, root)
        for i in range(j):  # small-loop(the upper triangle of column j)
            a[at + i * n + j] = D64_ZERO
    return True


@always_inline
def mmw_lsolve(l: WP, lat: Int, n: Int, b: WP, bat: Int):
    for i in range(n):  # small-loop
        var v = b[bat + i]
        for k in range(i):  # small-loop
            v = dsub(v, dmul(l[lat + i * n + k], b[bat + k]))
        b[bat + i] = ddiv(v, l[lat + i * n + i])


@always_inline
def mmw_ltsolve(l: WP, lat: Int, n: Int, b: WP, bat: Int):
    for ii in range(n):  # small-loop
        var i = n - 1 - ii
        var v = b[bat + i]
        for k in range(i + 1, n):  # small-loop
            v = dsub(v, dmul(l[lat + k * n + i], b[bat + k]))
        b[bat + i] = ddiv(v, l[lat + i * n + i])


# ---------------------------------------------------------------- the per-iteration steps (one thread)


@always_inline
def gee_alpha_w(sums: WP, n: Int, ddof: Int, cov: Int, max_size: Int, state: WP):
    """gee_alpha: the working correlation's parameter from the residual sums into state[GEE_ST_ALPHA] (clamps
    PINNED; a zero or negative denominator, or a non-positive phi, gives 0). AR(1): lag1 / lag0 of the grouped
    means (gee_resid_body_w), statsmodels `Autoregressive(grid=True)`; ddof does not enter."""
    var a: D64
    if cov == MMW_COV_AR1:
        if not dgt(sums[2], D64_ZERO):
            state[GEE_ST_ALPHA] = D64_ZERO
            return
        a = ddiv(sums[1], sums[2])
    else:
        var phi = ddiv(sums[0], dfrom_int(n - ddof))
        var denom = dsub(sums[2], dfrom_int(ddof))
        if not dgt(denom, D64_ZERO) or not dgt(phi, D64_ZERO):
            state[GEE_ST_ALPHA] = D64_ZERO
            return
        a = ddiv(ddiv(sums[1], phi), denom)
    if disnan(a):
        state[GEE_ST_ALPHA] = D64_ZERO
        return
    var hi = MMW_ALPHA_HI
    var lo = dneg(MMW_ALPHA_HI)
    if cov == MMW_COV_EXCHANGEABLE:
        lo = dadd(ddiv(dneg(D64_ONE), dfrom_int(max_size - 1)), MMW_ALPHA_GAP) if max_size > 1 else dneg(MMW_ALPHA_HI)
    if dgt(a, hi):
        a = hi
    if dlt(a, lo):
        a = lo
    state[GEE_ST_ALPHA] = a


@always_inline
def gee_step_w(tot: WP, p: Int, beta: WP, work: WP, ctol: D64, state: WP):
    """One scoring step: the score norm of u = tot[p p ..], then beta += (sum B)^-1 u by the Cholesky factor of B =
    tot[0 .. p p] (work: p p + p words). state: the score norm, converged = (norm < ctol, PINNED strict on the
    word), singular (beta untouched)."""
    var norm2 = D64_ZERO
    for k in range(p):  # small-loop
        var u = tot[p * p + k]
        norm2 = dadd(norm2, dmul(u, u))
        work[p * p + k] = u
    for k in range(p * p):  # small-loop
        work[k] = tot[k]
    if not mmw_chol(work, 0, p):
        state[GEE_ST_SINGULAR] = D64_ONE
        return
    mmw_lsolve(work, 0, p, work, p * p)
    mmw_ltsolve(work, 0, p, work, p * p)
    for k in range(p):  # small-loop
        beta[k] = dadd(beta[k], work[p * p + k])
    var score = dsqrt(norm2)
    state[GEE_ST_SCORE] = score
    state[GEE_ST_CONVERGED] = D64_ONE if dlt(score, ctol) else D64_ZERO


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
        work[f_at + k] = last[k]
    if not mmw_chol(work, f_at, p):
        state[GEE_ST_SINGULAR] = D64_ONE
        return
    for j in range(p):  # small-loop(columns of the inverse)
        for i in range(p):  # small-loop
            work[col_at + i] = D64_ONE if i == j else D64_ZERO
        mmw_lsolve(work, f_at, p, work, col_at)
        mmw_ltsolve(work, f_at, p, work, col_at)
        for i in range(j, p):  # small-loop(the lower triangle of column j)
            work[inv_at + i * p + j] = work[col_at + i]
    for i in range(p):  # small-loop(mirror)
        for j in range(i + 1, p):  # small-loop
            work[inv_at + i * p + j] = work[inv_at + j * p + i]
    var phi = ddiv(sums[0], dfrom_int(n - ddof))
    var scale = phi if family == MMW_FAMILY_GAUSSIAN else D64_ONE
    var mat = p * p + p
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(work[inv_at + i * p + k], last[mat + k * p + j]))
            work[left_at + i * p + j] = s
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(p):  # small-loop
                s = dadd(s, dmul(work[left_at + i * p + k], work[inv_at + k * p + j]))
            robust[i * p + j] = dmul(scaling, s)
            naive[i * p + j] = dmul(scaling, dmul(scale, work[inv_at + i * p + j]))
    for i in range(p):  # small-loop
        for j in range(i + 1, p):  # small-loop
            robust[i * p + j] = robust[j * p + i]
    scale_out[0] = dcanon(scale)


@always_inline
def gee_row_w(i: Int, family: Int, x: WP, off: WP, y: WP, p: Int, beta: WP, mu: WP, resid: WP):
    """Row i's mean g^-1(x_i . beta + off_i) and residual y_i - mu_i (input order; mm_means, mm_resid)."""
    var m = mmw_mean(family, dadd(mmw_dot(x, i * p, beta, 0, p), off[i]))
    mu[i] = m
    resid[i] = dsub(y[i], m)
