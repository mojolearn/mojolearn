# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S HOST ORACLES (pass 2, lane/algos-cluster): every seam of
`x_cluster/bodies.mojo` restated as plain host loops written from the
reference, NOT by calling the bodies, plus the UNPINNED spelling of each seam
(the alternative a separating fixture must tell apart). Each function names
its DEVIATION (IDENTITY_PATHS.md rows 110-119)."""
from std.math import fma, sqrt

from checks.numerics import ftz, identical_cos, identical_div, identical_exp, identical_log, identical_mul, identical_pow, identical_sqrt
from x_cluster.bodies import IDN_BGMM_NK_LEVELS, SplitMix64
from mixture.nk_order import gmm_nk_fold_levels
from x_cluster.host.moments_gemm import gemm_fold_cov, gemm_fold_means
from x_decomp.ff import FF, ff_add, ff_div, ff_mul, ff_neg, ff_sqrt, ff_sub


# DEVIATION 5100 (fold order) and 5101 (contraction): squared distance
def oracle_sqdist(a: List[Float32], na: Int, b: List[Float32], nb: Int, d: Int, order: Int = 0) -> List[Float32]:
    """order 0: the body's spelling (ascending, one fused multiply-add per term: distance_cells.mojo, lane w530-t3);
    1: descending;
    2: the product rounded before the add (the spelling the lane had before lane w530-t3)."""
    var out = List[Float32](capacity=na * nb)
    for i in range(na):
        for j in range(nb):
            var acc = Float32(0)
            for q in range(d):
                var f = d - 1 - q if order == 1 else q
                var t = ftz(ftz(a[i * d + f]) - ftz(b[j * d + f]))
                if order == 2:
                    acc = ftz(acc + ftz(identical_mul(t, t)))
                else:
                    acc = ftz(fma(t, t, acc))
            out.append(acc)
    return out^


# DEVIATION 5102: argmin tie, the lowest index
def oracle_nearest(dist: List[Float32], na: Int, nb: Int, highest: Bool = False) -> List[Int32]:
    var out = List[Int32](capacity=na)
    for i in range(na):
        var bi = 0
        for j in range(1, nb):
            var v = dist[i * nb + j]
            if v < dist[i * nb + bi] or (highest and v == dist[i * nb + bi]):
                bi = j
        out.append(Int32(bi))
    return out^


# DEVIATION 5103: the row order statistic, by sorting
def oracle_kth(m: List[Float32], n_rows: Int, n_cols: Int, k: Int) -> List[Float32]:
    var out = List[Float32](capacity=n_rows)
    for r in range(n_rows):
        var row = List[Float32](capacity=n_cols)
        for j in range(n_cols):
            var v = m[r * n_cols + j]
            row.append(Float32(0) if v == Float32(0) else v)
        for a in range(1, n_cols):
            var b = a
            while b > 0 and row[b - 1] > row[b]:
                var t = row[b - 1]
                row[b - 1] = row[b]
                row[b] = t
                b -= 1
        out.append(row[k - 1])
    return out^


# DEVIATION 5104: the mean-shift fold (rows ascending, one quotient)
def oracle_meanshift(
    x: List[Float32], n: Int, d: Int, bw: Float32, stop: Float32, max_iter: Int, seeds: List[Float32], ns: Int,
    reverse: Bool = False,
) -> List[Float32]:
    var out = List[Float32](capacity=ns * d)
    for s in range(ns):
        var c = List[Float32](capacity=d)
        for f in range(d):
            c.append(seeds[s * d + f])
        var completed = 0
        while True:
            var acc = List[Float32](length=d, fill=Float32(0))
            var within = 0
            for q in range(n):
                var p = n - 1 - q if reverse else q
                var dd = Float32(0)
                for f in range(d):
                    var t = ftz(ftz(c[f]) - ftz(x[p * d + f]))
                    dd = ftz(fma(t, t, dd))  # lane w530-t3: the shared body's fused step
                if dd <= bw * bw:  # lane w1032: within the bandwidth by the squares
                    within += 1
                    for f in range(d):
                        acc[f] = ftz(acc[f] + ftz(x[p * d + f]))
            if within == 0:
                break
            var sh = Float32(0)
            for f in range(d):
                var m = ftz(identical_div(acc[f], Float32(within)))
                var t = ftz(m - ftz(c[f]))
                sh = ftz(fma(t, t, sh))
                c[f] = m
            if identical_sqrt(sh) <= stop or completed == max_iter:
                break
            completed += 1
        for f in range(d):
            out.append(c[f])
    return out^


# DEVIATION 5105 (damping contraction) and 5106 (availability column fold)
def oracle_ap_step(
    s_m: List[Float32], mut a_m: List[Float32], mut r_m: List[Float32], n: Int, damping: Float32, alt: Int = 0
):
    """One sklearn iteration. alt 1: the damping as one fused multiply-add;
    alt 2: the availability column sums descending."""
    var om = ftz(Float32(1) - damping)
    for i in range(n):
        var first = Float32(0)
        var arg = 0
        for k in range(n):
            var v = ftz(a_m[i * n + k] + s_m[i * n + k])
            if k == 0 or v > first:
                first = v
                arg = k
        var second = Float32(0)
        var have = False
        for k in range(n):
            if k == arg:
                continue
            var v = ftz(a_m[i * n + k] + s_m[i * n + k])
            if not have or v > second:
                second = v
                have = True
        for k in range(n):
            var new = ftz(s_m[i * n + k] - (second if k == arg else first))
            if alt == 1:
                r_m[i * n + k] = ftz(fma(r_m[i * n + k], damping, ftz(identical_mul(new, om))))
            else:
                r_m[i * n + k] = ftz(ftz(identical_mul(r_m[i * n + k], damping)) + ftz(identical_mul(new, om)))
    for k in range(n):
        var col = Float32(0)
        for q in range(n):
            var i = n - 1 - q if alt == 2 else q
            var v = r_m[i * n + k]
            col = ftz(col + (v if (i == k or v > Float32(0)) else Float32(0)))
        for i in range(n):
            var v = r_m[i * n + k]
            var rp = v if (i == k or v > Float32(0)) else Float32(0)
            var new = ftz(col - rp)
            if i != k and new > Float32(0):
                new = Float32(0)
            a_m[i * n + k] = ftz(ftz(identical_mul(a_m[i * n + k], damping)) + ftz(identical_mul(new, om)))


# DEVIATION 5107: the bisecting tree descent, the left child on a tie
def oracle_descend(x: List[Float32], n: Int, d: Int, centers: List[Float32], nodes: List[Int32], right_on_tie: Bool = False) -> List[Int32]:
    var out = List[Int32](capacity=n)
    for i in range(n):
        var node = 0
        while nodes[node * 3] >= 0:
            var l = Int(nodes[node * 3])
            var r = Int(nodes[node * 3 + 1])
            var dl = Float32(0)
            var dr = Float32(0)
            for f in range(d):
                var tl = ftz(ftz(x[i * d + f]) - ftz(centers[l * d + f]))
                var tr = ftz(ftz(x[i * d + f]) - ftz(centers[r * d + f]))
                dl = ftz(dl + ftz(identical_mul(tl, tl)))
                dr = ftz(dr + ftz(identical_mul(tr, tr)))
            node = r if (dr < dl or (right_on_tie and dr == dl)) else l
        out.append(nodes[node * 3 + 2])
    return out^


# DEVIATION 5108: the Mahalanobis fold (j, then a ascending, pinned products)
def oracle_gauss_q(
    x: List[Float32], n: Int, d: Int, means: List[Float32], pchol: List[Float32], kc: Int, alt: Bool = False,
    descending: Bool = False,
) -> List[Float32]:
    """alt: sklearn's `X @ P - mu @ P` spelling instead of the difference
    first; descending: the inner fold over `a` walked from `j` down."""
    var out = List[Float32](capacity=n * kc)
    for i in range(n):
        for k in range(kc):
            var acc = Float32(0)
            for j in range(d):
                var y = Float32(0)
                if alt:
                    var yx = Float32(0)
                    var ym = Float32(0)
                    for a in range(j + 1):
                        var p = pchol[k * d * d + a * d + j]
                        yx = ftz(yx + ftz(identical_mul(ftz(x[i * d + a]), p)))
                        ym = ftz(ym + ftz(identical_mul(ftz(means[k * d + a]), p)))
                    y = ftz(yx - ym)
                else:
                    for aa in range(j + 1):
                        var a = j - aa if descending else aa
                        var diff = ftz(ftz(x[i * d + a]) - ftz(means[k * d + a]))
                        y = ftz(y + ftz(identical_mul(diff, pchol[k * d * d + a * d + j])))
                acc = ftz(acc + ftz(identical_mul(y, y)))
            out.append(acc)
    return out^


# DEVIATION 5109: the E-step log-sum-exp (row max, ascending exp sum, portable exp/log)
def oracle_resp(q: List[Float32], c: List[Float32], n: Int, kc: Int, descending: Bool = False) -> List[Float32]:
    var out = List[Float32](length=n * kc, fill=Float32(0))
    for i in range(n):
        var mx = Float32(0)
        for k in range(kc):
            var v = ftz(c[k] - ftz(identical_mul(Float32(0.5), q[i * kc + k])))
            out[i * kc + k] = v
            if k == 0 or v > mx:
                mx = v
        var s = Float32(0)
        for t in range(kc):
            var k = kc - 1 - t if descending else t
            s = ftz(s + ftz(identical_exp(ftz(out[i * kc + k] - mx))))
        var lse = ftz(mx + ftz(identical_log(s)))
        for k in range(kc):
            out[i * kc + k] = ftz(out[i * kc + k] - lse)
    return out^


# DEVIATION 5109 (second half): the M-step moment folds, rows ascending
def oracle_moments(
    resp: List[Float32], x: List[Float32], n: Int, d: Int, kc: Int, reg: Float32, chain: Bool = False
) -> List[Float32]:
    """nk (kc), then means (kc x d), then cov (kc x d x d), concatenated.

    DEVIATION 5110 (revised 2026-09-29): nk is the rows-ascending chain; the
    means and covariances fold the sample axis through the identical GEMM
    (`x_cluster/host/moments_gemm.mojo`). `chain=True` is the RETIRED
    spelling, one rows-ascending float32 chain per cell: the alternative the
    check's fixture must separate from."""
    var nk = List[Float32](capacity=kc)
    for k in range(kc):
        var acc = Float32(0)
        # fam2-cluster: the chunked levels of `bodies.IDN_BGMM_NK_LEVELS`
        # (the retired `chain=True` spelling keeps the one chain)
        comptime if IDN_BGMM_NK_LEVELS:
            if chain:
                for i in range(n):
                    acc = ftz(acc + resp[i * kc + k])
            else:
                var col = List[Float32](capacity=n)
                for i in range(n):
                    col.append(resp[i * kc + k])
                acc = gmm_nk_fold_levels(col)
        else:
            for i in range(n):
                acc = ftz(acc + resp[i * kc + k])
        nk.append(ftz(acc + Float32(1.1920929e-06)))
    if not chain:
        var gm = gemm_fold_means(resp, x, nk, n, d, kc)
        var gc = gemm_fold_cov(resp, x, gm, nk, n, d, kc, reg)
        var o = nk.copy()
        for v in gm:
            o.append(v)
        for v in gc:
            o.append(v)
        return o^
    var means = List[Float32](capacity=kc * d)
    for k in range(kc):
        for a in range(d):
            var acc = Float32(0)
            for i in range(n):
                acc = ftz(acc + ftz(identical_mul(resp[i * kc + k], ftz(x[i * d + a]))))
            means.append(ftz(identical_div(acc, nk[k])))
    var out = nk.copy()
    for v in means:
        out.append(v)
    for k in range(kc):
        for a in range(d):
            for b in range(d):
                var acc = Float32(0)
                for i in range(n):
                    var da = ftz(ftz(x[i * d + a]) - means[k * d + a])
                    var db = ftz(ftz(x[i * d + b]) - means[k * d + b])
                    acc = ftz(acc + ftz(identical_mul(resp[i * kc + k], ftz(identical_mul(da, db)))))
                var v = ftz(identical_div(acc, nk[k]))
                if a == b:
                    v = ftz(v + reg)
                out.append(v)
    return out^


# DEVIATION 5111: the non-euclidean metrics (OPTICS's metric option); lane w530-t3: restated from the reference as
# neighbors/impl/distance/detail/distance_cells.mojo now computes them (the products of cosine folded by fused
# multiply-adds, the [0, 2] clip of SciPy / scikit-learn, no clamp of the other metrics)
def oracle_pdist(
    a: List[Float32], na: Int, b: List[Float32], nb: Int, d: Int, metric: Int, p: Float32, descending: Bool = False
) -> List[Float32]:
    """metric 1 manhattan, 2 chebyshev, 3 minkowski p, 4 cosine; each fold
    over the features ascending (descending: the unpinned order)."""
    var out = List[Float32](capacity=na * nb)
    for i in range(na):
        for j in range(nb):
            var v = Float32(0)
            var dot = Float32(0)
            var n1 = Float32(0)
            var n2 = Float32(0)
            for q in range(d):
                var f = d - 1 - q if descending else q
                var x = ftz(a[i * d + f])
                var y = ftz(b[j * d + f])
                var t = abs(ftz(x - y))
                if metric == 1:
                    v = ftz(v + t)
                elif metric == 2:
                    if t > v:
                        v = t
                elif metric == 3:
                    v = ftz(v + ftz(identical_pow(t, p)))
                else:
                    dot = ftz(fma(x, y, dot))
                    n1 = ftz(fma(x, x, n1))
                    n2 = ftz(fma(y, y, n2))
            if metric == 3:
                v = ftz(identical_pow(v, ftz(identical_div(Float32(1), p))))
            elif metric == 4:
                var nx = ftz(identical_sqrt(n1))
                var ny = ftz(identical_sqrt(n2))
                if nx == Float32(0) or ny == Float32(0):
                    v = Float32(1)
                else:
                    v = ftz(Float32(1) - ftz(identical_div(dot, ftz(identical_mul(nx, ny)))))
                    if v < Float32(0):
                        v = Float32(0)
                    if v > Float32(2):
                        v = Float32(2)
            out.append(v)
    return out^


# DEVIATIONS 5117 (the Lance-Williams update) and 5118 (the merge order):
# agglomerative linkage by the textbook O(n^3) loop
def oracle_agglo(
    dist: List[Float32], n: Int, linkage: Int, adj_in: List[Bool], n_merges: Int,
    mut children: List[Int32], mut merged: List[Float32],
    scipy_spelling: Bool = False, last_on_tie: Bool = False,
):
    """`dist` n x n (SQUARED for ward, linkage 0; 1 complete, 2 average,
    3 single; lane w530-t9: 4 weighted, 5 centroid and 6 median, SQUARED for
    5 and 6, unconstrained only); `adj_in` empty (every pair) or an n x n CONNECTED edge mask.
    Each step scans EVERY live pair i < j in row-major order and takes the
    first strictly lowest (last_on_tie: the last of the lowest). The update
    as scikit-learn / scipy define it, in Float32 on every column (the
    product since 11a15b7512, 2026-10-02: the merge loop runs on the device,
    which has no binary64 on Apple; restated here 2026-11-19, the Float64
    form this oracle held until then was never the device's and the first
    GPU run of agglo_check showed it, 4 ward cells): every product, sum and
    quotient its own Float32 rounding, flushed; the sizes are cluster counts,
    exact in Float32. ward (a - b) as ((na+nk) dak + (nb+nk) dbk - nk dab) /
    (na+nb+nk), the three products summed left to right, minus last, one
    quotient (scipy_spelling: scipy's `_ward`, each term times the
    reciprocal t = 1 / (na+nb+nk), which rounds differently); average
    (na dak + nb dbk) / (na + nb) (scipy_spelling: na/(na+nb) dak +
    nb/(na+nb) dbk)."""
    var d = dist.copy()
    var constrained = len(adj_in) > 0
    var adj = adj_in.copy()
    var live = List[Bool](length=n, fill=True)
    var size = List[Float32](length=n, fill=Float32(1))
    var node = List[Int](capacity=n)
    for i in range(n):
        node.append(i)
    children = List[Int32]()
    merged = List[Float32]()
    for step in range(n_merges):
        var ba = -1
        var bb = -1
        for i in range(n):
            if not live[i]:
                continue
            for j in range(i + 1, n):
                if not live[j] or (constrained and not adj[i * n + j]):
                    continue
                var v = d[i * n + j]
                if ba < 0 or v < d[ba * n + bb] or (last_on_tie and v == d[ba * n + bb]):
                    ba = i
                    bb = j
        var dab = d[ba * n + bb]
        children.append(Int32(min(node[ba], node[bb])))
        children.append(Int32(max(node[ba], node[bb])))
        merged.append(identical_sqrt(dab) if (linkage == 0 or linkage == 5 or linkage == 6) else dab)
        var na = size[ba]
        var nb = size[bb]
        for k in range(n):
            if not live[k] or k == ba or k == bb:
                continue
            var ha = not constrained or adj[ba * n + k]
            var hb = not constrained or adj[bb * n + k]
            var dak = ftz(d[ba * n + k])
            var dbk = ftz(d[bb * n + k])
            var nk = size[k]
            var v: Float32
            if linkage == 0:
                var w: Float32
                if scipy_spelling:
                    var t = ftz(identical_div(Float32(1), ftz(ftz(na + nb) + nk)))
                    var q1 = ftz(identical_mul(ftz(identical_mul(ftz(na + nk), t)), dak))
                    var q2 = ftz(identical_mul(ftz(identical_mul(ftz(nb + nk), t)), dbk))
                    var q3 = ftz(identical_mul(ftz(identical_mul(nk, t)), ftz(dab)))
                    w = ftz(ftz(q1 + q2) - q3)
                else:
                    var p1 = ftz(identical_mul(ftz(na + nk), dak))
                    var p2 = ftz(identical_mul(ftz(nb + nk), dbk))
                    var p3 = ftz(identical_mul(nk, ftz(dab)))
                    w = ftz(identical_div(ftz(ftz(p1 + p2) - p3), ftz(ftz(na + nb) + nk)))
                v = w if w > Float32(0) else Float32(0)
            elif linkage == 5:
                # lane w530-t9: centroid on SQUARED dissimilarities, SciPy's `_centroid` squared out:
                # ((na dak + nb dbk) - na nb dab / (na + nb)) / (na + nb), `_centroid`'s radicand in its order of
                # operations, written out here from the definition (audit w530-t9a: was the two-quotient form)
                var s5 = ftz(na + nb)
                var u1 = ftz(identical_mul(na, dak))
                var u2 = ftz(identical_mul(nb, dbk))
                var nab = ftz(identical_mul(na, nb))
                var q2 = ftz(identical_div(ftz(identical_mul(nab, ftz(dab))), s5))
                var w5 = ftz(identical_div(ftz(ftz(u1 + u2) - q2), s5))
                v = w5 if w5 > Float32(0) else Float32(0)
            elif linkage == 6:
                # lane w530-t9: median on SQUARED dissimilarities, SciPy's `_median` squared out: (dak + dbk) / 2 - dab / 4
                var w6 = ftz(ftz(identical_mul(ftz(dak + dbk), Float32(0.5))) - ftz(identical_mul(ftz(dab), Float32(0.25))))
                v = w6 if w6 > Float32(0) else Float32(0)
            elif not (ha or hb):
                continue
            elif not hb:
                v = d[ba * n + k]
            elif not ha:
                v = d[bb * n + k]
            elif linkage == 4:
                # lane w530-t9: weighted (WPGMA), SciPy's `_weighted`: (dak + dbk) / 2
                v = ftz(identical_mul(ftz(dak + dbk), Float32(0.5)))
            elif linkage == 1:
                v = max(d[ba * n + k], d[bb * n + k])
            elif linkage == 3:
                v = min(d[ba * n + k], d[bb * n + k])
            elif scipy_spelling:
                var sab = ftz(na + nb)
                var r1 = ftz(identical_mul(ftz(identical_div(na, sab)), dak))
                var r2 = ftz(identical_mul(ftz(identical_div(nb, sab)), dbk))
                v = ftz(r1 + r2)
            else:
                var s1 = ftz(identical_mul(na, dak))
                var s2 = ftz(identical_mul(nb, dbk))
                v = ftz(identical_div(ftz(s1 + s2), ftz(na + nb)))
            d[ba * n + k] = v
            d[k * n + ba] = v
            if constrained and (ha or hb):
                adj[ba * n + k] = True
                adj[k * n + ba] = True
        live[bb] = False
        size[ba] = na + nb
        node[ba] = n + step


# ---------------------------------------------------------------- DEVIATION 5119
# TOMBSTONE: the binary64 `oracle_jacobi_svd` (of x_cluster/spectral_assign.mojo's binary64 `jacobi_svd`) deleted
# 2026-11-09 by lane m3-linalg-and-housekeeping with its subject (cluster_qr moved to float-float); code recoverable at
# 0ce88411d3. Restore: git apply experiments/removed/CLUSTER_QR_BINARY64_HOST.patch


def oracle_df64_svd(
    a: List[FF], m: Int, mut u: List[FF], mut sv: List[FF], mut v: List[FF], reversed_fold: Bool = False
) raises:
    """x_cluster/spectral_df64.mojo's float-float one-sided Jacobi SVD
    (`_sd_svd_host`, `sdk_step_kernel`) restated for a full-rank a (m x m,
    row major): pairs (p < q) in row order, the three column sums folded
    rows ascending (descending with `reversed_fold`, the alternative the
    fixture must separate), a rotation skipped when gamma's hi word is 0 or
    |gamma| <= 2^-44 sqrt(alpha beta), zeta = (beta - alpha) / (2 gamma), t
    = sign(zeta) / (|zeta| + sqrt(1 + zeta^2)), c = 1 / sqrt(1 + t^2), s =
    c t; stop after a sweep that rotates nothing (cap 80). u = w / ||w||."""
    var w = a.copy()
    var zero = FF(Float32(0), Float32(0))
    var one = FF(Float32(1), Float32(0))
    var two = FF(Float32(2), Float32(0))
    v = List[FF](length=m * m, fill=zero)
    for i in range(m):
        v[i * m + i] = one

    def col(w: List[FF], m: Int, p: Int, q: Int, rev: Bool) -> FF:
        var s = FF(Float32(0), Float32(0))
        for rr in range(m):
            var r = m - 1 - rr if rev else rr
            s = ff_add(s, ff_mul(w[r * m + p], w[r * m + q]))
        return s

    def less(a: FF, b: FF) -> Bool:
        return a.hi < b.hi or (a.hi == b.hi and a.lo < b.lo)

    def absf(x: FF) -> FF:
        return ff_neg(x) if x.hi < Float32(0) else x

    for _sweep in range(80):
        var rotated = False
        for p in range(m - 1):
            for q in range(p + 1, m):
                var alpha = col(w, m, p, p, reversed_fold)
                var beta = col(w, m, q, q, reversed_fold)
                var gamma = col(w, m, p, q, reversed_fold)
                var ab = ff_mul(alpha, beta)
                var root = ff_sqrt(ab) if ab.hi > Float32(0) else FF(Float32(0), Float32(0))
                var bound = ff_mul(FF(Float32(5.684341886080802e-14), Float32(0)), root)
                if gamma.hi == Float32(0) or not less(bound, absf(gamma)):
                    continue
                rotated = True
                var zeta = ff_div(ff_sub(beta, alpha), ff_mul(two, gamma))
                var t = ff_div(one, ff_add(absf(zeta), ff_sqrt(ff_add(one, ff_mul(zeta, zeta)))))
                if zeta.hi < Float32(0):
                    t = ff_neg(t)
                var c = ff_div(one, ff_sqrt(ff_add(one, ff_mul(t, t))))
                var s = ff_mul(c, t)
                for r in range(m):
                    var wp = w[r * m + p]
                    var wq = w[r * m + q]
                    w[r * m + p] = ff_sub(ff_mul(c, wp), ff_mul(s, wq))
                    w[r * m + q] = ff_add(ff_mul(s, wp), ff_mul(c, wq))
                    var vp = v[r * m + p]
                    var vq = v[r * m + q]
                    v[r * m + p] = ff_sub(ff_mul(c, vp), ff_mul(s, vq))
                    v[r * m + q] = ff_add(ff_mul(s, vp), ff_mul(c, vq))
        if not rotated:
            break
    sv = List[FF](length=m, fill=zero)
    u = List[FF](length=m * m, fill=zero)
    for j in range(m):
        var nn = col(w, m, j, j, reversed_fold)
        if not (nn.hi > Float32(0)):
            raise Error("oracle_df64_svd: the fixture must be full rank")
        var nj = ff_sqrt(nn)
        sv[j] = nj
        for r in range(m):
            u[r * m + j] = ff_div(w[r * m + j], nj)


def oracle_ap_noise(s_in: List[Float32], seed: UInt64) -> List[Float32]:
    """DEVIATION 5122's oracle: the tie noise as the driver wrote it before
    5122, ONE sequential SplitMix64 stream in row-major order, each unit
    draw a Float64 (`SplitMix64.unit`) narrowed by `Float32(...)`, then the
    Box-Muller cosine branch and sklearn's update."""
    var s = s_in.copy()
    var rng = SplitMix64(seed)
    for t in range(len(s)):
        var u1 = Float32(1) - Float32(rng.unit())
        if u1 <= Float32(0):
            u1 = Float32(1.1754944e-38)
        var u2 = Float32(rng.unit())
        var rad = identical_sqrt(ftz(identical_mul(Float32(-2), identical_log(u1))))
        var ang = identical_mul(Float32(6.2831855), u2)
        var z = ftz(identical_mul(rad, identical_cos(ang)))
        var scale = ftz(ftz(identical_mul(Float32(1.1920929e-07), s[t])) + Float32(1.1754944e-36))
        s[t] = ftz(s[t] + ftz(identical_mul(scale, z)))
    return s^
