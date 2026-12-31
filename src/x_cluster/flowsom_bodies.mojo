# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FlowSOM's per-cell bodies (lane flowsom-1, 2026-11-29), ONE spelling each: the device kernels
(x_cluster/flowsom_kernels.mojo) and the host column (x_cluster/host/host_ops.mojo `fs_*`) both call them, so the
CPU and GPU columns give the same words by construction.

References: Van Gassen et al. 2015 (Cytometry A 87, 636), the FlowSOM R package (`SOM`, `som.c`, `BuildMST`,
`metaClustering_consensus`), the Python `flowsom` package (`SOMEstimator`, `ConsensusCluster`), and
ConsensusClusterPlus (Wilkerson and Hayes 2010).

Layouts (row-major float32 slots, int32 labels): X n x d; codes m x d (m = xdim * ydim, unit u at grid position
(u % xdim, u // xdim), R's `expand.grid(1:xdim, 1:ydim)` order); nhbr m x m; the code sums m x (d + 1) (the
feature sums, then the count); a consensus repetition h owns its sample idx[h, 0..ms), its positions pos[h, 0..m)
(-1 for a code not drawn), its dissimilarities dm[h] (ms x ms) and its labels lab[h, 0..ms).

Every fold runs its index ascending; every product, quotient, root and exp goes through the IDENTICAL seams
(checks/numerics.mojo) and every word through `ftz`. Every pick is the lowest value, the lowest index on a tie
(`order_key`, or a strict `<` scan in index order). A sum over the rows is a part body over the fixed chunks of
x_cluster/harmony_bodies.mojo (`hm_parts`, `hm_chunk`) and a fold body over the chunks (`hm_fold`).
"""
from core.splitmix64 import splitmix64_finalizer
from checks.numerics import ftz, identical_exp, identical_sqrt
from core.pinned_scalar import pk_a as _a, pk_m as _m, pk_q as _q, pk_s as _s  # the one flushed scalar operations
from x_cluster.bodies import FPtr, IPtr, lance_williams
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows, cityblock_rows, chebyshev_rows, cosine_rows  # lane w530-t3
from x_cluster.post_bodies import KEY_NONE, order_key
from std.memory import bitcast
from hierarchy.checks.edge_order import weight_order_key, edge_lo, edge_hi  # lane w530-t7: THE MST order
from x_cluster.harmony_bodies import hm_chunk, hm_fold, hm_parts

# R FlowSOM's `distf` codes
comptime FS_MANHATTAN = 1
comptime FS_EUCLIDEAN = 2
comptime FS_CHEBYSHEV = 3
comptime FS_COSINE = 4
#: power iterations of each principal axis of the PCA initialization (a fixed count: the same words on every column)
comptime FS_PCA_ITERS = 200
#: the PCA grid spans this many standard deviations on each side of the mean, along each of the two axes
comptime FS_PCA_SPREAD = 2.0


@always_inline
def fs_draw(seed: UInt64, s: Int, bound: Int) -> Int:
    """Draw s of the stream `seed`, an index in [0, bound): splitmix64's finalizer of seed + (s + 1) * golden
    (counter based: draw s is known without the draws before it, on every column)."""
    return Int(splitmix64_finalizer(seed + UInt64(s + 1) * UInt64(0x9E3779B97F4A7C15)) % UInt64(bound))


@always_inline
def fs_dist(x: FPtr, i: Int, c: FPtr, j: Int, d: Int, distf: Int) -> Float32:
    """The compare value of row i of x to code j: manhattan sum |x - c|, euclidean the SQUARED distance, chebyshev
    max |x - c|, cosine 1 - x.c / (|x| |c|) (1 when a norm is zero, clipped to [0, 2]). Every metric is the one
    pairwise distance body (neighbors/impl/distance/detail/distance_cells.mojo, lane w530-t3; this function's own
    manhattan and chebyshev chains were the same statements, its cosine pinned the products and clamped at 0 only:
    BITS CHANGE for FlowSOM's cosine on every column together)."""
    var xo = i * d
    var co = j * d
    if distf == FS_EUCLIDEAN:
        return sqeuclidean_rows(x, xo, c, co, d)
    if distf == FS_MANHATTAN:
        return cityblock_rows[False](x, xo, c, co, d, x)
    if distf == FS_CHEBYSHEV:
        return chebyshev_rows[False](x, xo, c, co, d, x)
    return cosine_rows[False, False](x, xo, c, co, d, x, False)


@always_inline
def fs_report(v: Float32, distf: Int) -> Float32:
    """The reported distance of a compare value: the euclidean root, the others as they are."""
    if distf == FS_EUCLIDEAN:
        return ftz(identical_sqrt(v))
    return v


@always_inline
def fs_nearest(x: FPtr, i: Int, c: FPtr, m: Int, d: Int, distf: Int) -> UInt64:
    """`order_key` of row i's nearest code: the lowest compare value, the lowest code on a tie."""
    var best = order_key(fs_dist(x, i, c, 0, d, distf), 0)
    for j in range(1, m):
        var k = order_key(fs_dist(x, i, c, j, d, distf), j)
        if k < best:
            best = k
    return best


@always_inline
def fs_key_index(key: UInt64) -> Int:
    return Int(UInt32(key & UInt64(0xFFFFFFFF)))


@always_inline
def fs_assign_row(x: FPtr, d: Int, c: FPtr, m: Int, distf: Int, labels: IPtr, dist: FPtr, report: Bool, i: Int):
    """labels[i] = row i's nearest code; dist[i] its distance (`fs_report` with `report`, else the compare value)."""
    var j = fs_key_index(fs_nearest(x, i, c, m, d, distf))
    labels[unsafe_offset=i] = Int32(j)
    var v = fs_dist(x, i, c, j, d, distf)
    dist[unsafe_offset=i] = fs_report(v, distf) if report else v


@always_inline
def fs_spread_row(x: FPtr, d: Int, point: Int, first: Bool, near: FPtr, i: Int) -> UInt64:
    """k WELL-SPREAD ROWS (lane w1289c; the farthest-first traversal, R FlowSOM's Initialize_KWSP): row `point` was picked;
    near[i] = row i's squared euclidean distance to its nearest picked row (`first`: to this one). The key whose lowest over
    the rows is the next pick: the farthest row, the lowest one on a tie."""
    var v = sqeuclidean_rows(x, i * d, x, point * d, d)
    if not first and near[unsafe_offset=i] < v:
        v = near[unsafe_offset=i]
    near[unsafe_offset=i] = v
    return order_key(-v, i)


@always_inline
def fs_scale_cell(src: FPtr, d: Int, w: FPtr, divide: Bool, dst: FPtr, t: Int):
    """dst[t] = src[t] times (divide: over) the column weight w[t % d]; in place allowed."""
    var f = t % d
    dst[unsafe_offset=t] = _q(src[unsafe_offset=t], w[unsafe_offset=f]) if divide else _m(src[unsafe_offset=t], w[unsafe_offset=f])


@always_inline
def fs_grid_cell(xdim: Int, m: Int, dst: FPtr, t: Int):
    """t = u * m + v: the chebyshev ("maximum") distance of the grid positions of units u and v (R's
    `dist(grid, method = "maximum")`), an exact small integer."""
    var u = t // m
    var v = t - u * m
    var dx = abs(u % xdim - v % xdim)
    var dy = abs(u // xdim - v // xdim)
    dst[unsafe_offset=t] = Float32(dx if dx > dy else dy)


@always_inline
def fs_hood(nd: Float32, thr: Float32, gauss: Bool) -> Float32:
    """The neighbourhood weight of a unit at map distance nd for the radius thr: bubble 1 when nd <= thr (R's
    `nhbrdist > threshold` skip), else 0; gaussian exp(-nd^2 / (2 thr^2)) (thr <= 0: 1 at nd = 0, else 0)."""
    if not gauss:
        return Float32(1) if nd <= thr else Float32(0)
    if not (thr > Float32(0)):
        return Float32(1) if nd == Float32(0) else Float32(0)
    var q = _q(_m(nd, nd), _m(Float32(2), _m(thr, thr)))
    return ftz(identical_exp(-q))


@always_inline
def fs_sched(a: Float32, b: Float32, s: Int, total: Int) -> Float32:
    """The linear schedule from a to b at step s of total (R's `alphas[0] - (alphas[0] - alphas[1]) * k / niter`)."""
    return _s(a, _m(_s(a, b), _q(Float32(s), Float32(total))))


@always_inline
def fs_online_update(x: FPtr, i: Int, c: FPtr, j: Int, d: Int, h: Float32, alpha: Float32):
    """Code j moves toward row i: c += (x - c) * alpha * h (R's `codes += tmp * alpha`; bubble h = 1)."""
    if not (h > Float32(0)):
        return
    var ah = _m(alpha, h)
    for f in range(d):
        var cv = c[unsafe_offset=j * d + f]
        c[unsafe_offset=j * d + f] = _a(cv, _m(_s(x[unsafe_offset=i * d + f], cv), ah))


# ---------------------------------------------------------------- batch training: the code sums, then the update
@always_inline
def fs_sums_part(x: FPtr, n: Int, d: Int, labels: IPtr, m: Int, np: Int, parts: FPtr, t: Int):
    """t = p * (d + 1) + f: parts[p, c, f] (c < m) = the sum over chunk p's rows (ascending) assigned to code c of
    x[i, f] (f == d: of 1, the count). The thread owns its m words of the chunk."""
    var w = d + 1
    var p = t // w
    var f = t - p * w
    var outs = m * w
    var base = p * outs
    for c in range(m):
        parts[unsafe_offset=base + c * w + f] = Float32(0)
    var ln = hm_chunk(n, np)
    var lo = p * ln
    var hi = min(n, lo + ln)
    for i in range(lo, hi):
        var o = base + Int(labels[unsafe_offset=i]) * w + f
        var v = Float32(1) if f == d else x[unsafe_offset=i * d + f]
        parts[unsafe_offset=o] = _a(parts[unsafe_offset=o], v)


@always_inline
def fs_fold_cell(parts: FPtr, outs: Int, np: Int, dst: FPtr, q: Int):
    """dst[q] = output word q's chunk words folded ascending."""
    dst[unsafe_offset=q] = hm_fold(parts, outs, np, q)


@always_inline
def fs_batch_cell(sums: FPtr, m: Int, d: Int, nhbr: FPtr, thr: Float32, gauss: Bool, c: FPtr, t: Int):
    """t = j * d + f: code j's feature f = sum_c h(c, j) S[c, f] / sum_c h(c, j) N[c] over the codes c ascending
    (the batch SOM's neighbourhood mean); a code no row reaches keeps its value."""
    var j = t // d
    var f = t - j * d
    var w = d + 1
    var num = Float32(0)
    var den = Float32(0)
    for cc in range(m):
        var h = fs_hood(nhbr[unsafe_offset=cc * m + j], thr, gauss)
        if h > Float32(0):
            num = _a(num, _m(h, sums[unsafe_offset=cc * w + f]))
            den = _a(den, _m(h, sums[unsafe_offset=cc * w + d]))
    if den > Float32(0):
        c[unsafe_offset=t] = _q(num, den)


# ---------------------------------------------------------------- the PCA initialization
@always_inline
def fs_colsum_part(x: FPtr, n: Int, d: Int, np: Int, parts: FPtr, t: Int):
    """t = p * d + f: parts[t] = the sum of chunk p's x[i, f]."""
    var p = t // d
    var f = t - p * d
    var ln = hm_chunk(n, np)
    var lo = p * ln
    var hi = min(n, lo + ln)
    var s = Float32(0)
    for i in range(lo, hi):
        s = _a(s, x[unsafe_offset=i * d + f])
    parts[unsafe_offset=t] = s


@always_inline
def fs_cov_part(x: FPtr, n: Int, d: Int, mean: FPtr, np: Int, parts: FPtr, t: Int):
    """t = p * d * d + a * d + b: parts[t] = the sum over chunk p of (x[i, a] - mean[a]) (x[i, b] - mean[b])."""
    var dd = d * d
    var p = t // dd
    var q = t - p * dd
    var a = q // d
    var b = q - a * d
    var ln = hm_chunk(n, np)
    var lo = p * ln
    var hi = min(n, lo + ln)
    var s = Float32(0)
    for i in range(lo, hi):
        s = _a(s, _m(_s(x[unsafe_offset=i * d + a], mean[unsafe_offset=a]), _s(x[unsafe_offset=i * d + b], mean[unsafe_offset=b])))
    parts[unsafe_offset=t] = s


@always_inline
def fs_scaled_fold_cell(parts: FPtr, outs: Int, np: Int, div: Float32, dst: FPtr, q: Int):
    """dst[q] = output word q's chunk words folded ascending, over `div` (the mean's n, the covariance's n - 1)."""
    dst[unsafe_offset=q] = _q(hm_fold(parts, outs, np, q), div)


@always_inline
def fs_matvec_row(a: FPtr, d: Int, v: FPtr, y: FPtr, r: Int):
    """y[r] = sum_c a[r, c] v[c], ascending."""
    var s = Float32(0)
    for c in range(d):
        s = _a(s, _m(a[unsafe_offset=r * d + c], v[unsafe_offset=c]))
    y[unsafe_offset=r] = s


@always_inline
def fs_dot(a: FPtr, b: FPtr, d: Int) -> Float32:
    var s = Float32(0)
    for f in range(d):
        s = _a(s, _m(a[unsafe_offset=f], b[unsafe_offset=f]))
    return s


@always_inline
def fs_max_diag(a: FPtr, d: Int) -> Int:
    """The row of the largest diagonal entry, the first on a tie (the power iteration's start)."""
    var best = 0
    for r in range(1, d):
        if a[unsafe_offset=r * d + r] > a[unsafe_offset=best * d + best]:
            best = r
    return best


@always_inline
def fs_sign_index(v: FPtr, d: Int) -> Int:
    """The entry of the largest magnitude, the first on a tie (its sign is made positive)."""
    var best = 0
    for r in range(1, d):
        if abs(v[unsafe_offset=r]) > abs(v[unsafe_offset=best]):
            best = r
    return best


@always_inline
def fs_pca_code_cell(mean: FPtr, v1: FPtr, v2: FPtr, s1: Float32, s2: Float32, xdim: Int, ydim: Int, d: Int,
                     c: FPtr, t: Int):
    """t = u * d + f: unit u at grid (ix, iy) = mean + gx * SPREAD s1 v1 + gy * SPREAD s2 v2, gx = -1 + 2 ix /
    (xdim - 1) (0 for one column), gy likewise."""
    var u = t // d
    var f = t - u * d
    var ix = u % xdim
    var iy = u // xdim
    var gx = Float32(0)
    var gy = Float32(0)
    if xdim > 1:
        gx = _s(_q(Float32(2 * ix), Float32(xdim - 1)), Float32(1))
    if ydim > 1:
        gy = _s(_q(Float32(2 * iy), Float32(ydim - 1)), Float32(1))
    var sp = Float32(FS_PCA_SPREAD)
    var t1 = _m(_m(gx, _m(sp, s1)), v1[unsafe_offset=f])
    var t2 = _m(_m(gy, _m(sp, s2)), v2[unsafe_offset=f])
    c[unsafe_offset=t] = _a(_a(mean[unsafe_offset=f], t1), t2)


# ---------------------------------------------------------------- the minimum spanning tree of the codes
@always_inline
def fs_code_sq(c: FPtr, u: Int, v: Int, d: Int) -> Float32:
    """The squared euclidean distance of codes u and v (distance_cells.mojo `sqeuclidean_rows`; R's `BuildMST` takes
    euclidean)."""
    return sqeuclidean_rows(c, u * d, c, v * d, d)


@always_inline
def fs_prim_relax(c: FPtr, d: Int, u: Int, key: FPtr, parent: IPtr, intree: IPtr, v: Int):
    """Prim's relaxation of node v against the node u just added, in THE minimum spanning tree's edge order (lane
    w530-t7: hierarchy/checks/edge_order.mojo `triple_less` on (weight key, lower end, higher end), the one order of
    every MST this library builds: the hierarchy's Boruvka and Prim, HDBSCAN's and the public
    sparse.csgraph.minimum_spanning_tree): the edge (u, v) replaces v's edge to the tree when it comes first in that
    order (or v has none yet). Under that strict total order the tree is unique, so the codes' tree is the same edge
    set every MST arm of this library returns for the same weights. Bits change against the old rule (a strictly
    smaller length only, the earlier tree node kept on a tie) where two lengths tie."""
    if intree[unsafe_offset=v] != 0:
        return
    var w = fs_code_sq(c, u, v, d)
    var p = Int(parent[unsafe_offset=v])
    # (w570) ONE unsigned compare of two words decides it, no Bool chain (the gfx942 backend's SGPR-copy pass
    # recursed without end on the triple compare folded into this per-node loop): v has none yet (p < 0: the old
    # word is KEY_NONE, above every edge word), or `fs_mst_relax_key` of (u, v) is below that of (p, v)
    var old = KEY_NONE if p < 0 else fs_mst_relax_key(key[unsafe_offset=v], p)
    if fs_mst_relax_key(w, u) < old:
        key[unsafe_offset=v] = w
        parent[unsafe_offset=v] = Int32(u)


@always_inline
def fs_mst_relax_key(w: Float32, other: Int) -> UInt64:
    """An edge (other, v) of weight w as one word whose unsigned order is THE MST order (`triple_less` on (weight
    key, lower end, higher end)) among the edges that share the end v: the weight key (its signed order made
    unsigned, `fs_mst_key_a`'s high word), then the other end. Exact: with v shared and other != v, equal weight
    keys order (lo, hi) as the other ends ascending (both below v: lo is the other end, hi v; both above: lo v, hi
    the other end; one each side: the lower end decides and the end below v comes first), and two different edges
    into v have different other ends. Below KEY_NONE for every edge (other < 2^31)."""
    var wk = UInt64(bitcast[DType.uint32](weight_order_key(w)) ^ UInt32(0x80000000))
    return (wk << 32) | UInt64(UInt32(other))


@always_inline
def fs_mst_key_a(key: FPtr, parent: IPtr, v: Int) -> UInt64:
    """The first half of node v's selection key (Prim's next node: the candidate whose edge to the tree comes first in
    THE MST order): the weight key (its signed order made unsigned) and the edge's lower end. The root (node 0, no
    parent, key 0) is the only parentless candidate; any other parentless node is not selectable (KEY_NONE)."""
    var p = Int(parent[unsafe_offset=v])
    if p < 0:
        return UInt64(0) if v == 0 else KEY_NONE
    var wk = UInt64(bitcast[DType.uint32](weight_order_key(key[unsafe_offset=v])) ^ UInt32(0x80000000))
    return (wk << 32) | UInt64(UInt32(edge_lo(Int32(p), Int32(v))))


@always_inline
def fs_mst_key_b(parent: IPtr, v: Int) -> UInt64:
    """The second half (among equal first halves): the edge's higher end, then v itself (the low word: the node the
    selection returns, `fs_key_index`)."""
    var p = Int(parent[unsafe_offset=v])
    var hi = Int32(v) if p < 0 else edge_hi(Int32(p), Int32(v))
    return (UInt64(UInt32(hi)) << 32) | UInt64(UInt32(v))


@always_inline
def fs_depth_cell(parent: IPtr, m: Int, depth: IPtr, v: Int):
    """depth[v] = v's edges to the root (node 0) of the tree `parent` (-1 at the root)."""
    var k = 0
    var u = v
    while Int(parent[unsafe_offset=u]) >= 0 and k < m:
        u = Int(parent[unsafe_offset=u])
        k += 1
    depth[unsafe_offset=v] = Int32(k)


@always_inline
def fs_hops_cell(parent: IPtr, depth: IPtr, m: Int, dst: FPtr, t: Int):
    """t = u * m + v: the number of tree edges between u and v (igraph's `shortest.paths(mst, weights = NA)`)."""
    var u = t // m
    var v = t - u * m
    var du = Int(depth[unsafe_offset=u])
    var dv = Int(depth[unsafe_offset=v])
    var k = 0
    while du > dv:
        u = Int(parent[unsafe_offset=u])
        du -= 1
        k += 1
    while dv > du:
        v = Int(parent[unsafe_offset=v])
        dv -= 1
        k += 1
    while u != v:
        u = Int(parent[unsafe_offset=u])
        v = Int(parent[unsafe_offset=v])
        k += 2
    dst[unsafe_offset=t] = Float32(k)


# ---------------------------------------------------------------- consensus metaclustering
@always_inline
def fs_cc_sample_rep(m: Int, ms: Int, seed: UInt64, idx: IPtr, pos: IPtr, perm: IPtr, h: Int):
    """Repetition h's sample: ms of the m codes without replacement by a partial Fisher-Yates over its own stream
    (seed + (h + 1) * golden), idx[h, q] the q-th drawn code and pos[h, code] its position (-1 when not drawn)."""
    var pb = h * m
    for u in range(m):
        perm[unsafe_offset=pb + u] = Int32(u)
        pos[unsafe_offset=pb + u] = Int32(-1)
    var sh = seed + UInt64(h + 1) * UInt64(0xD1B54A32D192ED03)
    for q in range(ms):
        var r = q + fs_draw(sh, q, m - q)
        var a = perm[unsafe_offset=pb + q]
        perm[unsafe_offset=pb + q] = perm[unsafe_offset=pb + r]
        perm[unsafe_offset=pb + r] = a
        var code = Int(perm[unsafe_offset=pb + q])
        idx[unsafe_offset=h * ms + q] = Int32(code)
        pos[unsafe_offset=pb + code] = Int32(q)


@always_inline
def fs_cc_dist_cell(c: FPtr, d: Int, idx: IPtr, ms: Int, squared: Bool, dm: FPtr, t: Int):
    """t = (h * ms + a) * ms + b: repetition h's dissimilarity of its drawn codes a and b, the squared euclidean
    distance for ward (`squared`), its root otherwise (agglomerative clustering's own forms)."""
    var mm = ms * ms
    var h = t // mm
    var r = t - h * mm
    var a = r // ms
    var b = r - a * ms
    var v = sqeuclidean_rows(c, Int(idx[unsafe_offset=h * ms + a]) * d, c, Int(idx[unsafe_offset=h * ms + b]) * d, d)
    dm[unsafe_offset=t] = v if squared else ftz(identical_sqrt(v))


@always_inline
def fs_cc_merge_rep[LINK: Int](dm: FPtr, ms: Int, k: Int, lab: IPtr, size: FPtr, h: Int):
    """Repetition h's agglomerative clustering into k clusters on its ms x ms dissimilarities (overwritten): the
    first ms - k merges of x_cluster/agglo.mojo `agglo_tree`'s order (the live pair i < j at the lowest value, the
    lowest i then the lowest j on a tie; the merged cluster keeps slot i; its row by `lance_williams`), so lab[h, a]
    is the surviving slot of drawn code a's cluster, scikit-learn's AgglomerativeClustering(n_clusters=k)
    partition. `size` (ms words of h) is scratch; a dead slot has size 0."""
    var base = h * ms * ms
    var lb = h * ms
    for a in range(ms):
        fs_cc_merge_init(lab, size, lb, a)
    for _ in range(ms - k):
        var best = KEY_NONE
        for i in range(ms):
            var r = fs_cc_row_key(dm, ms, size, lb, base, i)
            if r < best:
                best = r
        if best == KEY_NONE:
            return
        var pair = fs_key_index(best)
        var bi = pair // ms
        var bj = pair - bi * ms
        var na = size[unsafe_offset=lb + bi]
        var nb = size[unsafe_offset=lb + bj]
        for q in range(ms):
            fs_cc_merge_update[LINK](dm, ms, size, lb, base, bi, bj, na, nb, q)
        fs_cc_merge_sizes(size, lb, bi, bj, na, nb)
        for q in range(ms):
            fs_cc_merge_relabel(lab, lb, bi, bj, q)


# The pieces of `fs_cc_merge_rep`, written once (lane devices-gaps-b, 2026-11-29): the host column runs them in
# order per repetition; the device's `fs_cc_merge_kernel` runs one block per repetition with each step's rows and
# columns split over its threads and the pick the block minimum of the same keys. A pick is `order_key(value, i * ms
# + j)`: the lowest dissimilarity, then the lowest i, then the lowest j (the serial scan's first minimum; -0.0 is
# +0.0 as `<` has it). Selection only: the merged rows' words are the same statements in the same order.


@always_inline
def fs_cc_merge_init(lab: IPtr, size: FPtr, lb: Int, a: Int):
    """Drawn code a starts as its own cluster of size 1."""
    lab[unsafe_offset=lb + a] = Int32(a)
    size[unsafe_offset=lb + a] = Float32(1)


@always_inline
def fs_cc_row_key(dm: FPtr, ms: Int, size: FPtr, lb: Int, base: Int, i: Int) -> UInt64:
    """The lowest pick key of live row i's pairs (i, j > i) with a live j, KEY_NONE when none."""
    var best = KEY_NONE
    if size[unsafe_offset=lb + i] == Float32(0):
        return best
    for j in range(i + 1, ms):
        if size[unsafe_offset=lb + j] == Float32(0):
            continue
        var key = order_key(dm[unsafe_offset=base + i * ms + j], i * ms + j)
        if key < best:
            best = key
    return best


@always_inline
def fs_cc_merge_update[LINK: Int](dm: FPtr, ms: Int, size: FPtr, lb: Int, base: Int, bi: Int, bj: Int,
                                  na: Float32, nb: Float32, q: Int):
    """Merging bj into bi: live slot q's dissimilarity to the merged cluster (`lance_williams[LINK]`), both halves.
    LINK is a compile-time parameter (AGENTS.md part 6: a kernel does not choose among float formulas by a run-time
    code); HostOps / DeviceOps `fs_consensus` pick the variant from the fit's linkage once per call (ward, complete,
    single, any other code average, as the run-time choice it replaces did)."""
    if size[unsafe_offset=lb + q] == Float32(0) or q == bi or q == bj:
        return
    var v = lance_williams[LINK](dm[unsafe_offset=base + bi * ms + q], dm[unsafe_offset=base + bj * ms + q], dm[unsafe_offset=base + bi * ms + bj], na, nb,
                                 size[unsafe_offset=lb + q], True, True)
    dm[unsafe_offset=base + bi * ms + q] = v
    dm[unsafe_offset=base + q * ms + bi] = v


@always_inline
def fs_cc_merge_sizes(size: FPtr, lb: Int, bi: Int, bj: Int, na: Float32, nb: Float32):
    """The merged cluster keeps slot bi; slot bj dies."""
    size[unsafe_offset=lb + bi] = _a(na, nb)
    size[unsafe_offset=lb + bj] = Float32(0)


@always_inline
def fs_cc_merge_relabel(lab: IPtr, lb: Int, bi: Int, bj: Int, q: Int):
    """Drawn code q's cluster: bj's codes now belong to bi."""
    if Int(lab[unsafe_offset=lb + q]) == bj:
        lab[unsafe_offset=lb + q] = Int32(bi)


@always_inline
def fs_cc_consensus_cell(pos: IPtr, lab: IPtr, reps: Int, ms: Int, m: Int, cons: FPtr, dist: FPtr, t: Int):
    """t = u * m + v: the consensus of codes u and v, the repetitions that clustered them together over the
    repetitions that drew both (0 when none did; 1 on the diagonal; ConsensusClusterPlus' consensus matrix), the
    repetitions ascending as exact integer counts; dist = 1 - consensus (0 on the diagonal)."""
    var u = t // m
    var v = t - u * m
    if u == v:
        cons[unsafe_offset=t] = Float32(1)
        dist[unsafe_offset=t] = Float32(0)
        return
    var both = 0
    var same = 0
    for h in range(reps):
        var pu = Int(pos[unsafe_offset=h * m + u])
        var pv = Int(pos[unsafe_offset=h * m + v])
        if pu >= 0 and pv >= 0:
            both += 1
            if lab[unsafe_offset=h * ms + pu] == lab[unsafe_offset=h * ms + pv]:
                same += 1
    var c = Float32(0)
    if both > 0:
        c = _q(Float32(same), Float32(both))
    cons[unsafe_offset=t] = c
    dist[unsafe_offset=t] = _s(Float32(1), c)


@always_inline
def fs_gather_cell(src: IPtr, idx: IPtr, dst: IPtr, i: Int):
    """dst[i] = src[idx[i]] (each row's metacluster through its code)."""
    dst[unsafe_offset=i] = src[unsafe_offset=Int(idx[unsafe_offset=i])]


# ---------------------------------------------------------------- scratch sizes (sizes only: the same on every column)
@always_inline
def fs_sums_chunks(n: Int, m: Int, d: Int) -> Int:
    """The chunk count of the code sums' fold (`hm_parts` over m (d + 1) output words)."""
    return hm_parts(n, m * (d + 1))


@always_inline
def fs_sums_words(n: Int, m: Int, d: Int) -> Int:
    return fs_sums_chunks(n, m, d) * m * (d + 1)


@always_inline
def fs_moment_words(n: Int, d: Int) -> Int:
    """Words of the moments' parts slot: the larger of the mean's and the covariance's."""
    var wm = hm_parts(n, d) * d
    var wc = hm_parts(n, d * d) * d * d
    return wm if wm > wc else wc


@always_inline
def fs_normalize_cell(y: FPtr, nrm: Float32, v: FPtr, r: Int):
    """v[r] = y[r] / nrm (one power iteration's normalization)."""
    v[unsafe_offset=r] = _q(y[unsafe_offset=r], nrm)


@always_inline
def fs_deflate_cell(a: FPtr, d: Int, lam: Float32, v: FPtr, q: Int):
    """q = r * d + c: a[r, c] -= lam v[r] v[c] (the first axis removed before the second's iterations)."""
    var r = q // d
    var c = q - r * d
    a[unsafe_offset=q] = _s(a[unsafe_offset=q], _m(lam, _m(v[unsafe_offset=r], v[unsafe_offset=c])))
