# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S `scipy.cluster.hierarchy` ON THE AGGLOMERATIVE BODY (lane w530-t9, 2026-12-20; task T9 of
~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md): `linkage`, `fcluster`, `cophenet`, `leaves_list` and
`inconsistent`, generic over the column (`ClusterOps`: the CPU column's HostOps, a GPU column's DeviceOps, chosen at
compile time by hierarchy/linkage_fn_entry.mojo).

ONE BODY (AGENTS.md "One body per operation", "Two references, two names, one body"): `linkage` runs
x_cluster/agglo.mojo `agglo_tree`, the merge loop AgglomerativeClustering's tree route and scikit-learn's
`ward_tree` / `linkage_tree` (lane w520-s3: they fit the class) run; the matrix Z is that loop's children and merge
values with the cluster sizes SciPy adds. The tree functions run x_cluster/tree_bodies.mojo per merge, leaf or pair.
Why a function beside the class (AGENTS.md "No duplicates"): SciPy has these names; `linkage` takes another input
form (SciPy's condensed distances) and returns another answer (Z with sizes), and offers SciPy's three other updates.

THE TIE RULE (fixed, every column): each step merges the live pair with the lowest dissimilarity, the lowest row
then the lowest column on a tie (the merged cluster keeps the lower row); a merge's two ids are written lower
first. SciPy's order among exactly tied merges depends on its algorithm (MST, nearest-neighbour chain, heap); the
merges and their heights are the same, the order of tied rows can differ.

THE HOST WORK, ONCE PER CALL (AGENTS.md "The GPU path"): the matrix Z is assembled from the loop's children and
heights, which the loop hands back as host words on every column: the sizes column is one pass over the merges and,
for the five methods SciPy sorts, a stable sort with SciPy's relabelling when float32 rounding made a later merge
lower than an earlier one. Serial by nature (each merge's size is its two children's; each relabel follows the
merges before it), O(n) words after the loop's O(n^2) work. A given Z, R or monocrit is admitted (SciPy's
`is_valid_linkage` / `is_valid_im` checks) in one host pass over its n - 1 rows. Everything per pair, leaf or merge
runs on the column.
"""
from std.math import sqrt
from std.memory import bitcast

from checks.numerics import identical_mul64
from x_cluster.ops import ClusterOps
from x_cluster.agglo import agglo_tree
from x_cluster.bodies import (
    LINK_WARD, LINK_COMPLETE, LINK_AVERAGE, LINK_SINGLE, LINK_WEIGHTED, LINK_CENTROID, LINK_MEDIAN, LINK_COUNT,
    link_squared,
)
from x_cluster.post_bodies import FM_VAL, FM_PROD
from x_cluster.tree_bodies import TREE_WALK_SIZE, TREE_WALK_MAX, TREE_WALK_STATS

#: linkage's metric codes (x_cluster/agglo.mojo `agglo_tree`): SciPy's names euclidean, sqeuclidean, cityblock,
#: chebyshev, minkowski (p = 2, pdist's default; linkage passes no p), cosine; 6 the condensed input itself
comptime LINKAGE_METRIC_EUCLIDEAN = -1
comptime LINKAGE_METRIC_SQEUCLIDEAN = -2
comptime LINKAGE_METRIC_MINKOWSKI = 3
comptime LINKAGE_METRIC_CONDENSED = 6

#: fcluster's criteria (the order of the function row's spellings)
comptime FCLUSTER_INCONSISTENT = 0
comptime FCLUSTER_DISTANCE = 1
comptime FCLUSTER_MAXCLUST = 2
comptime FCLUSTER_MONOCRIT = 3
comptime FCLUSTER_MAXCLUST_MONOCRIT = 4



def _method_name(method: Int) -> String:
    """SciPy's name of a linkage code (x_cluster/bodies.mojo LINK_*), for its refusal."""
    if method == LINK_WARD:
        return String("ward")
    if method == LINK_COMPLETE:
        return String("complete")
    if method == LINK_AVERAGE:
        return String("average")
    if method == LINK_SINGLE:
        return String("single")
    if method == LINK_WEIGHTED:
        return String("weighted")
    if method == LINK_CENTROID:
        return String("centroid")
    if method == LINK_MEDIAN:
        return String("median")
    return String(method)


# ---------------------------------------------------------------- linkage


def condensed_count(length: Int) raises -> Int:
    """The observations n of a condensed vector of `length` = n (n - 1) / 2 entries (SciPy's `num_obs_y`), refused in
    SciPy's words when `length` is no such count."""
    var k = Int(sqrt(Float64(2 * length))) + 1
    while k > 1 and k * (k - 1) // 2 > length:  # small-loop(at most two steps from the root's estimate)
        k -= 1
    if k * (k - 1) // 2 != length or k < 2:
        raise Error("ValueError: Length n of condensed distance matrix 'y' must be a binomial coefficient, i.e. "
                    + "there must be a k such that (k \\choose 2)=n)!")
    return k


def linkage_run[O: ClusterOps](
    mut ops: O, y: List[Float32], rows: Int, d: Int, condensed: Bool, method: Int, metric: Int
) raises -> List[Float64]:
    """SciPy's `linkage(y, method, metric)`: `y` is the condensed vector (`condensed`, `rows` its length) or the
    observations (rows x d, metric one of LINKAGE_METRIC_* or a `bodies.pdist_cell` code). Returns Z, (n - 1) x 4
    float64 words row by row: the two merged ids (lower first), the height, the new cluster's size."""
    if method < 0 or method >= LINK_COUNT:
        raise Error("ValueError: Invalid method: " + String(method))
    var n = rows
    var code = metric
    if condensed:
        n = condensed_count(rows)
        code = LINKAGE_METRIC_CONDENSED
    else:
        if link_squared(method) and metric != LINKAGE_METRIC_EUCLIDEAN:
            raise Error("ValueError: `method=" + _method_name(method)
                        + "` requires the distance metric to be Euclidean")
        if n < 2:
            raise Error("ValueError: mojolearn linkage: at least two observations are needed, got " + String(n))
    var children = List[Int32]()
    var dist = List[Float32]()
    var components = 1
    agglo_tree(ops, y, n, d, method, code, Float32(2), List[Float32](), -1, n - 1, children, dist, components)
    # SciPy sorts the merges of its MST and nearest-neighbour-chain methods (every method but centroid and median)
    var sorts = method != LINK_CENTROID and method != LINK_MEDIAN
    return linkage_matrix(children, dist, n, sorts)


def _merge_sort_by(dist: List[Float32], mut order: List[Int]):
    """`order` (0 .. m - 1) stably sorted by dist (NumPy's argsort kind='mergesort'): bottom-up merges. Once per call,
    only when the heights are out of order."""
    var m = len(order)
    var tmp = List[Int](length=m, fill=0)
    var width = 1
    while width < m:  # driver-loop: over the merge passes (log2 m)
        var lo = 0
        while lo < m:  # small-loop(the runs of one pass, every word moved once)
            var mid = min(lo + width, m)
            var hi = min(lo + 2 * width, m)
            var a = lo
            var b = mid
            var k = lo
            while k < hi:
                if a < mid and (b >= hi or not (dist[order[b]] < dist[order[a]])):
                    tmp[k] = order[a]
                    a += 1
                else:
                    tmp[k] = order[b]
                    b += 1
                k += 1
            lo = hi
        for q in range(m):  # small-loop(one copy back per pass)
            order[q] = tmp[q]
        width *= 2


def _uf_find(mut parent: List[Int], x: Int) -> Int:
    """SciPy's LinkageUnionFind.find with path compression."""
    var r = x
    while parent[r] != r:
        r = parent[r]
    var v = x
    while parent[v] != r:
        var nxt = parent[v]
        parent[v] = r
        v = nxt
    return r


def linkage_matrix(children: List[Int32], dist: List[Float32], n: Int, sorts: Bool) raises -> List[Float64]:
    """Z (len(dist) rows x 4, float64) from a merge list: children (m x 2, node n + t made by merge t) and heights.
    The sizes column by one pass over the merges. `sorts` (SciPy's `nn_chain` / `mst_single_linkage`): when a height
    is below the one before it (float32 rounding), the merges are stably sorted by height and relabelled as SciPy's
    `label` does (each merge joins the clusters holding one leaf of each child). AgglomerativeClustering's
    `linkage_matrix_` passes False: its rows are its children_ as they are."""
    var m = len(dist)
    var size = List[Int](length=n + m, fill=1)
    for t in range(m):  # small-loop(one size per merge: serial by nature, a merge's size is its children's)
        size[n + t] = size[Int(children[2 * t])] + size[Int(children[2 * t + 1])]
    var z = List[Float64](length=4 * m, fill=0.0)
    var ordered = True
    if sorts:
        for t in range(1, m):  # small-loop(one compare per merge)
            if dist[t] < dist[t - 1]:
                ordered = False
                break
    if ordered:
        for t in range(m):  # small-loop(four words per merge)
            z[4 * t] = Float64(Int(children[2 * t]))
            z[4 * t + 1] = Float64(Int(children[2 * t + 1]))
            z[4 * t + 2] = Float64(dist[t])
            z[4 * t + 3] = Float64(size[n + t])
        return z^
    # one leaf of each node (a leaf itself; a merge its first child's)
    var rep = List[Int](length=n + m, fill=0)
    for v in range(n):  # small-loop(one word per leaf)
        rep[v] = v
    for t in range(m):  # small-loop(one word per merge)
        rep[n + t] = rep[Int(children[2 * t])]
    var order = List[Int](length=m, fill=0)
    for t in range(m):  # small-loop(one word per merge)
        order[t] = t
    _merge_sort_by(dist, order)
    var parent = List[Int](length=n + m, fill=0)
    for v in range(n + m):  # small-loop(one word per node)
        parent[v] = v
    var csize = List[Int](length=n + m, fill=1)
    for k in range(m):  # small-loop(SciPy's label: one union per merge, in the sorted order)
        var t = order[k]
        var xr = _uf_find(parent, rep[Int(children[2 * t])])
        var yr = _uf_find(parent, rep[Int(children[2 * t + 1])])
        var lo = xr if xr < yr else yr
        var hi = yr if xr < yr else xr
        var label = n + k
        parent[xr] = label
        parent[yr] = label
        csize[label] = csize[xr] + csize[yr]
        z[4 * k] = Float64(lo)
        z[4 * k + 1] = Float64(hi)
        z[4 * k + 2] = Float64(dist[t])
        z[4 * k + 3] = Float64(csize[label])
    return z^


# ---------------------------------------------------------------- a given linkage matrix


struct LinkageTree(Movable):
    """A linkage matrix admitted: n leaves, children (m x 2) and heights (m), as the tree bodies read them."""
    var n: Int
    var children: List[Int32]
    var hgt: List[Float32]

    def __init__(out self, n: Int, var children: List[Int32], var hgt: List[Float32]):
        self.n = n
        self.children = children^
        self.hgt = hgt^


def linkage_admit(z: List[Float32], m: Int) raises -> LinkageTree:
    """SciPy's `is_valid_linkage(Z, throw=True, name='Z')` over the m x 4 words of Z (float32 after the C call's
    cast), its refusals in its words and order (every condition is found first, then the first one raised); then the
    children as int words and the heights. One host pass over the m rows, once per call."""
    if m < 1:
        raise Error("ValueError: Linkage must be computed on at least two observations.")
    var bad_finite = False
    var neg_index = False
    var neg_dist = False
    var neg_count = False
    var big_count = False
    var early = False
    var seen = List[Bool](length=2 * m + 1, fill=False)
    var repeated = False
    var children = List[Int32](capacity=2 * m)
    var hgt = List[Float32](capacity=m)
    for t in range(m):  # small-loop(SciPy's checks over the m rows of Z, once per call)
        var a = z[4 * t]
        var b = z[4 * t + 1]
        var h = z[4 * t + 2]
        var c = z[4 * t + 3]
        if a != a or b != b or h != h or c != c:
            bad_finite = True
            children.append(Int32(0))
            children.append(Int32(0))
            hgt.append(Float32(0))
            continue
        if a < 0 or b < 0:
            neg_index = True
        if h < 0:
            neg_dist = True
        if c < 0:
            neg_count = True
        if c > Float32(m + 1):
            big_count = True
        var top = a if a > b else b
        if top >= Float32(m + 1 + t):
            early = True
        var ia = Int(a) if a >= 0 and a < Float32(2 * m + 1) else 0
        var ib = Int(b) if b >= 0 and b < Float32(2 * m + 1) else 0
        if seen[ia] or seen[ib] or ia == ib:
            repeated = True
        seen[ia] = True
        seen[ib] = True
        children.append(Int32(ia))
        children.append(Int32(ib))
        hgt.append(h)
    if bad_finite:
        raise Error("ValueError: Linkage 'Z' contains non-finite values.")
    if neg_index:
        raise Error("ValueError: Linkage 'Z' contains negative indices.")
    if neg_dist:
        raise Error("ValueError: Linkage 'Z' contains negative distances.")
    if neg_count:
        raise Error("ValueError: Linkage 'Z' contains negative counts.")
    if big_count:
        raise Error("ValueError: Linkage 'Z' contains excessive observations in a cluster")
    if early:
        raise Error("ValueError: Linkage 'Z' uses non-singleton cluster before it is formed.")
    if repeated:
        raise Error("ValueError: Linkage 'Z' uses the same cluster more than once.")
    return LinkageTree(m + 1, children^, hgt^)


def inconsistency_admit(r: List[Float32], m: Int) raises:
    """SciPy's `is_valid_im(R, throw=True, name='R')` over the m x 4 words of R, in its words and order."""
    var neg_mean = False
    var neg_std = False
    var neg_count = False
    for t in range(m):  # small-loop(SciPy's checks over the m rows of R, once per call)
        if r[4 * t] < 0:
            neg_mean = True
        if r[4 * t + 1] < 0:
            neg_std = True
        if r[4 * t + 2] < 0:
            neg_count = True
    if neg_mean:
        raise Error("ValueError: Inconsistency matrix 'R' contains negative link height means.")
    if neg_std:
        raise Error("ValueError: Inconsistency matrix 'R' contains negative link height standard deviations.")
    if neg_count:
        raise Error("ValueError: Inconsistency matrix 'R' contains negative link counts.")


struct _TreeSlots(Copyable, Movable):
    """The tree's slots on the column: children, parent, heights, leaf counts."""
    var children: Int
    var parent: Int
    var hgt: Int
    var sizes: Int

    def __init__(out self, children: Int, parent: Int, hgt: Int, sizes: Int):
        self.children = children
        self.parent = parent
        self.hgt = hgt
        self.sizes = sizes


def _tree_slots[O: ClusterOps](mut ops: O, tree: LinkageTree) raises -> _TreeSlots:
    """Upload the tree once and build its parent table and leaf counts on the column."""
    var n = tree.n
    var m = n - 1
    var cs = ops.put_i(tree.children)
    var ps = ops.zeros_i(n + m)
    ops.tree_parent(cs, n, m, ps)
    var hs = ops.put(tree.hgt)
    var ss = ops.zeros_i(m)
    ops.tree_walk(TREE_WALK_SIZE, cs, ps, hs, hs, 1, 0, n, n, ss, hs)
    return _TreeSlots(cs, ps, hs, ss)


def _depth_admit(depth: Int) raises:
    if depth < 0:
        raise Error("ValueError: The second argument d must be a nonnegative integer value.")


def inconsistent_run[O: ClusterOps](mut ops: O, tree: LinkageTree, depth: Int) raises -> List[Float32]:
    """SciPy's `inconsistent(Z, d)`: R (m x 4 float32 words): per merge the mean and standard deviation of the
    heights of the merges at most d levels below it (itself included), their count, and its inconsistency
    coefficient."""
    _depth_admit(depth)
    var s = _tree_slots(ops, tree)
    var m = tree.n - 1
    var rs = ops.zeros(4 * m)
    ops.tree_walk(TREE_WALK_STATS, s.children, s.parent, s.hgt, s.hgt, 1, 0, tree.n, depth - 1, s.sizes, rs)
    return ops.get(rs, 4 * m)


def f32_at_most(t: Float64) -> Float32:
    """The largest float32 x with `Float64(x) <= t` (NaN for NaN), so `v <= x` in float32 is `Float64(v) <= t` for
    every float32 v (SciPy compares its float64 criterion with the float64 threshold)."""
    var x = Float32(t)
    if Float64(x) > t:
        var b = bitcast[DType.uint32](x)
        if x > Float32(0):
            return bitcast[DType.float32](b - 1)
        if x == Float32(0):
            return bitcast[DType.float32](UInt32(0x80000001))
        return bitcast[DType.float32](b + 1)
    return x


def fcluster_run[O: ClusterOps](
    mut ops: O, tree: LinkageTree, t: Float64, criterion: Int, depth: Int, r: List[Float32], monocrit: List[Float32]
) raises -> List[Int32]:
    """SciPy's `fcluster(Z, t, criterion, depth, R, monocrit)`: the flat cluster (1 ..) of each observation, numbered
    in SciPy's order (its depth-first walk). `r` empty: R is computed with `depth`; `monocrit` empty: none given."""
    var n = tree.n
    var m = n - 1
    if criterion == FCLUSTER_MAXCLUST or criterion == FCLUSTER_MAXCLUST_MONOCRIT:
        var wanted = Int(t)
        if t != t or wanted < 1:
            raise Error("ValueError: mojolearn fcluster: t is the most flat clusters for criterion 'maxclust' and "
                        + "'maxclust_monocrit' and must be at least 1, got " + String(t))
        if wanted >= n:
            # SciPy's own first answer: every observation its own cluster
            var own = List[Int32](capacity=n)
            for i in range(n):  # small-loop(n labels, once per call)
                own.append(Int32(i + 1))
            return own^
    if (criterion == FCLUSTER_MONOCRIT or criterion == FCLUSTER_MAXCLUST_MONOCRIT) and len(monocrit) != m:
        raise Error("ValueError: mojolearn fcluster: criterion 'monocrit' and 'maxclust_monocrit' threshold the "
                    + "array monocrit (n - 1 values, one per merge); monocrit is None")
    var s = _tree_slots(ops, tree)
    var mc: Int
    if criterion == FCLUSTER_INCONSISTENT:
        var rs: Int
        if len(r) == 4 * m:
            inconsistency_admit(r, m)
            rs = ops.put(r)
        else:
            _depth_admit(depth)
            rs = ops.zeros(4 * m)
            ops.tree_walk(TREE_WALK_STATS, s.children, s.parent, s.hgt, s.hgt, 1, 0, n, depth - 1, s.sizes, rs)
        mc = ops.zeros(m)
        ops.tree_walk(TREE_WALK_MAX, s.children, s.parent, s.hgt, rs, 4, 3, n, n, s.sizes, mc)
    elif criterion == FCLUSTER_DISTANCE or criterion == FCLUSTER_MAXCLUST:
        mc = ops.zeros(m)
        ops.tree_walk(TREE_WALK_MAX, s.children, s.parent, s.hgt, s.hgt, 1, 0, n, n, s.sizes, mc)
    else:
        mc = ops.put(monocrit)
    var cutoff: Float32
    if criterion == FCLUSTER_MAXCLUST or criterion == FCLUSTER_MAXCLUST_MONOCRIT:
        # SciPy's `cluster_maxclust_monocrit`: the lowest of its candidate thresholds mc[i] whose flat clusters number
        # at most t, by bisection over the merge index (-1 stands for minus infinity)
        var wanted = Int(t)
        var mch = ops.get(mc, m)
        var lower = -1
        var upper = n - 1
        while upper - lower > 1:  # driver-loop: over the bisection's thresholds (log2 n of them)
            var i = (lower + upper) // 2
            var nc = ops.tree_flat(s.children, s.parent, s.sizes, mc, mch[i], n, -1)
            if nc > wanted:
                lower = i
            else:
                upper = i
        if upper > m - 1:
            upper = m - 1  # unreachable for t >= 1 (the root's threshold gives one cluster); bounds kept
        cutoff = mch[upper]
    else:
        cutoff = f32_at_most(t)
    var labels = ops.zeros_i(n)
    _ = ops.tree_flat(s.children, s.parent, s.sizes, mc, cutoff, n, labels)
    return ops.get_i(labels, n)


def leaves_list_run[O: ClusterOps](mut ops: O, tree: LinkageTree) raises -> List[Int32]:
    """SciPy's `leaves_list(Z)`: the observations as the tree orders them left to right."""
    var n = tree.n
    var s = _tree_slots(ops, tree)
    var pos = ops.zeros_i(n)
    var start = ops.zeros_i(n - 1)
    var order = ops.zeros_i(n)
    ops.tree_order(s.children, s.parent, s.sizes, n, pos, start, order)
    return ops.get_i(order, n)


struct CophenetAnswer(Movable):
    """cophenet's answer: the condensed cophenetic distances and, with Y, the correlation."""
    var d: List[Float32]
    var c: Float64
    var has_c: Bool

    def __init__(out self, var d: List[Float32], c: Float64, has_c: Bool):
        self.d = d^
        self.c = c
        self.has_c = has_c


def cophenet_run[O: ClusterOps](mut ops: O, tree: LinkageTree, y: List[Float32], has_y: Bool) raises -> CophenetAnswer:
    """SciPy's `cophenet(Z, Y=None)`: the condensed cophenetic distances (the height of the merge joining each pair)
    and, with Y (the condensed distances Z came from), the cophenetic correlation coefficient
    sum((Y - mean Y)(d - mean d)) / sqrt(sum (Y - mean Y)^2 sum (d - mean d)^2), from the five float-float folds of
    the column (`ClusterOps.sum_ff`: the same words on every column), finished in float64 with pinned products."""
    var n = tree.n
    var pairs = n * (n - 1) // 2
    if has_y and len(y) != pairs:
        raise Error("ValueError: mojolearn cophenet: Y has " + String(len(y)) + " distances for the "
                    + String(pairs) + " pairs of the linkage's " + String(n) + " observations")
    var s = _tree_slots(ops, tree)
    var pos = ops.zeros_i(n)
    var start = ops.zeros_i(n - 1)
    var order = ops.zeros_i(n)
    ops.tree_order(s.children, s.parent, s.sizes, n, pos, start, order)
    var ds = ops.zeros(pairs)
    ops.tree_cophenet(s.children, s.sizes, pos, start, order, s.hgt, n, ds)
    var c = 0.0
    if has_y:
        var ys = ops.put(y)
        var sy = ops.sum_ff(ys, -1, -1, pairs, FM_VAL)
        var sz = ops.sum_ff(ds, -1, -1, pairs, FM_VAL)
        var syy = ops.sum_ff(ys, ys, -1, pairs, FM_PROD)
        var szz = ops.sum_ff(ds, ds, -1, pairs, FM_PROD)
        var syz = ops.sum_ff(ys, ds, -1, pairs, FM_PROD)
        var count = Float64(pairs)
        var num = syz - identical_mul64(sy, sz) / count
        var vy = syy - identical_mul64(sy, sy) / count
        var vz = szz - identical_mul64(sz, sz) / count
        c = num / sqrt(identical_mul64(vy, vz))
    return CophenetAnswer(ops.get(ds, pairs), c, has_y)
