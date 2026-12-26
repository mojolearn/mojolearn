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
from x_cluster.lent_slots import GivenWords
from x_cluster.agglo import agglo_tree
from x_cluster.bodies import (
    LINK_WARD, LINK_COMPLETE, LINK_AVERAGE, LINK_SINGLE, LINK_WEIGHTED, LINK_CENTROID, LINK_MEDIAN, LINK_COUNT,
    link_squared,
)
from cluster.plus_plus_cells import FM_VAL, FM_PROD
from x_cluster.tree_bodies import TREE_WALK_SIZE, TREE_WALK_MAX, TREE_WALK_STATS
from hierarchy.linkage_matrix import linkage_matrix, stable_order_by
from x_cluster.bodies import METRIC_MANHATTAN, METRIC_CHEBYSHEV, METRIC_MINKOWSKI
from neighbors.impl.distance.detail.distance_cells import (
    PD_EUCLIDEAN, PD_SQEUCLIDEAN, PD_CITYBLOCK, PD_CHEBYSHEV, PD_MINKOWSKI, PD_COSINE,
)
from spatial.seam_condensed import seam_condensed_distances
from core.host_finite_scan import host_all_finite_list

#: linkage's metric codes (x_cluster/agglo.mojo `agglo_tree`): SciPy's names euclidean, sqeuclidean, cityblock,
#: chebyshev, minkowski (p = 2, pdist's default; linkage passes no p), cosine; 6 the condensed input itself
comptime LINKAGE_METRIC_EUCLIDEAN = -1
comptime LINKAGE_METRIC_SQEUCLIDEAN = -2
comptime LINKAGE_METRIC_MINKOWSKI = 3
comptime LINKAGE_METRIC_CONDENSED = 6
#: pdist's other metrics (lane w780): this plus the PD_* code of neighbors/impl/distance/detail/distance_cells.mojo
comptime LINKAGE_METRIC_NAMED = 100
#: cut_tree: the most cells (leaves x cuts) of one launch
comptime CUT_CELLS = 1 << 27
#: SciPy's refusal of fewer than two observations (scipy.spatial.distance.num_obs_y on an empty condensed vector,
#: which pdist of zero or one row also gives)
comptime EMPTY_DISTANCES_TEXT = "ValueError: The number of observations cannot be determined on an empty distance matrix."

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
    SciPy's words when `length` is no such count (`is_valid_y`; an empty vector: `num_obs_y`)."""
    if length == 0:
        raise Error(EMPTY_DISTANCES_TEXT)
    var k = Int(sqrt(Float64(2 * length))) + 1
    while k > 1 and k * (k - 1) // 2 > length:  # small-loop(at most two steps from the root's estimate)
        k -= 1
    if k * (k - 1) // 2 != length or k < 2:
        raise Error("ValueError: Length n of condensed distance matrix 'y' must be a binomial coefficient, i.e. "
                    + "there must be a k such that (k \\choose 2)=n)!")
    return k


def pdist_metric(metric: Int) -> Int:
    """The PD_* code (neighbors/impl/distance/detail/distance_cells.mojo) of a metric word of linkage and
    optimal_leaf_ordering: the merge loop's own six words, then LINKAGE_METRIC_NAMED + PD_*."""
    if metric >= LINKAGE_METRIC_NAMED:
        return metric - LINKAGE_METRIC_NAMED
    if metric == LINKAGE_METRIC_EUCLIDEAN:
        return PD_EUCLIDEAN
    if metric == LINKAGE_METRIC_SQEUCLIDEAN:
        return PD_SQEUCLIDEAN
    if metric == METRIC_MANHATTAN:
        return PD_CITYBLOCK
    if metric == METRIC_CHEBYSHEV:
        return PD_CHEBYSHEV
    if metric == METRIC_MINKOWSKI:
        return PD_MINKOWSKI
    return PD_COSINE


def observed_distances(y: List[Float32], n: Int, d: Int, metric: Int) raises -> List[Float32]:
    """pdist(y, metric) of n >= 2 observations, on this library's column, once per call (spatial/seam_condensed.mojo)."""
    var got = seam_condensed_distances(y, n, d, pdist_metric(metric))
    if not host_all_finite_list(got):  # a metric without a value for some pair (SciPy's own test, once per call)
        raise Error("ValueError: The condensed distance matrix must contain only finite values.")
    return got^


def linkage_given[O: ClusterOps](
    mut ops: O, mut given: GivenWords, condensed: Bool, metric: Int, optimal: Bool, mut held: List[Float32]
) raises -> Int:
    """What `linkage_run` reads of the call's `y`: its slot, or -1 and its words in `held`. The device's merge loop reads
    the slot (the words where they lie, for an array on the device); the host's loop reads a list, and so does pdist's
    run in the other library (spatial/seam_condensed.mojo), which a metric of its own and an optimal order need."""
    if (condensed or (metric < LINKAGE_METRIC_NAMED and not optimal)) and ops.agglo_on_device():
        return given.slot(ops)
    held = given.host(ops)
    return -1


def linkage_run[O: ClusterOps](
    mut ops: O, y: List[Float32], y_slot: Int, rows: Int, d: Int, condensed: Bool, method: Int, metric: Int, optimal: Bool
) raises -> List[Float64]:
    """SciPy's `linkage(y, method, metric, optimal_ordering)`: `y` is the condensed vector (`condensed`, `rows` its
    length) or the observations (rows x d, metric one of LINKAGE_METRIC_*, a `bodies.pdist_cell` code, or
    LINKAGE_METRIC_NAMED + PD_*, whose distances pdist's own run gives); `y_slot` (`linkage_given`) its slot when it is 0
    or more, and `y` is not read. Returns Z, (n - 1) x 4 float64 words row by
    row: the two merged ids (lower first; `optimal`: in the order of `optimal_turned`), the height, the new cluster's
    size."""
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
            raise Error(EMPTY_DISTANCES_TEXT)  # SciPy: pdist of fewer than two rows is empty, then `num_obs_y`
    var children = List[Int32]()
    var dist = List[Float32]()
    var components = 1
    var given = List[Float32]()  # the condensed distances this call formed, when it did
    if code >= LINKAGE_METRIC_NAMED:
        given = observed_distances(y, n, d, metric)
        agglo_tree(ops, given, n, d, method, LINKAGE_METRIC_CONDENSED, Float32(2), List[Float32](), -1, n - 1, children,
                   dist, components)
    else:
        agglo_tree(ops, y, n, d, method, code, Float32(2), List[Float32](), -1, n - 1, children, dist, components,
                   x_slot=y_slot)
    # SciPy sorts the merges of its MST and nearest-neighbour-chain methods (every method but centroid and median)
    var sorts = method != LINK_CENTROID and method != LINK_MEDIAN
    var z = linkage_matrix(children, dist, n, sorts)
    if optimal:
        var ds = y_slot
        if not condensed:
            if len(given) == 0:
                given = observed_distances(y, n, d, metric)
            ds = ops.put(given)
        elif ds < 0:
            ds = ops.put(y)
        optimal_turned(ops, z, ds, n)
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


def inconsistent_run[O: ClusterOps](mut ops: O, tree: LinkageTree, depth: Int) raises -> Int:
    """SciPy's `inconsistent(Z, d)`: the slot of R (m x 4 float32 words): per merge the mean and standard deviation of the
    heights of the merges at most d levels below it (itself included), their count, and its inconsistency
    coefficient."""
    _depth_admit(depth)
    var s = _tree_slots(ops, tree)
    var m = tree.n - 1
    var rs = ops.zeros(4 * m)
    ops.tree_walk(TREE_WALK_STATS, s.children, s.parent, s.hgt, s.hgt, 1, 0, tree.n, depth - 1, s.sizes, rs)
    return rs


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
    mut ops: O, tree: LinkageTree, t: Float64, criterion: Int, depth: Int, mut r: GivenWords, mut monocrit: GivenWords,
    mut own: List[Int32],
) raises -> Int:
    """SciPy's `fcluster(Z, t, criterion, depth, R, monocrit)`: the int slot of the flat cluster (1 ..) of each
    observation, numbered in SciPy's order (its depth-first walk); -1 when every observation is its own cluster, whose
    numbers are then `own`. `r` of no word: R is computed with `depth`; `monocrit` of no word: none given."""
    var n = tree.n
    var m = n - 1
    if criterion == FCLUSTER_MAXCLUST or criterion == FCLUSTER_MAXCLUST_MONOCRIT:
        if not (t >= 1.0):  # NaN, or below one cluster (SciPy reads out of bounds there)
            raise Error("ValueError: mojolearn fcluster: t is the most flat clusters for criterion 'maxclust' and "
                        + "'maxclust_monocrit' and must be at least 1, got " + String(t))
        if t >= Float64(n):
            # SciPy's own first answer: every observation its own cluster
            own = List[Int32](capacity=n)
            for i in range(n):  # small-loop(n labels, once per call)
                own.append(Int32(i + 1))
            return -1
    if (criterion == FCLUSTER_MONOCRIT or criterion == FCLUSTER_MAXCLUST_MONOCRIT) and monocrit.count != m:
        raise Error("ValueError: mojolearn fcluster: criterion 'monocrit' and 'maxclust_monocrit' threshold the "
                    + "array monocrit (n - 1 values, one per merge); monocrit is None")
    var s = _tree_slots(ops, tree)
    var mc: Int
    if criterion == FCLUSTER_INCONSISTENT:
        var rs: Int
        if r.count == 4 * m:
            inconsistency_admit(r.host(ops), m)
            rs = r.slot(ops)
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
        mc = monocrit.slot(ops)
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
    return labels


def leaves_list_run[O: ClusterOps](mut ops: O, tree: LinkageTree) raises -> Int:
    """SciPy's `leaves_list(Z)`: the int slot of the observations as the tree orders them left to right."""
    var s = _tree_slots(ops, tree)
    return _leaves_of(ops, s, tree.n)


def _leaves_of[O: ClusterOps](mut ops: O, s: _TreeSlots, n: Int) raises -> Int:
    var pos = ops.zeros_i(n)
    var start = ops.zeros_i(n - 1)
    var order = ops.zeros_i(n)
    ops.tree_order(s.children, s.parent, s.sizes, n, pos, start, order)
    return order


def merge_sizes_run[O: ClusterOps](mut ops: O, tree: LinkageTree) raises -> List[Int32]:
    """The number of leaves below each merge."""
    var s = _tree_slots(ops, tree)
    return ops.get_i(s.sizes, tree.n - 1)


def sizes_and_leaves_run[O: ClusterOps](mut ops: O, tree: LinkageTree, mut sizes: List[Int32]) raises -> List[Int32]:
    """`leaves_list_run`'s words, and `merge_sizes_run`'s answer in `sizes`, of one tree on the column."""
    var s = _tree_slots(ops, tree)
    sizes = ops.get_i(s.sizes, tree.n - 1)
    var order = _leaves_of(ops, s, tree.n)
    return ops.get_i(order, tree.n)


struct Leaders(Movable):
    """SciPy's `leaders`: the root node of each flat cluster and the cluster's number."""
    var nodes: List[Int32]
    var clusters: List[Int32]

    def __init__(out self, var nodes: List[Int32], var clusters: List[Int32]):
        self.nodes = nodes^
        self.clusters = clusters^


def leaders_run[O: ClusterOps](mut ops: O, tree: LinkageTree, given: Int) raises -> Leaders:
    """SciPy's `leaders(Z, T)`, T in the int slot `given`, only read: the nodes whose leaves carry one number of T and whose parent's do not, a merge's after
    those below it, its left child first (x_cluster/tree_bodies.mojo `tree_leader_key_cell`)."""
    var n = tree.n
    var s = _tree_slots(ops, tree)
    var pos = ops.zeros_i(n)
    var start = ops.zeros_i(n - 1)
    var order = ops.zeros_i(n)
    ops.tree_order(s.children, s.parent, s.sizes, n, pos, start, order)
    var nodes = ops.zeros_i(n)
    var clusters = ops.zeros_i(n)
    var count = ops.tree_leaders(s.children, s.parent, s.sizes, start, order, given, n, nodes, clusters)
    return Leaders(ops.get_i(nodes, count), ops.get_i(clusters, count))


# ---------------------------------------------------------------- optimal_leaf_ordering, cut_tree (lane w780)


def optimal_turned[O: ClusterOps](mut ops: O, mut z: List[Float64], ds: Int, n: Int) raises:
    """SciPy's `optimal_leaf_ordering(Z, y)`: the two children of some merges of `z` (m x 4) change places, so that the
    leaves left to right (`leaves_list`) have the least sum of distances between neighbours the tree allows; `ds` the
    slot of the condensed distances, only read. The root's children keep their places (an order and its mirror image cost the same). A tie
    takes the lowest leaf position (x_cluster/tree_bodies.mojo, `olo_*`); the sums are float32."""
    var m = n - 1
    var children = List[Int32](capacity=2 * m)
    var hgt = List[Float32](capacity=m)
    for t in range(m):  # small-loop(two words per merge, once per call)
        children.append(Int32(Int(z[4 * t])))
        children.append(Int32(Int(z[4 * t + 1])))
        hgt.append(Float32(z[4 * t + 2]))
    var tree = LinkageTree(n, children^, hgt^)
    var s = _tree_slots(ops, tree)
    var pos = ops.zeros_i(n)
    var start = ops.zeros_i(m)
    var order = ops.zeros_i(n)
    ops.tree_order(s.children, s.parent, s.sizes, n, pos, start, order)
    var sizes = ops.get_i(s.sizes, m)
    var pairs = List[Int](capacity=m)
    var left = 1
    for t in range(m):  # small-loop(one product per merge, once per call)
        var l = Int(tree.children[2 * t])
        var r = Int(tree.children[2 * t + 1])
        left = 1 if l < n else Int(sizes[l - n])
        pairs.append(left * (1 if r < n else Int(sizes[r - n])))
    var turned = ops.zeros_i(m)
    ops.tree_optimal(s.children, s.sizes, start, order, ds, n, left, pairs, turned)
    var flags = ops.get_i(turned, m)
    for t in range(m):  # small-loop(one compare per merge, once per call)
        if flags[t] != 0:
            var first = z[4 * t]
            z[4 * t] = z[4 * t + 1]
            z[4 * t + 1] = first


def merge_ranks(tree: LinkageTree, heights: List[Float64]) raises -> List[Int]:
    """The merges in the order SciPy's `cut_tree` applies them (`_order_cluster_tree`): by height; of equal heights the
    one its walk from the root (breadth first, right child before left) meets last comes first, so a merge follows the
    merges below it. Serial by nature (a walk), O(m) words once per call."""
    var n = tree.n
    var m = n - 1
    var walk = List[Int](capacity=m)
    walk.append(m - 1)
    var at = 0
    while at < len(walk):  # small-loop(every merge once)
        var t = walk[at]
        at += 1
        var r = Int(tree.children[2 * t + 1])
        var l = Int(tree.children[2 * t])
        if r >= n:
            walk.append(r - n)
        if l >= n:
            walk.append(l - n)
    var order = List[Int](capacity=m)
    for k in range(m):  # small-loop(the walk reversed)
        order.append(walk[m - 1 - k])
    stable_order_by[DType.float64](heights, order)
    return order^


def cut_tree_run[O: ClusterOps](
    mut ops: O, tree: LinkageTree, order: List[Int], applied: List[Int32]
) raises -> List[Int32]:
    """SciPy's `cut_tree`: per cut c (a row of the answer) the cluster number of each leaf after the first applied[c]
    merges of `order` (`merge_ranks`), numbered from 0 by each cluster's lowest leaf."""
    var n = tree.n
    var m = n - 1
    var low = List[Int32](capacity=m)
    var rank = List[Int32](length=m, fill=Int32(0))
    for t in range(m):  # small-loop(serial by nature: a merge's lowest leaf is the lower of its children's)
        var l = tree.children[2 * t]
        var r = tree.children[2 * t + 1]
        var a = l if Int(l) < n else low[Int(l) - n]
        var b = r if Int(r) < n else low[Int(r) - n]
        low.append(a if a < b else b)
        rank[order[t]] = Int32(t)
    var cs = ops.put_i(tree.children)
    var parent = ops.zeros_i(n + m)
    ops.tree_parent(cs, n, m, parent)
    var rs = ops.put_i(rank)
    var ls = ops.put_i(low)
    var cuts = len(applied)
    var batch = max(1, min(cuts, CUT_CELLS // n))
    var got = List[Int32](capacity=cuts * n)
    var c0 = 0
    while c0 < cuts:  # driver-loop: over the launches of at most CUT_CELLS cells
        var nc = min(batch, cuts - c0)
        var part = List[Int32](capacity=nc)
        for c in range(nc):  # small-loop(the launch's cuts)
            part.append(applied[c0 + c])
        var labels = ops.zeros_i(nc * n)
        var counts = ops.put_i(part)
        ops.tree_cut(parent, rs, ls, counts, n, nc, labels)
        var words = ops.get_i(labels, nc * n)
        got.extend(words^)
        c0 += nc
    return got^


def cophenet_run[O: ClusterOps](
    mut ops: O, tree: LinkageTree, mut y: GivenWords, has_y: Bool, mut c: Float64
) raises -> Int:
    """SciPy's `cophenet(Z, Y=None)`: the slot of the condensed cophenetic distances (the height of the merge joining each
    pair) and, with Y (the condensed distances Z came from), the cophenetic correlation coefficient `c`
    sum((Y - mean Y)(d - mean d)) / sqrt(sum (Y - mean Y)^2 sum (d - mean d)^2), from the five float-float folds of
    the column (`ClusterOps.sum_ff`: the same words on every column), finished in float64 with pinned products."""
    var n = tree.n
    var pairs = n * (n - 1) // 2
    if has_y and y.count != pairs:
        raise Error("ValueError: mojolearn cophenet: Y has " + String(y.count) + " distances for the "
                    + String(pairs) + " pairs of the linkage's " + String(n) + " observations")
    var s = _tree_slots(ops, tree)
    var pos = ops.zeros_i(n)
    var start = ops.zeros_i(n - 1)
    var order = ops.zeros_i(n)
    ops.tree_order(s.children, s.parent, s.sizes, n, pos, start, order)
    var ds = ops.zeros(pairs)
    ops.tree_cophenet(s.children, s.sizes, pos, start, order, s.hgt, n, ds)
    if has_y:
        var ys = y.slot(ops)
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
    return ds
