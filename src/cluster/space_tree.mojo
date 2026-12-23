# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPACE-PARTITIONING TREE of sklearn.neighbors' KDTree and BallTree (lane w738, 2026-12-23): one tree, its node
either a box (KDTree) or a ball (BallTree); its queries (`space_tree_knn`, `space_tree_radius`, `space_tree_two_point`,
`space_tree_density`) are written once over both.

A TREE IS A HOST STRUCTURE BY NATURE. A query is a walk whose next node depends on the distances found so far, which is
the shape a GPU is worst at (src/neighbors/NOT_IMPLEMENTED.tsv, the kd_tree row): the tree is built and walked on the
host's cores on every library, the GPU ones included, and the index a GPU searches is NearestNeighbors' (brute force,
or its random ball cover). No device route exists here, so none is claimed.

WHAT IS SEARCHED FOR IS THE BRUTE-FORCE ANSWER, BIT FOR BIT. No distance is defined here:
  the k nearest     the cells of the host k-NN search (neighbors/knn_host_predict.mojo `host_l2_expanded_cell_ptr`,
                    `host_metric_cell_ptr`), its composite (distance, index) key and its insertion
                    (neighbors/smallk_carry.mojo), so `query` answers what NearestNeighbors(algorithm='brute') answers
                    on every column;
  within a radius   the comparison distances of the radius search (`host_rbc_cmp_dist`, `rbc_cmp_bound`,
                    `rbc_true_dist`), so `query_radius` answers what NearestNeighbors.radius_neighbors answers;
  the metrics those two do not have (the boolean metrics, haversine): `pair_distance`, pairwise_distances' body.
Ties are broken by the lower row index everywhere.

A NODE IS LEFT OUT ONLY WHEN NO ROW IN IT COULD CHANGE THE ANSWER, counted in the float32 distances the search compares
and not in exact ones. The node's bound is made in float64 and then widened by the rounding the float32 distance can
have made (`_knn_floor`, `_radius_floor`, `_radius_ceiling`: the constants are derived beside them), and a bound equal
to the worst kept distance does not leave the node out (a tie may hold a lower index). A metric whose triangle
inequality fails (Bray-Curtis, Dice, minkowski below p = 1) has no bound: every leaf is read, and the answer is still
exact.

THE SPLIT is scikit-learn's (sklearn/neighbors/_binary_tree.pxi.tp `_recursive_build`, 1.9.1): node i has the children
2 i + 1 and 2 i + 2, a node is split at the middle of its widest feature, and the number of levels is
floor(log2(max(1, (n - 1) / leaf_size))) + 1. The rows of a node are ordered by (value, row index), a total order, so
the tree does not depend on how many cores built it.

PARALLEL. The build runs level by level: the units of a level (a node's feature, a node's split, a ball's radius) are
independent. The first levels hold few nodes, so their splits use few cores (one sort of the whole column at the
root): serial by nature, once per tree. Every query runs its rows on every core. No module state, no accelerator."""
from std.builtin.sort import sort
from std.math import inf, isfinite, sqrt
from std.memory import bitcast
from checks.numerics import ftz, identical_exp, identical_exp64, identical_log, identical_log64, identical_mul64, identical_pow64
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_list_ptr, host_predict_task_count_work, host_predict_chunk
from kde.host.kde_oracle import _kde_lse_row_chunked
from kde.impl.neighbors.kernel_density import compute_log_kernel, kde_float32_min, log_kernel_norm
from neighbors.impl.ball_cover.common import rbc_cmp_bound, rbc_true_dist
from neighbors.impl.distance.detail.distance_cells import (
    DPtr, pair_distance, PD_HAMMING, PD_JACCARD, PD_DICE, PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH,
    PD_HAVERSINE,
)
from neighbors.impl.distance.detail.distance_ops import (
    DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_L2_SQRT_UNEXPANDED, DIST_LINF, DIST_LP_UNEXPANDED, DIST_CANBERRA,
    DIST_BRAY_CURTIS,
)
from neighbors.knn_host_predict import (
    KNN_HOST_KEY_SENTINEL, host_l2_expanded_cell_ptr, host_metric_cell_ptr, host_rbc_cmp_dist, host_row_norm,
    host_twiddle_in,
)
from neighbors.smallk_carry import SmallkKeyList, smallk_carry_insert

#: a metric code of pairwise_distances (PD_*) in the tree's metric word: TREE_METRIC_PD + PD_*; below it the k-NN
#: search's DIST_* codes
comptime TREE_METRIC_PD = 100

#: how a metric bounds a node
comptime TREE_FORM_L2 = 0     # euclidean: bounds in squared space
comptime TREE_FORM_L1 = 1
comptime TREE_FORM_LINF = 2
comptime TREE_FORM_LP = 3     # minkowski, p >= 1: bounds in the space of the p-th powers
comptime TREE_FORM_PAIR = 4   # another true metric: the distance to the ball's centre, its radius and a margin
comptime TREE_FORM_SCAN = 5   # no triangle inequality: no bound

comptime _INF = inf[DType.float64]()
#: 2 ** -23 is a float32 step at 1; the bounds below count in units of twice that
comptime _STEP = 2.384185791015625e-07
#: four times the smallest normal float32: what a flushed operand and a flushed result can take from one term
comptime _TINY = 4.7e-38
comptime _F32_LARGE = 3.5e38


struct SpaceTree(Copyable, Movable, Defaultable):
    """One fitted tree (module note)."""
    var ball: Bool
    var leaf_size: Int
    var n: Int
    var d: Int
    var levels: Int
    var nodes: Int
    var metric: Int
    var form: Int
    var p: Float32
    # the rows in leaf order, their numbers in the caller's order and (euclidean) their squared norms
    var rows: List[Float32]
    var order: List[Int32]
    var norms: List[Float32]
    # node i holds the rows [start[i], stop[i])
    var start: List[Int32]
    var stop: List[Int32]
    # the box [low, high] of a KDTree's node; the centre (in `low`) and `radius` of a BallTree's
    var low: List[Float32]
    var high: List[Float32]
    var radius: List[Float64]
    # the largest squared norm in the node (euclidean: `_knn_floor`)
    var heavy: List[Float64]

    def __init__(out self):
        self.ball = False
        self.leaf_size = 40
        self.n = 0
        self.d = 0
        self.levels = 0
        self.nodes = 0
        self.metric = DIST_L2_SQRT_EXPANDED
        self.form = TREE_FORM_L2
        self.p = Float32(2.0)
        self.rows = List[Float32]()
        self.order = List[Int32]()
        self.norms = List[Float32]()
        self.start = List[Int32]()
        self.stop = List[Int32]()
        self.low = List[Float32]()
        self.high = List[Float32]()
        self.radius = List[Float64]()
        self.heavy = List[Float64]()

    @always_inline
    def is_leaf(self, node: Int) -> Bool:
        return 2 * node + 1 >= self.nodes


struct _Keys(SmallkKeyList):
    """The k smallest keys of one query, in a list this walk owns."""
    var keys: List[UInt64]

    def __init__(out self, k: Int):
        self.keys = List[UInt64](length=k, fill=KNN_HOST_KEY_SENTINEL)

    @always_inline
    def key(self, slot: Int) -> UInt64:
        return self.keys[slot]

    @always_inline
    def set_key(mut self, slot: Int, value: UInt64):
        self.keys[slot] = value

    def reset(mut self):
        for s in range(len(self.keys)):  # small-loop(k, once per query)
            self.keys[s] = KNN_HOST_KEY_SENTINEL


# ---------------------------------------------------------------- the metric


def space_tree_form(metric: Int) -> Int:
    """How `metric` bounds a node (TREE_FORM_*)."""
    if metric == DIST_L2_SQRT_EXPANDED:
        return TREE_FORM_L2
    if metric == DIST_L1:
        return TREE_FORM_L1
    if metric == DIST_LINF:
        return TREE_FORM_LINF
    if metric == DIST_LP_UNEXPANDED:
        return TREE_FORM_LP
    if metric == DIST_BRAY_CURTIS or metric == TREE_METRIC_PD + PD_DICE:
        return TREE_FORM_SCAN  # neither satisfies the triangle inequality
    return TREE_FORM_PAIR


def space_tree_boolean(metric: Int) -> Bool:
    """The metrics of truth values: their cells read a row as its nonzero pattern (scikit-learn's DistanceMetric), so
    the tree holds 0 and 1: its splits and its balls' centres are then the pattern's, and its balls small."""
    var m = metric - TREE_METRIC_PD
    return (m == PD_JACCARD or m == PD_DICE or m == PD_ROGERSTANIMOTO or m == PD_RUSSELLRAO or m == PD_SOKALSNEATH)


def space_tree_truth(mut rows: List[Float32]):
    """Every word replaced by its truth value."""
    var n = len(rows)
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _words(t: Int) {mut rows, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's words)
            rows[i] = Float32(1.0) if rows[i] != Float32(0.0) else Float32(0.0)

    host_parallelize(_words, tasks)


@always_inline
def _pair[M: Int](x: DPtr, xo: Int, y: DPtr, yo: Int, d: Int) -> Float32:
    """pairwise_distances' body of metric M, unweighted."""
    return pair_distance[M, False](x, xo, y, yo, d, x, x, Float32(2.0), Float32(1.0), Float32(0.0), False, False)


def _pair_metric(metric: Int, a: HostF32Ptr, i: Int, b: HostF32Ptr, j: Int, d: Int) -> Float32:
    """Row i of a against row j of b under one of pairwise_distances' metrics (`metric` a PD_* code)."""
    var x = rebind[DPtr](a)
    var y = rebind[DPtr](b)
    if metric == PD_HAMMING:
        return _pair[PD_HAMMING](x, i * d, y, j * d, d)
    if metric == PD_JACCARD:
        return _pair[PD_JACCARD](x, i * d, y, j * d, d)
    if metric == PD_DICE:
        return _pair[PD_DICE](x, i * d, y, j * d, d)
    if metric == PD_ROGERSTANIMOTO:
        return _pair[PD_ROGERSTANIMOTO](x, i * d, y, j * d, d)
    if metric == PD_RUSSELLRAO:
        return _pair[PD_RUSSELLRAO](x, i * d, y, j * d, d)
    if metric == PD_SOKALSNEATH:
        return _pair[PD_SOKALSNEATH](x, i * d, y, j * d, d)
    return _pair[PD_HAVERSINE](x, i * d, y, j * d, d)


@always_inline
def _distance(t: SpaceTree, q: List[Float32], i: Int, qn: Float32, col: Int) -> Float32:
    """The k-NN search's distance of query row i to the tree's row `col` (leaf order); `qn` the query's squared norm
    (read by the euclidean form only)."""
    if t.form == TREE_FORM_L2:
        return host_l2_expanded_cell_ptr(host_list_ptr(q), i, host_list_ptr(t.rows), col, t.d, qn, t.norms[col], True)
    if t.metric >= TREE_METRIC_PD:
        return _pair_metric(t.metric - TREE_METRIC_PD, host_list_ptr(q), i, host_list_ptr(t.rows), col, t.d)
    return host_metric_cell_ptr(host_list_ptr(q), i, host_list_ptr(t.rows), col, t.d, Float32(0.0), Float32(0.0),
                                t.metric, t.p)


@always_inline
def _cover_code(t: SpaceTree) -> Int:
    """The radius search's code of the tree's metric (its euclidean distance is summed directly)."""
    return DIST_L2_SQRT_UNEXPANDED if t.form == TREE_FORM_L2 else t.metric


@always_inline
def _radius_distance(t: SpaceTree, q: List[Float32], i: Int, col: Int) -> Float32:
    """The radius search's comparison distance (squared for the euclidean form)."""
    if t.form <= TREE_FORM_LP:
        return host_rbc_cmp_dist(q, i * t.d, t.rows, col * t.d, t.d, _cover_code(t), t.p)
    return _distance(t, q, i, Float32(0.0), col)


# ---------------------------------------------------------------- the bounds


def _exact_distance(form: Int, p: Float64, a: List[Float32], ao: Int, b: List[Float32], bo: Int, d: Int) -> Float64:
    """The distance of two rows in float64 (the L2, L1, Linf and Lp forms)."""
    var acc = 0.0
    for j in range(d):  # native data loop (one row's features)
        var g = abs(Float64(a[ao + j]) - Float64(b[bo + j]))
        if form == TREE_FORM_L2:
            acc += identical_mul64(g, g)
        elif form == TREE_FORM_L1:
            acc += g
        elif form == TREE_FORM_LINF:
            acc = max(acc, g)
        elif g > 0.0:
            acc += identical_pow64(g, p)
    if form == TREE_FORM_L2:
        return sqrt(acc)
    if form == TREE_FORM_LP:
        return identical_pow64(acc, 1.0 / p) if acc > 0.0 and isfinite(acc) else acc
    return acc


def _node_span(t: SpaceTree, node: Int, q: List[Float32], i: Int, mut near: Float64, mut far: Float64):
    """The exact range of the distances of query row i to the rows a node can hold: squared for the L2 form, p-th
    powers for Lp, the distance itself for the others. A form without a bound answers [0, inf)."""
    near = 0.0
    far = _INF
    if t.form == TREE_FORM_SCAN:
        return
    var d = t.d
    var p = Float64(t.p)
    if t.form == TREE_FORM_PAIR:
        var centre = Float64(_centre_distance(t, q, i, node))
        near = max(centre - t.radius[node] - _margin(t), 0.0)
        far = centre + t.radius[node] + _margin(t)
        return
    if t.ball:
        var centre = _exact_distance(t.form, p, q, i * d, t.low, node * d, d)
        var reach = (centre + t.radius[node]) * (1.0 + 1e-12)
        if not isfinite(reach):
            return
        var gap = max(centre * (1.0 - 1e-12) - t.radius[node], 0.0)
        if t.form == TREE_FORM_L2:
            near = identical_mul64(gap, gap)
            far = identical_mul64(reach, reach)
        elif t.form == TREE_FORM_LP:
            near = identical_pow64(gap, p) if gap > 0.0 else 0.0
            far = identical_pow64(reach, p) if reach > 0.0 else 0.0
        else:
            near = gap
            far = reach
        return
    far = 0.0
    for j in range(d):  # native data loop (one box's sides)
        var x = Float64(q[i * d + j])
        var below = Float64(t.low[node * d + j]) - x
        var above = x - Float64(t.high[node * d + j])
        var gap = max(max(below, above), 0.0)
        var reach = max(abs(below), abs(above))
        if t.form == TREE_FORM_L2:
            near += identical_mul64(gap, gap)
            far += identical_mul64(reach, reach)
        elif t.form == TREE_FORM_L1:
            near += gap
            far += reach
        elif t.form == TREE_FORM_LINF:
            near = max(near, gap)
            far = max(far, reach)
        else:
            if gap > 0.0:
                near += identical_pow64(gap, p)
            if reach > 0.0:
                far += identical_pow64(reach, p)


@always_inline
def _centre_distance(t: SpaceTree, q: List[Float32], i: Int, node: Int) -> Float32:
    """Query row i to a ball's centre under a TREE_FORM_PAIR metric, the k-NN search's own distance."""
    if t.metric >= TREE_METRIC_PD:
        return _pair_metric(t.metric - TREE_METRIC_PD, host_list_ptr(q), i, host_list_ptr(t.low), node, t.d)
    return host_metric_cell_ptr(host_list_ptr(q), i, host_list_ptr(t.low), node, t.d, Float32(0.0), Float32(0.0),
                                t.metric, t.p)


@always_inline
def _margin(t: SpaceTree) -> Float64:
    """What the roundings of the three distances of a TREE_FORM_PAIR bound can add up to. The boolean metrics and
    Hamming are quotients of counts in [0, 1]; Canberra is a sum of d terms in [0, 1], each and their sum rounded.
    Haversine takes twice the arcsine of a root: near a half turn a step of 1e-6 under the root moves the angle by its
    root, 1e-3, three times over with the two factors of 2."""
    if t.metric == TREE_METRIC_PD + PD_HAVERSINE:
        return 1e-2
    var terms = Float64(t.d) if t.metric == DIST_CANBERRA else 1.0
    return 4.0 * _STEP * (Float64(t.d) + 8.0) * terms


@always_inline
def _slack(t: SpaceTree) -> Float64:
    """The relative rounding of a float32 sum of d terms, twice over; the powers of the Lp form carry the power
    function's own error with them."""
    if t.form == TREE_FORM_LP:
        return 1e-6 * (Float64(t.d) + 32.0)
    return _STEP * (Float64(t.d) + 8.0)


def _root(t: SpaceTree, value: Float64) -> Float64:
    """A bound of the Lp form's powers as a distance; past float32's range the computed sum is infinite."""
    if value <= 0.0:
        return 0.0
    if value > _F32_LARGE:
        return _INF
    return identical_pow64(value, 1.0 / Float64(t.p))


def _knn_floor(t: SpaceTree, near: Float64, qn: Float32, node: Int) -> Float64:
    """A number no k-NN distance computed for a row of the node is below. The euclidean cell computes
    |q|^2 + |y|^2 - 2 q.y in float32: each of the three sums is off by at most (d + 4) half steps of its terms'
    magnitudes, and |2 q.y| <= |q|^2 + |y|^2, so the squared distance is off by less than
    (d + 8) steps * (|q|^2 + |y|^2); the other forms' folds are monotone and off by their relative rounding only."""
    if t.form >= TREE_FORM_PAIR:
        return near
    var low = near * (1.0 - _slack(t)) - _TINY * (Float64(t.d) + 2.0)
    if t.form == TREE_FORM_L2:
        low -= _STEP * (Float64(t.d) + 8.0) * (Float64(qn) + t.heavy[node])
        return sqrt(low) * (1.0 - 1e-6) if low > 0.0 else 0.0
    if t.form == TREE_FORM_LP:
        return _root(t, low) * (1.0 - 2e-5)
    return max(low, 0.0)


def _radius_floor(t: SpaceTree, near: Float64) -> Float64:
    """A number no comparison distance of the radius search is below (squared for the euclidean form, whose terms are
    summed directly: a relative rounding)."""
    if t.form >= TREE_FORM_PAIR:
        return near
    var low = near * (1.0 - _slack(t)) - _TINY * (Float64(t.d) + 2.0)
    if t.form == TREE_FORM_LP:
        return _root(t, low) * (1.0 - 2e-5)
    return max(low, 0.0)


def _radius_ceiling(t: SpaceTree, far: Float64) -> Float64:
    """A number no comparison distance of the radius search is above."""
    if t.form >= TREE_FORM_PAIR:
        return far
    var high = far * (1.0 + _slack(t)) + _TINY * (Float64(t.d) + 2.0)
    if high > 3.4e38:
        return _INF  # the float32 sum may have overflowed
    if t.form == TREE_FORM_LP:
        return _root(t, high) * (1.0 + 2e-5)
    return high


# ---------------------------------------------------------------- the build


def space_tree_build(var rows: List[Float32], n: Int, d: Int, ball: Bool, leaf_size: Int, metric: Int,
                     p: Float32) -> SpaceTree:
    """The tree of `n` x `d` rows (finite; the truth values of a boolean metric; moved into the metric's space where
    the metric has one: neighbors/metric_space.mojo). The caller checked the sizes."""
    var t = SpaceTree()
    t.ball = ball
    t.leaf_size = leaf_size
    t.n = n
    t.d = d
    t.metric = metric
    t.form = space_tree_form(metric)
    if t.form == TREE_FORM_LP and p < Float32(1.0):
        t.form = TREE_FORM_SCAN  # below 1 the triangle inequality fails
    t.p = p
    # the largest L with leaf_size * 2 ** (L - 1) <= n - 1, 1 when there is none
    var levels = 1
    var reach = min(leaf_size, n) * 2
    while reach <= n - 1:  # small-loop(log2 n: the levels)
        levels += 1
        reach *= 2
    t.levels = levels
    t.nodes = (1 << levels) - 1
    var nodes = t.nodes
    var order = List[Int32](capacity=n)
    for i in range(n):  # native data loop (the row numbers, once per tree)
        order.append(Int32(i))
    var start = List[Int32](length=nodes, fill=Int32(0))
    var stop = List[Int32](length=nodes, fill=Int32(0))
    stop[0] = Int32(n)
    var low = List[Float32](length=nodes * d, fill=Float32(0.0))
    var high = List[Float32](length=nodes * d, fill=Float32(0.0))
    var centre = List[Float32](length=nodes * d if ball else 1, fill=Float32(0.0))
    var truth = space_tree_boolean(metric)
    for level in range(levels):  # driver-loop: over the tree's levels, each made from the one above
        var first = (1 << level) - 1
        var count = 1 << level

        def _side(u: Int) {imm rows, imm order, imm start, imm stop, mut low, mut high, mut centre, imm first, imm d,
                           imm ball, imm truth}:
            var node = first + u // d
            var j = u - (u // d) * d
            var a = Int(start[node])
            var b = Int(stop[node])
            var least = rows[Int(order[a]) * d + j]
            var most = least
            var total = 0.0
            for r in range(a, b):  # native data loop (this node's rows, one feature)
                var v = rows[Int(order[r]) * d + j]
                least = min(least, v)
                most = max(most, v)
                total += Float64(v)
            low[node * d + j] = least
            high[node * d + j] = most
            if ball:
                var mean = total / Float64(b - a)
                if truth:
                    mean = 1.0 if mean >= 0.5 else 0.0
                centre[node * d + j] = Float32(mean)

        host_parallelize(_side, count * d, n * d)
        if level + 1 == levels:
            break

        def _split(u: Int) {imm rows, mut order, mut start, mut stop, imm low, imm high, imm first, imm d}:
            var node = first + u
            var a = Int(start[node])
            var b = Int(stop[node])
            var widest = 0
            var spread = Float32(-1.0)
            for j in range(d):  # native data loop (the node's sides)
                var s = high[node * d + j] - low[node * d + j]
                if s > spread:
                    spread = s
                    widest = j
            var keys = List[UInt64](capacity=b - a)
            for r in range(a, b):  # native data loop (this node's rows)
                var row = UInt32(order[r])
                keys.append((UInt64(host_twiddle_in(rows[Int(row) * d + widest])) << UInt64(32)) | UInt64(row))
            sort(keys)
            for r in range(a, b):  # native data loop (this node's rows)
                order[r] = Int32(Int(keys[r - a] & UInt64(4294967295)))
            var middle = a + (b - a) // 2
            start[2 * node + 1] = Int32(a)
            stop[2 * node + 1] = Int32(middle)
            start[2 * node + 2] = Int32(middle)
            stop[2 * node + 2] = Int32(b)

        host_parallelize(_split, count, n * (levels - level + 4))
    # the rows in leaf order, with their norms
    var placed = List[Float32](length=n * d, fill=Float32(0.0))
    var norms = List[Float32](length=n if t.form == TREE_FORM_L2 else 1, fill=Float32(0.0))
    var normed = t.form == TREE_FORM_L2
    var tasks = max(host_predict_task_count_work(n, 3 * n * d), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _place(c: Int) {imm rows, imm order, mut placed, mut norms, imm normed, imm n, imm d, imm chunk}:
        for r in range(c * chunk, min((c + 1) * chunk, n)):  # native data loop (this task's rows)
            var source = Int(order[r]) * d
            for j in range(d):  # native data loop (one row's features)
                placed[r * d + j] = rows[source + j]
            if normed:
                norms[r] = host_row_norm(placed, r, d)

    host_parallelize(_place, tasks)
    swap(t.rows, placed)
    swap(t.norms, norms)
    swap(t.order, order)
    swap(t.start, start)
    swap(t.stop, stop)
    if ball:
        swap(t.low, centre)
    else:
        swap(t.low, low)
        swap(t.high, high)
    # each node's radius and its largest squared norm
    var radius = List[Float64](length=nodes, fill=0.0)
    var heavy = List[Float64](length=nodes, fill=0.0)

    def _reach(node: Int) {imm t, mut radius, mut heavy}:
        var far = 0.0
        var most = 0.0
        for r in range(Int(t.start[node]), Int(t.stop[node])):  # native data loop (this node's rows)
            if t.form == TREE_FORM_L2:
                most = max(most, Float64(t.norms[r]))
            if t.ball and t.form <= TREE_FORM_LP:
                far = max(far, _exact_distance(t.form, Float64(t.p), t.rows, r * t.d, t.low, node * t.d, t.d))
            elif t.ball and t.form == TREE_FORM_PAIR:
                far = max(far, Float64(_centre_distance(t, t.rows, r, node)))
        radius[node] = far * (1.0 + 1e-12)
        heavy[node] = most

    host_parallelize(_reach, nodes, n * d * levels)
    swap(t.radius, radius)
    swap(t.heavy, heavy)
    return t^


def space_tree_leaves_hold(t: SpaceTree) -> Bool:
    """Whether the node table is consistent (a loaded tree is rebuilt from its rows, so this only guards a caller)."""
    return t.nodes > 0 and len(t.start) == t.nodes and Int(t.stop[0]) == t.n


# ---------------------------------------------------------------- the k nearest


def space_tree_knn(t: SpaceTree, q: List[Float32], nq: Int, k: Int, breadth_first: Bool, mut dist: List[Float32],
                   mut ids: List[Int64]):
    """The k nearest rows of each of `nq` queries, nearest first, a tie the lower row number first: `dist` and `ids`
    nq x k. `breadth_first` walks the nodes level by level instead of the nearer child first: the same answer (every
    node left out holds no answer), another order of work."""
    # a walk reads at least one leaf and usually a few: the grain rule's estimate, never a bound
    var tasks = max(host_predict_task_count_work(nq, nq * min(t.n, 8 * t.leaf_size) * max(t.d, 1)), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _rows(c: Int) {imm t, imm q, mut dist, mut ids, imm nq, imm k, imm breadth_first, imm chunk}:
        var best = _Keys(k)
        var nodes = List[Int]()
        var floors = List[Float64]()
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            _knn_walk(t, q, i, k, breadth_first, best, nodes, floors)
            for s in range(k):  # small-loop(k: one query's answer)
                var key = best.keys[s]
                dist[i * k + s] = _key_distance(key)
                ids[i * k + s] = Int64(key & UInt64(4294967295))

    host_parallelize(_rows, tasks)


@always_inline
def _key_distance(key: UInt64) -> Float32:
    """The distance in a composite key (non-negative: only its sign bit was flipped); an empty slot reads as a NaN,
    which no bound is above."""
    return bitcast[DType.float32](UInt32(key >> UInt64(32)) ^ UInt32(0x80000000))


def _knn_walk(t: SpaceTree, q: List[Float32], i: Int, k: Int, breadth_first: Bool, mut best: _Keys,
              mut nodes: List[Int], mut floors: List[Float64]):
    """One query's walk: `best` holds its k keys at the end; `nodes` / `floors` are this task's scratch."""
    best.reset()
    nodes.clear()
    floors.clear()
    var qn = host_row_norm(q, i, t.d) if t.form == TREE_FORM_L2 else Float32(0.0)
    var near = 0.0
    var far = 0.0
    nodes.append(0)
    floors.append(0.0)
    var head = 0
    while head < len(nodes):  # the walk: until no node is left
        var node: Int
        var floor: Float64
        if breadth_first:
            node = nodes[head]
            floor = floors[head]
            head += 1
        else:
            node = nodes.pop()
            floor = floors.pop()
        if floor > Float64(_key_distance(best.keys[k - 1])):
            continue
        if t.is_leaf(node):
            for col in range(Int(t.start[node]), Int(t.stop[node])):  # native data loop (one leaf's rows)
                var v = _distance(t, q, i, qn, col)
                smallk_carry_insert(best, (UInt64(host_twiddle_in(v)) << UInt64(32)) | UInt64(UInt32(t.order[col])), k)
            continue
        _node_span(t, 2 * node + 1, q, i, near, far)
        var left = _knn_floor(t, near, qn, 2 * node + 1)
        _node_span(t, 2 * node + 2, q, i, near, far)
        var right = _knn_floor(t, near, qn, 2 * node + 2)
        # the depth-first walk takes the last node first: the nearer child is pushed last
        var right_first = right < left
        nodes.append(2 * node + 1 if right_first else 2 * node + 2)
        floors.append(left if right_first else right)
        nodes.append(2 * node + 2 if right_first else 2 * node + 1)
        floors.append(right if right_first else left)


# ---------------------------------------------------------------- within a radius


def space_tree_radius(t: SpaceTree, q: List[Float32], nq: Int, r: List[Float64], want_rows: Bool, want_distance: Bool,
                      by_distance: Bool, mut counts: List[Int64], mut hits: List[List[UInt64]]):
    """The rows within r of each query (r one value, or one per query): `counts` nq row counts and, with `want_rows`,
    `hits` one list per query of (row number << 32 | the bits of its distance), in ascending row number, or with
    `by_distance` by (distance, row number). The distances are computed for a node wholly inside only when they are
    wanted."""
    var tasks = max(host_predict_task_count_work(nq, nq * min(t.n, 8 * t.leaf_size) * max(t.d, 1)), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _rows(c: Int) {imm t, imm q, imm r, imm want_rows, imm want_distance, imm by_distance, mut counts, mut hits,
                       imm nq, imm chunk}:
        var nodes = List[Int]()
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            var found = List[UInt64]()
            counts[i] = Int64(_radius_walk(t, q, i, r[i] if len(r) > 1 else r[0], want_rows, want_distance, nodes,
                                           found))
            if not want_rows:
                continue
            if by_distance:
                for s in range(len(found)):  # native data loop (one query's rows): the distance half first
                    var bits = UInt32(found[s] & UInt64(4294967295))
                    found[s] = (UInt64(bits) << UInt64(32)) | (found[s] >> UInt64(32))
            sort(found)
            if by_distance:
                for s in range(len(found)):  # native data loop (one query's rows)
                    found[s] = (found[s] << UInt64(32)) | (found[s] >> UInt64(32))
            swap(hits[i], found)

    host_parallelize(_rows, tasks)


def _radius_walk(t: SpaceTree, q: List[Float32], i: Int, r: Float64, want_rows: Bool, want_distance: Bool,
                 mut nodes: List[Int], mut found: List[UInt64]) -> Int:
    """One query's rows within r (inclusive); returns their count."""
    if not (r >= 0.0):
        return 0
    var code = _cover_code(t)
    var bound = rbc_cmp_bound(code, Float32(r))
    var count = 0
    var near = 0.0
    var far = 0.0
    nodes.clear()
    nodes.append(0)
    while len(nodes) > 0:  # the walk: until no node is left
        var node = nodes.pop()
        _node_span(t, node, q, i, near, far)
        if _radius_floor(t, near) > Float64(bound):
            continue
        var a = Int(t.start[node])
        var b = Int(t.stop[node])
        var inside = _radius_ceiling(t, far) <= Float64(bound)
        if inside and not want_distance:
            count += b - a
            if want_rows:
                for col in range(a, b):  # native data loop (one node's rows)
                    found.append(UInt64(UInt32(t.order[col])) << UInt64(32))
            continue
        if not t.is_leaf(node):
            nodes.append(2 * node + 2)
            nodes.append(2 * node + 1)
            continue
        for col in range(a, b):  # native data loop (one leaf's rows)
            var v = _radius_distance(t, q, i, col)
            if v <= bound:
                count += 1
                if want_rows:
                    var bits = bitcast[DType.uint32](rbc_true_dist(code, v)) if want_distance else UInt32(0)
                    found.append((UInt64(UInt32(t.order[col])) << UInt64(32)) | UInt64(bits))
    return count


def space_tree_two_point(t: SpaceTree, q: List[Float32], nq: Int, r: List[Float64]) -> List[Int64]:
    """For each r the number of (query, row) pairs at a distance of at most r, in the caller's order of r. One walk a
    query for all the radii: a node wholly inside radius j is counted for it without reading its rows."""
    var m = len(r)
    # the radii ascending, a tie the earlier one first; a radius below zero (or a NaN) holds no pair
    var kept = List[Int]()
    for j in range(m):  # small-loop(the caller's radii)
        if r[j] >= 0.0:
            var at = len(kept)
            kept.append(j)
            while at > 0 and r[kept[at - 1]] > r[j]:
                kept[at] = kept[at - 1]
                at -= 1
            kept[at] = j
    var radii = len(kept)
    var totals = List[Int64](length=m, fill=Int64(0))
    if radii == 0 or nq == 0:
        return totals^
    var code = _cover_code(t)
    var bounds = List[Float32](capacity=radii)
    for j in range(radii):  # small-loop(the caller's radii)
        bounds.append(rbc_cmp_bound(code, Float32(r[kept[j]])))
    var tasks = max(host_predict_task_count_work(nq, nq * min(t.n, 8 * t.leaf_size) * max(t.d, 1)), 1)
    var chunk = host_predict_chunk(nq, tasks)
    var parts = List[Int64](length=tasks * radii, fill=Int64(0))

    def _rows(c: Int) {imm t, imm q, imm bounds, mut parts, imm nq, imm radii, imm chunk}:
        var counts = List[Int64](length=radii, fill=Int64(0))
        var nodes = List[Int]()
        var least = List[Int]()
        var most = List[Int]()
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            _two_point_walk(t, q, i, bounds, counts, nodes, least, most)
        for j in range(radii):  # small-loop(the caller's radii)
            parts[c * radii + j] = counts[j]

    host_parallelize(_rows, tasks)
    for c in range(tasks):  # driver-loop: over the tasks' counts (exact integers)
        for j in range(radii):  # small-loop(the caller's radii)
            totals[kept[j]] += parts[c * radii + j]
    return totals^


def _two_point_walk(t: SpaceTree, q: List[Float32], i: Int, bounds: List[Float32], mut counts: List[Int64],
                    mut nodes: List[Int], mut least: List[Int], mut most: List[Int]):
    """One query's pairs added to `counts` (the ascending `bounds`): a node carries the range of radii it still
    decides."""
    nodes.clear()
    least.clear()
    most.clear()
    nodes.append(0)
    least.append(0)
    most.append(len(bounds))
    var near = 0.0
    var far = 0.0
    while len(nodes) > 0:  # the walk: until no node is left
        var node = nodes.pop()
        var a = least.pop()
        var b = most.pop()
        _node_span(t, node, q, i, near, far)
        var floor = _radius_floor(t, near)
        var ceiling = _radius_ceiling(t, far)
        while a < b and floor > Float64(bounds[a]):  # small-loop(the radii the node is outside of)
            a += 1
        while a < b and ceiling <= Float64(bounds[b - 1]):  # small-loop(the radii the node is wholly inside of)
            counts[b - 1] += Int64(t.stop[node] - t.start[node])
            b -= 1
        if a == b:
            continue
        if not t.is_leaf(node):
            for child in range(2):  # small-loop(the two children)
                nodes.append(2 * node + 1 + child)
                least.append(a)
                most.append(b)
            continue
        for col in range(Int(t.start[node]), Int(t.stop[node])):  # native data loop (one leaf's rows)
            var v = _radius_distance(t, q, i, col)
            var j = b - 1
            while j >= a and v <= bounds[j]:  # small-loop(the radii that hold this pair)
                counts[j] += 1
                j -= 1


# ---------------------------------------------------------------- the kernel density


def space_tree_density(t: SpaceTree, features: Int, q: List[Float32], nq: Int, h: Float32, kernel: Int, atol: Float64,
                       rtol: Float64, weights: List[Float32], breadth_first: Bool,
                       return_log: Bool) raises -> List[Float32]:
    """The kernel density sum over the rows at each query, sum_i w_i K(d_i, h) (not divided by the rows, as
    scikit-learn's kernel_density): KernelDensity's log-kernels, norm and log-sum-exp (kde/), over the rows in the
    caller's order, so with nothing left out it is KernelDensity's sum. `weights` (empty: ones) are the rows' weights
    in the caller's order.

    WHAT IS LEFT OUT: a node beyond a compact kernel's support (its terms are zero), and a node whose largest possible
    kernel value is at most atol / (W norm) + rtol K(the farthest row): over all the rows of such nodes the sum loses
    less than atol + rtol times the true value, W being the weights' total (scikit-learn's bound on the answer)."""
    var norm = log_kernel_norm(kernel, h, features)
    var weighted = len(weights) > 0
    var total = Float64(t.n)
    var logs = List[Float32]()
    if weighted:
        total = 0.0
        logs = List[Float32](capacity=t.n)
        for i in range(t.n):  # native data loop (the rows' weights, once per call)
            total += Float64(weights[i])
            logs.append(ftz(identical_log(weights[i])) if weights[i] > Float32(0.0) else bitcast[DType.float32](
                UInt32(0xFF800000)))
    var absolute = 0.0
    if atol > 0.0 and total > 0.0:
        absolute = identical_mul64(atol / total, identical_exp64(Float64(norm)))
    var dst = List[Float32](length=max(nq, 1), fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(nq, nq * t.n * max(t.d, 1)), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _rows(c: Int) {imm t, imm q, mut dst, imm logs, imm weighted, imm h, imm kernel, imm norm, imm absolute,
                       imm rtol, imm breadth_first, imm return_log, imm nq, imm chunk}:
        var none = bitcast[DType.float32](UInt32(0xFF800000))
        var row = List[Float32](length=t.n, fill=none)
        var nodes = List[Int]()
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            for s in range(t.n):  # native data loop (one query's terms: none yet)
                row[s] = none
            _density_walk(t, q, i, h, kernel, absolute, rtol, logs, weighted, breadth_first, nodes, row)
            var sum = _kde_lse_row_chunked(host_list_ptr(row), t.n)[1]
            var value = none if sum == none else ftz(sum - norm)
            dst[i] = value if return_log else (Float32(0.0) if value == none else ftz(identical_exp(value)))

    host_parallelize(_rows, tasks)
    return dst^


def _true(t: SpaceTree, value: Float64) -> Float64:
    """A bound of the radius search's comparison space as a distance."""
    return sqrt(value) if t.form == TREE_FORM_L2 else value


def _density_walk(t: SpaceTree, q: List[Float32], i: Int, h: Float32, kernel: Int, absolute: Float64, rtol: Float64,
                  logs: List[Float32], weighted: Bool, breadth_first: Bool, mut nodes: List[Int],
                  mut row: List[Float32]):
    """One query's log-kernel terms written into `row` at their rows' numbers (a term left out stays -inf)."""
    var outside = kde_float32_min()  # a compact kernel's value beyond its support
    var near = 0.0
    var far = 0.0
    _node_span(t, 0, q, i, near, far)
    var cut = absolute
    if rtol > 0.0:
        var farthest = _true(t, _radius_ceiling(t, far))
        if isfinite(farthest):
            var least = compute_log_kernel(Float32(farthest), h, kernel)
            if least != outside:
                cut += identical_mul64(rtol, identical_exp64(Float64(least)))
    var log_cut = identical_log64(cut) if cut > 0.0 else -_INF
    var code = _cover_code(t)
    nodes.clear()
    nodes.append(0)
    var head = 0
    while head < len(nodes):  # the walk: until no node is left
        var node: Int
        if breadth_first:
            node = nodes[head]
            head += 1
        else:
            node = nodes.pop()
        _node_span(t, node, q, i, near, far)
        var nearest = compute_log_kernel(Float32(_true(t, _radius_floor(t, near)) * (1.0 - 1e-6)), h, kernel)
        if nearest == outside or Float64(nearest) <= log_cut:
            continue
        if not t.is_leaf(node):
            nodes.append(2 * node + 2)
            nodes.append(2 * node + 1)
            continue
        for col in range(Int(t.start[node]), Int(t.stop[node])):  # native data loop (one leaf's rows)
            var term = compute_log_kernel(rbc_true_dist(code, _radius_distance(t, q, i, col)), h, kernel)
            if term == outside:
                continue
            var at = Int(t.order[col])
            row[at] = ftz(term + logs[at]) if weighted else term
