# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPACE-PARTITIONING TREE of sklearn.neighbors' KDTree and BallTree, the fitted words and THE HOST COLUMN (lane
w738, 2026-12-23; one body with the device column since lane w748, the same day): one tree, its node either a box
(KDTree) or a ball (BallTree).

THE QUERIES ARE cluster/space_tree_cells.mojo's bodies (the cells, the float32 bounds, the walks, the route rule: its
module note says what is searched for and why no row that could change the answer is left out). This file builds the
tree on the host's cores and runs those bodies on them, one task a share of the queries; cluster/
space_tree_device.mojo builds the same tree on a GPU and runs the same bodies one thread a query. A library's column
decides which runs (cluster/clext_trees.mojo `[DEVICE]`): a GPU library runs nothing of a tree on the host, and each
function here and there answers where it ran (TREE_RAN_*), which the member keeps for the caller to read.

THE SPLIT is scikit-learn's (sklearn/neighbors/_binary_tree.pxi.tp `_recursive_build`, 1.9.1): node i has the children
2 i + 1 and 2 i + 2, a node is split at the middle of its widest feature (the first such feature), and the number of
levels is floor(log2(max(1, (n - 1) / leaf_size))) + 1. The rows of a node are ordered by (value, their place in the
node before the split), a total order: the root's rows by (value, row number), every deeper node's by the value and
then the order its parent left. It is the order a stable sort gives, which is how the device column makes it (two
stable radix sorts a level), so the tree, its idx_array included, is the same words on every column and does not
depend on how many cores or threads built it.

A NODE'S WORDS: its box (the least and the largest value of each feature over its rows: exact, in any order), for a
BallTree its centre (the middle of the box: `tree_centre_value`) and its radius (the largest cell distance of the
centre to a row), and for the euclidean form the largest squared norm of its rows. No sum over a node's rows is taken,
so no word depends on an order of addition.

PARALLEL. The build runs level by level (a driver loop over the levels): the units of a level (a node's feature, a
node's split, a ball's radius) are independent. The first levels hold few nodes, so their splits use few cores (one
sort of the whole column at the root): serial by nature on the host, once per tree. Every query runs its rows on every
core. No module state, no accelerator."""
from std.builtin.sort import sort
from std.memory import bitcast
from checks.numerics import ftz, identical_exp64, identical_log, identical_mul64
from cluster.space_tree_cells import (
    TFP, TIP, TKP, TreeDims, TREE_FORM_L2, TREE_FORM_LP, TREE_FORM_SCAN, TREE_METRIC_PD, space_tree_boolean,
    space_tree_form, tree_at_centre, tree_at_heavy, tree_at_high, tree_at_radius, tree_at_start, tree_at_stop,
    tree_cell_of, tree_centre_value, tree_density, tree_hit_distance, tree_hit_row, tree_ints_len, tree_key_distance,
    tree_knn_walk, tree_levels, tree_nodef_len, tree_radius_walk, tree_reach_cell, tree_twiddle,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from kde.impl.neighbors.kernel_density import log_kernel_norm
from neighbors.impl.distance.detail.distance_cells import (
    PD_DICE, PD_HAMMING, PD_HAVERSINE, PD_JACCARD, PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH,
)
from neighbors.impl.distance.detail.distance_ops import DIST_L2_SQRT_EXPANDED
from neighbors.knn_host_predict import host_row_norm

#: where a build or a query ran: the body that did the work answers its own word
comptime TREE_RAN_HOST = 0
comptime TREE_RAN_DEVICE = 1

#: which radius a unit of the radius walk reads: the one given, one a unit (one a query), or one a block of `nq` units
#: (two_point_correlation: unit u is query u % nq against radius u // nq)
comptime TREE_R_ONE = 0
comptime TREE_R_EACH = 1
comptime TREE_R_BLOCK = 2

comptime _LOW_HALF = UInt64(4294967295)


struct SpaceTree(Copyable, Movable, Defaultable):
    """One fitted tree: cluster/space_tree_cells.mojo's words (module note there)."""
    var ball: Bool
    var leaf_size: Int
    var n: Int
    var d: Int
    var levels: Int
    var nodes: Int
    var metric: Int
    var form: Int
    var p: Float32
    var rows: List[Float32]
    var norms: List[Float32]
    var nodef: List[Float32]
    # [0, n): the caller's number of each row of `rows` (idx_array); then the nodes' starts and stops
    var ints: List[Int32]
    # the logarithms of the rows' weights in the tree's order (one word without weights), and the weights' total
    var logw: List[Float32]
    var weighted: Bool
    var weight_total: Float64
    # TREE_RAN_*: where the tree was built
    var built_on: Int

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
        self.norms = List[Float32]()
        self.nodef = List[Float32]()
        self.ints = List[Int32]()
        self.logw = List[Float32]()
        self.weighted = False
        self.weight_total = 0.0
        self.built_on = TREE_RAN_HOST

    def dims(self, scan: Bool) -> TreeDims:
        """The sizes the bodies read, for one call's route."""
        return TreeDims(self.n, self.d, self.nodes, self.ball, self.form, self.metric, self.p, scan)


@always_inline
def tree_fp(x: List[Float32]) -> TFP:
    """A list's words for the bodies (the list outlives every read and write through the result: its owner names it
    after the join)."""
    return rebind[TFP](x.unsafe_ptr())


@always_inline
def tree_ip(x: List[Int32]) -> TIP:
    return rebind[TIP](x.unsafe_ptr())


@always_inline
def tree_kp(x: List[UInt64]) -> TKP:
    return rebind[TKP](x.unsafe_ptr())


def tree_cells_checked():
    """The CELL lists of the dispatches below and in cluster/space_tree_device.mojo are these metric words."""
    comptime assert TREE_METRIC_PD + PD_HAMMING == 112, "space tree: the hamming CELL moved"
    comptime assert TREE_METRIC_PD + PD_JACCARD == 113, "space tree: the jaccard CELL moved"
    comptime assert TREE_METRIC_PD + PD_DICE == 114, "space tree: the dice CELL moved"
    comptime assert TREE_METRIC_PD + PD_ROGERSTANIMOTO == 115, "space tree: the rogerstanimoto CELL moved"
    comptime assert TREE_METRIC_PD + PD_RUSSELLRAO == 116, "space tree: the russellrao CELL moved"
    comptime assert TREE_METRIC_PD + PD_SOKALSNEATH == 117, "space tree: the sokalsneath CELL moved"
    comptime assert TREE_METRIC_PD + PD_HAVERSINE == 119, "space tree: the haversine CELL moved"


def tree_no_cell(metric: Int) raises:
    raise Error("member ABI: a tree has no distance cell for metric code " + String(metric))


def space_tree_truth(mut rows: List[Float32]):
    """Every word replaced by its truth value (the host column; the device column's is its own launch)."""
    var n = len(rows)
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _words(t: Int) {mut rows, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's words)
            rows[i] = Float32(1.0) if rows[i] != Float32(0.0) else Float32(0.0)

    host_parallelize(_words, tasks)


def space_tree_shape(n: Int, d: Int, ball: Bool, leaf_size: Int, metric: Int, p: Float32) -> SpaceTree:
    """A tree's sizes and metric, its words still empty: what both columns' builds start from."""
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
    t.levels = tree_levels(n, leaf_size)
    t.nodes = (1 << t.levels) - 1
    return t^


@always_inline
def tree_log_weight(w: Float32) -> Float32:
    """The logarithm of a row's weight; a weight of zero adds nothing."""
    if w > Float32(0.0):
        return ftz(identical_log(w))
    return bitcast[DType.float32](UInt32(0xFF800000))


# ---------------------------------------------------------------- the build


def _reach_host[CELL: Int](mut t: SpaceTree):
    """Each node's radius (a ball with a bound) and largest squared norm (the euclidean form), on the host's cores."""
    var dims = t.dims(False)
    var rows = tree_fp(t.rows)
    var norms = tree_fp(t.norms)
    var nodef = tree_fp(t.nodef)
    var ints = tree_ip(t.ints)
    var n = t.n
    var d = t.d
    var nodes = t.nodes
    var round = t.ball and t.form != TREE_FORM_SCAN
    var euclid = t.form == TREE_FORM_L2

    def _node(node: Int) {imm dims, imm rows, imm norms, imm nodef, imm ints, imm n, imm d, imm nodes, imm round,
                          imm euclid}:
        var far = Float32(0.0)
        var most = Float32(0.0)
        var centre = nodef + tree_at_centre(nodes, d)
        var a = Int(ints.unsafe_load(tree_at_start(n) + node))
        var b = Int(ints.unsafe_load(tree_at_stop(n, nodes) + node))
        for r in range(a, b):  # native data loop (this node's rows)
            if euclid:
                var v = norms.unsafe_load(r)
                if v > most:
                    most = v
            if round:
                var c = tree_reach_cell[CELL](centre, node, rows, r, dims)
                if c > far:
                    far = c
        nodef.unsafe_store(tree_at_radius(nodes, d) + node, far)
        nodef.unsafe_store(tree_at_heavy(nodes, d) + node, most)

    host_parallelize(_node, nodes, n * d * t.levels)
    _ = len(t.rows) + len(t.norms) + len(t.nodef) + len(t.ints)  # read and written through their addresses


def space_tree_build(var rows: List[Float32], n: Int, d: Int, ball: Bool, leaf_size: Int, metric: Int, p: Float32,
                     weights: List[Float32]) raises -> SpaceTree:
    """The tree of `n` x `d` rows (finite; the truth values of a boolean metric; moved into the metric's space where
    the metric has one: neighbors/metric_space.mojo), on the host's cores. `weights` (empty: none) are the rows'
    weights in the caller's order, checked by the caller. The caller checked the sizes."""
    tree_cells_checked()
    var t = space_tree_shape(n, d, ball, leaf_size, metric, p)
    var levels = t.levels
    var nodes = t.nodes
    var ints = List[Int32](length=tree_ints_len(n, nodes), fill=Int32(0))
    for i in range(n):  # native data loop (the row numbers, once per tree)
        ints[i] = Int32(i)
    var at_start = tree_at_start(n)
    var at_stop = tree_at_stop(n, nodes)
    ints[at_stop] = Int32(n)
    var nodef = List[Float32](length=tree_nodef_len(nodes, d, ball), fill=Float32(0.0))
    var at_high = tree_at_high(nodes, d)
    var at_centre = tree_at_centre(nodes, d)
    var truth = space_tree_boolean(metric)
    for level in range(levels):  # driver-loop: over tree levels, each made from the one above
        var first = (1 << level) - 1
        var count = 1 << level

        def _side(u: Int) {imm rows, imm ints, mut nodef, imm first, imm d, imm ball, imm truth, imm at_start,
                           imm at_stop, imm at_high, imm at_centre}:
            var node = first + u // d
            var j = u - (u // d) * d
            var a = Int(ints[at_start + node])
            var b = Int(ints[at_stop + node])
            var least = rows[Int(ints[a]) * d + j]
            var most = least
            for r in range(a, b):  # native data loop (this node's rows, one feature)
                var v = rows[Int(ints[r]) * d + j]
                if v < least:
                    least = v
                if v > most:
                    most = v
            nodef[node * d + j] = least
            nodef[at_high + node * d + j] = most
            if ball:
                nodef[at_centre + node * d + j] = tree_centre_value(least, most, truth)

        host_parallelize(_side, count * d, n * d)
        if level + 1 == levels:
            break

        def _split(u: Int) {imm rows, mut ints, imm nodef, imm first, imm d, imm at_start, imm at_stop, imm at_high}:
            var node = first + u
            var a = Int(ints[at_start + node])
            var b = Int(ints[at_stop + node])
            var widest = 0
            var spread = Float32(-1.0)
            for j in range(d):  # native data loop (the node's sides)
                var s = nodef[at_high + node * d + j] - nodef[node * d + j]
                if s > spread:
                    spread = s
                    widest = j
            # (value, place in the node): the order a stable sort by the value gives (module note, THE SPLIT)
            var keys = List[UInt64](capacity=b - a)
            for r in range(a, b):  # native data loop (this node's rows)
                keys.append((UInt64(tree_twiddle(rows[Int(ints[r]) * d + widest])) << UInt64(32)) | UInt64(r - a))
            sort(keys)
            var moved = List[Int32](capacity=b - a)
            for s in range(b - a):  # native data loop (this node's rows)
                moved.append(ints[a + Int(keys[s] & _LOW_HALF)])
            for s in range(b - a):  # native data loop (this node's rows)
                ints[a + s] = moved[s]
            var middle = a + (b - a) // 2
            ints[at_start + 2 * node + 1] = Int32(a)
            ints[at_stop + 2 * node + 1] = Int32(middle)
            ints[at_start + 2 * node + 2] = Int32(middle)
            ints[at_stop + 2 * node + 2] = Int32(b)

        host_parallelize(_split, count, n * (levels - level + 4))
    # the rows in the tree's order, with their norms and their weights' logarithms
    var euclid = t.form == TREE_FORM_L2
    var weighted = len(weights) > 0
    var placed = List[Float32](length=n * d, fill=Float32(0.0))
    var norms = List[Float32](length=n if euclid else 1, fill=Float32(0.0))
    var logw = List[Float32](length=n if weighted else 1, fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(n, 3 * n * d), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _place(c: Int) {imm rows, imm ints, imm weights, mut placed, mut norms, mut logw, imm euclid, imm weighted,
                        imm n, imm d, imm chunk}:
        for r in range(c * chunk, min((c + 1) * chunk, n)):  # native data loop (this task's rows)
            var source = Int(ints[r]) * d
            for j in range(d):  # native data loop (one row's features)
                placed[r * d + j] = rows[source + j]
            if euclid:
                norms[r] = host_row_norm(placed, r, d)
            if weighted:
                logw[r] = tree_log_weight(weights[Int(ints[r])])

    host_parallelize(_place, tasks)
    swap(t.rows, placed)
    swap(t.norms, norms)
    swap(t.ints, ints)
    swap(t.nodef, nodef)
    swap(t.logw, logw)
    t.weighted = weighted
    var cell = tree_cell_of(metric)
    var reached = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            _reach_host[CELL](t)
            reached = True
    if not reached:
        tree_no_cell(metric)
    t.built_on = TREE_RAN_HOST
    return t^


# ---------------------------------------------------------------- the k nearest


def _knn_host[CELL: Int](t: SpaceTree, dims: TreeDims, q: List[Float32], nq: Int, k: Int, mut dist: List[Float32],
                         mut ids: List[Int64]):
    var d = t.d
    var euclid = t.form == TREE_FORM_L2
    var keys = List[UInt64](length=max(nq * k, 1), fill=UInt64(0))
    var slots = tree_kp(keys)
    var rows = tree_fp(t.rows)
    var norms = tree_fp(t.norms)
    var nodef = tree_fp(t.nodef)
    var ints = tree_ip(t.ints)
    var queries = tree_fp(q)
    # a walk reads at least one leaf and usually a few: the grain rule's estimate, never a bound
    var work = nq * (t.n if dims.scan else min(t.n, 8 * t.leaf_size)) * max(d, 1)
    var tasks = max(host_predict_task_count_work(nq, work), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _rows(c: Int) {imm dims, imm q, imm rows, imm norms, imm nodef, imm ints, imm queries, imm slots, mut dist,
                       mut ids, imm nq, imm k, imm d, imm euclid, imm chunk}:
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            var qn = host_row_norm(q, i, d) if euclid else Float32(0.0)
            tree_knn_walk[CELL](rows, norms, nodef, ints, queries, i, qn, dims, slots + i * k, k)
            for s in range(k):  # small-loop(k: one query's answer)
                var key = slots.unsafe_load(i * k + s)
                dist[i * k + s] = tree_key_distance(key)
                ids[i * k + s] = Int64(key & _LOW_HALF)

    host_parallelize(_rows, tasks)
    _ = len(keys) + len(q) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.ints)  # read through their addresses


def space_tree_knn(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, k: Int, mut dist: List[Float32],
                   mut ids: List[Int64]) raises -> Int:
    """The k nearest rows of each of `nq` queries, nearest first, a tie the lower row number first: `dist` and `ids`
    nq x k. On the host's cores; answers TREE_RAN_HOST."""
    var dims = t.dims(scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            _knn_host[CELL](t, dims, q, nq, k, dist, ids)
            ran = True
    if not ran:
        tree_no_cell(t.metric)
    return TREE_RAN_HOST


# ---------------------------------------------------------------- within a radius


@always_inline
def tree_unit_radius(r: TFP, mode: Int, unit: Int, nq: Int) -> Float32:
    """The radius of a unit of the radius walk (TREE_R_*)."""
    if mode == TREE_R_ONE:
        return r.unsafe_load(0)
    if mode == TREE_R_EACH:
        return r.unsafe_load(unit)
    return r.unsafe_load(unit // nq)


def _radius_host[CELL: Int](t: SpaceTree, dims: TreeDims, q: List[Float32], nq: Int, units: Int, r: List[Float32],
                            mode: Int, fill: Bool, want_distance: Bool, by_distance: Bool, mut counts: List[Int32],
                            starts: List[Int32], mut hits: List[UInt64]):
    var rows = tree_fp(t.rows)
    var nodef = tree_fp(t.nodef)
    var ints = tree_ip(t.ints)
    var queries = tree_fp(q)
    var radii = tree_fp(r)
    var found = tree_kp(hits)
    var work = units * (t.n if dims.scan else min(t.n, 8 * t.leaf_size)) * max(t.d, 1)
    var tasks = max(host_predict_task_count_work(units, work), 1)
    var chunk = host_predict_chunk(units, tasks)

    def _units(c: Int) {imm dims, imm rows, imm nodef, imm ints, imm queries, imm radii, imm found, imm starts,
                        mut counts, imm nq, imm units, imm mode, imm fill, imm want_distance, imm by_distance,
                        imm chunk}:
        for u in range(c * chunk, min((c + 1) * chunk, units)):  # native data loop (this task's units)
            var at = Int(starts[u]) if fill else 0
            var count = tree_radius_walk[CELL](rows, nodef, ints, queries, u % nq, dims,
                                               tree_unit_radius(radii, mode, u, nq), fill, want_distance, by_distance,
                                               found, at)
            if not fill:
                counts[u] = Int32(count)

    host_parallelize(_units, tasks)
    _ = len(q) + len(r) + len(hits) + len(t.rows) + len(t.nodef) + len(t.ints)  # read through their addresses


def _radius_pass(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, units: Int, r: List[Float32], mode: Int,
                 fill: Bool, want_distance: Bool, by_distance: Bool, mut counts: List[Int32], starts: List[Int32],
                 mut hits: List[UInt64]) raises:
    """One pass of the radius walk over `units` units (unit u is query u % nq against the radius `mode` gives it).
    Counting (`fill` False): `counts[u]` the rows within the radius. Filling: unit u's keys into
    `hits[starts[u] ..)`, sorted (cluster/space_tree_cells.mojo `tree_radius_walk`)."""
    var dims = t.dims(scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            _radius_host[CELL](t, dims, q, nq, units, r, mode, fill, want_distance, by_distance, counts, starts, hits)
            ran = True
    if not ran:
        tree_no_cell(t.metric)


def tree_rows_refusal() raises:
    """More rows within r than int32 row starts can count (NearestNeighbors.radius_neighbors' form)."""
    raise Error("ValueError: more than 2147483647 rows lie within r of the queries: query fewer rows at a time")


def space_tree_radius(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32], mode: Int,
                      want_rows: Bool, want_distance: Bool, by_distance: Bool, mut counts: List[Int64],
                      mut starts: List[Int32], mut ids: List[Int64], mut dist: List[Float32]) raises -> Int:
    """The rows within r of each of nq >= 1 queries (`r` one radius, or one a query: `mode` TREE_R_ONE /
    TREE_R_EACH). Without `want_rows`: `counts`, the nq row counts. With it the answer compressed by rows: `starts`
    (nq + 1), `ids` the row numbers query after query, ascending, or with `by_distance` by (distance, row number), and
    with `want_distance` `dist` beside them. The radius search's form: a count pass, the running sum, a fill pass
    into each query's own run. On the host's cores; answers TREE_RAN_HOST."""
    var found = List[Int32](length=nq, fill=Int32(0))
    var none = List[Int32]()
    var unused = List[UInt64](length=1, fill=UInt64(0))
    _radius_pass(t, scan, q, nq, nq, r, mode, False, False, False, found, none, unused)
    if not want_rows:
        counts = List[Int64](length=nq, fill=Int64(0))
        var wtasks = max(host_predict_task_count_work(nq, nq), 1)
        var wchunk = host_predict_chunk(nq, wtasks)

        def _widen(c: Int) {imm found, mut counts, imm nq, imm wchunk}:
            for i in range(c * wchunk, min((c + 1) * wchunk, nq)):  # native data loop (this task's counts)
                counts[i] = Int64(found[i])

        host_parallelize(_widen, wtasks)
        return TREE_RAN_HOST
    starts = List[Int32](length=nq + 1, fill=Int32(0))
    var total = 0
    for i in range(nq):  # native data loop (the running sum of the row counts: the host column's scan)
        total += Int(found[i])
        if total > 2147483647:
            tree_rows_refusal()
        starts[i + 1] = Int32(total)
    var hits = List[UInt64](length=max(total, 1), fill=UInt64(0))
    _radius_pass(t, scan, q, nq, nq, r, mode, True, want_distance, by_distance, found, starts, hits)
    ids = List[Int64](length=max(total, 1), fill=Int64(0))
    dist = List[Float32](length=max(total, 1) if want_distance else 1, fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def _unpack(c: Int) {imm hits, mut ids, mut dist, imm total, imm chunk, imm want_distance, imm by_distance}:
        for e in range(c * chunk, min((c + 1) * chunk, total)):  # native data loop (this task's rows of the answer)
            ids[e] = tree_hit_row(hits[e], by_distance)
            if want_distance:
                dist[e] = tree_hit_distance(hits[e], by_distance)

    host_parallelize(_unpack, tasks)
    return TREE_RAN_HOST


def space_tree_pairs(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32],
                     mut totals: List[Int64]) raises -> Int:
    """For each radius of `r` the number of (query, row) pairs at a distance of at most it, in `r`'s order, into
    `totals`: one count walk a (query, radius), each radius' counts summed (exact integers). A radius below zero, or
    a NaN, holds no pair. On the host's cores; answers TREE_RAN_HOST."""
    var m = len(r)
    var units = m * nq
    var counts = List[Int32](length=max(units, 1), fill=Int32(0))
    var none = List[Int32]()
    var unused = List[UInt64](length=1, fill=UInt64(0))
    _radius_pass(t, scan, q, nq, units, r, TREE_R_BLOCK, False, False, False, counts, none, unused)
    totals = List[Int64](length=max(m, 1), fill=Int64(0))

    def _block(j: Int) {imm counts, mut totals, imm nq}:
        var total = Int64(0)
        for i in range(nq):  # native data loop (one radius' counts)
            total += Int64(counts[j * nq + i])
        totals[j] = total

    host_parallelize(_block, m, units)
    return TREE_RAN_HOST


# ---------------------------------------------------------------- the kernel density


def tree_density_cut(t: SpaceTree, kernel: Int, h: Float32, atol: Float64, mut norm: Float32) raises -> Float32:
    """The kernel's log norm (into `norm`) and the absolute part of the density's cut, atol / (W norm factor), W the
    weights' total: a handful of float64 operations, once per call, for either column."""
    norm = log_kernel_norm(kernel, h, t.d)
    var total = t.weight_total if t.weighted else Float64(t.n)
    if atol > 0.0 and total > 0.0:
        return Float32(identical_mul64(atol / total, identical_exp64(Float64(norm))))
    return Float32(0.0)


def _density_host[CELL: Int](t: SpaceTree, dims: TreeDims, q: List[Float32], nq: Int, h: Float32, kernel: Int,
                             absolute: Float32, rtol: Float32, norm: Float32, return_log: Bool,
                             mut dst: List[Float32]):
    var rows = tree_fp(t.rows)
    var nodef = tree_fp(t.nodef)
    var ints = tree_ip(t.ints)
    var logw = tree_fp(t.logw)
    var queries = tree_fp(q)
    var weighted = t.weighted
    var tasks = max(host_predict_task_count_work(nq, nq * t.n * max(t.d, 1)), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _rows(c: Int) {imm dims, imm rows, imm nodef, imm ints, imm logw, imm queries, mut dst, imm nq, imm h,
                       imm kernel, imm weighted, imm absolute, imm rtol, imm norm, imm return_log, imm chunk}:
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            dst[i] = tree_density[CELL](rows, nodef, ints, logw, queries, i, dims, h, kernel, weighted, absolute, rtol,
                                        norm, return_log)

    host_parallelize(_rows, tasks)
    _ = len(q) + len(t.rows) + len(t.nodef) + len(t.ints) + len(t.logw)  # read through their addresses


def space_tree_density(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, h: Float32, kernel: Int, atol: Float64,
                       rtol: Float64, return_log: Bool, mut dst: List[Float32]) raises -> Int:
    """The kernel density sum over the rows at each query, sum_r w_r K(d_r, h) (not divided by the rows, as
    scikit-learn's kernel_density), into `dst` (nq words): cluster/space_tree_cells.mojo `tree_density`. On the host's
    cores; answers TREE_RAN_HOST."""
    var norm = Float32(0.0)
    var absolute = tree_density_cut(t, kernel, h, atol, norm)
    var dims = t.dims(scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            _density_host[CELL](t, dims, q, nq, h, kernel, absolute, Float32(rtol), norm, return_log, dst)
            ran = True
    if not ran:
        tree_no_cell(t.metric)
    return TREE_RAN_HOST
