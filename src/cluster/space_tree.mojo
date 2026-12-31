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

THE SCAN ROUTE AND THE EXACT DENSITY ARE THE BRUTE-FORCE ROUTES THEMSELVES (audit w748a; the cells' module note, THE
ROUTE and KERNEL DENSITY): `space_tree_scan_knn` is the neighbours' own exact search (through its seam, as every
family reaches it) and `space_tree_scan_density` KernelDensity's own score body, both over the rows in the caller's
order. They hold no distance, no selection and no sum of their own.

PARALLEL. The build runs level by level (a driver loop over the levels): the units of a level (a node's feature, a
node's split, a ball's radius) are independent. The first levels hold few nodes, so their splits use few cores (one
sort of the whole column at the root): serial by nature on the host, once per tree. Every query runs its rows on every
core. No module state, no accelerator."""
from std.builtin.sort import sort
from std.memory import bitcast
from checks.numerics import ftz, identical_exp64, identical_log, identical_mul64
from cluster.space_tree_cells import (
    TFP, TIP, TKP, TreeDims, TREE_FORM_L1, TREE_FORM_L2, TREE_FORM_LINF, TREE_FORM_LP, TREE_FORM_SCAN, TREE_METRIC_PD,
    TREE_METRIC_PERIODIC,
    space_tree_boolean, space_tree_form, tree_at_centre, tree_at_heavy, tree_at_high, tree_at_radius, tree_at_start,
    tree_at_stop, tree_bound, tree_cell_asked, tree_cell_of, tree_centre_value, tree_density, tree_density_exact, tree_hit_distance,
    tree_hit_row, tree_ints_len, tree_key_distance, tree_knn_walk, tree_levels, tree_nodef_len, tree_pairs_walk,
    tree_radius_walk, tree_radius_walk_room, tree_reach_cell, tree_twiddle,
)
from cluster.tree_state import SpaceTree, TREE_RAN_DEVICE, TREE_RAN_HOST
from core.host_parallel import host_parallelize
from core.host_predict_threads import (
    host_list_ptr, host_predict_chunk, host_predict_task_count_work,
)
from kde.host.kde_oracle import oracle_score_samples_into
from kde.impl.distance.distance_ops import (
    DIST_L1 as KDE_METRIC_L1, DIST_L2_SQRT_UNEXPANDED as KDE_METRIC_L2, DIST_LINF as KDE_METRIC_LINF,
)
from kde.impl.neighbors.kernel_density import host_sum_weights, log_kernel_norm
from neighbors.impl.distance.detail.distance_cells import (
    PD_DICE, PD_HAMMING, PD_HAVERSINE, PD_JACCARD, PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH,
    PD_YULE,
)
from neighbors.knn_host_predict import KNN_HOST_NORM_TPB, host_row_norm_fold
from neighbors.seam_knn import seam_host_knn_search

#: which radius a query of the radius walk reads: the one given, or one a query
comptime TREE_R_ONE = 0
comptime TREE_R_EACH = 1

comptime _LOW_HALF = UInt64(4294967295)


# (the struct SpaceTree and the words TREE_RAN_* are cluster/tree_state.mojo's, imported above: a state of another unit
# holds a tree without compiling this file; audit w997a)


@always_inline
def tree_dims(t: SpaceTree, scan: Bool) -> TreeDims:
    """The sizes the bodies read, for one call's route."""
    return TreeDims(t.n, t.d, t.nodes, t.ball, t.form, t.metric, t.p, scan)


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
    # (118 is in the lists of the build, the k-NN into a caller's buffers and the radius search: no tree of its name)
    comptime assert TREE_METRIC_PD + PD_YULE == 118, "space tree: the yule CELL moved"
    comptime assert TREE_METRIC_PD + PD_HAVERSINE == 119, "space tree: the haversine CELL moved"
    comptime assert TREE_METRIC_PERIODIC == 190, "space tree: the periodic CELL moved"
    comptime assert TREE_FORM_L2 == 0, "space tree: an unbuilt tree's form (cluster/tree_state.mojo) moved"


def tree_no_cell(metric: Int) raises:
    raise Error("mojolearn: internal error (please report it): a tree has no distance cell for metric code " + String(metric))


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
    var dims = tree_dims(t, False)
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
        var centre = nodef.unsafe_offset(tree_at_centre(nodes, d))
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
        # the norm's fold words, one list a task (audit w748a: a list a row before)
        var red = List[Float32](length=KNN_HOST_NORM_TPB, fill=Float32(0.0))
        for r in range(c * chunk, min((c + 1) * chunk, n)):  # native data loop (this task's rows)
            var source = Int(ints[r]) * d
            for j in range(d):  # native data loop (one row's features)
                placed[r * d + j] = rows[source + j]
            if euclid:
                norms[r] = host_row_norm_fold(placed, r, d, red)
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
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 118, 119, 190]:
        if cell == CELL:
            _reach_host[CELL](t)
            reached = True
    if not reached:
        tree_no_cell(metric)
    t.built_on = TREE_RAN_HOST
    return t^


# ---------------------------------------------------------------- the k nearest


def _knn_host[CELL: Int, OTHERS: Bool, IDS: DType, DIST: Bool](
    t: SpaceTree, dims: TreeDims, q: List[Float32], nq: Int, k: Int, dist: TFP,
    ids: MutPointer[Scalar[IDS], MutAnyOrigin],
):
    """The k-NN walk of every query on the host's cores, the answer written where the caller keeps it: nq x k
    float32 distances at `dist` (DIST; not read otherwise) and row numbers of the caller's own word (IDS) at `ids`.
    OTHERS: `tree_knn_walk`'s (a row left out of its own neighbours). The three are compile-time words (lane
    w749b): `space_tree_knn`'s form writes the two stores it always wrote and compiles no compare."""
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

    def _rows(c: Int) {imm dims, imm q, imm rows, imm norms, imm nodef, imm ints, imm queries, imm slots, imm dist,
                       imm ids, imm nq, imm k, imm d, imm euclid, imm chunk}:
        # the norm's fold words, one list a task (audit w748a: a list a query before)
        var red = List[Float32](length=KNN_HOST_NORM_TPB, fill=Float32(0.0))
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            var qn = host_row_norm_fold(q, i, d, red) if euclid else Float32(0.0)
            tree_knn_walk[CELL, OTHERS](rows, norms, nodef, ints, queries, i, qn, dims, slots.unsafe_offset(i * k), k)
            for s in range(k):  # small-loop(k: one query's answer)
                var key = slots.unsafe_load(i * k + s)
                comptime if DIST:
                    dist.unsafe_store(i * k + s, tree_key_distance(key))
                ids.unsafe_store(i * k + s, (key & _LOW_HALF).cast[IDS]())

    host_parallelize(_rows, tasks)
    _ = len(keys) + len(q) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.ints)  # read through their addresses


def space_tree_knn(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, k: Int, mut dist: List[Float32],
                   mut ids: List[Int64]) raises -> Int:
    """The k nearest rows of each of `nq` queries, nearest first, a tie the lower row number first: `dist` and `ids`
    nq x k. On the host's cores; answers TREE_RAN_HOST."""
    var dims = tree_dims(t, scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    var dist_words = tree_fp(dist)
    var id_words = rebind[MutPointer[Int64, MutAnyOrigin]](ids.unsafe_ptr())
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119, 190]:
        if cell == CELL:
            _knn_host[CELL, False, DType.int64, True](t, dims, q, nq, k, dist_words, id_words)
            ran = True
    if not ran:
        tree_no_cell(t.metric)
    _ = len(dist) + len(ids)  # written through their addresses above
    return TREE_RAN_HOST


def space_tree_knn_into[IDS: DType, ASKS: Int, EITHER: Bool](
    t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, k: Int, others: Bool, dist_address: Int, ids_address: Int,
) raises -> Int:
    """`space_tree_knn` WRITING INTO THE CALLER'S BUFFERS (lane w749b; what the neighbour estimators' entry asked
    of the tree, cluster/neighbor_search.mojo): the nq x k float32 distances at `dist_address` (0: not wanted, none
    is written) and the row numbers at `ids_address` in the caller's word IDS (int32, the word the estimators' own
    searches write; float32, exact below 2^24, the manifold kit's index form: audit w761), with no list of the
    answer in between and no cast pass after. `others`: the queries are the tree's own rows in the caller's order
    (nq = the tree's rows, k below them) and each row is left out of its own neighbours, in the walk itself (`tree_knn_walk` OTHERS): one query of k, where the entry made one of k + 1 and a host pass over it.

    Every metric a tree word takes (cluster/neighbor_words.mojo `neighbor_tree_metric`): the k-NN search's (the walk's
    CELL 0) and the ball tree's own, a compile-time CELL each (lane w1096: they were refused here, after the estimator
    had admitted them), of which the caller's unit compiles those it can ask (ASKS: cluster/space_tree_cells.mojo
    TREE_ASKS_*; audit w1099a) and, with EITHER False, no `others` walk. The periodic distance has no caller in this
    form and is refused. On the host's cores; answers TREE_RAN_HOST. The caller's buffers hold nq * k words each and outlive the call (they are the caller's)."""
    var dims = tree_dims(t, scan)
    var id_words = MutPointer[Scalar[IDS], MutAnyOrigin](unsafe_from_address=ids_address)
    var dist_words = TFP(unsafe_from_address=dist_address if dist_address != 0 else ids_address)
    var cell = tree_cell_of(t.metric)
    var ran = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 118, 119]:
        comptime if tree_cell_asked(ASKS, CELL):
            if cell == CELL and not others:
                if dist_address != 0:
                    _knn_host[CELL, False, IDS, True](t, dims, q, nq, k, dist_words, id_words)
                else:
                    _knn_host[CELL, False, IDS, False](t, dims, q, nq, k, dist_words, id_words)
                ran = True
            comptime if EITHER:
                if cell == CELL and others:
                    if dist_address != 0:
                        _knn_host[CELL, True, IDS, True](t, dims, q, nq, k, dist_words, id_words)
                    else:
                        _knn_host[CELL, True, IDS, False](t, dims, q, nq, k, dist_words, id_words)
                    ran = True
    if not ran:
        tree_no_cell(t.metric)
    return TREE_RAN_HOST


def space_tree_scan_knn(index: List[Float32], n: Int, d: Int, metric: Int, p: Float32, q: List[Float32], nq: Int,
                        k: Int, mut dist: List[Float32], mut ids: List[Int64]) raises -> Int:
    """THE SCAN ROUTE OF THE k NEAREST under a metric of the k-NN search (audit w748a; cluster/space_tree_cells.mojo
    THE ROUTE): the neighbours' own exact search, the whole of it (neighbors/seam_knn.mojo `seam_host_knn_search`:
    its tiles, its selection, its order), over `index`, the tree's rows in the CALLER's order and in the metric's
    space, so a tie goes to the lower row number as the walk gives it. No second scan body: the walk's answer is
    this search's, bit for bit, and below the size at which a walk pays this search is what runs. Its uint32 row
    numbers are widened into `ids` on the host's cores. `q` holds nq >= 1 rows, 1 <= k <= n. Answers TREE_RAN_HOST."""
    var found = List[UInt32](length=nq * k, fill=UInt32(0))
    seam_host_knn_search(index, n, q, nq, d, k, metric, True, dist, found, p)
    var count = nq * k
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _widen(c: Int) {imm found, mut ids, imm count, imm chunk}:
        for e in range(c * chunk, min((c + 1) * chunk, count)):  # native data loop (this task's row numbers)
            ids[e] = Int64(found[e])

    host_parallelize(_widen, tasks)
    return TREE_RAN_HOST


# ---------------------------------------------------------------- within a radius


@always_inline
def tree_unit_radius(r: TFP, mode: Int, unit: Int) -> Float32:
    """The radius of query `unit` of the radius walk (TREE_R_*)."""
    if mode == TREE_R_ONE:
        return r.unsafe_load(0)
    return r.unsafe_load(unit)


@always_inline
def _radius_work(t: SpaceTree, scan: Bool, nq: Int) -> Int:
    """The grain rule's estimate of a radius or pair-count call's work: a walk reads at least one leaf and usually a
    few; never a bound."""
    return nq * (t.n if scan else min(t.n, 8 * t.leaf_size)) * max(t.d, 1)


def _radius_host[CELL: Int, COMPARED: Bool = False](
    t: SpaceTree, dims: TreeDims, q: List[Float32], nq: Int, r: List[Float32], mode: Int, fill: Bool, want_distance: Bool,
    by_distance: Bool, chunk: Int, tasks: Int, mut counts: List[Int32], mut found: List[List[UInt64]],
):
    """The radius walk of every query on the host's cores, ONE walk a query (audit w748a: a count walk and a fill
    walk a query before). Counting only (`fill` False): `counts[i]` the rows within query i's radius. Filling: task
    c walks its queries (`chunk` of them, in order) into its own list `found[c]`, one sorted run after another, and
    `counts[i]` is the length of query i's run. A task's list starts small and doubles; a query whose rows did not
    fit is walked once more after the list grew (a handful of second walks a task, whatever the answer's size)."""
    var rows = tree_fp(t.rows)
    var nodef = tree_fp(t.nodef)
    var ints = tree_ip(t.ints)
    var queries = tree_fp(q)
    var radii = tree_fp(r)

    def _queries(c: Int) {imm dims, imm rows, imm nodef, imm ints, imm queries, imm radii, mut counts, mut found,
                          imm nq, imm mode, imm fill, imm want_distance, imm by_distance, imm chunk}:
        var first = min(c * chunk, nq)
        var last = min(first + chunk, nq)
        if not fill:
            var none = List[UInt64](length=1, fill=UInt64(0))
            var unread = tree_kp(none)
            for u in range(first, last):  # native data loop (this task's queries)
                counts[u] = Int32(tree_radius_walk[CELL](rows, nodef, ints, queries, u, dims,
                                                         tree_unit_radius(radii, mode, u), False, False, False,
                                                         unread, 0))
            _ = len(none)  # named after the walks that took its address
            return
        var keys = List[UInt64](length=max(16 * (last - first), 64), fill=UInt64(0))
        var used = 0
        var i = first
        while i < last:  # native data loop (this task's queries; one whose rows did not fit is walked once more)
            var room = len(keys) - used
            var count = tree_radius_walk_room[CELL, COMPARED](rows, nodef, ints, queries, i, dims,
                                                              tree_unit_radius(radii, mode, i), want_distance,
                                                              by_distance, tree_kp(keys), used, room)
            if count > room:
                keys.resize(max(2 * len(keys), used + count), UInt64(0))
                continue
            counts[i] = Int32(count)
            used += count
            i += 1
        swap(found[c], keys)

    host_parallelize(_queries, tasks)
    _ = len(q) + len(r) + len(t.rows) + len(t.nodef) + len(t.ints)  # read through their addresses


def _radius_pass(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32], mode: Int, fill: Bool,
                 want_distance: Bool, by_distance: Bool, compared: Bool, chunk: Int, tasks: Int, mut counts: List[Int32],
                 mut found: List[List[UInt64]]) raises:
    """`_radius_host` of the tree's metric (its compile-time CELL). `compared`: a KDTree's metrics alone."""
    var dims = tree_dims(t, scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    if compared:
        comptime for CELL in [0, TREE_METRIC_PERIODIC]:
            if cell == CELL:
                _radius_host[CELL, True](t, dims, q, nq, r, mode, fill, want_distance, by_distance, chunk, tasks, counts,
                                         found)
                ran = True
        if not ran:
            tree_no_cell(t.metric)
        return
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 118, 119, 190]:
        if cell == CELL:
            _radius_host[CELL](t, dims, q, nq, r, mode, fill, want_distance, by_distance, chunk, tasks, counts, found)
            ran = True
    if not ran:
        tree_no_cell(t.metric)


def tree_rows_refusal() raises:
    """More rows within r than int32 row starts can count (NearestNeighbors.radius_neighbors' form)."""
    raise Error("ValueError: more than 2147483647 rows lie within r of the queries: query fewer rows at a time")


def space_tree_radius[IDS: DType](t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32], mode: Int,
                                  want_rows: Bool, want_distance: Bool, by_distance: Bool, mut counts: List[Int64],
                                  mut starts: List[Int32], mut ids: List[Scalar[IDS]],
                                  mut dist: List[Float32], compared: Bool = False) raises -> Int:
    """The rows within r of each of nq >= 1 queries (`r` one radius, or one a query: `mode` TREE_R_ONE /
    TREE_R_EACH). Without `want_rows`: `counts`, the nq row counts. With it the answer compressed by rows: `starts`
    (nq + 1), `ids` the row numbers query after query, ascending, or with `by_distance` by (distance, row number), and
    with `want_distance` `dist` beside them; IDS the word of the row numbers (int64, the tree's own answer; int32,
    DBSCAN's: audit w761); `compared`: `dist` holds the words the radius was compared with, squared for the euclidean
    form (cluster/space_tree_cells.mojo `tree_radius_walk`). ONE walk a query (`_radius_host`): each task's runs, then the running sum
    of the counts and the runs' words copied to their places; the same sorted runs the device column's count pass,
    scan and fill pass write (one body). On the host's cores; answers TREE_RAN_HOST."""
    var tasks = max(host_predict_task_count_work(nq, _radius_work(t, scan, nq)), 1)
    var chunk = host_predict_chunk(nq, tasks)
    var lengths = List[Int32](length=nq, fill=Int32(0))
    var found = List[List[UInt64]]()
    if want_rows:
        for _ in range(tasks):  # small-loop(the tasks: at most the cores)
            found.append(List[UInt64]())
    _radius_pass(t, scan, q, nq, r, mode, want_rows, want_distance, by_distance, compared, chunk, tasks, lengths, found)
    if not want_rows:
        counts = List[Int64](length=nq, fill=Int64(0))
        var wtasks = max(host_predict_task_count_work(nq, nq), 1)
        var wchunk = host_predict_chunk(nq, wtasks)

        def _widen(c: Int) {imm lengths, mut counts, imm nq, imm wchunk}:
            for i in range(c * wchunk, min((c + 1) * wchunk, nq)):  # native data loop (this task's counts)
                counts[i] = Int64(lengths[i])

        host_parallelize(_widen, wtasks)
        return TREE_RAN_HOST
    starts = List[Int32](length=nq + 1, fill=Int32(0))
    var total = 0
    for i in range(nq):  # native data loop (the running sum of the row counts: the host column's scan)
        total += Int(lengths[i])
        if total > 2147483647:
            tree_rows_refusal()
        starts[i + 1] = Int32(total)
    ids = List[Scalar[IDS]](length=max(total, 1), fill=Scalar[IDS](0))
    dist = List[Float32](length=max(total, 1) if want_distance else 1, fill=Float32(0.0))

    def _unpack(c: Int) {imm found, imm starts, mut ids, mut dist, imm nq, imm chunk, imm want_distance,
                         imm by_distance}:
        # task c's runs lie one after another from its first query's start
        var base = Int(starts[min(c * chunk, nq)])
        var count = Int(starts[min((c + 1) * chunk, nq)]) - base
        ref run = found[c]
        for e in range(count):  # native data loop (this task's rows of the answer)
            ids[base + e] = tree_hit_row(run[e], by_distance).cast[IDS]()
        if want_distance:
            for e in range(count):  # native data loop (the same rows' distances)
                dist[base + e] = tree_hit_distance(run[e], by_distance)

    host_parallelize(_unpack, tasks)
    return TREE_RAN_HOST


def tree_radii_order(t: SpaceTree, r: List[Float32], mut bounds: List[Float32], mut rank: List[Int32]):
    """The radii of a pair count as its one walk reads them (cluster/space_tree_cells.mojo `tree_pairs_walk`), for
    either column: `bounds` the radii in the comparison distance's space, ASCENDING, a radius that holds no pair
    (below zero, a NaN) as -1; `rank[j]` the place of the caller's radius j among them. The caller's few radii, once
    per call: one multiply a radius (an IEEE product, the same word on every host) and a sort of their keys."""
    var m = len(r)
    var dims = tree_dims(t, False)
    var keys = List[UInt64](capacity=max(m, 1))
    var made = List[Float32](capacity=max(m, 1))
    for j in range(m):  # small-loop(the caller's radii)
        var bound = Float32(-1.0)
        if r[j] >= Float32(0.0):
            bound = tree_bound[TREE_METRIC_PERIODIC](dims, r[j]) if t.metric == TREE_METRIC_PERIODIC else tree_bound[0](
                dims, r[j])
        made.append(bound)
        keys.append((UInt64(tree_twiddle(bound)) << UInt64(32)) | UInt64(j))
    sort(keys)
    bounds = List[Float32](length=max(m, 1), fill=Float32(-1.0))
    rank = List[Int32](length=max(m, 1), fill=Int32(0))
    for s in range(m):  # small-loop(the caller's radii)
        var j = Int(keys[s] & _LOW_HALF)
        bounds[s] = made[j]
        rank[j] = Int32(s)


def _pairs_host[CELL: Int](t: SpaceTree, dims: TreeDims, q: List[Float32], nq: Int, bounds: List[Float32], m: Int,
                           mut firsts: List[Int32]):
    """`tree_pairs_walk` of every query on the host's cores: query i's m words at `firsts[s * nq + i]`."""
    var rows = tree_fp(t.rows)
    var nodef = tree_fp(t.nodef)
    var ints = tree_ip(t.ints)
    var queries = tree_fp(q)
    var limits = tree_fp(bounds)
    var words = tree_ip(firsts)
    var tasks = max(host_predict_task_count_work(nq, _radius_work(t, dims.scan, nq)), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _queries(c: Int) {imm dims, imm rows, imm nodef, imm ints, imm queries, imm limits, imm words, imm nq, imm m,
                          imm chunk}:
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            tree_pairs_walk[CELL](rows, nodef, ints, queries, i, dims, limits, m, words, i, nq)

    host_parallelize(_queries, tasks)
    _ = len(q) + len(bounds) + len(firsts) + len(t.rows) + len(t.nodef) + len(t.ints)  # read through their addresses


def space_tree_pairs(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32],
                     mut totals: List[Int64]) raises -> Int:
    """For each radius of `r` the number of (query, row) pairs at a distance of at most it, in `r`'s order, into
    `totals`: ONE walk a query for all the radii (audit w748a: a walk a (query, radius) before), each row counted
    at the first radius that holds it, then the sums over the queries and over the radii up to each (exact
    integers). A radius below zero, or a NaN, holds no pair. On the host's cores; answers TREE_RAN_HOST."""
    var m = len(r)
    var bounds = List[Float32]()
    var rank = List[Int32]()
    tree_radii_order(t, r, bounds, rank)
    var firsts = List[Int32](length=max(m * nq, 1), fill=Int32(0))
    var dims = tree_dims(t, scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119, 190]:
        if cell == CELL:
            _pairs_host[CELL](t, dims, q, nq, bounds, m, firsts)
            ran = True
    if not ran:
        tree_no_cell(t.metric)
    var sums = List[Int64](length=max(m, 1), fill=Int64(0))

    def _block(s: Int) {imm firsts, mut sums, imm nq}:
        var total = Int64(0)
        for i in range(nq):  # native data loop (one radius' words)
            total += Int64(firsts[s * nq + i])
        sums[s] = total

    host_parallelize(_block, m, m * nq)
    totals = List[Int64](length=max(m, 1), fill=Int64(0))
    var running = Int64(0)
    for s in range(m):  # small-loop(the caller's radii: the rows within each are those first held up to it)
        running += sums[s]
        sums[s] = running
    for j in range(m):  # small-loop(the caller's radii, in the order given)
        totals[j] = sums[Int(rank[j])]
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
                       rtol: Float64, return_log: Bool, mut dst: List[Float32], less: Float32 = 0.0) raises -> Int:
    """The kernel density sum over the rows at each query, sum_r w_r K(d_r, h) (not divided by the rows, as
    scikit-learn's kernel_density), into `dst` (nq words): cluster/space_tree_cells.mojo `tree_density`. On the host's
    cores; answers TREE_RAN_HOST.

    `less` (lane w749b; 0 for the tree's own query): a logarithm taken off the answer with the kernel's log norm,
    in the walk's one subtraction: KernelDensity's tree words pass the logarithm of the weights' total, so the
    answer is the estimator's score (the density divided by the total) with no pass over it afterwards. One compare
    a call for the tree's own query, whose norm is the word it was."""
    var norm = Float32(0.0)
    var absolute = tree_density_cut(t, kernel, h, atol, norm)
    if less != Float32(0.0):
        norm = ftz(norm + less)
    var dims = tree_dims(t, scan)
    var cell = tree_cell_of(t.metric)
    var ran = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119, 190]:
        if cell == CELL:
            _density_host[CELL](t, dims, q, nq, h, kernel, absolute, Float32(rtol), norm, return_log, dst)
            ran = True
    if not ran:
        tree_no_cell(t.metric)
    return TREE_RAN_HOST


def tree_estimator_metric(form: Int) -> Int:
    """KernelDensity's metric code of a tree's form, or -1 where the estimator has none with the tree's meaning
    (its minkowski runs at p = 2 only; the other metrics it does not serve)."""
    if form == TREE_FORM_L2:
        return KDE_METRIC_L2
    if form == TREE_FORM_L1:
        return KDE_METRIC_L1
    if form == TREE_FORM_LINF:
        return KDE_METRIC_LINF
    return -1


def tree_weight_total(weights: List[Float32], n: Int) -> Float32:
    """The weights' total (the rows' number without weights) in KernelDensity's own words (kde/impl/neighbors/
    kernel_density.mojo `host_sum_weights`: the fixed-order float32 sum the estimator's score divides by, which the
    build adds on the device for weights in a slot). One pass over the caller's weights, once per exact-density call,
    for either column."""
    return host_sum_weights(weights) if len(weights) > 0 else Float32(n)


def tree_log_total(weights: List[Float32], n: Int) -> Float32:
    """The logarithm of `tree_weight_total`: what `tree_density_exact` adds back."""
    return tree_log_of_total(tree_weight_total(weights, n))


def tree_log_of_total(total: Float32) -> Float32:
    """The logarithm of a weights' total as the estimator takes it (`identical_log`, flushed)."""
    return ftz(identical_log(total))


def space_tree_scan_density(data: List[Float32], weights: List[Float32], n: Int, d: Int, kde_metric: Int,
                            q: List[Float32], nq: Int, h: Float32, kernel: Int, return_log: Bool,
                            mut dst: List[Float32]) raises -> Int:
    """THE EXACT KERNEL DENSITY (audit w748a; cluster/space_tree_cells.mojo KERNEL DENSITY): KernelDensity's score
    body over `data`, the tree's rows in the CALLER's order, with the caller's `weights` (empty: none), in the
    estimator's order of addition (kde/host/kde_oracle.mojo `oracle_score_samples_into`, the host column of
    KernelDensity.score_samples), then `tree_density_exact` on the host's cores. `kde_metric` is
    `tree_estimator_metric`'s code (not -1); the caller checked what the estimator admits. `q` holds nq >= 1 rows.
    Answers TREE_RAN_HOST."""
    var log_total = tree_log_total(weights, n)
    oracle_score_samples_into(host_list_ptr(data), host_list_ptr(q), weights, len(weights) > 0, n, nq, d, h, kernel,
                              kde_metric, host_list_ptr(dst), host_predict_task_count_work(nq, nq * n * (2 * d + 32)))
    var tasks = max(host_predict_task_count_work(nq, nq), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _finish(c: Int) {mut dst, imm nq, imm chunk, imm log_total, imm return_log}:
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
            dst[i] = tree_density_exact(dst[i], log_total, return_log)

    host_parallelize(_finish, tasks)
    _ = len(data) + len(q)  # read through their addresses
    return TREE_RAN_HOST
