# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TABLE'S STAGES ON THE HOST COLUMN: HDBSCAN under a metric with no euclidean form (hdbscan/hdbscan_metric
.mojo). The bodies are the device's (hdbscan/impl/detail/metric_table_cells.mojo), run over the rows across the host's
cores. No table is stored: a task holds one row of it at a time, and the spanning tree is Prim's (as `hdbh_sparse_prim`'s:
hdbscan/host/hdbscan_host_oracle.mojo), which reads one row's distances a step. The tree under the total order (weight key,
lo, hi) is unique, so it is the device rounds' edge for edge.

The metric is a compile-time word, chosen once a stage. Lists are captured by the tasks as they are and each task writes its
own rows' words; the bodies take pointers, which `_words` makes, the one unsafe operation of this file."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from checks.numerics import identical_div
from hdbscan.hdbscan_metric import (
    hdb_cell_predicts, hdb_cell_served, hdb_metric_cell, hdb_metric_name, hdb_metric_power,
)
from hdbscan.impl.detail.metric_table_cells import (
    MT_MARKS, MT_MARK_NONFINITE, MtI32, mt_cross_cell, mt_edge, mt_exemplar_min, mt_get, mt_given, mt_key_distance,
    mt_key_row, mt_kth, mt_matrix_mark, mt_medoid_cost, mt_nearest, mt_nonfinite, mt_put, mt_refuse, mt_self_cell, mt_shown,
)
from hdbscan.impl.detail.sparse_mr import boruvka_rounds_on_tree, sort_edges_total_order, triple_less_i
from hierarchy.checks.edge_order import weight_order_key
from neighbors.impl.distance.detail.distance_cells import DPtr, PD_METRIC_COUNT, PD_PRECOMPUTED

#: vertices a task updates in one step of the tree
comptime _STEP_CHUNK = 1024


@always_inline
def _words[T: DType](x: List[Scalar[T]]) -> MutPointer[Scalar[T], MutAnyOrigin]:
    """A list's words as the bodies read them; the list is named again after the last read."""
    return MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(x.unsafe_ptr()))


def _refuse(marks: List[Int32], tasks: Int, metric: Int) raises:
    """The tasks' marks as one table's, then its refusals."""
    var said = List[Int32](length=MT_MARKS, fill=Int32(0))
    for t in range(tasks * MT_MARKS):  # small-loop(three marks a task)
        if marks[t] != Int32(0):
            said[t % MT_MARKS] = Int32(1)
    mt_refuse(said, hdb_metric_name(metric))


def _work(d: Int, metric: Int) -> Int:
    """The operations of one distance, for the grain of a split."""
    if hdb_metric_cell(metric) == PD_PRECOMPUTED:
        return 1
    return d * (32 if metric > 255 else 2) + 4


# ---------------------------------------------------------------- the core distances


def _core[CELL: Int](x: List[Float32], m: Int, d: Int, k: Int, metric: Int) raises -> List[Float32]:
    var core = List[Float32](length=m, fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(m, m * m * (_work(d, metric) + 31)), 1)
    var chunk = host_predict_chunk(m, tasks)
    var marks = List[Int32](length=tasks * MT_MARKS, fill=Int32(0))
    var p = hdb_metric_power(metric)
    var xp = _words(x)

    def _rows(c: Int) {imm xp, mut core, mut marks, imm m, imm d, imm k, imm p, imm chunk}:
        var row = List[Float32](length=m, fill=Float32(0.0))
        for i in range(c * chunk, min((c + 1) * chunk, m)):  # native data loop (this task's rows)
            for j in range(m):  # native data loop (one row's distances)
                var v = mt_self_cell[CELL](xp, i, j, d, p)
                comptime if CELL == PD_PRECOMPUTED:
                    var mark = mt_matrix_mark(mt_given(mt_get(xp, i * m + j)), v, i > j)
                    if mark >= 0:
                        marks[c * MT_MARKS + mark] = Int32(1)
                else:
                    if mt_nonfinite(v):
                        marks[c * MT_MARKS + MT_MARK_NONFINITE] = Int32(1)
                row[j] = v
            core[i] = mt_kth(_words(row), 0, m, k)
        _ = len(row)  # read through its words

    host_parallelize(_rows, tasks)
    _ = len(x)
    _refuse(marks, tasks, metric)
    return core^


def metric_core_host(x: List[Float32], m: Int, d: Int, k: Int, metric: Int) raises -> List[Float32]:
    """`metric_table_core` on the host: every row's distance to its k-th nearest row, the row itself first, and the
    table's refusals."""
    if k < 1 or k > m:
        raise Error("hdbscan.metric_core_host: k=" + String(k) + " of " + String(m) + " rows")
    var cell = hdb_metric_cell(metric)
    comptime for c in range(PD_PRECOMPUTED, PD_METRIC_COUNT):
        comptime if hdb_cell_served(c):
            if cell == c:
                return _core[c](x, m, d, k, metric)
    raise Error("HDBSCAN: metric word " + String(metric) + " has no distance table")


def metric_shown_host(mut words: List[Float32]):
    """`metric_shown_device` on the host: the distances of a precomputed fit made as they are answered. Once per fit."""
    for i in range(len(words)):  # native data loop (one word a row, once per such fit)
        words[i] = mt_shown(words[i])


# ---------------------------------------------------------------- the spanning tree


struct MetricMst(Movable):
    """The m - 1 edges (lo, hi, weight) sorted by (weight key, lo, hi), and the round count the device's rounds report."""

    var lo: List[Int32]
    var hi: List[Int32]
    var weights: List[Float32]
    var rounds: Int

    def __init__(out self):
        self.lo = List[Int32]()
        self.hi = List[Int32]()
        self.weights = List[Float32]()
        self.rounds = 0


def _mst[CELL: Int](x: List[Float32], m: Int, d: Int, core: List[Float32], alpha: Float32, metric: Int) raises -> MetricMst:
    """Prim's tree from row 0. A step: the distances of the row that joined last to the rows outside, each outside row's
    cheapest edge kept under (weight key, lo, hi), and the cheapest of all joined; the outside rows are split over the
    host's cores. The steps are a chain (each reads the row the one before it chose), m - 1 of them."""
    var inv_alpha = identical_div(Float32(1.0), alpha)
    var p = hdb_metric_power(metric)
    var joined = List[Bool](length=m, fill=False)
    var key = List[Int32](length=m, fill=Int32(0x7FFFFFFF))
    var lo = List[Int32](length=m, fill=Int32(0x7FFFFFFF))
    var hi = List[Int32](length=m, fill=Int32(0x7FFFFFFF))
    var weight = List[Float32](length=m, fill=Float32(0.0))
    var chunks = (m + _STEP_CHUNK - 1) // _STEP_CHUNK
    var pick = List[Int](length=chunks, fill=-1)
    var bad = List[Int](length=chunks, fill=-1)
    var elo = List[Int32](capacity=m)
    var ehi = List[Int32](capacity=m)
    var ew = List[Float32](capacity=m)
    var xp = _words(x)
    var cur = 0
    joined[0] = True
    for _ in range(m - 1):  # driver-loop: over the tree's edges

        def _step(c: Int) {imm xp, imm core, imm joined, mut key, mut lo, mut hi, mut weight, mut pick, mut bad, imm cur,
                           imm m, imm d, imm p, imm inv_alpha}:
            var best = -1
            var unfit = -1
            var core_cur = core[cur]
            for u in range(c * _STEP_CHUNK, min((c + 1) * _STEP_CHUNK, m)):  # native data loop (this task's rows)
                if joined[u]:
                    continue
                var v = mt_edge(core_cur, core[u], mt_self_cell[CELL](xp, cur, u, d, p), inv_alpha)
                if mt_nonfinite(v):
                    unfit = u
                    continue
                var k = weight_order_key(v)
                var a = min(cur, u)
                var b = max(cur, u)
                if triple_less_i(k, a, b, key[u], Int(lo[u]), Int(hi[u])):
                    key[u] = k
                    lo[u] = Int32(a)
                    hi[u] = Int32(b)
                    weight[u] = v
                if best < 0 or triple_less_i(key[u], Int(lo[u]), Int(hi[u]), key[best], Int(lo[best]), Int(hi[best])):
                    best = u
            pick[c] = best
            bad[c] = unfit

        host_parallelize(_step, chunks, m * _work(d, metric) + 8 * m)
        var nearest = -1
        for c in range(chunks):  # small-loop(one answer a task)
            if bad[c] >= 0:
                raise Error("hdbscan.build_mr_linkage: the mutual reachability weight of rows " + String(cur) + " and "
                    + String(bad[c]) + " is NaN or infinite under metric='" + hdb_metric_name(metric)
                    + "'; remove those rows, rescale the data or pass another metric")
            var u = pick[c]
            if u >= 0 and (nearest < 0 or triple_less_i(key[u], Int(lo[u]), Int(hi[u]), key[nearest], Int(lo[nearest]),
                                                        Int(hi[nearest]))):
                nearest = u
        elo.append(lo[nearest])
        ehi.append(hi[nearest])
        ew.append(weight[nearest])
        joined[nearest] = True
        cur = nearest
    _ = len(x)  # read through its words
    var tree = MetricMst()
    var order = sort_edges_total_order(elo, ehi, ew)
    for t in range(len(order)):  # small-loop(one edge a row, once per fit)
        tree.lo.append(elo[order[t]])
        tree.hi.append(ehi[order[t]])
        tree.weights.append(ew[order[t]])
    tree.rounds = boruvka_rounds_on_tree(tree.lo, tree.hi, tree.weights, m)
    return tree^


def metric_mst_host(x: List[Float32], m: Int, d: Int, core: List[Float32], alpha: Float32, metric: Int) raises -> MetricMst:
    """The minimum spanning tree of the mutual reachability graph under a table metric."""
    var cell = hdb_metric_cell(metric)
    comptime for c in range(PD_PRECOMPUTED, PD_METRIC_COUNT):
        comptime if hdb_cell_served(c):
            if cell == c:
                return _mst[c](x, m, d, core, alpha, metric)
    raise Error("HDBSCAN: metric word " + String(metric) + " has no distance table")


# ---------------------------------------------------------------- the medoids' costs


def _medoid[CELL: Int](x: DPtr, labels: MtI32, probs: DPtr, m: Int, d: Int, metric: Int) -> List[Float32]:
    var cost = List[Float32](length=m, fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(m, m * m * _work(d, metric)), 1)
    var chunk = host_predict_chunk(m, tasks)
    var p = hdb_metric_power(metric)

    def _rows(c: Int) {imm x, imm labels, imm probs, mut cost, imm m, imm d, imm p, imm chunk}:
        var row = List[Float32](length=m, fill=Float32(0.0))
        for i in range(c * chunk, min((c + 1) * chunk, m)):  # native data loop (this task's rows)
            var own = mt_get(labels, i)
            for j in range(m):  # native data loop (the distances the cost reads: the row's own cluster's)
                if own >= Int32(0) and mt_get(labels, j) == own:
                    row[j] = mt_self_cell[CELL](x, i, j, d, p)
            cost[i] = mt_medoid_cost(_words(row), 0, labels, probs, m, i)
        _ = len(row)

    host_parallelize(_rows, tasks)
    return cost^


def metric_medoid_costs_host(x: DPtr, labels: MtI32, probs: DPtr, m: Int, d: Int, metric: Int) raises -> List[Float32]:
    """`metric_table_medoid_costs` on the host."""
    var cell = hdb_metric_cell(metric)
    comptime for c in range(0, PD_METRIC_COUNT):
        comptime if hdb_cell_served(c):
            if cell == c:
                return _medoid[c](x, labels, probs, m, d, metric)
    raise Error("HDBSCAN: metric word " + String(metric) + " has no medoid")


# ---------------------------------------------------------------- the queries


def _knn[CELL: Int](x: List[Float32], m: Int, q: List[Float32], nq: Int, d: Int, k: Int, metric: Int,
                    mut dist: List[Float32], mut idx: List[UInt32]) raises:
    var tasks = max(host_predict_task_count_work(nq, nq * m * (_work(d, metric) + k)), 1)
    var chunk = host_predict_chunk(nq, tasks)
    var marks = List[Int32](length=tasks * MT_MARKS, fill=Int32(0))
    var p = hdb_metric_power(metric)
    var xp = _words(x)
    var qp = _words(q)

    def _points(c: Int) {imm xp, imm qp, mut dist, mut idx, mut marks, imm m, imm nq, imm d, imm k, imm p, imm chunk}:
        var row = List[Float32](length=m, fill=Float32(0.0))
        for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's points)
            for j in range(m):  # native data loop (one point's distances)
                row[j] = mt_cross_cell[CELL](qp, i, xp, j, d, p)
                if mt_nonfinite(row[j]):
                    marks[c * MT_MARKS + MT_MARK_NONFINITE] = Int32(1)
            var least = UInt64(0)
            for s in range(k):  # small-loop(the k answers of one point)
                var key = mt_nearest(_words(row), 0, m, least)
                dist[i * k + s] = mt_key_distance(key)
                idx[i * k + s] = UInt32(Int(mt_key_row(key)))
                least = key + UInt64(1)
        _ = len(row)

    host_parallelize(_points, tasks)
    _ = len(x) + len(q)
    _refuse(marks, tasks, metric)


def metric_knn_host(x: List[Float32], m: Int, q: List[Float32], nq: Int, d: Int, k: Int, metric: Int,
                    mut dist: List[Float32], mut idx: List[UInt32]) raises:
    """`metric_knn_device` on the host: the k nearest of the m rows `x` to each of the nq points `q`, nearest first and a
    tie the lower row first, into `dist` and `idx` (nq x k each)."""
    var cell = hdb_metric_cell(metric)
    comptime for c in range(0, PD_METRIC_COUNT):
        comptime if hdb_cell_predicts(c):
            if cell == c:
                _knn[c](x, m, q, nq, d, k, metric, dist, idx)
                return
    raise Error("HDBSCAN: metric word " + String(metric) + " places no new point")


def _exemplar[CELL: Int](points: DPtr, exemplars: DPtr, n_ex: Int, d: Int, offsets: MtI32, clusters: Int, metric: Int,
                         first: Int, last: Int, dst: DPtr) -> Bool:
    var row = List[Float32](length=max(n_ex, 1), fill=Float32(0.0))  # one row's words, the task's own
    var p = hdb_metric_power(metric)
    var finite = True
    for i in range(first, last):  # native data loop (this task's points)
        for j in range(n_ex):  # native data loop (one point's distances to the exemplars)
            row[j] = mt_cross_cell[CELL](points, i, exemplars, j, d, p)
            finite = finite and not mt_nonfinite(row[j])
        for c in range(clusters):  # native data loop (the clusters)
            mt_put(dst, i * clusters + c, mt_exemplar_min(_words(row), 0, Int(mt_get(offsets, c)), Int(mt_get(offsets, c + 1))))
    _ = len(row)
    return finite


def metric_exemplar_rows_host(points: DPtr, exemplars: DPtr, n_ex: Int, d: Int, offsets: MtI32, clusters: Int, metric: Int,
                              first: Int, last: Int, dst: DPtr) -> Bool:
    """`metric_exemplar_min_device`'s answer for the points first .. last - 1, into their `clusters` words each of `dst`;
    False when a distance is not finite (the caller refuses). One call a task: the metric and the row's words once."""
    var cell = hdb_metric_cell(metric)
    comptime for c in range(0, PD_METRIC_COUNT):
        comptime if hdb_cell_predicts(c):
            if cell == c:
                return _exemplar[c](points, exemplars, n_ex, d, offsets, clusters, metric, first, last, dst)
    return False
