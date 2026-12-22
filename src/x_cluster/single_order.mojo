# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCIKIT-LEARN'S SINGLE-LINKAGE TREE FROM PRIM'S WALK (lanes w702 and w702a, 2026-12-22): ONE BODY for both routes of
AgglomerativeClustering(linkage='single') without a connectivity graph (hierarchy/estimator.mojo and
hierarchy/linkage_fit_host_impl.mojo, the spanning tree routes; x_cluster/agglo.mojo `agglo_tree(single_walk=True)`,
the dense route), on every column.

THE RULE. sklearn/cluster/_agglomerative.py `linkage_tree` (single, no connectivity, a metric of DistanceMetric:
euclidean, manhattan) runs `_hierarchical.mst_linkage_core`, Prim's walk from ROW 0: the next row is the unvisited row
nearest to the rows visited, THE LOWEST ROW ON A TIE (`current_distances[j] < new_distance`, j ascending), and edge i
is (the row visited i-th, the row visited next). The edges are sorted by distance (np.argsort mergesort: stable, so
equal distances keep the walk's order) and `single_linkage_label` names each merge's children (find(left),
find(right)). (SciPy's linkage, which scikit-learn calls for cosine, for a precomputed matrix and for the other
linkages, puts the lower node id first: those keep the merge loop's order.)

THE TREE FROM THE WALK (`single_linkage_from_walk`). Edge i joins the i-th and the (i + 1)-th row of the visit order,
so every cluster is a run of that order and a merge joins the run that ends at i with the run that starts at i + 1:
no union-find is needed.

THE WALK. The dense route walks its n x n distances (`ClusterOps.single_walk`): scikit-learn's walk, ties included.
The spanning tree routes hold the edges of a minimum spanning tree and no distances: `single_linkage_tree_walk` is the
same walk over the tree's edges alone. Where the minimum spanning tree is unique that IS the walk over every pair
(every nearest pair across a cut lies in it), equal distances included. Where several trees are minimal the routes'
tree is the one of the lowest (distance, lower row, higher row) edges, on every column: rows all at one distance from
each other (copies of a row among them) are still visited in scikit-learn's order; a cycle of four or more rows tied
at one distance that is no such group (the corners of a square) may be walked in another order than scikit-learn's.
The walk over every pair there would add a step per row to the device's few rounds (compute_distances=True takes the
dense route, which walks every pair).

Serial by nature: each row visited depends on those before it. Once per fit, over the n - 1 merges; nothing over X."""
from std.builtin.sort import sort

from x_cluster.post_bodies import order_key


@always_inline
def _row_of_key(key: UInt64) -> Int:
    """The row an `order_key` holds."""
    return Int(UInt32(key & UInt64(0xFFFFFFFF)))


def _heap_push(mut heap: List[UInt64], key: UInt64):
    """`key` into the binary min-heap."""
    heap.append(key)
    var i = len(heap) - 1
    while i > 0:  # small-loop(the heap's depth)
        var up = (i - 1) // 2
        if heap[up] <= key:
            break
        heap[i] = heap[up]
        i = up
    heap[i] = key


def _heap_pop(mut heap: List[UInt64]) -> UInt64:
    """The least key, taken off the binary min-heap (which holds one at least)."""
    var top = heap[0]
    var key = heap[len(heap) - 1]
    var count = len(heap) - 1
    heap.resize(count, UInt64(0))
    var i = 0
    while 2 * i + 1 < count:  # small-loop(the heap's depth)
        var low = 2 * i + 1
        if low + 1 < count and heap[low + 1] < heap[low]:
            low += 1
        if key <= heap[low]:
            break
        heap[i] = heap[low]
        i = low
    if count > 0:
        heap[i] = key
    return top


def single_linkage_tree_walk(
    rows: List[Int32], cols: List[Int32], weight: List[Float32], n: Int, mut order: List[Int32],
    mut step: List[Float32],
) raises:
    """Prim's walk from row 0 over the n - 1 edges (rows[e], cols[e]) of a spanning tree (module note): `order` takes
    the n rows as visited, step[i] the distance at which order[i + 1] was reached. Each row enters the heap once, by
    the one edge that joins it to the rows visited, under the key (distance, row): n pushes and n pops."""
    var m = n - 1
    if m < 1 or len(rows) != m or len(cols) != m or len(weight) != m:
        raise Error("single_linkage_tree_walk: " + String(len(rows)) + " edges for " + String(n) + " rows")
    # the edges at each row, back to back
    var first = List[Int32](length=n + 1, fill=0)
    for e in range(m):  # driver-loop: over the tree's edges
        first[Int(rows[e]) + 1] += 1
        first[Int(cols[e]) + 1] += 1
    for v in range(n):  # driver-loop: over the tree's nodes
        first[v + 1] += first[v]
    var at = first.copy()
    var incident = List[Int32](length=2 * m, fill=0)
    for e in range(m):  # driver-loop: over the tree's edges
        var a = Int(rows[e])
        var b = Int(cols[e])
        incident[Int(at[a])] = Int32(e)
        at[a] += 1
        incident[Int(at[b])] = Int32(e)
        at[b] += 1
    var seen = List[Bool](length=n, fill=False)
    var reach = List[Float32](length=n, fill=0.0)
    var heap = List[UInt64](capacity=n)
    order = List[Int32](capacity=n)
    step = List[Float32](capacity=m)
    var cur = 0
    while True:  # driver-loop: over the tree's nodes in the order visited
        seen[cur] = True
        order.append(Int32(cur))
        if len(order) == n:
            break
        for q in range(Int(first[cur]), Int(first[cur + 1])):  # small-loop(the edges at the row just visited)
            var e = Int(incident[q])
            var j = Int(cols[e]) if Int(rows[e]) == cur else Int(rows[e])
            if not seen[j]:
                reach[j] = weight[e]
                _heap_push(heap, order_key(weight[e], j))
        if len(heap) == 0:
            raise Error("single_linkage_tree_walk: the edges do not join every row")
        cur = _row_of_key(_heap_pop(heap))
        step.append(reach[cur])


def single_linkage_from_walk(
    order: List[Int32], step: List[Float32], n: Int, mut children: List[Int32], mut dist: List[Float32],
) raises:
    """The merge tree of a walk (module note): merge t joins children[2 t] and children[2 t + 1] (a value below n a
    row, n + s merge s) at dist[t], ascending, equal distances in the walk's order."""
    var m = n - 1
    if m < 1 or len(order) != n or len(step) != m:
        raise Error("single_linkage_from_walk: " + String(len(order)) + " rows and " + String(len(step))
            + " distances for " + String(n) + " rows")
    var keys = List[UInt64](capacity=m)
    for i in range(m):  # driver-loop: over the merges
        keys.append(order_key(step[i], i))

    def ascending(a: UInt64, b: UInt64) {imm m} -> Bool:
        _ = m
        return a < b

    sort(Span(unsafe_ptr=keys.unsafe_ptr(), length=m), ascending)
    _ = len(keys)
    # a cluster is a run of the visit order: at its first place its node and its last place, at its last its first
    var node = order.copy()
    var last = List[Int32](capacity=n)
    for i in range(n):  # driver-loop: over the tree's leaves
        last.append(Int32(i))
    var begin = last.copy()
    children = List[Int32](capacity=2 * m)
    dist = List[Float32](capacity=m)
    for t in range(m):  # driver-loop: over the merges
        var i = _row_of_key(keys[t])
        var a = Int(begin[i])
        var z = Int(last[i + 1])
        children.append(node[a])
        children.append(node[i + 1])
        dist.append(step[i])
        node[a] = Int32(n + t)
        last[a] = Int32(z)
        begin[z] = Int32(a)


def single_linkage_children(rows: List[Int32], cols: List[Int32], weight: List[Float32], n: Int) raises -> List[Int32]:
    """The spanning tree routes' `children_` ((n - 1) x 2) from the tree's edges, on every column: the walk over them,
    then the merge tree of the walk."""
    var order = List[Int32]()
    var step = List[Float32]()
    single_linkage_tree_walk(rows, cols, weight, n, order, step)
    var children = List[Int32]()
    var dist = List[Float32]()
    single_linkage_from_walk(order, step, n, children, dist)
    return children^
