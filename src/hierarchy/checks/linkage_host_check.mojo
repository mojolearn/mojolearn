# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU agglomerative fit's fast walk equals the oracle's, edge for edge.

    tools/with_identical_mode.sh pixi run mojo run -I . hierarchy/checks/linkage_host_check.mojo

`hierarchy/host/linkage_host.mojo::host_prim_mst` (Prim under the total
order, threaded) against `hierarchy/checks/linkage_oracle.mojo`'s
`host_kruskal(host_pinned_distance_matrix(..))`: every MST edge (lo, hi,
weight bits) in the same position; then the merge tree of both routes
(x_cluster/single_order.mojo) against scikit-learn's rule written out here
(`_walk_oracle`), row for row: the dense route's walk on every fixture, the
spanning tree routes' where no two edges are equal, with the labels of the
cut. Fixtures: the
oracle's five (blobs, a duplicate lattice whose zero and equal distances
tie, a chain, hashed, blobs with duplicates) and three larger ones that
split every Prim step over several vertex chunks (a small-integer grid with
many equal distances, duplicated hashed rows, hashed rows), at both
metrics. Run it at MOJOLEARN_CPU_THREADS=1 and at the default: the answer
may not move. The order is not vacuous: each fixture must hold two MST
edges of EQUAL weight (so a wrong tie-break could reorder or swap them), or
it is reported VACUOUS for the tie part."""
from std.memory import bitcast

from hierarchy.checks.linkage_oracle import (
    NaiveUnionFind,
    fixture_as_list,
    fixture_d,
    fixture_n,
    fixture_n_clusters,
    host_extract_flattened_clusters,
    host_kruskal,
    host_partition,
    host_pinned_distance_matrix,
)
from hierarchy.host.linkage_host import host_prim_mst
from hierarchy.impl.sparse.op.sort import merge_sort_u64_with_index_host
from x_cluster.host.host_ops import HostOps
from x_cluster.single_order import single_linkage_children, single_linkage_from_walk


def _hash01(i: Int, f: Int, salt: Int) -> Float32:
    var h = UInt64(i) * 0x9E3779B97F4A7C15 + UInt64(f) * 0xBF58476D1CE4E5B9 + UInt64(salt) * 0x94D049BB133111EB
    h = (h ^ (h >> 31)) * 0xD6E8FEB86659FD93
    h = h ^ (h >> 32)
    return Float32(Int(h & UInt64(0xFFFF))) / Float32(65536.0)


def _big(kind: Int, m: Int, d: Int) -> List[Float32]:
    var x = List[Float32](capacity=m * d)
    for i in range(m):
        for f in range(d):
            if kind == 0:
                # a small-integer grid: many exactly equal distances
                x.append(Float32(Int(_hash01(i, f, 7) * Float32(5.0))))
            elif kind == 1:
                # every row duplicated once: zero-weight ties
                x.append(_hash01(i // 2, f, 11) * Float32(4.0) - Float32(2.0))
            else:
                x.append(_hash01(i, f, 13) * Float32(8.0) - Float32(4.0))
    return x^


def _walk_oracle(dists: List[Float32], m: Int) raises -> List[Int32]:
    """scikit-learn's `children_` of a single linkage without connectivity, statement for statement
    (cluster/_hierarchical_fast.pyx mst_linkage_core, a stable sort of its edges by distance, _single_linkage_label),
    over the m x m distances; no line shared with x_cluster/single_order.mojo."""
    var in_tree = List[Bool](length=m, fill=False)
    var current = List[Float32](length=m, fill=Float32.MAX)
    var left = List[Int]()
    var right = List[Int]()
    var keys = List[UInt64]()
    var idx = List[Int]()
    var node = 0
    for i in range(m - 1):
        in_tree[node] = True
        var nearest = Float32.MAX
        var new_node = 0
        for j in range(m):
            if in_tree[j]:
                continue
            if dists[node * m + j] < current[j]:
                current[j] = dists[node * m + j]
            if current[j] < nearest:
                nearest = current[j]
                new_node = j
        left.append(node)
        right.append(new_node)
        keys.append((UInt64(bitcast[DType.uint32](nearest)) << 32) | UInt64(i))  # distances are >= +0
        idx.append(i)
        node = new_node
    merge_sort_u64_with_index_host(keys, idx)
    var uf = NaiveUnionFind(m)
    var children = List[Int32]()
    for t in range(m - 1):
        var a = uf.find(left[idx[t]])
        var b = uf.find(right[idx[t]])
        children.append(Int32(a))
        children.append(Int32(b))
        uf.union(a, b)
    return children^


def _same_children(name: String, got: List[Int32], want: List[Int32]) raises:
    if len(got) != len(want):
        raise Error(name + ": " + String(len(got)) + " child words, scikit-learn's rule " + String(len(want)))
    for i in range(len(want)):
        if got[i] != want[i]:
            raise Error(name + ": children row " + String(i // 2) + " differs from scikit-learn's rule")


def _check(name: String, x: List[Float32], m: Int, d: Int, n_clusters: Int, is_sqrt: Bool) raises -> Int:
    var dists = host_pinned_distance_matrix(x, m, d, is_sqrt)
    var want = host_kruskal(dists, m)
    var got = host_prim_mst(x, m, d, is_sqrt)
    if len(got.lo) != len(want[0]):
        raise Error(name + ": " + String(len(got.lo)) + " edges, oracle " + String(len(want[0])))
    var ties = 0
    for i in range(len(got.lo)):
        var wb = bitcast[DType.uint32](want[2][i])
        if got.lo[i] != want[0][i] or got.hi[i] != want[1][i] or bitcast[DType.uint32](got.w[i]) != wb:
            raise Error(
                name + ": edge " + String(i) + " (" + String(got.lo[i]) + "," + String(got.hi[i]) + ","
                + String(got.w[i]) + ") oracle (" + String(want[0][i]) + "," + String(want[1][i]) + ","
                + String(want[2][i]) + ")"
            )
        if i > 0 and bitcast[DType.uint32](want[2][i - 1]) == wb:
            ties += 1
    # the dense route's walk over every pair is scikit-learn's, equal distances included
    var oracle = _walk_oracle(dists, m)
    var ops = HostOps()
    var slot = ops.put(dists)
    var order = List[Int32]()
    var step = List[Float32]()
    ops.single_walk(slot, m, order, step)
    var dense = List[Int32]()
    var heights = List[Float32]()
    single_linkage_from_walk(order, step, m, dense, heights)
    _same_children(name + " (dense walk)", dense, oracle)
    # the spanning tree routes' walk is too where no two edges of the tree are equal, and its cut is the partition
    var tree = single_linkage_children(got.lo, got.hi, got.w, m)
    if ties == 0:
        _same_children(name + " (tree walk)", tree, oracle)
        var labels = host_extract_flattened_clusters(tree, n_clusters, m)
        var groups = host_partition(got.lo, got.hi, m, n_clusters)
        var of_label = List[Int32](length=n_clusters, fill=Int32(-1))
        for i in range(m):
            var g = of_label[Int(labels[i])]
            if g == Int32(-1):
                of_label[Int(labels[i])] = groups[i]
            elif g != groups[i]:
                raise Error(name + ": label " + String(i) + " joins two clusters")
    var note = String("") if ties > 0 else String(" (VACUOUS for ties: no two equal MST weights)")
    print("  " + name + (" sqrt" if is_sqrt else " sq") + ": m=" + String(m) + " edges equal, "
          + String(ties) + " equal-weight neighbours" + note)
    return ties


def run_checks() raises:
    var tied = 0
    for sq in range(2):
        var is_sqrt = sq == 1
        for fix in range(5):
            var m = fixture_n(fix)
            tied += _check("fixture" + String(fix), fixture_as_list(fix), m, fixture_d(fix), fixture_n_clusters(fix), is_sqrt)
        tied += _check("grid", _big(0, 3000, 3), 3000, 3, 6, is_sqrt)
        tied += _check("dups", _big(1, 2500, 4), 2500, 4, 5, is_sqrt)
        _ = _check("hashed", _big(2, 4200, 7), 4200, 7, 9, is_sqrt)
    if tied == 0:
        raise Error("VACUOUS: no fixture held two equal MST weights")
    print("PASS hierarchy linkage_host_check")
