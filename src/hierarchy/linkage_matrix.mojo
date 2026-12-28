# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S LINKAGE MATRIX Z OF A FITTED ESTIMATOR'S MERGES (lane w530-t9, 2026-12-20): AgglomerativeClustering's
`linkage_matrix_` (hierarchy/hierarchy_member.mojo), built at the attribute's read from the attributes the fit already
answered on the host, children_ and distances_, and only then; and the stable order `cut_tree` applies merges in.

`cluster.hierarchy.linkage` is not made here (lane w1032): its merges stay on the column and one thread a merge writes
each row of its Z (x_cluster/tree_bodies.mojo `merge_row_cell`). The union-find that numbered sorted merges again went
with it: the loop's merges are already in order (`merge_height_cell`)."""


def stable_order_by[T: DType](dist: List[Scalar[T]], mut order: List[Int]):
    """`order` (a permutation of 0 .. m - 1) stably sorted by dist (NumPy's argsort kind='mergesort'): bottom-up merges.
    Once per call of cut_tree."""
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


def linkage_matrix(children: List[Int32], dist: List[Float32], n: Int) raises -> List[Float64]:
    """Z (len(dist) rows x 4, float64) of an estimator's merges as they are: children (m x 2, node n + t made by merge t),
    heights, and the sizes by one pass over the merges."""
    var m = len(dist)
    var size = List[Int](length=n + m, fill=1)
    for t in range(m):  # small-loop(one size per merge: serial by nature, a merge's size is its children's)
        var c0 = Int(children[2 * t])
        var c1 = Int(children[2 * t + 1])
        if c0 < 0 or c1 < 0 or c0 >= n + t or c1 >= n + t:
            raise Error("ValueError: a merge uses a cluster before it is formed (merge " + String(t) + ")")
        size[n + t] = size[Int(children[2 * t])] + size[Int(children[2 * t + 1])]
    var z = List[Float64](length=4 * m, fill=0.0)
    for t in range(m):  # small-loop(four words per merge)
        z[4 * t] = Float64(Int(children[2 * t]))
        z[4 * t + 1] = Float64(Int(children[2 * t + 1]))
        z[4 * t + 2] = Float64(dist[t])
        z[4 * t + 3] = Float64(size[n + t])
    return z^
