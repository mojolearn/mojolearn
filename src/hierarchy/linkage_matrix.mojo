# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S LINKAGE MATRIX Z OF A MERGE LIST (lane w530-t9, 2026-12-20): ONE BODY for `cluster.hierarchy.linkage`
(hierarchy/linkage_fn.mojo) and AgglomerativeClustering's `linkage_matrix_` (hierarchy/hierarchy_member.mojo, built at
the attribute's read). Host words in, host words out; no kernel, no column (the merge loop already handed its children
and heights back as host words). Serial by nature: each merge's size is its two children's, and SciPy's relabelling
follows the merges before it; O(n) words once per call (a stable sort only when the heights are out of order).

WHY IT IS NOT A KERNEL, and carries no driver-loop tag (audit w1011a): these loops walk the n - 1 merges of the finished
tree and read their heights, so their length grows with the rows and docs/plans/GPU_PATH_HOST_LOOPS.md's tag would be
false. No distance and no observation is read here. The relabelling is a union-find whose every step reads the one
before, which one device thread would run, more slowly; it follows a merge loop of n steps over n x n distances."""


def stable_order_by[T: DType](dist: List[Scalar[T]], mut order: List[Int]):
    """`order` (a permutation of 0 .. m - 1) stably sorted by dist (NumPy's argsort kind='mergesort'): bottom-up merges.
    Once per call: linkage's only when the heights are out of order, cut_tree's (float64 heights) always."""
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
        var c0 = Int(children[2 * t])
        var c1 = Int(children[2 * t + 1])
        if c0 < 0 or c1 < 0 or c0 >= n + t or c1 >= n + t:
            raise Error("ValueError: a merge uses a cluster before it is formed (merge " + String(t) + ")")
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
    stable_order_by[DType.float32](dist, order)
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
