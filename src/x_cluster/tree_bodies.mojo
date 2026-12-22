# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MERGE TREE'S BODIES (lane w530-t9, 2026-12-20): what SciPy's `scipy.cluster.hierarchy` computes from a linkage
matrix Z (`cophenet`, `inconsistent`, `leaves_list`, `fcluster`; scipy/cluster/_hierarchy.pyx `cophenetic_distances`,
`inconsistent`, `prelist`, `get_max_dist_for_each_cluster`, `get_max_Rfield_for_each_cluster`, `cluster_monocrit`,
`cluster_maxclust_monocrit`), each written ONCE as a per-unit body (one merge, one leaf or one pair). A device kernel
(`x_cluster/device_tree.mojo`) calls a body with its thread index; the host column (`x_cluster/host/host_ops.mojo`)
calls the same body over the host's cores (`host_cells`). Nothing here imports `std.gpu` or `max.gpu`.

THE TREE (n leaves, m = n - 1 merges; node v < n is leaf v, node n + t the cluster merge t made): `ch` the int words
(left, right) of each merge (Z[t, 0], Z[t, 1]), `par` each node's parent with the root its own (`ClusterOps.
tree_parent`), `hgt` the merge heights (Z[t, 2]) as float32. Every quantity SciPy finds by a depth-first walk from the
root is found here from each unit's own walk along `par` (no stack, no visited set): a unit's answer depends on no
other unit's, so the units run in any order on any number of threads and give the same words.

THE WALK BELOW A MERGE (`tree_walk_cell`): SciPy's order exactly, left subtree, right subtree, then the merge itself
(post-order), descending only into merges and only while the depth is below `limit` (inconsistent's d - 1; every
other use is unlimited). It is stackless: from a node the walk knows whether it came from above, from the left child
or from the right child, and the parent pointer takes it back up. Work: the subtree's merges within the limit.

FLOAT32 (AGENTS.md "Identity and bits"): the heights and statistics are float32 on every column (Apple's GPU has no
float64): each product `identical_mul`, each quotient `identical_div`, each root `identical_sqrt`, every operand
flushed (`ftz`), every sum in the walk's one order. SciPy works in float64: the docstrings of the public functions say
so. Maxima and comparisons are exact.
"""
from std.atomic import Atomic
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from x_cluster.bodies import FPtr, IPtr

#: tree_walk_cell kinds: the leaves below each merge (int), the largest value below (float), inconsistent's row
comptime TREE_WALK_SIZE = 0
comptime TREE_WALK_MAX = 1
comptime TREE_WALK_STATS = 2


@always_inline
def tree_walk_cell[KIND: Int](
    t: Int, ch: IPtr, par: IPtr, hgt: FPtr, val: FPtr, vstride: Int, voff: Int, n: Int, limit: Int, dsti: IPtr,
    dstf: FPtr,
):
    """The walk below merge t (module note), visiting each merge u of its subtree after both of u's subtrees.
    TREE_WALK_SIZE: dsti[t] = the leaves below (the leaf children of the merges visited). TREE_WALK_MAX: dstf[t] =
    the largest val[u * vstride + voff] over the merges visited (SciPy's `get_max_dist_for_each_cluster` with val the
    heights, `get_max_Rfield_for_each_cluster` with val a column of R). TREE_WALK_STATS (SciPy's `inconsistent`, limit
    d - 1): dstf[4 t .. 4 t + 3] = the mean and the standard deviation (n - 1 in the denominator; 0 below two links)
    of the visited heights, their count, and (Z[t, 2] - mean) / std (0 when std is 0)."""
    var root = n + t
    var cur = root
    var depth = 0
    var came = 0  # 0 from above, 1 from the left child, 2 from the right child
    var leaves = 0
    var count = 0
    var s = Float32(0)
    var ss = Float32(0)
    var top = val[t * vstride + voff]
    while True:
        var u = cur - n
        var l = Int(ch[2 * u])
        var r = Int(ch[2 * u + 1])
        if came == 0:
            if depth < limit and l >= n:
                cur = l
                depth += 1
                continue
            came = 1
        if came == 1:
            if depth < limit and r >= n:
                cur = r
                depth += 1
                came = 0
                continue
        # the visit of merge u: after its left and right subtrees (SciPy's order)
        comptime if KIND == TREE_WALK_SIZE:
            if l < n:
                leaves += 1
            if r < n:
                leaves += 1
        elif KIND == TREE_WALK_MAX:
            var v = val[u * vstride + voff]
            if v > top:
                top = v
        else:
            var h = ftz(hgt[u])
            count += 1
            s = ftz(s + h)
            ss = ftz(ss + ftz(identical_mul(h, h)))
        if cur == root:
            break
        var p = Int(par[cur])
        came = 2 if Int(ch[2 * (p - n) + 1]) == cur else 1
        cur = p
        depth -= 1
    comptime if KIND == TREE_WALK_SIZE:
        dsti[t] = Int32(leaves)
    elif KIND == TREE_WALK_MAX:
        dstf[t] = top
    else:
        var c = Float32(count)
        var mean = ftz(identical_div(s, c))
        var std = Float32(0)
        if count >= 2:
            var var_num = ftz(ss - ftz(identical_div(ftz(identical_mul(s, s)), c)))
            var variance = ftz(identical_div(var_num, Float32(count - 1)))
            if variance > Float32(0):
                std = identical_sqrt(variance)
        var coef = Float32(0)
        if std > Float32(0):
            coef = ftz(identical_div(ftz(ftz(hgt[t]) - mean), std))
        dstf[4 * t] = mean
        dstf[4 * t + 1] = std
        dstf[4 * t + 2] = c
        dstf[4 * t + 3] = coef


@always_inline
def tree_node_size(v: Int, n: Int, sizes: IPtr) -> Int:
    """The leaves below node v: 1 for a leaf, its merge's count otherwise."""
    return 1 if v < n else Int(sizes[v - n])


@always_inline
def tree_order_cell(leaf: Int, ch: IPtr, par: IPtr, sizes: IPtr, n: Int, pos: IPtr, start: IPtr, order: IPtr):
    """SciPy's `prelist` (the leaves left to right, each merge's left subtree first) for one leaf: its position is the
    leaves of every left sibling on its way to the root; order[pos] = leaf. A leaf that is the leftmost of a merge's
    subtree (every step up so far from a left child) writes that position as the merge's first: start[u]."""
    var at = 0
    var v = leaf
    while True:
        var p = Int(par[v])
        if p == v:
            break
        var u = p - n
        if Int(ch[2 * u + 1]) == v:
            at += tree_node_size(Int(ch[2 * u]), n, sizes)
        v = p
    pos[leaf] = Int32(at)
    order[at] = Int32(leaf)
    v = leaf
    while True:
        var p = Int(par[v])
        if p == v or Int(ch[2 * (p - n)]) != v:
            break
        start[p - n] = Int32(at)
        v = p


@always_inline
def tree_cophenet_cell(
    t: Int, k: Int, ch: IPtr, sizes: IPtr, pos: IPtr, start: IPtr, order: IPtr, hgt: FPtr, n: Int, dst: FPtr,
):
    """SciPy's `cophenetic_distances` for pair k of merge t: the k-th (left leaf, right leaf) pair across merge t
    (k < left size x right size, the leaves of each side contiguous in `prelist` order) takes merge t's height, at its
    condensed index (i < j: n i - i (i + 1) / 2 + j - i - 1). Every pair i < j is written by exactly one (t, k)."""
    var l = Int(ch[2 * t])
    var r = Int(ch[2 * t + 1])
    var sr = tree_node_size(r, n, sizes)
    var l0 = Int(pos[l]) if l < n else Int(start[l - n])
    var r0 = Int(pos[r]) if r < n else Int(start[r - n])
    var a = Int(order[l0 + k // sr])
    var b = Int(order[r0 + k % sr])
    var i = a if a < b else b
    var j = b if a < b else a
    dst[n * i - (i * (i + 1)) // 2 + j - i - 1] = hgt[t]


@always_inline
def tree_min_edge_cell(
    leaf: Int, ch: IPtr, par: IPtr, sizes: IPtr, pos: IPtr, start: IPtr, order: IPtr, hgt: FPtr, dm: FPtr, n: Int,
    dst: IPtr,
):
    """A SINGLE-LINKAGE tree's spanning tree edges (lane w702; x_cluster/single_order.mojo), one leaf's part: at each
    merge t on the leaf's way to the root, the rows j > leaf of the sibling subtree (contiguous in `tree_order`'s
    layout) whose distance dm[leaf * n + j] IS the merge's height take dst[t] = min(dst[t], leaf * n + j): over all the
    leaves, the merge's closest pair, the lowest (i, j) on a tie. Every pair i < j is read once, by leaf i; an integer
    minimum: any order of the leaves gives the same words. `dst` starts at Int32.MAX; n * n fits Int32 (the dense
    route's own bound)."""
    var v = leaf
    while True:
        var p = Int(par[v])
        if p == v:
            break
        var t = p - n
        var s = Int(ch[2 * t])
        if s == v:
            s = Int(ch[2 * t + 1])
        var s0 = Int(pos[s]) if s < n else Int(start[s - n])
        var s1 = s0 + tree_node_size(s, n, sizes)
        var h = hgt[t]
        var best = Int32.MAX
        for q in range(s0, s1):
            var j = Int(order[q])
            if j > leaf and dm[leaf * n + j] == h:
                var key = Int32(leaf * n + j)
                if key < best:
                    best = key
        if best != Int32.MAX:
            _ = Atomic[Int32].min(dst.unsafe_offset(t), best)
        v = p


@always_inline
def tree_tour_cell(t: Int, ch: IPtr, par: IPtr, sizes: IPtr, n: Int, ent: IPtr, ext: IPtr):
    """Merge t's place in SciPy's depth-first walk of the merges (`cluster_monocrit`: left merge first, then right),
    counted in events, one when the walk enters a merge and one when it leaves it: ent[t] = 2 pre - depth (pre: the
    merges entered before it, its ancestors and every merge of a left subtree on its way down; depth: its ancestors),
    ext[t] = ent[t] + 2 (merges below it, itself included) - 1."""
    var depth = 0
    var pre = 0
    var v = n + t
    while True:
        var p = Int(par[v])
        if p == v:
            break
        depth += 1
        var u = p - n
        if Int(ch[2 * u + 1]) == v:
            var l = Int(ch[2 * u])
            if l >= n:
                pre += Int(sizes[l - n]) - 1
        v = p
    pre += depth
    var e = 2 * pre - depth
    ent[t] = Int32(e)
    ext[t] = Int32(e + 2 * (Int(sizes[t]) - 1) - 1)


@always_inline
def tree_flat_key_cell(
    leaf: Int, ch: IPtr, par: IPtr, mc: FPtr, thr: Float32, n: Int, ent: IPtr, ext: IPtr, keys: IPtr, flags: IPtr,
):
    """SciPy's `cluster_monocrit` for one leaf: its flat cluster is led by the HIGHEST merge above it with mc <= thr
    (the first such merge on the walk down from the root), else it is a cluster of its own. Each cluster gets a key in
    the order SciPy's walk numbers clusters: a led cluster when the walk enters its leader (2 ent), a leaf of its own
    when the walk leaves its parent, the left child before the right (2 ext + side). keys[leaf] = the key; flags[key]
    = 1 (every leaf of one cluster writes the same word)."""
    var v = leaf
    var lead = -1
    while True:
        var p = Int(par[v])
        if p == v:
            break
        if mc[p - n] <= thr:
            lead = p
        v = p
    var key: Int
    if lead >= 0:
        key = 2 * Int(ent[lead - n])
    else:
        var p = Int(par[leaf])
        var side = 1 if Int(ch[2 * (p - n) + 1]) == leaf else 0
        key = 2 * Int(ext[p - n]) + side
    keys[leaf] = Int32(key)
    flags[key] = 1


@always_inline
def tree_flat_label_cell(leaf: Int, keys: IPtr, rank: IPtr, labels: IPtr):
    """The flat cluster number of a leaf: 1 + the clusters keyed before its own (rank is the exclusive scan of the
    key flags)."""
    labels[leaf] = rank[Int(keys[leaf])] + 1
