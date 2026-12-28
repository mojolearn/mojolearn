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
from std.memory import bitcast

from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from core.step_words import StepInt32s, StepUInt64s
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
    var top = val[unsafe_offset=t * vstride + voff]
    while True:
        var u = cur - n
        var l = Int(ch[unsafe_offset=2 * u])
        var r = Int(ch[unsafe_offset=2 * u + 1])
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
            var v = val[unsafe_offset=u * vstride + voff]
            if v > top:
                top = v
        else:
            var h = ftz(hgt[unsafe_offset=u])
            count += 1
            s = ftz(s + h)
            ss = ftz(ss + ftz(identical_mul(h, h)))
        if cur == root:
            break
        var p = Int(par[unsafe_offset=cur])
        came = 2 if Int(ch[unsafe_offset=2 * (p - n) + 1]) == cur else 1
        cur = p
        depth -= 1
    comptime if KIND == TREE_WALK_SIZE:
        dsti[unsafe_offset=t] = Int32(leaves)
    elif KIND == TREE_WALK_MAX:
        dstf[unsafe_offset=t] = top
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
            coef = ftz(identical_div(ftz(ftz(hgt[unsafe_offset=t]) - mean), std))
        dstf[unsafe_offset=4 * t] = mean
        dstf[unsafe_offset=4 * t + 1] = std
        dstf[unsafe_offset=4 * t + 2] = c
        dstf[unsafe_offset=4 * t + 3] = coef


@always_inline
def tree_node_size(v: Int, n: Int, sizes: IPtr) -> Int:
    """The leaves below node v: 1 for a leaf, its merge's count otherwise."""
    return 1 if v < n else Int(sizes[unsafe_offset=v - n])


# linkage's Z FROM ITS MERGE RECORDS (lane w1032): the rows are independent of each other once the merges are made.
#
# THE ORDER OF THE ROWS (audit w1032a). SciPy's `linkage` sorts the merges of every method but centroid and median by
# height (`np.argsort(kind='mergesort')`: equal heights keep their order) and numbers the clusters again as it goes down
# the sorted rows (`label`). The merge loop here takes the closest pair of all at every step, and no update of single,
# complete, average, weighted or ward puts a cluster nearer than the pair just merged was, so its merges are already
# SciPy's sorted rows, except where an average's rounding puts a height below the one before it: single's and complete's
# heights are input distances, chosen and never computed. Then, and only then, the merges are sorted and numbered again.
# A centroid or median merge can really lie below the one before it, and SciPy leaves those rows as they were made.
@always_inline
def _height_key(h: Float32) -> UInt32:
    """A height's order as an integer (heights are not negative; a zero's sign is dropped): the Apple GPU's float
    compare reads a subnormal as zero."""
    return bitcast[DType.uint32](h) & UInt32(0x7FFFFFFF)


@always_inline
def merge_falls_cell(t: Int, hgt: FPtr) -> Bool:
    """Whether merge t lies below the merge before it."""
    return t > 0 and _height_key(hgt[unsafe_offset=t]) < _height_key(hgt[unsafe_offset=t - 1])


@always_inline
def merge_rank_cell(t: Int, hgt: FPtr, m: Int, order: IPtr):
    """order[r] = t, r the merges that come before merge t by height, then by the order they were made in: one pass over
    the merges a thread, no more work in all than the n x n distances were."""
    var key = _height_key(hgt[unsafe_offset=t])
    var r = 0
    for u in range(m):
        var other = _height_key(hgt[unsafe_offset=u])
        if other < key or (other == key and u < t):
            r += 1
    order[unsafe_offset=r] = Int32(t)


@always_inline
def _label_root(parent: IPtr, leaf: Int) -> Int:
    """The cluster a leaf is in (SciPy's `LinkageUnionFind.find`, the path compressed)."""
    var root = leaf
    while Int(parent[unsafe_offset=root]) != root:
        root = Int(parent[unsafe_offset=root])
    var v = leaf
    while v != root:
        var above = Int(parent[unsafe_offset=v])
        parent[unsafe_offset=v] = Int32(root)
        v = above
    return root


@always_inline
def merge_label(ch: IPtr, hgt: FPtr, order: IPtr, n: Int, m: Int, work: IPtr, dch: IPtr, dhgt: FPtr):
    """SciPy's `label` over the sorted merges: row k joins the clusters that hold one leaf of each side of merge order[k],
    lower number first, into cluster n + k. A side's leaf is its highest (SciPy's nearest-neighbour chain keeps a merged
    cluster in the higher of its two rows). SERIAL BY NATURE, one thread: each row's numbers are those the rows before it
    made; it runs only when a height fell (`merge_falls_cell`), once a call, a few words a merge. `work`: 2 (n + m)
    words, each cluster's parent, then its leaf."""
    var leaf = work.unsafe_offset(n + m)
    for v in range(n + m):
        work[unsafe_offset=v] = Int32(v)
    for v in range(n):
        leaf[unsafe_offset=v] = Int32(v)
    for t in range(m):
        leaf[unsafe_offset=n + t] = max(leaf[unsafe_offset=Int(ch[unsafe_offset=2 * t])],
                                        leaf[unsafe_offset=Int(ch[unsafe_offset=2 * t + 1])])
    for k in range(m):
        var t = Int(order[unsafe_offset=k])
        var x = _label_root(work, Int(leaf[unsafe_offset=Int(ch[unsafe_offset=2 * t])]))
        var y = _label_root(work, Int(leaf[unsafe_offset=Int(ch[unsafe_offset=2 * t + 1])]))
        work[unsafe_offset=x] = Int32(n + k)
        work[unsafe_offset=y] = Int32(n + k)
        dch[unsafe_offset=2 * k] = Int32(min(x, y))
        dch[unsafe_offset=2 * k + 1] = Int32(max(x, y))
        dhgt[unsafe_offset=k] = hgt[unsafe_offset=t]


@always_inline
def merge_row_cell(t: Int, ch: IPtr, hgt: FPtr, sizes: IPtr, turned: IPtr, turns: Bool, dst: FPtr):
    """Row t of Z: the two clusters merged (exchanged where `turns` and turned[t]), the height, the leaves below. A
    cluster's number is below 2^24, which the n x n distances bound far sooner, so float32 holds it exactly."""
    var l = ch[unsafe_offset=2 * t]
    var r = ch[unsafe_offset=2 * t + 1]
    if turns and turned[unsafe_offset=t] != Int32(0):
        l = ch[unsafe_offset=2 * t + 1]
        r = ch[unsafe_offset=2 * t]
    dst[unsafe_offset=4 * t] = Float32(Int(l))
    dst[unsafe_offset=4 * t + 1] = Float32(Int(r))
    dst[unsafe_offset=4 * t + 2] = hgt[unsafe_offset=t]
    dst[unsafe_offset=4 * t + 3] = Float32(Int(sizes[unsafe_offset=t]))


@always_inline
def tree_order_cell(leaf: Int, ch: IPtr, par: IPtr, sizes: IPtr, n: Int, pos: IPtr, start: IPtr, order: IPtr):
    """SciPy's `prelist` (the leaves left to right, each merge's left subtree first) for one leaf: its position is the
    leaves of every left sibling on its way to the root; order[pos] = leaf. A leaf that is the leftmost of a merge's
    subtree (every step up so far from a left child) writes that position as the merge's first: start[u]."""
    var at = 0
    var v = leaf
    while True:
        var p = Int(par[unsafe_offset=v])
        if p == v:
            break
        var u = p - n
        if Int(ch[unsafe_offset=2 * u + 1]) == v:
            at += tree_node_size(Int(ch[unsafe_offset=2 * u]), n, sizes)
        v = p
    pos[unsafe_offset=leaf] = Int32(at)
    order[unsafe_offset=at] = Int32(leaf)
    v = leaf
    while True:
        var p = Int(par[unsafe_offset=v])
        if p == v or Int(ch[unsafe_offset=2 * (p - n)]) != v:
            break
        start[unsafe_offset=p - n] = Int32(at)
        v = p


@always_inline
def tree_cophenet_cell(
    t: Int, k: Int, ch: IPtr, sizes: IPtr, pos: IPtr, start: IPtr, order: IPtr, hgt: FPtr, n: Int, dst: FPtr,
):
    """SciPy's `cophenetic_distances` for pair k of merge t: the k-th (left leaf, right leaf) pair across merge t
    (k < left size x right size, the leaves of each side contiguous in `prelist` order) takes merge t's height, at its
    condensed index (i < j: n i - i (i + 1) / 2 + j - i - 1). Every pair i < j is written by exactly one (t, k)."""
    var l = Int(ch[unsafe_offset=2 * t])
    var r = Int(ch[unsafe_offset=2 * t + 1])
    var sr = tree_node_size(r, n, sizes)
    var l0 = Int(pos[unsafe_offset=l]) if l < n else Int(start[unsafe_offset=l - n])
    var r0 = Int(pos[unsafe_offset=r]) if r < n else Int(start[unsafe_offset=r - n])
    var a = Int(order[unsafe_offset=l0 + k // sr])
    var b = Int(order[unsafe_offset=r0 + k % sr])
    var i = a if a < b else b
    var j = b if a < b else a
    dst[unsafe_offset=n * i - (i * (i + 1)) // 2 + j - i - 1] = hgt[unsafe_offset=t]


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
        var p = Int(par[unsafe_offset=v])
        if p == v:
            break
        depth += 1
        var u = p - n
        if Int(ch[unsafe_offset=2 * u + 1]) == v:
            var l = Int(ch[unsafe_offset=2 * u])
            if l >= n:
                pre += Int(sizes[unsafe_offset=l - n]) - 1
        v = p
    pre += depth
    var e = 2 * pre - depth
    ent[unsafe_offset=t] = Int32(e)
    ext[unsafe_offset=t] = Int32(e + 2 * (Int(sizes[unsafe_offset=t]) - 1) - 1)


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
        var p = Int(par[unsafe_offset=v])
        if p == v:
            break
        if mc[unsafe_offset=p - n] <= thr:
            lead = p
        v = p
    var key: Int
    if lead >= 0:
        key = 2 * Int(ent[unsafe_offset=lead - n])
    else:
        var p = Int(par[unsafe_offset=leaf])
        var side = 1 if Int(ch[unsafe_offset=2 * (p - n) + 1]) == leaf else 0
        key = 2 * Int(ext[unsafe_offset=p - n]) + side
    keys[unsafe_offset=leaf] = Int32(key)
    flags[unsafe_offset=key] = 1


@always_inline
def tree_flat_label_cell(leaf: Int, keys: IPtr, rank: IPtr, labels: IPtr):
    """The flat cluster number of a leaf: 1 + the clusters keyed before its own (rank is the exclusive scan of the
    key flags)."""
    labels[unsafe_offset=leaf] = rank[unsafe_offset=Int(keys[unsafe_offset=leaf])] + 1


# ---------------------------------------------------------------- leaders (lane w809)
#
# SciPy's `leaders(Z, T)`: a node leads a flat cluster when every leaf below it carries one number of T and its parent's
# leaves do not. The leaves below a merge stand side by side in `prelist` order (`tree_order_cell`), so they carry one
# number when no place among them but the first changes it: a difference of two words of the running count of changes.


@always_inline
def tree_change_cell(k: Int, order: IPtr, numbers: IPtr, changes: IPtr):
    """changes[k] = 1 where the k-th leaf left to right carries another number than the leaf before it."""
    changes[unsafe_offset=k] = 1 if k > 0 and numbers[unsafe_offset=Int(order[unsafe_offset=k])] != numbers[unsafe_offset=Int(order[unsafe_offset=k - 1])] else 0


@always_inline
def tree_one_number(v: Int, n: Int, sizes: IPtr, start: IPtr, changed: IPtr) -> Bool:
    """Whether the leaves below node v carry one number; changed[k] counts the changes at the places before k (n + 1
    words)."""
    if v < n:
        return True
    var lo = Int(start[unsafe_offset=v - n])
    return changed[unsafe_offset=lo + Int(sizes[unsafe_offset=v - n])] == changed[unsafe_offset=lo + 1]


@always_inline
def tree_leader_key_cell(
    v: Int, n: Int, ch: IPtr, par: IPtr, sizes: IPtr, start: IPtr, ext: IPtr, changed: IPtr, keys: IPtr, flags: IPtr,
):
    """keys[v] = node v's place in SciPy's walk when it leads a flat cluster (the leave event of its parent, the left
    child before the right; the root alone 0), and flags there 1; else keys[v] = -1."""
    keys[unsafe_offset=v] = Int32(-1)
    if not tree_one_number(v, n, sizes, start, changed):
        return
    var p = Int(par[unsafe_offset=v])
    var key = 0
    if p != v:
        if tree_one_number(p, n, sizes, start, changed):
            return
        key = 2 * Int(ext[unsafe_offset=p - n]) + (1 if Int(ch[unsafe_offset=2 * (p - n) + 1]) == v else 0)
    keys[unsafe_offset=v] = Int32(key)
    flags[unsafe_offset=key] = 1


@always_inline
def tree_leader_cell(
    v: Int, n: Int, start: IPtr, order: IPtr, numbers: IPtr, keys: IPtr, rank: IPtr, nodes: IPtr, clusters: IPtr,
):
    """A leader's node and its number, at the count of the leaders before it."""
    if keys[unsafe_offset=v] < 0:
        return
    var at = Int(rank[unsafe_offset=Int(keys[unsafe_offset=v])])
    nodes[unsafe_offset=at] = Int32(v)
    clusters[unsafe_offset=at] = numbers[unsafe_offset=v if v < n else Int(order[unsafe_offset=Int(start[unsafe_offset=v - n])])]


# ---------------------------------------------------------------- cut_tree (lane w780)


@always_inline
def tree_cut_key_cell(
    leaf: Int, applied: Int, par: IPtr, rank: IPtr, low: IPtr, n: Int, keys: IPtr, flags: IPtr, at: Int,
):
    """SciPy's `cut_tree` for one leaf and one column, the partition after the first `applied` merges of SciPy's order
    (`rank[t]` merge t's place in it): the leaf's cluster is led by its highest ancestor among them, else it is the leaf
    alone. SciPy numbers a merged cluster by the lower of its two numbers and closes the gap, from 0 .. n - 1 at the
    leaves, so a cluster's number is its rank by its lowest leaf. keys[at] = that lowest leaf (`low[t]` for merge t);
    flags[at] = 1 on the leaf that is the lowest of its cluster."""
    var v = leaf
    var lead = -1
    while True:
        var p = Int(par[unsafe_offset=v])
        if p == v:
            break
        if Int(rank[unsafe_offset=p - n]) < applied:
            lead = p - n
        v = p
    var key = leaf if lead < 0 else Int(low[unsafe_offset=lead])
    keys[unsafe_offset=at] = Int32(key)
    flags[unsafe_offset=at] = 1 if key == leaf else 0


# ---------------------------------------------------------------- optimal_leaf_ordering (lane w780)
#
# Bar-Joseph, Gifford and Jaakkola (2001), SciPy's `optimal_leaf_ordering`: of the 2^(n - 1) orders a tree allows, the one
# with the least sum of distances between neighbouring leaves. Leaves are named by their POSITION in `prelist` order
# (`tree_order_cell`), so every node is a range of positions. For merge t with the left range L and the right range R,
#
#     T(p, k) = min over m in far(L, p) of cost(p, m) + D(m, k)        p in L, k in R
#     cost(p, q) = min over k in far(R, q) of T(p, k) + cost(k, q)     p in L, q in R
#
# cost(p, q) is the least length of t's leaves laid out from p at one end to q at the other. far(S, p) is the child of S
# that does not hold p (p itself when S is one leaf, cost 0). A pair of positions meets in exactly one merge, so ONE n x n
# matrix holds every cost (at the lower position's row, the higher one's column) and every T (mirrored: at [k, p]), and one
# int matrix of the same layout the k and the m that gave them. A tie takes the lowest position. Work n^3, each merge's
# cells independent, a merge after the two it joins (it reads their cells).
#
# THE DEVICE LAYS A LEVEL OF THE TREE AT A TIME (lane w1040): the merges at one depth below the root join disjoint ranges
# of positions and read cells of deeper merges only, so the cells of all of them are one launch, the deepest level first.
# The device lists the merges level by level, the root first, by a counting sort: a merge's depth and its level's counts
# (`olo_depth_cell`), the exclusive scan of the counts, the merge's place (`olo_place_cell`), the exclusive scans of the
# cells in that order (`olo_before_cell`). A cell is named by its number among all n (n - 1) / 2 in the list's order and
# finds its merge by bisection of its level. The merges of a level are listed as their threads arrive, so WHICH thread lays
# a cell can differ between runs, never the cell: its value is a function of the merge and its two positions alone.
#
# WORK OF THE LISTING, in n: the walks up take one step for each merge above a merge, together less than the n (n - 1) / 2
# cells (a merge of l and r leaves is above l + r - 2 merges, at most its l r cells less one); everything else is a few
# words a merge.
#
# A count of cells can pass 31 bits, and the scans and atomics are of 32: it is kept as its low OLO_LOW bits and the rest,
# each summed alone. The low parts' sum stays below 2^31 up to 2^19 merges, whose cost matrix would be a terabyte.
comptime OLO_LOW = 12


@always_inline
def olo_pairs(t: Int, ch: StepInt32s, sizes: IPtr, n: Int) -> Int:
    """Merge t's cells: its left leaves times its right leaves."""
    return tree_node_size(Int(ch.load(2 * t)), n, sizes) * tree_node_size(Int(ch.load(2 * t + 1)), n, sizes)


@always_inline
def olo_left(n: Int, ch: StepInt32s, sizes: IPtr) -> Int:
    """The leaves of the root's first child."""
    return tree_node_size(Int(ch.load(2 * (n - 2))), n, sizes)


@always_inline
def olo_depth_cell(
    t: Int, n: Int, m: Int, ch: StepInt32s, sizes: IPtr, par: StepInt32s, depth: StepInt32s, count: StepInt32s,
    width: StepInt32s,
):
    """depth[t] = the merges above merge t: at most m - 1 steps up (`tree_parent`: the root is its own parent). Its level
    counts one merge more in count[level], and its cells in width[2 level] (the low bits) and width[2 level + 1]."""
    var at = n + t
    var above = 0
    for _ in range(m):  # small-loop(the merges above one merge)
        var up = Int(par.load(at))
        if up == at:
            break
        at = up
        above += 1
    depth.store(t, Int32(above))
    var cells = olo_pairs(t, ch, sizes, n)
    _ = count.add_to(above, Int32(1))
    _ = width.add_to(2 * above, Int32(cells & ((1 << OLO_LOW) - 1)))
    _ = width.add_to(2 * above + 1, Int32(cells >> OLO_LOW))


@always_inline
def olo_place_cell(
    t: Int, n: Int, ch: StepInt32s, sizes: IPtr, depth: StepInt32s, first: StepInt32s, taken: StepInt32s,
    listed: StepInt32s, low: StepInt32s, high: StepInt32s,
):
    """Merge t takes the next free place of its level's, which begin at first[level]: listed, and its cells there."""
    var level = Int(depth.load(t))
    var at = Int(first.load(level) + taken.add_to(level, Int32(1)))
    var cells = olo_pairs(t, ch, sizes, n)
    listed.store(at, Int32(t))
    low.store(at, Int32(cells & ((1 << OLO_LOW) - 1)))
    high.store(at, Int32(cells >> OLO_LOW))


@always_inline
def olo_before_cell(at: Int, low: StepInt32s, high: StepInt32s, before: StepUInt64s):
    """before[at] = the cells of the merges listed before place `at`, from the scans of their two parts."""
    before.store(at, (UInt64(Int(high.load(at))) << UInt64(OLO_LOW)) + UInt64(Int(low.load(at))))


@always_inline
def olo_find(cell: Int, level: Int, first: StepInt32s, count: StepInt32s, before: StepUInt64s) -> Int:
    """The place of the merge that cell `cell`, one of `level`'s, belongs to: the last of the level's with no more cells
    before it (every merge has a cell, so they ascend)."""
    var lo = Int(first.load(level))
    var hi = lo + Int(count.load(level))
    while hi - lo > 1:  # small-loop(bisection: log2 of the level's merges)
        var mid = (lo + hi) // 2
        if before.load(mid) <= UInt64(cell):
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def olo_far(child: Int, p: Int, n: Int, ch: IPtr, sizes: IPtr, start: IPtr, mut lo: Int, mut hi: Int):
    """far(child, p) as positions [lo, hi): the child of `child` that does not hold position p; p itself for a leaf."""
    if child < n:
        lo = p
        hi = p + 1
        return
    var u = child - n
    var first = Int(start[unsafe_offset=u])
    var middle = first + tree_node_size(Int(ch[unsafe_offset=2 * u]), n, sizes)
    if p < middle:
        lo = middle
        hi = first + Int(sizes[unsafe_offset=u])
    else:
        lo = first
        hi = middle


@always_inline
def olo_distance(a: Int, b: Int, order: IPtr, d: FPtr, n: Int) -> Float32:
    """The distance of the leaves at two positions, from the condensed distances of the observations."""
    var x = Int(order[unsafe_offset=a])
    var y = Int(order[unsafe_offset=b])
    var i = x if x < y else y
    var j = y if x < y else x
    return ftz(d[unsafe_offset=n * i - (i * (i + 1)) // 2 + j - i - 1])


@always_inline
def olo_reach_cell(
    t: Int, c: Int, ch: IPtr, sizes: IPtr, start: IPtr, order: IPtr, d: FPtr, n: Int, cost: FPtr, arg: IPtr,
):
    """T(p, k) of merge t for cell c of its left x right pairs, stored at [k, p]."""
    var left = Int(ch[unsafe_offset=2 * t])
    var right = Int(ch[unsafe_offset=2 * t + 1])
    var sr = tree_node_size(right, n, sizes)
    var p = Int(start[unsafe_offset=t]) + c // sr
    var k = Int(start[unsafe_offset=t]) + tree_node_size(left, n, sizes) + c % sr
    var lo = 0
    var hi = 0
    olo_far(left, p, n, ch, sizes, start, lo, hi)
    var least = Float32(0)
    var at = -1
    for m in range(lo, hi):
        var own = Float32(0)
        if m != p:
            own = cost[unsafe_offset=p * n + m] if p < m else cost[unsafe_offset=m * n + p]
        var v = ftz(own + olo_distance(m, k, order, d, n))
        if at < 0 or v < least:
            least = v
            at = m
    cost[unsafe_offset=k * n + p] = least
    arg[unsafe_offset=k * n + p] = Int32(at)


@always_inline
def olo_cost_cell(t: Int, c: Int, ch: IPtr, sizes: IPtr, start: IPtr, n: Int, cost: FPtr, arg: IPtr):
    """cost(p, q) of merge t for cell c of its left x right pairs, stored at [p, q]; reads merge t's T."""
    var left = Int(ch[unsafe_offset=2 * t])
    var right = Int(ch[unsafe_offset=2 * t + 1])
    var sr = tree_node_size(right, n, sizes)
    var p = Int(start[unsafe_offset=t]) + c // sr
    var q = Int(start[unsafe_offset=t]) + tree_node_size(left, n, sizes) + c % sr
    var lo = 0
    var hi = 0
    olo_far(right, q, n, ch, sizes, start, lo, hi)
    var least = Float32(0)
    var at = -1
    for k in range(lo, hi):
        var own = Float32(0)
        if k != q:
            own = cost[unsafe_offset=k * n + q] if k < q else cost[unsafe_offset=q * n + k]
        var v = ftz(cost[unsafe_offset=k * n + p] + own)
        if at < 0 or v < least:
            least = v
            at = k
    cost[unsafe_offset=p * n + q] = least
    arg[unsafe_offset=p * n + q] = Int32(at)


@always_inline
def olo_end_cell(p: Int, left: Int, n: Int, cost: FPtr, best: FPtr, end: IPtr):
    """The root's best right end for left end p < left: the lowest position on a tie."""
    var at = left
    var least = cost[unsafe_offset=p * n + left]
    for q in range(left + 1, n):
        var v = cost[unsafe_offset=p * n + q]
        if v < least:
            least = v
            at = q
    best[unsafe_offset=p] = least
    end[unsafe_offset=p] = Int32(at)


@always_inline
def olo_trace(
    left: Int, n: Int, ch: IPtr, sizes: IPtr, start: IPtr, best: FPtr, end: IPtr, arg: IPtr, first: IPtr, last: IPtr,
    turned: IPtr,
):
    """turned[t] = 1 for every merge whose two children change places. Serial by nature, n - 1 steps of a few words: a
    merge's ends are given by the merge above it. first / last: the positions at each merge's two ends."""
    var root = n - 2
    var p = 0
    for u in range(1, left):
        if best[unsafe_offset=u] < best[unsafe_offset=p]:
            p = u
    first[unsafe_offset=root] = Int32(p)
    last[unsafe_offset=root] = end[unsafe_offset=p]
    for back in range(n - 1):
        var t = root - back
        var l = Int(ch[unsafe_offset=2 * t])
        var r = Int(ch[unsafe_offset=2 * t + 1])
        var a = Int(first[unsafe_offset=t])
        var b = Int(last[unsafe_offset=t])
        var flip = a > b
        var lo = b if flip else a
        var hi = a if flip else b
        var k = Int(arg[unsafe_offset=lo * n + hi])
        var m = Int(arg[unsafe_offset=k * n + lo])
        turned[unsafe_offset=t] = 1 if flip else 0
        if l >= n:
            first[unsafe_offset=l - n] = Int32(m if flip else lo)
            last[unsafe_offset=l - n] = Int32(lo if flip else m)
        if r >= n:
            first[unsafe_offset=r - n] = Int32(hi if flip else k)
            last[unsafe_offset=r - n] = Int32(k if flip else hi)
