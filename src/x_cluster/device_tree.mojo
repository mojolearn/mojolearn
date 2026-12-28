# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S TREE-CUT AND CONNECTIVITY KERNELS (lane
apple-fast-py2mojo-cluster, 2026-10-03): the AgglomerativeClustering steps
that ran in Python after the device fit (`_hierarchy_impl._connectivity_edges`,
`_hc_cut`'s leaf walk, `_heads`, the distance-threshold count). One thread per
cell, leaf or merge; every count an atomic integer. `DeviceOps` enqueues them;
the host column runs the same steps in loops (`x_cluster/host/host_ops.mojo`).
Only the GPU binding imports this file."""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx

from x_cluster.bodies import FPtr, IPtr
from x_cluster.tree_bodies import (
    tree_walk_cell, tree_order_cell, tree_cophenet_cell, tree_tour_cell, tree_flat_key_cell, tree_flat_label_cell,
    tree_node_size, tree_cut_key_cell, olo_reach_cell, olo_cost_cell, olo_end_cell, olo_trace,
    olo_depth_cell, olo_place_cell, olo_before_cell, olo_find, olo_left,
    tree_change_cell, tree_leader_key_cell, tree_leader_cell,
    merge_falls_cell, merge_rank_cell, merge_label, merge_row_cell,
)
from core.step_words import StepInt32s, StepUInt64s
from x_cluster.device_post import UPtr


from core.launch_words import launch_tid as _tid


def agc_edges_mode_kernel(src: FPtr, cnt: Int32, n: Int32, mode: Int32, adj: IPtr, bad: IPtr):
    """mode 1: `src` is the dense n x n connectivity matrix (cnt = n * n),
    cell t = (t / n, t % n); mode 2: `src` is the COO rows, columns and values
    (cnt each, concatenated, the indices as exact floats). A nonzero entry
    off the diagonal is an edge, both ways (sklearn `_fix_connectivity`)."""
    var t = _tid()
    if t >= Int(cnt):
        return
    var N = Int(n)
    var r: Int
    var c: Int
    var v: Float32
    if mode == 1:
        r = t // N
        c = t - r * N
        v = src[unsafe_offset=t]
    else:
        r = Int(src[unsafe_offset=t])
        c = Int(src[unsafe_offset=Int(cnt) + t])
        v = src[unsafe_offset=2 * Int(cnt) + t]
    if v == Float32(0) or r == c:
        return
    if r < 0 or r >= N or c < 0 or c >= N:
        bad[unsafe_offset=0] = 1
        return
    adj[unsafe_offset=r * N + c] = 1
    adj[unsafe_offset=c * N + r] = 1


def tree_parent_init_kernel(total: Int32, parent: IPtr):
    var j = _tid()
    if j < Int(total):
        parent[unsafe_offset=j] = Int32(j)


def tree_parent_kernel(children: IPtr, n: Int32, m: Int32, parent: IPtr):
    """Merge t joins children[2t] and children[2t+1] into node n + t."""
    var t = _tid()
    if t < Int(m):
        parent[unsafe_offset=Int(children[unsafe_offset=2 * t])] = n + Int32(t)
        parent[unsafe_offset=Int(children[unsafe_offset=2 * t + 1])] = n + Int32(t)


def tree_root_flag_kernel(parent: IPtr, total: Int32, flags: IPtr):
    var j = _tid()
    if j < Int(total):
        flags[unsafe_offset=j] = 1 if Int(parent[unsafe_offset=j]) == j else 0


def tree_root_rank_kernel(flags: IPtr, scan: IPtr, total: Int32, rank1: IPtr):
    """rank1[j] = 1 + the number of roots below j, for a root; 0 otherwise."""
    var j = _tid()
    if j < Int(total):
        rank1[unsafe_offset=j] = scan[unsafe_offset=j] + 1 if flags[unsafe_offset=j] != 0 else 0


def tree_scatter_kernel(nodes: IPtr, c: Int32, rank1: IPtr):
    var i = _tid()
    if i < Int(c):
        rank1[unsafe_offset=Int(nodes[unsafe_offset=i])] = Int32(i + 1)


def tree_leaf_kernel(parent: IPtr, rank1: IPtr, n: Int32, labels: IPtr):
    """Leaf t walks up to its first marked ancestor (rank1 != 0); its label
    is that mark minus one (-1 if it reaches an unmarked root)."""
    var t = _tid()
    if t >= Int(n):
        return
    var v = t
    while rank1[unsafe_offset=v] == 0:
        var p = Int(parent[unsafe_offset=v])
        if p == v:
            labels[unsafe_offset=t] = -1
            return
        v = p
    labels[unsafe_offset=t] = rank1[unsafe_offset=v] - 1


def count_ge_kernel(x: FPtr, n: Int32, thr: Float32, cnt: IPtr):
    var t = _tid()
    if t < Int(n) and x[unsafe_offset=t] >= thr:
        _ = Atomic.fetch_add(cnt, Int32(1))


# ---------------------------------------------------------------- the merge tree's kernels (lane w530-t9)
# cluster.hierarchy's cophenet, inconsistent, leaves_list and fcluster (hierarchy/linkage_fn.mojo): one thread per
# merge, leaf or pair, each calling its body in x_cluster/tree_bodies.mojo, the body the host column runs over its
# cores. No atomics: every unit writes its own words (or the same word as every other unit of its cluster).


def merge_fall_kernel(hgt: FPtr, m: Int32, fell: IPtr):
    """fell[0] = 1 when a merge is lower than the one before it (`merge_falls_cell`; every thread that writes, writes 1)."""
    var t = _tid()
    if t < Int(m) and merge_falls_cell(t, hgt):
        fell[unsafe_offset=0] = 1


def merge_rank_kernel(hgt: FPtr, m: Int32, order: IPtr):
    """Merge t into its place of the order by height (`merge_rank_cell`)."""
    var t = _tid()
    if t < Int(m):
        merge_rank_cell(t, hgt, Int(m), order)


def merge_label_kernel(ch: IPtr, hgt: FPtr, order: IPtr, n: Int32, m: Int32, work: IPtr, dch: IPtr, dhgt: FPtr):
    """ONE thread: the clusters numbered again in the sorted order (`merge_label`: serial by nature)."""
    if _tid() == 0:
        merge_label(ch, hgt, order, Int(n), Int(m), work, dch, dhgt)


def merge_row_kernel(ch: IPtr, hgt: FPtr, sizes: IPtr, turned: IPtr, turns: Int32, m: Int32, dst: FPtr):
    """Row t of linkage's Z (`merge_row_cell`)."""
    var t = _tid()
    if t < Int(m):
        merge_row_cell(t, ch, hgt, sizes, turned, turns != Int32(0), dst)


def tree_walk_kernel[KIND: Int](
    ch: IPtr, par: IPtr, hgt: FPtr, val: FPtr, vstride: Int32, voff: Int32, n: Int32, m: Int32, limit: Int32,
    dsti: IPtr, dstf: FPtr,
):
    """Merge t's walk below it (`tree_walk_cell[KIND]`): its leaf count, its subtree's largest value, or its
    inconsistency row."""
    var t = _tid()
    if t < Int(m):
        tree_walk_cell[KIND](t, ch, par, hgt, val, Int(vstride), Int(voff), Int(n), Int(limit), dsti, dstf)


def tree_order_kernel(ch: IPtr, par: IPtr, sizes: IPtr, n: Int32, pos: IPtr, start: IPtr, order: IPtr):
    """Leaf t's place left to right (`tree_order_cell`)."""
    var t = _tid()
    if t < Int(n):
        tree_order_cell(t, ch, par, sizes, Int(n), pos, start, order)


def tree_cophenet_kernel(
    ch: IPtr, sizes: IPtr, pos: IPtr, start: IPtr, order: IPtr, hgt: FPtr, n: Int32, dst: FPtr,
):
    """One block per merge (block t): its threads stride over the merge's left x right leaf pairs
    (`tree_cophenet_cell`)."""
    var t = Int(block_idx.x)
    var N = Int(n)
    var pairs = tree_node_size(Int(ch[unsafe_offset=2 * t]), N, sizes) * tree_node_size(Int(ch[unsafe_offset=2 * t + 1]), N, sizes)
    var k = Int(thread_idx.x)
    while k < pairs:
        tree_cophenet_cell(t, k, ch, sizes, pos, start, order, hgt, N, dst)
        k += Int(block_dim.x)


def tree_tour_kernel(ch: IPtr, par: IPtr, sizes: IPtr, n: Int32, m: Int32, ent: IPtr, ext: IPtr):
    """Merge t's enter and leave events in SciPy's walk (`tree_tour_cell`)."""
    var t = _tid()
    if t < Int(m):
        tree_tour_cell(t, ch, par, sizes, Int(n), ent, ext)


def tree_flat_key_kernel(
    ch: IPtr, par: IPtr, mc: FPtr, thr: Float32, n: Int32, ent: IPtr, ext: IPtr, keys: IPtr, flags: IPtr,
):
    """Leaf t's flat cluster key (`tree_flat_key_cell`)."""
    var t = _tid()
    if t < Int(n):
        tree_flat_key_cell(t, ch, par, mc, thr, Int(n), ent, ext, keys, flags)


def tree_flat_label_kernel(keys: IPtr, rank: IPtr, n: Int32, labels: IPtr):
    """Leaf t's flat cluster number (`tree_flat_label_cell`)."""
    var t = _tid()
    if t < Int(n):
        tree_flat_label_cell(t, keys, rank, labels)


# ---- leaders (lane w809): one thread per leaf or node


def tree_change_kernel(order: IPtr, numbers: IPtr, n: Int32, changes: IPtr):
    """Place t's change of number (`tree_change_cell`)."""
    var t = _tid()
    if t < Int(n):
        tree_change_cell(t, order, numbers, changes)


def tree_leader_key_kernel(
    ch: IPtr, par: IPtr, sizes: IPtr, start: IPtr, ext: IPtr, changed: IPtr, n: Int32, keys: IPtr, flags: IPtr,
):
    """Node t's place among the leaders (`tree_leader_key_cell`)."""
    var t = _tid()
    if t < 2 * Int(n) - 1:
        tree_leader_key_cell(t, Int(n), ch, par, sizes, start, ext, changed, keys, flags)


def tree_leader_kernel(
    start: IPtr, order: IPtr, numbers: IPtr, keys: IPtr, rank: IPtr, n: Int32, nodes: IPtr, clusters: IPtr,
):
    """Node t written when it leads (`tree_leader_cell`)."""
    var t = _tid()
    if t < 2 * Int(n) - 1:
        tree_leader_cell(t, Int(n), start, order, numbers, keys, rank, nodes, clusters)


# ---- cut_tree and optimal_leaf_ordering (lane w780): one thread per cell


def tree_cut_key_kernel(
    par: IPtr, rank: IPtr, low: IPtr, applied: IPtr, n: Int32, cells: Int64, keys: IPtr, flags: IPtr,
):
    """Cell t = (column, leaf) of the cuts (`tree_cut_key_cell`)."""
    var t = _tid()
    if t < Int(cells):
        var c = t // Int(n)
        tree_cut_key_cell(t - c * Int(n), Int(applied[unsafe_offset=c]), par, rank, low, Int(n), keys, flags, t)


def tree_cut_label_kernel(keys: IPtr, scan: IPtr, n: Int32, cells: Int64, labels: IPtr):
    """Cell t's number: the clusters of its column whose lowest leaf is below its own."""
    var t = _tid()
    if t < Int(cells):
        var base = t - t % Int(n)
        labels[unsafe_offset=t] = scan[unsafe_offset=base + Int(keys[unsafe_offset=t])] - scan[unsafe_offset=base]


def olo_depth_kernel(
    ch: IPtr, sizes: IPtr, par: IPtr, n: Int32, m: Int32, begin: Int32, depth: IPtr, count: IPtr, width: IPtr,
):
    """Merge begin + t's depth, and what it adds to its level's merges and cells."""
    var t = Int(begin) + _tid()
    if t < Int(m):
        olo_depth_cell(t, Int(n), Int(m), StepInt32s(ch), sizes, StepInt32s(par), StepInt32s(depth), StepInt32s(count),
                       StepInt32s(width))


def olo_place_kernel(
    ch: IPtr, sizes: IPtr, depth: IPtr, first: IPtr, taken: IPtr, n: Int32, m: Int32, listed: IPtr, low: IPtr, high: IPtr,
):
    """Merge t's place in the list of the merges by level."""
    var t = _tid()
    if t < Int(m):
        olo_place_cell(t, Int(n), StepInt32s(ch), sizes, StepInt32s(depth), StepInt32s(first), StepInt32s(taken),
                       StepInt32s(listed), StepInt32s(low), StepInt32s(high))


def olo_before_kernel(low: IPtr, high: IPtr, m: Int32, before: UPtr):
    """The cells before place t of the list."""
    var t = _tid()
    if t < Int(m):
        olo_before_cell(t, StepInt32s(low), StepInt32s(high), StepUInt64s(before))


def olo_reach_kernel(
    ch: IPtr, sizes: IPtr, start: IPtr, order: IPtr, d: FPtr, n: Int32, level: Int32, begin: Int64, end: Int64,
    listed: IPtr, before: UPtr, first: IPtr, count: IPtr, cost: FPtr, arg: IPtr,
):
    """Cell begin + t of the tree's, one of a level's, which end before `end`."""
    var c = Int(begin) + _tid()
    if c < Int(end):
        var ahead = StepUInt64s(before)
        var at = olo_find(c, Int(level), StepInt32s(first), StepInt32s(count), ahead)
        olo_reach_cell(Int(StepInt32s(listed).load(at)), c - Int(ahead.load(at)), ch, sizes, start, order, d, Int(n),
                       cost, arg)


def olo_cost_kernel(
    ch: IPtr, sizes: IPtr, start: IPtr, n: Int32, level: Int32, begin: Int64, end: Int64, listed: IPtr, before: UPtr,
    first: IPtr, count: IPtr, cost: FPtr, arg: IPtr,
):
    """Cell begin + t of the tree's, one of a level's, which end before `end`."""
    var c = Int(begin) + _tid()
    if c < Int(end):
        var ahead = StepUInt64s(before)
        var at = olo_find(c, Int(level), StepInt32s(first), StepInt32s(count), ahead)
        olo_cost_cell(Int(StepInt32s(listed).load(at)), c - Int(ahead.load(at)), ch, sizes, start, Int(n), cost, arg)


def olo_end_kernel(ch: IPtr, sizes: IPtr, cost: FPtr, n: Int32, best: FPtr, end: IPtr):
    """One thread a position; those left of the root's cut (`olo_end_cell`) have a best right end."""
    var p = _tid()
    var N = Int(n)
    if p < N:
        var left = olo_left(N, StepInt32s(ch), sizes)
        if p < left:
            olo_end_cell(p, left, N, cost, best, end)


def olo_trace_kernel(
    n: Int32, ch: IPtr, sizes: IPtr, start: IPtr, best: FPtr, end: IPtr, arg: IPtr, first: IPtr, last: IPtr, turned: IPtr,
):
    """One thread: the walk down the tree (`olo_trace`, serial by nature, n - 1 steps of a few words)."""
    if _tid() == 0:
        olo_trace(olo_left(Int(n), StepInt32s(ch), sizes), Int(n), ch, sizes, start, best, end, arg, first, last, turned)
