# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host oracle: a SECOND, independent transcription of cuML's
isolation tree builder and scorer, serial Float32 through the same
`identical_*` helpers and the same XORWOW implementation, plus a Float64 score
reference. NO REFERENCE FILE (cuML has no host arm; its CPU story is refusing).

Why a second transcription rather than calling the device function on
the host: the device builder's pointer arithmetic (tree offsets, the
four node arrays, the flat stack) is exactly what a mis-implementation hides in,
and a gate that runs the same function twice cannot see it. This file
is written from `isolation_tree_builder.cuh` again, recursively, over
`List`s, with the ONE thing that must be shared shared: the RNG
(`impl/rng/xorwow.mojo`) and its consumption order (per node
`sample_bounded(n_cols)` + `curand_uniform` in pre-order, left child first
-- which is what their explicit stack, pushing right then left, walks).

The partition is the device's STABLE partition (cpu-gpu-cleanup t-forest:
the block-parallel builder replaced their in-place swap order, `:200-208`)
and the subsample is the device's counter draw (`if_bootstrap_draw`, the
smallest `if_row_key`s), so the node draws take the tree's XORWOW stream
from its start. The only order-dependent thing in the whole build -- which
of two zeros a node's strict `<` fold calls its min (ADDENDUM 11) --
depends on the order rows reach the next level, which is why this restates
the stable order exactly rather than any other.

The Float64 reference (`oracle_scores_f64`) walks the SAME trees (the
structure is integer + one float per node and is the certified object)
and recomputes c(n) and 2^(-E[h]/c) in double, so a float32 score that
drifts from its own double is caught before a device is asked anything.
"""

from std.math import log, exp2
from std.memory import bitcast
from core.host_parallel import host_parallelize

from isolation_forest.impl.rng.xorwow import (
    XorwowTables,
    curand,
    curand_init,
    curand_uniform,
    curandStateXORWOW,
)
from isolation_forest.impl.isolation_forest import (
    IF_params,
    ceil_log2_int,
    compute_c_normalization,
    compute_global_max_nodes_per_tree,
)
from isolation_forest.impl.isolation_tree_builder import (
    EULER_MASCHERONI_F32,
    if_bootstrap_draw,
    if_row_key,
    if_sample_base,
)
from std.builtin.sort import sort
from checks.numerics import ftz, identical_log, identical_mul_add, identical_pow
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work


struct OracleTree(Movable):
    var rows: List[Int64]
    """The subsample's source rows (their `tree_sample_indices`)."""
    var features: List[Int32]
    """Sampled feature ids when `max_features < n_cols`, else empty."""
    var local: List[Float32]
    """The gathered subsample, row-major `max_samples x max_features`."""
    var feat: List[Int32]
    var thr: List[Float32]
    var left: List[Int32]
    var right: List[Int32]
    var n_nodes: Int
    var max_depth: Int
    var leaf_depth: List[Int32]
    """Per node: the depth of a leaf (for the Float64 reference), -1 for
    an internal node."""
    var leaf_count: List[Int32]
    """Per node: `n_node_samples` at a leaf, -1 for an internal node."""

    def __init__(out self):
        self.rows = List[Int64]()
        self.features = List[Int32]()
        self.local = List[Float32]()
        self.feat = List[Int32]()
        self.thr = List[Float32]()
        self.left = List[Int32]()
        self.right = List[Int32]()
        self.n_nodes = 0
        self.max_depth = 0
        self.leaf_depth = List[Int32]()
        self.leaf_count = List[Int32]()


struct OracleForest(Movable):
    var params: IF_params
    var n_features: Int
    var n_features_per_tree: Int
    var n_samples_per_tree: Int
    var max_depth: Int
    var max_nodes_per_tree: Int
    var c_normalization: Float64
    var trees: List[OracleTree]

    def __init__(out self, params: IF_params):
        self.params = params.copy()
        self.n_features = 0
        self.n_features_per_tree = 0
        self.n_samples_per_tree = 0
        self.max_depth = 0
        self.max_nodes_per_tree = 0
        self.c_normalization = 0.0
        self.trees = List[OracleTree]()


def oracle_c_n(n_samples: Int) -> Float32:
    """`compute_c_n<float>` again, written out."""
    if n_samples <= 1:
        return Float32(0.0)
    if n_samples == 2:
        return Float32(1.0)
    var n = Float32(n_samples)
    var h = ftz(identical_log(n - Float32(1.0)) + EULER_MASCHERONI_F32)
    var tail = ftz(Float32(2.0) * (n - Float32(1.0)) / n)
    # w95-census-c (2026-12-14): the product's own spelling (impl/isolation_tree_builder.mojo compute_c_n: one
    # explicit fused op), not a bare 2 h - tail the build fused on its own (census site oracle_c_n)
    return ftz(identical_mul_add(Float32(2.0), h, -tail))


def _u64(mut st: curandStateXORWOW) -> UInt64:
    var hi = UInt64(curand(st))
    var lo = UInt64(curand(st))
    return (hi << 32) | lo


def _bounded(mut st: curandStateXORWOW, bound: UInt64) -> UInt64:
    if bound <= 1:
        return 0
    var m: UInt64 = 0xFFFFFFFFFFFFFFFF
    var limit = m - (m % bound)
    var v = _u64(st)
    while v >= limit:
        v = _u64(st)
    return v % bound


def _set_node(mut t: OracleTree, idx: Int, f: Int32, thr: Float32, l: Int32, r: Int32, ld: Int32, lc: Int32):
    while len(t.feat) <= idx:
        t.feat.append(Int32(-2))
        t.thr.append(Float32(0.0))
        t.left.append(Int32(-2))
        t.right.append(Int32(-2))
        t.leaf_depth.append(Int32(-1))
        t.leaf_count.append(Int32(-1))
    t.feat[idx] = f
    t.thr[idx] = thr
    t.left[idx] = l
    t.right[idx] = r
    t.leaf_depth[idx] = ld
    t.leaf_count[idx] = lc


def _build_node(
    mut t: OracleTree,
    mut st: curandStateXORWOW,
    mut idx: List[Int],
    start: Int,
    end: Int,
    node_idx: Int,
    depth: Int,
    n_cols: Int,
    max_depth: Int,
    max_nodes_per_tree: Int,
    mut n_nodes: Int,
    mut observed_max_depth: Int,
):
    """One node of `build_tree_iterative_global` (`:144-239`), recursive
    pre-order left first. `idx` is the tree's work_indices."""
    var n_node_samples = end - start
    if depth > observed_max_depth:
        observed_max_depth = depth
    if node_idx >= max_nodes_per_tree:
        return
    if depth >= max_depth or n_node_samples <= 1 or n_nodes + 2 > max_nodes_per_tree:
        var pl = ftz(Float32(depth) + oracle_c_n(n_node_samples))
        _set_node(t, node_idx, -1, pl, -1, -1, Int32(depth), Int32(n_node_samples))
        return

    var local_feature = -1
    var min_val = Float32(0.0)
    var max_val = Float32(0.0)
    var feature_start = Int(_bounded(st, UInt64(n_cols)))
    for attempt in range(n_cols):
        var candidate = (feature_start + attempt) % n_cols
        var cmin = t.local[idx[start] * n_cols + candidate]
        var cmax = cmin
        for r in range(start + 1, end):
            var v = t.local[idx[r] * n_cols + candidate]
            if v < cmin:
                cmin = v
            if v > cmax:
                cmax = v
        if cmin < cmax:
            local_feature = candidate
            min_val = cmin
            max_val = cmax
            break

    if local_feature < 0:
        var pl = ftz(Float32(depth) + oracle_c_n(n_node_samples))
        _set_node(t, node_idx, -1, pl, -1, -1, Int32(depth), Int32(n_node_samples))
        return

    var original_feature = Int32(local_feature)
    if len(t.features) > 0:
        original_feature = t.features[local_feature]
    var frac = curand_uniform(st)
    var threshold = ftz(identical_mul_add(frac, ftz(max_val - min_val), min_val))

    var left_end = _stable_partition(t, idx, start, end, n_cols, local_feature, threshold)
    if left_end == start or left_end == end:
        threshold = max_val
        left_end = _stable_partition(t, idx, start, end, n_cols, local_feature, threshold)

    var left_child = n_nodes
    var right_child = n_nodes + 1
    n_nodes += 2
    _set_node(t, node_idx, original_feature, threshold, Int32(left_child), Int32(right_child), -1, -1)
    # Their stack pushes right then left and pops left first: pre-order,
    # left subtree completely before the right one.
    _build_node(t, st, idx, start, left_end, left_child, depth + 1, n_cols, max_depth, max_nodes_per_tree, n_nodes, observed_max_depth)
    _build_node(t, st, idx, left_end, end, right_child, depth + 1, n_cols, max_depth, max_nodes_per_tree, n_nodes, observed_max_depth)


def _smallest_keys(base: UInt64, n: Int, k: Int) -> List[Int]:
    """The `k` of `[0, n)` with the smallest `(if_row_key(base, r), r)`, in
    increasing `r`: the device's `_block_select_smallest`, restated as a
    sort. All of `[0, n)` when `k >= n`. At most 2 k keys are held, never n:
    a loaded model's `n` is a number in its file (`fit_rows`), which no
    other byte of the file backs."""
    var out = List[Int]()
    if k >= n:
        for r in range(n):
            out.append(r)
        return out^
    if k < 1:
        return out^
    var keys = List[UInt64](capacity=2 * k)
    var largest = UInt64(0xFFFFFFFFFFFFFFFF)  # of the k smallest so far: a key above it is none of them
    for r in range(n):
        var key = (UInt64(if_row_key(base, r)) << 32) | UInt64(r)
        if key > largest:
            continue
        keys.append(key)
        if len(keys) == 2 * k:
            sort(keys)
            keys.resize(k, UInt64(0))
            largest = keys[k - 1]
    sort(keys)
    var rows = List[Int](capacity=k)
    for i in range(k):
        rows.append(Int(keys[i] & UInt64(0xFFFFFFFF)))
    sort(rows)
    return rows^


def _stable_partition(t: OracleTree, mut idx: List[Int], start: Int, end: Int, n_cols: Int, feature: Int, threshold: Float32) -> Int:
    """The device's stable partition: rows with `value < threshold` first,
    then the rest, each side in its previous order. Returns the split."""
    var less = List[Int]()
    var more = List[Int]()
    for r in range(start, end):
        if t.local[idx[r] * n_cols + feature] < threshold:
            less.append(idx[r])
        else:
            more.append(idx[r])
    for i in range(len(less)):
        idx[start + i] = less[i]
    for i in range(len(more)):
        idx[start + len(less) + i] = more[i]
    return start + len(less)


def _oracle_tree(
    tree_id: Int,
    xp: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
    params: IF_params,
    n_sampled_rows: Int,
    n_sampled_features: Int,
    max_depth: Int,
    max_nodes_per_tree: Int,
    seqp: MutPointer[UInt32, MutAnyOrigin],
    offp: MutPointer[UInt32, MutAnyOrigin],
) -> OracleTree:
    """One tree of `build_isolation_trees_global_kernel`, serial, from its
    own XORWOW stream and counter draws. `xp` is the row-major matrix
    (`data[row*n_cols+col]`); the XORWOW tables are only read."""
    var t = OracleTree()
    var st = curandStateXORWOW.zero()
    curand_init(params.seed, UInt64(tree_id), UInt64(0), st, seqp, offp)
    # rows and features: the device's counter draws (cpu-gpu-cleanup
    # t-forest), not the tree's XORWOW stream, which the node draws now
    # take from its start
    for r in if_tree_sample(params.seed, tree_id, n_rows, n_sampled_rows, params.bootstrap):
        t.rows.append(r)
    if n_sampled_features < n_cols:
        for c in if_tree_features(params.seed, tree_id, n_cols, n_sampled_features):
            t.features.append(c)
    # gather
    for s in range(n_sampled_rows):
        var src_row = Int(t.rows[s])
        for c in range(n_sampled_features):
            var src_col = c
            if len(t.features) > 0:
                src_col = Int(t.features[c])
            t.local.append(xp[unsafe_offset=src_row * n_cols + src_col])
    # build
    var idx = List[Int]()
    for i in range(n_sampled_rows):
        idx.append(i)
    var n_nodes = 1
    var observed = 0
    _build_node(t, st, idx, 0, n_sampled_rows, 0, 0, n_sampled_features, max_depth, max_nodes_per_tree, n_nodes, observed)
    t.n_nodes = n_nodes
    t.max_depth = observed
    return t^


def oracle_fit(
    x_rowmajor: List[Float32],
    n_rows: Int,
    n_cols: Int,
    params: IF_params,
    tables: XorwowTables,
    tree_start: Int = 0,
) raises -> OracleForest:
    """`IsolationForest::fit` + `build_isolation_trees_global_kernel`, on
    the host, the trees split across host tasks and kept in `tree_id`
    order (`tree_start`: the first tree's index, the builder's `global_tree_start`; a warm start's kept tree
    count, lane w707a). `x_rowmajor` is the
    natural host layout; the gather indexes it as `data[row*n_cols+col]`
    where the device reads column-major `data[row + col*n_rows]` -- the
    same cell."""
    var f = OracleForest(params)
    if n_rows <= 0 or n_cols <= 0 or params.n_estimators <= 0:
        raise Error("oracle_fit: bad shape or n_estimators")
    var n_sampled_rows = params.max_samples if params.max_samples < n_rows else n_rows
    var max_depth = params.max_depth
    if max_depth <= 0:
        max_depth = ceil_log2_int(n_sampled_rows)
        if max_depth < 1:
            max_depth = 1
    var n_sampled_features = params.max_features
    if n_sampled_features <= 0 or n_sampled_features > n_cols:
        n_sampled_features = n_cols
    f.n_features = n_cols
    f.n_features_per_tree = n_sampled_features
    f.n_samples_per_tree = n_sampled_rows
    f.max_depth = max_depth
    f.max_nodes_per_tree = compute_global_max_nodes_per_tree(max_depth, n_sampled_rows)
    f.c_normalization = compute_c_normalization(n_sampled_rows)
    var seqp = tables.sequence.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var offp = tables.offset.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    # THE TREES, ONE TASK PER CONTIGUOUS TREE RANGE (lane alm-left,
    # 2026-11-24). Trees are independent units: each is `_oracle_tree`, which
    # owns its XORWOW stream (`curand_init(seed, tree_id, 0)`), its counter
    # draws and its own lists, and reads only the borrowed matrix and the two
    # read-only XORWOW tables. Every task writes only its own tree slots, the
    # tasks run in the caller's floating-point environment
    # (`host_parallelize`, DEVIATION 5900), and the forest keeps tree_id
    # order. Fitting folds nothing across trees (the one cross-tree fold, the
    # path-length sum, stays in ascending tree order in
    # `oracle_path_lengths`), so the trees are the bytes of the serial walk
    # at every task count: no bits change. Worker count:
    # `host_predict_task_count_work` (the cores under the cgroup quota, and
    # the one grain rule: a sampled row walks one node a level).
    var n_trees = params.n_estimators
    var trees = List[OracleTree](capacity=n_trees)
    for _ in range(n_trees):  # driver-loop: over the empty tree slots
        trees.append(OracleTree())
    var max_nodes_per_tree = f.max_nodes_per_tree
    var tree_tasks = host_predict_task_count_work(n_trees, 16 * n_trees * n_sampled_rows * max(max_depth, 1))
    var tree_chunk = host_predict_chunk(n_trees, tree_tasks)
    var xp = rebind[MutPointer[Float32, MutUntrackedOrigin]](
        x_rowmajor.unsafe_ptr()
    )
    var tp = rebind[MutPointer[OracleTree, MutUntrackedOrigin]](
        trees.unsafe_ptr()
    )
    def _tree_task(task: Int) {imm tp, imm xp, imm params, imm seqp, imm offp,
                               imm n_rows, imm n_cols, imm n_sampled_rows,
                               imm n_sampled_features, imm max_depth,
                               imm max_nodes_per_tree, imm tree_chunk,
                               imm n_trees, imm tree_start}:
        var lo = task * tree_chunk
        var hi = min(lo + tree_chunk, n_trees)
        for tree_id in range(lo, hi):
            tp[unsafe_offset=tree_id] = _oracle_tree(
                tree_start + tree_id, xp, n_rows, n_cols, params, n_sampled_rows,
                n_sampled_features, max_depth, max_nodes_per_tree, seqp, offp,
            )
    if tree_tasks <= 1:
        _tree_task(0)
    else:
        host_parallelize(_tree_task, tree_tasks)
    # keep-alive: the tasks wrote through `tp` and read through `xp`
    _ = len(x_rowmajor)
    f.trees = trees^
    return f^


def _traverse(t: OracleTree, x: List[Float32], row: Int, n_cols: Int) -> Int:
    """Returns the leaf's node index."""
    var node = 0
    while True:
        var fe = Int(t.feat[node])
        if fe < 0:
            return node
        var v = x[row * n_cols + fe]
        if v < t.thr[node]:
            node = Int(t.left[node])
        else:
            node = Int(t.right[node])
    return node


def oracle_path_lengths(
    f: OracleForest, x_rowmajor: List[Float32], n_rows: Int, n_cols: Int
) -> List[Float32]:
    """`compute_path_lengths_global_kernel`: ascending tree order, `ftz`
    at the stored seams, `/ n_trees`."""
    var out = List[Float32](length=n_rows, fill=Float32(0.0))
    var n_trees = len(f.trees)
    var tasks = host_predict_task_count_work(n_rows, 64 * n_rows * n_trees)
    var chunk = host_predict_chunk(n_rows, tasks)
    var tp = rebind[MutPointer[OracleTree, MutUntrackedOrigin]](
        f.trees.unsafe_ptr()
    )
    var xp = rebind[MutPointer[Float32, MutUntrackedOrigin]](
        x_rowmajor.unsafe_ptr()
    )
    var op = rebind[MutPointer[Float32, MutUntrackedOrigin]](out.unsafe_ptr())
    def task(c: Int) {imm tp, imm xp, imm op, imm chunk, imm n_rows,
                      imm n_cols, imm n_trees}:
        var begin = c * chunk
        var end = min(begin + chunk, n_rows)
        for i in range(begin, end):
            var total = Float32(0.0)
            for t in range(n_trees):
                var node = 0
                while True:
                    var fe = Int(tp[unsafe_offset=t].feat[node])
                    if fe < 0:
                        break
                    var v = xp[unsafe_offset=i * n_cols + fe]
                    if v < tp[unsafe_offset=t].thr[node]:
                        node = Int(tp[unsafe_offset=t].left[node])
                    else:
                        node = Int(tp[unsafe_offset=t].right[node])
                total = ftz(total + tp[unsafe_offset=t].thr[node])
            var pl = Float32(0.0)
            if n_trees > 0:
                pl = ftz(total / Float32(n_trees))
            op[unsafe_offset=i] = pl
    if tasks == 1:
        task(0)
    else:
        host_parallelize(task, tasks)
    return out^


def oracle_scores(f: OracleForest, path_lengths: List[Float32]) -> List[Float32]:
    """`compute_anomaly_scores`: `c_n = float(c_normalization)`; `<= 0` ->
    0.5; else `identical_pow(2, -pl / c_n)` (DEVIATION 681)."""
    var out = List[Float32]()
    var c_n = Float32(f.c_normalization)
    for i in range(len(path_lengths)):
        if c_n <= Float32(0.0):
            out.append(Float32(0.5))
        else:
            var y = ftz(-path_lengths[i] / c_n)
            out.append(ftz(identical_pow(Float32(2.0), y)))
    return out^


def oracle_scores_f64(
    f: OracleForest, x_rowmajor: List[Float32], n_rows: Int, n_cols: Int
) -> List[Float64]:
    """The Float64 reference over the same trees: leaf path length =
    depth + c(n_leaf) in double (libm log), mean over trees, 2^(-mean /
    c(n)) with `c(n)` the model's double."""
    var out = List[Float64]()
    var n_trees = len(f.trees)
    var gamma = 0.5772156649015329
    for i in range(n_rows):
        var total = 0.0
        for t in range(n_trees):
            var leaf = _traverse(f.trees[t], x_rowmajor, i, n_cols)
            var d = Float64(Int(f.trees[t].leaf_depth[leaf]))
            var m = Int(f.trees[t].leaf_count[leaf])
            var c = 0.0
            if m == 2:
                c = 1.0
            elif m > 2:
                var mm = Float64(m)
                c = 2.0 * (log(mm - 1.0) + gamma) - 2.0 * (mm - 1.0) / mm
            total += d + c
        var mean = total / Float64(n_trees)
        if f.c_normalization <= 0.0:
            out.append(0.5)
        else:
            out.append(exp2(-mean / f.c_normalization))
    return out^


# ---- THE TREE'S DRAWS AS PUBLIC BODIES (lane w520-s4a): the rows and the features tree `tree` of a fit drew, the one
# body the CPU column's fit (`_build_tree` above) and IsolationForest's estimators_samples_ / estimators_features_
# (isolation_forest/isolation_forest_member.mojo, regenerated at the read from the stored seed: nothing kept per fit)
# call; the device's `_block_select_smallest` picks the same rows (its counter keys, `if_row_key`).


def if_tree_sample(seed: UInt64, tree: Int, n_rows: Int, n_sampled_rows: Int, bootstrap: Bool) -> List[Int64]:
    """The rows tree `tree` fits: with bootstrap the counter draws in draw order (repeats kept), else the k rows of the
    smallest keys in increasing row order."""
    var out = List[Int64](capacity=n_sampled_rows)
    var base = if_sample_base(seed, UInt64(tree), 0)
    if bootstrap:
        for i in range(n_sampled_rows):
            out.append(Int64(if_bootstrap_draw(base, i, UInt64(n_rows))))
    else:
        var picked = _smallest_keys(base, n_rows, n_sampled_rows)
        for i in range(len(picked)):
            out.append(Int64(picked[i]))
    return out^


def if_tree_features(seed: UInt64, tree: Int, n_cols: Int, n_sampled_features: Int) -> List[Int32]:
    """The features tree `tree` reads, in increasing order (all of them when n_sampled_features >= n_cols)."""
    var out = List[Int32](capacity=min(n_sampled_features, n_cols))
    if n_sampled_features >= n_cols:
        for c in range(n_cols):
            out.append(Int32(c))
        return out^
    var picked = _smallest_keys(if_sample_base(seed, UInt64(tree), 1), n_cols, n_sampled_features)
    for i in range(len(picked)):
        out.append(Int32(picked[i]))
    return out^
