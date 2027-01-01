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
from std.memory import bitcast, unsafe_memcpy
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
    IF_LEAF_ROWS_MOST,
    if_bootstrap_draw,
    if_row_key,
    if_sample_base,
)
from std.builtin.sort import sort
from isolation_forest.impl.missing_word import (  # lane w1101b
    IF_MISSING_COLUMNS,
    IF_SIDE_LEFT,
    IF_SIDE_NONE,
    if_above,
    if_missing_is,
    if_side_word,
    if_word_column,
    if_word_side,
)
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
    var marked: List[Int32]
    """(lane w1101b) Per node, while a fit with missing values builds the tree: the CODED word
    (isolation_forest/impl/missing_word.mojo). `oracle_fit[True]` moves every tree's into `OracleForest.marked`
    and leaves this empty; empty in every other tree."""

    def __init__(out self):
        self.marked = List[Int32]()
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
    # MISSING VALUES (lane w1101b; isolation_forest/impl/missing_word.mojo, the device model's `missing` and
    # `node_marked`): `missing` when the fit's X held a NaN (or the forest was loaded from words that carry sides);
    # `marked` then holds every node's CODED word, the trees one after another, tree t's first at `marked_off[t]`
    # (`marked_off` has one more entry than there are trees: the compact form's offsets). Empty otherwise.
    var missing: Bool
    var marked: List[Int32]
    var marked_off: List[Int32]

    def __init__(out self, params: IF_params):
        self.missing = False
        self.marked = List[Int32]()
        self.marked_off = List[Int32]()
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


# ---- THE BUILD OF A FIT WHOSE X HOLDS A NaN (lane w1101b): `build_tree_iterative_missing` of
# impl/isolation_tree_builder.mojo written again over lists, as `_build_node` is the other walk's second
# transcription. The rule and the word: isolation_forest/impl/missing_word.mojo. The draws are the device's, in its
# order: the feature offset, the fraction, then (only when the node holds a missing row in the chosen column) one
# more draw whose top bit is the side.


def _set_marked(mut t: OracleTree, idx: Int, word: Int32):
    while len(t.marked) <= idx:
        t.marked.append(Int32(-1))
    t.marked[idx] = word


def _partition_missing(t: OracleTree, mut idx: List[Int], start: Int, end: Int, n_cols: Int, feature: Int,
                       threshold: Float32, missing_left: Bool) -> Int:
    """`_stable_partition` with a missing row sent to the node's one side."""
    var less = List[Int]()
    var more = List[Int]()
    for r in range(start, end):
        var v = t.local[idx[r] * n_cols + feature]
        var goes_left = v < threshold
        if if_missing_is(v):
            goes_left = missing_left
        if goes_left:
            less.append(idx[r])
        else:
            more.append(idx[r])
    for i in range(len(less)):
        idx[start + i] = less[i]
    for i in range(len(more)):
        idx[start + len(less) + i] = more[i]
    return start + len(less)


def _build_node_missing(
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
    """One node of `build_tree_iterative_missing`, recursive pre-order left first."""
    var n_node_samples = end - start
    if depth > observed_max_depth:
        observed_max_depth = depth
    if node_idx >= max_nodes_per_tree:
        return
    if depth >= max_depth or n_node_samples <= 1 or n_nodes + 2 > max_nodes_per_tree:
        var pl = ftz(Float32(depth) + oracle_c_n(n_node_samples))
        _set_node(t, node_idx, -1, pl, -1, -1, Int32(depth), Int32(n_node_samples))
        _set_marked(t, node_idx, Int32(-1))
        return

    var local_feature = -1
    var min_val = Float32(0.0)
    var max_val = Float32(0.0)
    var n_missing = 0
    var feature_start = Int(_bounded(st, UInt64(n_cols)))
    for attempt in range(n_cols):
        var candidate = (feature_start + attempt) % n_cols
        var cmin = Float32(0.0)
        var cmax = Float32(0.0)
        var known = 0
        for r in range(start, end):
            var v = t.local[idx[r] * n_cols + candidate]
            if if_missing_is(v):
                continue
            if known == 0:
                cmin = v
                cmax = v
            else:
                if v < cmin:
                    cmin = v
                if v > cmax:
                    cmax = v
            known += 1
        var lost = n_node_samples - known
        if known > 0 and (cmin < cmax or lost > 0):
            local_feature = candidate
            min_val = cmin
            max_val = cmax
            n_missing = lost
            break

    var threshold = Float32(0.0)
    var missing_left = False
    var leaf = local_feature < 0
    if not leaf:
        var frac = curand_uniform(st)
        threshold = ftz(identical_mul_add(frac, ftz(max_val - min_val), min_val))
        if n_missing > 0:
            missing_left = (curand(st) >> UInt32(31)) != UInt32(0)
        # one known value beside missing rows drawn to its side: the reference's rejected draw, a leaf
        leaf = missing_left and not (min_val < max_val)
    if leaf:
        var pl = ftz(Float32(depth) + oracle_c_n(n_node_samples))
        _set_node(t, node_idx, -1, pl, -1, -1, Int32(depth), Int32(n_node_samples))
        _set_marked(t, node_idx, Int32(-1))
        return

    var original_feature = Int32(local_feature)
    if len(t.features) > 0:
        original_feature = t.features[local_feature]
    # the threshold that parts the known rows, before the one partition (the device walk's rule)
    if not (min_val < max_val):
        threshold = if_above(max_val)
    elif not (min_val < threshold and threshold <= max_val):
        threshold = max_val
    var left_end = _partition_missing(t, idx, start, end, n_cols, local_feature, threshold, missing_left)

    var side_left = missing_left
    if n_missing == 0:
        side_left = (left_end - start) > (end - left_end)

    var left_child = n_nodes
    var right_child = n_nodes + 1
    n_nodes += 2
    _set_node(t, node_idx, original_feature, threshold, Int32(left_child), Int32(right_child), -1, -1)
    _set_marked(t, node_idx, if_side_word(original_feature, side_left))
    _build_node_missing(t, st, idx, start, left_end, left_child, depth + 1, n_cols, max_depth, max_nodes_per_tree, n_nodes, observed_max_depth)
    _build_node_missing(t, st, idx, left_end, end, right_child, depth + 1, n_cols, max_depth, max_nodes_per_tree, n_nodes, observed_max_depth)


def _oracle_tree[MISSING: Bool = False](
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
    drawn: Int,
) -> OracleTree:
    """One tree of `build_isolation_trees_global_kernel`, serial, from its
    own XORWOW stream and counter draws. `xp` is the row-major matrix
    (`data[row*n_cols+col]`); the XORWOW tables are only read. `drawn`
    (lane w1373): the address of this tree's int32 rows when they were drawn
    before the fit (`IF_params.drawn`), else 0."""
    var t = OracleTree()
    var st = curandStateXORWOW.zero()
    curand_init(params.seed, UInt64(tree_id), UInt64(0), st, seqp, offp)
    # rows and features: the device's counter draws (cpu-gpu-cleanup
    # t-forest), not the tree's XORWOW stream, which the node draws now
    # take from its start
    if drawn != 0:
        var given = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=drawn)
        for i in range(n_sampled_rows):  # small-loop(one tree's rows)
            t.rows.append(Int64(given[unsafe_offset=i]))
    else:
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
    comptime if MISSING:
        # (lane w1101b) the fit of an X with a NaN: the walk that skips, draws a side for and codes the missing rows
        _build_node_missing(t, st, idx, 0, n_sampled_rows, 0, 0, n_sampled_features, max_depth, max_nodes_per_tree, n_nodes, observed)
    else:
        _build_node(t, st, idx, 0, n_sampled_rows, 0, 0, n_sampled_features, max_depth, max_nodes_per_tree, n_nodes, observed)
    t.n_nodes = n_nodes
    t.max_depth = observed
    return t^


def oracle_fit[MISSING: Bool = False](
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
    same cell.

    `MISSING` (lane w1101b; the caller's, after its test of X found a NaN and no infinity): the trees are built by
    `_build_node_missing` and the forest comes back with `missing` set and its coded words in `marked`. The default
    form is the fit of an X without a NaN: the statements it had."""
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
    # the one grain rule: a sampled row walks one node a level, and without
    # bootstrap every row of X is given its key and the keys are selected
    # from, a tree's largest cost once X is much larger than its sample).
    var n_trees = params.n_estimators
    var trees = List[OracleTree](capacity=n_trees)
    for _ in range(n_trees):  # driver-loop: over the empty tree slots
        trees.append(OracleTree())
    var max_nodes_per_tree = f.max_nodes_per_tree
    var tree_work = n_sampled_rows * (16 * max(max_depth, 1) + n_sampled_features)
    if not params.bootstrap:
        tree_work += 16 * n_rows
    var tree_tasks = host_predict_task_count_work(n_trees, n_trees * tree_work)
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
            tp[unsafe_offset=tree_id] = _oracle_tree[MISSING](
                tree_start + tree_id, xp, n_rows, n_cols, params, n_sampled_rows,
                n_sampled_features, max_depth, max_nodes_per_tree, seqp, offp,
                params.drawn + 4 * tree_id * n_sampled_rows if params.drawn != 0 else 0,
            )
    if tree_tasks <= 1:
        _tree_task(0)
    else:
        host_parallelize(_tree_task, tree_tasks)
    # keep-alive: the tasks wrote through `tp` and read through `xp`
    _ = len(x_rowmajor)
    comptime if MISSING:
        # every tree's coded words, one after another, as the compact saved form lays the feature block out
        if n_cols > IF_MISSING_COLUMNS:
            raise Error(
                "ValueError: IsolationForest: an X with missing values (NaN) has at most "
                + String(IF_MISSING_COLUMNS) + " columns, got " + String(n_cols)
            )
        var total = 0
        f.marked_off = List[Int32](capacity=n_trees + 1)
        for t in range(n_trees):  # driver-loop: over trees, one offset word each
            f.marked_off.append(Int32(total))
            total += trees[t].n_nodes
        f.marked_off.append(Int32(total))
        f.marked = List[Int32](length=total, fill=Int32(-1))
        var mp = rebind[MutPointer[Int32, MutUntrackedOrigin]](f.marked.unsafe_ptr())
        var op = rebind[MutPointer[Int32, MutUntrackedOrigin]](f.marked_off.unsafe_ptr())

        def _move(t: Int) {imm tp, imm mp, imm op}:
            # one tree's own words to their place
            unsafe_memcpy(dest=mp.unsafe_offset(Int(op[unsafe_offset=t])), src=tp[unsafe_offset=t].marked.unsafe_ptr(),
                          count=min(tp[unsafe_offset=t].n_nodes, len(tp[unsafe_offset=t].marked)))
            tp[unsafe_offset=t].marked = List[Int32]()

        host_parallelize(_move, n_trees, total)
        f.missing = True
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


# ---- THE WALK OF ROWS THAT HOLD A NaN (lane w1101b; isolation_forest/impl/missing_word.mojo): the device's
# `compute_path_lengths_global_kernel[True]` on the host. A second function beside `oracle_path_lengths`, whose
# statements are the walk of rows without a NaN.


def _leaf_rows(depth: Int, value: Float32) -> Int:
    """The device's `if_leaf_rows`, with this file's own c(n): the smallest n with `ftz(depth + c(n)) >= value`,
    by the same bisection over the same bound."""
    var lo = 1
    var hi = IF_LEAF_ROWS_MOST
    while lo < hi:
        var mid = (lo + hi) // 2
        if ftz(Float32(depth) + oracle_c_n(mid)) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


struct OracleMissingWords(Movable):
    """The coded words of a forest for one walk: `words`, the trees one after another, tree t's first at
    `offsets[t]`."""
    var words: List[Int32]
    var offsets: List[Int32]

    def __init__(out self, var words: List[Int32], var offsets: List[Int32]):
        self.words = words^
        self.offsets = offsets^


def oracle_tree_words(
    feat: MutPointer[Int32, MutUntrackedOrigin],
    thr: MutPointer[Float32, MutUntrackedOrigin],
    left: MutPointer[Int32, MutUntrackedOrigin],
    right: MutPointer[Int32, MutUntrackedOrigin],
    n: Int,
    dst: MutPointer[Int32, MutUntrackedOrigin],
):
    """The coded words of ONE tree of `n` nodes (tree-local ids), written to `dst[0:n)`: one thread's body of the
    device's `if_missing_sides_kernel`, statement for statement. A tree whose words already carry sides is copied
    as it is; a tree of plain words gets, at every split node, the child with more training rows (`n_left >
    n_right`), a leaf's rows read back from its stored path length (`_leaf_rows`: an imported forest keeps no leaf
    counts, and the device keeps none at all, so both columns read them the same way). `dst` is the scratch of the
    three passes: each node's depth (a parent is numbered before its children), each node's rows (children first),
    then the words. Two callers: `oracle_missing_words` (one task per tree range) and the member's `estimators_`
    read of one tree (isolation_forest_member.mojo `_estimator_export`)."""
    var sided = False
    for i in range(n):
        var word = feat[unsafe_offset=i]
        if word >= 0:
            sided = if_word_side(word) != IF_SIDE_NONE
            break
    if sided:
        for i in range(n):
            dst[unsafe_offset=i] = feat[unsafe_offset=i]
        return
    dst[unsafe_offset=0] = Int32(0)
    for i in range(n):
        if feat[unsafe_offset=i] >= 0:
            var below = dst[unsafe_offset=i] + 1
            dst[unsafe_offset=Int(left[unsafe_offset=i])] = below
            dst[unsafe_offset=Int(right[unsafe_offset=i])] = below
    var k = n - 1
    while k >= 0:
        if feat[unsafe_offset=k] >= 0:
            dst[unsafe_offset=k] = (
                dst[unsafe_offset=Int(left[unsafe_offset=k])] + dst[unsafe_offset=Int(right[unsafe_offset=k])]
            )
        else:
            dst[unsafe_offset=k] = Int32(_leaf_rows(Int(dst[unsafe_offset=k]), thr[unsafe_offset=k]))
        k -= 1
    for i in range(n):
        var column = feat[unsafe_offset=i]
        if column >= 0:
            var rows_left = dst[unsafe_offset=Int(left[unsafe_offset=i])]
            var rows_right = dst[unsafe_offset=Int(right[unsafe_offset=i])]
            dst[unsafe_offset=i] = if_side_word(column, rows_left > rows_right)
        else:
            dst[unsafe_offset=i] = Int32(-1)


def oracle_missing_words(f: OracleForest) -> OracleMissingWords:
    """The coded words of a forest whose fit saw no NaN, for rows that hold one: the device's
    `if_missing_sides_kernel` over lists, one task per tree range, each tree by `oracle_tree_words`. Made per
    call, as on the device."""
    var n_trees = len(f.trees)
    var offsets = List[Int32](capacity=n_trees + 1)
    var total = 0
    for t in range(n_trees):  # driver-loop: over trees, one offset word each
        offsets.append(Int32(total))
        total += f.trees[t].n_nodes
    offsets.append(Int32(total))
    var words = List[Int32](length=total, fill=Int32(-1))
    var tp = rebind[MutPointer[OracleTree, MutUntrackedOrigin]](f.trees.unsafe_ptr())
    var wp = rebind[MutPointer[Int32, MutUntrackedOrigin]](words.unsafe_ptr())
    var op = rebind[MutPointer[Int32, MutUntrackedOrigin]](offsets.unsafe_ptr())
    # (a leaf's rows are a bisection of some thirty logarithms, `_leaf_rows`, and half of a tree's nodes are leaves)
    var tasks = host_predict_task_count_work(n_trees, 1024 * total)
    var chunk = host_predict_chunk(n_trees, tasks)

    def task(c: Int) {imm tp, imm wp, imm op, imm chunk, imm n_trees}:
        for t in range(c * chunk, min(c * chunk + chunk, n_trees)):
            oracle_tree_words(
                rebind[MutPointer[Int32, MutUntrackedOrigin]](tp[unsafe_offset=t].feat.unsafe_ptr()),
                rebind[MutPointer[Float32, MutUntrackedOrigin]](tp[unsafe_offset=t].thr.unsafe_ptr()),
                rebind[MutPointer[Int32, MutUntrackedOrigin]](tp[unsafe_offset=t].left.unsafe_ptr()),
                rebind[MutPointer[Int32, MutUntrackedOrigin]](tp[unsafe_offset=t].right.unsafe_ptr()),
                tp[unsafe_offset=t].n_nodes,
                wp.unsafe_offset(Int(op[unsafe_offset=t])),
            )

    if tasks <= 1:
        task(0)
    else:
        host_parallelize(task, tasks)
    return OracleMissingWords(words^, offsets^)


def oracle_path_lengths_missing(
    f: OracleForest, x_rowmajor: List[Float32], n_rows: Int, n_cols: Int,
    marked: List[Int32], marked_off: List[Int32],
) -> List[Float32]:
    """`oracle_path_lengths` for rows that hold a NaN: each split node is read from the coded words (`marked`, tree
    t's first at `marked_off[t]`; the forest's own or `oracle_missing_words`'), a NaN goes to the side its node's
    word names and every other value by the same compare. Ascending tree order and the same `ftz` seams."""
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
    var mp = rebind[MutPointer[Int32, MutUntrackedOrigin]](marked.unsafe_ptr())
    var fp = rebind[MutPointer[Int32, MutUntrackedOrigin]](marked_off.unsafe_ptr())
    var op = rebind[MutPointer[Float32, MutUntrackedOrigin]](out.unsafe_ptr())
    def task(c: Int) {imm tp, imm xp, imm mp, imm fp, imm op, imm chunk, imm n_rows,
                      imm n_cols, imm n_trees}:
        var begin = c * chunk
        var end = min(begin + chunk, n_rows)
        for i in range(begin, end):
            var total = Float32(0.0)
            for t in range(n_trees):
                var first = Int(fp[unsafe_offset=t])
                var node = 0
                while True:
                    var word = mp[unsafe_offset=first + node]
                    if word < 0:
                        break
                    var v = xp[unsafe_offset=i * n_cols + Int(if_word_column(word))]
                    var goes_left = v < tp[unsafe_offset=t].thr[node]
                    if if_missing_is(v):
                        goes_left = if_word_side(word) == IF_SIDE_LEFT
                    if goes_left:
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
