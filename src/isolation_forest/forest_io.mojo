# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fitted forest out of and back into a resident entry (lane
fix-iforest-save-device-forest, 2026-11-13).

Why: since restore-iforest-kde a fit on a resident binary borrows a float32
C-order X (no 1.8 GB copy), so the estimator's `_x` is the caller's buffer.
`save()` and pickle wrote `_x`, and a loaded or unpickled model refit its
forest from it, so a caller who edited X in place after fit got a saved
model of the EDITED data. They now write the forest the scores already use
(this module's export, from the device) and a loaded model scores that
forest (this module's import), with no training matrix at all.

The host form is compact: `offsets` (n_trees + 1 int32, offsets[t] is tree
t's first node), then `feature` (int32, < 0 marks a leaf), `threshold`
(float32; a leaf's stored path length), `left` and `right` (int32, tree-local
node ids), `offsets[n_trees]` nodes each. It is exactly the four node arrays
`compute_path_lengths_global_kernel` walks, with each tree's USED nodes
(`tree_n_nodes_host`) and none of the unused capacity, so the import scores
with the same kernels in the same tree order: the same bits. The host oracle
forest (`isolation_forest/checks/if_oracle.mojo`, the CPU column) has the
same four arrays per tree (`isolation_forest/forest_io_host.mojo`), so a file
saved on one column loads on every other.

Typed Mojo only, no Python import (RUN)."""

from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_parallel import host_parallelize
from isolation_forest.impl.isolation_forest import (
    IF_params,
    IsolationForestModel,
    compute_c_normalization,
    _missing_sides_device,
)
from core.neural_context import process_ctx
from core.driver_device_ctx import driver_kept_ctx
from isolation_forest.impl.isolation_tree_builder import if_unmark_kernel  # lane w1101b
from isolation_forest.impl.missing_word import IF_SIDE_LEFT, IF_SIDE_NONE, IF_SIDE_RIGHT, if_word_column, if_word_side
from isolation_forest.estimator import IsolationForestEstimator, IFResidentEntry, IFResidentKey, _DEVCTX_SLOT

#: `IFResidentKey.max_samples_mode` of an imported forest: no fitted key
#: carries it (fitted modes are 0, 1 and 2), so a token minted for an
#: imported forest never matches a fitted forest's key or the reverse.
comptime IF_IMPORTED_KEY_MODE = -7


@fieldwise_init
struct IFForestWords(Copyable, Movable):
    """The five host arrays of a compact forest, by address, with their
    lengths: `offsets` holds `n_trees + 1` int32, the four node arrays
    `total` words each."""

    var offsets_addr: Int
    var feature_addr: Int
    var threshold_addr: Int
    var left_addr: Int
    var right_addr: Int
    var n_trees: Int
    var total: Int


def if_imported_key(words: IFForestWords, n_features: Int, max_samples_: Int, offset_: Float64) -> IFResidentKey:
    """The resident-store key of an imported forest: its node storage
    address and size, the width, the resolved subsample size and the
    offset, under `IF_IMPORTED_KEY_MODE`."""
    return IFResidentKey(
        words.feature_addr, words.total, n_features, words.n_trees, IF_IMPORTED_KEY_MODE,
        max_samples_, offset_, -1, 0, 0, 0.0, False, 0, True, 0.0,
    )


def if_forest_sizes(model: IsolationForestModel) -> Tuple[Int, Int]:
    """(trees, used nodes over all trees) of a fitted model."""
    var total = 0
    for t in range(len(model.tree_n_nodes_host)):  # driver-loop: over trees, one word each
        total += Int(model.tree_n_nodes_host[t])
    return (len(model.tree_n_nodes_host), total)


def _export_part(
    ctx: DeviceContext,
    feature: DeviceBuffer[DType.int32],
    threshold: DeviceBuffer[DType.float32],
    left: DeviceBuffer[DType.int32],
    right: DeviceBuffer[DType.int32],
    tree_offsets: DeviceBuffer[DType.int32],
    first: Int,
    count: Int,
    prefix: List[Int],
    words: IFForestWords,
) raises:
    """Trees `first .. first + count` of one owner (the model, or one tree
    shard on its own device): the tree offsets and the four node arrays come
    down in ONE download (five copies enqueued into pinned host buffers, one
    synchronize), then each tree's used nodes are copied from those buffers
    to their compact place, one task per tree across the host cores.

    Lane fix-iforest-double-fit (2026-11-13): before it each array came down
    through `read_i32` / `read_f32`, a synchronize per array (five per owner)
    plus a zero-filled List and a full copy of the pinned buffer into it per
    array, before the compact copy. Same words, same compact layout: no bit
    moves. The used-node counts (`prefix`) are the fit's host words
    (`tree_n_nodes_host`), data dependent, so the caller still sizes the
    destination from `if_forest_sizes` first (no device read for that)."""
    # No B arm (waiver, lane fix-wave2-leftovers answering hot-path audit FIX forest_io.mojo:106, 2026-11-14):
    # waste removal only, same kernels, same words, no route change, so per the wave rule "no define unless a
    # route changes" the old per-array (five synchronizes) allocations are not kept behind a switch; their code
    # is recoverable at 10acbae8b5 (main before wave 2).
    if count <= 0:
        return
    var h_off = ctx.enqueue_create_host_buffer[DType.int32](len(tree_offsets))
    var h_feat = ctx.enqueue_create_host_buffer[DType.int32](len(feature))
    var h_thr = ctx.enqueue_create_host_buffer[DType.float32](len(threshold))
    var h_left = ctx.enqueue_create_host_buffer[DType.int32](len(left))
    var h_right = ctx.enqueue_create_host_buffer[DType.int32](len(right))
    ctx.enqueue_copy(dst_ptr=h_off.unsafe_ptr(), src_buf=tree_offsets)
    ctx.enqueue_copy(dst_ptr=h_feat.unsafe_ptr(), src_buf=feature)
    ctx.enqueue_copy(dst_ptr=h_thr.unsafe_ptr(), src_buf=threshold)
    ctx.enqueue_copy(dst_ptr=h_left.unsafe_ptr(), src_buf=left)
    ctx.enqueue_copy(dst_ptr=h_right.unsafe_ptr(), src_buf=right)
    ctx.synchronize()
    if len(tree_offsets) < count:
        raise Error("IsolationForest export: " + String(count) + " trees but " + String(len(tree_offsets))
                    + " tree offsets")
    var capacity = len(feature)
    var op = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(h_off.unsafe_ptr()))
    for t in range(count):  # driver-loop: over trees, bounds of each tree's stored nodes
        var n = prefix[first + t + 1] - prefix[first + t]
        var src = Int(op[unsafe_offset=t])
        if src < 0 or src + n > capacity or src + n > len(threshold) or src + n > len(left) or src + n > len(right):
            raise Error("IsolationForest export: tree " + String(first + t) + " lies outside its node storage")
    var pp = rebind[MutPointer[Int, MutUntrackedOrigin]](prefix.unsafe_ptr())
    var fs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(h_feat.unsafe_ptr()))
    var ts = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(h_thr.unsafe_ptr()))
    var ls = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(h_left.unsafe_ptr()))
    var rs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(h_right.unsafe_ptr()))
    var fd = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.feature_addr)
    var td = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=words.threshold_addr)
    var ld = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.left_addr)
    var rd = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.right_addr)

    def task(t: Int) {imm op, imm pp, imm fs, imm ts, imm ls, imm rs, imm fd, imm td, imm ld, imm rd, imm first}:
        var dst = pp[unsafe_offset=first + t]
        var n = pp[unsafe_offset=first + t + 1] - dst
        var src = Int(op[unsafe_offset=t])
        unsafe_memcpy(dest=fd.unsafe_offset(dst), src=fs.unsafe_offset(src), count=n)
        unsafe_memcpy(dest=td.unsafe_offset(dst), src=ts.unsafe_offset(src), count=n)
        unsafe_memcpy(dest=ld.unsafe_offset(dst), src=ls.unsafe_offset(src), count=n)
        unsafe_memcpy(dest=rd.unsafe_offset(dst), src=rs.unsafe_offset(src), count=n)

    if count == 1:
        task(0)
    else:
        host_parallelize(task, count, 4 * (prefix[first + count] - prefix[first]))  # four words a node
    _ = h_off^  # keep the pinned host buffers alive past the parallel copies above
    _ = h_feat^
    _ = h_thr^
    _ = h_left^
    _ = h_right^


def if_forest_export(ctx: DeviceContext, model: IsolationForestModel, words: IFForestWords) raises:
    """Write `model`'s compact forest at `words` (sized by `if_forest_sizes`):
    the offsets, then every tree's used nodes, read from the device (each
    tree shard from its own device)."""
    if not model.fitted:
        raise Error("IsolationForest export: the forest is not fitted")
    var sizes = if_forest_sizes(model)
    var n_trees = sizes[0]
    if words.n_trees != n_trees or words.total != sizes[1]:
        raise Error("IsolationForest export: the destination holds " + String(words.n_trees) + " trees and "
                    + String(words.total) + " nodes, the forest " + String(n_trees) + " and " + String(sizes[1]))
    if sizes[1] > 2147483647:
        raise Error("IsolationForest export: node offsets exceed int range")
    var prefix = List[Int](length=n_trees + 1, fill=0)
    for t in range(n_trees):  # driver-loop: over trees, one prefix word each
        prefix[t + 1] = prefix[t] + Int(model.tree_n_nodes_host[t])
    var od = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.offsets_addr)
    for t in range(n_trees + 1):  # driver-loop: over trees, one offset word each
        od[unsafe_offset=t] = Int32(prefix[t])
    # (lane w1101b) a forest whose fit saw a NaN writes its CODED words as the feature block
    # (isolation_forest/impl/missing_word.mojo): the same array shape, the sides in the two bits above the column
    if len(model.shards) == 0:
        if model.missing:
            _export_part(ctx, model.node_marked, model.node_threshold, model.node_left, model.node_right,
                         model.global_tree_offsets, 0, n_trees, prefix, words)
        else:
            _export_part(ctx, model.node_feature, model.node_threshold, model.node_left, model.node_right,
                         model.global_tree_offsets, 0, n_trees, prefix, words)
    else:
        for s in range(len(model.shards)):  # driver-loop: over tree-shard owners (devices)
            ref shard = model.shards[s]
            # the calling record's context of the shard's device (lane driver-ctx2, core/driver_device_ctx.mojo
            # KEPT CONTEXTS): the shard's own when this thread holds the record it was opened under
            if model.missing:
                _export_part(driver_kept_ctx(shard.key, shard.ctx), shard.node_marked, shard.node_threshold,
                             shard.node_left, shard.node_right,
                             shard.global_tree_offsets, shard.first, shard.count, prefix, words)
            else:
                _export_part(driver_kept_ctx(shard.key, shard.ctx), shard.node_feature, shard.node_threshold,
                             shard.node_left, shard.node_right,
                             shard.global_tree_offsets, shard.first, shard.count, prefix, words)
    _ = prefix^


def if_forest_check(words: IFForestWords, n_features: Int, mut coded: Bool) raises -> List[Int32]:
    """Refuse a compact forest the traversal could not walk safely: offsets
    that do not start at 0, cover every tree with at least one node and end
    at `total`; a split feature at or past `n_features`; a child that is not
    a later node of the same tree (the builders number children after their
    parent, so every walk ends at a leaf). Returns each tree's node count.
    The node checks run one task per tree across the host cores.

    `coded` (lane w1101b, set here): the forest's split words carry missing sides
    (isolation_forest/impl/missing_word.mojo). A plain word passes the test it always passed and nothing more is
    asked of it; a word that fails it is read as a coded one (its column below `n_features`, its side left or
    right) before the tree is refused. A TREE holds sides at every split node or at none (one fit builds it whole);
    a forest may hold trees of both kinds (a warm start joins trees of several fits), and is then `coded`."""
    var n_trees = words.n_trees
    if n_trees < 1:
        raise Error("IsolationForest forest: it holds no tree")
    if words.total < n_trees or words.total > 2147483647:
        raise Error("IsolationForest forest: " + String(words.total) + " nodes for " + String(n_trees) + " trees")
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.offsets_addr)
    if Int(offsets[unsafe_offset=0]) != 0 or Int(offsets[unsafe_offset=n_trees]) != words.total:
        raise Error("IsolationForest forest: the tree offsets do not span the nodes")
    var counts = List[Int32](length=n_trees, fill=0)
    for t in range(n_trees):  # driver-loop: over trees, one offset pair each
        var n = Int(offsets[unsafe_offset=t + 1]) - Int(offsets[unsafe_offset=t])
        if n < 1:
            raise Error("IsolationForest forest: tree " + String(t) + " has no node")
        counts[t] = Int32(n)
    var failures = List[Int](length=n_trees, fill=0)
    var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](failures.unsafe_ptr())
    var fe = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.feature_addr)
    var le = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.left_addr)
    var ri = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.right_addr)

    # a tree's word: 0 plain words that pass (or no split node), 1 refused, 2 coded words (lane w1101b), 3 both kinds
    def task(t: Int) {imm fp, imm fe, imm le, imm ri, imm offsets, imm n_features}:
        var base = Int(offsets[unsafe_offset=t])
        var n = Int(offsets[unsafe_offset=t + 1]) - base
        var sided = False
        for i in range(n):
            var f = Int(fe[unsafe_offset=base + i])
            if f < 0:
                continue
            var l = Int(le[unsafe_offset=base + i])
            var r = Int(ri[unsafe_offset=base + i])
            if f >= n_features or l <= i or l >= n or r <= i or r >= n:
                # not a plain word of this forest: a coded one, or a refusal
                var side = if_word_side(Int32(f))
                if (l <= i or l >= n or r <= i or r >= n or Int(if_word_column(Int32(f))) >= n_features
                        or (side != IF_SIDE_LEFT and side != IF_SIDE_RIGHT)):
                    fp[unsafe_offset=t] = 1
                    return
                sided = True
        if sided:
            # a tree with a coded word alone is read again: every split node's word must then carry a side
            fp[unsafe_offset=t] = 2
            for i in range(n):
                var word = fe[unsafe_offset=base + i]
                if word >= Int32(0) and if_word_side(word) == IF_SIDE_NONE:
                    fp[unsafe_offset=t] = 3
                    return

    if n_trees == 1:
        task(0)
    else:
        host_parallelize(task, n_trees, 16 * words.total)  # the loads and compares of a node
    var any_coded = False
    for t in range(n_trees):  # driver-loop: over trees, one failure word each
        if failures[t] == 1:
            raise Error("IsolationForest forest: tree " + String(t) + " has a split outside its features or nodes")
        if failures[t] == 3:
            raise Error("IsolationForest forest: tree " + String(t) + " holds missing sides at some split nodes only")
        if failures[t] == 2:
            any_coded = True
    coded = any_coded
    _ = failures^
    return counts^


def _upload_i32_words(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](n)
    var host = ctx.enqueue_create_host_buffer[DType.int32](n)
    unsafe_memcpy(dest=host.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), count=n)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=host.unsafe_ptr())
    ctx.synchronize()
    _ = host^
    return buf^


def _upload_f32_words(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    var host = ctx.enqueue_create_host_buffer[DType.float32](n)
    unsafe_memcpy(dest=host.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), count=n)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=host.unsafe_ptr())
    ctx.synchronize()
    _ = host^
    return buf^


def if_forest_import(
    ctx: DeviceContext, words: IFForestWords, n_features: Int, max_samples_: Int, offset_: Float64,
) raises -> IsolationForestEstimator:
    """A fitted estimator whose model is the compact forest at `words`,
    uploaded to `ctx` (one owner, no shards: the sharded scorer continues
    the same serial tree fold, so one owner scores the same bits). The
    scalars are the saved fit's: `c_normalization` is the fit's
    `compute_c_normalization(max_samples_)`."""
    if n_features < 1:
        raise Error("IsolationForest forest: n_features must be at least one")
    if max_samples_ < 1:
        raise Error("IsolationForest forest: max_samples_ must be at least one")
    var coded = False
    var counts = if_forest_check(words, n_features, coded)
    var n_trees = words.n_trees
    var total = words.total
    var est = IsolationForestEstimator(ctx)
    var model = IsolationForestModel(ctx)
    var max_nodes = 0
    for t in range(n_trees):  # driver-loop: over trees, one word each
        if Int(counts[t]) > max_nodes:
            max_nodes = Int(counts[t])
    model.params = IF_params(n_trees, max_samples_, -1, n_features, False, 0, 0, 0)
    model.n_features = n_features
    model.n_features_per_tree = n_features
    model.n_samples_per_tree = max_samples_
    model.c_normalization = compute_c_normalization(max_samples_)
    model.max_nodes_per_tree = max_nodes
    model.has_feature_indices = False
    model.node_feature = _upload_i32_words(ctx, words.feature_addr, total)
    model.node_threshold = _upload_f32_words(ctx, words.threshold_addr, total)
    model.node_left = _upload_i32_words(ctx, words.left_addr, total)
    model.node_right = _upload_i32_words(ctx, words.right_addr, total)
    # The first n_trees offsets are each tree's start (the kernel reads
    # `tree_offsets[t]`); the node counts are the offsets' differences.
    model.global_tree_offsets = _upload_i32_words(ctx, words.offsets_addr, n_trees)
    model.global_tree_n_nodes = _upload_i32_words(ctx, Int(counts.unsafe_ptr()), n_trees)
    if coded:
        # (lane w1101b) the saved words carry missing sides (isolation_forest/impl/missing_word.mojo). The model's
        # coded array is those words, with the larger child filled in for any tree saved without sides (a forest
        # joined by a warm start may hold both kinds); its plain array, which the walk of an X without a NaN reads,
        # is their columns. Two launches at the load, nothing on the host.
        model.node_marked = _missing_sides_device(
            ctx, model.node_feature, model.node_threshold, model.node_left, model.node_right,
            model.global_tree_offsets, model.global_tree_n_nodes, n_trees,
        )
        ctx.enqueue_function[if_unmark_kernel](
            model.node_marked.unsafe_ptr(),
            model.node_feature.unsafe_ptr(),
            Int32(total),
            grid_dim=((total + 255) // 256, 1, 1),
            block_dim=(256, 1, 1),
        )
        ctx.synchronize()
        model.missing = True
    var depths = List[Int32](length=n_trees, fill=0)
    model.global_tree_max_depth = _upload_i32_words(ctx, Int(depths.unsafe_ptr()), n_trees)
    model.tree_n_nodes_host = counts^
    model.tree_max_depth_host = depths^
    model.fitted = True
    est.n_estimators = n_trees
    est.offset_ = offset_
    est.max_samples_ = max_samples_
    est.n_features_in_ = n_features
    est.model = model^
    est.fitted = True
    return est^


def if_imported_if_empty(
    mut held: List[IFResidentEntry], key: IFResidentKey, new_token: Int, words: IFForestWords,
    n_features: Int, max_samples_: Int, offset_: Float64,
) raises:
    """`held` empty imports the saved compact forest at `words` onto this
    binding's process context and leaves it, under `new_token`, in `held`;
    one entry is left as it is."""
    if len(held) == 0:
        var ctx = process_ctx[_DEVCTX_SLOT]()
        var est = if_forest_import(ctx, words, n_features, max_samples_, offset_)
        held.append(IFResidentEntry(new_token, key, ctx, est^))
        _ = ctx^


def if_held_forest_sizes(held: List[IFResidentEntry]) -> Tuple[Int, Int]:
    """`if_forest_sizes` of the one entry in `held`."""
    return if_forest_sizes(held[0].est.model)


def if_held_forest_export(held: List[IFResidentEntry], words: IFForestWords) raises:
    """`if_forest_export` of the one entry in `held`, on its context."""
    if_forest_export(held[0].ctx, held[0].est.model, words)
