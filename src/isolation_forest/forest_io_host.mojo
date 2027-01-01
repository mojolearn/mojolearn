# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host twin of `isolation_forest/forest_io.mojo` (lane
fix-iforest-save-device-forest, 2026-11-13): the CPU column's resident
oracle forest out to the compact host form `save()` and pickle write, and a
saved compact forest back into an oracle forest the host scorer walks.

The oracle tree stores the same four node arrays the device walks
(`feat`, `thr`, `left`, `right`, tree-local ids, `feat < 0` a leaf whose
`thr` is its path length) and `oracle_path_lengths` folds the trees in the
same ascending order with the same `ftz` seams, so a forest saved on any
column scores the same bits on every column. Typed Mojo only (RUN)."""

from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from isolation_forest.checks.if_oracle import OracleForest, OracleTree
from isolation_forest.checks.if_oracle import oracle_missing_words  # lane w1101b
from isolation_forest.impl.isolation_forest import IF_params, compute_c_normalization
from isolation_forest.forest_io import IFForestWords, if_forest_check
from isolation_forest.impl.missing_word import IF_SIDE_NONE, if_word_column, if_word_side  # lane w1101b
from isolation_forest.estimator import IFResidentKey
from isolation_forest.iforest_host_impl import (
    IForestHostEntry,
    IForestHostFitted,
    IForestHostRun,
    _iforest_host_fit,
    _iforest_host_query,
)


def if_host_forest_sizes(fitted: IForestHostFitted) -> Tuple[Int, Int]:
    """(trees, used nodes over all trees) of a fitted host forest."""
    var total = 0
    for t in range(len(fitted.forest.trees)):  # driver-loop: over trees, one word each
        total += fitted.forest.trees[t].n_nodes
    return (len(fitted.forest.trees), total)


def if_host_forest_export(fitted: IForestHostFitted, words: IFForestWords) raises:
    """Write the compact forest at `words` (sized by `if_host_forest_sizes`):
    the offsets, then each tree's used nodes, one task per tree."""
    var sizes = if_host_forest_sizes(fitted)
    var n_trees = sizes[0]
    if words.n_trees != n_trees or words.total != sizes[1]:
        raise Error("IsolationForest export: the destination holds " + String(words.n_trees) + " trees and "
                    + String(words.total) + " nodes, the forest " + String(n_trees) + " and " + String(sizes[1]))
    if sizes[1] > 2147483647:
        raise Error("IsolationForest export: node offsets exceed int range")
    var prefix = List[Int](length=n_trees + 1, fill=0)
    for t in range(n_trees):  # driver-loop: over trees, one prefix word each
        var n = fitted.forest.trees[t].n_nodes
        if (n < 1 or n > len(fitted.forest.trees[t].feat) or n > len(fitted.forest.trees[t].thr)
                or n > len(fitted.forest.trees[t].left) or n > len(fitted.forest.trees[t].right)):
            raise Error("IsolationForest export: tree " + String(t) + " lies outside its node storage")
        prefix[t + 1] = prefix[t] + n
    var od = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.offsets_addr)
    for t in range(n_trees + 1):  # driver-loop: over trees, one offset word each
        od[unsafe_offset=t] = Int32(prefix[t])
    var tp = rebind[MutPointer[OracleTree, MutUntrackedOrigin]](fitted.forest.trees.unsafe_ptr())
    var pp = rebind[MutPointer[Int, MutUntrackedOrigin]](prefix.unsafe_ptr())
    var fd = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.feature_addr)
    var td = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=words.threshold_addr)
    var ld = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.left_addr)
    var rd = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.right_addr)

    def task(t: Int) {imm tp, imm pp, imm fd, imm td, imm ld, imm rd}:
        var dst = pp[unsafe_offset=t]
        var n = pp[unsafe_offset=t + 1] - dst
        unsafe_memcpy(dest=fd.unsafe_offset(dst), src=tp[unsafe_offset=t].feat.unsafe_ptr(), count=n)
        unsafe_memcpy(dest=td.unsafe_offset(dst), src=tp[unsafe_offset=t].thr.unsafe_ptr(), count=n)
        unsafe_memcpy(dest=ld.unsafe_offset(dst), src=tp[unsafe_offset=t].left.unsafe_ptr(), count=n)
        unsafe_memcpy(dest=rd.unsafe_offset(dst), src=tp[unsafe_offset=t].right.unsafe_ptr(), count=n)

    if n_trees == 1:
        task(0)
    else:
        host_parallelize(task, n_trees, 4 * sizes[1])  # four words a node
    if fitted.forest.missing:
        # (lane w1101b) a forest whose fit saw a NaN writes its CODED words as the feature block
        # (isolation_forest/impl/missing_word.mojo): they lie in the forest in this block's own order
        if len(fitted.forest.marked) != sizes[1]:
            raise Error("IsolationForest export: the forest's missing sides do not cover its nodes")
        unsafe_memcpy(dest=fd, src=fitted.forest.marked.unsafe_ptr(), count=sizes[1])
    _ = prefix^  # keep the offsets alive past the parallel copies above


def if_host_forest_import(
    words: IFForestWords, n_features: Int, max_samples_: Int, offset_: Float64,
) raises -> IForestHostFitted:
    """A fitted host forest whose trees are the compact forest at `words`
    (`if_forest_check`'s refusals first). `c_normalization` is the fit's
    `compute_c_normalization(max_samples_)`; the per-tree sample and
    leaf-statistics lists stay empty (the scorer reads none of them)."""
    if n_features < 1:
        raise Error("IsolationForest forest: n_features must be at least one")
    if max_samples_ < 1:
        raise Error("IsolationForest forest: max_samples_ must be at least one")
    var coded = False
    var counts = if_forest_check(words, n_features, coded)
    var n_trees = words.n_trees
    var forest = OracleForest(IF_params(n_trees, max_samples_, -1, n_features, False, 0, 0, 0))
    forest.n_features = n_features
    forest.n_features_per_tree = n_features
    forest.n_samples_per_tree = max_samples_
    forest.c_normalization = compute_c_normalization(max_samples_)
    var max_nodes = 0
    for t in range(n_trees):  # driver-loop: over trees, storage of each tree (filled in parallel below)
        var n = Int(counts[t])
        var tree = OracleTree()
        tree.feat = List[Int32](length=n, fill=0)
        tree.thr = List[Float32](length=n, fill=0)
        tree.left = List[Int32](length=n, fill=0)
        tree.right = List[Int32](length=n, fill=0)
        tree.n_nodes = n
        forest.trees.append(tree^)
        if n > max_nodes:
            max_nodes = n
    forest.max_nodes_per_tree = max_nodes
    var tp = rebind[MutPointer[OracleTree, MutUntrackedOrigin]](forest.trees.unsafe_ptr())
    var os = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.offsets_addr)
    var fs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.feature_addr)
    var ts = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=words.threshold_addr)
    var ls = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.left_addr)
    var rs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words.right_addr)

    def task(t: Int) {imm tp, imm os, imm fs, imm ts, imm ls, imm rs}:
        var src = Int(os[unsafe_offset=t])
        var n = Int(os[unsafe_offset=t + 1]) - src
        unsafe_memcpy(dest=tp[unsafe_offset=t].feat.unsafe_ptr(), src=fs.unsafe_offset(src), count=n)
        unsafe_memcpy(dest=tp[unsafe_offset=t].thr.unsafe_ptr(), src=ts.unsafe_offset(src), count=n)
        unsafe_memcpy(dest=tp[unsafe_offset=t].left.unsafe_ptr(), src=ls.unsafe_offset(src), count=n)
        unsafe_memcpy(dest=tp[unsafe_offset=t].right.unsafe_ptr(), src=rs.unsafe_offset(src), count=n)

    if n_trees == 1:
        task(0)
    else:
        host_parallelize(task, n_trees, 4 * words.total)  # four words a node
    if coded:
        # (lane w1101b) the saved words carry missing sides (isolation_forest/impl/missing_word.mojo), as the device
        # column's load reads them (forest_io.mojo `if_forest_import`). Each tree's plain feature words (what the
        # walk of rows without a NaN reads) are the saved words' columns; the forest's coded words are the saved
        # ones for a tree saved with sides and the larger child, made here, for a tree saved without (a forest
        # joined by a warm start may hold both kinds). One task per tree for each of the two passes.
        var sided = List[Int32](length=n_trees, fill=Int32(0))
        var sp = rebind[MutPointer[Int32, MutUntrackedOrigin]](sided.unsafe_ptr())

        def plain(t: Int) {imm tp, imm sp}:
            var first = True
            for i in range(tp[unsafe_offset=t].n_nodes):
                var word = tp[unsafe_offset=t].feat[i]
                if word >= 0:
                    if first:
                        first = False
                        if if_word_side(word) != IF_SIDE_NONE:
                            sp[unsafe_offset=t] = Int32(1)
                    tp[unsafe_offset=t].feat[i] = if_word_column(word)

        if n_trees == 1:
            plain(0)
        else:
            host_parallelize(plain, n_trees, 8 * words.total)
        var made = oracle_missing_words(forest)
        var wp = rebind[MutPointer[Int32, MutUntrackedOrigin]](made.words.unsafe_ptr())

        def keep(t: Int) {imm sp, imm wp, imm os, imm fs}:
            if sp[unsafe_offset=t] != 0:
                var src = Int(os[unsafe_offset=t])
                unsafe_memcpy(dest=wp.unsafe_offset(src), src=fs.unsafe_offset(src),
                              count=Int(os[unsafe_offset=t + 1]) - src)

        if n_trees == 1:
            keep(0)
        else:
            host_parallelize(keep, n_trees, words.total)
        swap(forest.marked, made.words)
        swap(forest.marked_off, made.offsets)
        forest.missing = True
        _ = sided^  # the two passes above wrote and read it through `sp`
    _ = counts^
    return IForestHostFitted(forest^, offset_, max_samples_)


def if_host_resident_fit_if_empty(mut held: List[IForestHostEntry], key: IFResidentKey, new_token: Int) raises:
    """The fit half of `iforest_run_host_resident` (its words): `held` empty
    fits the host forest from `key.train_addr` and leaves it, under
    `new_token`, in `held`; one entry is left as it is."""
    if len(held) == 0:
        var fitted = _iforest_host_fit(
            key.train_addr, key.n_train, key.n_features, key.n_estimators,
            key.max_samples_mode, key.max_samples_int, key.max_samples_frac,
            key.max_depth, key.max_features_mode, key.max_features_int,
            key.max_features_frac, key.bootstrap, key.random_state,
            key.contamination_auto, key.contamination, key.tree_start, key.drawn,
        )
        held.append(IForestHostEntry(new_token, key, fitted^))


def if_host_imported_if_empty(
    mut held: List[IForestHostEntry], key: IFResidentKey, new_token: Int, words: IFForestWords,
    n_features: Int, max_samples_: Int, offset_: Float64,
) raises:
    """`held` empty imports the saved compact forest at `words` and leaves
    it, under `new_token`, in `held`; one entry is left as it is."""
    if len(held) == 0:
        var fitted = if_host_forest_import(words, n_features, max_samples_, offset_)
        held.append(IForestHostEntry(new_token, key, fitted^))


def if_host_entry_query(
    held: List[IForestHostEntry], query_address: Int, n_query: Int, n_features: Int, want: Int,
) raises -> IForestHostRun:
    """`_iforest_host_query` over the one entry in `held` (fitted or
    imported: the same scorer)."""
    return _iforest_host_query(held[0].fitted, query_address, n_query, n_features, want)
