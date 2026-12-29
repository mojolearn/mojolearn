# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device kernel of CatBoost's `model_size_reg` (lane w1089e, 2026-12-29;
the rule: `gbdt/methods/model_size_reg.mojo`, THE LEVELS OF A TREE).

Only a fit that gives `model_size_reg` and holds category statistics launches
it (`greedy_search_helper.run_tree_layout_traced`'s `weighted` instantiation,
once a level, in front of the level's score launch); every other fit's score
launch reads the pool's feature weights as it always did.

A level's weights are the tree's row for that level, staged before the tree,
with 1 in place of a statistic an earlier level of the tree split on. The
tree so far is on the device only (the level winners the search has not read
back), so the marks are made here: one thread a column, each reading the
tree's winners so far (at most 16 words) and its own key. Integers and one
copied Float32: no arithmetic, so nothing to pin.
"""
from max.gpu import block_dim, block_idx, thread_idx

#: the threads of one block of `size_level_weights_kernel`
comptime SIZE_REG_BLOCK = 256


def size_fold_weights_kernel(
    winners_ids: MutPointer[UInt32, MutAnyOrigin],
    level_in: Int32,
    column_key: MutPointer[Int32, MutAnyOrigin],
    level_row: MutPointer[Float32, MutAnyOrigin],
    n_columns_in: Int32,
    feature_weights: MutPointer[Float32, MutAnyOrigin],
):
    """(lane w1089g) `size_level_weights_kernel` for the fold searcher
    (Ordered boosting and the pointwise searcher,
    `oblivious_tree_doc_parallel_structure_searcher.mojo`), whose winner
    records name a level's winning COLUMN: `winners_ids[2 * d]` is level
    `d`'s (a word at or above `n_columns`: none). One thread a column."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n_columns = Int(n_columns_in)
    if c >= n_columns:
        return
    var w = level_row.unsafe_load(c)
    var key = column_key.unsafe_load(c)
    if key >= Int32(0):
        for d in range(Int(level_in)):  # the tree's levels so far (at most 16)
            var used = Int(winners_ids.unsafe_load(2 * d))
            if used < n_columns:
                if column_key.unsafe_load(used) == key:
                    w = Float32(1.0)
    feature_weights.unsafe_store(c, w)


def size_level_weights_kernel(
    winners_bf: MutPointer[UInt32, MutAnyOrigin],
    level_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    bin_feature_count_in: Int32,
    column_key: MutPointer[Int32, MutAnyOrigin],
    level_row: MutPointer[Float32, MutAnyOrigin],
    n_columns_in: Int32,
    feature_weights: MutPointer[Float32, MutAnyOrigin],
):
    """`feature_weights[c]` for the level `level` of the tree being grown:
    `level_row[c]` (the level's staged row), or 1 where an earlier level's
    winner is a cell of a column with `c`'s key (`column_key`: -1 for a
    column that is no category statistic). `winners_bf[d]` is level `d`'s
    winning cell (a word at or above `bin_feature_count`: none) and
    `bf_feature_id` a cell's column."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n_columns = Int(n_columns_in)
    if c >= n_columns:
        return
    var w = level_row.unsafe_load(c)
    var key = column_key.unsafe_load(c)
    if key >= Int32(0):
        var bin_feature_count = Int(bin_feature_count_in)
        for d in range(Int(level_in)):  # the tree's levels so far (at most 16)
            var bf = Int(winners_bf.unsafe_load(d))
            if bf < bin_feature_count:
                var used = Int(bf_feature_id.unsafe_load(bf))
                if used < n_columns:
                    if column_key.unsafe_load(used) == key:
                        w = Float32(1.0)
    feature_weights.unsafe_store(c, w)
