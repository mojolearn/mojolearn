# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN THE RANDOM-THRESHOLD BUILDER, ON THE DEVICE (lane w1101b): the three small launches only a fit whose
X holds a NaN makes. The rule and its words are ../missing_draw.mojo (scikit-learn 1.9.1's random splitter).

A fit without a NaN launches none of these: the builder's drivers take them under `comptime if MISSING`
(builder.mojo), an instantiation chosen once per fit.

  `et_missing_mark_kernel`    before a batch's partition: each split's column word becomes `4 * column + side`
                              (ensemble/missing_side.mojo `missing_word`), the side the (tree, node, column) cell drew
                              (`et_missing_left`, the draw the score pass counted its missing rows by), so the
                              partition's MISSING form reads column and side from the one word it already loads.
                              The split record has no room for a side and the partition kernels take no key.
  `et_missing_unmark_kernel`  after it: the words are columns again, for every later reader of the batch's splits
                              (the best-first expansion makes its nodes from them).
  `et_missing_seen_kernel`    once per group, beside the leaf launch: for each split node, whether any of its
                              training rows is missing in its split column (the node's range of the final row ids
                              holds exactly its rows: a partition permutes within its node's range). The host makes
                              each node's stored side from it (builder.mojo `_et_take_missing_sides`).

Integer arithmetic, bit tests and one keyed draw: the same words on every vendor."""
from std.memory import stack_allocation
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from ensemble.missing_side import MISSING_SIDE_LEFT, MISSING_SIDE_RIGHT, missing_column, missing_is, missing_word
from extratrees.checks.pcg_rng import key_for
from extratrees.impl.decisiontree.flatnode import NODE_IS_LEAF, SparseTreeNode
from extratrees.impl.decisiontree.batched_levelalgo.kernels.builder_kernels import InstanceRange, NodeWorkItem
from extratrees.impl.decisiontree.batched_levelalgo.missing_draw import et_missing_left
from extratrees.impl.decisiontree.batched_levelalgo.split import Split


#: the threads that stride one node's rows in `et_missing_seen_kernel`
comptime ET_MISSING_TPB = 64


def et_missing_mark_kernel(
    splits: MutPointer[Split, MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    tree_ids: MutPointer[Int32, MutAnyOrigin],
    seed: UInt64,
    n_nodes: Int32,
):
    """One thread per batch item: a split that names a column (`colid >= 0`) gets the word `4 * column + side`. A
    split of no column is left as it is (the partition skips its node, and the unmark's test is this one)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_nodes):
        return
    var sp = splits[unsafe_offset=i]
    if sp.colid < Int32(0):
        return
    var key = key_for(
        seed,
        tree_ids[unsafe_offset=i].cast[DType.uint32](),
        UInt32(Int(work_items[unsafe_offset=i].idx)),
        UInt32(Int(sp.colid)),
    )
    var side = Int32(MISSING_SIDE_RIGHT)
    if et_missing_left(key):
        side = Int32(MISSING_SIDE_LEFT)
    splits[unsafe_offset=i] = Split(sp.quesval, missing_word(sp.colid, side), sp.best_metric_val, sp.n_left)


def et_missing_unmark_kernel(
    splits: MutPointer[Split, MutAnyOrigin],
    n_nodes: Int32,
):
    """One thread per batch item: `et_missing_mark_kernel` undone (the same items, the same test)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_nodes):
        return
    var sp = splits[unsafe_offset=i]
    if sp.colid < Int32(0):
        return
    splits[unsafe_offset=i] = Split(sp.quesval, missing_column(sp.colid), sp.best_metric_val, sp.n_left)


def et_missing_seen_kernel(
    out_seen: MutPointer[Int32, MutAnyOrigin],
    nodes: MutPointer[SparseTreeNode[DType.float32], MutAnyOrigin],
    instance_ranges: MutPointer[InstanceRange, MutAnyOrigin],
    row_ids: MutPointer[Int32, MutAnyOrigin],
    data: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
):
    """One block of ET_MISSING_TPB threads per node of the group's concatenated trees (the leaf launch's grid):
    `out_seen[node]` is 1 when the node is a split and one of its rows is missing in its split column, else 0. The
    threads stride the node's rows, each to its first missing one; thread 0 folds their words."""
    var node_id = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var sh = stack_allocation[
        ET_MISSING_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED
    ]()
    var found = Int32(0)
    var is_leaf = nodes[unsafe_offset=node_id].left_child_id == NODE_IS_LEAF
    if not is_leaf:
        var col_offset = Int(nodes[unsafe_offset=node_id].colid) * Int(m_in)
        var p = Int(instance_ranges[unsafe_offset=node_id].begin) + tid
        var stop = Int(instance_ranges[unsafe_offset=node_id].begin) + Int(instance_ranges[unsafe_offset=node_id].count)
        while p < stop:
            var row = Int(row_ids[unsafe_offset=p])
            p += ET_MISSING_TPB
            if missing_is(data[unsafe_offset = col_offset + row]):
                found = Int32(1)
                break
    sh[unsafe_offset=tid] = found
    barrier()
    if tid == 0:
        var held = Int32(0)
        for t in range(ET_MISSING_TPB):  # small-loop(the block's threads)
            if sh[unsafe_offset=t] != Int32(0):
                held = Int32(1)
        out_seen[unsafe_offset=node_id] = held
