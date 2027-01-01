# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device state of monotone constraints on SYMMETRIC trees grown by the
greedy searcher (lane w1089d, 2026-12-28; the rule: `isotonic_body.mojo`).

Only a fit of symmetric trees with monotone_constraints builds one
(`doc_parallel_boosting.mojo`, once per fit); no other fit holds a buffer, a
launch or a test of it.

WHAT IT HOLDS.
- The sign of every histogram cell's column (`d_cell_sign`), staged over the
  layout the tree is searched on (`stage_tree`: the fit's own layout once a
  fit; a tree under `feature_fraction` below 1 has its own, staged once a
  tree). The level's order kernel
  reads the tree's winners through it, and the score kernel a candidate's.
- The search's scratch: the level's linear order (`d_order`, written on the
  device by `kernel/isotonic_scores.iso_order_kernel` once a level), the
  length of a subtree's line (`d_meta`) and the score threads' pools
  (`d_stack`).
- The estimate's: the grown tree's linear order (`d_leaf_order`, staged once
  a tree from the splits the gates kept, `stage_leaf_order`) and the walk's
  scratch (`leaves_estimation/isotonic_walk.mojo`).

THE SCORE LAUNCH'S GRID. A score thread pools one line at a time, at most
one pool a leaf side: `1 << max_depth` pools of three words a thread. The
plain launch runs `argmax_blocks` blocks of 128 threads; here the blocks are
cut so that the scratch stays within `ISO_STACK_BYTES`, by a rule from the
tree's size (`iso_score_blocks`: a depth of 6 keeps every block, a depth of
16 two) and by what the device has free. Fewer blocks mean each thread takes more candidates in
turn; the candidates, their scores and the level's winner are the same.

STAGING. Each of the two host lists is a field, written once a tree and
handed to one queued copy; the search drains the whole queue before it
returns and every estimation task drains at its tail, is settled by the next
tree's search or (the Ordered fit's) by its tree's learn-loss drain, so a copy
has landed before its list is written again.

UNSAFE OPERATIONS. The host lists are handed to the copies through
`unsafe_ptr()`, the form of every staging copy of the drivers. No address is
kept in an `Int` and no pointer is held in a field.
"""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_room import device_room
from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout
from gbdt.methods.greedy_subsets_searcher.isotonic_body import (
    ISO_POOL_WORDS,
    iso_level_masks,
    iso_order_leaf,
)
from gbdt.methods.greedy_subsets_searcher.isotonic_search import (
    IsotonicSearchBuffers,
)
from gbdt.methods.greedy_subsets_searcher.kernel.isotonic_scores import (
    ISO_SCORE_BLOCK,
)
from gbdt.methods.leaves_estimation.isotonic_walk import IsotonicLeafOrder
from gbdt.models.oblivious_model import BIN_SPLIT_TAKE_GREATER, TBinarySplit

#: the most bytes the score threads' pools may take (THE SCORE LAUNCH'S GRID)
comptime ISO_STACK_BYTES = 256 * 1024 * 1024


def iso_score_blocks(argmax_blocks: Int, max_depth: Int) -> Int:
    """The blocks of the monotone score launch for trees of `max_depth`
    levels: the plain launch's `argmax_blocks`, cut so that
    `blocks x 128 threads x (1 << max_depth) pools x 12 bytes` stays within
    `ISO_STACK_BYTES`; never under one block."""
    var per_block = ISO_SCORE_BLOCK * (1 << max_depth) * ISO_POOL_WORDS * 4
    var blocks = ISO_STACK_BYTES // per_block
    if blocks > argmax_blocks:
        blocks = argmax_blocks
    if blocks < 1:
        blocks = 1
    return blocks


def iso_split_signs(column_signs: List[Int32], splits: List[TBinarySplit]) -> List[Int32]:
    """The sign of each level of a tree with the splits `splits`: its
    column's sign for a border split on a column that has one, 0 for every
    other level (`isotonic_body` rule 1). Host only, once per tree."""
    var signs = List[Int32](capacity=len(splits))
    for i in range(len(splits)):  # driver-loop: over one tree's levels
        var f = Int(splits[i].feature_id)
        var sign = Int32(0)
        if splits[i].split_type == Int32(BIN_SPLIT_TAKE_GREATER) and f >= 0 and f < len(column_signs):
            sign = column_signs[f]
        signs.append(sign)
    return signs^


struct TIsotonicWorkspace(Movable):
    """One fit's monotone state on the device (module note)."""

    #: per learner column: 1, -1, or 0 for a column without a sign
    var column_signs: List[Int32]
    var max_leaves: Int
    var cells_cap: Int
    #: the blocks of the score launch (`iso_score_blocks`)
    var score_blocks: Int
    var d_cell_sign: DeviceBuffer[DType.int32]
    var cell_signs: List[Int32]
    #: `d_cell_sign` holds the signs of the fit's own layout (`stage_tree`)
    var fit_signs_stand: Bool
    var d_order: DeviceBuffer[DType.uint32]
    var d_meta: DeviceBuffer[DType.uint32]
    var d_stack: DeviceBuffer[DType.float32]
    var d_leaf_order: DeviceBuffer[DType.uint32]
    var leaf_order_words: List[UInt32]
    var leaf_run: Int
    var d_hess: DeviceBuffer[DType.uint64]
    var d_pool_sum: DeviceBuffer[DType.uint64]
    var d_pool_weight: DeviceBuffer[DType.uint64]
    var d_pool_count: DeviceBuffer[DType.uint32]

    def __init__(
        out self,
        ctx: DeviceContext,
        column_signs: List[Int32],
        max_depth: Int,
        cells: Int,
        argmax_blocks: Int,
    ) raises:
        """`column_signs`: the fit's signs over the learner's columns;
        `cells`: the histogram cells of the fit's full layout;
        `argmax_blocks`: the plain score launch's blocks for it. Once per
        fit with monotone constraints on symmetric trees."""
        var leaves = 1 << max_depth
        var cap = cells if cells > 0 else 1
        self.column_signs = column_signs.copy()
        self.max_leaves = leaves
        self.cells_cap = cap
        # lane w1383: fewer where the device has less free (core/device_room.mojo). The winner is the highest gain, a tie the
        # smallest flat bin-feature, in a block and over the blocks, so it does not depend on how many there are.
        self.score_blocks = max(1, device_room(
            ctx, iso_score_blocks(argmax_blocks, max_depth),
            ISO_SCORE_BLOCK * leaves * ISO_POOL_WORDS * 4,
        ))
        self.d_cell_sign = ctx.enqueue_create_buffer[DType.int32](cap)
        self.cell_signs = List[Int32](length=cap, fill=Int32(0))
        self.fit_signs_stand = False
        self.d_order = ctx.enqueue_create_buffer[DType.uint32](leaves)
        self.d_meta = ctx.enqueue_create_buffer[DType.uint32](2)
        self.d_stack = ctx.enqueue_create_buffer[DType.float32](
            self.score_blocks * ISO_SCORE_BLOCK * leaves * ISO_POOL_WORDS
        )
        self.d_leaf_order = ctx.enqueue_create_buffer[DType.uint32](leaves)
        self.leaf_order_words = List[UInt32](length=leaves, fill=UInt32(0))
        self.leaf_run = 1
        self.d_hess = ctx.enqueue_create_buffer[DType.uint64](leaves)
        self.d_pool_sum = ctx.enqueue_create_buffer[DType.uint64](leaves)
        self.d_pool_weight = ctx.enqueue_create_buffer[DType.uint64](leaves)
        self.d_pool_count = ctx.enqueue_create_buffer[DType.uint32](leaves)

    def stage_tree(
        mut self, ctx: DeviceContext, layout: CompressedIndexLayout, fit_layout: Bool
    ) raises:
        """The next tree of the fit: the sign of every histogram cell of
        `layout` (the layout its search scores) into the device table. One
        host pass over the layout's cells and one copy; the search's own
        drain settles it (STAGING). `fit_layout`: `layout` is the fit's own,
        the same for every tree searched on it, so its signs are staged by
        the first such tree and stand; a tree with a layout of its own
        stages its own."""
        if fit_layout and self.fit_signs_stand:
            return
        if layout.hist_cells > self.cells_cap or len(layout.features) != len(self.column_signs):
            raise Error(
                "monotone_constraints on symmetric trees: a tree's layout is"
                " not the fit's (an internal bookkeeping fault; please report"
                " it)"
            )
        for f in range(len(layout.features)):  # driver-loop: over the layout's columns (their cells)
            var sign = self.column_signs[f]
            if layout.features[f].one_hot_feature:
                sign = Int32(0)
            var first = Int(layout.features[f].first_fold_index)
            for b in range(Int(layout.features[f].folds)):  # driver-loop: over one column's cells
                self.cell_signs[first + b] = sign
        var target = self.d_cell_sign.copy()
        ctx.enqueue_copy(dst_buf=target, src_ptr=self.cell_signs.unsafe_ptr())
        self.fit_signs_stand = fit_layout

    def stage_leaf_order(
        mut self, ctx: DeviceContext, splits: List[TBinarySplit]
    ) raises:
        """The grown tree's linear order (`splits`: the levels the gates
        kept, over the learner's columns) into the device table, and the
        length of its subtrees' lines. One host pass over the tree's leaves
        and one copy a tree; the estimation tasks of the tree read it."""
        var signs = iso_split_signs(self.column_signs, splits)
        var masks = iso_level_masks(signs)
        var depth = len(signs)
        var leaves = 1 << depth
        if leaves > self.max_leaves:
            raise Error(
                "monotone_constraints on symmetric trees: a tree holds more"
                " leaves than the fit's depth allows (an internal bookkeeping"
                " fault; please report it)"
            )
        for k in range(leaves):  # driver-loop: over one tree's leaves (`iso_linear_order` into the field)
            self.leaf_order_words[k] = UInt32(iso_order_leaf(masks[0], masks[1], depth, masks[2], k))
        self.leaf_run = 1 << masks[2]
        var target = self.d_leaf_order.copy()
        ctx.enqueue_copy(dst_buf=target, src_ptr=self.leaf_order_words.unsafe_ptr())

    def search(self) -> IsotonicSearchBuffers:
        """One tree's search handles (the same device memory)."""
        return IsotonicSearchBuffers(
            self.d_cell_sign.copy(),
            self.d_order.copy(),
            self.d_meta.copy(),
            self.d_stack.copy(),
            self.score_blocks,
            self.max_leaves,
        )

    def leaf_order(self) -> IsotonicLeafOrder:
        """One estimation task's handle copies (the same device memory)."""
        return self.leaf_order_over(self.d_hess.copy())

    def leaf_order_over(self, var d_hess: DeviceBuffer[DType.uint64]) -> IsotonicLeafOrder:
        """`leaf_order` for a task walked in lock step with others: `d_hess`,
        a word a leaf, is the task's own (the denominators of its current
        point, which its next move reads after the round's drain). The order
        is the tree's, and the pools are written and read inside one
        projection's launch, so the tasks of one queue share both."""
        return IsotonicLeafOrder(
            self.d_leaf_order.copy(),
            self.leaf_run,
            d_hess^,
            self.d_pool_sum.copy(),
            self.d_pool_weight.copy(),
            self.d_pool_count.copy(),
        )
