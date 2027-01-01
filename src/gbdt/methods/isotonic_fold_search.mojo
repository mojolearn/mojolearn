# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Monotone constraints on SYMMETRIC trees in the FOLD SEARCHER's level loop
(Ordered boosting and the pointwise searcher; lane w1089g): the device state
and the two launches of a level. The statements are
`gbdt/methods/isotonic_fold_body.mojo`; the greedy searcher's state is
`greedy_subsets_searcher/isotonic_device.mojo`.

A level's order of the tree's leaves is made on the device from the winners so
far (`iso_fold_order_kernel`, one launch a level), then each policy helper's
candidates are scored under the projection (`iso_fold_optimal_kernel`, one
launch a helper in place of its plain score launch), into the helper's own
records.

THE SCRATCH. A score thread pools one line at a time, at most one pool a leaf
side of the deepest level: `1 << max_depth` pools of four words. The launches
of a level run one after another on the queue and share it. The blocks are cut
so that it stays within `ISO_STACK_BYTES`, by a rule from the tree's depth,
and within what the device has free; fewer blocks mean each thread takes more candidates in turn, and the
winner is the same.

Built once per fit with such constraints; no other fit holds one."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_room import device_room
from gbdt.methods.greedy_subsets_searcher.isotonic_device import ISO_STACK_BYTES
from gbdt.methods.isotonic_fold_body import ISO_FOLD_POOL_WORDS
from gbdt.methods.kernel.isotonic_fold_scores import (
    ISO_FOLD_BLOCK,
    ISO_FOLD_ORDER_BLOCK,
    iso_fold_optimal_kernel,
    iso_fold_order_kernel,
)
from gbdt.methods.pointwise_scores_calcer import PolicyScoreHelper
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
)

#: the most records a helper's reader folds (`PolicyScoreHelper.result_blocks`)
comptime ISO_FOLD_MAX_BLOCKS = 32


struct TIsoFoldSearch(Movable):
    """One fit's monotone state for the fold searcher (module note)."""

    #: per learner column: 1, -1, or 0 for a column without a sign
    var column_signs: List[Int32]
    var d_column_sign: DeviceBuffer[DType.int32]
    var d_order: DeviceBuffer[DType.uint32]
    var d_meta: DeviceBuffer[DType.uint32]
    var d_stack: DeviceBuffer[DType.float32]
    #: the most blocks of a score launch, and the pools of a thread
    var blocks: Int
    var pools: Int

    def __init__(
        out self, ctx: DeviceContext, column_signs: List[Int32], max_depth: Int
    ) raises:
        """`column_signs`: the fit's signs over the learner's columns (a
        one-hot column and a category statistic have none, by the fit's
        admission)."""
        var pools = 1 << max_depth
        var per_block = ISO_FOLD_BLOCK * pools * ISO_FOLD_POOL_WORDS * 4
        # lane w1383: fewer where the device has less free (core/device_room.mojo). The winner is the lowest gain, a tie the
        # smaller column then bin, which is the candidates' own order, so it does not depend on how many blocks there are.
        var blocks = max(1, device_room(
            ctx, max(1, min(ISO_FOLD_MAX_BLOCKS, ISO_STACK_BYTES // per_block)), per_block
        ))
        self.column_signs = column_signs.copy()
        self.d_column_sign = ctx.enqueue_create_buffer[DType.int32](max(1, len(column_signs)))
        self.d_order = ctx.enqueue_create_buffer[DType.uint32](pools)
        self.d_meta = ctx.enqueue_create_buffer[DType.uint32](1)
        self.d_stack = ctx.enqueue_create_buffer[DType.float32](
            blocks * ISO_FOLD_BLOCK * pools * ISO_FOLD_POOL_WORDS
        )
        self.blocks = blocks
        self.pools = pools
        if len(self.column_signs) > 0:
            ctx.enqueue_copy(
                dst_buf=self.d_column_sign, src_ptr=self.column_signs.unsafe_ptr()
            )
        # the fit's one copy, landed before the state may move
        ctx.synchronize()

    def order_level(
        mut self, ctx: DeviceContext, mut winners_ids: DeviceBuffer[DType.uint32], depth: Int
    ) raises:
        """The linear order of the `1 << depth` leaves of the tree so far, from
        the level winners' records. Once a level."""
        var n_live = 1 << depth
        ctx.enqueue_function[iso_fold_order_kernel](
            winners_ids.unsafe_ptr(), Int32(depth), self.d_column_sign.unsafe_ptr(),
            Int32(len(self.column_signs)), Int32(n_live), self.d_order.unsafe_ptr(),
            self.d_meta.unsafe_ptr(),
            grid_dim=((n_live + ISO_FOLD_ORDER_BLOCK - 1) // ISO_FOLD_ORDER_BLOCK, 1, 1),
            block_dim=(ISO_FOLD_ORDER_BLOCK, 1, 1),
        )

    def score_level(
        mut self,
        ctx: DeviceContext,
        mut helper: PolicyScoreHelper,
        mut part_stats: DeviceBuffer[DType.float32],
        part_count: Int,
        fold_count: Int,
        stripe: Int,
        mut score_before: DeviceBuffer[DType.float32],
        score_function: Int,
        l2: Float32,
        score_std_word: MutPointer[Float32, MutAnyOrigin],
        seed: UInt64,
    ) raises:
        """One helper's candidates of a level under the projection, behind
        `order_level`. `fold_count` 1 is one fold, else the (estimate, test)
        pairs, which take the Cosine scores alone, as their plain kernel.
        `score_std_word` as `compute_optimal_split_dev_std`'s."""
        if helper.feature_count == 0:
            return
        var cosine = (
            score_function == SCORE_FUNCTION_COSINE
            or score_function == SCORE_FUNCTION_NEWTON_COSINE
        )
        if fold_count > 1 and cosine:
            self._launch[True, True](
                ctx, helper, part_stats, part_count, fold_count, stripe,
                score_before, l2, score_std_word, seed,
            )
        elif fold_count == 1 and cosine:
            self._launch[True, False](
                ctx, helper, part_stats, part_count, fold_count, stripe,
                score_before, l2, score_std_word, seed,
            )
        elif fold_count == 1 and (
            score_function == SCORE_FUNCTION_L2
            or score_function == SCORE_FUNCTION_NEWTON_L2
        ):
            self._launch[False, False](
                ctx, helper, part_stats, part_count, fold_count, stripe,
                score_before, l2, score_std_word, seed,
            )
        else:
            raise Error(
                "monotone_constraints on symmetric trees take score_function"
                " Cosine or NewtonCosine, and with one fold L2 or NewtonL2"
            )

    def _launch[cosine: Bool, paired: Bool](
        mut self,
        ctx: DeviceContext,
        mut helper: PolicyScoreHelper,
        mut part_stats: DeviceBuffer[DType.float32],
        part_count: Int,
        fold_count: Int,
        stripe: Int,
        mut score_before: DeviceBuffer[DType.float32],
        l2: Float32,
        score_std_word: MutPointer[Float32, MutAnyOrigin],
        seed: UInt64,
    ) raises:
        var blocks = min(self.blocks, helper.result_blocks)
        ctx.enqueue_function[iso_fold_optimal_kernel[cosine, paired]](
            helper.d_bf.unsafe_ptr(),
            Int32(helper.bin_feature_count),
            helper.d_cat_w.unsafe_ptr(),
            score_before.unsafe_ptr(),
            helper.d_hist.unsafe_ptr(),
            part_stats.unsafe_ptr(),
            self.d_order.unsafe_ptr(),
            self.d_meta.unsafe_ptr(),
            self.d_column_sign.unsafe_ptr(),
            Int32(part_count),
            Int32(fold_count),
            Int32(stripe),
            l2,
            score_std_word,
            seed,
            self.d_stack.unsafe_ptr(),
            Int32(self.pools),
            Int32(helper.result_blocks),
            helper.d_result_ids.unsafe_ptr(),
            helper.d_result_scores.unsafe_ptr(),
            grid_dim=(blocks, 1, 1),
            block_dim=(ISO_FOLD_BLOCK, 1, 1),
        )
