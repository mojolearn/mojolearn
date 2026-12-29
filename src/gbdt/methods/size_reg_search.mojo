# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CatBoost's `model_size_reg` in the FOLD SEARCHER's level loop (lane w1089g):
Ordered boosting and the pointwise searcher
(`oblivious_tree_doc_parallel_structure_searcher.mojo`, the `size_reg`
instantiation). The rule and the host state are
`gbdt/methods/model_size_reg.mojo`; this holds what the device needs of them.

The searcher's score kernels already multiply a candidate's score by its
column's weight (`kernel/pointwise_scores.mojo` `cat_features_weights`, CatBoost's
own slot for it: 1.0 for every column of every other fit). A level's weights are
the tree's row of that level, staged before the tree, with 1 in place of a
statistic an earlier level split on; the winners are on the device only, so one
launch a policy helper writes them in front of the level's score launches
(`size_fold_weights_kernel`). With feature combinations the level driver holds
each winner on the host and lays its one row itself (`TreeCtrFit.stage_level_sizes`):
the same launch then copies it.

Built once per fit that gives `model_size_reg` and holds category statistics."""
from max.gpu.host import DeviceBuffer, DeviceContext

from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import TSplitDraw
from gbdt.methods.model_size_reg import TModelSizeReg


struct TSizedSearch(Movable):
    """One fit's weights on the device: every column's key, and the rows of the
    tree being grown."""

    #: the fit's host state; EMPTY when its tree-CTR state holds it
    #: (`TreeCtrFit.size_state`, feature combinations)
    var state: List[TModelSizeReg]
    var n_columns: Int
    var d_keys: DeviceBuffer[DType.int32]
    #: `levels` rows of `n_columns` weights (one row with combinations)
    var d_rows: DeviceBuffer[DType.float32]
    #: the layout's fold counts (the tree's own, taken before each tree)
    var folds: List[Int]
    var every_column: List[UInt8]

    def __init__(
        out self, ctx: DeviceContext, var state: TModelSizeReg, levels: Int, keep_state: Bool
    ) raises:
        """`levels`: the most levels of a tree. `keep_state` False: the fit's
        tree-CTR state holds a copy of `state` and this one keeps none."""
        self.n_columns = state.n_columns
        self.d_keys = ctx.enqueue_create_buffer[DType.int32](max(1, state.n_columns))
        var rows = levels if keep_state else 1
        self.d_rows = ctx.enqueue_create_buffer[DType.float32](max(1, rows * state.n_columns))
        self.folds = List[Int]()
        self.every_column = List[UInt8]()
        self.state = List[TModelSizeReg]()
        if state.n_columns > 0:
            ctx.enqueue_copy(dst_buf=self.d_keys, src_ptr=state.column_key.unsafe_ptr())
        ctx.synchronize()  # the copy reads the state's list, which may go below
        if keep_state:
            self.state.append(state^)

    def take_folds(mut self, layout: CompressedIndexLayout) raises:
        """The fold counts of the layout the next tree is searched on. Once
        per tree; a loop over the layout's columns."""
        self.folds.clear()
        for f in range(len(layout.features)):  # driver-loop: over the layout's columns
            self.folds.append(Int(layout.features[f].folds))
        if len(self.folds) != self.n_columns:
            raise Error(
                "model_size_reg: the fit holds no weights for its columns (an"
                " internal bookkeeping fault; please report it)"
            )

    def stage_tree(mut self, ctx: DeviceContext, levels: Int) raises:
        """The next tree's rows, no level drawing its features: laid on the
        host and copied once (the tree's own wait settles the copy before the
        rows are laid again)."""
        self.state[0].begin_tree(levels)
        for level in range(levels):  # driver-loop: over the tree's levels (one row each)
            self.state[0].stage_level(level, self.folds, self.every_column)
        self._send(ctx, levels)

    def stage_drawn_tree(mut self, ctx: DeviceContext, levels: Int, mut draw: TSplitDraw) raises:
        """`stage_tree` for a tree whose levels draw: each level's most counts
        what the level drew. `draw` is at this tree; a level is drawn again (a
        function of the fit's seed, the tree and the level)."""
        self.state[0].begin_tree(levels)
        for level in range(levels):  # driver-loop: over the tree's levels (one row each)
            draw.draw_level(level)
            self.state[0].stage_level(level, self.folds, draw.row)
        self._send(ctx, levels)

    def _send(mut self, ctx: DeviceContext, levels: Int) raises:
        var words = levels * self.n_columns
        if words > 0:
            var sent = self.d_rows.create_sub_buffer[DType.float32](0, words)
            ctx.enqueue_copy(dst_buf=sent, src_ptr=self.state[0].level_weights.unsafe_ptr())
