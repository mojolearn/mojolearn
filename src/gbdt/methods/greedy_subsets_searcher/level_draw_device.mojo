# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device state of CatBoost's `rsm` below 1 for a fit of SYMMETRIC trees
(lane w1074b, 2026-12-28): one draw of features a level, which every leaf of
the level shares (`split_feature_draw.mojo`, THE RULE), held as the skip
bytes the symmetric score kernels already read, one row of bytes a level.

Only a fit that draws builds one (`doc_parallel_boosting.mojo`, once per
fit); no other fit holds a buffer, a launch or a test of it.

STAGING. A tree's draws are known before its first level: the key of a
level's draw is the fit's seed, the tree and the level. `stage_tree` draws
every level of the tree on the host and copies the tree's rows to the device
in ONE copy, then waits for it (the staging list is written again for the
next tree; the wait is taken at the tree's start, where the queue holds at
most the tree before's last launches). A level's score launch reads its row
through `level_rows` and the level's offset (`row_offset`): no copy, no
launch and no wait a level.

UNSAFE OPERATIONS. The host list is handed to the copy through
`unsafe_ptr()`, the form of every staging copy of the drivers; the search
takes the level's row by `unsafe_ptr().unsafe_offset` at its launch.
`DeviceBuffer` offers no checked launch argument. No address is kept in an
`Int` and no pointer is held in a field.
"""
from max.gpu.host import DeviceBuffer, DeviceContext

from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import TSplitDraw


struct TLevelDrawWorkspace(Movable):
    """One fit's level draws (module note). `level_rows` holds `levels` rows
    of `cells` skip bytes: byte c of a level's row is 1 where cell c is of a
    feature the level did not draw. `cells` is the layout's of the tree last
    staged (a tree under `feature_fraction` below 1 has its own layout, never
    wider than the fit's)."""

    var draw: TSplitDraw
    var levels: Int
    var cells: Int
    var cells_cap: Int
    var level_rows: DeviceBuffer[DType.uint8]
    var h_rows: List[UInt8]
    var first: List[Int]
    var folds: List[Int]

    def __init__(
        out self,
        ctx: DeviceContext,
        n_features: Int,
        rsm: Float64,
        seed: UInt64,
        levels: Int,
        cells: Int,
    ) raises:
        """`levels`: the most levels a tree of the fit has (its max_depth);
        `cells`: the histogram cells of the fit's full layout. Once per fit
        that draws."""
        var feats = n_features if n_features > 0 else 1
        var rows = levels if levels > 0 else 1
        var cap = cells if cells > 0 else 1
        self.draw = TSplitDraw(feats, rsm, seed)
        self.levels = rows
        self.cells = cap
        self.cells_cap = cap
        self.level_rows = ctx.enqueue_create_buffer[DType.uint8](rows * cap)
        self.h_rows = List[UInt8](length=rows * cap, fill=UInt8(0))
        self.first = List[Int](capacity=feats)
        self.folds = List[Int](capacity=feats)

    def stage_tree(
        mut self, ctx: DeviceContext, layout: CompressedIndexLayout
    ) raises:
        """The next tree of the fit: its levels' draws over `layout`'s
        features (the layout its search scores), into the device rows. One
        host pass over levels x cells, one copy and one wait a tree."""
        if layout.hist_cells > self.cells_cap:
            raise Error(
                "rsm below 1: a tree's layout holds more histogram cells"
                " than the fit's (an internal bookkeeping fault; please"
                " report it)"
            )
        self.first.clear()
        self.folds.clear()
        for f in range(len(layout.features)):  # driver-loop: over features (the tree layout's cells)
            self.first.append(Int(layout.features[f].first_fold_index))
            self.folds.append(Int(layout.features[f].folds))
        self.draw.begin_tree(self.folds)
        self.cells = layout.hist_cells if layout.hist_cells > 0 else 1
        for level in range(self.levels):  # driver-loop: over the tree's levels (one draw each)
            self.draw.draw_level(level)
            self.draw.fill_skip_bytes(self.first, self.h_rows, level * self.cells)
        ctx.enqueue_copy(dst_buf=self.level_rows, src_ptr=self.h_rows.unsafe_ptr())
        ctx.synchronize()
        # past the wait: the copy read the list by pointer
        _ = len(self.h_rows)

    def row_offset(self, level: Int) -> Int:
        """The first byte of `level`'s row in `level_rows`."""
        return level * self.cells
