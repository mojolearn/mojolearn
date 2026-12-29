# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device state of CatBoost's `rsm` below 1 for a fit of SYMMETRIC trees
grown by the greedy searcher (lane w1074b, 2026-12-28): one draw of features
a level, which every leaf of the level shares (`split_feature_draw.mojo`, THE
RULE), held as the skip bytes the symmetric score kernel already reads, one
row of bytes a level.

Only a fit that draws builds one (`doc_parallel_boosting.mojo`, once per
fit); no other fit holds a buffer, a launch or a test of it. (The pointwise
searcher and Ordered boosting hold their levels' tables in their own score
calcer: `gbdt/methods/pointwise_scores_calcer.mojo` `stage_level_draws`.)

STAGING. A tree's draws are known before its first level: the key of a
level's draw is the fit's seed, the tree and the level. `stage_tree` draws
every level of the tree on the host and copies the tree's rows to the device
in ONE copy, queued in front of the tree's search. No wait is added (audit
w1086b: it waited here once a tree): the staging is a field, the fit names its
workspace again past its last drain, and the search synchronizes the whole
queue for its winners and leaf sizes before it returns (`run_tree_layout_traced`,
`sym.drain`; the arm that returns undrained, `enqueue_only`, is refused there),
so the copy has landed before the next tree writes the staging again. A level's
score launch reads its row through `level_rows` at the level's offset, `level x cells` (`run_tree_layout_traced`'s
`level_draws` instantiation, whose layout is the one staged): no copy, no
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
    of skip bytes: byte c of a level's row is 1 where cell c is of a feature
    the level did not draw. A row is `cells` bytes, the histogram cells of
    the layout of the tree last staged (a tree under `feature_fraction` below
    1 has its own layout, never wider than the fit's `cells_cap`)."""

    var draw: TSplitDraw
    var levels: Int
    var cells: Int
    var cells_cap: Int
    var level_rows: DeviceBuffer[DType.uint8]
    #: the staging of `level_rows`: kept for the fit, so a tree allocates none
    #: and the copy reads it past `stage_tree`'s return
    var rows: List[UInt8]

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
        self.rows = List[UInt8](length=rows * cap, fill=UInt8(0))

    def stage_tree(
        mut self, ctx: DeviceContext, layout: CompressedIndexLayout
    ) raises:
        """The next tree of the fit: its levels' draws over `layout`'s
        features (the layout its search scores), into the device rows. One
        host pass over levels x cells and one copy a tree; the search's own
        drain settles it (STAGING)."""
        if layout.hist_cells > self.cells_cap:
            raise Error(
                "rsm below 1: a tree's layout holds more histogram cells"
                " than the fit's (an internal bookkeeping fault; please"
                " report it)"
            )
        var first = List[Int](capacity=len(layout.features))
        var folds = List[Int](capacity=len(layout.features))
        for f in range(len(layout.features)):  # driver-loop: over features (the tree layout's cells)
            first.append(Int(layout.features[f].first_fold_index))
            folds.append(Int(layout.features[f].folds))
        self.draw.begin_tree(folds)
        var cells = layout.hist_cells if layout.hist_cells > 0 else 1
        self.cells = cells
        # (every cell of `layout` is some feature's, so every byte a launch of
        # this tree reads is written here; the bytes past its rows are the
        # last wider tree's and no launch reads them)
        for level in range(self.levels):  # driver-loop: over the tree's levels (one draw each)
            self.draw.draw_level(level)
            self.draw.fill_skip_bytes(first, self.rows, level * cells)
        var target = self.level_rows.copy()
        ctx.enqueue_copy(dst_buf=target, src_ptr=self.rows.unsafe_ptr())


struct TCombinationLevelDraw(Movable):
    """(lane w1074c) rsm below 1 for a fit of symmetric trees with FEATURE
    COMBINATIONS (`max_ctr_complexity` above 1), grown by the level-
    synchronized driver (`gbdt/methods/tree_ctr_search.mojo`
    `run_tree_ctr_tree`). A level's candidates are made inside the tree (the
    combinations of a level are minted from the splits before it), so a
    level's draw cannot be staged before the tree as `TLevelDrawWorkspace`
    stages it: it is taken at the level, among that level's candidates
    (`split_feature_draw.mojo`, THE COMBINATION COLUMNS), and its skip bytes
    go to the device in one copy a level, queued in front of the level's
    score launch. No wait is added: that driver waits once a level for the
    level's winner, which settles the copy before the bytes are written
    again.

    The layout is the fit's pinned one (every tree's: the combination slots
    are columns of it). Only a fit that draws builds one, once
    (`doc_parallel_boosting.mojo`); `TreeCtrFit.level_draw` is empty for
    every other fit.

    UNSAFE OPERATIONS. One: the host bytes are handed to the copy through
    `unsafe_ptr()`, the form of every staging copy of the drivers; the list
    is a field, alive past the level's wait."""

    var draw: TSplitDraw
    #: per layout column: its first histogram cell and its cells
    var first: List[Int]
    var cells: List[Int]
    #: the layout's histogram cells: the bytes of one level
    var hist_cells: Int
    var skip: List[UInt8]

    def __init__(
        out self, layout: CompressedIndexLayout, rsm: Float64, seed: UInt64
    ):
        """Once per fit that draws. `layout`: the fit's pinned layout (base
        columns, persist slots, candidate slots)."""
        var n = len(layout.features)
        var first = List[Int](capacity=n)
        var cells = List[Int](capacity=n)
        for f in range(n):  # driver-loop: over the layout's columns (their cells, once per fit)
            first.append(Int(layout.features[f].first_fold_index))
            cells.append(Int(layout.features[f].folds))
        var total = layout.hist_cells if layout.hist_cells > 0 else 1
        self.draw = TSplitDraw(n if n > 0 else 1, rsm, seed)
        self.first = first^
        self.cells = cells^
        self.hist_cells = total
        self.skip = List[UInt8](length=total, fill=UInt8(0))

    def begin_tree(mut self):
        """The fit's next tree: the draw's tree counter and the layout's
        fold counts. Once per tree."""
        self.draw.begin_tree(self.cells)

    def stage_level(
        mut self,
        ctx: DeviceContext,
        level: Int,
        n_base: Int,
        max_depth: Int,
        held: Int,
        slot_live: List[Bool],
        mut target: DeviceBuffer[DType.uint8],
    ) raises:
        """Level `level` of the tree: its candidates (`held` persist slots
        hold a combination; `slot_live`: the candidate slots this level's
        combinations sit in), its one draw among them, and its skip bytes
        (1 on every cell of a column the level did not draw or that is no
        candidate) queued into `target`, the `hist_cells` bytes the level's
        score launch reads. Host integers over the layout's columns and
        cells, and one copy; the caller's wait for the level's winner settles
        it."""
        self.draw.level_slots(n_base, max_depth, held, slot_live)
        self.draw.draw_level(level)
        for f in range(len(self.cells)):  # driver-loop: over the layout's columns (one level's skip bytes)
            var flag = UInt8(1)
            if self.draw.row[f] != UInt8(0):
                flag = UInt8(0)
            var at = self.first[f]
            for b in range(self.cells[f]):  # driver-loop: over one column's cells
                self.skip[at + b] = flag
        ctx.enqueue_copy(dst_buf=target, src_ptr=self.skip.unsafe_ptr())
