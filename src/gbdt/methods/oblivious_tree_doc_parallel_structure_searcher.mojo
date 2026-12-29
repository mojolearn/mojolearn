# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The doc-parallel oblivious searcher: one split per level, all leaves at once.

Reference: `catboost/cuda/methods/
oblivious_tree_doc_parallel_structure_searcher.{h,cpp}` (CatBoost
`54a8143a`), `TDocParallelObliviousTreeSearcher::FitImpl`.

**THIS IS THE FIRST CALLER OF THE POINTWISE FAMILY.** Everything under it --
six accumulators, three drivers, the host launch layer, the scorer, the
subsets, the histogram state machine -- was correct and reached by nothing
until this file existed (`archive/plans/UNWIRED.md`).

It is also the learner CatBoost runs for single-target symmetric trees at
`boosting_type=Plain`, which is the arm every matched
benchmark in this repository pins CatBoost to. The other symmetric learner
in this tree, `greedy_subsets_searcher`, is the one CatBoost runs for
MULTICLASS symmetric trees.

## The level loop, which is short and does nothing clever

    for depth in 0 .. MaxDepth:
        gather the doc ids into partition order
        reduce the partition stats
        submit histograms for every policy
        score them, fold to one best split
        stop if the structure already has that split
        split the subsets, append to the structure

The whole of the oblivious constraint is in that shape: ONE split per level
applies to EVERY leaf, so the loop asks for one best split per depth and
never per leaf. It is what makes the histogram partial pass possible -- at
depth d there are exactly `1 << d` parts arranged in sibling pairs.

## THE STOPPING RULE IS `HasSplit`, NOT A SCORE THRESHOLD

    if (structure.HasSplit(bestSplit)) { leaves = ...; break; }

A level that re-proposes a split already in the tree has found nothing new,
and CatBoost treats that as the tree being finished rather than as an error.
It is checked BEFORE the split is applied, so the structure never contains a
duplicate.

## THE FOLD DIRECTION, and it is the opposite of the calcer's

    bestSplitProp = TakeBest(bestSplitProp, calcer->ReadOptimalSplit())

incumbent FIRST (`:115`, `:119`), so on a full tie the NEW candidate wins.
`TScoresCalcerOnCompressedDataSet::ReadOptimalSplit` folds the other way and
keeps the incumbent. Both are theirs; `gbdt/methods/helpers.take_best`
carries the argument.

DEVIATION 104: `ComputeWeakTarget`, the bootstrap and the leaf estimation are
NOT in this file. Theirs computes gradients, bootstraps, and estimates leaf
values inside `FitImpl`; ours takes the weak target already computed and
returns the STRUCTURE ONLY. The reason is that this repository's boosting
loop already owns all three for the greedy learner
(`doc_parallel_boosting.fit`), and duplicating them here would fork the
gradient path -- the one thing that must not differ between two learners
being compared. What this file returns is exactly the part that differs.

DEVIATION 127: **THIS FILE'S FOLD ARM HAS NO UPSTREAM COUNTERPART, and it
is here because rung 3 was wired before rung 2 landed.** Upstream's
doc-parallel `CreateSubsets` hard-codes `FoldCount = 0; FoldBits = 0`
(`pointwise_optimization_subsets.cpp:12-14`) and nothing can give it folds:
`TDocParallelObliviousTreeSearcher` is built by `TDocParallelObliviousTree`,
which `TBoosting` (`doc_parallel_boosting.h`) drives, and that is the PLAIN
learner. Ordered boosting lives ONLY in
`TFeatureParallelObliviousTreeSearcher`, which is
`gbdt/methods/oblivious_tree_structure_searcher.mojo`.

So the `folds` parameter below is a DEVIATION to be DELETED, not a feature.
What is NOT a deviation is everything under it -- `create_fold_based_subsets`,
`make_fold_doc_indices`, the fold stripe, the histogram fold axis and the
dynamic scorer -- because both searchers share that stack
and it is implemented from the feature-parallel side. Moving the arm is three
lines in the other searcher's `Fit`; until someone does, this one refuses at
DEVIATION 126 anyway and can never grow a tree.

DEVIATION 105: `observations` must be the identity. Theirs gathers
`groupedByBinObservations = observations[subsets.Indices]` where
`observations` is the bootstrapped, filtered doc list; with no bootstrap
that is the identity and the gather collapses to `subsets.Indices` itself.
This file RAISES on a non-identity request rather than silently using the
wrong array, and the argument is there so the signature does not change when
bootstrap arrives.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu import block_dim, block_idx, thread_idx

from core.device_plan import DevicePlan, plan_for_single
from core.identity_trace import IdentityTrace
from gbdt.data.permutation import TRandom
from gbdt.methods.greedy_subsets_searcher.depthwise_stage_times import (
    StageTimes,
)
from gbdt.methods.histograms_helper import policy_name
from gbdt.gpu_data.feature_blocks import PolicyBlock, blocks_for
from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout
from gbdt.methods.pointwise_optimization_subsets import (
    PARTITION_STAT_STRIDE,
    TL2Target,
    TOptimizationSubsets,
    create_subsets,
    reset_subsets,
    split_subsets_from_desc,
    update_subsets_stats,
)
from gbdt.methods.kernel.tree_gate_walk import (
    TREE_STRUCT_DEPTH,
    TREE_STRUCT_SPLITS,
    TREE_STRUCT_SPLIT_WORDS,
    TREE_STRUCT_STATUS,
    tree_op_gate_walk,
    tree_structure_words,
)
from core.device_zero import enqueue_fill
from gbdt.methods.kernel.pointwise_split_resolve import (
    PW_FUSED_SEARCH,
    PW_SENTINEL_ID,
    launch_pw_pack_winner,
    pw_resolve_pack_bins_kernel,
)
from gbdt.methods.pointwise_optimization_subsets import (
    SPLIT_BLOCK_SIZE as PW_SPLIT_BLOCK_SIZE,
    SPLIT_MAX_BLOCKS as PW_SPLIT_MAX_BLOCKS,
)
from gbdt.methods.pointwise_scores_calcer import ScoresCalcerOnCompressedDataSet
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import TSplitDraw
from gbdt.methods.greedy_subsets_searcher.level_draw_device import TCombinationLevelDraw
from gbdt.gpu_util.kernel.transform import (
    launch_gather_with_mask_u32,
    launch_split_planes_f32,
)
from gbdt.methods.pointwise_optimization_subsets import GATHER_NO_MASK
from gbdt.methods.dynamic_boosting_folds import TFold
from gbdt.gpu_lib.slice import TSlice
from gbdt.methods.tree_ctr_search import TreeCtrFit
# (lane w1089g) model_size_reg in this loop (the `size_reg` instantiation)
from gbdt.methods.size_reg_search import TSizedSearch
# (lane w1089g) monotone constraints in this loop (the `monotone` instantiation)
from gbdt.methods.isotonic_fold_search import TIsoFoldSearch
from gbdt.methods.greedy_subsets_searcher.kernel.size_reg_weights import (
    SIZE_REG_BLOCK,
    size_fold_weights_kernel,
)
from gbdt.methods.ordered_fast_switches import ORD_ALL, ORD_DOC_ID_STORAGE
from gbdt.trees_identical_switches import (
    T22,
    IDN_ORD_CAT_PLANES,
)
from gbdt.methods.kernel.pointwise_scores import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_SOLAR_L2,
)
from gbdt.methods.oblivious_tree_fold_tasks import (
    FoldLayout,
    create_fold_based_subsets,
    fold_tasks_from_folds,
    make_fold_doc_indices_device,
    plan_fold_layout,
    plan_single_task_layout,
    write_fold_based_initial_bins,
)
from gbdt.models.oblivious_model import (
    BIN_SPLIT_TAKE_BIN,
    BIN_SPLIT_TAKE_GREATER,
    TBinarySplit,
)



# ================= lane/neural-pass116 (2026-10-02) =================
# THE FOLD-ORDER COMPRESSED INDEX. With more than one fold every level
# gathered `docs[i] = docIndices[subsets.Indices[i]]` and the histogram and
# split kernels read the column-major compressed index at those scattered
# document ids: four uncoalesced words per document per level over the ~2n
# concatenated documents (L40S, taxi 4.1M x 16, 20 Ordered trees:
# `pw.hist` 797 ms of 2,098). Here each permutation's index is gathered
# ONCE into the fold-concatenated order (column c, position p holds the
# word of document docIndices[p]), the calcer and the split table take the
# stride `doc_count`, and the levels read position `subsets.Indices[i]`
# directly: the same word for every (position, feature), in the same order,
# so the same histograms and splits. The index runs where the fit already
# takes it (`T22`, `ORD_ALL` wide fits); elsewhere the levels gather.
# TOMBSTONE: MOJOLEARN_GBDT_FAST_ORDERED_FOLD_INDEX (NOISE: NV L40S 6 cells, median 1.00, 0.99..1.01) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FAST_ORDERED_FOLD_INDEX.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
# (`ordered_fold_index()`: the opt-in that took the fold-order index on the
# remaining Ordered fits, with the dither keyed on the fold position.)


def fold_cindex_gather_kernel(
    src: Pointer[UInt32, MutAnyOrigin],
    ids: Pointer[UInt32, MutAnyOrigin],
    dst: Pointer[UInt32, MutAnyOrigin],
    n_rows: Int32,
    doc_count: Int32,
    n_cols: Int32,
):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var dc = Int(doc_count)
    if t < Int(n_cols) * dc:
        var c = t // dc
        var p = t - c * dc
        dst[unsafe_offset=t] = src[unsafe_offset=c * Int(n_rows) + Int(ids[unsafe_offset=p])]


def fold_bins_from_table_kernel(
    starts: Pointer[UInt32, MutAnyOrigin],
    bins: Pointer[UInt32, MutAnyOrigin],
    n_parts: Int32,
    doc_count: Int32,
):
    """`ORD_ALL` fold bins in one launch (Apple FAST, wide data): `write_fold_based_initial_bins`'
    writes in one launch. `starts` holds the `n_parts` partition offsets
    of the fold layout in order (`FoldLayout.parts[p].offset`, learn then
    quality per fold, ascending) and `starts[n_parts] = doc_count`;
    position `p` gets the last partition `s` with `starts[s] <= p`, which
    is the one that contains it (an empty partition shares its start with
    the next one and is never the last such `s`). The same bins
    `enqueue_fill(view, UInt32(p))` wrote per partition."""
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(doc_count):
        var lo = 0
        var hi = Int(n_parts) - 1
        while lo < hi:
            var mid = (lo + hi + 1) >> 1
            if Int(starts[unsafe_offset=mid]) <= p:
                lo = mid
            else:
                hi = mid - 1
        bins[unsafe_offset=p] = UInt32(lo)


def _cindex_columns(layout: CompressedIndexLayout) -> Int:
    var m = 0
    for f in range(len(layout.features)):  # small-loop(layout: one entry per feature group): column count from layout metadata
        m = max(m, Int(layout.features[f].offset) + 1)
    return m


struct PointwiseTreeWorkspace(Movable):
    """DEVIATION 143: the pointwise searcher's CROSS-TREE POOL.

    CatBoost never rebuilds this state per tree -- its `TCudaManager`
    memory pool hands `CreateSubsets` and the score helpers recycled
    device memory, so their per-tree cost is a handful of fills. This
    implementation has no manager, and constructing fresh was measured at 17-26
    ms/tree (PREP_BILL step 21: ~17 buffer allocations in
    `create_subsets`, ~10 more plus four layout uploads AND a full
    drain per `PolicyScoreHelper`, per tree). Same shape as the greedy
    family's `TTreeWorkspace`, for the same reason: a POOL OF ONE,
    owned by the caller for the span of a fit, keyed on the shapes that
    size the buffers, rebuilt whole on any mismatch.

    A `List` of at most one element rather than an `Optional` for the
    reason `TTreeWorkspace` records: the caller declares an empty list,
    the first tree fills it, later trees hit the key check and reset
    instead.

    THE FOLD ARM POOLS TOO (lane/ordered-speed, 2026-09-29). An Ordered
    fit's pool lives for that fit, whose fold layout is fixed, so a hit
    on (doc_count, fold_count, ...) is the same layout. The hit replays
    `create_fold_based_subsets`' state half in its order --
    `reset_subsets` at the fold counters (bins zeroed, sequences, one
    reduce), `write_fold_based_initial_bins`, the second reduce
    (DEVIATION 125) -- so the subsets hold what a fresh build holds.
    Fresh construction per tree plus the host `MakeDocIndices` over the
    ~2n concatenated documents were most of the Ordered structure
    search's host time at 4.1M rows. The fold doc ids are cached here
    too, per `permutation_id` (the caller's name for a permutation fixed
    for the fit); a pool rebuild drops them.

    The per-tree reset contract is CONSTRUCTOR POSTCONDITIONS
    (`reset_subsets` + `reset_for_tree`), held bit-exactly by
    `checks/pointwise_pool_check.mojo` and end-to-end by the
    pooled-vs-fresh identity of whole fits.
    """

    var subsets: TOptimizationSubsets
    var calcer: ScoresCalcerOnCompressedDataSet
    var doc_count_key: Int
    var n_rows_key: Int
    var max_depth_key: Int
    var n_features_key: Int
    var fold_count_key: Int
    #: the fold arm's `MakeDocIndices` per caller permutation id
    var doc_ids_keys: List[Int]
    var doc_ids: List[DeviceBuffer[DType.uint32]]
    # the compressed index in each permutation's fold order (one per
    # doc_ids entry; lane/neural-pass116, the fold-order index)
    var fold_cindex: List[DeviceBuffer[DType.uint32]]

    # ---- DEVIATION 207: the blind level loop's device state ----------
    # The winner fold slot (2 words + 2 floats), the per-level winner
    # records, the loop-carried scoreBeforeSplit, the packed split
    # descriptor, and the per-feature table the pack kernel reads --
    # everything the host loop used to touch between the read and the
    # split, now resident. `d_feat_table` is 4 words per feature
    # `(offset_elems, mask, shift, one_hot)`, the same values the host
    # lookup took from `layout.features[fid]` / `one_hot[fid]`, valid for
    # the pool's whole life because the pool is owned per fit and keyed on
    # (n_rows, n_features). The host pair rides the ONE drain per tree.
    var d_best_ids: DeviceBuffer[DType.uint32]
    var d_best_scores: DeviceBuffer[DType.float32]
    var d_winners_ids: DeviceBuffer[DType.uint32]
    var d_winners_scores: DeviceBuffer[DType.float32]
    var d_score_before: DeviceBuffer[DType.float32]
    var d_split_desc: DeviceBuffer[DType.uint32]
    var d_feat_table: DeviceBuffer[DType.uint32]
    var h_winners_ids: HostBuffer[DType.uint32]
    var h_winners_scores: HostBuffer[DType.float32]
    # lane t1-tree-builder-ops: the tree's structure record written by the
    # device gate walk (`tree_op_gate_walk`, gbdt/methods/kernel/
    # tree_gate_walk.mojo) and its host copy on the one drain; the open
    # gate word the walk takes outside a device loop.
    var d_structure: DeviceBuffer[DType.int32]
    var h_structure: HostBuffer[DType.int32]
    var d_gate_open: DeviceBuffer[DType.int32]

    def __init__(
        out self,
        ctx: DeviceContext,
        var subsets: TOptimizationSubsets,
        var calcer: ScoresCalcerOnCompressedDataSet,
        layout: CompressedIndexLayout,
        one_hot: List[Bool],
        doc_count: Int,
        n_rows: Int,
        max_depth: Int,
        n_features: Int,
        fold_count: Int,
    ) raises:
        self.subsets = subsets^
        self.calcer = calcer^
        self.doc_count_key = doc_count
        self.n_rows_key = n_rows
        self.max_depth_key = max_depth
        self.n_features_key = n_features
        self.fold_count_key = fold_count
        self.doc_ids_keys = List[Int]()
        self.doc_ids = List[DeviceBuffer[DType.uint32]]()
        self.fold_cindex = List[DeviceBuffer[DType.uint32]]()

        self.d_best_ids = ctx.enqueue_create_buffer[DType.uint32](2)
        self.d_best_scores = ctx.enqueue_create_buffer[DType.float32](2)
        self.d_winners_ids = ctx.enqueue_create_buffer[DType.uint32](
            2 * max_depth
        )
        self.d_winners_scores = ctx.enqueue_create_buffer[DType.float32](
            2 * max_depth
        )
        self.d_score_before = ctx.enqueue_create_buffer[DType.float32](1)
        self.d_split_desc = ctx.enqueue_create_buffer[DType.uint32](5)
        self.d_feat_table = ctx.enqueue_create_buffer[DType.uint32](
            4 * n_features
        )
        self.h_winners_ids = ctx.enqueue_create_host_buffer[DType.uint32](
            2 * max_depth
        )
        self.h_winners_scores = ctx.enqueue_create_host_buffer[
            DType.float32
        ](2 * max_depth)
        self.d_structure = ctx.enqueue_create_buffer[DType.int32](
            tree_structure_words(max_depth)
        )
        self.h_structure = ctx.enqueue_create_host_buffer[DType.int32](
            tree_structure_words(max_depth)
        )
        self.d_gate_open = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_fill(ctx, self.d_gate_open, Int32(0))

        # the same three values the host loop read from
        # `layout.features[fid]`, plus the same `one_hot[fid]` guard
        # (`len(one_hot) == len(layout.features)` or all-False)
        var table = List[UInt32]()
        var have_oh = len(one_hot) == n_features
        for f in range(n_features):  # small-loop(n_features: feature layout entries, once per pool): launch table of offsets and masks
            table.append(UInt32(Int(layout.features[f].offset) * n_rows))
            table.append(UInt32(layout.features[f].mask))
            table.append(UInt32(layout.features[f].shift))
            table.append(
                UInt32(1) if (have_oh and one_hot[f]) else UInt32(0)
            )
        ctx.enqueue_copy(
            dst_buf=self.d_feat_table, src_ptr=table.unsafe_ptr()
        )
        ctx.synchronize()
        # keep the host list alive across the queue
        # ([[mojo-buffer-freed-at-last-use]])
        _ = table[0]


def _dd2(n: Int) -> String:
    """Two zero-padded digits, for depth components of trace tags."""
    if n < 10:
        return String("0") + String(n)
    return String(n)


def _split_columns(structure: List[TBinarySplit]) -> List[Int]:
    """The column of each split of a grown tree."""
    var columns = List[Int](capacity=len(structure))
    for i in range(len(structure)):  # small-loop(structure: tree levels, at most 16)
        columns.append(Int(structure[i].feature_id))
    return columns^


def winner_feature_store_kernel(
    winners_ids: MutPointer[UInt32, MutAnyOrigin],
    at: Int32,
    feature: UInt32,
):
    """One thread: word `at` of the winner records takes `feature` (the
    level driver's rewrite of a won candidate slot to the persist column the
    gate walk compares later levels against)."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    winners_ids.unsafe_store(Int(at), feature)


def fit_oblivious_tree_structure_traced(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    l2_leaf_reg: Float32 = Float32(3.0),
    score_std_dev: Float32 = Float32(0.0),
    seed: UInt64 = 0,
    one_hot: List[Bool] = List[Bool](),
    bootstrapped_observations: Bool = False,
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    device_plan: DevicePlan = plan_for_single(),
    enqueue_only: Bool = False,
    gate: Optional[DeviceBuffer[DType.int32]] = None,
    dim_count: Int = 0,
    pinned_class: Bool = False,
) raises -> List[TBinarySplit]:
    """The fold searcher without tree CTRs: `fit_oblivious_tree_structure_levels`
    with no tree-CTR state, which is its blind level loop and one drain per
    tree, launch for launch. The arguments are documented there."""
    var no_tree_ctr = List[TreeCtrFit]()
    var no_indexes = List[DeviceBuffer[DType.uint32]]()
    return fit_oblivious_tree_structure_levels(
        ctx, layout, n_rows, max_depth, cindex, weights^, weighted_target^,
        sm_count, fixed_scale, score_function, pool, trace, times, tree_tag,
        no_tree_ctr, 0, no_indexes,
        l2_leaf_reg=l2_leaf_reg,
        score_std_dev=score_std_dev,
        seed=seed,
        one_hot=one_hot,
        bootstrapped_observations=bootstrapped_observations,
        folds=folds,
        permutation=permutation,
        permutation_id=permutation_id,
        fold_part_off=fold_part_off,
        obs_scratch=obs_scratch,
        ord_wide=ord_wide,
        std_scale_word=std_scale_word,
        device_plan=device_plan,
        enqueue_only=enqueue_only,
        gate=gate,
        dim_count=dim_count,
        pinned_class=pinned_class,
    )


def fit_oblivious_tree_structure_traced_drawn(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    l2_leaf_reg: Float32 = Float32(3.0),
    score_std_dev: Float32 = Float32(0.0),
    seed: UInt64 = 0,
    one_hot: List[Bool] = List[Bool](),
    bootstrapped_observations: Bool = False,
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    device_plan: DevicePlan = plan_for_single(),
    enqueue_only: Bool = False,
    gate: Optional[DeviceBuffer[DType.int32]] = None,
    dim_count: Int = 0,
    pinned_class: Bool = False,
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    draw_tree: Int = 0,
) raises -> List[TBinarySplit]:
    """(lane w1074b; its own function since lane w1074c)
    `fit_oblivious_tree_structure_traced` for a fit that draws features a
    level (CatBoost's rsm below 1): `fit_oblivious_tree_structure_levels_drawn`
    with no tree-CTR state. The three last words are the draw's (documented
    there). A fit that does not draw calls
    `fit_oblivious_tree_structure_traced`, whose arguments are the ones it
    had."""
    var no_tree_ctr = List[TreeCtrFit]()
    var no_indexes = List[DeviceBuffer[DType.uint32]]()
    return fit_oblivious_tree_structure_levels_drawn(
        ctx, layout, n_rows, max_depth, cindex, weights^, weighted_target^,
        sm_count, fixed_scale, score_function, pool, trace, times, tree_tag,
        no_tree_ctr, 0, no_indexes,
        l2_leaf_reg=l2_leaf_reg,
        score_std_dev=score_std_dev,
        seed=seed,
        one_hot=one_hot,
        bootstrapped_observations=bootstrapped_observations,
        folds=folds,
        permutation=permutation,
        permutation_id=permutation_id,
        fold_part_off=fold_part_off,
        obs_scratch=obs_scratch,
        ord_wide=ord_wide,
        std_scale_word=std_scale_word,
        device_plan=device_plan,
        enqueue_only=enqueue_only,
        gate=gate,
        dim_count=dim_count,
        pinned_class=pinned_class,
        level_rsm=level_rsm,
        draw_seed=draw_seed,
        draw_tree=draw_tree,
    )


def fit_oblivious_tree_structure_levels(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    mut tree_ctr: List[TreeCtrFit],
    tree_p: Int,
    tree_cindexes: List[DeviceBuffer[DType.uint32]],
    l2_leaf_reg: Float32 = Float32(3.0),
    score_std_dev: Float32 = Float32(0.0),
    seed: UInt64 = 0,
    one_hot: List[Bool] = List[Bool](),
    bootstrapped_observations: Bool = False,
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    device_plan: DevicePlan = plan_for_single(),
    enqueue_only: Bool = False,
    gate: Optional[DeviceBuffer[DType.int32]] = None,
    dim_count: Int = 0,
    pinned_class: Bool = False,
) raises -> List[TBinarySplit]:
    """`TDocParallelObliviousTreeSearcher::FitImpl`, the structure half, for
    every fit that does not draw features a level:
    `fit_oblivious_tree_structure_levels_body`'s `False` instantiation,
    inlined here, with the arguments this function always had (documented on
    the body). (lane w1074c) The three words of the draw are no arguments of
    it: a fit that does not draw hands its trees' searches nothing more than
    it did."""
    var no_sizes = List[TSizedSearch]()
    var no_signs = List[TIsoFoldSearch]()
    return fit_oblivious_tree_structure_levels_body[False](
        ctx, layout, n_rows, max_depth, cindex, weights^, weighted_target^,
        sm_count, fixed_scale, score_function, pool, trace, times, tree_tag,
        tree_ctr, tree_p, tree_cindexes, no_sizes, no_signs,
        l2_leaf_reg=l2_leaf_reg,
        score_std_dev=score_std_dev,
        seed=seed,
        one_hot=one_hot,
        bootstrapped_observations=bootstrapped_observations,
        folds=folds,
        permutation=permutation,
        permutation_id=permutation_id,
        fold_part_off=fold_part_off,
        obs_scratch=obs_scratch,
        ord_wide=ord_wide,
        std_scale_word=std_scale_word,
        device_plan=device_plan,
        enqueue_only=enqueue_only,
        gate=gate,
        dim_count=dim_count,
        pinned_class=pinned_class,
        level_rsm=1.0,
        draw_seed=UInt64(0),
        draw_tree=0,
    )


def fit_oblivious_tree_structure_levels_drawn(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    mut tree_ctr: List[TreeCtrFit],
    tree_p: Int,
    tree_cindexes: List[DeviceBuffer[DType.uint32]],
    l2_leaf_reg: Float32 = Float32(3.0),
    score_std_dev: Float32 = Float32(0.0),
    seed: UInt64 = 0,
    one_hot: List[Bool] = List[Bool](),
    bootstrapped_observations: Bool = False,
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    device_plan: DevicePlan = plan_for_single(),
    enqueue_only: Bool = False,
    gate: Optional[DeviceBuffer[DType.int32]] = None,
    dim_count: Int = 0,
    pinned_class: Bool = False,
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    draw_tree: Int = 0,
    tree_left: List[Bool] = List[Bool](),
) raises -> List[TBinarySplit]:
    """The structure half for a fit that draws features a level (CatBoost's
    rsm below 1): `fit_oblivious_tree_structure_levels_body`'s `True`
    instantiation. `level_rsm`, `draw_seed` and `draw_tree` are the draw's
    share, the seed that keys it and this tree's number in the fit (0 the
    first); `tree_left` the columns the tree itself left out
    (`split_feature_draw.mojo` `tree_left_out`; empty: none)."""
    # (audit w1086ba) ON A RAISE the queue is drained here, before the caller
    # unwinds: the drawn tables' host words are the pool's (`h_level_tables`),
    # which the caller's fit owns, and a copy of them may still be queued.
    # The same error then passes (the form of seqmc/pf_device.mojo's uploads).
    # A search that completes runs nothing of it.
    var no_sizes = List[TSizedSearch]()
    var no_signs = List[TIsoFoldSearch]()
    try:
        return fit_oblivious_tree_structure_levels_body[True](
            ctx, layout, n_rows, max_depth, cindex, weights^, weighted_target^,
            sm_count, fixed_scale, score_function, pool, trace, times, tree_tag,
            tree_ctr, tree_p, tree_cindexes, no_sizes, no_signs,
            l2_leaf_reg=l2_leaf_reg,
            score_std_dev=score_std_dev,
            seed=seed,
            one_hot=one_hot,
            bootstrapped_observations=bootstrapped_observations,
            folds=folds,
            permutation=permutation,
            permutation_id=permutation_id,
            fold_part_off=fold_part_off,
            obs_scratch=obs_scratch,
            ord_wide=ord_wide,
            std_scale_word=std_scale_word,
            device_plan=device_plan,
            enqueue_only=enqueue_only,
            gate=gate,
            dim_count=dim_count,
            pinned_class=pinned_class,
            level_rsm=level_rsm,
            draw_seed=draw_seed,
            draw_tree=draw_tree,
            tree_left=tree_left,
        )
    except error:
        try:
            ctx.synchronize()
        except:
            pass
        raise error^


def fit_oblivious_tree_structure_levels_sized[
    level_draws: Bool
](
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    mut tree_ctr: List[TreeCtrFit],
    tree_p: Int,
    tree_cindexes: List[DeviceBuffer[DType.uint32]],
    mut sized: List[TSizedSearch],
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    seed: UInt64,
    one_hot: List[Bool],
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    device_plan: DevicePlan = plan_for_single(),
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    draw_tree: Int = 0,
    tree_left: List[Bool] = List[Bool](),
) raises -> List[TBinarySplit]:
    """(lane w1089g) The structure half for a fit that gives CatBoost's
    model_size_reg and holds category statistics:
    `fit_oblivious_tree_structure_levels_body`'s `size_reg` instantiation, with
    or without the level draws. `sized` is the fit's one entry; the tree's
    splits are marked in the fit's state before it returns. On a raise the
    queue is drained first (`fit_oblivious_tree_structure_levels_drawn`'s
    reason: the staged rows are the caller's)."""
    var no_signs = List[TIsoFoldSearch]()
    try:
        return fit_oblivious_tree_structure_levels_body[level_draws, True](
            ctx, layout, n_rows, max_depth, cindex, weights^, weighted_target^,
            sm_count, fixed_scale, score_function, pool, trace, times, tree_tag,
            tree_ctr, tree_p, tree_cindexes, sized, no_signs,
            l2_leaf_reg=l2_leaf_reg,
            score_std_dev=score_std_dev,
            seed=seed,
            one_hot=one_hot,
            folds=folds,
            permutation=permutation,
            permutation_id=permutation_id,
            fold_part_off=fold_part_off,
            obs_scratch=obs_scratch,
            ord_wide=ord_wide,
            std_scale_word=std_scale_word,
            device_plan=device_plan,
            level_rsm=level_rsm,
            draw_seed=draw_seed,
            draw_tree=draw_tree,
            tree_left=tree_left,
        )
    except error:
        try:
            ctx.synchronize()
        except:
            pass
        raise error^


def fit_oblivious_tree_structure_levels_monotone(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    mut tree_ctr: List[TreeCtrFit],
    tree_p: Int,
    tree_cindexes: List[DeviceBuffer[DType.uint32]],
    mut sized: List[TSizedSearch],
    mut iso_fold: List[TIsoFoldSearch],
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    seed: UInt64,
    one_hot: List[Bool],
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    device_plan: DevicePlan = plan_for_single(),
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    draw_tree: Int = 0,
    tree_left: List[Bool] = List[Bool](),
) raises -> List[TBinarySplit]:
    """(lane w1089g) The structure half for a fit with monotone constraints on
    symmetric trees: the body's `monotone` instantiation, the ONE of them: it
    draws and weighs its levels too, at a share of 1 (every column) and at
    weights of 1 for a fit that gives neither, so such a fit takes the same
    code whatever else it gives. `iso_fold` and `sized` are the fit's one entry
    each. On a raise the queue is drained first, as the two above."""
    try:
        return fit_oblivious_tree_structure_levels_body[True, True, True](
            ctx, layout, n_rows, max_depth, cindex, weights^, weighted_target^,
            sm_count, fixed_scale, score_function, pool, trace, times, tree_tag,
            tree_ctr, tree_p, tree_cindexes, sized, iso_fold,
            l2_leaf_reg=l2_leaf_reg,
            score_std_dev=score_std_dev,
            seed=seed,
            one_hot=one_hot,
            folds=folds,
            permutation=permutation,
            permutation_id=permutation_id,
            fold_part_off=fold_part_off,
            obs_scratch=obs_scratch,
            ord_wide=ord_wide,
            std_scale_word=std_scale_word,
            device_plan=device_plan,
            level_rsm=level_rsm,
            draw_seed=draw_seed,
            draw_tree=draw_tree,
            tree_left=tree_left,
        )
    except error:
        try:
            ctx.synchronize()
        except:
            pass
        raise error^


@always_inline
def fit_oblivious_tree_structure_levels_body[
    # (lane w1074b) CatBoost's rsm below 1: each level draws its features
    # (`greedy_subsets_searcher/split_feature_draw.mojo`, THE RULE: one draw
    # a level, keyed by `draw_seed`, the tree `draw_tree` and the level) and
    # the level's score launches read tables that skip the candidates of the
    # others (`ScoresCalcerOnCompressedDataSet.stage_level_draws`: one copy a
    # policy a tree, no wait; a handle a level). Every statement it adds
    # is under `comptime if level_draws`, so the `False` one is the loop as
    # it was. (lane w1074c) The two instantiations are reached through
    # `fit_oblivious_tree_structure_levels` (`False`) and
    # `fit_oblivious_tree_structure_levels_drawn` (`True`), into which this
    # body is inlined: the first has the arguments the loop always had, so a
    # fit that does not draw passes its trees' searches no word of the draw.
    level_draws: Bool,
    # (lane w1089g) CatBoost's model_size_reg: each level's column weights
    # (`gbdt/methods/size_reg_search.mojo`) written in front of its score
    # launches, one launch a policy helper. Every statement it adds is under
    # `comptime if size_reg`, so the `False` one is the loop as it was.
    size_reg: Bool = False,
    # (lane w1089g) monotone constraints on symmetric trees: every candidate
    # scored under the projection (`gbdt/methods/isotonic_fold_search.mojo`).
    # Every statement it adds is under `comptime if monotone`.
    monotone: Bool = False,
](
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    # TREE CTRS UNDER ORDERED (lane cat-ctr, 2026-11-21). Empty: the blind
    # level loop and the one drain per tree below, nothing else. One entry
    # (the fit's `TreeCtrFit`): the LEVEL DRIVER, see the docstring.
    # `tree_p` is the index of `cindex` in `tree_cindexes`, which holds
    # every permutation's compressed index (one entry when the permutations
    # share one).
    mut tree_ctr: List[TreeCtrFit],
    tree_p: Int,
    tree_cindexes: List[DeviceBuffer[DType.uint32]],
    # (lane w1089g) the `size_reg` instantiation's one entry; empty and unread
    # otherwise
    mut sized: List[TSizedSearch],
    # (lane w1089g) the `monotone` instantiation's one entry, likewise
    mut iso_fold: List[TIsoFoldSearch],
    l2_leaf_reg: Float32 = Float32(3.0),
    score_std_dev: Float32 = Float32(0.0),
    seed: UInt64 = 0,
    one_hot: List[Bool] = List[Bool](),
    bootstrapped_observations: Bool = False,
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    permutation_id: Int = -1,
    fold_part_off: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    obs_scratch: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    ord_wide: Bool = False,
    std_scale_word: List[DeviceBuffer[DType.float32]] = List[
        DeviceBuffer[DType.float32]
    ](),
    # The fit's device plan, read once at the binding entry and handed to
    # the scores calcer (`gbdt_hist_dispatch` owns the one-vs-many choice).
    device_plan: DevicePlan = plan_for_single(),
    # TOMBSTONE: MOJOLEARN_SYM_REUSE_PARTITION (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (the
    # `sym_parts_out` argument); code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_SYM_REUSE_PARTITION.patch.
    # Lane t1-tree-builder-ops: tree op TREE_OP_SEARCH (gbdt/tree_ops.mojo).
    # True enqueues the level loop and the gate walk behind `gate` and
    # returns an empty list: the structure record stays in
    # `pool[0].d_structure` for the round's later ops, no drain.
    enqueue_only: Bool = False,
    gate: Optional[DeviceBuffer[DType.int32]] = None,
    # A MULTI-OUTPUT LOSS (lane gbdt-pw-multiclass, 2026-11-23). 0: a
    # one-output weak target. `dim_count > 0`: the target's approx
    # dimensions ride the fold axis (`dims_search_folds` /
    # `dims_stat_planes`: dimension d is fold 2 d, every row, and fold
    # 2 d + 1 is empty), and every level is scored by the plain
    # multi-output scorer (`find_optimal_split_dims`), the per-dimension
    # score summed over the dimensions, plus MultiClass's pinned class when
    # `pinned_class`. Never with tree CTRs.
    dim_count: Int = 0,
    pinned_class: Bool = False,
    # (lane w1074b) CatBoost's rsm, the seed that keys its draws and this
    # tree's number in the fit (0 the first); read by the `level_draws`
    # instantiation only
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    draw_tree: Int = 0,
    # (lane w1089b) the columns this tree left out (`feature_fraction` below
    # 1 over a fixed layout), empty for none; read by the `level_draws`
    # instantiation only
    tree_left: List[Bool] = List[Bool](),
) raises -> List[TBinarySplit]:
    """`TDocParallelObliviousTreeSearcher::FitImpl` (`:12-160`), the
    structure half.

    `std_scale_word` (T5 drain, lane cpu3-gbdt-a): when non-empty, its
    first buffer holds `(score std dev, fixed-point scale)` as the ordered
    fit's `_ord_std_scale_kernel` wrote them, and the histogram and score
    kernels read those device words; `fixed_scale` and `score_std_dev` are
    then unread. Same values, same arithmetic, no drain to fetch them.

    `permutation_id` (fold arm only): a caller id for `permutation`, fixed
    for the span of `pool`; with it the fold doc ids are built once per id
    and kept in the pool. -1 builds them every call.

    THE LEVEL DRIVER (`tree_ctr` holds the fit's `TreeCtrFit`; fold arm
    only, never `enqueue_only`). Feature combinations are minted from the
    splits already in the tree, so a level's candidates exist only after
    the level before it is read. The same launches as the blind loop, level
    for level (gather, histograms, scores, winner, partition), with these
    differences and no others:

      * `TreeCtrFit.begin_tree` clears the slots an earlier tree left on
        this index before anything reads it;
      * every level's histograms are built from scratch over a zeroed
        buffer (no subtraction from the parent: a candidate slot holds
        another column after each mint, and the host column builds the same
        levels the same way, so the Float32 cells agree);
      * the gate walk runs after each level over the levels so far and its
        record is read home: ONE drain per level. A kept level goes through
        `TreeCtrFit.take_winner` (a won candidate slot becomes the tree's
        next persist column on every permutation's index; the winner record
        is rewritten to that column so the walk's repeat test compares
        columns, not slots) and `TreeCtrFit.mint_level` (the next level's
        candidates on this index);
      * the fold-order index is one buffer held in the `TreeCtrFit` and
        gathered again after every slot write (the per-permutation cache
        is neither read nor filled).

    The level loop is serial by nature (a level's candidates depend on the
    split before it); everything inside a level is a device launch over all
    documents and all candidates.

    `ord_wide`, `fold_part_off` and `obs_scratch` (the Apple FAST Ordered
    bundle, `ORD_ALL`; read only when it is compiled in and the caller
    passes `ord_wide = ord_all_on(n_features)`, every other build ignores
    them): the fold-order index as the default, one device table of the
    fold layout's partition starts plus `doc_count`
    (`fold_bins_from_table_kernel`), and one `doc_count`-long scratch for
    the per-level observation gather, both owned by the caller for the
    fit. `ord_wide = False` or empty lists take main's path.

    The weak target arrives as TWO buffers, which is `TL2Target` in the reference
    and is forced here besides: the histogram kernels take `target` and
    `weight` on independent origins and Mojo refuses two views of one buffer
    at a launch (DEVIATION 97.2, found at exactly this wiring step).
    `run_tree_layout` takes the same two planes as ONE buffer, so a gate
    comparing the two searchers builds both forms from one source.
    """
    if bootstrapped_observations:
        raise Error(
            "this searcher takes the identity observation list: no bootstrap"
            " of the observations runs here, so pass"
            " bootstrapped_observations=False."
        )

    # ---------------------------------------------------------------
    # THE TERNARY (`oblivious_tree_structure_searcher.cpp:30-31`).
    #
    #     SingleTaskTarget == nullptr ? WriteFoldBasedInitialBins(...)
    #                                 : WriteSingleTaskInitialBins(...)
    #
    # An empty `folds` is `SetTarget` -- ONE task, `FoldCount = 1`,
    # `FoldBits = 0`, every document in bin 0. A non-empty one is `AddTask`
    # per fold -- N tasks, 2N alternating learn/test partitions,
    # `FoldCount = 2N`, `FoldBits = IntLog2(2N)`, and the fold id in the LOW
    # bits of every document's bin.
    # ---------------------------------------------------------------
    var fold_layout = plan_single_task_layout(n_rows)
    if len(folds) > 0:
        fold_layout = plan_fold_layout(fold_tasks_from_folds(folds))
    var fold_count = fold_layout.fold_count
    var doc_count = fold_layout.total_indices

    if dim_count > 0 and (
        fold_count != 2 * dim_count or len(tree_ctr) > 0
        or len(std_scale_word) > 0 or len(permutation) != 0
    ):
        raise Error(
            "the multi-output doc-parallel search takes one fold pair per"
            " approx dimension (dims_search_folds) and no tree CTRs; got "
            + String(fold_count) + " folds for " + String(dim_count)
            + " dimensions"
        )
    if fold_count > 1 and dim_count == 0:
        # `FindOptimalSplitDynamic` (`pointwise_scores.cu:443-473`) has TWO
        # arms and a `default: throw std::exception()`. Four of the seven
        # score functions -- L2, NewtonL2, SatL2, LOOL2 -- have no
        # ordered-boosting kernel in the reference at all. Refused HERE rather than
        # at the launch so the refusal names the option the caller set
        # instead of a kernel it never asked for, and so a tree is never
        # half-grown before it fires.
        if not (
            score_function == SCORE_FUNCTION_SOLAR_L2
            or score_function == SCORE_FUNCTION_COSINE
            or score_function == SCORE_FUNCTION_NEWTON_COSINE
        ):
            raise Error(
                "ordered boosting (fold_count "
                + String(fold_count)
                + ") supports only the score functions SolarL2, Cosine and"
                " NewtonCosine; got score function "
                + String(score_function)
            )
        if len(permutation) != 0 and len(permutation) != n_rows:
            raise Error(
                "permutation must be empty (identity) or have one entry"
                " per row"
            )

    var level_driver = len(tree_ctr) > 0
    if level_driver:
        if fold_count < 2 or enqueue_only:
            raise Error(
                "the tree-CTR level driver of the fold searcher needs folds"
                " and a drained search"
            )
        if tree_p < 0 or tree_p >= len(tree_cindexes):
            raise Error("tree CTR tree: the learn permutation has no index")
        if len(tree_cindexes) != len(tree_ctr[0].dirty_persist):
            raise Error("tree CTR tree: one index per permutation of the fit")
        # the slots an earlier tree left on this index, before the
        # fold-order gather below reads it
        tree_ctr[0].begin_tree(ctx, tree_p, cindex)
        tree_ctr[0].learn_changed = False

    var fold_order = False
    comptime if ORD_ALL:
        if ord_wide:
            # the fold-order index as the default (no env read a tree)
            fold_order = fold_count > 1
    # TOMBSTONE: MOJOLEARN_GBDT_FAST_ORDERED_FOLD_INDEX (NOISE: NV L40S 6 cells, median 1.00, 0.99..1.01) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FAST_ORDERED_FOLD_INDEX.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
    comptime if T22:
        fold_order = fold_count > 1
    if dim_count > 0:
        # The dimensions' folds read the caller's index through the gathered
        # document ids (no `dims * n`-column fold-order copy). WHY THE CELLS
        # AND THEIR ORDER ARE THE FOLD-ORDER COPY'S, read from the code
        # (lane gbdt-pw-multiclass, 2026-11-23):
        #  * the histogram loop (`compute_point_hist2_loop.mojo`) walks
        #    POSITIONS `at + col` of the partition in the same order on both
        #    indexes and loads `weight` / `target` by position, so every
        #    point is added in the same sequence; only the bin's address
        #    differs: `cindex[d_doc_ids[pos]]` here, `fold_copy[pos]` there,
        #    the same word by `fold_cindex_gather_kernel`'s definition;
        #  * the peel and block split key on the position offset and the
        #    document count, the same on both; in IDENTICAL builds the
        #    document axis is whole (`pw_block_multiplier`, DEVIATION 2624:
        #    one block per feature group per part, one left-to-right sum);
        #  * the dither key is the DOCUMENT id on both: here the gathered
        #    row id itself, there `dither_ids = d_doc_ids` under
        #    `ORD_DOC_ID_STORAGE`, which is `T22` (every IDENTICAL build);
        #  * the split kernel reads the same bin word for the same position
        #    (`docs2` is the gathered ids here, the positions there), so
        #    the partition and the next level's order agree.
        # The CPU column (`_ord_hist_level`) walks the same positions and
        # keys on the document id, the convention of the Ordered arm and of
        # the single-task arm (fold_count 1, ids = positions) alike.
        fold_order = False
    # E IDN_ORD_INDEX_SHARED (trees_identical_switches.mojo): one
    # permutation-order index per searched permutation (stride n_rows)
    # instead of the fold-order copy (stride doc_count ~ 2n); the levels
    # gather positions -> permutation indices (the pre-T22 gather through a
    # fold position map) and the dither keys on perm[i], the document id
    # T22 keys on. Needs a cached permutation id and a full permutation.
    # (Sweep 2026-11-15: the folded IDN_ORD_INDEX_SHARED permutation-order index (E) was removed.)
    # the histogram and split kernels read the caller's `cindex` unless a
    # per-permutation index stands in (T22's fold-order copy, or E's
    # permutation-order copy), both held in `d_fold_cindex`
    var use_fold_ci = fold_order
    var stride = doc_count if fold_order else n_rows
    var blocks = blocks_for(layout, stride)
    var global_ids = List[Int]()
    for f in range(len(layout.features)):  # small-loop(layout: one id per feature, once per tree): global feature id list for the calcer
        global_ids.append(f)

    # `n_rows` is the compressed index's ROW STRIDE and `doc_count` is the
    # length of the CONCATENATED document array. They are the same number
    # at one task and different at N, because the fold estimate slices are
    # nested prefixes -- see `fold_tasks_from_folds`.
    var target = TL2Target(weights^, weighted_target^, doc_count)

    # ---- DEVIATION 143: reset the pooled pair, or build it -------------
    # The key check is the whole dispatch; see `PointwiseTreeWorkspace`
    # for why the fold arm can never hit.
    var pooled_hit = (
        len(pool) != 0
        and pool[0].fold_count_key == fold_count
        and pool[0].doc_count_key == doc_count
        and pool[0].n_rows_key == stride
        and pool[0].max_depth_key == max_depth
        and pool[0].n_features_key == len(layout.features)
    )
    if pooled_hit:
        if fold_count == 1:
            reset_subsets(ctx, pool[0].subsets, target)
        else:
            # `create_fold_based_subsets`' state half, in its order
            reset_subsets(
                ctx, pool[0].subsets, target, fold_count,
                fold_layout.fold_bits,
            )
            comptime if ORD_ALL:
                if ord_wide and len(fold_part_off) > 0:
                    # every partition's bins in one launch from the
                    # caller's start table: no staging buffers, no drain
                    var starts = fold_part_off[0].copy()
                    ctx.enqueue_function[fold_bins_from_table_kernel](
                        starts.unsafe_ptr(),
                        pool[0].subsets.bins.unsafe_ptr(),
                        Int32(len(fold_layout.parts)),
                        Int32(doc_count),
                        grid_dim=max((doc_count + 255) // 256, 1),
                        block_dim=256,
                    )
                    _ = starts^
                else:
                    write_fold_based_initial_bins(
                        ctx, fold_layout, pool[0].subsets.bins
                    )
            else:
                var bins_done = False
                comptime if IDN_ORD_CAT_PLANES:
                    # C (trees_identical_switches.mojo): the fit's
                    # partition-start table (`fit_ordered` builds it once),
                    # every partition's bins in ONE launch: the same
                    # integers `write_fold_based_initial_bins` filled per
                    # partition, without its 2F staging buffers, fills,
                    # copies and drain
                    if len(fold_part_off) > 0:
                        var starts = fold_part_off[0].copy()
                        ctx.enqueue_function[fold_bins_from_table_kernel](
                            starts.unsafe_ptr(),
                            pool[0].subsets.bins.unsafe_ptr(),
                            Int32(len(fold_layout.parts)),
                            Int32(doc_count),
                            grid_dim=max((doc_count + 255) // 256, 1),
                            block_dim=256,
                        )
                        _ = starts^
                        bins_done = True
                if not bins_done:
                    write_fold_based_initial_bins(
                        ctx, fold_layout, pool[0].subsets.bins
                    )
            update_subsets_stats(ctx, target, pool[0].subsets)
        pool[0].calcer.reset_for_tree(ctx)
    else:
        pool.clear()
        var subsets_new = create_subsets(ctx, max_depth, target) if (
            fold_count == 1
        ) else create_fold_based_subsets(
            ctx, max_depth, target, fold_layout, sm_count=sm_count
        )
        # DEVIATION 126, LIFTED 2026-09-03. This call omitted `fold_count`,
        # so the calcer's helpers were built at the default 1 while the
        # layout above was built at the fold count, and the consistency
        # check below raised on every fold arm. The constructor has always
        # accepted the argument and forwarded it to `PolicyScoreHelper`;
        # nothing was hard-coded and nothing needed rewriting. The subsets
        # branch immediately above already took the fold path.
        var calcer_new = ScoresCalcerOnCompressedDataSet(
            device_plan,
            ctx, blocks, layout, stride, max_depth, global_ids, fold_count,
        )
        pool.append(
            PointwiseTreeWorkspace(
                ctx, subsets_new^, calcer_new^, layout, one_hot, doc_count,
                stride, max_depth, len(layout.features), fold_count,
            )
        )
    comptime if monotone:
        if (
            len(iso_fold) != 1 or enqueue_only or dim_count > 0
            or len(iso_fold[0].column_signs) != len(layout.features)
        ):
            raise Error(
                "monotone_constraints: the fold searcher was handed no signs"
                " for its columns (an internal bookkeeping fault; please"
                " report it)"
            )
    comptime if size_reg:
        # (lane w1089g) this tree's weights: laid below with the draws, here
        # without them; the level driver lays each level's at the level
        if len(sized) != 1 or enqueue_only or (
            len(sized[0].state) != (0 if level_driver else 1)
        ):
            raise Error(
                "model_size_reg: the fold searcher was handed no weights (an"
                " internal bookkeeping fault; please report it)"
            )
        sized[0].take_folds(layout)
        if level_driver:
            if len(tree_ctr[0].size_state) != 1:
                raise Error(
                    "model_size_reg: the fit's tree-CTR state holds no weights"
                    " (an internal bookkeeping fault; please report it)"
                )
            tree_ctr[0].size_state[0].begin_tree(1)
        else:
            comptime if not level_draws:
                sized[0].stage_tree(ctx, max_depth)
    comptime if level_draws:
        # this tree's level draws, staged before its first level (taken
        # before the two views below pin the pool)
        if enqueue_only:
            # (the device rounds never take a fit that draws)
            raise Error(
                "rsm below 1: a fit that draws features a level runs the"
                " host loop's rounds (an internal bookkeeping fault; please"
                " report it)"
            )
        if level_driver:
            # (lane w1074c) feature combinations: a level's candidates are
            # made inside the tree, so each level is drawn at the level,
            # among its own candidates (`split_feature_draw.mojo`, THE
            # COMBINATION COLUMNS), and its tables are staged there (below,
            # before the level's score launches). The draw is the fit's, in
            # its tree-CTR state: built at the fit's first tree, begun once
            # per tree (it counts its trees itself: this is the fit's tree
            # `draw_tree`). The refusal of the pair stood here.
            if len(tree_ctr[0].level_draw) == 0:
                var combination_draw = TCombinationLevelDraw(
                    layout, level_rsm, draw_seed
                )
                tree_ctr[0].level_draw.append(combination_draw^)
            tree_ctr[0].level_draw[0].draw.leave_out(tree_left.copy())
            tree_ctr[0].level_draw[0].begin_tree()
        else:
            var tree_draw = TSplitDraw(len(layout.features), level_rsm, draw_seed)
            # the draw counts its trees from `begin_tree`: this is tree `draw_tree`
            tree_draw.tree = draw_tree - 1
            tree_draw.leave_out(tree_left.copy())
            pool[0].calcer.stage_level_draws(
                ctx, blocks, global_ids, tree_draw, max_depth
            )
            comptime if size_reg:
                sized[0].stage_drawn_tree(ctx, max_depth, tree_draw)
    ref subsets = pool[0].subsets
    ref calcer = pool[0].calcer

    # DEVIATION 126, and it dissolves the moment the calcer carries folds.
    # `TScoreHelper` takes `foldCount` and hands it to BOTH halves
    # (`histograms_helper.h:361-365`): `TComputeHistogramsHelper` sizes the
    # histogram `(1 << MaxDepth) * FoldCount * binFeatures * 2` and passes
    # it to `ComputeHistogram2` as `gridDim.z`, and
    # `TFindBestSplitsHelper` passes it to `FindOptimalSplit`, whose
    # `foldCount == 1` test IS the dispatch between the plain and the
    # dynamic scorer. This tree's `PolicyScoreHelper` hard-codes 1 at all
    # three sites. Rather than grow a tree whose histograms are a fold
    # axis short, ask the calcer what it is carrying and refuse if it
    # disagrees with the layout.
    for i in range(len(calcer.helpers)):  # small-loop(helpers: policy helpers, at most three): configuration check that only raises
        if calcer.helpers[i].hist_helper.fold_count != fold_count:
            raise Error(
                "the fold layout has FoldCount "
                + String(fold_count)
                + " but the policy score helper was built at "
                + String(calcer.helpers[i].hist_helper.fold_count)
                + "; the pointwise score calcer builds its histograms at one"
                " fold, so pass a layout with one fold."
            )

    # `Gather(observationIndices, docIndices, subsets.Indices)` (`:120`,
    # and `MakeDocIndices` at `:485-505` builds `docIndices`). At ONE task
    # `docIndices` is the identity and the gather collapses to
    # `subsets.Indices` (DEVIATION 105); at N tasks it does not, and a
    # searcher that skipped it would read the compressed index at a
    # POSITION in the concatenated array instead of at a document id.
    var cached = -1
    if fold_count > 1 and permutation_id >= 0:
        for i in range(len(pool[0].doc_ids_keys)):  # small-loop(doc_ids_keys: cached permutation ids, a handful): cache lookup by id only
            if pool[0].doc_ids_keys[i] == permutation_id:
                cached = i
    var d_doc_ids: DeviceBuffer[DType.uint32]
    # TOMBSTONE: MOJOLEARN_SYM_BUF_ARENA (NEUTRAL: rab7-symbufarena 1000-taxi -0.2%; F12 M3 B/A 0.93..1.01 mixed) pooled fold dummies
    # deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at 0f457a0c03.
    # Restore: git apply experiments/removed/MOJOLEARN_SYM_BUF_ARENA.patch
    var sym_pooled_dummies = False
    # lane t2-trees-on-executor: TREE_OP_SEARCH returns without a drain, so a
    # per-call allocation would be released while the level launches are
    # still queued; the plain arm never reads the three, so it takes the
    # pooled stand-ins as well (no allocation per round of a device loop).
    if enqueue_only and fold_count == 1:
        sym_pooled_dummies = True
    if sym_pooled_dummies:
        d_doc_ids = pool[0].d_best_ids.copy()
    elif cached >= 0:
        d_doc_ids = pool[0].doc_ids[cached].copy()
    else:
        # lane cpu3-gbdt-a: the doc ids built on the device
        # (`make_fold_doc_indices_device`) from the permutation uploaded
        # once, cached per permutation id as before
        d_doc_ids = ctx.enqueue_create_buffer[DType.uint32](
            doc_count if fold_count > 1 else 1
        )
        if fold_count > 1:
            var has_perm = len(permutation) != 0
            var d_perm = ctx.enqueue_create_buffer[DType.uint32](
                len(permutation) if has_perm else 1
            )
            if has_perm:
                ctx.enqueue_copy(
                    dst_buf=d_perm, src_ptr=permutation.unsafe_ptr()
                )
            _ = make_fold_doc_indices_device(
                ctx, folds, d_perm, has_perm, d_doc_ids
            )
            ctx.synchronize()
            # held past the drain ([[mojo-buffer-freed-at-last-use]]): the
            # upload read the list, the launches read `d_perm`
            _ = d_perm^
            _ = len(permutation)
            if permutation_id >= 0:
                pool[0].doc_ids_keys.append(permutation_id)
                pool[0].doc_ids.append(d_doc_ids.copy())
    var d_fold_cindex: DeviceBuffer[DType.uint32]
    if sym_pooled_dummies:
        d_fold_cindex = pool[0].d_best_ids.copy()
    elif level_driver and fold_order:
        # the level driver's own fold-order index: the slots change every
        # level, so it is one buffer for the fit, gathered here and again
        # after every slot write; the per-permutation cache stays unused
        var n_cols_lv = _cindex_columns(layout)
        if len(tree_ctr[0].d_fold_index) == 0:
            tree_ctr[0].d_fold_index.append(
                ctx.enqueue_create_buffer[DType.uint32](
                    max(n_cols_lv * doc_count, 1)
                )
            )
        d_fold_cindex = tree_ctr[0].d_fold_index[0].copy()
        ctx.enqueue_function[fold_cindex_gather_kernel](
            cindex.unsafe_ptr(),
            d_doc_ids.unsafe_ptr(),
            d_fold_cindex.unsafe_ptr(),
            Int32(n_rows),
            Int32(doc_count),
            Int32(n_cols_lv),
            grid_dim=max((n_cols_lv * doc_count + 255) // 256, 1),
            block_dim=256,
        )
    elif fold_order and cached >= 0 and cached < len(pool[0].fold_cindex):
        d_fold_cindex = pool[0].fold_cindex[cached].copy()
    elif fold_order:
        var n_cols = _cindex_columns(layout)
        d_fold_cindex = ctx.enqueue_create_buffer[DType.uint32](
            max(n_cols * doc_count, 1)
        )
        ctx.enqueue_function[fold_cindex_gather_kernel](
            cindex.unsafe_ptr(),
            d_doc_ids.unsafe_ptr(),
            d_fold_cindex.unsafe_ptr(),
            Int32(n_rows),
            Int32(doc_count),
            Int32(n_cols),
            grid_dim=max((n_cols * doc_count + 255) // 256, 1),
            block_dim=256,
        )
        if permutation_id >= 0 and cached < 0:
            pool[0].fold_cindex.append(d_fold_cindex.copy())
    else:
        d_fold_cindex = ctx.enqueue_create_buffer[DType.uint32](1)
    var d_observations: DeviceBuffer[DType.uint32]
    if sym_pooled_dummies:
        d_observations = pool[0].d_best_ids.copy()
    else:
        comptime if ORD_ALL:
            # the caller's scratch when it hands one, one cell when the
            # fold-order index never gathers (both only when `ord_wide`)
            if ord_wide and len(obs_scratch) > 0 and not fold_order:
                d_observations = obs_scratch[0].copy()
            elif ord_wide and fold_order:
                d_observations = ctx.enqueue_create_buffer[DType.uint32](1)
            else:
                d_observations = ctx.enqueue_create_buffer[DType.uint32](
                    doc_count
                )
        else:
            d_observations = ctx.enqueue_create_buffer[DType.uint32](doc_count)

    var structure = List[TBinarySplit]()

    # ================= DEVIATION 207 =================
    # ONE DRAIN PER TREE, NOT PER LEVEL -- the pointwise sibling of the
    # greedy family's DEVIATION 94, for the same price ledger: their
    # per-level `ReadOptimalSplit` is a ~5 us pinned read, this box's
    # drain is ~191 us plus a queue-empty bubble, and after DEVIATION 143
    # those `max_depth` waits were the arm's largest remaining host term
    # (PREP_BILL step 26: ~2-4 ms/tree). So the level loop below is
    # enqueued BLIND -- no host read anywhere in it. What made the
    # per-level read load-bearing, and what replaces each use:
    #
    # * the winner fold (`TakeBest` over blocks, then helpers) moves into
    #   `pw_fold_winner_kernel`, sequential, same nesting and tie rules;
    # * `score_before_split = best.score` becomes `d_score_before`,
    #   written by the pack kernel and loaded by the next level's score
    #   kernels (their host scalar, now a loop-carried device float);
    # * the `layout.features[fid]` / `one_hot[fid]` lookup becomes
    #   `d_feat_table`, and `split_subsets` consumes the packed
    #   descriptor (`split_subsets_from_desc`);
    # * the undefined-winner raise and the `HasSplit` stop move to the
    #   post-tree walk, which applies them IN LEVEL ORDER, so the first
    #   stop at level k discards levels k.. exactly as their loop would
    #   never have grown them. NOTHING AFTER THE LOOP READS `subsets`
    #   (the function returns the structure and the pool's next-tree
    #   reset rebuilds subset state from scratch), so unlike DEVIATION 94
    #   there is NO rollback: the blind extra levels' splits are simply
    #   discarded. A level that would have raised packs a well-formed
    #   (feature 0, bin 0) descriptor for the levels still in flight --
    #   see `pw_pack_winner_kernel` -- and the walk raises before reading
    #   anything a garbage level produced.
    # =================================================
    pool[0].d_score_before.enqueue_fill(Float32(0.0))

    # `auto& random = objective.GetRandom()` (`:15`), drawn from ONCE PER
    # LEVEL at the two `ComputeOptimalSplit` call sites (`:86`, `:104`).
    #
    # THIS WAS A REAL BUG AND IT WAS INVISIBLE. The level loop below used to
    # hand `seed` itself to every level, so every level of a tree drew the
    # SAME per-feature normal -- the noise would have been a fixed
    # per-feature offset for the whole tree instead of a fresh draw per
    # level. Nothing caught it because no caller ever passed a non-zero
    # `score_std_dev`, which is exactly CONTRIBUTING.md (Non-default paths): a branch nothing
    # reaches is a branch nothing checks.
    #
    # DEVIATION 139: theirs is one `TGpuAwareRandom` for the whole fit and
    # this one is re-seeded per tree from the caller's `seed`.
    var level_rand = TRandom(seed)

    # A ORD_HIST_FOLD_SKIP (trees_identical_switches.mojo): the fold
    # partitions' document counts in fold-id order (partition p of the fold
    # layout is fold id p: `write_fold_based_initial_bins` files it under
    # bin p, the fold bits); the fixed 8-bit histogram routes its small
    # leading ones to the small-fold kernel. Empty = no skip.
    var fold_part_sizes = List[Int]()

    for depth in range(max_depth):
        # their `Gather(groupedByBinObservations, observations,
        # subsets.Indices)` (`:67`). At identity observations the gather IS
        # `subsets.Indices`; DEVIATION 105.
        var docs = subsets.indices.copy()
        times.begin(ctx)
        if fold_count > 1 and not fold_order:
            launch_gather_with_mask_u32(
                ctx,
                d_observations,
                d_doc_ids,
                docs,
                doc_count,
                GATHER_NO_MASK,
            )
            docs = d_observations.copy()
        if level_driver and depth > 0:
            # every level from scratch: the parent's cells of a slot are
            # another column's after a mint. `reset_for_tree` is the zero
            # fill a from-scratch build needs (its writeback adds onto the
            # buffer) and puts the plan back at "build from scratch", which
            # `plan` then takes at this depth with every partition. The
            # host column zeroes and rebuilds the same levels.
            calcer.reset_for_tree(ctx)
        var dither_ids = Optional[MutPointer[UInt32, MutAnyOrigin]]()
        comptime if ORD_DOC_ID_STORAGE:
            if fold_order:dither_ids = d_doc_ids.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if len(std_scale_word) > 0:
            var scale_word = rebind[MutPointer[Float32, MutAnyOrigin]](
                std_scale_word[0].unsafe_ptr().unsafe_offset(1)
            )
            if use_fold_ci:
                calcer.submit_compute_dev(
                    ctx, subsets, d_fold_cindex, docs, doc_count, sm_count,
                    scale_word,
                    dither_ids=dither_ids,
                    fold_part_sizes=fold_part_sizes,
                )
            else:
                calcer.submit_compute_dev(
                    ctx, subsets, cindex, docs, doc_count, sm_count,
                    scale_word,
                    dither_ids=dither_ids,
                    fold_part_sizes=fold_part_sizes,
                )
        elif use_fold_ci:
            calcer.submit_compute(
                ctx, subsets, d_fold_cindex, docs, doc_count, sm_count,
                fixed_scale,
                dither_ids=dither_ids,
            )
        else:
            calcer.submit_compute(
                ctx, subsets, cindex, docs, doc_count, sm_count, fixed_scale,
                dither_ids=dither_ids,
            )
        times.end(ctx, "pw.hist")

        # ---- identity checkpoint: this depth's REDUCED histograms ----
        # One record per policy present, over the LIVE VIEW only
        # (`histogram_view_size`, the parts-outer prefix the scorer
        # reads); the allocation's tail holds deeper levels' stale cells
        # (identity_trace rule 3). OUTSIDE the timed regions, and each
        # record drains -- a traced run is not a timing (rule 4).
        if trace.enabled:
            for hi in range(len(calcer.helpers)):
                if calcer.helpers[hi].feature_count == 0:
                    continue
                var view = calcer.helpers[hi].hist_helper.histogram_view_size(
                    depth, calcer.helpers[hi].bin_feature_count
                )
                trace.record_device(
                    ctx,
                    tree_tag + ".depth" + _dd2(depth) + ".hist."
                    + policy_name(calcer.helpers[hi].policy),
                    calcer.helpers[hi].d_hist,
                    count=view,
                )

        var pstats = subsets.partition_stats.copy()
        if trace.enabled:
            # lane sm120-tree-identity: the level's partition table and its
            # (weight, sum, ...) stats, the score pass's inputs, at their
            # logical extent `1 << (fold_bits + depth)` parts.
            var n_parts = 1 << (Int(subsets.fold_bits) + depth)
            trace.record_device(
                ctx, tree_tag + ".depth" + _dd2(depth) + ".partitions",
                subsets.partitions, count=min(2 * n_parts, len(subsets.partitions)),
            )
            trace.record_device(
                ctx, tree_tag + ".depth" + _dd2(depth) + ".pstats",
                subsets.partition_stats,
                count=min(
                    PARTITION_STAT_STRIDE * n_parts, len(subsets.partition_stats)
                ),
            )
        times.begin(ctx)
        comptime if level_draws:
            if level_driver:
                # (lane w1074c) feature combinations: this level's
                # candidates (the slots its combinations sit in were minted
                # at the end of the level before), its one draw among them,
                # and its tables: one copy a policy, which the level's own
                # wait (the driver's gate read, below) settles before the
                # staging is written again. The live flags and the drawn row
                # are read where they stand (audit w1086b: each was copied
                # into a list a level)
                ref lv_fit = tree_ctr[0]
                lv_fit.level_draw[0].draw.level_slots(
                    lv_fit.n_base, lv_fit.max_depth,
                    len(lv_fit.persist_tensor), lv_fit.slot_live,
                )
                lv_fit.level_draw[0].draw.draw_level(depth)
                calcer.stage_level_row(
                    ctx, blocks, global_ids, lv_fit.level_draw[0].draw.row,
                    depth, max_depth,
                )
            # this level's tables: the candidates of the features it did
            # not draw are skipped by the launches below
            calcer.use_level(depth)
        comptime if size_reg:
            # (lane w1089g) this level's column weights into every helper's
            # own table: the tree's staged row with its winners so far read
            # off their records, or the one row the driver lays now, its marks
            # in it
            var size_row = depth * sized[0].n_columns
            var size_levels = depth
            # (a handle: the rows are written while the folds beside them are
            # read)
            var size_rows = sized[0].d_rows.copy()
            if level_driver:
                comptime if level_draws:
                    var size_drawn = tree_ctr[0].level_draw[0].draw.row.copy()
                    tree_ctr[0].stage_level_sizes(ctx, sized[0].folds, size_drawn, size_rows)
                else:
                    tree_ctr[0].stage_level_sizes(
                        ctx, sized[0].folds, sized[0].every_column, size_rows
                    )
                size_row = 0
                size_levels = 0
            for hi in range(len(calcer.helpers)):  # small-loop(helpers: policy helpers, at most three): one launch each
                if calcer.helpers[hi].feature_count == 0:
                    continue
                ctx.enqueue_function[size_fold_weights_kernel](
                    pool[0].d_winners_ids.unsafe_ptr(),
                    Int32(size_levels),
                    sized[0].d_keys.unsafe_ptr(),
                    size_rows.unsafe_ptr().unsafe_offset(size_row),
                    Int32(sized[0].n_columns),
                    calcer.helpers[hi].d_cat_w.unsafe_ptr(),
                    grid_dim=((sized[0].n_columns + SIZE_REG_BLOCK - 1) // SIZE_REG_BLOCK, 1, 1),
                    block_dim=(SIZE_REG_BLOCK, 1, 1),
                )
        comptime if monotone:
            # (lane w1089g) every candidate under the projection: the level's
            # order of the leaves, then a launch a helper in place of the plain
            # ones below, with their seeds (one draw a helper) and noise word
            iso_fold[0].order_level(ctx, pool[0].d_winners_ids, depth)
            var iso_rand = TRandom(level_rand.next_uniform_l())
            for hi in range(len(calcer.helpers)):  # small-loop(helpers: policy helpers, at most three): one launch each
                var iso_seed = iso_rand.next_uniform_l()
                if calcer.helpers[hi].feature_count == 0:
                    continue
                if len(std_scale_word) == 0:
                    var iso_scale_word = calcer.helpers[hi].h_scale_staged
                    calcer.helpers[hi]._stage_words(iso_scale_word, score_std_dev)
                var iso_std = calcer.helpers[hi].d_std_word.copy()
                if len(std_scale_word) > 0:
                    iso_std = std_scale_word[0].copy()
                iso_fold[0].score_level(
                    ctx, calcer.helpers[hi], pstats, 1 << depth, fold_count,
                    1 << Int(subsets.fold_bits), pool[0].d_score_before,
                    score_function, l2_leaf_reg,
                    rebind[MutPointer[Float32, MutAnyOrigin]](iso_std.unsafe_ptr()),
                    iso_seed,
                )
                _ = iso_std^  # (a handle; the word is the helper's or the fit's)
        else:
            if len(std_scale_word) > 0:
                calcer.compute_optimal_split_dev_std(
                    ctx,
                    pstats,
                    1 << depth,
                    pool[0].d_score_before,
                    score_function,
                    l2_leaf_reg,
                    rebind[MutPointer[Float32, MutAnyOrigin]](
                        std_scale_word[0].unsafe_ptr()
                    ),
                    level_rand.next_uniform_l(),
                )
            else:
                calcer.compute_optimal_split_dev(
                    ctx,
                    pstats,
                    1 << depth,
                    pool[0].d_score_before,
                    score_function,
                    l2_leaf_reg,
                    score_std_dev,
                    level_rand.next_uniform_l(),
                    dim_count,
                    pinned_class,
                )
        times.end(ctx, "pw.score")

        # their fold (`:113-120`) and the record's consumption, on the
        # device (DEVIATION 207); the raise and the `HasSplit` stop are in
        # the post-tree walk below
        # DEVIATION 3111: with the fused level the winner fold, the pack
        # and the bin update are ONE launch, enqueued below where the bin
        # update stood (`pw_resolve_pack_bins_kernel`).
        var live_helpers = 0
        for hi in range(len(calcer.helpers)):  # small-loop(helpers: policy helpers, at most three): counts live helpers for the dispatch
            if calcer.helpers[hi].feature_count != 0:
                live_helpers += 1
        var fused_pw = PW_FUSED_SEARCH and live_helpers <= 3
        if not fused_pw:
            times.begin(ctx)
            calcer.resolve_optimal_split(
                ctx, pool[0].d_best_ids, pool[0].d_best_scores
            )
            launch_pw_pack_winner(
                ctx,
                pool[0].d_best_ids,
                pool[0].d_best_scores,
                depth,
                pool[0].d_winners_ids,
                pool[0].d_winners_scores,
                pool[0].d_score_before,
                pool[0].d_feat_table,
                len(layout.features),
                pool[0].d_split_desc,
            )
            times.end(ctx, "pw.winner")

        # their `Split(target, docBins, observationIndices, &subsets)`
        # (`oblivious_tree_structure_searcher.cpp:275-278`) -- the SAME
        # gathered array the histograms just read, because
        # `UpdateBinFromCompressedIndex` indexes the compressed index by
        # `docsForBins[i]` and not by `i`.
        var docs2 = d_observations.copy() if (
            fold_count > 1 and not fold_order
        ) else subsets.indices.copy()
        # `TCFeature::Offset` is an ELEMENT offset into the compressed
        # index and this tree's layout stores it as a COLUMN index strided
        # by `n_rows`; the conversion lives in `d_feat_table`'s build now
        # (`PointwiseTreeWorkspace.__init__`), where its history -- the raw
        # column reading column 0's bits and stopping every tree at depth
        # 1 -- is the reason the table stores `offset * n_rows`.
        times.begin(ctx)
        if fused_pw:
            comptime if PW_FUSED_SEARCH:
                var bin_depth = subsets.current_depth + subsets.fold_bits
                if Int(bin_depth) >= 32:
                    raise Error(
                        String("Split at depth ") + String(bin_depth)
                        + " would write bit " + String(bin_depth)
                        + " of a 32-bit bin index; the depth plus the fold bits must stay"
                        " below 32 (an internal error; please report it)"
                    )
                # the live helpers in calcer order, the fold order of
                # `resolve_optimal_split`; an absent slot folds 0 records
                var r_ids = List[MutPointer[UInt32, MutAnyOrigin]]()
                var r_scores = List[MutPointer[Float32, MutAnyOrigin]]()
                var r_n = List[Int]()
                for hi in range(len(calcer.helpers)):  # small-loop(helpers: policy helpers, at most three): result pointer launch arguments per helper
                    if calcer.helpers[hi].feature_count == 0:
                        continue
                    r_ids.append(
                        rebind[MutPointer[UInt32, MutAnyOrigin]](
                            calcer.helpers[hi].d_result_ids.unsafe_ptr()
                        )
                    )
                    r_scores.append(
                        rebind[MutPointer[Float32, MutAnyOrigin]](
                            calcer.helpers[hi].d_result_scores.unsafe_ptr()
                        )
                    )
                    r_n.append(calcer.helpers[hi].result_blocks)
                var pad_ids = rebind[MutPointer[UInt32, MutAnyOrigin]](
                    pool[0].d_best_ids.unsafe_ptr()
                )
                var pad_scores = rebind[MutPointer[Float32, MutAnyOrigin]](
                    pool[0].d_best_scores.unsafe_ptr()
                )
                while len(r_n) < 3:
                    r_ids.append(pad_ids)
                    r_scores.append(pad_scores)
                    r_n.append(0)
                var split_ci = rebind[MutPointer[UInt32, MutAnyOrigin]](
                    cindex.unsafe_ptr()
                )
                if use_fold_ci:
                    split_ci = rebind[MutPointer[UInt32, MutAnyOrigin]](
                        d_fold_cindex.unsafe_ptr()
                    )
                var num_blocks = (
                    subsets.doc_count + PW_SPLIT_BLOCK_SIZE - 1
                ) // PW_SPLIT_BLOCK_SIZE
                if num_blocks > PW_SPLIT_MAX_BLOCKS:
                    num_blocks = PW_SPLIT_MAX_BLOCKS
                if num_blocks < 1:
                    # the pack still runs on an empty doc list
                    num_blocks = 1
                ctx.enqueue_function[pw_resolve_pack_bins_kernel](
                    r_ids[0], r_scores[0], Int32(r_n[0]),
                    r_ids[1], r_scores[1], Int32(r_n[1]),
                    r_ids[2], r_scores[2], Int32(r_n[2]),
                    pad_ids, pad_scores,
                    Int32(depth),
                    pool[0].d_winners_ids.unsafe_ptr(),
                    pool[0].d_winners_scores.unsafe_ptr(),
                    pool[0].d_score_before.unsafe_ptr(),
                    pool[0].d_feat_table.unsafe_ptr(),
                    Int32(len(layout.features)),
                    pool[0].d_split_desc.unsafe_ptr(),
                    split_ci,
                    docs2.unsafe_ptr(),
                    Int32(subsets.doc_count),
                    UInt32(bin_depth),
                    subsets.bins.unsafe_ptr(),
                    grid_dim=(num_blocks, 1, 1),
                    block_dim=(PW_SPLIT_BLOCK_SIZE, 1, 1),
                )
        if use_fold_ci:
            split_subsets_from_desc(
                ctx,
                target,
                d_fold_cindex,
                docs2,
                pool[0].d_split_desc,
                subsets,
                bins_done=fused_pw,
            )
        else:
            split_subsets_from_desc(
                ctx,
                target,
                cindex,
                docs2,
                pool[0].d_split_desc,
                subsets,
                bins_done=fused_pw,
            )
        times.end(ctx, "pw.split")
        if trace.enabled:
            # lane sm120-tree-identity: the level's winner (feature, bin)
            # and the per-row bins / order the split wrote.
            trace.record_device(
                ctx, tree_tag + ".depth" + _dd2(depth) + ".winner",
                pool[0].d_winners_ids, count=2 * max_depth,
            )
            trace.record_device(
                ctx, tree_tag + ".depth" + _dd2(depth) + ".bins",
                subsets.bins, count=min(subsets.doc_count, len(subsets.bins)),
            )
            trace.record_device(
                ctx, tree_tag + ".depth" + _dd2(depth) + ".indices",
                subsets.indices, count=min(subsets.doc_count, len(subsets.indices)),
            )

        if level_driver:
            # ---- THE LEVEL DRIVER: this level's gates, read home -------
            # The walk over levels 0..depth (earlier winners already name
            # their persist columns), then the one drain of the level. The
            # partition above already ran on the winner; when the level is
            # not kept the tree ends here and nothing reads the subsets
            # again (the next tree resets them), as in the blind loop.
            times.begin(ctx)
            tree_op_gate_walk(
                ctx, pool[0].d_gate_open, pool[0].d_winners_ids,
                pool[0].d_feat_table, depth + 1, pool[0].d_structure,
            )
            ctx.enqueue_copy(
                dst_buf=pool[0].h_structure, src_buf=pool[0].d_structure
            )
            # (audit w1086ba) this wait also settles the level's queued copy of
            # its drawn tables (`stage_level_row`), whose host words the next
            # level writes: every way on to a next level passes it
            ctx.synchronize()
            times.end(ctx, "pw.drain")
            var hl = pool[0].h_structure.unsafe_ptr()
            var level_status = Int(hl.unsafe_load(TREE_STRUCT_STATUS))
            if level_status > 0:
                raise Error(
                    "best split is undefined at depth "
                    + String(level_status - 1)
                    + ": every candidate scored non-finite. Theirs raises the"
                    " same way (`:122`)."
                )
            if Int(hl.unsafe_load(TREE_STRUCT_DEPTH)) < depth + 1:
                # `HasSplit`: the level repeats a split of the tree
                break
            var level_at = TREE_STRUCT_SPLITS + TREE_STRUCT_SPLIT_WORDS * depth
            var raw_feature = hl.unsafe_load(level_at)
            structure.append(
                TBinarySplit(
                    raw_feature,
                    hl.unsafe_load(level_at + 1),
                    hl.unsafe_load(level_at + 2),
                )
            )
            if not tree_ctr[0].take_winner(ctx, tree_p, tree_cindexes, structure):
                # the winner sits on a slot that holds no column: no split
                _ = structure.pop()
                break
            var kept_feature = structure[depth].feature_id
            comptime if size_reg:
                # a single feature's statistic scores at 1 at the tree's
                # later levels; a combination's mark is its persist slot's
                tree_ctr[0].size_state[0].mark_level(Int(kept_feature))
            if kept_feature != raw_feature:
                # a won candidate slot: later levels' repeat test compares
                # against the persist column it became
                ctx.enqueue_function[winner_feature_store_kernel](  # small-launch(one thread, one word): the level's winner record
                    pool[0].d_winners_ids.unsafe_ptr(),
                    Int32(2 * depth),
                    UInt32(Int(kept_feature)),
                    grid_dim=(1, 1, 1),
                    block_dim=(1, 1, 1),
                )
            if depth + 1 < max_depth:
                tree_ctr[0].mint_level[size_reg](ctx, tree_p, cindex)
                if fold_order:
                    # the slots just written, into the fold-order index:
                    # one launch over every column
                    var n_cols_re = _cindex_columns(layout)
                    ctx.enqueue_function[fold_cindex_gather_kernel](
                        cindex.unsafe_ptr(),
                        d_doc_ids.unsafe_ptr(),
                        d_fold_cindex.unsafe_ptr(),
                        Int32(n_rows),
                        Int32(doc_count),
                        Int32(n_cols_re),
                        grid_dim=max((n_cols_re * doc_count + 255) // 256, 1),
                        block_dim=256,
                    )
            tree_ctr[0].learn_changed = False

    comptime if level_draws:
        # every helper's own table back (the launches queued above hold the
        # levels' rows, which the calcer keeps)
        calcer.end_levels()
    if level_driver:
        # every level was drained and gated above; the queue may still hold
        # the last winner's slot writes, which read buffers the fit owns
        tree_ctr[0].end_tree()
        comptime if size_reg:
            # the tree's splits, used from the next tree on
            _ = tree_ctr[0].size_state[0].mark_columns(_split_columns(structure))
        _ = d_doc_ids^
        _ = d_observations^
        return structure^

    # ---- THE ONE DRAIN OF THE TREE (DEVIATION 207) -------------------
    # Their per-level `ReadOptimalSplit`, folded into one: the winner
    # records hold every level; the gates (below) walk them on the device
    # and the structure record rides home behind everything the loop
    # enqueued.
    #
    # ============ THE GATES, POST-TREE ================================
    # The host loop applied these BEFORE each split; the walk applies them
    # in LEVEL ORDER, so the first stop at level k discards levels k..
    # exactly as the loop would never have grown them, and the returned
    # structure is unchanged record for record. Lane t1-tree-builder-ops:
    # the walk is the device op TREE_OP_GATE_WALK
    # (`tree_gate_walk_kernel`, the host loop that stood here statement for
    # statement; integer work, so the same structure on every column). The
    # host keeps only the copy into `TBinarySplit`s and the raise.
    #
    # `split_type`, and the constants are NOT in the order the names
    # suggest: `BIN_SPLIT_TAKE_BIN` is 0 and `BIN_SPLIT_TAKE_GREATER`
    # is 1 (`oblivious_model.mojo:36-37`). Writing `1 if one_hot else
    # 0` makes every ORDINARY feature an equality test, which still
    # grows a well-formed tree of the right depth with the right
    # splits and partitions the rows completely differently -- 8
    # non-empty leaves instead of 12. That is how this was found:
    # identical structure, different leaf values. The kernel writes
    # TAKE_BIN for a one-hot feature (word 3 of `d_feat_table`, the same
    # `one_hot[fid]` guard) and TAKE_GREATER otherwise.
    times.begin(ctx)
    if enqueue_only:
        # TREE_OP_SEARCH: the walk behind the loop's gate, nothing drained.
        # The level launches above are round-local (subsets, histograms,
        # winner slots); the structure record is the round's output.
        var g = gate.value().copy() if gate else pool[0].d_gate_open.copy()
        tree_op_gate_walk(
            ctx, g, pool[0].d_winners_ids,
            pool[0].d_feat_table, max_depth, pool[0].d_structure,
        )
        times.end(ctx, "pw.walk")
        return structure^
    tree_op_gate_walk(
        ctx, pool[0].d_gate_open, pool[0].d_winners_ids,
        pool[0].d_feat_table, max_depth, pool[0].d_structure,
    )
    ctx.enqueue_copy(
        dst_buf=pool[0].h_structure, src_buf=pool[0].d_structure
    )
    if trace.enabled:
        # the winner records feed only the identity checkpoint now
        ctx.enqueue_copy(
            dst_buf=pool[0].h_winners_ids, src_buf=pool[0].d_winners_ids
        )
        ctx.enqueue_copy(
            dst_buf=pool[0].h_winners_scores,
            src_buf=pool[0].d_winners_scores,
        )
    # TOMBSTONE: MOJOLEARN_SYM_REUSE_PARTITION (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (the final
    # partition's records on this drain); code recoverable at b639a2bd2.
    # (audit w1086ba) under `level_draws` this drain also settles the tree's
    # queued copy of its drawn tables (`stage_level_draws`), whose host words
    # the next tree writes; `enqueue_only`, which returns without it, is
    # refused for a fit that draws
    ctx.synchronize()
    _ = d_fold_cindex^  # past the drain: the last level's launches read all three (lane w697c)
    _ = d_doc_ids^
    _ = d_observations^
    times.end(ctx, "pw.drain")

    # ---- identity checkpoint: the tree's winner records --------------
    # Every level's (feature, bin) and score pair, exactly as the one
    # drain brought them home; hashed from the HOST copies, so this adds
    # no device traffic of its own.
    if trace.enabled:
        trace.record_host(
            tree_tag + ".winners.ids",
            pool[0].h_winners_ids.unsafe_ptr(),
            2 * max_depth,
        )
        trace.record_host(
            tree_tag + ".winners.scores",
            pool[0].h_winners_scores.unsafe_ptr(),
            2 * max_depth,
        )

    var hs = pool[0].h_structure.unsafe_ptr()
    var status = Int(hs.unsafe_load(TREE_STRUCT_STATUS))
    if status > 0:
        raise Error(
            "best split is undefined at depth "
            + String(status - 1)
            + ": every candidate scored non-finite. Theirs raises the"
            " same way (`:122`)."
        )
    var kept = Int(hs.unsafe_load(TREE_STRUCT_DEPTH))
    for k in range(kept):  # small-loop(kept: tree levels, at most 16): the device structure record becomes the split list
        var at = TREE_STRUCT_SPLITS + TREE_STRUCT_SPLIT_WORDS * k
        structure.append(
            TBinarySplit(
                hs.unsafe_load(at),
                hs.unsafe_load(at + 1),
                hs.unsafe_load(at + 2),
            )
        )
    comptime if size_reg:
        # the levels the gates kept, used from the next tree on
        _ = sized[0].state[0].mark_columns(_split_columns(structure))

    return structure^


def fit_oblivious_tree_structure(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    n_rows: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    var weights: DeviceBuffer[DType.float32],
    var weighted_target: DeviceBuffer[DType.float32],
    sm_count: Int,
    fixed_scale: Float32,
    score_function: Int,
    mut pool: List[PointwiseTreeWorkspace],
    l2_leaf_reg: Float32 = Float32(3.0),
    score_std_dev: Float32 = Float32(0.0),
    seed: UInt64 = 0,
    one_hot: List[Bool] = List[Bool](),
    bootstrapped_observations: Bool = False,
    folds: List[TFold] = List[TFold](),
    permutation: List[UInt32] = List[UInt32](),
    device_plan: DevicePlan = plan_for_single(),
) raises -> List[TBinarySplit]:
    """The un-instrumented entry: the exact pre-instrumentation signature,
    forwarding to `fit_oblivious_tree_structure_traced` with BOTH
    instruments off.

    The `StageTimes` is FORCE-DISABLED rather than env-constructed on
    purpose: an env-enabled timer here would pay a drain per stage per
    level for a table nobody reports (the fit-level table lives with the
    boosting loop, which calls the traced entry directly). Same for the
    trace: a per-tree `IdentityTrace()` would restart `seq` at 0 in a
    shared trace file and break the format's monotonic-seq contract.
    """
    var no_trace = IdentityTrace.disabled()
    var no_times = StageTimes()
    no_times.enabled = False
    return fit_oblivious_tree_structure_traced(
        ctx, layout, n_rows, max_depth, cindex,
        weights^, weighted_target^,
        sm_count, fixed_scale, score_function, pool,
        no_trace, no_times, String("tree"),
        l2_leaf_reg,
        score_std_dev=score_std_dev,
        seed=seed,
        one_hot=one_hot,
        bootstrapped_observations=bootstrapped_observations,
        folds=folds,
        permutation=permutation,
        device_plan=device_plan,
    )


def split_stat_planes(
    ctx: DeviceContext,
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
) raises -> Tuple[
    DeviceBuffer[DType.float32], DeviceBuffer[DType.float32]
]:
    """Two columns of one buffer into two buffers, because they have to be.

    NO CATBOOST COUNTERPART -- the reference's `TL2Target` is already two separate
    `TCudaBuffer<float>` and no split is needed. It exists because THIS tree
    carries the weak target as one two-plane buffer everywhere else
    (`greedy_search_helper`'s `stats`, plane 0 the weight and plane 1 the
    gradient), and the pointwise kernels cannot take two views of one
    buffer: they declare `target` and `weight` on independent origins and
    Mojo refuses the aliasing at `enqueue_function` itself (DEVIATION 97.2,
    `CONTRIBUTING.md`).

    So this is a BRIDGE between two internal conventions, not an implementation of
    anything. It cost a full round trip through HOST memory when it was
    written -- `enqueue_copy` has no device-to-device form taking a source
    pointer -- which at 800k rows was 6.4 MB down and back per tree plus
    TWO drains the greedy arm never makes. `split_planes_f32_kernel` is
    the repair: the same split as one device launch, no host copy, no
    drain. What remains is two `n_rows` allocations per tree, which the
    pool does not yet own because `TL2Target` CONSUMES these buffers.

    It all disappears the moment the boosting loop carries the weak
    target as two buffers throughout, which is the right fix and is not
    attempted here because `stats` is read by the greedy searcher, the
    estimator and the bootstrap.
    """
    var w = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var t = ctx.enqueue_create_buffer[DType.float32](n_rows)
    launch_split_planes_f32(ctx, w, t, stats, n_rows, n_rows)
    return (w^, t^)


def dims_planes_kernel(
    stats: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    dims_in: Int32,
    w_dst: MutPointer[Float32, MutAnyOrigin],
    t_dst: MutPointer[Float32, MutAnyOrigin],
):
    """`dims_stat_planes`' copy: position `k < dims * n_rows` takes the
    weight of row `k % n_rows` (plane 0) and the gradient at
    `stats[n_rows + k]` (plane `1 + k / n_rows`, row `k % n_rows`, the
    planes end to end). Row-parallel, a pure copy."""
    var n_rows = Int(n_rows_in)
    var total = n_rows * Int(dims_in)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k < total:
        w_dst.unsafe_store(k, stats.unsafe_load(k % n_rows))
        t_dst.unsafe_store(k, stats.unsafe_load(n_rows + k))


def dims_stat_planes(
    ctx: DeviceContext,
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
    dims: Int,
) raises -> Tuple[
    DeviceBuffer[DType.float32], DeviceBuffer[DType.float32]
]:
    """`split_stat_planes` for a multi-output weak target (lane
    gbdt-pw-multiclass, 2026-11-23): the searcher's two buffers of
    `dims * n_rows` positions, dimension d's documents at
    `[d * n_rows, (d + 1) * n_rows)` -- the weight plane once per dimension
    and the `dims` gradient planes of `stats` (planes 1..dims) end to end.
    One launch; the CPU column's twin is `_dims_planes`
    (gbdt/host/gbdt_oracle_multiclass.mojo). Two allocations per tree, as
    `split_stat_planes` (`TL2Target` consumes them)."""
    var total = dims * n_rows
    var w = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var t = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    if total > 0:
        ctx.enqueue_function[dims_planes_kernel](
            stats.unsafe_ptr(), Int32(n_rows), Int32(dims),
            w.unsafe_ptr(), t.unsafe_ptr(),
            grid_dim=((total + 255) // 256, 1, 1), block_dim=(256, 1, 1),
        )
    return (w^, t^)


def dims_search_folds(n_rows: Int, dims: Int) -> List[TFold]:
    """The fold list that puts a multi-output target's dimensions on the
    searcher's fold axis: `dims` folds, each estimating on every row
    (`[0, n_rows)`) with an empty quality slice. `plan_fold_layout` turns it
    into `2 * dims` partitions (learn d = dimension d's rows at
    `[d * n_rows, (d + 1) * n_rows)`, test d empty), `MakeDocIndices` into
    the row ids `0..n_rows` once per dimension. The CPU column builds the
    same layout (`_dims_fold_shape`)."""
    var folds = List[TFold]()
    for _ in range(dims):  # small-loop(dims: the loss's approx dimensions, once per fit)
        folds.append(TFold(TSlice(0, n_rows), TSlice(n_rows, n_rows)))
    return folds^
