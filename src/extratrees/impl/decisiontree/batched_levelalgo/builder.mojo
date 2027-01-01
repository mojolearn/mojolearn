# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ExtraTrees host control plane and device drivers for breadth-first and best-first tree growth, implemented from pinned cuML and sklearn implementations."""

# TOMBSTONE: MOJOLEARN_TREES_T11_LEVELS, MOJOLEARN_TREES_T14_EXACT, MOJOLEARN_TREES_T12_BYTES, MOJOLEARN_TREES_T13_BYTES (T11/T14_EXACT folded to their constants here; T12/T13 byte budgets read their default constants) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T11_LEVELS.expdel2-40-trees.patch; experiments/removed/MOJOLEARN_TREES_T14_EXACT.expdel2-40-trees.patch; experiments/removed/MOJOLEARN_TREES_T12_BYTES.expdel2-40-trees.patch; experiments/removed/MOJOLEARN_TREES_T13_BYTES.expdel2-40-trees.patch
from std.memory import bitcast, unsafe_memcpy

from ensemble.instruments import StageTimes

from extratrees.impl.decisiontree.decisiontree import (
    CRITERION_END,
    CRITERION_ENTROPY,
    CRITERION_GAMMA,
    CRITERION_GINI,
    CRITERION_MSE,
    CRITERION_INVERSE_GAUSSIAN,
    CRITERION_POISSON,
    DecisionTreeParams,
    validity_check,
)
from extratrees.impl.decisiontree.flatnode import (
    SparseTreeNode,
    TreeMetaDataNode,
)
from extratrees.impl.decisiontree.batched_levelalgo.dataset import Dataset
from extratrees.impl.decisiontree.batched_levelalgo.objectives import (
    AggregateBin,
    CountBin,
    EntropyObjectiveFunction,
    GiniObjectiveFunction,
    MSEObjectiveFunction,
    equal_side_means,
    regression_deviance_gain,
)
from extratrees.impl.decisiontree.batched_levelalgo.split import Split
from extratrees.impl.decisiontree.batched_levelalgo.kernels.builder_kernels import (
    FeatureSamplerPlan,
    InstanceRange,
    NodeWorkItem,
    SAMPLE_ALGO_L,
    WorkloadInfo,
    plan_feature_sampling,
    sample_features,
    sample_features_device,
    sample_features_pertree,
    sampler_report_len,
    sampler_scratch_len,
    split_not_valid,
)
from extratrees.impl.decisiontree.batched_levelalgo.kernels.builder_kernels_impl import (
    node_feature_range_decode_kernel,
    node_feature_is_constant,
    range_key,
    node_nonconstant_flag_kernel,
    FeatureRange,
    WorkloadPlan,
    node_feature_min_max,
    LEAF_MAX_OUT_DEFAULT,
    PARTITION_UNVISITED,
    SCORE_STATUS_SCORED,
    PHASE_SETUP_TPB,
    SEARCH_ROWS_PER_THREAD,
    build_workload_info,
    float_gain_key,
    node_feature_score_host,
    ScoredCandidate,
    leaf_kernel,
    leaf_weighted_kernel,
    tree_weight_plane,
    leaf_weighted_reg_kernel,
    node_split_kernel,
    node_feature_range_kernel,
    node_feature_range_tiled_kernel,
    et_snap_code,
    ET_QSTRIDE,
    node_feature_score_reg_tiled_kernel,
    node_feature_score_finalize_kernel,
    node_feature_score_finalize_weighted_kernel,
    node_feature_score_finalize_weighted_reg_kernel,
    node_feature_score_kernel,
    node_feature_score_weighted_kernel,
    node_feature_score_weighted_reg_kernel,
    partition_samples,
    phase_setup_a_kernel,
    phase_setup_b_kernel,
    # lane trees-multi2: the multi-output classifier's passes
    node_feature_score_multi_kernel,
    node_feature_score_finalize_multi_kernel,
    leaf_multi_kernel,
    leaf_multi_weighted_kernel,
    classification_key_shift_multi,
    # audit trees-multi2: the multi-output regressor's passes
    node_feature_score_multi_reg_kernel,
    node_feature_score_finalize_multi_reg_kernel,
    leaf_multi_reg_kernel,
    leaf_multi_reg_weighted_kernel,
    target_moment_term,  # lane w702: a multi-output leaf's second moment, the device leaf's body
)
from std.time import perf_counter_ns
from ensemble.forest_multi_output import MULTI_OUTPUT_PLANES_MAX

from xtrees.common.device_liveness import assert_device_alive
from core.identity_trace import IdentityTrace
from extratrees.checks.rescue import rescue_key, rescue_pick
from extratrees.impl.decisiontree.flatnode import SparseTreeNode
from extratrees.impl.decisiontree.batched_levelalgo.kernels.partition_multiblock import (
    partition_count_kernel,
    partition_scan_kernel,
    partition_scatter_kernel,
    partition_writeback_kernel,
)
# (lane w1101b) MISSING VALUES in the random-threshold builder (missing_draw.mojo has the rule): the three launches
# only a fit whose X holds a NaN makes, and the stored side of a node
from extratrees.impl.decisiontree.batched_levelalgo.kernels.et_missing_kernels import (
    ET_MISSING_TPB,
    et_missing_mark_kernel,
    et_missing_seen_kernel,
    et_missing_unmark_kernel,
)
from extratrees.impl.decisiontree.batched_levelalgo.missing_draw import et_missing_side
from ensemble.missing_side import missing_is
from extratrees.impl.decisiontree.batched_levelalgo.kernels.et_loop_kernels import (
    ETL_HDR_WORDS,
    ETL_H_CUR,
    ETL_H_GCOUNT,
    ETL_H_NODES,
    ETL_H_NSUB,
    ETL_H_OVERFLOW,
    ETL_H_PART_MISMATCH,
    ETL_H_POPS,
    ETL_H_ROWS,
    ETL_H_STAT_NODES,
    ETL_H_STAT_RESCUED,
    ETL_H_STAT_RETRY,
    ETL_META_INTS,
    ETL_SHARED_FITS,
    ETL_STAT_INTS,
    ETL_ST_DEPTH,
    ETL_ST_FRONT,
    ETL_ST_LEAVES,
    ETL_ST_NODES,
    ETL_TPB,
    etl_copy_splits_kernel,
    etl_dummy_item,
    etl_init_kernel,
    etl_map_kernel,
    etl_merge_kernel,
    etl_retry_kernel,
    etl_scatter_kernel,
    etl_stage_kernel,
    etl_tree_base_kernel,
)
from extratrees.impl.decisiontree.batched_levelalgo.split import (
    ExactKey,
    SplitExact,
    split_reduce_kernel,
    split_tie_count_kernel,
    split_tie_salt_for,
)
from ensemble.monotonic_cst import mono_child_bounds, mono_clip, mono_highest, mono_lowest  # lane w707
from extratrees.impl.decisiontree.batched_levelalgo.mono_cell import et_mono_middle, et_mono_ok, et_mono_values
from extratrees.impl.decisiontree.batched_levelalgo.mono_device import (
    ET_MONO_TPB,
    ET_MONO_WORDS,
    EtMonoDevice,
    et_mono_expand,
    et_mono_filter_kernel,
    et_mono_middle_kernel,
    et_mono_roots_kernel,
    et_mono_save_kernel,
    et_mono_scatter_kernel,
    et_mono_stage_kernel,
)
from ensemble.pcg_body import PCGenerator
from extratrees.checks.pcg_rng import key_for
from extratrees.checks.pcg_rng import uniform_int_u32
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu import WARP_SIZE, block_dim, block_idx, grid_dim, thread_idx
from std.math import ceildiv, fma
from std.atomic import Atomic
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys.compile import is_defined
from std.sys.info import size_of
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_room import device_room
from core.fold_x_device import fold_x_fill, fold_x_fill_i32
# lane fast-trees (2026-12-02): `fast` NVIDIA/AMD default (fast-only file; False in identical)
from extratrees.impl.decisiontree.batched_levelalgo.fast_pass_switches import FAST_ET_TILED_SEARCH

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_mul,
)
from ensemble.best_first import (
    BestFirstHeap,
    BestFirstRecord,
    bestfirst_before,
    frontier_key,
)
from core.philox import launch_uniform_int
from xtrees.common.label_bounds_host import weighted_label
from xtrees.common.weight_scan_device import device_label_bounds, device_scan_weights, weighted_labels_kernel
from xtrees.common.weight_compact_device import (
    device_gather_rows,
    device_gather_rows_colmajor,
    device_nonzero_weight_rows,
)
from extratrees.checks.fixed_point import choose_scale_drawn
from ensemble.decisiontree.batched_levelalgo.quantiles import compute_quantiles, QuantileResult
# lane fast-4-trees (2026-12-03): `fast` builds take their own fused quantile route (fast-only file). It is NOT
# imported at module scope: the import is function-local, inside the fast branch where it is called.
from extratrees.checks.pcg_rng import row_sample_seed


def max_nodes(max_depth: Int32) -> Int:
    """`builder.cuh:253-262`, including the reference's cliff.

    The reference: a dense tree's node count for depth < 13, and a FIXED 8191 above
    that -- which is `2^13 - 1`, the dense count for depth 12, not a bound on
    anything. It is a starting reservation, not a cap: their `sparsetree` is a
    `std::vector` and grows past it. Ours is a `List` and does the same, so the
    number is a hint here exactly as it is there.
    """
    if max_depth < 13:
        return (1 << Int(max_depth + 1)) - 1
    return 8191


# ==========================================================================
# DEVIATION BLOCK 466 -- BEST-FIRST GROWTH: a SECOND GROWTH MODE, selected by
# sklearn's `max_leaf_nodes`, beside cuML's depth-wise default.
#
# THEIRS (sklearn, `_tree.pyx:374-508`, `BestFirstTreeBuilder`). Passing
#   `max_leaf_nodes` does not tighten a parameter, it selects a DIFFERENT
#   BUILDER. The frontier is a `vector[FrontierRecord]` kept as a heap
#   (`push_heap` / `pop_heap` around `_compare_records`, `:359-363`), the
#   budget is spent ONE POP AT A TIME (`max_split_nodes` at `:424`,
#   decremented at `:503`), and a node is SEARCHED WHEN IT IS ADDED to the
#   frontier (`_add_split_node`, `:562`, called at `:439`, `:509`, `:531`)
#   because its own gain is what orders it.
# THEIRS (cuML, `builder.cuh:72-134`). A FIFO deque popped `max_batch_size`
#   at a time, searched in one launch, pushed. Every node at a level is
#   expanded; nothing is ranked against anything.
# OURS. BOTH, selected by one field. `params.max_leaf_nodes == -1` is
#   cuML's loop, byte for byte the code that was here before this block was
#   written; anything else runs the best-first loop below. There is no third
#   behaviour and no blending: `max_leaf_nodes` NEVER maps onto cuML's
#   `max_leaves`, which stays a separate field with a separate meaning
#   (a cap on the breadth-first frontier that reorders nothing). Both may be
#   set; the tighter binds.
# WHY NOT REFUSE, which is what this lane did until 2026-09-01. The refusal
#   argued that the two references grow different trees and that accepting
#   sklearn's name would be accepting cuML's algorithm under it. The first
#   half is true and the second half does not follow: the answer to two
#   references disagreeing is to implement the one whose NAME the caller
#   typed, which is what this block does.
#
# THE SHAPE, so the next reader does not have to re-derive it from the loop.
# A depth-wise cycle is: pop a FIFO batch, search it, partition it, push it.
# A best-first cycle is the SAME THREE DEVICE STEPS IN THE SAME ORDER over
# two different memberships:
#
#     1. SEARCH  the nodes admitted since the last cycle -- the children the
#                last cycle's expansions created, or the roots on cycle 0.
#     2. ADMIT   each searched node whose split is VALID onto its own tree's
#                priority queue, keyed by DEVIATION 467's improvement.
#     3. POP     the single best node of each in-flight tree, if that tree's
#                leaf budget is not spent.
#     4. PARTITION those popped nodes -- their splits were computed in an
#                earlier cycle and are still correct, because a node's rows
#                are permuted only by its OWN partition or an ANCESTOR's,
#                and neither has happened while it sat on the frontier.
#     5. EXPAND  each popped node into a split node plus two leaf children,
#                and hand the expandable children to the next cycle's step 1.
#
# So the launches are unchanged, the workspace is unchanged, the kernels are
# unchanged, and DEVIATION 211's cross-tree batching survives intact. What
# changes is who is in each batch, and that is DEVIATION 469's cost.
#
# WHAT IS NOT IMPLEMENTED FROM THEIR BUILDER, stated rather than left to be
# discovered. (a) Their frontier also carries records for nodes that are
# ALREADY leaves (`is_leaf = 1`, `improvement = 0.0`, `_tree.pyx:641-647`),
# popped later to be finalised. Ours does not, and the trees are the same:
# in this representation a node is CREATED as a leaf (`CreateLeafNode`) and
# only becomes a split node when it is expanded, so a leaf record on the
# frontier would pop, do nothing, and consume no budget -- their `is_leaf`
# arm at `:456-462` writes exactly the state ours never leaves. (b) Their
# `lower_bound` / `upper_bound` / `middle_value` members exist only for
# `monotonic_cst`, which is refused by name here (NOT_IMPLEMENTED.tsv).
# (c) Their `_add_split_node` computes the node VALUE at add time; this lane
# computes every leaf value in one launch at the end (`SetLeafPredictions`,
# DEVIATION 214) and that is unchanged.
#
# NOT LIFTED FROM THE LOSSGUIDE LANE, checked rather than assumed:
#   `gbdt/methods/greedy_subsets_searcher/greedy_search_helper_lossguide.mojo`
#   argmins over `TPointsSubsets` leaf scores on a HISTOGRAM tree, a
#   representation this histogram-free directory deliberately does not have.
#   It is a different learner's frontier, not a component.
# ==========================================================================


# ==========================================================================
# DEVIATION BLOCK 467 -- THE FRONTIER KEY is sklearn's `improvement`,
# reconstructed from cuML's gain rather than recomputed from impurities.
#
# THEIRS. `_compare_records` (`_tree.pyx:359-363`) orders on
#   `FrontierRecord.improvement`, which `_add_split_node` takes from
#   `SplitRecord.improvement`, which is
#   `Criterion.impurity_improvement` (`_criterion.pyx:165-199`):
#
#       (w_node / w_total) * (imp_parent - wR/w_node*imp_R - wL/w_node*imp_L)
#
#   The bracket is the node's own impurity DECREASE; the `w_node / w_total`
#   factor in front is what makes a big mediocre node outrank a small
#   excellent one, and it is therefore load bearing for the ORDER, not
#   cosmetic scaling.
# OURS. `Split.best_metric_val` is cuML's `GainPerSplit`, and this lane
#   already records (`objectives.mojo:61-72`) that cuML's gain IS that
#   bracket: `cuML_gain == parent_gini + sklearn_proxy / n`. So the whole
#   improvement is one multiply away from a number the reduction already
#   hands back, and the key is
#
#       key = ftz( identical_mul( ftz(count / total), ftz(gain) ) )
#
#   with `count` the node's row count and `total` the tree's sampled row
#   count -- `weighted_n_samples` with `sample_weight=None`. On a WEIGHTED fit
#   (sample or class weights) `count` and `total` are the node's and the
#   root's weight in `d_weights` units, as theirs are `weighted_n_node_samples`
#   and `weighted_n_samples` (ensemble/best_first.mojo, THE SIZE;
#   `et_bf_node_units_kernel` on the device, `train_tree_exact_bestfirst` on
#   the host).
# WHY NOT RECOMPUTE THEIR EXPRESSION TERM FOR TERM: it needs
#   `imp_parent`, `imp_left` and `imp_right` as three separate Float32s at
#   the host, and the device reduction publishes none of them -- it
#   publishes the winning candidate's gain and, for Gini, DEVIATION 145's
#   exact rational. Adding three impurity fields to the readback to
#   re-derive a quantity already in it would be three more seams to pin for
#   no change in the order.
# WHY NOT ORDER ON THE EXACT RATIONAL, which is what DEVIATION 144/145 do
#   INSIDE a node. Their key is `num/den` with `-n` dropped, and `-n` is
#   constant only WITHIN one node; across nodes it is not, and restoring it
#   plus the `count/total` factor puts denominators at `n_total * n^2`,
#   which is past what the Int128 cross-multiply survives at the row counts
#   DEVIATION 218 admits. The exact rational stays what it always was, the
#   WITHIN-NODE selector; the ACROSS-NODE order is this float. The
#   consequence is stated and gated rather than hidden: two nodes whose true
#   improvements differ can round to the same `key`, and DEVIATION 468 is
#   what decides those.
# THE PIN. Every operation is a pinned primitive -- `identical_div`,
#   `identical_mul`, `ftz` -- so the key is bit-identical on Apple, NVIDIA
#   and AMD under IDENTICAL, and so is `>` on it. It is computed on the
#   HOST, and that is exactly why the pins are not optional: the host is a
#   different CPU on each vendor's box, and a plain `a / b * c` there is as
#   free to differ as a kernel is.
# NO NaN CAN REACH IT: `GainPerSplit` clamps its result at zero
#   (`objectives.mojo:555-556`, DEVIATION 217), `count` and `total` are
#   positive integers, so `key >= +0.0` and the comparison is a total order
#   on the floats that occur.
# PRICE: `Float32(Int(count))` rounds above 2^24 rows. It rounds the same
#   way on every vendor (IEEE round-to-nearest on an integer conversion is
#   not implementation defined), so it costs ORDER RESOLUTION at huge row
#   counts, never identity.
# ==========================================================================


# ==========================================================================
# DEVIATION BLOCK 468 -- THE TIE RULE. A float key needs one, sklearn does
# not have one, and we cannot inherit the one it does not have.
#
# THEIRS. `_compare_records` is `left.improvement < right.improvement` and
#   nothing else, handed to `std::push_heap` / `std::pop_heap`. Equal
#   improvements are therefore separated by the HEAP'S LAYOUT -- by the
#   insertion history and the sift order of a particular libstdc++ -- which
#   is not a rule, is not documented, and is not reproducible across a
#   standard-library change. It is the same shape of non-order DEVIATION 133
#   already recorded for their `>` on candidate splits.
# OURS. A STRICT TOTAL ORDER on the record's own fields, so the heap's
#   layout cannot be observed:
#
#       pop first the record with the GREATER `key`;
#       on an equal `key`, the SMALLER `tree_id`;
#       on an equal `tree_id`, the SMALLER `idx` (node id).
#
#   `(tree_id, idx)` is UNIQUE across the whole frontier -- one queue per
#   tree, and a node id is allocated once -- so the relation never ties, and
#   any correct heap yields one and only one pop sequence.
# WHY SMALLER `idx` AND NOT LARGER. Node ids are allocated in expansion
#   order, so "smaller id" is "admitted earlier": among equals the frontier
#   degrades to FIFO, which is the depth-wise builder's own rule. That makes
#   the two modes AGREE on a fixture where every improvement is equal, which
#   is a checkable statement and is checked, and it avoids DEVIATION 463's
#   scar -- "greater colid wins" was a systematic bias toward high column
#   ids that was paid in accuracy on covtype, and "greater node id wins"
#   would be the same mistake one level up, a systematic bias toward the
#   RIGHT and DEEPER side of the tree.
# WHY `tree_id` IS IN THE KEY AT ALL when each tree has its own frontier and
#   the arm can never fire: because DEVIATION 211's batch spans trees, the
#   ORDER OF THE MERGED BATCH is `(tree_id, idx)`, and writing the tie rule
#   over the same pair means the batch order and the frontier order are one
#   statement rather than two that can drift.
# PRICE: on an exact `key` tie we expand a different node than sklearn
#   would. That is unavoidable -- sklearn expands whichever one its heap
#   happens to surface -- and it is the price of having a rule at all.
# GATED, and the gate is shown capable of failing:
#   the arm w1084ea_frontier_tie flips the third arm and the pop order must
#   move; w1084ea_frontier_fifo drops the key entirely and the tree must move.
# ==========================================================================


# ==========================================================================
# DEVIATION BLOCK 469 -- WHAT SEARCHING AT PUSH TIME COSTS. Stated in
# launches, because that is the currency this lane spends.
#
# DEPTH-WISE. One cycle covers a whole LEVEL of every in-flight tree. A
#   tree of depth d costs d cycles; the search batch is up to
#   `max_batch_size` nodes wide and, with DEVIATION 211, spans every tree in
#   the group.
# BEST-FIRST. One cycle expands AT MOST ONE NODE PER TREE, because the
#   choice of the second node depends on the first node's children being on
#   the frontier. A tree of L leaves costs L - 1 cycles. Per cycle the
#   PARTITION batch is at most `g` nodes (one per in-flight tree) and the
#   SEARCH batch is at most `2g` (the two children of each). `g` is the
#   group's tree count, so the batch width collapses from
#   `min(frontier, max_batch_size)` to `2g`.
# SO THE PRICE IS: (leaves - 1) / depth times as many cycles, each of them
#   `2g` nodes wide instead of up to `max_batch_size`. On a 100-tree forest
#   grown to 32 leaves that is 31 cycles of at most 200 nodes against about
#   6 cycles of up to 4096. DEVIATION 211 is what keeps this from being one
#   launch per node -- without the cross-tree batch, `g` would be 1 and a
#   best-first cycle would be a two-node launch. It is the reason this mode
#   is affordable here at all, and it is why `g` is CAPPED rather than
#   reduced: see the `max_batch_size / 2` clamp in the drivers.
# NO TIMING NUMBER IS ATTACHED TO ANY OF THIS AND NONE WILL BE UNTIL A
#   BENCH ARM MEASURES IT. The counts above are launch counts, which are
#   arithmetic; the seconds are not, and this lane has been wrong before
#   about which of the two it had.
# ONE MORE COST, in synchronizations rather than launches: the search batch
#   and the partition batch are DIFFERENT SETS in this mode, so `ws.h_items`
#   is re-staged between them on every cycle and DEVIATION 455's drain runs
#   every cycle rather than only on a rescue. Depth-wise pays it only when
#   DEVIATION 205's rescue fires.
# ==========================================================================


# The key `frontier_key`, the tie rule `bestfirst_before` and the heap are
# ONE BODY with the RandomForest / DecisionTree builder's best-first growth: ensemble/best_first.mojo (imported
# above; this module's importers keep reading the names from here).


@fieldwise_init
struct FrontierRecord(BestFirstRecord):
    """One searched, splittable node waiting to be expanded.

    `FrontierRecord` (`_tree.pyx:341-357`), minus the members this implementation does
    not have a use for -- see DEVIATION BLOCK 466's "what is not implemented".
    Theirs carries `start`/`end`/`pos` where ours carries the
    `NodeWorkItem`'s `InstanceRange` and the `Split`'s `n_left`, which are
    the same two numbers under different names.
    """

    var item: NodeWorkItem
    """The node, exactly as the search batch carried it."""

    var split: Split
    """Its split, found when it was ADMITTED. Still correct when it is
    popped: a node's rows are permuted only by its own partition or an
    ancestor's, and neither happens while it waits here."""

    var key: Float32
    """DEVIATION 467's improvement. The heap's first ordering arm."""

    var tree_id: Int32
    """The owning tree. DEVIATION 468's second arm, and DEVIATION 211's
    per-item tree id, which are deliberately the same field."""

    @always_inline
    def __init__(out self, *, copy: Self):
        """Metal: an inlined field-by-field copy (see `InstanceRange` in
        `kernels/builder_kernels.mojo`): the synthesized out-of-line copy
        crashes Apple's Metal compiler on a whole-record device load."""
        self.item = copy.item
        self.split = copy.split
        self.key = copy.key
        self.tree_id = copy.tree_id

    @always_inline
    def bf_key(self) -> Float32:
        return self.key

    @always_inline
    def bf_tree(self) -> Int32:
        return self.tree_id

    @always_inline
    def bf_node(self) -> Int:
        return Int(self.item.idx)


struct NodeQueue[dtype: DType](Movable):
    """Manages the iterative batched-level building of nodes on the host.

    `builder.cuh:44-135`. Their `std::deque<NodeWorkItem> work_items_` is a
    `List` plus a head cursor here: `pop_front` on a `List` is a shift, and
    their deque's only two operations are push-back and pop-front.
    """

    var params: DecisionTreeParams
    var tree: TreeMetaDataNode[Self.dtype]
    var node_instances: List[InstanceRange]
    """`std::vector<InstanceRange> node_instances_` (`builder.cuh:49`). One
    entry per node, SAME LENGTH as `tree.sparsetree`, always."""

    var work_items: List[NodeWorkItem]
    var head: Int
    """Index of the front of `work_items`; everything below it is popped."""

    var frontier: BestFirstHeap[FrontierRecord]
    """DEVIATION 466's BEST-FIRST frontier, a binary max-heap under
    `bestfirst_before` (ensemble/best_first.mojo, the one body). EMPTY AND UNTOUCHED unless `params.max_leaf_nodes`
    selects the mode, which is what makes the default fit bit-unchanged:
    `pop`, `push` and `is_expandable` never read it."""

    var total_rows: Int32
    """The tree's sampled row count -- sklearn's `weighted_n_samples` with
    `sample_weight=None`. DEVIATION 467's denominator on an unweighted fit.
    Recorded here because the frontier key needs it and nothing else in the
    queue did."""

    var weighted_key: Bool
    """A WEIGHTED fit (the host column sets it with its `row_w_addr`): the
    frontier key sizes each node by its weight units (`bestfirst_admit`'s
    `node_units`, ensemble/best_first.mojo THE SIZE), the root's being
    `total_units`. False on every other fit."""

    var total_units: Int64
    """The root's weight units on a weighted fit, recorded when the root is
    admitted (always its tree's first admission); 0 otherwise."""

    def __init__(
        out self,
        params: DecisionTreeParams,
        sampled_rows: Int32,
        num_outputs: Int32,
        treeid: Int32 = 0,
        row_base: Int32 = 0,
    ):
        """`builder.cuh:53-65`.

        The root is created as a LEAF holding every sampled row, and is pushed
        as work only if it is expandable -- so `max_depth == 0` yields a
        one-node tree with no work at all, which is their behaviour and is a
        case the check covers.

        `row_base` is DEVIATION 211's slot offset: the root's `InstanceRange`
        starts there instead of 0, because the batched forest trainer keeps
        every in-flight tree's rows in ONE device buffer and tree slot `s`
        owns `[s * n_rows, (s + 1) * n_rows)`. Every child range is carved
        out of its parent's, so one offset here makes every range this tree
        ever holds land in its own slot. The default keeps every single-tree
        caller exactly as it was.
        """
        self.params = params
        self.tree = TreeMetaDataNode[Self.dtype](
            treeid=treeid,
            depth_counter=0,
            leaf_counter=1,
            num_outputs=num_outputs,
            vector_leaf=List[Scalar[Self.dtype]](),
            sparsetree=List[SparseTreeNode[Self.dtype]](),
            leaf_units=List[Int32](),
        )
        self.tree.sparsetree.append(
            SparseTreeNode[Self.dtype].CreateLeafNode(sampled_rows)
        )
        self.node_instances = List[InstanceRange]()
        self.node_instances.append(InstanceRange(row_base, sampled_rows))
        self.work_items = List[NodeWorkItem]()
        self.head = 0
        self.frontier = BestFirstHeap[FrontierRecord]()
        self.total_rows = sampled_rows
        self.weighted_key = False
        self.total_units = Int64(0)
        if self.is_expandable(self.tree.sparsetree[0], 0):
            self.work_items.append(
                NodeWorkItem(0, 0, self.node_instances[0])
            )

    def get_tree(self) -> TreeMetaDataNode[Self.dtype]:
        """`builder.cuh:67`, `GetTree()`. Theirs hands back the `shared_ptr`
        it has been mutating; ours returns a copy, because Mojo will not let a
        field be moved out of a struct that is still alive and a reference
        would tie the tree's lifetime to the queue's."""
        return self.tree.copy()

    def has_work(self) -> Bool:
        """`builder.cuh:70`, `work_items_.size() > 0`."""
        return self.head < len(self.work_items)

    def pop(mut self) -> List[NodeWorkItem]:
        """`builder.cuh:72-81`: take up to `max_batch_size` from the front.

        Theirs reserves `min(max_batch_size, size)` and then drains in a
        `while`. The batch width is a SCHEDULING parameter: it decides how many
        nodes one kernel launch covers and must not change the tree. That
        property is checkable and is checked.
        """
        return self.pop_up_to(Int(self.params.max_batch_size))

    def pop_up_to(mut self, limit: Int) -> List[NodeWorkItem]:
        """`pop` with a caller-supplied bound BELOW `max_batch_size`.

        DEVIATION 211's forest trainer fills one merged batch from many
        queues, so each queue may only take what is left of the batch. The
        bound is still capped by `max_batch_size` -- the workspace is sized
        to it -- and a limit of that size IS `pop`, which delegates here.
        """
        var cap = Int(self.params.max_batch_size)
        if limit < cap:
            cap = limit
        var result = List[NodeWorkItem]()
        while self.head < len(self.work_items) and len(result) < cap:
            result.append(self.work_items[self.head])
            self.head += 1
        return result^

    def is_expandable(
        self, node: SparseTreeNode[Self.dtype], depth: Int32
    ) -> Bool:
        """`builder.cuh:83-89`, test for test, in the reference order.

        Note what is NOT here: no impurity test and no `min_samples_leaf`.
        Those live in `split_not_valid` and are applied to the SPLIT after it
        is found (`builder.cuh:99-103`), not to the node before. A node can be
        expandable and still end up a leaf.
        """
        if depth >= self.params.max_depth:
            return False
        if node.InstanceCount() < self.params.min_samples_split:
            return False
        if (
            self.params.max_leaves != -1
            and self.tree.leaf_counter >= self.params.max_leaves
        ):
            return False
        return True

    def push(
        mut self, work_items: List[NodeWorkItem], splits: List[Split]
    ) raises:
        """cpu4-forest: the HOST COLUMN body lives in `push_host` (the checker's
        host-column naming); this name is kept for its callers."""
        self.push_host(work_items, splits)

    def push_host(
        mut self, work_items: List[NodeWorkItem], splits: List[Split]
    ) raises:
        """`builder.cuh:93-140`: turn a batch of splits into nodes and work.

        Transcribed in their order. ONE HALF of that order is load-bearing and
        the other half is not, and the difference was MEASURED rather than
        argued: the `max_leaves` test at `:106` sits AFTER the validity
        `continue` at `:101-104`, so an invalid split does not consume leaf
        budget -- sabotaging that turns `builder_check` red. The test and the
        `break` are ONE STATEMENT on `:106`; this paragraph said `:105` and
        `:106` as though they were two, and `:105` is blank. That `break` is
        EQUIVALENT to a `continue` here, because `leaf_counter` only
        ever increases inside this loop, so once the budget test is true it
        stays true for every remaining item in the batch. Replacing the break
        with a continue leaves the check green, and that is not a hole in the
        check: the two are the same function. Their `break` is a shortcut, not
        a semantic. Kept as the reference writes it anyway (do not tidy), and
        recorded here so nobody re-derives it.
        """
        if len(work_items) != len(splits):
            raise Error(
                "push: "
                + String(len(work_items))
                + " work items but "
                + String(len(splits))
                + " splits"
            )

        for i in range(len(work_items)):
            var split = splits[i]
            var item = work_items[i]
            var parent_range = self.node_instances[Int(item.idx)]

            # `:101-104`
            if split_not_valid(
                split,
                self.params.min_impurity_decrease,
                self.params.min_samples_leaf,
                parent_range.count,
            ):
                continue

            # `:106` -- a BREAK, not a continue.
            if (
                self.params.max_leaves != -1
                and self.tree.leaf_counter >= self.params.max_leaves
            ):
                break

            # `:108-115` -- the parent becomes a split node pointing at the
            # left child, which is the next slot about to be appended.
            var left_child_id = Int64(len(self.tree.sparsetree))
            self.tree.sparsetree[Int(item.idx)] = SparseTreeNode[
                Self.dtype
            ].CreateSplitNode(
                split.colid,
                Scalar[Self.dtype](split.quesval),
                Scalar[Self.dtype](split.best_metric_val),
                left_child_id,
                parent_range.count,
            )
            self.tree.leaf_counter += 1

            # `:116-124` -- left child.
            self.tree.sparsetree.append(
                SparseTreeNode[Self.dtype].CreateLeafNode(split.n_left)
            )
            self.node_instances.append(
                InstanceRange(parent_range.begin, split.n_left)
            )
            if self.is_expandable(
                self.tree.sparsetree[len(self.tree.sparsetree) - 1],
                item.depth + 1,
            ):
                self.work_items.append(
                    NodeWorkItem(
                        Int32(len(self.tree.sparsetree) - 1),
                        item.depth + 1,
                        self.node_instances[len(self.node_instances) - 1],
                    )
                )

            # `:126-133` -- right child.
            var n_right = parent_range.count - split.n_left
            self.tree.sparsetree.append(
                SparseTreeNode[Self.dtype].CreateLeafNode(n_right)
            )
            self.node_instances.append(
                InstanceRange(parent_range.begin + split.n_left, n_right)
            )
            if self.is_expandable(
                self.tree.sparsetree[len(self.tree.sparsetree) - 1],
                item.depth + 1,
            ):
                self.work_items.append(
                    NodeWorkItem(
                        Int32(len(self.tree.sparsetree) - 1),
                        item.depth + 1,
                        self.node_instances[len(self.node_instances) - 1],
                    )
                )

            # `:135-136`
            if item.depth + 1 > self.tree.depth_counter:
                self.tree.depth_counter = item.depth + 1

    # ======================================================================
    # DEVIATION 466's BEST-FIRST HALF. Everything below runs only when
    # `params.max_leaf_nodes != -1`; `pop`, `push` and `is_expandable` above
    # are untouched and are still the whole default fit.
    # ======================================================================

    def bestfirst_enabled(self) -> Bool:
        """Whether this queue grows best-first. The ONE test, so a caller
        cannot ask the question two slightly different ways."""
        return self.params.max_leaf_nodes != -1

    def bestfirst_budget_left(self) -> Bool:
        """`max_split_nodes > 0` (`_tree.pyx:424`, `:454`), in this implementation's
        counter.

        `tree.leaf_counter` IS the leaf count here -- it starts at 1 for the
        root and rises by exactly one per expansion (`push`, `:114` theirs)
        -- and sklearn's `max_split_nodes = max_leaf_nodes - 1` counts the
        same thing from the other end. So their `max_split_nodes <= 0` is
        our `leaf_counter >= max_leaf_nodes`, and stopping there yields
        EXACTLY `max_leaf_nodes` leaves whenever the frontier does not run
        dry first.
        """
        return self.tree.leaf_counter < self.params.max_leaf_nodes

    def bestfirst_can_pop(self) -> Bool:
        """Whether this tree contributes a node to the next expansion."""
        return len(self.frontier) > 0 and self.bestfirst_budget_left()

    def bestfirst_seed(mut self) -> List[NodeWorkItem]:
        """The root, as the first cycle's search batch.

        `__init__` already put the root on `work_items` if it is expandable,
        which is the depth-wise frontier; best-first takes it from there and
        leaves that list drained, so no node can be reached twice through the
        two frontiers.
        """
        var out = List[NodeWorkItem]()
        while self.head < len(self.work_items):
            out.append(self.work_items[self.head])
            self.head += 1
        return out^

    def bestfirst_admit(
        mut self,
        item: NodeWorkItem,
        split: Split,
        tree_id: Int32,
        node_units: Int64 = 0,
    ) -> Bool:
        """`_add_to_frontier` (`_tree.pyx:365-372`), after the search.

        Returns whether the node was admitted. An INVALID split is not
        admitted, and that is where their `is_leaf` records go: in this
        representation the node is already a leaf and staying off the heap
        leaves it one (DEVIATION BLOCK 466, "what is not implemented", (a)). The
        validity test is `split_not_valid`, the same call `push` makes and
        the same call `nodeSplitKernel` makes, so a node cannot be admitted
        under one rule and expanded under another.
        """
        if split_not_valid(
            split,
            self.params.min_impurity_decrease,
            self.params.min_samples_leaf,
            item.instances.count,
        ):
            return False
        # THE SIZE (ensemble/best_first.mojo): rows, or on a weighted fit the
        # caller's `node_units` with the root's as the total.
        var size = Int64(Int(item.instances.count))
        var total = Int64(Int(self.total_rows))
        if self.weighted_key:
            size = node_units
            if item.idx == Int32(0):
                self.total_units = node_units
            total = self.total_units
        self.frontier.push(
            FrontierRecord(
                item,
                split,
                frontier_key(split.best_metric_val, size, total),
                tree_id,
            ),
        )
        return True

    def bestfirst_pop(mut self) raises -> FrontierRecord:
        """`pop_heap` + `frontier.back()` + `pop_back()` (`_tree.pyx:451-453`).

        The caller asked `bestfirst_can_pop` first: the budget and the
        frontier are tested there, once a split, and not again here (an empty
        frontier is refused by `best_first.mojo`'s own `pop`).
        """
        return self.frontier.pop()

    def bestfirst_expand(
        mut self, item: NodeWorkItem, split: Split
    ) raises -> List[NodeWorkItem]:
        """ONE popped node into a split node plus two leaves.

        `push`'s body for a single item, with its two `continue`/`break`
        guards removed rather than duplicated: the validity test already ran
        at `bestfirst_admit`, and cuML's `max_leaves` break is replaced by
        `bestfirst_budget_left` at POP time, which is sklearn's placement
        (`_tree.pyx:454`) and not cuML's. Everything else -- the adjacent
        child pair, the left-index-only invariant, the `node_instances`
        lockstep, the depth counter -- is `push`'s code and this file's ONE
        INVARIANT paragraph applies to it unchanged.

        Returns the children that need searching. A child that is not
        expandable is left a leaf and never searched, exactly as in `push`.
        A child of a tree whose budget just went to zero is also not
        returned: that tree will never pop again, so searching it could not
        change the tree. That is an unobservable saving, not a rule, and it
        is written here rather than in the driver so both drivers get it.
        """
        var parent_range = self.node_instances[Int(item.idx)]
        var out = List[NodeWorkItem]()

        var left_child_id = Int64(len(self.tree.sparsetree))
        self.tree.sparsetree[Int(item.idx)] = SparseTreeNode[
            Self.dtype
        ].CreateSplitNode(
            split.colid,
            Scalar[Self.dtype](split.quesval),
            Scalar[Self.dtype](split.best_metric_val),
            left_child_id,
            parent_range.count,
        )
        self.tree.leaf_counter += 1

        self.tree.sparsetree.append(
            SparseTreeNode[Self.dtype].CreateLeafNode(split.n_left)
        )
        self.node_instances.append(
            InstanceRange(parent_range.begin, split.n_left)
        )
        var left_ok = self.is_expandable(
            self.tree.sparsetree[len(self.tree.sparsetree) - 1],
            item.depth + 1,
        )
        var left_item = NodeWorkItem(
            Int32(len(self.tree.sparsetree) - 1),
            item.depth + 1,
            self.node_instances[len(self.node_instances) - 1],
        )

        var n_right = parent_range.count - split.n_left
        self.tree.sparsetree.append(
            SparseTreeNode[Self.dtype].CreateLeafNode(n_right)
        )
        self.node_instances.append(
            InstanceRange(parent_range.begin + split.n_left, n_right)
        )
        var right_ok = self.is_expandable(
            self.tree.sparsetree[len(self.tree.sparsetree) - 1],
            item.depth + 1,
        )
        var right_item = NodeWorkItem(
            Int32(len(self.tree.sparsetree) - 1),
            item.depth + 1,
            self.node_instances[len(self.node_instances) - 1],
        )

        if item.depth + 1 > self.tree.depth_counter:
            self.tree.depth_counter = item.depth + 1

        if self.bestfirst_budget_left():
            if left_ok:
                out.append(left_item)
            if right_ok:
                out.append(right_item)
        return out^



def set_leaf_predictions_classification(
    dataset: Dataset,
    mut tree: TreeMetaDataNode[DType.float32],
    node_instances: List[InstanceRange],
) raises:
    """cpu4-forest: the HOST COLUMN body lives in `set_leaf_predictions_classification_host` (the checker's
    host-column naming); this name is kept for its callers."""
    set_leaf_predictions_classification_host(dataset, tree, node_instances)


def set_leaf_predictions_classification_host(
    dataset: Dataset,
    mut tree: TreeMetaDataNode[DType.float32],
    node_instances: List[InstanceRange],
) raises:
    """`builder.cuh:556-599` (`SetLeafPredictions`) plus the `leafKernel` it
    launches (`kernels/builder_kernels_impl.cuh:391-417`), for the
    classification objective.

    Their structure, which is the part that matters:

    * `vector_leaf` is sized `sparsetree.size() * num_outputs` and ZEROED
      (`builder.cuh:558`, `:582`), so every node gets a slot whether or not it
      is a leaf;
    * `leafKernel` runs ONE BLOCK PER NODE and returns immediately for a node
      that is not a leaf (`:403`), so an internal node's slot keeps the zeros;
    * the leaf's rows are read through `dataset.row_ids` over the node's own
      `InstanceRange` (`:409-412`), NOT over a contiguous row range -- this is
      why `SetLeafPredictions` asserts `sparsetree.size() ==
      instance_ranges.size()` (`builder.cuh:562-563`) and why the partition
      must have left `row_ids` in the state the ranges describe;
    * the per-class tally is a `CountBin` histogram of width `num_outputs`
      (their `IncrementHistogram(histogram, 1, 0, label)` -- note `n_bins = 1`
      and `bin = 0`, so it is a plain per-class counter, not a histogram over
      thresholds), and `SetLeafVector` turns it into probabilities
      (`objectives.cuh:97-107`).

    This is the HOST form; the device kernel lands beside `partition_samples`
    in `kernels/builder_kernels_impl.mojo` and is checked against this one.
    """
    var n_nodes = tree.num_nodes()
    if len(node_instances) != n_nodes:
        raise Error(
            "mojolearn: internal error in the tree build: "
            + String(n_nodes)
            + " nodes but "
            + String(len(node_instances))
            + " instance ranges; please report it"
        )
    var k = Int(tree.num_outputs)

    # `builder.cuh:558` sizes it, `:582` zeroes it. Both, in that order.
    tree.vector_leaf = List[Float32](length=n_nodes * k, fill=Float32(0.0))

    var counts = List[CountBin](length=k, fill=CountBin())
    for node_id in range(n_nodes):
        # `builder_kernels_impl.cuh:403`, the early return.
        if not tree.sparsetree[node_id].IsLeaf():
            continue
        for c in range(k):
            counts[c] = CountBin()
        var rng = node_instances[node_id]
        for i in range(Int(rng.begin), Int(rng.begin) + Int(rng.count)):
            var row = Int(dataset.row_ids[unsafe_offset=i])
            var label = Int(dataset.labels[unsafe_offset=row])
            counts[label].x += 1
        GiniObjectiveFunction[DType.float32].SetLeafVector(
            Pointer(to=counts[0]),
            Int32(k),
            Pointer(to=tree.vector_leaf[node_id * k]),
        )


def set_leaf_predictions_regression(
    dataset: Dataset,
    mut tree: TreeMetaDataNode[DType.float32],
    node_instances: List[InstanceRange],
) raises:
    """cpu4-forest: the HOST COLUMN body lives in `set_leaf_predictions_regression_host` (the checker's
    host-column naming); this name is kept for its callers."""
    set_leaf_predictions_regression_host(dataset, tree, node_instances)


def set_leaf_predictions_regression_host(
    dataset: Dataset,
    mut tree: TreeMetaDataNode[DType.float32],
    node_instances: List[InstanceRange],
) raises:
    """The same pass for the MSE objective: the leaf value is the mean of its
    rows' labels (`objectives.cuh:259-264`).

    The accumulator is `AggregateBin[DType.float64]` here BECAUSE THIS IS THE
    HOST ORACLE and DEVIATION 135 -- what the device accumulates in -- is
    open. The device form must not silently inherit this choice.
    """
    var n_nodes = tree.num_nodes()
    if len(node_instances) != n_nodes:
        raise Error(
            "mojolearn: internal error in the tree build: "
            + String(n_nodes)
            + " nodes but "
            + String(len(node_instances))
            + " instance ranges; please report it"
        )
    var k = Int(tree.num_outputs)
    if k != 1:
        raise Error(
            "regression leaves are one value per node; num_outputs is "
            + String(k)
        )

    tree.vector_leaf = List[Float32](length=n_nodes * k, fill=Float32(0.0))

    var acc = List[AggregateBin[DType.float64]](
        length=k, fill=AggregateBin[DType.float64]()
    )
    for node_id in range(n_nodes):
        if not tree.sparsetree[node_id].IsLeaf():
            continue
        for c in range(k):
            acc[c] = AggregateBin[DType.float64]()
        var rng = node_instances[node_id]
        for i in range(Int(rng.begin), Int(rng.begin) + Int(rng.count)):
            var row = Int(dataset.row_ids[unsafe_offset=i])
            acc[0].label_sum += Float64(dataset.labels[unsafe_offset=row])
            acc[0].count += 1
        var out = List[Float64](length=k, fill=Float64(0.0))
        MSEObjectiveFunction[DType.float64].SetLeafVector(
            Pointer(to=acc[0]), Int32(k), Pointer(to=out[0])
        )
        for c in range(k):
            tree.vector_leaf[node_id * k + c] = Float32(out[c])


def n_sampled_cols_for(params: DecisionTreeParams, n_cols: Int32) -> Int32:
    """`builder.cuh:222`: `max(1, IdxT(params.max_features * n_cols))`.

    Truncation, not rounding, and a floor of one. Transcribed rather than
    tidied: at `max_features = 0.3` on 3 columns theirs gives 1 candidate, not
    the 0.9 that rounds to 1 by coincidence.
    """
    var k = Int32(params.max_features * Float32(n_cols))
    return 1 if k < 1 else k


def rescue_columns(
    dataset: Dataset, work_item: NodeWorkItem
) raises -> List[Int32]:
    """cpu4-forest: the HOST COLUMN body lives in `rescue_columns_host` (the checker's
    host-column naming); this name is kept for its callers."""
    return rescue_columns_host(dataset, work_item)


def rescue_columns_host(
    dataset: Dataset, work_item: NodeWorkItem
) raises -> List[Int32]:
    """This node's non-constant columns, in ASCENDING column order.

    The order is part of DEVIATION 205's contract: `rescue_pick` returns an
    INDEX into this list, and the device kernel builds the same list in the
    same order, so the two paths land on the same column. Every column is
    tested, including the ones already sampled -- they were all constant, so
    they cannot appear here, and excluding them explicitly would be a second
    way of saying the same thing.
    """
    var out = List[Int32]()
    for col in range(Int(dataset.n)):
        var extent = node_feature_min_max(dataset, work_item, Int32(col))
        if not node_feature_is_constant(extent, work_item.instances.count):
            out.append(Int32(col))
    return out^


# ==========================================================================
# THE HOST RESTATEMENT OF THE DEVICE TRAINER (the CPU training lane, phase
# 1, et-clf and et-reg, 2026-09-14).
#
# `train_classification` and `train_regression` above are sklearn's
# splitter on the host: `node_split_random_gini` orders candidates by the
# exact Gini rational and is held bit for bit to the device
# (`device_forest_check`), but `node_split_random_mse` orders by sklearn's
# FLOAT64 proxy (DEVIATION 153) where the device orders by cuML's MSE gain
# as an exact `Int64` rational over QUANTIZED labels (DEVIATION 189,
# `regression_key`: `(|S_L n_R - S_R n_L| >> j)^2 / (n_L n_R)`). The two
# orderings agree in exact arithmetic (the proxy is the gain plus a
# per-node constant) but not bit for bit: the device's node-uniform shift
# `j` (14 bits at 20,000 rows) turns near-ties into exact ties resolved by
# DEVIATION 463's keyed rank, and the float64 proxy separates them. A host
# fit that must reproduce the GPU columns' bytes on any input therefore
# restates the DEVICE's search, not sklearn's, and this block does so for
# both objectives from the device's own host oracles: per (node, feature)
# `node_feature_score_host` (the score kernel's sequential oracle,
# `builder_kernels_impl.mojo`; `regression_score_check` and
# `score_kernel_check` hold the kernels to it cell for cell), then the
# candidate exactly as `score_to_candidate_kernel` forms it (the metric
# from `gain_per_split` / `entropy_gain_per_split`, the key the oracle's
# rational or `float_gain_key` for entropy), then `SplitExact.update` in
# slot order (the reduction `split_reduce_kernel` runs; the order is total
# so the walk order is immaterial), then the readback's `MIN_FINITE` fix,
# `split_not_valid`, `partition_samples` and `NodeQueue.push` as the device
# loop applies them, DEVIATION 205's rescue keyed exactly as the device
# keys it, and the leaf pass as `leaf_kernel` computes it
# (`leaf_values_host`'s arithmetic over the quantized labels with the
# device's `inv_scale`). The tree structure the device returns and the
# leaf VALUES the device returns are both reproduced; the regressor's
# leaves are means of quantized labels, which the older
# `fit_extra_trees_regressor_reference` cannot give.
#
# Best-first growth (`max_leaf_nodes`, DEVIATION 466) was refused here by
# name until 2026-09-15; `train_tree_exact_bestfirst` below now restates
# the device's best-first cycle on the same exact search, and
# `train_tree_exact` dispatches to it.
# ==========================================================================


def _exact_mono_values(cell: ScoredCandidate, n_acc: Int, is_classification: Bool, inv_scale: Float32) -> SIMD[
    DType.float32, 4
]:
    """`et_mono_values` of one host cell (lane w707; a constrained fit only)."""
    var acc_left = cell.acc_left.copy()
    var acc_total = cell.acc_total.copy()
    var values = et_mono_values(
        acc_left.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](),
        acc_total.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](),
        0, len(acc_total), is_classification, cell.n_left, cell.n_total, inv_scale,
    )
    _ = len(acc_left)  # read through their addresses above
    _ = len(acc_total)
    return values


def _exact_middle[MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    item: NodeWorkItem,
    split: Split,
    n_acc: Int,
    is_classification: Bool,
    min_samples_leaf: Int32,
    seed: UInt64,
    tree_id: Int32,
    row_w_addr: Int,
    min_weight_units: Int64,
    inv_scale: Float32,
) -> Float32:
    """The middle value of a node's winning split (`et_mono_middle_kernel` on the host; lane w707): its cell scored
    again, once per split node of a constrained fit. MISSING (lane w1101b): as the search scored it."""
    var key = key_for(
        seed, UInt32(Int(tree_id)), UInt32(Int(item.idx)), UInt32(Int(split.colid))
    )
    var cell = node_feature_score_host[MISSING](
        dataset.data.unsafe_origin_cast[MutAnyOrigin](),
        dataset.row_ids.unsafe_origin_cast[MutAnyOrigin](),
        labels_q,
        Int(dataset.m),
        Int(item.instances.begin),
        Int(item.instances.count),
        Int(split.colid),
        node_feature_min_max(dataset, item, split.colid),
        key,
        n_acc,
        is_classification,
        Int(min_samples_leaf),
        True,
        row_w_addr,
        min_weight_units,
    )
    return et_mono_middle(_exact_mono_values(cell, n_acc, is_classification, inv_scale))


struct EtHostMonoTree(Movable):
    """One constrained tree's node bounds on the host (lane w707): two words a node, pushed as the queue's nodes are."""

    var cst: MutPointer[Int32, MutUntrackedOrigin]
    var bounds: List[Float32]

    def __init__(out self, words: Int):
        """`words`: the address of the fit's constraints, one Int32 a column (XF_W_MONOTONIC)."""
        self.cst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words)
        self.bounds = [mono_lowest(), mono_highest()]

    def push(mut self, tree: TreeMetaDataNode[DType.float32], node: Int, colid: Int32, middle: Float32):
        """The children's bounds of `node`, when the queue split it."""
        var left = Int(tree.sparsetree[node].left_child_id)
        if left < 0:
            return
        var b = mono_child_bounds(self.cst[unsafe_offset=Int(colid)], self.bounds[2 * node], self.bounds[2 * node + 1], middle)
        while len(self.bounds) < 2 * (left + 2):  # small-loop(the four new words)
            self.bounds.append(Float32(0.0))
        for w in range(4):  # small-loop(two children, two bounds)
            self.bounds[2 * left + w] = b[w]

    def clip(self, mut tree: TreeMetaDataNode[DType.float32], is_classification: Bool):
        """`et_mono_clip_kernel` over the finished tree."""
        var k = Int(tree.num_outputs)
        for i in range(tree.num_nodes()):  # native data loop (one tree's nodes)
            if not tree.sparsetree[i].IsLeaf():
                continue
            var raw = tree.vector_leaf[i * k]
            tree.vector_leaf[i * k] = mono_clip(raw, self.bounds[2 * i], self.bounds[2 * i + 1])
            if is_classification and k > 1:  # a fit of one class has one word a leaf
                tree.vector_leaf[i * k + 1] = raw


def _exact_candidate[MONO: Bool = False, MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    item: NodeWorkItem,
    col: Int32,
    n_acc: Int,
    is_classification: Bool,
    criterion: Int32,
    min_samples_leaf: Int32,
    seed: UInt64,
    tree_id: Int32,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
    mono_cst: Int32 = Int32(0),
    mono_lower: Float32 = Float32(0),
    mono_upper: Float32 = Float32(0),
    mono_scale: Float32 = Float32(1),
) -> SplitExact:
    """MONO (lane w707): a fit with `monotonic_cst`; a cell the column's constraint `mono_cst` rejects within the
    node's bounds is the absent candidate (`et_mono_filter_kernel`). `mono_scale` is the leaf scale. The four are read
    by that instantiation only.

    MISSING (lane w1101b; a fit whose X holds a NaN): the cell is `node_feature_score_host`'s MISSING form (a cell
    with missing rows is scored, a missing value on the side the cell drew). False: every statement it ran.

    lane trees-multi2: `n_out` > 1 is a multi-output classifier (`labels_q` rows x `n_out` codes, `n_acc` =
    `n_out * stride`): the cell is `node_feature_score_host`'s MULTI arm and its metric
    `multi_gain_per_split` (`score_to_candidate_multi_kernel`'s policy). `n_out` 1: every statement it ran.

    One (node, feature) cell as the device's reduction receives it:
    `node_feature_score_host` then `score_to_candidate_kernel`'s policy (a
    cell whose status is not SCORED is the default `Split` with the absent
    key; a scored cell carries cuML's float gain as the metric and the
    exact rational as the key, entropy's key being the sign-magnitude map
    of its float gain over `den = 1`, DEVIATION 459)."""
    var key = key_for(
        seed, UInt32(Int(tree_id)), UInt32(Int(item.idx)), UInt32(Int(col))
    )
    var cell: ScoredCandidate
    cell = node_feature_score_host[MISSING](
        dataset.data.unsafe_origin_cast[MutAnyOrigin](),
        dataset.row_ids.unsafe_origin_cast[MutAnyOrigin](),
        labels_q,
        Int(dataset.m),
        Int(item.instances.begin),
        Int(item.instances.count),
        Int(col),
        node_feature_min_max(dataset, item, col),
        key,
        n_acc,
        is_classification,
        Int(min_samples_leaf),
        True,
        row_w_addr,
        min_weight_units,
        n_out,
        stride,
    )
    if cell.status != SCORE_STATUS_SCORED:
        return SplitExact()
    comptime if MONO:
        if mono_cst != Int32(0) and not et_mono_ok(
            mono_cst, mono_lower, mono_upper, _exact_mono_values(cell, n_acc, is_classification, mono_scale)
        ):
            return SplitExact()
    if is_classification and n_out > 1:
        # lane trees-multi2: `score_to_candidate_multi_kernel`'s policy on the host
        var m_len = cell.n_total
        var m_left = cell.n_left
        var m_msl = min_samples_leaf
        if row_w_addr != 0:
            m_len = Int32(0)
            m_left = Int32(0)
            for kw in range(stride):  # small-loop(output 0's classes)
                m_len += cell.acc_total[kw]
                m_left += cell.acc_left[kw]
            m_msl = Int32(0)
        var m_acc_left = cell.acc_left.copy()
        var m_acc_total = cell.acc_total.copy()
        var ml_p = m_acc_left.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var mt_p = m_acc_total.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var m_metric = multi_gain_per_split(ml_p, mt_p, 0, n_out, stride, m_len, m_left, m_msl,
                                            criterion == CRITERION_ENTROPY)
        var m_num = cell.gini_num
        var m_den = cell.gini_den
        if criterion == CRITERION_ENTROPY:
            m_num = float_gain_key(m_metric)
            m_den = Int64(1)
        _ = m_acc_left^
        _ = m_acc_total^
        return SplitExact(Split(cell.threshold, col, m_metric, cell.n_left), ExactKey(m_num, m_den, 1))
    if not is_classification and n_out > 1:
        # audit trees-multi2: `score_to_candidate_multi_reg_kernel`'s policy on the host (the weight units in the
        # cell's last slot where the counts stood, weighted; the metric and its float key)
        var r_len = cell.n_total
        var r_left = cell.n_left
        var r_msl = min_samples_leaf
        if row_w_addr != 0:
            r_len = cell.acc_total[n_out]
            r_left = cell.acc_left[n_out]
            r_msl = Int32(0)
        var r_acc_left = cell.acc_left.copy()
        var r_acc_total = cell.acc_total.copy()
        var rl_p = r_acc_left.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var rt_p = r_acc_total.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var r_metric = multi_reg_gain_per_split(
            rl_p, rt_p, 0, n_out, r_len, r_left, r_msl, criterion,
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=tscales_addr),
        )
        _ = r_acc_left^
        _ = r_acc_total^
        return SplitExact(
            Split(cell.threshold, col, r_metric, cell.n_left), ExactKey(float_gain_key(r_metric), Int64(1), 1)
        )
    # lane sk-kernels: the weighted classifier's gains over the weight
    # totals (`score_to_candidate_weighted_kernel`'s arguments).
    var g_len = cell.n_total
    var g_left = cell.n_left
    var g_msl = min_samples_leaf
    var g_ncls = n_acc
    var weighted_reg = (not is_classification) and row_w_addr != 0
    if is_classification and row_w_addr != 0:
        g_len = Int32(0)
        g_left = Int32(0)
        for kw in range(n_acc):  # small-loop(n_acc: the class count, at most 32): the host column's weight totals, not rows
            g_len += cell.acc_total[kw]
            g_left += cell.acc_left[kw]
        g_msl = Int32(0)
    elif weighted_reg:
        # lane sk-final: `score_to_candidate_weighted_reg_kernel`'s
        # arguments, the weight units W (slot 1) where the counts stood
        g_len = cell.acc_total[1]
        g_left = cell.acc_left[1]
        g_msl = Int32(0)
        g_ncls = 1
    var acc_left = cell.acc_left.copy()
    var acc_total = cell.acc_total.copy()
    var left_p = acc_left.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var total_p = acc_total.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var metric: Float32
    var num: Int64
    var den: Int64
    if is_classification and criterion == CRITERION_ENTROPY:
        metric = entropy_gain_per_split(
            left_p, total_p, 0, n_acc, g_len, g_left, g_msl
        )
        num = float_gain_key(metric)
        den = Int64(1)
    elif not is_classification and (
        criterion == CRITERION_POISSON or criterion == CRITERION_GAMMA or criterion == CRITERION_INVERSE_GAUSSIAN
    ):
        # DEVIATION 5610, as `score_to_candidate_kernel` forms it.
        var d_nl = cell.n_left
        var d_nt = cell.n_total
        if weighted_reg:
            d_nl = g_left
            d_nt = g_len
        metric = regression_deviance_gain(acc_left[0], acc_total[0], d_nl, d_nt, criterion)
        num = float_gain_key(metric)
        den = Int64(1)
    else:
        metric = gain_per_split(
            left_p, total_p, 0, g_ncls, g_len, g_left, g_msl
        )
        num = cell.gini_num
        den = cell.gini_den
    _ = acc_left^
    _ = acc_total^
    return SplitExact(
        Split(cell.threshold, col, metric, cell.n_left), ExactKey(num, den, 1)
    )


#: the threads that stride one node's rows in `pack_regression_splits_kernel`
comptime ET_PURE_TPB = 64


@always_inline
def et_targets_differ[
    T: DType, plane_origin: MutOrigin, //
](plane: MutPointer[Scalar[T], plane_origin], a: Int, b: Int, n_out: Int) -> Bool:
    """Whether rows `a` and `b` of a rows x `n_out` target plane differ in any target. One body, both columns."""
    for o in range(n_out):  # small-loop(the targets)
        if plane[unsafe_offset = a * n_out + o] != plane[unsafe_offset = b * n_out + o]:
            return True
    return False


def _exact_node_is_pure(
    dataset: Dataset, labels_q: MutPointer[Int32, MutAnyOrigin], item: NodeWorkItem, row_w_addr: Int, n_out: Int,
) -> Bool:
    """`pack_regression_splits_kernel`'s question of one node on the host: does every row hold the same target? The
    quantized labels unweighted, the raw targets of the rows of nonzero weight units weighted. It stops at the first
    difference."""
    var first = -1
    var lo = Int(item.instances.begin)
    var hi = lo + Int(item.instances.count)
    if row_w_addr == 0:
        for p in range(lo, hi):  # native data loop (the node's rows, to the first difference)
            var row = Int(dataset.row_ids[unsafe_offset=p])
            if first < 0:
                first = row
            elif et_targets_differ(labels_q, row, first, n_out):
                return False
        return True
    # the weight units reach every function of the host column as an address (`node_feature_score_host`)
    var row_w = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=row_w_addr)
    for p in range(lo, hi):  # native data loop (the node's rows, to the first difference)
        var row = Int(dataset.row_ids[unsafe_offset=p])
        if row_w[unsafe_offset=row] <= Int32(0):
            continue
        if first < 0:
            first = row
        elif et_targets_differ(dataset.labels, row, first, n_out):
            return False
    return True


def _exact_node_split[MONO: Bool = False, MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    item: NodeWorkItem,
    colids: List[Int32],
    n_acc: Int,
    is_classification: Bool,
    criterion: Int32,
    min_samples_leaf: Int32,
    seed: UInt64,
    tree_id: Int32,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
    mono_addr: Int = 0,
    mono_lower: Float32 = Float32(0),
    mono_upper: Float32 = Float32(0),
    mono_scale: Float32 = Float32(1),
) -> Split:
    """MONO (lane w707): `mono_addr` the fit's constraints, one Int32 a column, and the node's bounds
    (`_exact_candidate`).

    The device's per-node winner: the candidates of `colids` reduced by
    `SplitExact.update` under `split_tie_salt_for(tree, node)`, then the
    readback's fix (`search_batch*`: an invalid key or a negative column
    reads `MIN_FINITE`, so `split_not_valid` rejects it)."""
    var tie_salt = split_tie_salt_for(UInt32(Int(tree_id)), UInt32(Int(item.idx)))
    var acc = SplitExact()
    for ci in range(len(colids)):
        comptime if MONO:
            var held = _exact_candidate[True, MISSING](
                dataset, labels_q, item, colids[ci], n_acc, is_classification,
                criterion, min_samples_leaf, seed, tree_id, row_w_addr,
                min_weight_units, n_out, stride, tscales_addr,
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mono_addr)[unsafe_offset=Int(colids[ci])],
                mono_lower, mono_upper, mono_scale,
            )
            _ = acc.update(held, tie_salt)
        else:
            var cand = _exact_candidate[False, MISSING](
                dataset, labels_q, item, colids[ci], n_acc, is_classification,
                criterion, min_samples_leaf, seed, tree_id, row_w_addr,
                min_weight_units, n_out, stride, tscales_addr,
            )
            _ = acc.update(cand, tie_salt)
    var out = acc.split
    if acc.key.valid == 0 or out.colid < 0:
        out.best_metric_val = Float32.MIN_FINITE
    elif (
        not is_classification
        and (acc.key.num == Int64(0) or row_w_addr != 0)  # the kernel's question, and its reason
        and _exact_node_is_pure(dataset, labels_q, item, row_w_addr, n_out)
    ):
        out.best_metric_val = Float32.MIN_FINITE  # a pure node is a leaf (`pack_regression_splits_kernel`)
    return out


def _exact_extent(
    dataset: Dataset, item: NodeWorkItem, col: Int32,
    is_classification: Bool,
) -> FeatureRange:
    """The range pass's cell: the float min and max (the binned
    `IDN_ET_BINNED` arm was deleted by lane trees-small, 2026-10-07)."""
    return node_feature_min_max(dataset, item, col)


def _exact_rescue_columns_host(
    dataset: Dataset, item: NodeWorkItem,
    is_classification: Bool,
) raises -> List[Int32]:
    """`rescue_columns` over `_exact_extent` (the device survey runs the
    same range pass the search runs)."""
    var out = List[Int32]()
    for col in range(Int(dataset.n)):
        var extent = _exact_extent(dataset, item, Int32(col), is_classification)
        if not node_feature_is_constant(extent, item.instances.count):
            out.append(Int32(col))
    return out^


def _exact_all_constant_host(
    dataset: Dataset, item: NodeWorkItem, colids: List[Int32],
    is_classification: Bool,
) -> Bool:
    """`node_nonconstant_flag_kernel`'s per-node answer: no sampled column
    varied on this node's rows."""
    for ci in range(len(colids)):
        var extent = _exact_extent(dataset, item, colids[ci], is_classification)
        if not node_feature_is_constant(extent, item.instances.count):
            return False
    return True


def target_label_scales(tscales: MutPointer[Float32, MutAnyOrigin], targets: Int) -> List[Float32]:
    """(lane w702) Each target's label scale s_o of a multi-output regressor from the scales' words 0 .. targets - 1
    (1 / s_o, a power of two: the reciprocal is exact; `DeviceDataset.d_tscales`), for its trees' `target_scales`.
    Both columns read it from the same words. One division a target; never for a one-target fit."""
    var scales = List[Float32](capacity=targets)
    for o in range(targets):  # small-loop(the targets)
        var inv = tscales[unsafe_offset=o]
        scales.append(Float32(1.0) / inv if inv > Float32(0) else Float32(0))
    return scales^


def set_leaf_predictions_exact_host(
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    mut tree: TreeMetaDataNode[DType.float32],
    node_instances: List[InstanceRange],
    inv_scale: Float32,
    is_classification: Bool,
    row_w_addr: Int = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
) raises:
    """`leaf_kernel`'s arithmetic on the host, per leaf (`leaf_values_host`
    is the same pass over pointers): integer class counts or the integer
    sum of the quantized labels, then `Float32(count_c) / Float32(total)`
    for a classifier and `ftz(Float32(sum) / Float32(seen) * inv_scale)`
    for a regressor (lane sk-final: with `row_w_addr`, the weight units'
    sum in `seen`'s place, 0 for a leaf holding no weight, as
    `leaf_weighted_reg_kernel`). An internal node's slot keeps the zeros
    (`builder.cuh:582`'s memset, DEVIATION 471's zero_fill).

    THE LEAVES' WEIGHT UNITS (with `row_w_addr` only; `tree.leaf_units`):
    each leaf's integer total of its rows' fixed-point weights, the sum its
    value is divided by here (a classifier's class tallies summed, of the
    first output for several; a regressor's weight sum), as the device's
    weighted leaf kernels store it (`out_units`). One Int32 store a leaf."""
    var n_nodes = tree.num_nodes()
    if len(node_instances) != n_nodes:
        raise Error(
            "set_leaf_predictions_exact: "
            + String(n_nodes)
            + " nodes but "
            + String(len(node_instances))
            + " instance ranges"
        )
    var k = Int(tree.num_outputs)
    tree.vector_leaf = List[Float32](length=n_nodes * k, fill=Float32(0.0))
    var weighted = row_w_addr != 0
    # the weight units, one address made a pointer once a tree (unweighted: read by no arm below)
    var row_w = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=row_w_addr if weighted else Int(labels_q))
    if weighted:
        tree.leaf_units = List[Int32](length=n_nodes, fill=Int32(0))
    if not is_classification and n_out <= 1 and k == 1:
        tree.leaf_moments = List[Int64](length=2 * n_nodes, fill=Int64(0))  # (lane w520-s4a) the leaves' [q, z]
    elif not is_classification and n_out > 1:
        # (lane w702) a multi-output regressor's [q, z] per target, and the scales they are in
        tree.leaf_moments = List[Int64](length=2 * n_nodes * n_out, fill=Int64(0))
        tree.target_scales = target_label_scales(
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=tscales_addr), n_out)
    for node_id in range(n_nodes):
        if not tree.sparsetree[node_id].IsLeaf():
            continue
        var rng = node_instances[node_id]
        if is_classification and n_out > 1:
            # lane trees-multi2: `leaf_multi_kernel`'s tallies per output and each output's own total
            var macc = List[Int32](length=k, fill=Int32(0))
            for i in range(Int(rng.begin), Int(rng.begin) + Int(rng.count)):  # native data loop (the leaf's rows)
                var mrow = Int(dataset.row_ids[unsafe_offset=i])
                var mwq = Int32(1)
                if row_w_addr != 0:
                    mwq = row_w[unsafe_offset=mrow]
                for o in range(n_out):  # small-loop(the outputs of one row)
                    var lo = Int(labels_q[unsafe_offset=mrow * n_out + o])
                    if lo >= 0 and lo < stride:
                        macc[o * stride + lo] += mwq
            for o in range(n_out):  # small-loop(the outputs of one leaf)
                var mtotal = Int32(0)
                for c in range(stride):  # small-loop(one output's classes)
                    mtotal += macc[o * stride + c]
                if weighted and o == 0:
                    tree.leaf_units[node_id] = mtotal
                for c in range(stride):  # small-loop(one output's classes)
                    tree.vector_leaf[node_id * k + o * stride + c] = Float32(Int(macc[o * stride + c])) / Float32(
                        Int(mtotal)
                    )
            continue
        if not is_classification and n_out > 1:
            # audit trees-multi2: `leaf_multi_reg_kernel`'s per-target sums and divisor, each target at its own
            # leaf scale (`tscales_addr` words n_out .. 2 n_out - 1)
            var tsc = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=tscales_addr)
            var rsum = List[Int32](length=n_out, fill=Int32(0))
            var rden = Int32(0)
            var mbase = 2 * node_id * n_out  # (lane w702) the leaf's [q, z] words, one pair a target
            for i in range(Int(rng.begin), Int(rng.begin) + Int(rng.count)):  # native data loop (the leaf's rows)
                var rrow = Int(dataset.row_ids[unsafe_offset=i])
                if row_w_addr != 0:
                    var rwq = row_w[unsafe_offset=rrow]
                    rden += rwq
                    for o in range(n_out):  # small-loop(the targets of one row)
                        var lab = labels_q[unsafe_offset=rrow * n_out + o]
                        rsum[o] += lab
                        tree.leaf_moments[mbase + 2 * o + 1] += target_moment_term[True](lab, rwq)
                else:
                    rden += Int32(1)
                    for o in range(n_out):  # small-loop(the targets of one row)
                        var lab = labels_q[unsafe_offset=rrow * n_out + o]
                        rsum[o] += lab
                        tree.leaf_moments[mbase + 2 * o + 1] += target_moment_term[False](lab, Int32(1))
            for o in range(n_out):  # small-loop(the targets of one leaf)
                tree.leaf_moments[mbase + 2 * o] = Int64(rsum[o])
            if weighted:
                tree.leaf_units[node_id] = rden
            for o in range(n_out):  # small-loop(the targets of one leaf)
                if row_w_addr != 0 and rden == Int32(0):
                    tree.vector_leaf[node_id * k + o] = Float32(0.0)
                else:
                    tree.vector_leaf[node_id * k + o] = ftz(
                        Float32(Int(rsum[o])) / Float32(Int(rden)) * tsc[unsafe_offset=n_out + o]
                    )
            continue
        var acc = List[Int32](length=k, fill=Int32(0))
        var seen = Int32(0)
        var w_seen = Int32(0)
        var m_z = Int64(0)
        for i in range(Int(rng.begin), Int(rng.begin) + Int(rng.count)):
            var row = Int(dataset.row_ids[unsafe_offset=i])
            var lab = Int(labels_q[unsafe_offset=row])
            if is_classification:
                if lab >= 0 and lab < k:
                    if row_w_addr != 0:
                        # lane sk-kernels: `leaf_weighted_kernel`'s tally
                        acc[lab] += row_w[unsafe_offset=row]
                    else:
                        acc[lab] += Int32(1)
            else:
                acc[0] += Int32(lab)
                if row_w_addr != 0:
                    # lane sk-final: `leaf_weighted_reg_kernel`'s weight sum
                    var rwu = row_w[unsafe_offset=row]
                    w_seen += rwu
                    if rwu > Int32(0):  # (lane w520-s4a) the leaf kernel's second moment, q^2 // w units
                        m_z += (Int64(lab) * Int64(lab)) // Int64(rwu)
                else:
                    m_z += Int64(lab) * Int64(lab)  # (lane w520-s4a) q^2
            seen += 1
        var base = node_id * k
        if is_classification:
            var total = Int32(0)
            for c in range(k):
                total += acc[c]
            if weighted:
                tree.leaf_units[node_id] = total
            for c in range(k):
                tree.vector_leaf[base + c] = Float32(Int(acc[c])) / Float32(
                    Int(total)
                )
        else:
            if len(tree.leaf_moments) == 2 * n_nodes and k == 1:
                tree.leaf_moments[2 * node_id] = Int64(acc[0])  # (lane w520-s4a) [q, z], as the device's ranges
                tree.leaf_moments[2 * node_id + 1] = m_z
            var den = seen
            if row_w_addr != 0:
                den = w_seen
                tree.leaf_units[node_id] = w_seen
            for c in range(k):
                if row_w_addr != 0 and den == Int32(0):
                    tree.vector_leaf[base + c] = Float32(0.0)
                else:
                    tree.vector_leaf[base + c] = ftz(
                        Float32(Int(acc[c])) / Float32(Int(den)) * inv_scale
                    )


def _exact_missing_sides(
    dataset: Dataset,
    tree: TreeMetaDataNode[DType.float32],
    node_instances: List[InstanceRange],
    seed: UInt64,
    tree_id: Int32,
) raises -> List[UInt8]:
    """THE STORED SIDES of one tree of a fit whose X holds a NaN, on the host (lane w1101b; missing_draw.mojo
    `et_missing_side`; the device: `et_missing_seen_kernel` and `_et_take_missing_sides`): one byte a node, a split
    node's from whether any of its training rows is missing in its split column (its range of the tree's final row
    ids holds exactly its rows: a partition permutes within its node's range), a leaf's 0. One pass over each split
    node's rows, to its first missing one, once per tree; never for a fit without a NaN."""
    var n_nodes = tree.num_nodes()
    if len(node_instances) != n_nodes:
        raise Error("ExtraTrees missing sides: the tree's nodes and its instance ranges differ in number")
    var sides = List[UInt8](length=n_nodes, fill=UInt8(0))
    for i in range(n_nodes):  # driver-loop: over one tree's nodes
        if tree.sparsetree[i].IsLeaf():
            continue
        var col = tree.sparsetree[i].colid
        var left = Int(tree.sparsetree[i].left_child_id)
        if left < 0 or left + 1 >= n_nodes:
            raise Error("ExtraTrees missing sides: a split node's children are not in its tree")
        var col_base = Int(col) * Int(dataset.m)
        var seen = False
        var lo = Int(node_instances[i].begin)
        for p in range(lo, lo + Int(node_instances[i].count)):  # native data loop (the node's rows, to the first missing one)
            if missing_is(dataset.data[unsafe_offset = col_base + Int(dataset.row_ids[unsafe_offset=p])]):
                seen = True
                break
        sides[i] = et_missing_side(
            seen, key_for(seed, UInt32(Int(tree_id)), UInt32(i), UInt32(Int(col))),
            Int(tree.sparsetree[left].InstanceCount()), Int(tree.sparsetree[left + 1].InstanceCount()),
        )
    return sides^


def train_tree_exact[MONO: Bool = False, MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
    is_classification: Bool,
    n_acc: Int,
    inv_scale: Float32,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
    mono_addr: Int = 0,
) raises -> TreeMetaDataNode[DType.float32]:
    """cpu4-forest: the HOST COLUMN body lives in `train_tree_exact_host` (the checker's
    host-column naming); this name is kept for its callers. `row_w_addr`
    (lane sk-kernels, 0: none) is the classifier's fixed-point row-weight
    plane, `min_weight_units` its min_weight_leaf (`DeviceDataset`). MONO
    (lane w707): a fit with `monotonic_cst`, its constraints at `mono_addr`,
    grown by `train_tree_exact_mono`. MISSING (lane w1101b): a fit whose X
    holds a NaN (missing_draw.mojo), chosen once per fit by the caller; its
    trees carry `missing_left`. False: every statement it ran."""
    comptime if MONO:
        return train_tree_exact_mono[MISSING](
            dataset, labels_q, params, tree_id, seed, is_classification,
            n_acc, inv_scale, mono_addr, row_w_addr, min_weight_units,
        )
    else:
        return train_tree_exact_host[MISSING](
            dataset, labels_q, params, tree_id, seed, is_classification, n_acc,
            inv_scale, row_w_addr, min_weight_units, n_out, stride, tscales_addr,
        )


def train_tree_exact_host[MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
    is_classification: Bool,
    n_acc: Int,
    inv_scale: Float32,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
) raises -> TreeMetaDataNode[DType.float32]:
    """One tree grown as the device grows it, on the host: the block comment
    above. `labels_q` is the device's label plane (class ids for a
    classifier, `quantize_labels_host`'s fixed point for a regressor; `n_acc`
    is the class count or 1; `inv_scale` is `Float32(1 / scale)` or 1)."""
    validity_check(params)
    if params.max_leaf_nodes != -1:
        # DEVIATION 466's growth mode, restated on the exact key
        # (et-clf-entropy-bestfirst, 2026-09-15): see the function below.
        return train_tree_exact_bestfirst[MISSING](
            dataset, labels_q, params, tree_id, seed, is_classification,
            n_acc, inv_scale, row_w_addr, min_weight_units, n_out, stride, tscales_addr,
        )
    if Int(dataset.num_outputs) != n_acc:
        raise Error(
            "train_tree_exact: dataset.num_outputs is "
            + String(dataset.num_outputs)
            + " but n_acc is "
            + String(n_acc)
        )
    var k = n_sampled_cols_for(params, dataset.n)
    var queue = NodeQueue[DType.float32](
        params, dataset.n_sampled_rows, Int32(n_acc), tree_id
    )
    while queue.has_work():
        var work_items = queue.pop()
        var colids = List[Int32](
            length=len(work_items) * Int(k), fill=Int32(0)
        )
        _ = sample_features(
            colids, work_items, tree_id, seed, Int(dataset.n), Int(k)
        )
        var splits = List[Split]()
        for i in range(len(work_items)):
            var item = work_items[i]
            var my_colids = List[Int32]()
            for c in range(Int(k)):
                my_colids.append(colids[i * Int(k) + c])
            var split = _exact_node_split[False, MISSING](
                dataset, labels_q, item, my_colids, n_acc, is_classification,
                params.split_criterion, params.min_samples_leaf, seed, tree_id,
                row_w_addr, min_weight_units, n_out, stride, tscales_addr,
            )
            # DEVIATION 205 as the device loop keys it: every sampled column
            # constant on a non-empty node, then one non-constant column
            # picked by `rescue_pick` over the ascending list and searched
            # alone.
            if (
                item.instances.count > 0
                and _exact_all_constant_host(
                    dataset, item, my_colids, is_classification
                )
            ):
                var nonconst = _exact_rescue_columns_host(
                    dataset, item, is_classification
                )
                if len(nonconst) > 0:
                    var u = rescue_pick(
                        rescue_key(seed, tree_id, UInt32(Int(item.idx))),
                        len(nonconst),
                    )
                    var one = List[Int32]()
                    one.append(nonconst[u])
                    split = _exact_node_split[False, MISSING](
                        dataset, labels_q, item, one, n_acc, is_classification,
                        params.split_criterion, params.min_samples_leaf, seed,
                        tree_id, row_w_addr, min_weight_units, n_out, stride, tscales_addr,
                    )
            splits.append(split)
            if not split_not_valid(
                split,
                params.min_impurity_decrease,
                params.min_samples_leaf,
                item.instances.count,
            ):
                _exact_partition[MISSING](dataset, split, item, seed, tree_id)
        queue.push(work_items, splits)
    var tree = queue.get_tree()
    set_leaf_predictions_exact_host(
        dataset, labels_q, tree, queue.node_instances, inv_scale, is_classification,
        row_w_addr, n_out, stride, tscales_addr,
    )
    comptime if MISSING:
        tree.missing_left = _exact_missing_sides(dataset, tree, queue.node_instances, seed, tree_id)
    return tree^


@always_inline
def _exact_partition[MISSING: Bool](dataset: Dataset, split: Split, item: NodeWorkItem, seed: UInt64, tree_id: Int32):
    """`partition_samples` of the host column: its MISSING form (lane w1101b: a missing value by its cell's drawn side,
    under the node's own key) for a fit whose X holds a NaN, else the call every fit made."""
    comptime if MISSING:
        partition_samples[True](dataset, split, item, seed=seed, tree_id=tree_id)
    else:
        partition_samples(dataset, split, item)


def _exact_search_one[MONO: Bool = False, MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    item: NodeWorkItem,
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
    is_classification: Bool,
    n_acc: Int,
    k: Int32,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
    mono_addr: Int = 0,
    mono_lower: Float32 = Float32(0),
    mono_upper: Float32 = Float32(0),
    mono_scale: Float32 = Float32(1),
) raises -> Split:
    """MONO (lane w707): under the fit's constraints (`_exact_node_split`).

    One node's search as `search_batch` answers it for member `i` of any
    batch, on the host: the column sample keyed by (seed, tree, node)
    (`sample_features` over a one-item batch draws the columns the same item
    draws in a wide one), `_exact_node_split`, then DEVIATION 205's rescue
    keyed as the device keys it. `train_tree_exact`'s inner loop, one item
    at a time."""
    var colids = List[Int32](length=Int(k), fill=Int32(0))
    var one_item = List[NodeWorkItem]()
    one_item.append(item)
    _ = sample_features(colids, one_item, tree_id, seed, Int(dataset.n), Int(k))
    var split = _exact_node_split[MONO, MISSING](
        dataset, labels_q, item, colids, n_acc, is_classification,
        params.split_criterion, params.min_samples_leaf, seed, tree_id,
        row_w_addr, min_weight_units, n_out, stride, tscales_addr,
        mono_addr, mono_lower, mono_upper, mono_scale,
    )
    if item.instances.count > 0 and _exact_all_constant_host(
        dataset, item, colids, is_classification
    ):
        var nonconst = _exact_rescue_columns_host(
            dataset, item, is_classification
        )
        if len(nonconst) > 0:
            var u = rescue_pick(
                rescue_key(seed, tree_id, UInt32(Int(item.idx))), len(nonconst)
            )
            var one = List[Int32]()
            one.append(nonconst[u])
            split = _exact_node_split[MONO, MISSING](
                dataset, labels_q, item, one, n_acc, is_classification,
                params.split_criterion, params.min_samples_leaf, seed, tree_id,
                row_w_addr, min_weight_units, n_out, stride, tscales_addr,
                mono_addr, mono_lower, mono_upper, mono_scale,
            )
    return split


def train_tree_exact_mono[MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
    is_classification: Bool,
    n_acc: Int,
    inv_scale: Float32,
    mono_addr: Int,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
) raises -> TreeMetaDataNode[DType.float32]:
    """One tree of a fit with scikit-learn's `monotonic_cst` on the host
    (lane w707), in either growth mode: `train_tree_exact_host`'s and
    `train_tree_exact_bestfirst`'s loops with each node searched inside its
    bounds, the winner's middle value kept (`_exact_middle`), the children's
    bounds pushed with them (`EtHostMonoTree`) and the leaves clipped at the
    end: what mono_device.mojo does around the device's launches. The draws
    are keyed by (seed, tree, node, column), so a node searched alone draws
    what it draws in a batch. One output only; the member refuses the rest."""
    validity_check(params)
    if Int(dataset.num_outputs) != n_acc:
        raise Error(
            "train_tree_exact_mono: dataset.num_outputs is "
            + String(dataset.num_outputs) + " but n_acc is " + String(n_acc)
        )
    var bestfirst = params.max_leaf_nodes != -1
    if bestfirst and params.max_batch_size < 2:
        # The device's refusal, in its words (DEVIATION 469).
        raise Error(
            "max_leaf_nodes needs max_batch_size >= 2: a best-first cycle"
            " searches both children of the node it expands, and a batch of"
            " one cannot hold them. Got max_batch_size "
            + String(params.max_batch_size)
        )
    var k = n_sampled_cols_for(params, dataset.n)
    var queue = NodeQueue[DType.float32](
        params, dataset.n_sampled_rows, Int32(n_acc), tree_id
    )
    var mono = EtHostMonoTree(mono_addr)
    var middles: List[Float32] = [Float32(0.0)]  # a node's winning middle, by node id
    queue.weighted_key = row_w_addr != 0
    var items: List[NodeWorkItem]
    if bestfirst:
        items = queue.bestfirst_seed()
    else:
        items = queue.pop()
    while True:  # driver-loop: over the tree's batches (one level's nodes, or one expansion's children)
        while len(middles) < queue.tree.num_nodes():  # small-loop(the nodes made since the last batch)
            middles.append(Float32(0.0))
        var splits = List[Split]()
        for i in range(len(items)):  # driver-loop: over the batch's nodes
            var item = items[i]
            var node = Int(item.idx)
            var split = _exact_search_one[True, MISSING](
                dataset, labels_q, item, params, tree_id, seed,
                is_classification, n_acc, k, row_w_addr, min_weight_units,
                1, 0, 0, mono_addr, mono.bounds[2 * node],
                mono.bounds[2 * node + 1], inv_scale,
            )
            var valid = not split_not_valid(
                split,
                params.min_impurity_decrease,
                params.min_samples_leaf,
                item.instances.count,
            )
            if valid:
                middles[node] = _exact_middle[MISSING](
                    dataset, labels_q, item, split, n_acc, is_classification,
                    params.min_samples_leaf, seed, tree_id, row_w_addr,
                    min_weight_units, inv_scale,
                )
            if bestfirst:
                var units = Int64(0)
                if row_w_addr != 0:
                    var row_w = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=row_w_addr)
                    var b = Int(item.instances.begin)
                    for j in range(b, b + Int(item.instances.count)):  # native data loop (the node's rows)
                        units += Int64(Int(row_w[unsafe_offset = Int(dataset.row_ids[unsafe_offset=j])]))
                _ = queue.bestfirst_admit(item, split, tree_id, units)
            else:
                if valid:
                    _exact_partition[MISSING](dataset, split, item, seed, tree_id)
                splits.append(split)
        if bestfirst:
            if not queue.bestfirst_can_pop():
                break
            var rec = queue.bestfirst_pop()
            _exact_partition[MISSING](dataset, rec.split, rec.item, seed, tree_id)
            items = queue.bestfirst_expand(rec.item, rec.split)
            mono.push(queue.tree, Int(rec.item.idx), rec.split.colid, middles[Int(rec.item.idx)])
        else:
            queue.push(items, splits)
            for i in range(len(items)):  # driver-loop: over the batch's nodes
                mono.push(queue.tree, Int(items[i].idx), splits[i].colid, middles[Int(items[i].idx)])
            if not queue.has_work():
                break
            items = queue.pop()
    var tree = queue.get_tree()
    set_leaf_predictions_exact_host(
        dataset, labels_q, tree, queue.node_instances, inv_scale, is_classification,
        row_w_addr,
    )
    mono.clip(tree, is_classification)
    comptime if MISSING:
        tree.missing_left = _exact_missing_sides(dataset, tree, queue.node_instances, seed, tree_id)
    return tree^


def train_tree_exact_bestfirst[MISSING: Bool = False](
    dataset: Dataset,
    labels_q: MutPointer[Int32, MutAnyOrigin],
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
    is_classification: Bool,
    n_acc: Int,
    inv_scale: Float32,
    row_w_addr: Int = 0,
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
) raises -> TreeMetaDataNode[DType.float32]:
    """One tree grown BEST-FIRST as the device grows it (DEVIATION 466), on
    the host and on the exact key (the CPU training lane,
    et-clf-entropy-bestfirst, 2026-09-15).

    The device driver (`train_forest_classification_device_timed` and its
    regression twin, the `if bestfirst:` arms) runs, per tree, a cycle of
    SEARCH the nodes admitted-but-unsearched (the roots on cycle 0, the
    children of the last expansion after), ADMIT each through
    `bestfirst_admit` in batch order, POP this tree's best record, PARTITION
    its row range (`partition_*_kernel`, a stable split of the range on
    `value <= quesval`, which `partition_samples` is on the host), then
    EXPAND it through `bestfirst_expand`, whose returned children are the
    next cycle's search. Every draw is keyed by (seed, tree, node, column),
    the frontier and its total order are per tree, and a node's rows move
    only under its own or an ancestor's partition, so other trees sharing
    the merged batch change nothing; this loop is that cycle for one tree.
    The search is `_exact_search_one` (the key the device's reduction
    orders by, not sklearn's splitter, which `train_classification_bestfirst`
    uses and which is why that oracle cannot be the CPU column) and the leaf
    pass is `set_leaf_predictions_exact`, as in `train_tree_exact`."""
    if Int(dataset.num_outputs) != n_acc:
        raise Error(
            "train_tree_exact_bestfirst: dataset.num_outputs is "
            + String(dataset.num_outputs)
            + " but n_acc is "
            + String(n_acc)
        )
    if params.max_batch_size < 2:
        # The device's refusal, in its words (DEVIATION 469).
        raise Error(
            "max_leaf_nodes needs max_batch_size >= 2: a best-first cycle"
            " searches both children of the node it expands, and a batch of"
            " one cannot hold them. Got max_batch_size "
            + String(params.max_batch_size)
        )
    var k = n_sampled_cols_for(params, dataset.n)
    var queue = NodeQueue[DType.float32](
        params, dataset.n_sampled_rows, Int32(n_acc), tree_id
    )
    # A weighted fit sizes the frontier key by weight units (ensemble/best_first.mojo, THE SIZE), the sum the
    # device's `et_bf_node_units_kernel` takes over the same rows.
    queue.weighted_key = row_w_addr != 0
    var pending = queue.bestfirst_seed()
    while True:
        for i in range(len(pending)):
            var split = _exact_search_one[False, MISSING](
                dataset, labels_q, pending[i], params, tree_id, seed,
                is_classification, n_acc, k, row_w_addr, min_weight_units, n_out, stride, tscales_addr,
            )
            var units = Int64(0)
            if row_w_addr != 0:
                var row_w = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=row_w_addr)
                var b = Int(pending[i].instances.begin)
                for j in range(b, b + Int(pending[i].instances.count)):  # native data loop (the node's rows)
                    units += Int64(Int(row_w[unsafe_offset = Int(dataset.row_ids[unsafe_offset=j])]))
            _ = queue.bestfirst_admit(pending[i], split, tree_id, units)
        if not queue.bestfirst_can_pop():
            break
        var rec = queue.bestfirst_pop()
        _exact_partition[MISSING](dataset, rec.split, rec.item, seed, tree_id)
        pending = queue.bestfirst_expand(rec.item, rec.split)
    var tree = queue.get_tree()
    set_leaf_predictions_exact_host(
        dataset, labels_q, tree, queue.node_instances, inv_scale, is_classification,
        row_w_addr, n_out, stride, tscales_addr,
    )
    comptime if MISSING:
        tree.missing_left = _exact_missing_sides(dataset, tree, queue.node_instances, seed, tree_id)
    return tree^


# ==========================================================================
# DEVIATION 466's HOST ARM. The oracles the device best-first driver is
# checked against, in the same relation `train_classification` bears to
# `train_classification_device` (`CONTRIBUTING.md` (Algorithms and references): an oracle, not a
# CPU fallback).
# ==========================================================================


# ==========================================================================
# THE DEVICE PATH
# ==========================================================================
# `Builder::doSplit` (`builder.cuh:379-494`) with its kernels enqueued, and
# `Builder::train`'s loop (`:344-359`) around it. Until this function existed
# every device kernel in this lane was UNWIRED -- built, checked per cell, and
# reached by nothing but its own check, which rule 3 says is not done.
#
# THEIR HOST/DEVICE SPLIT IS IMPLEMENTED, NOT RE-DECIDED. cuML's node queue is a
# HOST structure: `doSplit` ends with `raft::update_host(h_splits, splits,
# work_items.size())` and a `sync_stream` (`:492-494`), and `Push` then runs on
# the host. So copying the batch's chosen splits back per level is theirs, not
# a shortcut here. What is on the device is what is on theirs: the range pass,
# the draw, the score pass and the split reduction.


def gain_per_split(
    acc_left: MutPointer[Int32, MutAnyOrigin],
    acc_total: MutPointer[Int32, MutAnyOrigin],
    base: Int,
    nclasses: Int,
    len_in: Int32,
    n_left_in: Int32,
    min_samples_leaf: Int32,
) -> Float32:
    """`GiniObjectiveFunction::GainPerSplit`, `objectives.cuh:52-83`, on device.

    Matches the reference, including the order the three terms
    accumulate into `gain` and including their `invLen`/`invLeft`/`invRight`
    reciprocals rather than divisions -- float division and
    multiply-by-reciprocal are different roundings, and this quantity feeds
    `split_not_valid`.

    The one shape difference is deviation 143's, already recorded: theirs
    indexes a prefix-summed histogram as `hist[n_bins*j + i]` for the left and
    `hist[n_bins*j + n_bins-1]` for the total, ours takes the left and total
    accumulators directly, because there is no bin dimension.

    ==================================================================
    DEVIATION BLOCK 183, SECOND FORM -- the gain is computed ON THE
    DEVICE, which is where cuML computes it.

    THE FIRST FIX WAS ON THE HOST AND IT WAS A RULE-2 VIOLATION.
    `CONTRIBUTING.md`: "If they do something on the GPU in the control
    plane, we do it on the GPU. If they keep a decision on the device so
    the host never learns it, we keep it on the device." cuML computes
    `GainPerSplit` inside `computeSplitKernel` and the host never sees a
    per-candidate gain. The first closure of 183 copied `status`,
    `n_total` and `acc_total` back per level -- `n_cells * (2 +
    n_classes)` ints that the reference never moves -- and formed the gain
    in `Float64` on the host. It was correct and it was the wrong shape,
    and the commit that introduced it argued "the cheaper fix moved less
    code", which optimises for the author of the change rather than for the implementation.

    THIS FORM: the gain is computed here, in `Float32`, from their
    expression, and travels with the candidate into the reduction. The
    three readbacks are gone; the only thing that crosses per level is
    the batch's chosen splits, which is what `builder.cuh:492-494` copies
    back anyway.

    A SIDE EFFECT WORTH NAMING: `best_metric_val` is now the same
    quantity computed the same way on both paths, so it stops being a
    field `device_tree_check` has to exclude for a reason it cannot
    check.
    ==================================================================
    """
    var length = Int(len_in)
    var n_left = Int(n_left_in)
    var n_right = length - n_left
    # `:61-63`, and note it is checked BEFORE the reciprocals are used.
    if n_left_in < min_samples_leaf or Int32(n_right) < min_samples_leaf:
        return Float32.MIN_FINITE
    var one = Float32(1.0)
    var inv_len = one / Float32(length)
    var inv_left = one / Float32(n_left)
    var inv_right = one / Float32(n_right)
    var gain = Float32(0.0)
    for j in range(nclasses):
        var lval_i = acc_left[unsafe_offset = base + j]
        var lval = Float32(Int(lval_i))
        gain = fma(lval * inv_left * lval, inv_len, gain)
        var total_sum = acc_total[unsafe_offset = base + j]
        var rval_i = total_sum - lval_i
        var rval = Float32(Int(rval_i))
        gain = fma(rval * inv_right * rval, inv_len, gain)
        var val = Float32(Int(lval_i + rval_i)) * inv_len
        gain = fma(-val, val, gain)
    # DEVIATION 453 (IDENTITY_PATHS row 10): the accumulated gain is the
    # one value in this function that cancellation can land in the
    # denormal band (every operand and every intermediate term is bounded
    # below by 1/n^2, normal at any legal n). Metal's arithmetic flushes
    # it to a signed zero; CUDA's default keeps it and the clamp below
    # then reads a different sign. Flushing the FINAL value under
    # IDENTICAL aligns the vendors to the Metal model; a denormal
    # difference at an INTERMEDIATE step is below half an ulp of every
    # later normal term and cannot survive into the result. Under FAST
    # `ftz` is a comptime no-op.
    gain = ftz(gain)
    # DEVIATION 217: the TRUE gain is provably non-negative (the within-
    # group sum of squares never exceeds the total: Gini and variance
    # decompositions alike), so a negative value HERE is pure float32
    # cancellation -- measured on year at node scale, where sums near 3e8
    # put the three ~1e5-magnitude terms' rounding at the size of the true
    # gain and a VALID winner evaluated at -0.027, which `split_not_valid`
    # then leafed (half a tree gone at one seed). cuML ships this defect;
    # sklearn evaluates in float64 and does not. The clamp is exact, not
    # cosmetic: it restores the sign the mathematics guarantees. All three
    # gain forms (this device one, the host Gini, the host MSE) clamp
    # identically or the arms would grow different trees.
    if gain < Float32(0.0):
        gain = Float32(0.0)
    return gain


def entropy_gain_per_split(
    acc_left: MutPointer[Int32, MutAnyOrigin],
    acc_total: MutPointer[Int32, MutAnyOrigin],
    base: Int,
    nclasses: Int,
    len_in: Int32,
    n_left_in: Int32,
    min_samples_leaf: Int32,
) -> Float32:
    """`EntropyObjectiveFunction::GainPerSplit`, `objectives.cuh:132-168`,
    on device. DEVIATION 459.

    NOT a second transcription: the kernel's Int32 accumulator slices are
    bitcast to `CountBin` (one `Int32` field, same layout) and handed to the
    ONE transcription in `objectives.mojo`, which the host oracle also calls.
    `gain_per_split` above carries its own Gini copy for DEVIATION 183's
    historical reason; entropy arrives after the rule and takes the single
    copy. The `log` inside is `identical_log` -- the stdlib under FAST,
    `portable_logf` under IDENTICAL -- and the 217 clamp is applied inside.
    """
    var objective = EntropyObjectiveFunction[DType.float32](
        Int32(nclasses), min_samples_leaf
    )
    return objective.GainPerSplit(
        acc_left.unsafe_offset(base).unsafe_bitcast[CountBin](),
        acc_total.unsafe_offset(base).unsafe_bitcast[CountBin](),
        len_in,
        n_left_in,
    )


@always_inline
def multi_gain_per_split(
    acc_left: MutPointer[Int32, MutAnyOrigin],
    acc_total: MutPointer[Int32, MutAnyOrigin],
    base: Int,
    n_out: Int,
    stride: Int,
    len_in: Int32,
    n_left_in: Int32,
    min_samples_leaf: Int32,
    entropy: Bool,
) -> Float32:
    """A MULTI-OUTPUT cell's gain (lane trees-multi2; scikit-learn's multi-output criterion, the mean over the
    outputs): each output's single-output gain (`gain_per_split` Gini, or `entropy_gain_per_split`) over that
    output's `stride` accumulators at `base + o * stride` with the node's row (or weight) totals, folded in output
    order 0 .. n_out - 1 through `ftz`, then divided by `n_out` through `ftz`. A candidate any output rejects
    (`MIN_FINITE`) is rejected. ONE body for the device candidate pass and the host column (`_exact_candidate`)."""
    var total = Float32(0.0)
    for o in range(n_out):  # small-loop(the outputs: the fixed fold order)
        var g: Float32
        if entropy:
            g = entropy_gain_per_split(acc_left, acc_total, base + o * stride, stride, len_in, n_left_in,
                                       min_samples_leaf)
        else:
            g = gain_per_split(acc_left, acc_total, base + o * stride, stride, len_in, n_left_in, min_samples_leaf)
        if g == Float32.MIN_FINITE:
            return Float32.MIN_FINITE
        total = ftz(total + g)
    return ftz(total / Float32(n_out))


@always_inline
def multi_reg_gain_per_split(
    acc_left: MutPointer[Int32, MutAnyOrigin],
    acc_total: MutPointer[Int32, MutAnyOrigin],
    base: Int,
    n_out: Int,
    len_in: Int32,
    n_left_in: Int32,
    min_samples_leaf: Int32,
    criterion: Int32,
    tscales: MutPointer[Float32, MutAnyOrigin],
) -> Float32:
    """A MULTI-OUTPUT REGRESSION cell's gain (audit trees-multi2, the multi-output ExtraTreesRegressor; scikit-learn's
    multi-output criterion, the mean over the targets of each target's impurity decrease): target o's single-output
    gain over its fixed-point label sums at `base + o` with the node's row (or weight-unit) totals (`gain_per_split`
    with one class for squared error, `regression_deviance_gain` for Poisson / Gamma / inverse Gaussian), brought to
    the target's own units by its label scale `s_o` (a power of two, `tscales[o]` = 1 / s_o, so each product is
    exact): squared error divides by s_o^2, Poisson by s_o, Gamma is scale-free, inverse Gaussian multiplies by s_o
    (`regression_deviance_gain`'s docstring: the scaled gains are those positive multiples of the unscaled ones).
    The targets' gains are then summed in target order 0 .. n_out - 1 through `ftz` and divided by `n_out` through
    `ftz`; a cell any target rejects (`MIN_FINITE`) is rejected. A factor common to every target (the weight scale
    of a weighted fit) is left in: it moves no ranking. ONE body for the device candidate pass and the host column
    (`_exact_candidate`)."""
    var deviance = criterion == CRITERION_POISSON or criterion == CRITERION_GAMMA or (
        criterion == CRITERION_INVERSE_GAUSSIAN
    )
    var total = Float32(0.0)
    for o in range(n_out):  # small-loop(the targets: the fixed fold order)
        var inv = tscales[unsafe_offset=o]
        var g: Float32
        if deviance:
            g = regression_deviance_gain(
                acc_left[unsafe_offset=base + o], acc_total[unsafe_offset=base + o], n_left_in, len_in, criterion
            )
            if g == Float32.MIN_FINITE or g == -Float32.MAX_FINITE:
                return Float32.MIN_FINITE
            if criterion == CRITERION_POISSON:
                g = ftz(g * inv)
            elif criterion == CRITERION_INVERSE_GAUSSIAN:
                g = ftz(g / inv)
        else:
            g = gain_per_split(acc_left, acc_total, base + o, 1, len_in, n_left_in, min_samples_leaf)
            if g == Float32.MIN_FINITE or g == -Float32.MAX_FINITE:
                return Float32.MIN_FINITE
            g = ftz(ftz(g * inv) * inv)
            if equal_side_means(acc_left[unsafe_offset=base + o], acc_total[unsafe_offset=base + o], n_left_in, len_in):
                g = Float32(0)  # exactly, not the three terms' rounding (`regression_deviance_gain` does the same)
        total = ftz(total + g)
    return ftz(total / Float32(n_out))


@always_inline
def _score_to_candidate_multi_reg_body[WEIGHTED: Bool](
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_acc_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    n_out_in: Int32,
    tscales: MutPointer[Float32, MutAnyOrigin],
):
    """`_score_to_candidate_body` for a MULTI-OUTPUT regressor's cells (audit trees-multi2): the metric is
    `multi_reg_gain_per_split` over the cell's `n_out_in` target sums (WEIGHTED: the weight units in the cell's last
    slot stand where the row counts stood, and the count test is passed 0 as the single-output weighted regressor's),
    and it is also the key, `float_gain_key(metric)` over 1 (DEVIATION 459's form)."""
    var n_cells = Int(n_cells_in)
    var n_acc = Int(n_acc_in)
    var no = Int(n_out_in)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(grid_dim.x) * Int(block_dim.x)
    while idx < n_cells:
        if in_status[unsafe_offset=idx] == SCORE_STATUS_SCORED:
            cand_quesval[unsafe_offset=idx] = in_threshold[unsafe_offset=idx]
            cand_colid[unsafe_offset=idx] = colids[unsafe_offset=idx]
            cand_nleft[unsafe_offset=idx] = in_n_left[unsafe_offset=idx]
            var g_len = in_n_total[unsafe_offset=idx]
            var g_left = in_n_left[unsafe_offset=idx]
            var g_msl = min_samples_leaf_in
            comptime if WEIGHTED:
                g_len = in_acc_total[unsafe_offset=idx * n_acc + no]
                g_left = in_acc_left[unsafe_offset=idx * n_acc + no]
                g_msl = Int32(0)
            var g = multi_reg_gain_per_split(in_acc_left, in_acc_total, idx * n_acc, no, g_len, g_left, g_msl,
                                             criterion_in, tscales)
            cand_metric[unsafe_offset=idx] = g
            cand_num[unsafe_offset=idx] = float_gain_key(g)
            cand_den[unsafe_offset=idx] = Int64(1)
            cand_valid[unsafe_offset=idx] = Int32(1)
        else:
            cand_quesval[unsafe_offset=idx] = Float32.MIN_FINITE
            cand_colid[unsafe_offset=idx] = Int32(-1)
            cand_metric[unsafe_offset=idx] = Float32.MIN_FINITE
            cand_nleft[unsafe_offset=idx] = Int32(0)
            cand_num[unsafe_offset=idx] = Int64(0)
            cand_den[unsafe_offset=idx] = Int64(0)
            cand_valid[unsafe_offset=idx] = Int32(0)
        idx += step


def score_to_candidate_multi_reg_kernel[WEIGHTED: Bool](
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_acc_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    n_out_in: Int32,
    tscales: MutPointer[Float32, MutAnyOrigin],
):
    """The MULTI-OUTPUT regression candidate pass (audit trees-multi2; `_score_to_candidate_multi_reg_body`).
    Launched only for a multi-output regressor fit."""
    _score_to_candidate_multi_reg_body[WEIGHTED](
        cand_quesval, cand_colid, cand_metric, cand_nleft, cand_num, cand_den, cand_valid, in_status, in_threshold,
        in_n_left, in_n_total, in_acc_left, in_acc_total, colids, n_cells_in, n_acc_in, min_samples_leaf_in,
        criterion_in, n_out_in, tscales,
    )


@always_inline
def _score_to_candidate_multi_body[WEIGHTED: Bool](
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    in_gini_num: MutPointer[Int64, MutAnyOrigin],
    in_gini_den: MutPointer[Int64, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_classes_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    n_out_in: Int32,
    stride_in: Int32,
):
    """`_score_to_candidate_body` for a MULTI-OUTPUT classifier's cells (lane trees-multi2): the metric is
    `multi_gain_per_split` (each output's Gini or entropy gain, their mean), with WEIGHTED the node's and the left
    side's weight units read from output 0's accumulators (every output holds the same rows); the key is the
    finalize pass's exact rational (Gini) or the float gain's sign-magnitude map over 1 (entropy, DEVIATION 459), as
    the single-output body forms them."""
    var n_cells = Int(n_cells_in)
    var n_classes = Int(n_classes_in)
    var no = Int(n_out_in)
    var st = Int(stride_in)
    var entropy = criterion_in == CRITERION_ENTROPY
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(grid_dim.x) * Int(block_dim.x)
    while idx < n_cells:
        if in_status[unsafe_offset=idx] == SCORE_STATUS_SCORED:
            cand_quesval[unsafe_offset=idx] = in_threshold[unsafe_offset=idx]
            cand_colid[unsafe_offset=idx] = colids[unsafe_offset=idx]
            cand_nleft[unsafe_offset=idx] = in_n_left[unsafe_offset=idx]
            var g_len = in_n_total[unsafe_offset=idx]
            var g_left = in_n_left[unsafe_offset=idx]
            var g_msl = min_samples_leaf_in
            comptime if WEIGHTED:
                g_len = Int32(0)
                g_left = Int32(0)
                for kw in range(st):  # small-loop(output 0's classes)
                    g_len += in_acc_total[unsafe_offset=idx * n_classes + kw]
                    g_left += in_acc_left[unsafe_offset=idx * n_classes + kw]
                g_msl = Int32(0)
            var g = multi_gain_per_split(in_acc_left, in_acc_total, idx * n_classes, no, st, g_len, g_left, g_msl,
                                         entropy)
            cand_metric[unsafe_offset=idx] = g
            if entropy:
                cand_num[unsafe_offset=idx] = float_gain_key(g)
                cand_den[unsafe_offset=idx] = Int64(1)
            else:
                cand_num[unsafe_offset=idx] = in_gini_num[unsafe_offset=idx]
                cand_den[unsafe_offset=idx] = in_gini_den[unsafe_offset=idx]
            cand_valid[unsafe_offset=idx] = Int32(1)
        else:
            cand_quesval[unsafe_offset=idx] = Float32.MIN_FINITE
            cand_colid[unsafe_offset=idx] = Int32(-1)
            cand_metric[unsafe_offset=idx] = Float32.MIN_FINITE
            cand_nleft[unsafe_offset=idx] = Int32(0)
            cand_num[unsafe_offset=idx] = Int64(0)
            cand_den[unsafe_offset=idx] = Int64(0)
            cand_valid[unsafe_offset=idx] = Int32(0)
        idx += step


def score_to_candidate_multi_kernel[WEIGHTED: Bool](
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    in_gini_num: MutPointer[Int64, MutAnyOrigin],
    in_gini_den: MutPointer[Int64, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_classes_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    n_out_in: Int32,
    stride_in: Int32,
):
    """The MULTI-OUTPUT candidate pass (lane trees-multi2; `_score_to_candidate_multi_body`). Launched only for a
    multi-output fit."""
    _score_to_candidate_multi_body[WEIGHTED](
        cand_quesval, cand_colid, cand_metric, cand_nleft, cand_num, cand_den, cand_valid, in_status, in_threshold,
        in_n_left, in_n_total, in_acc_left, in_acc_total, in_gini_num, in_gini_den, colids, n_cells_in,
        n_classes_in, min_samples_leaf_in, criterion_in, n_out_in, stride_in,
    )


@always_inline
def _score_to_candidate_body[WEIGHTED: Bool, WEIGHTED_REG: Bool = False](
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    in_gini_num: MutPointer[Int64, MutAnyOrigin],
    in_gini_den: MutPointer[Int64, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_classes_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    columns_per_node: Int32,
):
    """Scored cells into reduction candidates, elementwise.

    `criterion_in` selects the classification objective (DEVIATION 459):
    `CRITERION_GINI` publishes the finalize kernel's exact rational and
    cuML's Gini gain as the metric; `CRITERION_ENTROPY` computes cuML's
    entropy gain HERE, publishes it as the metric AND as the key
    (`float_gain_key(gain)` / `1`), so the reduction orders on the float
    gain exactly as `Split::update` would. The regression path passes
    `CRITERION_MSE` and takes the first branch (its pair is DEVIATION
    189's exact MSE key, its metric the `n_classes = 1` gain as before).

    ==================================================================
    DEVIATION BLOCK 182 -- this kernel exists because 170 split their
    kernel in two, and it has no cuML counterpart

    THEIRS: `computeSplitKernel`'s elected last block scores the bins and
    hands the result straight to `sp.evalBestSplit(...)` in the same
    function (`builder_kernels_impl.cuh:328-340`) -- the candidate never
    exists as memory.

    OURS: DEVIATION 170 could not elect a last block (`threadfence` is
    NVIDIA-only), so the score pass ends at a kernel boundary and its
    output is a struct-of-arrays in global memory. Something must turn
    that into the reduction's input layout, and this is it.

    WHY IT IS ELEMENTWISE AND NOT FUSED INTO EITHER NEIGHBOUR: fusing it
    into the finalize kernel would make that kernel write two layouts of
    the same fact, and fusing it into the reduction would make the
    reduction read a layout it does not own. Both couple two implemented files
    to each other through a shape neither reference has.

    THE ONE PIECE OF POLICY IN IT: a cell whose status is not SCORED
    becomes the DEFAULT `Split` -- `colid = -1`, `best_metric_val =
    MIN_FINITE` -- with an INVALID exact key. That is `initSplit`'s value
    (`split.cuh:54-59`), so a non-scored cell loses to every scored one
    under `Split.update` and ties with other non-scored cells under
    `compare_exact_key`. A node all of whose candidates were constant
    therefore reduces to `colid == -1`, which `split_not_valid` rejects
    and `NodeQueue.push` turns into a leaf -- the same outcome the host
    path reaches by never producing a candidate at all.

    WEIGHTED_REG (lane sk-final): the weighted regressor's cells carry two
    accumulators (`n_classes_in` = 2 is the stride): slot 0 the quantized
    `w * y` sum Z, slot 1 the weight units W. The MSE metric is the
    one-output gain over Z with W where the counts stood; the deviance
    criteria take (Z, W) in place of (label sum, count), which leaves their
    ranking unchanged for the same reason the label scale does
    (`regression_deviance_gain`: the children's W add to the parent's
    exactly, so a constant log offset cancels).

    `best_metric_val` IS ZERO FOR A SCORED CELL, and that is DEVIATION 175
    surfacing here rather than a shortcut: the device does not compute
    cuML's float `GainPerSplit`. For classification it does not need to --
    DEVIATION 145 makes the exact rational the authority and the float a
    reporting quantity -- but it means the metric arm of `Split.update`'s
    tie-break is dead on this path and ties fall through to `colid`. The
    host path has real gains there. `device_tree_check` MEASURES whether
    that ever changes a tree rather than assuming it does not.
    ==================================================================
    """
    var n_cells = Int(n_cells_in)
    var n_classes = Int(n_classes_in)
    var min_samples_leaf = min_samples_leaf_in
    var entropy = criterion_in == CRITERION_ENTROPY
    # DEVIATION 5610: Poisson / Gamma / InverseGaussian take entropy's route.
    var deviance = criterion_in == CRITERION_POISSON or criterion_in == CRITERION_GAMMA or (
        criterion_in == CRITERION_INVERSE_GAUSSIAN
    )
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while idx < n_cells:
        if in_status[unsafe_offset=idx] == SCORE_STATUS_SCORED:
            cand_quesval[unsafe_offset=idx] = in_threshold[unsafe_offset=idx]
            cand_colid[unsafe_offset=idx] = colids[unsafe_offset=idx]
            cand_nleft[unsafe_offset=idx] = in_n_left[unsafe_offset=idx]
            # lane sk-kernels: the weighted classifier's gains read the
            # node's and the left side's WEIGHT totals (the accumulators'
            # sums) where the counts stood; the finalize pass already
            # applied min_samples_leaf to the row counts, so the gain's own
            # count test is passed 0.
            var g_len = in_n_total[unsafe_offset=idx]
            var g_left = in_n_left[unsafe_offset=idx]
            var g_msl = min_samples_leaf
            var g_ncls = n_classes
            comptime if WEIGHTED:
                g_len = Int32(0)
                g_left = Int32(0)
                for kw in range(n_classes):
                    g_len += in_acc_total[unsafe_offset=idx * n_classes + kw]
                    g_left += in_acc_left[unsafe_offset=idx * n_classes + kw]
                g_msl = Int32(0)
            elif WEIGHTED_REG:
                g_len = in_acc_total[unsafe_offset=idx * n_classes + 1]
                g_left = in_acc_left[unsafe_offset=idx * n_classes + 1]
                g_msl = Int32(0)
                g_ncls = 1
            if entropy:
                # DEVIATION 459: the float gain is the metric AND the key.
                var g = entropy_gain_per_split(in_acc_left,in_acc_total,idx*n_classes,n_classes,
                    g_len,g_left,g_msl)
                cand_metric[unsafe_offset=idx] = g
                cand_num[unsafe_offset=idx] = float_gain_key(g)
                cand_den[unsafe_offset=idx] = Int64(1)
            elif deviance:
                # DEVIATION 5610: the deviance gain over the cell's scaled
                # label sums is the metric AND the key (`den = 1`).
                var d_left = in_acc_left[unsafe_offset=idx]
                var d_total = in_acc_total[unsafe_offset=idx]
                var d_nl = in_n_left[unsafe_offset=idx]
                var d_nt = in_n_total[unsafe_offset=idx]
                comptime if WEIGHTED_REG:
                    d_left = in_acc_left[unsafe_offset=idx * n_classes]
                    d_total = in_acc_total[unsafe_offset=idx * n_classes]
                    d_nl = g_left
                    d_nt = g_len
                var g = regression_deviance_gain(
                    d_left, d_total, d_nl, d_nt, criterion_in
                )
                cand_metric[unsafe_offset=idx] = g
                cand_num[unsafe_offset=idx] = float_gain_key(g)
                cand_den[unsafe_offset=idx] = Int64(1)
            else:
                cand_metric[unsafe_offset=idx] = gain_per_split(
                    in_acc_left,
                    in_acc_total,
                    idx * n_classes,
                    g_ncls,
                    g_len,
                    g_left,
                    g_msl,
                )
                cand_num[unsafe_offset=idx] = in_gini_num[unsafe_offset=idx]
                cand_den[unsafe_offset=idx] = in_gini_den[unsafe_offset=idx]
            cand_valid[unsafe_offset=idx] = Int32(1)
        else:
            cand_quesval[unsafe_offset=idx] = Float32.MIN_FINITE
            cand_colid[unsafe_offset=idx] = Int32(-1)
            cand_metric[unsafe_offset=idx] = Float32.MIN_FINITE
            cand_nleft[unsafe_offset=idx] = Int32(0)
            cand_num[unsafe_offset=idx] = Int64(0)
            cand_den[unsafe_offset=idx] = Int64(0)
            cand_valid[unsafe_offset=idx] = Int32(0)
        idx += stride


def score_to_candidate_kernel(
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    in_gini_num: MutPointer[Int64, MutAnyOrigin],
    in_gini_den: MutPointer[Int64, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_classes_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    columns_per_node: Int32 = 1,
):
    """Scored cells into reduction candidates (`_score_to_candidate_body`,
    unweighted; its docstring is the design note)."""
    _score_to_candidate_body[False](
        cand_quesval,
        cand_colid,
        cand_metric,
        cand_nleft,
        cand_num,
        cand_den,
        cand_valid,
        in_status,
        in_threshold,
        in_n_left,
        in_n_total,
        in_acc_left,
        in_acc_total,
        in_gini_num,
        in_gini_den,
        colids,
        n_cells_in,
        n_classes_in,
        min_samples_leaf_in,
        criterion_in,
        columns_per_node,
    )


def score_to_candidate_weighted_kernel(
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    in_gini_num: MutPointer[Int64, MutAnyOrigin],
    in_gini_den: MutPointer[Int64, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_classes_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    columns_per_node: Int32,
):
    """`score_to_candidate_kernel` for the weighted classifier (lane
    sk-kernels): the Gini / entropy metric over the accumulators' weight
    totals (`_score_to_candidate_body`'s WEIGHTED arm)."""
    _score_to_candidate_body[True](
        cand_quesval,
        cand_colid,
        cand_metric,
        cand_nleft,
        cand_num,
        cand_den,
        cand_valid,
        in_status,
        in_threshold,
        in_n_left,
        in_n_total,
        in_acc_left,
        in_acc_total,
        in_gini_num,
        in_gini_den,
        colids,
        n_cells_in,
        n_classes_in,
        min_samples_leaf_in,
        criterion_in,
        columns_per_node,
    )

def score_to_candidate_weighted_reg_kernel(
    cand_quesval: MutPointer[Float32, MutAnyOrigin],
    cand_colid: MutPointer[Int32, MutAnyOrigin],
    cand_metric: MutPointer[Float32, MutAnyOrigin],
    cand_nleft: MutPointer[Int32, MutAnyOrigin],
    cand_num: MutPointer[Int64, MutAnyOrigin],
    cand_den: MutPointer[Int64, MutAnyOrigin],
    cand_valid: MutPointer[Int32, MutAnyOrigin],
    in_status: MutPointer[Int32, MutAnyOrigin],
    in_threshold: MutPointer[Float32, MutAnyOrigin],
    in_n_left: MutPointer[Int32, MutAnyOrigin],
    in_n_total: MutPointer[Int32, MutAnyOrigin],
    in_acc_left: MutPointer[Int32, MutAnyOrigin],
    in_acc_total: MutPointer[Int32, MutAnyOrigin],
    in_gini_num: MutPointer[Int64, MutAnyOrigin],
    in_gini_den: MutPointer[Int64, MutAnyOrigin],
    colids: MutPointer[Int32, MutAnyOrigin],
    n_cells_in: Int32,
    n_classes_in: Int32,
    min_samples_leaf_in: Int32,
    criterion_in: Int32,
    columns_per_node: Int32,
):
    """`score_to_candidate_kernel` for the weighted regressor (lane
    sk-final): `n_classes_in` = 2 is the (Z, W) accumulator stride
    (`_score_to_candidate_body`'s WEIGHTED_REG arm)."""
    _score_to_candidate_body[False, True](
        cand_quesval,
        cand_colid,
        cand_metric,
        cand_nleft,
        cand_num,
        cand_den,
        cand_valid,
        in_status,
        in_threshold,
        in_n_left,
        in_n_total,
        in_acc_left,
        in_acc_total,
        in_gini_num,
        in_gini_den,
        colids,
        n_cells_in,
        n_classes_in,
        min_samples_leaf_in,
        criterion_in,
        columns_per_node,
    )

# (Sweep 2026-11-15: ET_SMALL_NODE_TPB, small_node_raw_split_kernel and _enqueue_small_node_splits, reached only
# under the folded T05, removed.)


def row_ids_tiled_sequence_kernel(
    row_ids: MutPointer[Int32, MutAnyOrigin],
    total_in: Int32,
    n_rows_in: Int32,
):
    """`row_ids_sequence_kernel` once per tree SLOT, in one launch.

    DEVIATION 211: the batched forest trainer keeps every in-flight tree's
    row list in ONE buffer, slot `s` at `[s * n_rows, (s + 1) * n_rows)`, and
    every slot starts as the same identity permutation the single-tree kernel
    writes -- `bootstrap=False`, so nothing is being decided, exactly as in
    DEVIATION 200. `row_ids[i] = i mod n_rows`.
    """
    var total = Int(total_in)
    var n_rows = Int(n_rows_in)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while idx < total:
        row_ids[unsafe_offset=idx] = Int32(idx - (idx // n_rows) * n_rows)
        idx += stride


def fill_row_slots(
    ctx: DeviceContext,
    mut d_row_ids: DeviceBuffer[DType.int32],
    g: Int,
    slot_rows: Int32,
    n_rows: Int32,
    bootstrap: Bool,
    tree_ids: List[Int32],
    first: Int,
    seed: UInt64,
) raises:
    """`get_row_sample` (`randomforest.cuh:50-72`) for every tree SLOT of one
    group, on the device. DEVIATION 460.

    THEIRS, per tree: `rs = fnv1a32(fnv1a32(basis, seed), tree_id)`;
    `rng(rs, GenPhilox)`; `bootstrap ? rng.uniformInt(selected_rows, 0,
    n_rows) : thrust::sequence(selected_rows)`.

    OURS: the `bootstrap == false` arm is `row_ids_tiled_sequence_kernel`
    (DEVIATION 200/211, unchanged); the `bootstrap == true` arm is
    `core.philox.launch_uniform_int` -- the RF lane's implementation of RAFT's
    `uniformInt` under `GenPhilox` (its DEVIATION 184 geometry, its oracle)
    -- called ONCE PER SLOT on a sub-buffer view of that slot, seeded by
    `row_sample_seed(seed, tree_id)` (`pcg_rng.mojo`, the same fnv1a32
    chain with the RF lane's DEVIATION 400 high-half round). Slot `s` is
    `[s * slot_rows, (s + 1) * slot_rows)` where `slot_rows` is
    `n_sampled_rows` (sklearn's `max_samples`, None = `n_rows`), so a
    bootstrap slot is exactly `selected_rows.size()` wide. No synchronize:
    every kernel that reads the slot is queue-ordered behind the draw, as
    theirs is behind `uniformInt` on the stream.
    """
    var total_rows = g * Int(slot_rows)
    if not bootstrap:
        ctx.enqueue_function[row_ids_tiled_sequence_kernel](
            d_row_ids.unsafe_ptr(),
            Int32(total_rows),
            slot_rows,
            grid_dim=ceildiv(total_rows, 128),
            block_dim=128,
        )
        return
    for s in range(g):
        var slot = d_row_ids.create_sub_buffer[DType.int32](
            s * Int(slot_rows), Int(slot_rows)
        )
        launch_uniform_int(
            ctx,
            slot,
            Int(slot_rows),
            Int32(0),
            n_rows,
            UInt64(Int(row_sample_seed(seed, tree_ids[first + s]))),
        )
        _ = slot^
    # The ExtraTrees bootstrap-locality sort (MOJOLEARN_TREES_T09) was deleted
    # by lane/grid-prune (2026-10-07): unreachable on the board (et runs
    # bootstrap=False and returns above) and it put a host synchronize inside
    # the GPU fit. Recoverable at main ab554bb4a.
    _ = d_row_ids.unsafe_ptr()


def transpose_to_row_major_kernel(
    out_rm: MutPointer[Float32, MutAnyOrigin],
    in_cm: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    n_cols: Int32,
):
    """`out_rm[r * n_cols + c] = in_cm[c * n_rows + r]`, one element per
    thread, writes coalesced. A pure move."""
    var o = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nr = Int(n_rows)
    var nc = Int(n_cols)
    if o >= nr * nc:
        return
    var r = o // nc
    var c = o - r * nc
    out_rm[unsafe_offset=o] = in_cm[unsafe_offset = c * nr + r]


# TOMBSTONE: MOJOLEARN_ET_IDN_BINNED_ANY_WIDTH_OFF (removed) deleted 2026-10-07 by d631a057c; code recoverable at d631a057c^.
# Restore: git apply experiments/removed/MOJOLEARN_ET_IDN_BINNED_ANY_WIDTH_OFF.patch; record in docs/TOMBSTONES.md.
#: FAST on Apple, REGRESSION with the row-major tiled search on wide data:
#: the range and score passes read X as 16-bit codes over up to ET_BINS
#: quantile borders per feature (half the bytes per row). The range pass
#: publishes the borders of the node's lowest and highest codes, the
#: threshold is drawn in VALUE space from them as before, and every
#: threshold is snapped down to a border (`et_snap_code`): the score pass
#: compares codes against the border's code and `et_code_threshold_kernel`
#: stores the border itself, so the score, the partition and prediction
#: split the rows the same way (code(x) <= c  <=>  x <= q[c]). Measured on
#: the M4 at 1M rows: istellareg 86 -> 67 s, year 23.2 -> 18.0 s, RMSE equal
#: to float X (8-bit codes from 1024 sampled rows, or thresholds drawn in
#: code space, both moved RMSE).
#: The IDENTICAL arm of this search (`MOJOLEARN_IDN_ET_BINNED_U16`, fam2-forests
#: 2026-10-04) was a measured loser (2026-10-05 full-harness A/B: NVIDIA 1.064x,
#: AMD 1.025x slower, RMSE worse on Istella and Year; evidence
#: experiments/identical_speed/results/20261005/forest-et-decision/board.json)
#: and was DELETED with its host column (`HostBins`, host_binned.mojo) by lane
#: trees-small 2026-10-07 (docs/apple-fast/EXPERIMENTS.md row). FAST only now.
comptime ET_BINNED_REG = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
)
# TOMBSTONE: MOJOLEARN_ET_BINNED_OFF (old path of the FAST Apple binned default, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_BINNED_OFF.patch
comptime ET_BINS = ET_QSTRIDE
comptime ET_CODE = DType.uint16
#: FAST + Apple: binning applies at every width (the n_cols >= 64 gate was
#: removed as benchmark-tuned on 2026-10-04).
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_ET_BINNED (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_ET_BINNED.patch
comptime ET_CODE_TILE = 8
"""Features per block for the code passes (M4 istellareg: 4 -> 53 s, 8 -> 49 s, 16 -> 67 s, 32 -> 79 s)."""


# THE DEVICE RESCUE (fam2-forests 2026-10-04; unconditional since cpu3-trees,
# in IDENTICAL and FAST, every vendor): DEVIATION 205's rescue column is
# picked ON THE DEVICE. `ident_colids_kernel` writes the survey's columns,
# `rescue_pick_kernel` runs the constant test over the survey's cells in
# ascending column order with `rescue_pick`'s keyed draw, and the rescued
# search reads its column from `d_colids`; the host reads back one Int32 per
# surveyed node (riding the rescued search's own drain). The rescued search
# covers every surveyed node (a node with no varying column searches column
# 0, constant on its rows by the survey, and its split is left as the first
# search found it). Same columns, same splits as the host column. The old
# host walk (download `3 * n_sub * n_cols` cells, pick on the host, upload
# the columns) and its `MOJOLEARN_IDN_ET_RESCUE_DEVICE_OFF` arm are removed.


def ident_colids_kernel(
    out_colids: MutPointer[Int32, MutAnyOrigin],
    n_cells: Int32,
    n_cols: Int32,
):
    """`out_colids[node * n_cols + c] = c`: the survey's column table."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_cells):
        return
    out_colids[unsafe_offset=i] = Int32(i % Int(n_cols))


def rescue_pick_kernel(
    out_pick: MutPointer[Int32, MutAnyOrigin],
    out_colids: MutPointer[Int32, MutAnyOrigin],
    in_min: MutPointer[Float32, MutAnyOrigin],
    in_max: MutPointer[Float32, MutAnyOrigin],
    in_n_missing: MutPointer[Int32, MutAnyOrigin],
    work_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    tree_ids: MutPointer[Int32, MutAnyOrigin],
    n_sub: Int32,
    n_cols: Int32,
    seed: UInt64,
):
    """THE DEVICE RESCUE: one thread per surveyed node. Counts the
    node's non-constant columns over the survey's cells (`n_sub x n_cols`,
    ascending column order, `node_feature_is_constant`), draws
    `rescue_pick`'s index from `rescue_key(seed, tree, node)` and stores
    that column in `out_pick[node]` and `out_colids[node]` (the rescued
    search's `k = 1` column table). A node with no varying column stores
    -1 in `out_pick` and column 0 in `out_colids`."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(n_sub):
        return
    var nc = Int(n_cols)
    var rows = work_items[unsafe_offset=j].instances.count
    var count = 0
    for c in range(nc):
        var idx = j * nc + c
        var extent = FeatureRange(
            in_min[unsafe_offset=idx],
            in_max[unsafe_offset=idx],
            in_n_missing[unsafe_offset=idx],
        )
        if not node_feature_is_constant(extent, rows):
            count += 1
    if count == 0:
        out_pick[unsafe_offset=j] = Int32(-1)
        out_colids[unsafe_offset=j] = Int32(0)
        return
    var key = rescue_key(
        seed,
        tree_ids[unsafe_offset=j],
        UInt32(Int(work_items[unsafe_offset=j].idx)),
    )
    var gen = PCGenerator(key.seed, key.subsequence, UInt64(0))
    var u = Int(uniform_int_u32(gen, UInt32(0), UInt32(count)))
    var seen = 0
    var pick = Int32(0)
    for c in range(nc):
        var idx = j * nc + c
        var extent = FeatureRange(
            in_min[unsafe_offset=idx],
            in_max[unsafe_offset=idx],
            in_n_missing[unsafe_offset=idx],
        )
        if not node_feature_is_constant(extent, rows):
            if seen == u:
                pick = Int32(c)
            seen += 1
    out_pick[unsafe_offset=j] = pick
    out_colids[unsafe_offset=j] = pick


def et_code_threshold_kernel(
    q: MutPointer[Float32, MutAnyOrigin],
    c: MutPointer[Int32, MutAnyOrigin],
    quant: MutPointer[Float32, MutAnyOrigin],
    nbins: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var col = Int(c[unsafe_offset=i])
    if col < 0:
        return
    var t = et_snap_code(quant.unsafe_offset(col * ET_BINS), nbins[unsafe_offset=col], q[unsafe_offset=i])
    if t < 0:
        t = 0
    # The top code also holds every value above the sampled maximum
    # (`lower_bound_aspace` clamps), so `code <= top` is "every row": +inf.
    if t >= Int(nbins[unsafe_offset=col]) - 1:
        q[unsafe_offset=i] = Float32.MAX
        return
    q[unsafe_offset=i] = quant[unsafe_offset=col * ET_BINS + t]


def et_bin_rows_kernel(
    data: MutPointer[Float32, MutAnyOrigin],
    codes: MutPointer[Scalar[ET_CODE], MutAnyOrigin],
    quant: MutPointer[Float32, MutAnyOrigin],
    nbins: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
    n_cols: Int32,
):
    """Column-major X to row-major codes: `lower_bound` over the column's
    borders, clamped to the top code (RandomForest's `bin_dataset_kernel`,
    wider codes)."""
    var col = Int(block_idx.y)
    var nb = nbins[unsafe_offset=col]
    var qc = quant.unsafe_offset(col * ET_BINS)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_rows):
        return
    var v = data[unsafe_offset=col * Int(n_rows) + i]
    var lo = Int32(0)
    var hi = nb - 1
    while lo < hi:
        var mid = (lo + hi) // 2
        if qc[unsafe_offset=Int(mid)] >= v:
            hi = mid
        else:
            lo = mid + 1
    codes[unsafe_offset=i * Int(n_cols) + col] = Scalar[ET_CODE](Int(lo))


@fieldwise_init
struct DeviceDataset(Movable):
    """The dataset, resident on the device for a whole FOREST.

    ==================================================================
    DEVIATION BLOCK 184 -- CLOSED. The dataset is uploaded once per FIT,
    not once per tree.

    THEIRS: cuML's `Dataset` holds device pointers for the whole fit
    (`dataset.h:22-38`); every tree reads one resident copy.

    WHAT OURS DID FOR ONE ROUND: `train_classification_device` was
    written as a whole-tree entry point with no forest above it, so it
    allocated and filled `d_data` and `d_labels` on entry. An
    `n_trees`-tree forest therefore uploaded the same IMMUTABLE matrix
    `n_trees` times -- `n_trees - 1` redundant copies of
    `4*n_rows*n_cols + 4*n_rows` bytes, plus that many redundant host
    staging fills and `synchronize()` points.

    IT COULD NEVER HAVE BEEN A WRONG ANSWER, only redundant traffic:
    the matrix is immutable and every tree uploaded identical bytes.
    That is why it was allowed to stand for a round rather than being
    rushed -- and why closing it needed no re-checking of any result.

    THE SPLIT. `upload_dataset` is the old prologue; `_resident` is the
    old body. `train_classification_device` survives as a two-line
    wrapper so that `device_tree_check`, which fits ONE tree, is
    untouched and still exercises the same code. `row_ids` stays
    per-tree and per-call, because it is the one input that differs
    between trees -- see deviation 185, which measures that its `mut`
    is currently vacuous and pins the fact that makes it so.
    ==================================================================
    """

    var d_data: DeviceBuffer[DType.float32]
    var d_labels: DeviceBuffer[DType.int32]
    var n_rows: Int32
    var n_cols: Int32
    var n_classes: Int32
    var d_data_rm: DeviceBuffer[DType.float32]
    """A row-major copy of X for the FAST tiled search kernels, built by
    `ensure_row_major` only when a fit samples at least half the features;
    one element otherwise."""
    var has_rm: Bool
    var d_bins_rm: DeviceBuffer[ET_CODE]
    """ET_BINNED_REG: X as row-major 8-bit quantile codes (one element
    until `ensure_binned`)."""
    var d_quant: DeviceBuffer[DType.float32]
    """ET_BINNED_REG: the per-feature borders, `n_cols x ET_BINS`."""
    var d_nbins: DeviceBuffer[DType.int32]
    var has_bins: Bool
    var d_weights: DeviceBuffer[DType.int32]
    """lane sk-kernels: the classifier's fixed-point row weights
    (`et_quantize_weights_kernel`), one element until `set_row_weights`
    finds weights that are not all 1."""
    var weighted: Bool
    var min_weight_units: Int64
    """scikit-learn's min_weight_leaf in `d_weights` units (0: none)."""
    var weight_scale: Float64
    """lane sk-final: the power of two `d_weights` is quantized at (1.0
    until `set_row_weights` weights the fit)."""
    var n_outputs: Int32
    """lane trees-multi2: the label outputs of a multi-output classifier (1 for every other fit): `d_labels` then
    holds rows x `n_outputs` codes (row-major) and `n_classes` is `n_outputs * stride`."""
    var stride: Int32
    """lane trees-multi2: the classes of each output's accumulator block (the largest class count; `n_classes` for a
    one-output fit)."""
    var d_tscales: DeviceBuffer[DType.float32]
    """audit trees-multi2: a multi-output REGRESSOR's per-target scales, 2 x `n_outputs` Float32 words: `1 / s_o` (the
    power of two target o's labels are quantized at, read by the candidate pass, `multi_reg_gain_per_split`), then
    the target's leaf scale (the single-output leaf's `inv_scale`, `_leaf_multi_reg_body`). One word, unread, for
    every other fit."""
    var d_targets: DeviceBuffer[DType.float32]
    """(lane w722) a WEIGHTED regressor's raw targets, rows x `n_outputs` (its label plane holds the quantized w * y):
    a node of equal targets is a leaf (`pack_regression_splits_kernel`). One word, unread, for every other fit."""
    var target_scales: List[Float32]
    """(lane w702) a multi-output REGRESSOR's label scale per target, on the host (`target_label_scales` of the words
    above, before their upload): its trees' `target_scales`. Empty for every other fit."""
    var mono: List[EtMonoDevice]
    """(lane w707) a fit with scikit-learn's `monotonic_cst`: its one constraint state (mono_device.mojo). Empty for
    every other fit."""
    var x_nan: Bool
    """(lane w1101b) The uploaded X holds a NaN (and no infinity), as the upload's own device scan found it: set only
    where the image scans the plane it uploads (ensemble/device_finite.mojo FOREST_DEVICE_FINITE); False on every other
    build, where the fit's caller says so (`fit_classification_device`'s `missing`). The forest fits take their
    missing-value trainer on it, once per fit."""
    var tree_slot_rows: Int32
    """(lane w1343) above 0: `d_weights` holds a plane of `n_rows` words a tree of the next trainer call
    (`tree_weight_plane`; tree_balanced_device.mojo) and this is the rows a tree draws; 0 for every other fit."""
    var first_plane: Int
    """(lane w1343) the plane of the trainer's current group's first tree; 0 with one plane."""
    var d_tree_least: DeviceBuffer[DType.int64]
    """(lane w1343) a plane a tree: each tree's `min_weight_units`. One word, unread, for every other fit."""

    @always_inline
    def bins_active(self) -> Bool:
        return self.has_bins

    def weights_ptr(mut self) -> MutPointer[Int32, MutAnyOrigin]:
        """The weight plane the weighted kernels read (with a plane a tree, the current group's first)."""
        return self.d_weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(
            self.first_plane * Int(self.n_rows)
        )

    def tree_least_ptr(mut self) -> MutPointer[Int64, MutAnyOrigin]:
        """The least leaf weights of the current group's trees (unread without a plane a tree)."""
        return self.d_tree_least.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(self.first_plane)

    def keep_rows(
        mut self,
        ctx: DeviceContext,
        mut rows: DeviceBuffer[DType.int32],
        kept: Int,
    ) raises:
        """lane sk-weq-trees: the dataset becomes its `kept` rows `rows[0:kept]`
        (ascending, `core/weight_compact_device`): X (column-major) and the
        labels gathered on the device, `n_rows` the kept count. Called
        before any derived plane (row-major copy, bins, weights) exists."""
        var n = Int(self.n_rows)
        var cx = device_gather_rows_colmajor(
            ctx, self.d_data, n, Int(self.n_cols), rows, kept
        )
        if self.n_outputs > Int32(1):
            # lane trees-multi2: a multi-output classifier's codes, rows x n_outputs, gathered row by row (one
            # compare per drop for every other fit)
            var no = Int(self.n_outputs)
            var cm = ctx.enqueue_create_buffer[DType.int32](max(kept * no, 1))
            ctx.enqueue_function[et_gather_label_rows_kernel](
                cm.unsafe_ptr(), self.d_labels.unsafe_ptr(), rows.unsafe_ptr(), Int32(kept), Int32(no),
                grid_dim=ceildiv(max(kept * no, 1), 256), block_dim=256,
            )
            ctx.synchronize()
            self.d_data = cx^
            self.d_labels = cm^
            self.n_rows = Int32(kept)
            return
        var cl = device_gather_rows[DType.int32](ctx, self.d_labels, rows, kept)
        ctx.synchronize()
        self.d_data = cx^
        self.d_labels = cl^
        self.n_rows = Int32(kept)

    def drop_zero_weight_rows(
        mut self,
        ctx: DeviceContext,
        mut dw: DeviceBuffer[DType.float32],
    ) raises -> Int:
        """lane sk-weq-trees: scikit-learn's tree splitter keeps only the
        rows whose sample_weight is not zero (`_splitter.pyx`,
        `Splitter.init`), so a zero-weight row must shape nothing: not a
        node's row count, not a node's per-feature min/max (the random
        threshold's range), not the regression bins. The dataset and `dw`
        (its `n_rows` weights) become the nonzero-weight rows, found and
        gathered on the device. Returns the kept count; when no weight is
        zero nothing is touched, so such a fit keeps every bit. The callers
        call it only without bootstrap (a bootstrap draws by the weights)."""
        var n = Int(self.n_rows)
        if n <= 0:
            return n
        var rows = ctx.enqueue_create_buffer[DType.int32](n)
        var kept = device_nonzero_weight_rows(ctx, dw, n, rows)
        if kept > 0 and kept < n:
            var cw = device_gather_rows[DType.float32](ctx, dw, rows, kept)
            self.keep_rows(ctx, rows, kept)
            dw = cw^
        else:
            kept = n
        _ = rows^
        return kept

    def set_row_weights(
        mut self,
        ctx: DeviceContext,
        weights_addr: Int,
        min_weight_fraction: Float64,
        drop_zero_rows: Bool = False,
        draws: Int = 0,
    ) raises -> Bool:
        """`set_row_weights_device` on the caller's `n_rows` Float32 words
        (borrowed through this call), uploaded here, or (audit w1090da) copied
        from the hand-off slot a negative address names. `drop_zero_rows`
        (lane sk-weq-trees; the classifier passes `not bootstrap`) first
        drops the zero-weight rows (`drop_zero_weight_rows`). `draws`: the
        rows a tree's bootstrap draws, 0 without one."""
        var n = Int(self.n_rows)
        if weights_addr == 0 or n <= 0:
            return False
        var dw = ctx.enqueue_create_buffer[DType.float32](n)
        fold_x_fill(ctx, dw, weights_addr, n)
        if drop_zero_rows:
            _ = self.drop_zero_weight_rows(ctx, dw)
        var weighted = self.set_row_weights_device(ctx, dw, min_weight_fraction, draws)
        _ = dw^
        return weighted

    def set_row_weights_device(
        mut self,
        ctx: DeviceContext,
        mut dw: DeviceBuffer[DType.float32],
        min_weight_fraction: Float64,
        draws: Int = 0,
    ) raises -> Bool:
        """lane sk-kernels: the Float32 row weights `dw` (`n_rows` of them,
        already on the device; lane sk-weq-trees split the upload off into
        `set_row_weights`) checked on the device (`core/weight_scan_device`: finite, non-
        negative, positive total; all 1.0 leaves the fit unweighted and
        returns False) and quantized to Int32 units: `Int32(w * scale)`, the
        scale the power of two `choose_scale` picks for the weight total, so
        every class accumulator, and the node total the exact Gini key is
        shifted over, stays below 2^30. Truncation drops at most one unit per
        row. `min_weight_fraction` becomes `min_weight_units`, scikit-learn's
        `min_weight_fraction_leaf * total weight` in units, rounded up (a
        side's integer units reach the bound exactly when they reach its
        ceiling). Returns True when the fit is weighted.

        `draws` (0 without a bootstrap): the rows a tree draws. A bootstrap
        sums a row's units as often as it drew it, so the scale is then
        `choose_scale_drawn`'s, from the largest weight as well (one more
        launch, its word in the total's drain, once per such fit)."""
        var n = Int(self.n_rows)
        if n <= 0:
            return False
        var scan = device_scan_weights(ctx, dw, n, want_largest=draws > 0)
        if scan.bad:
            raise Error("sample weights must be finite and nonnegative")
        if not (scan.total > 0.0):
            raise Error("sample weights must have positive total")
        if scan.all_unit:
            return False
        var scale = choose_scale_drawn(scan.total, n, draws, scan.largest)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(1.7014118346046923e38):
            raise Error("sample weights exceed the Float32 fixed-point scale range")
        self.d_weights = ctx.enqueue_create_buffer[DType.int32](n)
        ctx.enqueue_function[et_quantize_weights_kernel](
            self.d_weights.unsafe_ptr(),
            dw.unsafe_ptr(),
            Float32(scale),
            Int32(n),
            grid_dim=ceildiv(n, 256),
            block_dim=256,
        )
        ctx.synchronize()
        self.weighted = True
        self.weight_scale = scale
        self.min_weight_units = Int64(0)
        if min_weight_fraction > 0.0:
            var units = min_weight_fraction * scan.total * scale
            var need = Int64(Int(units))
            if Float64(Int(need)) < units:
                need += 1
            self.min_weight_units = need
        return True

    def ensure_binned(mut self, ctx: DeviceContext) raises:
        """Build the row-major codes and their borders (RandomForest's
        `compute_quantiles`, then `et_bin_rows_kernel`): code c means
        `q[col][c-1] < x <= q[col][c]`, the top code also every larger x."""
        comptime if not ET_BINNED_REG:
            return
        if self.has_bins:
            return
        var nr = Int(self.n_rows)
        var nc = Int(self.n_cols)
        var qr: QuantileResult
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            qr = compute_quantiles(ctx, self.d_data, ET_BINS, nr, nc)
        else:
            from ensemble.decisiontree.batched_levelalgo.quantiles_fast import compute_quantiles_fast
            qr = compute_quantiles_fast(ctx, self.d_data, ET_BINS, nr, nc)
        self.d_quant = ctx.enqueue_create_buffer[DType.float32](nc * ET_BINS)
        self.d_nbins = ctx.enqueue_create_buffer[DType.int32](nc)
        ctx.enqueue_copy(
            dst_buf=self.d_quant,
            src_buf=qr.quantiles_array.create_sub_buffer[DType.float32](
                0, nc * ET_BINS
            ),
        )
        ctx.enqueue_copy(
            dst_buf=self.d_nbins,
            src_buf=qr.n_bins_array.create_sub_buffer[DType.int32](0, nc),
        )
        self.d_bins_rm = ctx.enqueue_create_buffer[ET_CODE](nr * nc)
        ctx.enqueue_function[et_bin_rows_kernel](
            self.d_data.unsafe_ptr(),
            self.d_bins_rm.unsafe_ptr(),
            self.d_quant.unsafe_ptr(),
            self.d_nbins.unsafe_ptr(),
            Int32(nr),
            Int32(nc),
            grid_dim=(ceildiv(nr, 256), nc, 1),
            block_dim=(256, 1, 1),
        )
        ctx.synchronize()
        _ = qr^
        self.has_bins = True

    def ensure_row_major(mut self, ctx: DeviceContext, k: Int) raises:
        """Build `d_data_rm` on the device when this build has a row-major
        consumer and the fit samples `2k >= n_cols` features: the tiled
        kernels read one row's sampled features from one row, which only
        saves traffic when most of the row is sampled (Apple M4, 1M rows:
        taxi and Istella-S regression 0.34 and 0.48, Istella-S
        classification at k = 15 of 220 slower, 1.81)."""
        comptime if not ET_RM_DATA:
            return
        if self.has_rm:
            return
        # ET_RM_NARROW: a row whose floats fit one cache line (ET_RM_LINE_BYTES)
        # also takes the row-major copy when a quarter of it is sampled.
        var narrow = False
        comptime if ET_RM_NARROW:
            comptime if ET_RM_NARROW_GENERAL:
                # FAST: no narrow term. A one-line row is still read whole
                # by the row-major copy (n_cols floats to use k), so the
                # byte rule is the wide one below, `2k >= n_cols`: at least
                # half the fetched bytes used. The quarter gate (`4k >=
                # n_cols`) landed on taxi's k = 4 of 16; removed as
                # benchmark-tuned on 2026-10-04, replacement UNMEASURED.
                narrow = False
            else:
                # IDENTICAL: main's line rule (lane/no-dim-idn,
                # ET_RM_LINE_BYTES) with the quarter gate.
                narrow = (
                    Int(self.n_cols) * 4 <= ET_RM_LINE_BYTES
                    and 4 * k >= Int(self.n_cols)
                )
        if 2 * k < Int(self.n_cols) and not narrow:
            return
        var nr = Int(self.n_rows)
        var nc = Int(self.n_cols)
        self.d_data_rm = ctx.enqueue_create_buffer[DType.float32](nr * nc)
        ctx.enqueue_function[transpose_to_row_major_kernel](
            self.d_data_rm.unsafe_ptr(),
            self.d_data.unsafe_ptr(),
            Int32(nr),
            Int32(nc),
            grid_dim=ceildiv(nr * nc, 256),
            block_dim=256,
        )
        self.has_rm = True

    def search_data_ptr(mut self) -> MutPointer[Float32, MutAnyOrigin]:
        """The matrix the range and score passes read."""
        # TOMBSTONE: MOJOLEARN_ET_ROW_MAJOR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
        # Restore: git apply experiments/removed/MOJOLEARN_ET_ROW_MAJOR.patch
        return self.d_data.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


from ensemble.device_layout import upload_forest_x, forest_x_from_device_rows
from ensemble.device_finite import FOREST_DEVICE_FINITE
from ensemble.device_missing import ForestMissingScan  # lane w1101b: the two-flag scan (a NaN told from an infinity)


def upload_dataset(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    class_ids: List[Int32],
    n_rows: Int32,
    n_cols: Int32,
    n_classes: Int32,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    labels_on_device: Bool = False,
    x_dev_rows: Int = 0,
) raises -> DeviceDataset:
    """Put the immutable half of the fit on the device, once. DEVIATION 184.

    `labels_on_device` (cpu3-trees): `class_ids` is ignored and `d_labels`
    is allocated but not written; `upload_dataset_labels_f32` fills it with
    `class_ids_device_kernel`.

    A nonzero `x_addr` borrows the caller's float32 block through this
    synchronous upload (DEVIATION 2481); `x_row_major` says it is ROW-major
    (the caller's C-order block, untouched). cpu-gpu-cleanup t-forest: the
    borrowed bytes go to the device as they are and the column-major plane
    is written there (`ensemble/device_layout.mojo`), the same words the
    host pinned-stage transpose (DEVIATION 2637) staged. Only with `x_addr`.

    A nonzero `x_dev_rows` (lane vdf-scope-trees2a, XF_FIT_ROWS) is the
    DEVICE address of the fit's ROW-major rows on `ctx` (the rows an image's
    device store took for the fit; the caller keeps them alive through this
    call): they are transposed in place on the device by the same kernel the
    row-major upload runs, so the plane holds the bytes of a row-major upload
    of the same rows gathered on the host. No host X."""
    if x_row_major and x_addr == 0:
        raise Error("upload_dataset: a row-major X must be a borrowed address")
    if x_addr == 0 and x_dev_rows == 0 and len(x_col_major) != Int(n_rows) * Int(n_cols):
        raise Error("x_col_major must be n_rows * n_cols long, column major")
    if not labels_on_device and len(class_ids) != Int(n_rows):
        raise Error("class_ids must be n_rows long")
    var count = Int(n_rows) * Int(n_cols)
    var boundary_times = StageTimes()
    var boundary_start = boundary_times.start()
    var d_data: DeviceBuffer[DType.float32]
    if x_dev_rows != 0:
        # XF_FIT_ROWS: a non-owning view of the caller's device rows.
        var raw = DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=x_dev_rows),
            max(count, 1), owning=False,
        )
        d_data = forest_x_from_device_rows(ctx, raw, Int(n_rows), Int(n_cols))
        _ = raw^  # the transpose above read it (synchronous)
    elif x_addr != 0:
        var source = MutPointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=x_addr
        )
        d_data = upload_forest_x(
            ctx, source, Int(n_rows), Int(n_cols), x_row_major
        )
    else:
        # A List caller (the checks): its column-major bytes are staged once.
        d_data = ctx.enqueue_create_buffer[DType.float32](count)
        var h_data = ctx.enqueue_create_host_buffer[DType.float32](count)
        ctx.synchronize()
        unsafe_memcpy(dest=h_data.unsafe_ptr(), src=x_col_major.unsafe_ptr(), count=count)
        ctx.enqueue_copy(dst_buf=d_data, src_ptr=h_data.unsafe_ptr())
        ctx.synchronize()
        _ = h_data^
    var d_labels = ctx.enqueue_create_buffer[DType.int32](Int(n_rows))
    var h_labels = ctx.enqueue_create_host_buffer[DType.int32](
        1 if labels_on_device else Int(n_rows)
    )
    ctx.synchronize()
    if not labels_on_device:
        unsafe_memcpy(
            dest=h_labels.unsafe_ptr(),
            src=class_ids.unsafe_ptr(),
            count=Int(n_rows),
        )
        ctx.enqueue_copy(dst_buf=d_labels, src_ptr=h_labels.unsafe_ptr())
    var d_data_rm = ctx.enqueue_create_buffer[DType.float32](1)
    # FAST on Apple (lane apple-fast-rfet-scan): the non-finite refusal is
    # this device scan of the uploaded X; the Python fit skips its host scan
    # (`trees_device_finite_scan`). See ensemble/device_finite.mojo.
    # (lane w1101b) the same launch with two flags (ensemble/device_missing.mojo): an infinity refused in the words the
    # one-flag scan raised, a NaN a missing value the fit's trainer takes (`DeviceDataset.x_nan`)
    var x_nan = False
    comptime if FOREST_DEVICE_FINITE:
        var fscan = ForestMissingScan(ctx)
        fscan.enqueue(ctx, d_data, count)
        ctx.synchronize()
        try:
            fscan.refuse_infinity()
        except problem:
            raise Error("upload_dataset: " + String(problem))
        x_nan = fscan.any_nan()
    else:
        ctx.synchronize()
    _ = h_labels^
    boundary_times.stop_host("boundary_dataset_upload", boundary_start)
    boundary_times.report()
    var d_bins_rm = ctx.enqueue_create_buffer[ET_CODE](1)
    var d_quant = ctx.enqueue_create_buffer[DType.float32](1)
    var d_nbins = ctx.enqueue_create_buffer[DType.int32](1)
    var d_weights = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.synchronize()
    return DeviceDataset(
        d_data^, d_labels^, n_rows, n_cols, n_classes, d_data_rm^, False,
        d_bins_rm^, d_quant^, d_nbins^, False, d_weights^, False, Int64(0),
        Float64(1.0), Int32(1), n_classes, ctx.enqueue_create_buffer[DType.float32](1),
        ctx.enqueue_create_buffer[DType.float32](1), List[Float32](),
        List[EtMonoDevice](), x_nan, Int32(0), 0, ctx.enqueue_create_buffer[DType.int64](1),
    )


def et_quantize_weights_kernel(
    out_q: MutPointer[Int32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    scale: Float32,
    n_in: Int32,
):
    """lane sk-kernels: `out_q[i] = Int32(w[i] * scale)`, one thread per
    row. `scale` is a power of two, so the product is exact and the
    truncation is the same word on every vendor and on the host column."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        out_q[unsafe_offset=i] = Int32(Int(w[unsafe_offset=i] * scale))


def class_ids_device_kernel(
    out_ids: MutPointer[Int32, MutAnyOrigin],
    labels: MutPointer[Float32, MutAnyOrigin],
    first_bad: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
    n_classes: Int32,
):
    """cpu3-trees: `class_ids_for` (`randomforest.mojo`) on the device, one
    thread per row. The id is the SAME truncation (`Int(label)`); a label
    whose truncation falls outside `[0, n_classes)` (or a NaN) stores 0 and
    lowers `first_bad[0]` to its row (an integer minimum: order-free)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_rows):
        return
    var v = labels[unsafe_offset=i]
    if v > Float32(-1.0) and v < Float32(Int(n_classes)):
        out_ids[unsafe_offset=i] = Int32(Int(v))
    else:
        out_ids[unsafe_offset=i] = Int32(0)
        _ = Atomic[Int32].min(first_bad, Int32(i))


def upload_dataset_labels_f32(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    labels: List[Float32],
    n_rows: Int32,
    n_cols: Int32,
    n_classes: Int32,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    x_dev_rows: Int = 0,
    y_dev: Int = 0,
) raises -> DeviceDataset:
    """`upload_dataset` with the float labels converted to class ids ON THE
    DEVICE (cpu3-trees: the host `class_ids_for` row loop left the GPU fit).
    The labels cross the bus once as the caller's float32 words; the ids are
    `class_ids_device_kernel`'s, the same truncation as the host column's
    `class_ids_for`, so no bit moves. One Int32 comes back: the first row
    whose label is out of range, refused with `class_ids_for`'s message.

    A nonzero `y_dev` (lane vdf2-tail2, XF_FIT_ROWS) is the DEVICE address
    of the fit's `n_rows` float32 labels on `ctx` (taken on the device out of
    the image's store; `labels` then empty): the kernel reads them there and
    the refusal reads its one label back. No host labels."""
    if y_dev == 0 and len(labels) != Int(n_rows):
        raise Error(
            "labels must be n_rows long; got "
            + String(len(labels))
            + " for n_rows="
            + String(n_rows)
        )
    var dataset = upload_dataset(
        ctx, x_col_major, List[Int32](), n_rows, n_cols, n_classes,
        x_addr=x_addr, x_row_major=x_row_major, labels_on_device=True,
        x_dev_rows=x_dev_rows,
    )
    var n = Int(n_rows)
    var d_lf: DeviceBuffer[DType.float32]
    var h_lf = ctx.enqueue_create_host_buffer[DType.float32](1 if y_dev != 0 else n)
    var d_bad = ctx.enqueue_create_buffer[DType.int32](1)
    var h_bad = ctx.enqueue_create_host_buffer[DType.int32](1)
    if y_dev != 0:
        d_lf = DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y_dev), max(n, 1), owning=False,
        )
        ctx.synchronize()
    else:
        d_lf = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.synchronize()
        unsafe_memcpy(dest=h_lf.unsafe_ptr(), src=labels.unsafe_ptr(), count=n)
        ctx.enqueue_copy(dst_buf=d_lf, src_ptr=h_lf.unsafe_ptr())
    ctx.enqueue_memset(d_bad, Int32(n))
    ctx.enqueue_function[class_ids_device_kernel](
        dataset.d_labels.unsafe_ptr(),
        d_lf.unsafe_ptr(),
        d_bad.unsafe_ptr(),
        n_rows,
        n_classes,
        grid_dim=ceildiv(n, 256),
        block_dim=256,
    )
    ctx.enqueue_copy(dst_buf=h_bad, src_buf=d_bad)
    ctx.synchronize()
    var bad = Int(h_bad.unsafe_ptr()[unsafe_offset=0])
    var bad_label = Float32(0.0)
    if bad < n:
        if y_dev != 0:
            # the refusal's one label, read back from the device
            ctx.enqueue_copy(dst_buf=h_lf, src_buf=d_lf.create_sub_buffer[DType.float32](bad, 1))
            ctx.synchronize()
            bad_label = h_lf.unsafe_ptr()[unsafe_offset=0]
        else:
            bad_label = labels[bad]
    _ = d_lf^
    _ = h_lf^
    _ = d_bad^
    _ = h_bad^
    if bad < n:
        raise Error(
            "label "
            + String(bad_label)
            + " at row "
            + String(bad)
            + " truncates to class id "
            + String(Int(bad_label))
            + ", which is outside [0, "
            + String(n_classes)
            + "). The device score kernel would index its shared"
            " accumulator out of bounds; refused by name."
        )
    return dataset^


def class_codes_check_kernel(
    ids: MutPointer[Int32, MutAnyOrigin],
    first_bad: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
    n_classes: Int32,
):
    """Lane vdf-scope-trees3: `class_ids_device_kernel` for labels that are
    already int32 class codes (the forest member's ExtraTrees classifier). A
    code in `[0, n_classes)` is its own class id (the float path's truncation
    of the same code's float32 gives it back: codes stay below 2^24); one
    outside stores 0 and lowers `first_bad[0]` to its row (an integer
    minimum: order-free), as that kernel does."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_rows):
        return
    var v = ids[unsafe_offset=i]
    if v < Int32(0) or v >= n_classes:
        ids[unsafe_offset=i] = Int32(0)
        _ = Atomic[Int32].min(first_bad, Int32(i))


def upload_dataset_codes_i32(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    codes_addr: Int,
    n_rows: Int32,
    n_cols: Int32,
    n_classes: Int32,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    x_dev_rows: Int = 0,
    codes_dev: Int = 0,
) raises -> DeviceDataset:
    """`upload_dataset_labels_f32` for labels that are `n_rows` int32 class
    codes at `codes_addr` (lane vdf-scope-trees3; the caller keeps them alive
    through the call): they cross the bus once as the caller's int32 words
    straight into the dataset's class ids, and their range is checked on the
    device (`class_codes_check_kernel`). No host cast to float32 and no float
    staging list: the same class ids, so the same forest. One Int32 comes
    back: the first row whose code is out of range, refused by name.

    A nonzero `codes_dev` (lane vdf2-tail2, XF_FIT_ROWS) is the DEVICE
    address of the `n_rows` int32 codes on `ctx` (taken on the device out of
    the image's store; `codes_addr` is then not read): one device copy into
    the class ids, and the refusal reads its one code back. No host codes."""
    if codes_addr == 0 and codes_dev == 0:
        raise Error("class codes: null int32 buffer address")
    var dataset = upload_dataset(
        ctx, x_col_major, List[Int32](), n_rows, n_cols, n_classes,
        x_addr=x_addr, x_row_major=x_row_major, labels_on_device=True,
        x_dev_rows=x_dev_rows,
    )
    var n = Int(n_rows)
    var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_addr)
    var h_ids = ctx.enqueue_create_host_buffer[DType.int32](1 if codes_dev != 0 else n)
    var d_bad = ctx.enqueue_create_buffer[DType.int32](1)
    var h_bad = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    var ids = dataset.d_labels.create_sub_buffer[DType.int32](0, n)
    if codes_dev != 0:
        var src = DeviceBuffer[DType.int32](
            ctx, MutPointer[Int32, MutAnyOrigin](unsafe_from_address=codes_dev), max(n, 1), owning=False,
        )
        ctx.enqueue_copy(dst_buf=ids, src_buf=src.create_sub_buffer[DType.int32](0, n))
        ctx.synchronize()
        _ = src^
    else:
        # DEVIATION 2481's bulk typed copy into pinned memory, then one upload.
        unsafe_memcpy(dest=h_ids.unsafe_ptr(), src=codes, count=n)
        ctx.enqueue_copy(dst_buf=ids, src_ptr=h_ids.unsafe_ptr())
    ctx.enqueue_memset(d_bad, Int32(n))
    ctx.enqueue_function[class_codes_check_kernel](
        dataset.d_labels.unsafe_ptr(),
        d_bad.unsafe_ptr(),
        n_rows,
        n_classes,
        grid_dim=ceildiv(n, 256),
        block_dim=256,
    )
    ctx.enqueue_copy(dst_buf=h_bad, src_buf=d_bad)
    ctx.synchronize()
    var bad = Int(h_bad.unsafe_ptr()[unsafe_offset=0])
    var bad_code = Int32(0)
    if bad < n:
        if codes_dev != 0:
            # the refusal's one code, read back from the caller's device codes
            # (the class ids above zeroed it)
            var src = DeviceBuffer[DType.int32](
                ctx, MutPointer[Int32, MutAnyOrigin](unsafe_from_address=codes_dev), max(n, 1), owning=False,
            )
            ctx.enqueue_copy(dst_buf=h_bad, src_buf=src.create_sub_buffer[DType.int32](bad, 1))
            ctx.synchronize()
            bad_code = h_bad.unsafe_ptr()[unsafe_offset=0]
            _ = src^
        else:
            bad_code = codes[unsafe_offset=bad]
    _ = ids^
    _ = h_ids^
    _ = d_bad^
    _ = h_bad^
    if bad < n:
        raise Error(
            "class code "
            + String(bad_code)
            + " at row "
            + String(bad)
            + " is outside [0, "
            + String(n_classes)
            + "). The device score kernel would index its shared"
            " accumulator out of bounds; refused by name."
        )
    return dataset^


def et_gather_label_rows_kernel(
    dst: MutPointer[Int32, MutAnyOrigin],
    src: MutPointer[Int32, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin],
    kept: Int32,
    width: Int32,
):
    """lane trees-multi2: one thread a code: the kept rows' `width` codes (rows x width, row-major) gathered row by
    row (`dst[i * width + o] = src[rows[i] * width + o]`), the multi-output form of `device_gather_rows`."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var w = Int(width)
    if t >= Int(kept) * w:
        return
    var i = t // w
    var o = t - i * w
    dst[unsafe_offset=t] = src[unsafe_offset=Int(rows[unsafe_offset=i]) * w + o]


def upload_dataset_codes_multi(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    codes_addr: Int,
    n_rows: Int32,
    n_cols: Int32,
    n_outputs: Int32,
    stride: Int32,
    x_addr: Int = 0,
    x_row_major: Bool = False,
) raises -> DeviceDataset:
    """lane trees-multi2: a MULTI-OUTPUT classifier's dataset: X as `upload_dataset` puts it, the labels the
    `n_rows` x `n_outputs` int32 codes at `codes_addr` (row-major; the caller keeps them alive through the call),
    one upload straight into `d_labels`, each code's range [0, `stride`) checked on the device
    (`class_codes_check_kernel` over the rows x outputs words: the first bad word's index comes back), the class
    count `n_outputs * stride` (the accumulators a cell: at most ET_MULTI_MAX_ACC, refused by name before any
    kernel; above DEVICE_MAX_ACC the WIDE passes), `n_outputs` and `stride` recorded for the score, finalize,
    candidate and leaf passes."""
    if codes_addr == 0:
        raise Error("class codes: null int32 buffer address")
    if n_outputs < Int32(2) or stride < Int32(1):
        raise Error("a multi-output ExtraTrees fit needs two or more outputs and a class stride")
    var n_acc = Int(n_outputs) * Int(stride)
    if n_acc > ET_MULTI_MAX_ACC:
        # audit trees-multi2 B: the WIDE passes take any cell up to ET_MULTI_MAX_ACC (its docstring: memory)
        raise Error(
            "the ExtraTrees builder holds at most " + String(ET_MULTI_MAX_ACC) + " class accumulators a cell; a "
            + "multi-output fit needs n_outputs x the largest class count = " + String(n_acc)
        )
    var dataset = upload_dataset(
        ctx, x_col_major, List[Int32](), n_rows, n_cols, Int32(n_acc),
        x_addr=x_addr, x_row_major=x_row_major, labels_on_device=True,
    )
    var words = Int(n_rows) * Int(n_outputs)
    dataset.d_labels = ctx.enqueue_create_buffer[DType.int32](max(words, 1))
    dataset.n_outputs = n_outputs
    dataset.stride = stride
    # (lane w1090i) a negative `codes_addr` is the word of the codes' hand-off slot: one device copy, no host word staged
    var lent = codes_addr < 0
    var h_ids = ctx.enqueue_create_host_buffer[DType.int32](1 if lent else max(words, 1))
    var d_bad = ctx.enqueue_create_buffer[DType.int32](1)
    var h_bad = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.synchronize()
    var ids = dataset.d_labels.create_sub_buffer[DType.int32](0, words)
    if lent:
        fold_x_fill_i32(ctx, ids, codes_addr, words)
    else:
        unsafe_memcpy(dest=h_ids.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_addr),
                      count=words)
        ctx.enqueue_copy(dst_buf=ids, src_ptr=h_ids.unsafe_ptr())
    ctx.enqueue_memset(d_bad, Int32(words))
    ctx.enqueue_function[class_codes_check_kernel](
        dataset.d_labels.unsafe_ptr(), d_bad.unsafe_ptr(), Int32(words), stride,
        grid_dim=ceildiv(max(words, 1), 256), block_dim=256,
    )
    ctx.enqueue_copy(dst_buf=h_bad, src_buf=d_bad)
    ctx.synchronize()
    var bad = Int(h_bad.unsafe_ptr()[unsafe_offset=0])
    _ = ids^
    _ = h_ids^
    _ = d_bad^
    _ = h_bad^
    if bad < words:
        var told = String("")  # (a slot's code is not read back: its place is named)
        if not lent:
            told = String(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_addr)[unsafe_offset=bad]) + " "
        raise Error(
            "class code " + told + "at row " + String(bad // Int(n_outputs)) + ", output "
            + String(bad % Int(n_outputs)) + " is outside [0, " + String(stride) + "). The device score kernel "
            + "would index its shared accumulator out of bounds; refused by name."
        )
    return dataset^


def _labels_into(
    ctx: DeviceContext,
    d_y: DeviceBuffer[DType.float32],
    h_y: HostBuffer[DType.float32],
    y: List[Float32],
    y_dev: Int,
    n: Int,
) raises:
    """The regressor's `n` float32 labels into `d_y` on `ctx`: the host list
    through the pinned stage `h_y` (DEVIATION 2481's bulk copy, then one
    upload), or, for a nonzero `y_dev` (lane vdf2-tail2), one device copy of
    the labels already on the device. The same words either way."""
    if n <= 0:
        return
    if y_dev != 0:
        var src = DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y_dev), n, owning=False,
        )
        ctx.enqueue_copy(dst_buf=d_y.create_sub_buffer[DType.float32](0, n), src_buf=src)
        ctx.synchronize()
        _ = src^
        return
    unsafe_memcpy(dest=h_y.unsafe_ptr(), src=y.unsafe_ptr(), count=n)
    ctx.enqueue_copy(dst_buf=d_y, src_ptr=h_y.unsafe_ptr())


def label_scale_exponent(scale: Float64) raises -> Int:
    """`e` with `scale == 2^e`: `choose_scale` returns a power of two
    (DEVIATION 135), read here from its binary64 exponent field. Refused
    outside [2^-126, 2^126]: the fit carries `1 / scale` as a Float32, which
    must be a normal number (a subnormal or zero inverse would turn every
    leaf into 0, or into different words on a device that flushes); that
    is targets whose magnitudes sum below about 2^-96 or above about 2^156."""
    var b = bitcast[DType.uint64](scale)
    if (b & UInt64(0x000FFFFFFFFFFFFF)) != UInt64(0) or scale <= 0.0:
        raise Error("label scale " + String(scale) + " is not a power of two")
    var e = Int((b >> UInt64(52)) & UInt64(0x7FF)) - 1023
    if e < -126 or e > 126:
        raise Error("the targets exceed the Float32 fixed-point scale range")
    return e


def quantize_labels_device_kernel(
    out_q: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    scale_exp: Int32,
):
    """cpu3-trees: `quantize(Float64(y) * scale)` (DEVIATION 135) on the
    device, one thread per row, in integers. `scale` is `2^scale_exp`, so the
    binary64 product is exact and its truncation toward zero is the float's
    significand shifted by its exponent plus `scale_exp`, sign applied after:
    the same Int32 as the host column's multiply-and-truncate
    (`quantize_labels_host`), with no float operation on any vendor."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_rows):
        return
    out_q[unsafe_offset=i] = quantize_label_word(y[unsafe_offset=i], Int(scale_exp))


@always_inline
def quantize_label_word(v: Float32, scale_exp: Int) -> Int32:
    """The one body of `quantize_labels_device_kernel` (audit trees-multi2: moved out of the kernel unchanged so the
    multi-output regressor's per-target quantization, on the device and on the host column, runs the same
    statements): `quantize(Float64(v) * 2^scale_exp)` in integers, truncation toward zero, sign applied after."""
    var bits = bitcast[DType.uint32](v)
    var e = Int((bits >> UInt32(23)) & UInt32(0xFF))
    var sig = Int64(Int(bits & UInt32(0x7FFFFF)))
    if e == 0:
        e = 1
    else:
        sig = sig | Int64(0x800000)
    var sh = e - 150 + Int(scale_exp)
    var q = Int64(0)
    if sh >= 0:
        # the scale bounds every |y| * scale below 2^31 (DEVIATION 135), so a
        # valid label never shifts past 7 here; the cap only keeps the shift
        # defined
        if sh < 40:
            q = sig << Int64(sh)
    elif sh > -24:
        q = sig >> Int64(-sh)
    if (bits >> UInt32(31)) != UInt32(0):
        q = -q
    return q.cast[DType.int32]()


def et_targets_columns_kernel[WEIGHTED: Bool](
    out_z: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    t_in: Int32,
):
    """audit trees-multi2: a multi-output regressor's targets (`y` rows x t, row-major) as t contiguous columns
    (`out_z[o * n + i]`), WEIGHTED each `weighted_label(w[i], y[i * t + o])` (the single-output weighted
    regressor's one body); one thread a word. Each column is then one span for the blocked magnitude sum
    (`device_abs_sum_blocked`) the target's scale is chosen from, as a single-output fit's is."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    var t = Int(t_in)
    if g >= n * t:
        return
    var o = g // n
    var i = g - o * n
    var v = y[unsafe_offset=i * t + o]
    comptime if WEIGHTED:
        v = weighted_label(w[unsafe_offset=i], v)
    out_z[unsafe_offset=g] = v


def quantize_target_column_kernel(
    out_q: MutPointer[Int32, MutAnyOrigin],
    z: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    t_in: Int32,
    o_in: Int32,
    scale_exp: Int32,
):
    """audit trees-multi2: target `o_in`'s column `z` (n words) quantized at `2^scale_exp` into the row-major
    rows x t labels (`out_q[i * t + o]`), `quantize_label_word` (the single-output kernel's body); one thread a row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    out_q[unsafe_offset=i * Int(t_in) + Int(o_in)] = quantize_label_word(z[unsafe_offset=i], Int(scale_exp))


def et_gather_f32_rows_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin],
    kept: Int32,
    width: Int32,
):
    """audit trees-multi2: `et_gather_label_rows_kernel` for float32 words: the kept rows' `width` targets (rows x
    width, row-major) gathered row by row; one thread a word."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var w = Int(width)
    if g >= Int(kept) * w:
        return
    var i = g // w
    var o = g - i * w
    dst[unsafe_offset=g] = src[unsafe_offset=Int(rows[unsafe_offset=i]) * w + o]


def upload_dataset_targets_multi(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    y_addr: Int,
    n_rows: Int32,
    n_cols: Int32,
    n_targets: Int32,
    weights_addr: Int,
    min_weight_fraction: Float64,
    drop_zero_rows: Bool,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    draws: Int = 0,
) raises -> DeviceDataset:
    """audit trees-multi2: a MULTI-OUTPUT regressor's dataset (`upload_dataset_labels_quantized_weighted` target by
    target). X as `upload_dataset` puts it; `y_addr` the caller's host float32 targets, `n_rows` x `n_targets`
    row-major, borrowed through this call; `weights_addr` (0: none) the per-row weights. On the device: the
    zero-weight drop (`drop_zero_rows`, the caller passes `not bootstrap`), the weights' check and quantization
    (`set_row_weights_device`, all 1.0 an unweighted fit), each target's `z` (`weighted_label`, or y itself) as
    one column, then per target its scale `choose_scale(sum |z_o|, n)` from the blocked device sum (one word back:
    the targets are a driver loop, a few per fit) and its labels quantized into the row-major rows x t plane. Every
    target keeps its own scale (a common one would truncate a small-valued target next to a large one). The scales go
    to `d_tscales`: `1 / s_o` for the candidate pass, then the leaf scale (`1 / s_o`, or weighted
    `1 / weighted_label_scale_ratio(s_o, weight scale)`), the single-output fit's `inv_scale` per target. `draws` (0
    without a bootstrap): the rows a tree draws; a bootstrap's label scales and weight scale are
    `choose_scale_drawn`'s (a row's units enter a sum as often as it was drawn)."""
    var t = Int(n_targets)
    if y_addr == 0:
        raise Error("multi-output targets: null float32 buffer address")
    if t < 2:
        raise Error("a multi-output ExtraTrees regressor fit needs two or more targets")
    if t > ET_MULTI_MAX_ACC:
        raise Error(
            "the ExtraTrees builder holds at most " + String(ET_MULTI_MAX_ACC) + " target sums a cell; the fit has "
            + String(t) + " targets"
        )
    var dataset = upload_dataset(
        ctx, x_col_major, List[Int32](), n_rows, n_cols, 1,
        x_addr=x_addr, x_row_major=x_row_major, labels_on_device=True,
    )
    var n = Int(n_rows)
    var d_y = ctx.enqueue_create_buffer[DType.float32](max(n * t, 1))
    var d_w = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    ctx.synchronize()
    if n > 0:
        fold_x_fill(ctx, d_y, y_addr, n * t)  # (lane w1090d: a host address, or the targets' hand-off slot)
    var has_w = weights_addr != 0 and n > 0
    if has_w:
        fold_x_fill(ctx, d_w, weights_addr, n)  # (lane w1107: a host address, or the weights' hand-off slot)
    if drop_zero_rows and has_w:
        var rows = ctx.enqueue_create_buffer[DType.int32](n)
        var kept = device_nonzero_weight_rows(ctx, d_w, n, rows)
        if kept > 0 and kept < n:
            var cy = ctx.enqueue_create_buffer[DType.float32](kept * t)
            ctx.enqueue_function[et_gather_f32_rows_kernel](
                cy.unsafe_ptr(), d_y.unsafe_ptr(), rows.unsafe_ptr(), Int32(kept), Int32(t),
                grid_dim=ceildiv(kept * t, 256), block_dim=256,
            )
            var cw = device_gather_rows[DType.float32](ctx, d_w, rows, kept)
            dataset.keep_rows(ctx, rows, kept)
            d_y = cy^
            d_w = cw^
            n = kept
        _ = rows^
    var weighted = False
    if has_w:
        weighted = dataset.set_row_weights_device(ctx, d_w, min_weight_fraction, draws)
    var d_z = ctx.enqueue_create_buffer[DType.float32](max(n * t, 1))
    dataset.d_labels = ctx.enqueue_create_buffer[DType.int32](max(n * t, 1))
    if n > 0:
        if weighted:
            ctx.enqueue_function[et_targets_columns_kernel[True]](
                d_z.unsafe_ptr(), d_y.unsafe_ptr(), d_w.unsafe_ptr(), Int32(n), Int32(t),
                grid_dim=ceildiv(n * t, 256), block_dim=256,
            )
        else:
            ctx.enqueue_function[et_targets_columns_kernel[False]](
                d_z.unsafe_ptr(), d_y.unsafe_ptr(), d_w.unsafe_ptr(), Int32(n), Int32(t),
                grid_dim=ceildiv(n * t, 256), block_dim=256,
            )
    var scales = List[Float32](length=2 * t, fill=Float32(0))
    for o in range(t):  # driver-loop: over targets (each target's scale: one blocked sum, one word back)
        if n > 0:
            var column = d_z.create_sub_buffer[DType.float32](o * n, n)
            var bounds = device_label_bounds(ctx, column, n, draws > 0)
            var s = choose_scale_drawn(bounds.total, n, draws, bounds.largest)
            var e = label_scale_exponent(s)
            ctx.enqueue_function[quantize_target_column_kernel](
                dataset.d_labels.unsafe_ptr(), column.unsafe_ptr(), Int32(n), Int32(t), Int32(o), Int32(e),
                grid_dim=ceildiv(n, 256), block_dim=256,
            )
            ctx.synchronize()
            _ = column^
            scales[o] = Float32(1.0 / s)
            var leaf_scale = s
            if weighted:
                leaf_scale = weighted_label_scale_ratio(s, dataset.weight_scale)
            scales[t + o] = Float32(1.0 / leaf_scale)
    dataset.d_tscales = ctx.enqueue_create_buffer[DType.float32](2 * t)
    ctx.enqueue_copy(
        dst_buf=dataset.d_tscales,
        src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(scales.unsafe_ptr())),
    )
    ctx.synchronize()
    dataset.target_scales = target_label_scales(  # (lane w702) for the trees' leaf moments
        MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(scales.unsafe_ptr())), t)
    _ = scales^
    if weighted:
        swap(dataset.d_targets, d_y)  # (lane w722) kept for the fit: moved, not copied
    _ = d_y^
    _ = d_w^
    _ = d_z^
    dataset.n_outputs = n_targets
    dataset.stride = Int32(1)
    return dataset^


def upload_dataset_labels_quantized(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    y: List[Float32],
    n_rows: Int32,
    n_cols: Int32,
    mut scale_out: Float64,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    x_dev_rows: Int = 0,
    y_dev: Int = 0,
    draws: Int = 0,
) raises -> DeviceDataset:
    """`upload_dataset` for a regressor with the labels QUANTIZED ON THE
    DEVICE (cpu3-trees: the host `quantize_labels_host` row loops left the GPU
    fit). y crosses the bus once as the caller's float32 words; the scale's
    `sum |y|` is `core/abs_sum_blocked`'s fixed-order device sum (one word
    back; `quantize_labels_host` restates it with `host_abs_sum_blocked`),
    `choose_scale` runs on that one scalar, and `quantize_labels_device_kernel`
    writes the Int32 labels into the dataset. The scale is returned in
    `scale_out` for the leaf values.

    A nonzero `y_dev` (lane vdf2-tail2, XF_FIT_ROWS) is the DEVICE address
    of the `n_rows` float32 labels on `ctx` (`y` then empty): one device copy
    in place of the upload. No host labels; the same words.

    `draws` (0 without a bootstrap): the rows a tree draws; the scale is then
    `choose_scale_drawn`'s, so a node's label sum stays inside its slot
    however often the bootstrap draws the row with the largest |y|."""
    if y_dev == 0 and len(y) != Int(n_rows):
        raise Error(
            "labels must be n_rows long; got "
            + String(len(y))
            + " for n_rows="
            + String(n_rows)
        )
    var dataset = upload_dataset(
        ctx, x_col_major, List[Int32](), n_rows, n_cols, 1,
        x_addr=x_addr, x_row_major=x_row_major, labels_on_device=True,
        x_dev_rows=x_dev_rows,
    )
    var n = Int(n_rows)
    var d_y = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var h_y = ctx.enqueue_create_host_buffer[DType.float32](1 if y_dev != 0 else max(n, 1))
    ctx.synchronize()
    _labels_into(ctx, d_y, h_y, y, y_dev, n)
    # reads back one word, so the upload above has landed after it
    var bounds = device_label_bounds(ctx, d_y, n, draws > 0)
    var scale = choose_scale_drawn(bounds.total, n, draws, bounds.largest)
    var e = label_scale_exponent(scale)
    if n > 0:
        ctx.enqueue_function[quantize_labels_device_kernel](
            dataset.d_labels.unsafe_ptr(),
            d_y.unsafe_ptr(),
            n_rows,
            Int32(e),
            grid_dim=ceildiv(n, 256),
            block_dim=256,
        )
    ctx.synchronize()
    _ = d_y^
    _ = h_y^
    scale_out = scale
    return dataset^


def weighted_label_scale_ratio(label_scale: Float64, weight_scale: Float64) raises -> Float64:
    """lane sk-final: the weighted regressor's leaf scale, `label_scale /
    weight_scale` (both powers of two, so the quotient is exact), such that
    `Float32(1 / ratio)` turns a leaf's `Z / W` back into the label's units.
    Refused when that reciprocal leaves the normal Float32 range."""
    var ratio = label_scale / weight_scale
    var inv = 1.0 / ratio
    if inv < Float64(1.1754943508222875e-38) or inv > Float64(1.7014118346046923e38):
        raise Error(
            "sample weights and targets exceed the Float32 fixed-point scale range"
        )
    return ratio


def upload_dataset_labels_quantized_weighted(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    y: List[Float32],
    n_rows: Int32,
    n_cols: Int32,
    weights_addr: Int,
    min_weight_fraction: Float64,
    mut scale_out: Float64,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    drop_zero_rows: Bool = False,
    x_dev_rows: Int = 0,
    y_dev: Int = 0,
    draws: Int = 0,
) raises -> DeviceDataset:
    """lane sk-final: `upload_dataset_labels_quantized` for a regressor with
    per-row weights (`weights_addr`: `n_rows` float32 words, borrowed
    through this call). `DeviceDataset.set_row_weights` checks and quantizes
    the weights (all 1.0: the unweighted fit, with `scale_out` the label
    scale and nothing else changed). Otherwise the labels the score and leaf
    passes read are `z = ftz(w * y)` (`weighted_labels_kernel`), whose
    scale is chosen from `sum |z|` exactly as an unweighted fit's is from
    `sum |y|`, so every node's Z stays inside the 2^30 slot, and
    `scale_out` is `weighted_label_scale_ratio(label scale, weight scale)`:
    a leaf's `Z / W` times `Float32(1 / scale_out)` is its weighted mean.

    lane sk-weq-trees: `drop_zero_rows` (the caller passes `not bootstrap`)
    first drops the zero-weight rows from X, y and the weights on the
    device (`DeviceDataset.drop_zero_weight_rows`, scikit-learn's splitter
    keeps only positively weighted rows); the dataset's `n_rows` is then the
    kept count. Without a zero weight nothing moves.

    `y_dev` as `upload_dataset_labels_quantized`'s (lane vdf2-tail2).

    `draws` (0 without a bootstrap): the rows a tree draws; the weight and
    the label scale are then `choose_scale_drawn`'s, so a node's W and Z stay
    inside their slots however often the bootstrap draws a heavy row."""
    if y_dev == 0 and len(y) != Int(n_rows):
        raise Error(
            "labels must be n_rows long; got "
            + String(len(y))
            + " for n_rows="
            + String(n_rows)
        )
    var dataset = upload_dataset(
        ctx, x_col_major, List[Int32](), n_rows, n_cols, 1,
        x_addr=x_addr, x_row_major=x_row_major, labels_on_device=True,
        x_dev_rows=x_dev_rows,
    )
    var n = Int(n_rows)
    var d_y = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var h_y = ctx.enqueue_create_host_buffer[DType.float32](1 if y_dev != 0 else max(n, 1))
    var d_w = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    ctx.synchronize()
    _labels_into(ctx, d_y, h_y, y, y_dev, n)
    var has_w = weights_addr != 0 and n > 0
    if has_w:
        # one upload of the weights serves the checks, the drop and z (lane w1107: or one copy of their hand-off slot)
        fold_x_fill(ctx, d_w, weights_addr, n)
    if drop_zero_rows and has_w:
        var rows = ctx.enqueue_create_buffer[DType.int32](n)
        var kept = device_nonzero_weight_rows(ctx, d_w, n, rows)
        if kept > 0 and kept < n:
            var cy = device_gather_rows[DType.float32](ctx, d_y, rows, kept)
            var cw = device_gather_rows[DType.float32](ctx, d_w, rows, kept)
            dataset.keep_rows(ctx, rows, kept)
            d_y = cy^
            d_w = cw^
            n = kept
        _ = rows^
    var weighted = False
    if has_w:
        weighted = dataset.set_row_weights_device(ctx, d_w, min_weight_fraction, draws)
    var d_z = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    if weighted and n > 0:
        ctx.enqueue_function[weighted_labels_kernel](
            d_z.unsafe_ptr(),
            d_y.unsafe_ptr(),
            d_w.unsafe_ptr(),
            Int32(n),
            grid_dim=ceildiv(n, 256),
            block_dim=256,
        )
    else:
        ctx.enqueue_copy(dst_buf=d_z, src_buf=d_y)
    # reads back one word, so the copies and the product have landed
    var bounds = device_label_bounds(ctx, d_z, n, draws > 0)
    var scale = choose_scale_drawn(bounds.total, n, draws, bounds.largest)
    var e = label_scale_exponent(scale)
    if n > 0:
        ctx.enqueue_function[quantize_labels_device_kernel](
            dataset.d_labels.unsafe_ptr(),
            d_z.unsafe_ptr(),
            Int32(n),
            Int32(e),
            grid_dim=ceildiv(n, 256),
            block_dim=256,
        )
    ctx.synchronize()
    if weighted:
        swap(dataset.d_targets, d_y)  # (lane w722) kept for the fit: moved, not copied
    _ = d_y^
    _ = h_y^
    _ = d_w^
    _ = d_z^
    if weighted:
        scale_out = weighted_label_scale_ratio(scale, dataset.weight_scale)
    else:
        scale_out = scale
    return dataset^


def train_classification_device(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    class_ids: List[Int32],
    mut row_ids: List[Int32],
    n_rows: Int32,
    n_cols: Int32,
    n_classes: Int32,
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
) raises -> TreeMetaDataNode[DType.float32]:
    """One tree, uploading the dataset for itself. DEVIATION 184's wrapper.

    A forest should call `upload_dataset` once and then
    `train_classification_device_resident` per tree. This name is kept for the
    single-tree callers, and because keeping it means `device_tree_check` goes
    on exercising the same body rather than a copy of it.
    """
    var dataset = upload_dataset(
        ctx, x_col_major, class_ids, n_rows, n_cols, n_classes
    )
    return train_classification_device_resident(
        ctx, dataset, row_ids, params, tree_id, seed
    )


@fieldwise_init
struct LevelWorkspace(Movable):
    """Every per-level buffer, allocated ONCE, as `assignWorkspace` does.

    ==================================================================
    DEVIATION BLOCK -- DEVIATION 202. THE WORKSPACE IS ALLOCATED ONCE
    PER TREE, NOT ONCE PER LEVEL. (Since DEVIATION 211: once per GROUP
    of in-flight trees -- the forest trainers own it now.)

    THEIRS: cuML sizes the whole workspace up front from
    `params.max_batch_size` (`workspaceSize`, `builder.cuh:272-296`) and
    hands out pointers into one allocation (`assignWorkspace`,
    `builder.cuh:302-341`). Nothing in their level loop allocates. The
    sizes are capacities, not the current level's occupancy:
    `max_batch * n_sampled_cols` for `colids`, `max_batch` for `splits`
    and `d_work_items`, and `max_blocks_dimx` -- which is
    `1 + params.max_batch_size + dataset.n_sampled_rows / TPB_DEFAULT`
    (`builder.cuh:230`) -- for `workload_info`.

    WHAT OURS DID FOR SEVEN ROUNDS: allocated all 51 of them INSIDE the
    `while queue.has_work()` loop, sized to the current level. A
    depth-12 tree runs 13 levels, so a ten-tree forest performed about
    5,500 buffer creations where cuML performs ten.

    IT WAS NEVER A WRONG ANSWER, and that is why it survived: every
    buffer is explicitly initialised before use -- by
    `node_feature_range_init_kernel`, `node_feature_score_init_kernel`,
    `split_reduce_init_kernel`, or an `enqueue_memset` (since DEVIATION
    470, the shipped loop runs all six seeders as TWO fused launches --
    `phase_setup_a_kernel` / `_b_kernel` -- that call the same seed
    bodies) -- so a
    reused buffer and a fresh one are indistinguishable to every kernel
    that reads one. The identity checks could not see it and did not.

    WHAT IT COST, MEASURED. Time per level was flat in the amount of
    WORK: at 581,012 rows a level-iteration cost 24 ms at
    `max_features=5` and 32.5 ms at `max_features=54`, and total time
    tracked LEVEL COUNT almost exactly (5, 9 and 13 levels -> 662,
    1067, 1421 ms at four trees). A cost that does not move when the
    work moves is not the work.

    REUSE ACROSS LEVELS IS SAFE FOR THE HOST STAGING BUFFERS TOO, and
    that needed an argument rather than a hope: the copies out of them
    are asynchronous, so a staging buffer rewritten under an in-flight
    copy would corrupt it. Every level ends with a `synchronize()`
    before the splits are read back, so by the time the loop returns to
    the top, every copy issued by the previous level has completed.
    ==================================================================
    """

    var d_min: DeviceBuffer[DType.float32]
    var d_max: DeviceBuffer[DType.float32]
    var d_thresh: DeviceBuffer[DType.float32]
    var c_q: DeviceBuffer[DType.float32]
    var c_m: DeviceBuffer[DType.float32]
    var d_missing: DeviceBuffer[DType.int32]
    var d_merges: DeviceBuffer[DType.int32]
    var d_minkey: DeviceBuffer[DType.uint32]
    var d_maxkey: DeviceBuffer[DType.uint32]
    var d_nleft: DeviceBuffer[DType.int32]
    var d_ntotal: DeviceBuffer[DType.int32]
    var d_nblocks: DeviceBuffer[DType.int32]
    var d_status: DeviceBuffer[DType.int32]
    var c_c: DeviceBuffer[DType.int32]
    var c_l: DeviceBuffer[DType.int32]
    var c_v: DeviceBuffer[DType.int32]
    var d_colids: DeviceBuffer[DType.int32]
    var d_gnum: DeviceBuffer[DType.int64]
    var d_gden: DeviceBuffer[DType.int64]
    var c_nu: DeviceBuffer[DType.int64]
    var c_de: DeviceBuffer[DType.int64]
    var d_accl: DeviceBuffer[DType.int32]
    var d_acct: DeviceBuffer[DType.int32]
    var r_q: DeviceBuffer[DType.float32]
    var r_m: DeviceBuffer[DType.float32]
    var r_c: DeviceBuffer[DType.int32]
    var r_l: DeviceBuffer[DType.int32]
    var r_v: DeviceBuffer[DType.int32]
    var r_mg: DeviceBuffer[DType.int32]
    var r_nw: DeviceBuffer[DType.int32]
    var r_mx: DeviceBuffer[DType.int32]
    var d_tree: DeviceBuffer[DType.int32]
    var h_tree: HostBuffer[DType.int32]
    """DEVIATION 211: one tree id per work item in the staged batch, read by
    the score, finalize and sampler kernels as the tree component of every
    draw key. A single-tree batch stages one value repeated."""
    var d_tsalt: DeviceBuffer[DType.uint32]
    var h_tsalt: HostBuffer[DType.uint32]
    """DEVIATION 463: one tie-break rank salt per work item,
    `split_tie_salt_for(item_trees[i], work_items[i].idx)`, staged by
    `stage_batch` and read by `split_reduce_kernel` as `node_tie_salt`."""
    var d_ties: DeviceBuffer[DType.int32]
    var o_ties: HostBuffer[DType.int32]
    """DEVIATION 463's exact-tie counter cells (`split_tie_count_kernel`),
    written and read back only under `-D MOJOLEARN_ET_TIE_STATS=1`."""
    var d_nb: DeviceBuffer[DType.int32]
    var d_nc: DeviceBuffer[DType.int32]
    var d_iters: DeviceBuffer[DType.int32]
    var d_swaps: DeviceBuffer[DType.int32]
    var r_nu: DeviceBuffer[DType.int64]
    var r_de: DeviceBuffer[DType.int64]
    var d_samp_scratch: DeviceBuffer[DType.int32]
    var d_samp_report: DeviceBuffer[DType.int32]
    var d_items: DeviceBuffer[DType.uint8]
    var d_wl: DeviceBuffer[DType.uint8]
    var d_nonconst: DeviceBuffer[DType.int32]
    var h_nonconst: HostBuffer[DType.int32]
    var o_rmin: HostBuffer[DType.float32]
    var o_rmax: HostBuffer[DType.float32]
    var o_rmiss: HostBuffer[DType.int32]
    var d_blk_left: DeviceBuffer[DType.int32]
    var d_blk_off: DeviceBuffer[DType.int32]
    var d_blk_base: DeviceBuffer[DType.int32]
    var h_blk_base: HostBuffer[DType.int32]
    var d_row_alt: DeviceBuffer[DType.int32]
    var d_part_flags: DeviceBuffer[DType.uint8]
    var d_splits: DeviceBuffer[DType.uint8]
    var h_colids: HostBuffer[DType.int32]
    var h_items: HostBuffer[DType.uint8]
    var h_wl: HostBuffer[DType.uint8]
    var o_q: HostBuffer[DType.float32]
    var o_m: HostBuffer[DType.float32]
    var o_c: HostBuffer[DType.int32]
    var o_l: HostBuffer[DType.int32]
    var o_v: HostBuffer[DType.int32]
    var h_nb: HostBuffer[DType.int32]
    var h_nc: HostBuffer[DType.int32]
    var o_nu: HostBuffer[DType.int64]
    var o_de: HostBuffer[DType.int64]
    var h_splits: HostBuffer[DType.uint8]
    var cap_nodes: Int
    """The workspace's node CAPACITY (`max_batch`), not any batch's live
    count. DEVIATION 470's fused seeder covers `d_nonconst` and `r_mx` to
    this extent -- exactly what the two `enqueue_memset`s it replaced
    covered -- and DEVIATION 472's byte-compares run over it."""
    var cap_blocks: Int
    """The workload-info BLOCK capacity (`builder.cuh:230`'s bound), for
    DEVIATION 472's `d_wl` byte-compare extent."""
    var cap_report: Int
    """`sampler_report_len(cap_nodes)`: the full extent of `d_samp_report`,
    which DEVIATION 470's fused seeder covers on sampler cycles -- exactly
    what the `enqueue_memset` it replaced covered."""
    var s_items: HostBuffer[DType.uint8]
    var s_tree: HostBuffer[DType.int32]
    var s_tsalt: HostBuffer[DType.uint32]
    var s_wl: HostBuffer[DType.uint8]
    var s_nb: HostBuffer[DType.int32]
    var s_nc: HostBuffer[DType.int32]
    var s_blk_base: HostBuffer[DType.int32]
    """DEVIATION 472: one shadow per staged slot, holding the bytes LAST
    ENQUEUED to the slot's device buffer, over the FULL capacity extent the
    copy sends. `stage_batch` byte-compares against these and skips the
    `enqueue_copy` on equality; host-only, never read by the device."""
    var stage_valid: Bool
    """False until `stage_batch`'s first upload: pinned shadows arrive with
    arbitrary bytes, so the first stage always copies and snapshots."""


def make_level_workspace(
    ctx: DeviceContext,
    max_batch: Int,
    n_rows: Int32,
    n_cols: Int32,
    n_classes: Int32,
    k: Int,
    tpb: Int,
) raises -> LevelWorkspace:
    """`workspaceSize` + `assignWorkspace`, in one call.

    `blocks` is `builder.cuh:230`:
    `1 + params.max_batch_size + dataset.n_sampled_rows / TPB_DEFAULT`.
    That is the bound because `n_blocks_dimx` is
    `sum_i ceil(count_i / tpb)` over the batch, `sum_i count_i <= n_rows`,
    and each of at most `max_batch` nodes contributes at most one extra
    block from the ceiling.
    """
    var nodes = max_batch
    # THE CAPACITY IS `n_cols`, NOT `k`. DEVIATION 205's survey runs the same
    # range pass with EVERY column, so the widest batch this workspace has to
    # hold is `max_batch * n_cols`, not `max_batch * k`. Sizing it by `k`
    # worked on every fixture where `k * max_batch` happened to exceed the
    # survey's cells and would have written past the end where it did not.
    var k_cap = k if k > Int(n_cols) else Int(n_cols)
    var cells = nodes * k_cap
    # audit w1092b: the zeroing pass counts a batch's accumulator words in one Int32, so the widths the lifted
    # ET_MULTI_MAX_ACC admits (above the 1,024 that stood) are checked against it, once per tree group
    if Int(n_classes) > 1024 and cells * Int(n_classes) > 2147483647:
        raise Error("ValueError: mojolearn: an ExtraTrees fit of " + String(n_classes) + " values a leaf scores up to "
            + String(nodes) + " nodes x " + String(k_cap) + " columns at once, " + String(cells * Int(n_classes))
            + " words, and its workspace counts at most 2147483647; fit fewer outputs a model "
            + "(MultiOutputClassifier or MultiOutputRegressor, one model per output)")
    var blocks = 1 + max_batch + Int(n_rows) // tpb
    var ws = LevelWorkspace(
        d_min=ctx.enqueue_create_buffer[DType.float32](cells),
        d_max=ctx.enqueue_create_buffer[DType.float32](cells),
        d_thresh=ctx.enqueue_create_buffer[DType.float32](cells),
        c_q=ctx.enqueue_create_buffer[DType.float32](cells),
        c_m=ctx.enqueue_create_buffer[DType.float32](cells),
        d_missing=ctx.enqueue_create_buffer[DType.int32](cells),
        d_merges=ctx.enqueue_create_buffer[DType.int32](cells),
        d_minkey=ctx.enqueue_create_buffer[DType.uint32](cells),
        d_maxkey=ctx.enqueue_create_buffer[DType.uint32](cells),
        d_nleft=ctx.enqueue_create_buffer[DType.int32](cells),
        d_ntotal=ctx.enqueue_create_buffer[DType.int32](cells),
        d_nblocks=ctx.enqueue_create_buffer[DType.int32](cells),
        d_status=ctx.enqueue_create_buffer[DType.int32](cells),
        c_c=ctx.enqueue_create_buffer[DType.int32](cells),
        c_l=ctx.enqueue_create_buffer[DType.int32](cells),
        c_v=ctx.enqueue_create_buffer[DType.int32](cells),
        d_colids=ctx.enqueue_create_buffer[DType.int32](cells),
        d_gnum=ctx.enqueue_create_buffer[DType.int64](cells),
        d_gden=ctx.enqueue_create_buffer[DType.int64](cells),
        c_nu=ctx.enqueue_create_buffer[DType.int64](cells),
        c_de=ctx.enqueue_create_buffer[DType.int64](cells),
        d_accl=ctx.enqueue_create_buffer[DType.int32](cells * Int(n_classes)),
        d_acct=ctx.enqueue_create_buffer[DType.int32](cells * Int(n_classes)),
        r_q=ctx.enqueue_create_buffer[DType.float32](nodes),
        r_m=ctx.enqueue_create_buffer[DType.float32](nodes),
        r_c=ctx.enqueue_create_buffer[DType.int32](nodes),
        r_l=ctx.enqueue_create_buffer[DType.int32](nodes),
        r_v=ctx.enqueue_create_buffer[DType.int32](nodes),
        r_mg=ctx.enqueue_create_buffer[DType.int32](nodes),
        r_nw=ctx.enqueue_create_buffer[DType.int32](nodes),
        r_mx=ctx.enqueue_create_buffer[DType.int32](nodes),
        d_tree=ctx.enqueue_create_buffer[DType.int32](nodes),
        h_tree=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        d_tsalt=ctx.enqueue_create_buffer[DType.uint32](nodes),
        h_tsalt=ctx.enqueue_create_host_buffer[DType.uint32](nodes),
        d_ties=ctx.enqueue_create_buffer[DType.int32](nodes),
        o_ties=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        d_nb=ctx.enqueue_create_buffer[DType.int32](nodes),
        d_nc=ctx.enqueue_create_buffer[DType.int32](nodes),
        d_iters=ctx.enqueue_create_buffer[DType.int32](nodes),
        d_swaps=ctx.enqueue_create_buffer[DType.int32](nodes),
        r_nu=ctx.enqueue_create_buffer[DType.int64](nodes),
        r_de=ctx.enqueue_create_buffer[DType.int64](nodes),
        d_samp_scratch=ctx.enqueue_create_buffer[DType.int32](sampler_scratch_len(nodes, Int(n_cols), k)),
        d_samp_report=ctx.enqueue_create_buffer[DType.int32](sampler_report_len(nodes)),
        d_items=ctx.enqueue_create_buffer[DType.uint8](nodes * size_of[NodeWorkItem]()),
        d_wl=ctx.enqueue_create_buffer[DType.uint8](blocks * size_of[WorkloadInfo]()),
        d_nonconst=ctx.enqueue_create_buffer[DType.int32](nodes),
        h_nonconst=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        o_rmin=ctx.enqueue_create_host_buffer[DType.float32](cells),
        o_rmax=ctx.enqueue_create_host_buffer[DType.float32](cells),
        o_rmiss=ctx.enqueue_create_host_buffer[DType.int32](cells),
        d_blk_left=ctx.enqueue_create_buffer[DType.int32](blocks),
        d_blk_off=ctx.enqueue_create_buffer[DType.int32](blocks),
        d_blk_base=ctx.enqueue_create_buffer[DType.int32](nodes),
        h_blk_base=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        d_row_alt=ctx.enqueue_create_buffer[DType.int32](Int(n_rows)),
        d_part_flags=ctx.enqueue_create_buffer[DType.uint8](
            Int(n_rows) if ET_PART_FLAGS else 1
        ),
        d_splits=ctx.enqueue_create_buffer[DType.uint8](nodes * size_of[Split]()),
        h_colids=ctx.enqueue_create_host_buffer[DType.int32](cells),
        h_items=ctx.enqueue_create_host_buffer[DType.uint8](nodes * size_of[NodeWorkItem]()),
        h_wl=ctx.enqueue_create_host_buffer[DType.uint8](blocks * size_of[WorkloadInfo]()),
        o_q=ctx.enqueue_create_host_buffer[DType.float32](nodes),
        o_m=ctx.enqueue_create_host_buffer[DType.float32](nodes),
        o_c=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        o_l=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        o_v=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        h_nb=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        h_nc=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        o_nu=ctx.enqueue_create_host_buffer[DType.int64](nodes),
        o_de=ctx.enqueue_create_host_buffer[DType.int64](nodes),
        h_splits=ctx.enqueue_create_host_buffer[DType.uint8](nodes * size_of[Split]()),
        cap_nodes=nodes,
        cap_blocks=blocks,
        cap_report=sampler_report_len(nodes),
        s_items=ctx.enqueue_create_host_buffer[DType.uint8](nodes * size_of[NodeWorkItem]()),
        s_tree=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        s_tsalt=ctx.enqueue_create_host_buffer[DType.uint32](nodes),
        s_wl=ctx.enqueue_create_host_buffer[DType.uint8](blocks * size_of[WorkloadInfo]()),
        s_nb=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        s_nc=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        s_blk_base=ctx.enqueue_create_host_buffer[DType.int32](nodes),
        stage_valid=False,
    )
    # DEVIATION 450: the workspace's ONE materialization drain. Every host
    # buffer above is created by an ENQUEUED op, and the level loop writes
    # them through raw pointers; this sync -- once per GROUP, in setup --
    # is what lets the per-cycle synchronizes that used to guard those
    # writes come out. The per-site arguments live in DEVIATIONS.md 450.
    ctx.synchronize()
    return ws^


comptime DEVICE_TPB = _device_tpb()
"""Threads per block for every device pass in this file.

One definition, because `build_workload_info` tiles the frontier by it and
DEVIATION 203's partition assumes that tiling: two copies that drifted would
put a block's rows somewhere its scatter does not write.

The value comes from `_device_tpb()`: 128 (cuML's `TPB_DEFAULT`) unless a
64-lane wavefront, where it is 512 (DEVIATION 1943).
"""


def _device_tpb() -> Int:
    """The block width of every frontier pass, chosen at compile time.

    ==================================================================
    DEVIATION 1943 -- the frontier block is 512 wide on a 64-lane
    wavefront, 128 (cuML's `TPB_DEFAULT`) on a 32-lane warp.

    `build_workload_info` gives each block exactly TPB rows, one row per
    thread, so the range, score and partition passes launch
    `n_rows / TPB` blocks per node per feature and each block does one
    compare per thread, six block reductions and a handful of atomics.
    At 128 that is a two-wavefront workgroup on CDNA, and the MI325X is
    bound by the workgroup dispatch rate rather than by the work:
    measured on higgs 1M x 28, 100 trees, depth 16 (leg
    2026-08-29_202227-mojolearn-e2-amd, `lanes/et_profile/`), the range
    pass took 8107 ms at TPB 128, 4614 ms at 256 and 2819 ms at 512; the
    score pass 8799 / 5186 / 3288 ms. The partition, reduce and leaf
    passes did not move. The same 128 is what the H100 and the M4 run at
    and neither shows the signature (the H100's whole fit is 4160 ms), so
    the row is keyed on the one compile-time fact that separates the
    vendors, `WARP_SIZE`, and is a no-op by construction where it is 32.

    THE BITS DO NOT DEPEND ON TPB. The range fold is in key space under
    IDENTICAL (DEVIATION 452) and an integer min/max across blocks
    (DEVIATION 204); the score pass sums integers through atomics
    (DEVIATION 135/171); the partition is stable by row index whatever
    the tiling (DEVIATION 203); the reduce runs one block per node at
    every `k <= TPB`. `partition_multiblock_check` already asserts the
    multi-block partition against the one-block oracle cell by cell, and
    phase 9's et-clf/et-reg stability lanes on the AMD leg are the gate
    that the identical hashes did not move.

    The defines are the measurement arms: `-D MOJOLEARN_ET_TPB_128`
    forces cuML's width on a 64-lane device for the A/B,
    `MOJOLEARN_ET_TPB_512` widens a 32-lane device (`_256` was DROPPED
    on Apple: lane/apple-fast @ 269ffa57a), and
    `MOJOLEARN_ET_TPB_1024` (added 2026-09-01 with DEVIATION 2020, and
    it is the sweep this entry's "Owed" paragraph already names: CDNA's
    maximum, never yet timed) widens either. 1024 is
    `MAX_THREADS_PER_BLOCK` on both Metal and CDNA (the traps register
    measured Apple's), and every static carve keyed on TPB stays under
    the 32 KiB shared floor at 1024: the partition's `2 * TPB` Int32
    carve is 8 KiB, `split_reduce_shared_bytes(1024, 64)` is 576 bytes.
    None of the defines is set by any build script. Note the interplay
    with DEVIATION 2020's `SEARCH_ROWS_PER_THREAD`: the search tile is
    `TPB * R`, so the two families multiply and an A/B sweeping both
    must alternate arms inside one window, not assume independence.
    ==================================================================
    """
    # TOMBSTONE: MOJOLEARN_AFT_F06, MOJOLEARN_ET_TPB_1024, MOJOLEARN_ET_TPB_512, MOJOLEARN_ET_TPB_128 (unmeasured opt-in arms; the width arms above are history) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
    # Restore: git apply experiments/removed/MOJOLEARN_AFT_F06.patch; experiments/removed/MOJOLEARN_ET_TPB_1024.patch; experiments/removed/MOJOLEARN_ET_TPB_512.patch; experiments/removed/MOJOLEARN_ET_TPB_128.patch
    return 128 if WARP_SIZE <= 32 else 512

comptime DEVICE_MAX_ACC = _device_max_acc()
"""Widest per-cell class accumulator the score kernel's shared memory admits
(DEVIATION 172). One definition, for the same reason DEVICE_TPB is one.
32; `-D MOJOLEARN_ET_MAX_ACC_32` keeps the fixed full-width score kernel (the
reference arm of tools/extratrees/check_accumulator_dispatch.sh). Normal classification
fits dispatch to 4/8/16/32-wide score kernels without narrowing this limit."""


comptime ET_MULTI_MAX_ACC = MULTI_OUTPUT_PLANES_MAX
"""audit trees-multi2 B: the most class accumulators a MULTI-OUTPUT classifier's cell holds (`n_outputs` x the
largest class count), the RandomForest builder's multi-output leaf bound (ensemble/forest_multi_output.mojo
MULTI_OUTPUT_PLANES_MAX, 2^24), so both tree builders admit the same multi-output fits. Above DEVICE_MAX_ACC the
cell is not a per-thread array (a comptime slot count) but the cell's own global words, added to by integer atomics
(the WIDE score and leaf passes), so the hardware sets no bound below it; what bounds it is memory: the workspace
holds two Int32 planes of `n_acc` words per (node, sampled column) cell and the leaf buffer `n_acc` Float32 words per
node, both scaling with it. A cost bound, not a shape: every neighbouring width is admitted."""


def _device_max_acc() -> Int:
    """The score pass's private-accumulator width, chosen at compile time.

    ==================================================================
    DEVIATION 2021 -- the per-thread accumulator arrays are sized by a
    comptime arm, because 32 slots price every fit for the widest fit

    WHERE THE 32 COMES FROM. DEVIATION 172 replaced cuML's dynamic
    shared-memory histogram with per-thread private arrays plus a block
    reduction, and sized them at a comptime 32 because
    `stack_allocation`'s slot count must be comptime (the same wall,
    from the other side, as the partition's static carve in DEVIATION
    176). cuML has no counterpart decision: their accumulator is the
    shared histogram, sized at runtime per launch
    (`builder_kernels_impl.cuh:235`, `extern __shared__`), so a binary
    fit never carries a 32-wide anything.

    WHAT THE 32 COSTS AT n_classes = 2. `node_feature_score_kernel`
    allocates TWO `stack_allocation[MAX_ACC, Int32]` arrays and zeroes
    all 2 * MAX_ACC slots per thread per block -- and because the row
    loop indexes them by the RUNTIME class id, the backend cannot keep a
    runtime-indexed array in registers: it lands in per-thread scratch
    (local memory on CUDA/HIP, thread stack on Metal), 256 bytes per
    thread, 128 KiB per 512-thread workgroup, ALL of it sized for 32
    classes when higgs has 2 and every regression fit has 1. Per-thread
    footprint is an OCCUPANCY divisor on every vendor, and the standing
    diagnosis of the Apple score pass is memory-LATENCY bound (DEVIATION
    208's probe) -- the regime where occupancy is the lever, because
    more resident blocks are what hide gather latency.

    ORIGINAL MEASUREMENT ARMS. `-D MOJOLEARN_ET_MAX_ACC_4` / `_8` / `_16`
    force the comptime width. The supported default limit stays 32; `_32`
    forces the original width. None is set by build scripts. The bits cannot
    move: the arrays hold the SAME integers in the same slots and the
    unused tail was all zeros folded through integer sums -- removing a
    zero from an integer sum is the identity. The guard is already
    LOUD, not silent: the classification forest trainer raises by name
    when `n_classes > DEVICE_MAX_ACC` ("the device score kernel is built
    for at most ..."), so an arm too narrow for its dataset refuses
    the fit rather than mis-scoring it -- gate arms accordingly (the
    lane's fixtures fit `_8`; higgs2m and every regression fit `_4`).

    SHIPPING DISPATCH. Classification now selects 4, 8, 16 or 32 at runtime
    in `search_batch`, preserving the original 32-class support. The fixed
    arms above still override dispatch for measurements; `_32` explicitly
    selects the old full-width kernel for A/B identity and timing checks.
    Search tiling and block-size tuning remain independent opt-in arms.
    ==================================================================
    """
    # TOMBSTONE: MOJOLEARN_ET_MAX_ACC_4, MOJOLEARN_ET_MAX_ACC_8, MOJOLEARN_ET_MAX_ACC_16 (unmeasured opt-in arms; the paragraph above is history) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_MAX_ACC_4.patch; experiments/removed/MOJOLEARN_ET_MAX_ACC_8.patch; experiments/removed/MOJOLEARN_ET_MAX_ACC_16.patch
    return 32

# DEVIATION 211's two fault arms (every item staged with the batch's first tree id; every tree's rows from slot 0)
# are patches: extratrees/checks/sabotage/w1084b_forest_scalar_tree.patch, w1084b_forest_shared_row_base.patch.

# TOMBSTONE: MOJOLEARN_ET_ROW_MAJOR (unmeasured opt-in arm: the swapped (feature-major) search grid) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_ROW_MAJOR.patch

# TOMBSTONE: MOJOLEARN_ET_TILED_SEARCH_OFF (old path of the measured Apple default, no A/B recorded for the old path) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_TILED_SEARCH_OFF.patch
comptime ET_TILED_SEARCH_APPLE_DEFAULT = TARGET_HAS_APPLE_GPU
"""Apple FAST default for the two tiled search kernels below. Apple M4, 1M
rows, 100 trees, alternating processes, model hashes unchanged: taxireg
(k = 16 of 16) 20.7 -> 6.4 s (0.310), Istella-S regression (k = 220 of 220)
182.6 -> 87.6 s (0.480); classification (k = 4 of 16, 15 of 220) takes the
original kernels through `ensure_row_major`'s `2k >= n` gate, 0.991 both."""

comptime ET_TILED_SEARCH_APPLE_IDENTICAL = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and ET_TILED_SEARCH_APPLE_DEFAULT
)
# TOMBSTONE: MOJOLEARN_ET_TILED_SEARCH_IDENTICAL_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_TILED_SEARCH_IDENTICAL_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella term folded to False here) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-40-trees.patch
"""Apple IDENTICAL (trees-apple2, 2026-09-28): the two tiled search kernels
under IDENTICAL too, bit-inert by construction. The range kernel folds in
range_key space under IDENTICAL (the one-feature kernel's IDENTICAL arm),
so the same min, max and NaN count; the regression score kernel publishes
the same integer counts and label sums (integers, any order). Same
`2k >= n_cols` gate (`ensure_row_major`), so only fits that sample at least
half the features (the regressors at max_features 1.0) take them. Never
binned codes: `ET_BINNED_REG` stays FAST."""

comptime IDN_ET_TILED_SEARCH = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and not TARGET_HAS_APPLE_GPU
)
# TOMBSTONE: MOJOLEARN_IDN_ET_TILED_SEARCH_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ET_TILED_SEARCH_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella term folded to False here) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-40-trees.patch
"""fam-forests (2026-10-04), IDENTICAL on NVIDIA and AMD: the two tiled
search kernels Apple IDENTICAL already takes (`ET_TILED_SEARCH_APPLE_IDENTICAL`
above, the same bit-inert argument: a key-space range fold, integer counts
and label sums). A fit that samples at least half its features (the
regressors at max_features 1.0) reads each row id and quantized label once
per `ET_FEATURE_TILE` features from a row-major X instead of once per
feature from a column gather. The host column is untouched (same cells)."""

# TOMBSTONE: MOJOLEARN_ET_RANGE_TILED (unmeasured opt-in arm (force-on off Apple); the tiled range kernel stays the Apple and IDENTICAL default) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_RANGE_TILED.patch
comptime ET_RANGE_TILED = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and ET_TILED_SEARCH_APPLE_DEFAULT
) or ET_TILED_SEARCH_APPLE_IDENTICAL or IDN_ET_TILED_SEARCH or FAST_ET_TILED_SEARCH  # last: the fast NVIDIA/AMD default; False in identical
"""FAST experiment: the range pass reads a row-major X with up to
`ET_FEATURE_TILE` sampled features per block
(`node_feature_range_tiled_kernel`)."""

# TOMBSTONE: MOJOLEARN_AFCL_T09 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_T09.patch
comptime ET_FEATURE_TILE = 16

comptime ET_SPLIT_REDUCE_ONE_BLOCK = GLOBAL_NUMERIC_MODE != NUMERIC_FAST
comptime ET_REDUCE_TPB = DEVICE_TPB
"""DEVIATION 5611 (2026-09-27): under IDENTICAL every node's candidates are
reduced by ONE block (`blocks_per_node = 1`), so `split_reduce_kernel`
never merges two blocks through the node's device mutex. That merge reads
and writes the node's cells with PLAIN loads and stores inside the critical
section, which the M3 GPU does not make visible across threadgroups (the RF
builder lost candidates there; see `HIST_SPLIT_CANDIDATES_DEFAULT` in
`ensemble/.../builder_kernels_impl.mojo`). `SplitExact.update` is a total
order (exact key, then DEVIATION 463's keyed tie), so one block's grid-stride
fold picks the node's split that any arrival order of a correct merge picks:
the same bits on every other column. FAST keeps `ceildiv(k, TPB)` blocks."""

# TOMBSTONE: MOJOLEARN_ET_SCORE_TILED (unmeasured opt-in arm (force-on off Apple); the tiled score kernel stays the Apple and IDENTICAL default) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_SCORE_TILED.patch
comptime ET_SCORE_TILED = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and ET_TILED_SEARCH_APPLE_DEFAULT
) or ET_TILED_SEARCH_APPLE_IDENTICAL or IDN_ET_TILED_SEARCH or FAST_ET_TILED_SEARCH  # last: the fast NVIDIA/AMD default; False in identical
"""FAST experiment: the REGRESSION score pass reads a row-major X with up to
`ET_FEATURE_TILE` sampled features per block
(`node_feature_score_reg_tiled_kernel`)."""

comptime ET_RM_DATA = ET_RANGE_TILED or ET_SCORE_TILED
"""FAST experiment: a row-major copy of X feeds the range and score passes,
whose grids put the feature slot on the fast axis so the blocks reading
one row chunk's features run together and share its cache lines."""

# TOMBSTONE: MOJOLEARN_ET_RM_NARROW, MOJOLEARN_ET_RM_NARROW_OFF (unmeasured opt-in arm and its old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_RM_NARROW.patch; experiments/removed/MOJOLEARN_ET_RM_NARROW_OFF.patch
comptime ET_RM_NARROW = TARGET_HAS_APPLE_GPU
"""Apple, both modes (trees-apple2, 2026-09-28): `ensure_row_major` also
builds the row-major copy when one row's floats fit a 64-byte line
(`n_cols <= 16`) and the fit samples at least a quarter of the features,
so a classifier sampling k = 4 of 16 (taxi) takes the tiled range kernel.
The range kernel's cells are the same min/max/NaN counts either way.
M4 IDENTICAL (steward 1790610860810, always-on arm): ExtraTreesClassifier
taxi 3904 -> 3745 ms, same hash; RandomTreesEmbedding (k = 1) 469 -> 1086
ms, hence the quarter gate."""

# TOMBSTONE: MOJOLEARN_ET_RM_LINE_HW_OFF (old path (the 64-byte line), no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_RM_LINE_HW_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella term folded to False here) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-40-trees.patch
comptime ET_RM_LINE_BYTES = 128
"""lane/no-dim-idn (2026-10-04): the line `ET_RM_NARROW` compares a row
against. It was a literal 64 bytes, i.e. `n_cols <= 16`, exactly the board's
taxi width. It is now the cache line of the targets this arm runs on: 128
bytes on Apple GPUs, the NVIDIA L1 line and the CDNA3 L2 line alike, so
a row of up to 32 float32 columns is one line fetch however many of its
features are sampled, and the quarter gate (`4k >= n_cols`, from the
RandomTreesEmbedding k = 1 slowdown) still bounds the wasted bytes per line
at three quarters at any width. Bit-inert: the range cells are the same
either way."""
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_ET_RM (old path, A/B owed but never run (EXP:1330)) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_ET_RM.patch
comptime ET_RM_NARROW_GENERAL = GLOBAL_NUMERIC_MODE == NUMERIC_FAST
"""lane apple-fast-no-narrow-2 (2026-10-04): FAST drops the quarter gate
(see `ensure_row_major`); IDENTICAL keeps it, over main's ET_RM_LINE_BYTES line."""


@always_inline
def search_grid(row_blocks: Int, k: Int) -> Tuple[Int, Int, Int]:
    """The range/score grid: (row blocks, features)."""
    # TOMBSTONE: MOJOLEARN_ET_ROW_MAJOR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_ROW_MAJOR.patch
    return (row_blocks, k, 1)


# TOMBSTONE: MOJOLEARN_AFT_F07 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_F07.patch
# TOMBSTONE: MOJOLEARN_ET_PART_ROWS, MOJOLEARN_ET_PART_ROWS_OFF (force-on knob off Apple and the old path of the Apple FAST default (promoted on Apple M3 Ultra only, aft-ab-etpr; NVIDIA/AMD FAST A/B owed, FAST is Apple only)) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_PART_ROWS.patch; experiments/removed/MOJOLEARN_ET_PART_ROWS_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ET_PART_ROWS_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ET_PART_ROWS_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella term folded to False here) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-40-trees.patch
comptime PART_ROWS_PER_THREAD = SEARCH_ROWS_PER_THREAD if (
    (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU)
    or (
        # fam-forests (2026-10-04), `IDN_ET_PART_ROWS`: IDENTICAL on NVIDIA
        # and AMD. Those vendors search at 64 rows per thread and partitioned
        # at 1, so EVERY level cycle restaged `d_items` / `d_wl` and drained
        # the queue before the partition (the
        # `SEARCH_ROWS_PER_THREAD != PART_ROWS_PER_THREAD` arm of the level
        # loops); with equal tiles a plain cycle does neither. The ROWS > 1
        # arms of the four partition kernels are a stable partition (a
        # thread keeps its rows in order after the previous thread, blocks
        # in order), so `row_ids` is the same array as at ROWS == 1: no bit
        # moves and the host column is untouched.
        GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
        and not TARGET_HAS_APPLE_GPU
    )
) else 1
"""FAST: the partition's four kernels fold the search's rows per thread
too, on the SAME `TPB * R` workload tile the search staged, so a plain cycle
no longer restages `d_wl` and drains before partitioning, and each block
pays its scans once per `TPB * R` rows instead of per `TPB`. Row order
within a side stays stable by block and by thread; nothing downstream
reads it (DEVIATION 203). THE FAST APPLE DEFAULT since 2026-10-02 (M3 Ultra
board shapes, aft-ab-etpr: taxi 3.87 -> 3.04 s, Istella 4.37 -> 4.14 s, same
hashes); Apple M4 1M rows was a wash."""

comptime ET_PART_FLAGS = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_FAST or TARGET_HAS_APPLE_GPU)
    and PART_ROWS_PER_THREAD == 1
)
# TOMBSTONE: MOJOLEARN_ET_PART_FLAGS_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_PART_FLAGS_OFF.patch
"""FAST, and IDENTICAL on Apple since 2026-09-28 (the same directions, so the
same partition: a data movement, bit-inert): the partition's count pass
stores each row's direction as one byte
(`LevelWorkspace.d_part_flags`) and the scatter pass reads it instead of
gathering the split column again. Same directions, same partition."""

comptime ET_STAGE_LIVE_PREFIX = (
    (
        GLOBAL_NUMERIC_MODE == NUMERIC_FAST
        or TARGET_HAS_APPLE_GPU
        # fam-forests (2026-10-04), `IDN_ET_STAGE_LIVE`: IDENTICAL on NVIDIA
        # and AMD too. Only the live prefix is ever read, so no bit moves.
        or GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    )
)
# TOMBSTONE: MOJOLEARN_IDN_ET_STAGE_LIVE_OFF, MOJOLEARN_ET_STAGE_FULL_CAPACITY (old paths (full-capacity staging), no A/B recorded) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ET_STAGE_LIVE_OFF.patch; experiments/removed/MOJOLEARN_ET_STAGE_FULL_CAPACITY.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella term folded to False here) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-40-trees.patch
"""FAST, and IDENTICAL on Apple since 2026-09-28 (only the live prefix is
ever read, so moving less is bit-inert): `stage_batch` compares, snapshots
and uploads each staging
slot's LIVE prefix (the batch's nodes and workload blocks) instead of the
workspace's full capacity. At the Apple FAST batch width (32768 nodes, about
40k workload blocks at 1M rows) the full-capacity path moved every slot's
whole capacity each batch."""

comptime PHASE_SETUP = 0
comptime PHASE_STAGE = 1
comptime PHASE_RANGE = 2
comptime PHASE_SCORE = 3
comptime PHASE_REDUCE = 4
comptime PHASE_HOST_SPLITS = 5
comptime PHASE_PARTITION = 6
comptime PHASE_HOST_QUEUE = 7
comptime PHASE_LEAF = 8
comptime PHASE_HOST_PUSH = 9
comptime PHASE_SEED = 10
comptime PHASE_SAMPLER = 11
comptime PHASE_STAGE_BATCH = 12
comptime N_PHASES = 13


struct PhaseClock(Movable):
    """Per-phase wall time for one forest fit -- the lane's MICRO-STEP clock.

    DISABLED (the default and the only state any shipping caller uses) it is
    inert: `tick` does nothing, no synchronize is inserted, and the fit is
    byte-for-byte the untimed program. ENABLED, every phase boundary becomes
    `ctx.synchronize()` + a host clock read, which SERIALIZES the pipeline
    it measures -- the number is the duration of phases no longer allowed to
    overlap, which is a DIFFERENT PROGRAM (the RF lane's profiler states the
    same caution). That is why the clocked entry points are separate
    `*_timed` functions, why nothing on the fit path constructs an enabled
    clock, and why any report from this struct must print the clocked total
    NEXT TO an unclocked run of the same config: the gap between them is the
    measurement's own distortion, stated instead of hidden.

    Why it exists anyway: Apple Instruments gives dispatch durations but the
    stock template cannot name kernels (unnamed encoders), and DEVIATIONS
    212/213 were both chosen from whole-fit inference and both measured out
    as washes. Attribution has to come from somewhere; this is the exact
    per-phase form, priced honestly.
    """

    var enabled: Bool
    var ns: List[Int64]
    var last: Int64

    def __init__(out self, enabled: Bool = False):
        self.enabled = enabled
        self.ns = List[Int64](length=N_PHASES, fill=Int64(0))
        self.last = Int64(0)

    def mark(mut self, ctx: DeviceContext) raises:
        """Set the clock without charging any phase -- the fit's start."""
        if not self.enabled:
            return
        ctx.synchronize()
        self.last = Int64(perf_counter_ns())

    def tick(mut self, ctx: DeviceContext, phase: Int) raises:
        """Charge everything since the previous boundary to `phase`."""
        if not self.enabled:
            return
        ctx.synchronize()
        var now = Int64(perf_counter_ns())
        self.ns[phase] += now - self.last
        self.last = now

    def phase_name(self, phase: Int) -> String:
        if phase == PHASE_SETUP:
            return "setup (buffers, row fill, workspace)"
        if phase == PHASE_STAGE:
            return "stage + feature sampler"
        if phase == PHASE_RANGE:
            return "range pass (init+range+decode+nonconst)"
        if phase == PHASE_SCORE:
            return "score pass (init+score+finalize)"
        if phase == PHASE_REDUCE:
            return "candidate+reduce+splits readback"
        if phase == PHASE_HOST_SPLITS:
            return "host: split records"
        if phase == PHASE_PARTITION:
            return "partition (4 kernels)"
        if phase == PHASE_HOST_QUEUE:
            return "host: pop + batch assembly"
        if phase == PHASE_HOST_PUSH:
            return "host: queue push (children of the batch)"
        if phase == PHASE_LEAF:
            return "leaf pass"
        if phase == PHASE_SEED:
            return "stage_batch + fused seeders (of stage)"
        if phase == PHASE_SAMPLER:
            return "feature sampler (of stage)"
        if phase == PHASE_STAGE_BATCH:
            return "stage_batch alone (of stage)"
        return "?"


#: Stage timers: `-D MOJOLEARN_STAGE_TIMES` builds print stage walls; default
#: builds compile them out. Before (lane envgate-classical-deviceplan,
#: plan ENV_GATES_2026-11-15 (git history)): a getenv per fit / call.
comptime STAGE_TIMES_ON = is_defined["MOJOLEARN_STAGE_TIMES"]()


def stage_times_enabled() -> Bool:
    """Built with `-D MOJOLEARN_STAGE_TIMES`: the shipping forest entry points
    run their fit under an ENABLED `PhaseClock` and print stage -> seconds at
    fit end. Without it (the shipping build) the wrappers construct the same
    inert clock they always did and the fit is byte-for-byte the untimed
    program."""
    return STAGE_TIMES_ON


def print_stage_times(clock: PhaseClock, what: StringSlice) raises:
    """Stage -> seconds for one fit, printed at fit end. Inert clock: silent.

    The caution is `PhaseClock`'s, restated where the number lands: every
    phase boundary of an enabled clock is a `synchronize`, so these are the
    durations of phases FORBIDDEN TO OVERLAP -- a different program from the
    shipping fit. Read them as attribution, never as a benchmark; the gap to
    an unclocked run of the same config is the measurement's own distortion.
    """
    if not clock.enabled:
        return
    var total = Int64(0)
    for p in range(N_PHASES):
        total += clock.ns[p]
    print("MOJOLEARN_STAGE_TIMES [" + String(what) + "]")
    print("  (serialized-by-measurement; compare total to an untimed run)")
    for p in range(N_PHASES):
        print(
            "  ",
            clock.phase_name(p),
            "->",
            Float64(clock.ns[p]) / 1e9,
            "s",
        )
    print("  total ->", Float64(total) / 1e9, "s")


# TOMBSTONE: MOJOLEARN_AFT_F08 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_F08.patch
comptime FOREST_ROW_SLOT_CAP = 1 << 26
"""Ceiling on `in-flight trees * n_rows` row SLOTS one group of the batched
forest trainer (DEVIATION 211) may hold: 2^26 slots = 256 MB in `d_row_ids`
plus the same again in the partition's alternate buffer. Trees beyond the cap
run as further groups, sequentially. At 100,000 rows the cap admits 671 trees
in one group; at covtype's 581,012 it admits 115 -- a default-sized forest is
one group in both regimes. The bound also keeps every `InstanceRange.begin`
comfortably inside `Int32`."""


def _stage_upload_if_changed[
    dt: DType, //
](
    ctx: DeviceContext,
    mut dst: DeviceBuffer[dt],
    src: HostBuffer[dt],
    mut shadow: HostBuffer[dt],
    n: Int,
    seen_before: Bool,
    live: Int = -1,
) raises:
    """DEVIATION 472: enqueue one of `stage_batch`'s H2D copies ONLY when
    its bytes moved since the last enqueue.

    `shadow` holds the bytes last enqueued for this slot, over the SAME full
    capacity extent `enqueue_copy(dst_buf=...)` sends; on equality the
    device already holds this value (the queue is in-order and every kernel
    reading the buffer is enqueued after the copy that staged it), so
    re-sending is pure transfer waste. The comparison is over EXACT BYTES,
    never a semantic summary, so any change -- the rescue's `k` flip from
    `n_cols` to 1 included -- restages automatically with no bookkeeping.
    The fail-safe direction is DEVIATION 1917's (ensemble): a spurious
    mismatch (a stale pinned-tail byte, struct padding) costs one extra
    copy; a skip happens only on bytewise equality, so a changed value is
    never skipped. The snapshot taken here is faithful to what the copy will
    send because DEVIATION 450's invariant keeps `src` unrewritten until
    after the next required drain retires the copy.

    The slots are of two kinds: pure per-node DATA (`d_tree`, `d_tsalt`,
    `d_nb`, `d_nc`) and the loop's CONTROL and ADDRESSING state (`d_items`,
    `d_wl`, `d_blk_base`); the compare-and-skip treats every slot
    identically.

    The fault arm (extratrees/checks/sabotage/w1084b_stage_skip_always.patch,
    a define then)
    skips every re-upload after the first FOR THE DATA SLOTS ONLY:
    the merged forest freezes its first batch's tree ids and tie salts, so
    `device_batched_check`'s merged-vs-serial arms must go RED -- the
    check's `trees_mutually_differ >= 2` fixture guard exists precisely so
    a frozen tree id cannot hide. A REQUIRED-RED ARM MUST PROVABLY
    TERMINATE, and the first version of this arm did not: it froze all
    seven slots, and frozen `d_items`/`d_wl` are the batch's control state
    -- a later cycle's plan can have MORE workload blocks than the frozen
    prefix, at which point `d_wl` hands the kernels garbage entries (the
    first upload sends the pinned buffer's uninitialized tail) whose
    `node_id`s index `d_items` out of bounds; the 2026-09-01 gate run hung
    past 10 minutes with no output. Frozen `d_blk_base` has the same
    addressing hazard (stale bases plus live block counts can write
    `blk_off` out of bounds). So those three stay LIVE under the arm:
    every device loop bound and every address derives from live control
    slots, and the arm terminates by the same argument as the clean run,
    while the frozen draw keys still move every tree after the batch-first
    one. Frozen `d_nb`/`d_nc` are in-bounds by construction (`i * k_old +
    k_old <= nodes * k_cap`), so they may freeze safely.
    """
    var sp = src.unsafe_ptr()
    var hp = shadow.unsafe_ptr()
    comptime if ET_STAGE_LIVE_PREFIX:
        # FAST: compare, snapshot and send the LIVE prefix only. Every
        # kernel bound and address derives from the live counts (see the
        # sabotage paragraph above), so no kernel reads past `live`. The
        # FIRST upload of a slot still sends the full capacity below, so
        # the shadow equals the device over every byte from then on and a
        # later, longer prefix can never skip against unsent bytes.
        if seen_before and live >= 0 and live < n:
            if live == 0:
                return
            var lb = sp.unsafe_bitcast[UInt8]()
            var lh = hp.unsafe_bitcast[UInt8]()
            var bytes = live * size_of[Scalar[dt]]()
            if True:
                var same_live = True
                var j = 0
                while j + 16 <= bytes:
                    if lh.unsafe_load[width=16](j) != lb.unsafe_load[width=16](j):
                        same_live = False
                        break
                    j += 16
                if same_live:
                    while j < bytes:
                        if lh.unsafe_load(j) != lb.unsafe_load(j):
                            same_live = False
                            break
                        j += 1
                if same_live:
                    return
            unsafe_memcpy(dest=hp, src=sp, count=live)
            var view = dst.create_sub_buffer[dt](0, live)
            ctx.enqueue_copy(dst_buf=view, src_ptr=sp)
            return
    if seen_before:
        var same = True
        # DEVIATION 2488: full-capacity byte equality, 16 bytes at a time.
        # TOMBSTONE: MOJOLEARN_ET_SCALAR_STAGE_COMPARE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
        # Restore: git apply experiments/removed/MOJOLEARN_ET_SCALAR_STAGE_COMPARE.expdel2-40-trees.patch
        var sb = sp.unsafe_bitcast[UInt8]()
        var hb = hp.unsafe_bitcast[UInt8]()
        var count = n * size_of[Scalar[dt]]()
        var i = 0
        while i + 16 <= count:
            if hb.unsafe_load[width=16](i) != sb.unsafe_load[width=16](i):
                same = False
                break
            i += 16
        if same:
            while i < count:
                if hb.unsafe_load(i) != sb.unsafe_load(i):
                    same = False
                    break
                i += 1
        if same:
            return
    unsafe_memcpy(dest=hp, src=sp, count=n)
    ctx.enqueue_copy(dst_buf=dst, src_ptr=src.unsafe_ptr())


def stage_batch(
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    work_items: List[NodeWorkItem],
    item_trees: List[Int32],
    plan: WorkloadPlan,
    k: Int,
) raises:
    """Put one batch's work items and workload map on the device.

    Extracted so it can run TWICE per level: once for the batch itself, and
    again after DEVIATION 205's rescue has pointed the same buffers at a
    SUB-batch. The partition reads `d_items` and `d_wl`, so a rescue that left
    the sub-batch there would partition the wrong ranges -- which is a silent
    wrong answer, not a crash, and is exactly the kind of thing an extracted
    function makes impossible to forget.
    """
    comptime TPB = DEVICE_TPB
    var n_nodes = len(work_items)
    ref h_items = ws.h_items
    ref h_wl = ws.h_wl
    ref h_nb = ws.h_nb
    ref h_nc = ws.h_nc

    if len(item_trees) != n_nodes:
        raise Error(
            "stage_batch: "
            + String(n_nodes)
            + " work items but "
            + String(len(item_trees))
            + " tree ids"
        )
    var items_ptr = h_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem]()
    for i in range(n_nodes):  # small-loop(n_nodes: batch work-item descriptors): launch parameter list, batch capped by max_batch_size
        items_ptr[unsafe_offset=i] = work_items[i]
        # DEVIATION 211: the per-item tree id rides with the item.
        ws.h_tree.unsafe_ptr().unsafe_store(i, item_trees[i])
        # DEVIATION 463: the tie-break rank salt rides with it too, keyed on
        # the SAME (tree, node) the host oracle keys on.
        ws.h_tsalt.unsafe_ptr().unsafe_store(
            i,
            split_tie_salt_for(
                UInt32(Int(item_trees[i])), UInt32(Int(work_items[i].idx))
            ),
        )
    var wl_ptr = h_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo]()
    for i in range(plan.n_blocks_dimx):  # small-loop(plan.n_blocks_dimx: workload map entries): one launch descriptor per grid block
        wl_ptr[unsafe_offset=i] = plan.info[i]
    var base_acc = 0
    for i in range(n_nodes):  # small-loop(n_nodes: per-node block offsets): launch parameter list, batch capped by max_batch_size
        h_nb.unsafe_ptr().unsafe_store(i, Int32(i * Int(k)))
        h_nc.unsafe_ptr().unsafe_store(i, Int32(Int(k)))
        # Where node `i`'s blocks start in the flattened workload array.
        # `build_workload_info` lays them out contiguously in node order,
        # so this repeats the running sum it performs -- deviation 203's
        # scan pass needs that base and the device cannot derive it.
        ws.h_blk_base.unsafe_ptr().unsafe_store(i, Int32(base_acc))
        var nb_i = ceildiv(
            Int(work_items[i].instances.count), TPB * PART_ROWS_PER_THREAD
        )
        if nb_i < 1:
            nb_i = 1
        base_acc += nb_i

    # DEVIATION 472: each of the seven copies is byte-compared against the
    # bytes LAST ENQUEUED for its slot and skipped on equality (fail-safe
    # in DEVIATION 1917's direction: a spurious mismatch costs one copy, a
    # changed value is never skipped -- see `_stage_upload_if_changed`).
    # No slot is special-cased: `d_nb`/`d_nc` are byte-constant across a
    # group at fixed `k` (staged as `i * k` and `k`, never reading the
    # work items) and `d_tree` is constant while the frontier composition
    # is stable, so those collapse to one copy per group BY the compare,
    # not by bookkeeping; the rescue's `k` change restages them the same
    # way. The no-retry restage skip at the level loop's retry check
    # (DEVIATION 455's `elif len(retry) > 0`) is a different mechanism and
    # stays where it is.
    var seen = ws.stage_valid
    _stage_upload_if_changed(
        ctx,
        ws.d_items,
        ws.h_items,
        ws.s_items,
        ws.cap_nodes * size_of[NodeWorkItem](),
        seen,
        n_nodes * size_of[NodeWorkItem](),
    )
    _stage_upload_if_changed(
        ctx, ws.d_tree, ws.h_tree, ws.s_tree, ws.cap_nodes, seen, n_nodes
    )
    _stage_upload_if_changed(
        ctx, ws.d_tsalt, ws.h_tsalt, ws.s_tsalt, ws.cap_nodes, seen,
        n_nodes,
    )
    _stage_upload_if_changed(
        ctx,
        ws.d_wl,
        ws.h_wl,
        ws.s_wl,
        ws.cap_blocks * size_of[WorkloadInfo](),
        seen,
        plan.n_blocks_dimx * size_of[WorkloadInfo](),
    )
    _stage_upload_if_changed(
        ctx, ws.d_nb, ws.h_nb, ws.s_nb, ws.cap_nodes, seen, n_nodes
    )
    _stage_upload_if_changed(
        ctx, ws.d_nc, ws.h_nc, ws.s_nc, ws.cap_nodes, seen, n_nodes
    )
    _stage_upload_if_changed(
        ctx,
        ws.d_blk_base,
        ws.h_blk_base,
        ws.s_blk_base,
        ws.cap_nodes,
        seen,
        n_nodes,
    )
    ws.stage_valid = True
    # DEVIATION 450: no trailing synchronize. The copies above are queue-
    # ordered ahead of every kernel that reads their destinations, and the
    # `h_*` staging they read from is not rewritten until after the next
    # REQUIRED drain (the reduce readback, or the survey's) -- so the only
    # thing a sync here bought was one more per-cycle stall. cuML's
    # `doSplit` enqueues its `update_device` calls the same way and drains
    # ONCE, at `handle.sync_stream` (`builder.cuh:492-494`).

def _enqueue_multi_reg_score[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_rows: Int32,
    k: Int,
    seed: UInt64,
    n_blocks: Int,
    n_acc: Int,
) raises:
    """audit trees-multi2: the multi-output regressor's score pass (`node_feature_score_multi_reg_kernel`): one
    fixed-point label sum per target (+ the weight units, WEIGHTED), the same workspace cells, grid and block as the
    single-output launch; a cell of more than DEVICE_MAX_ACC accumulators takes the WIDE form (global atomic
    accumulators). Unweighted, the weight pointer is the dataset's (empty) weight plane, unread. MISSING (lane
    w1101b): the kernels' form for a fit whose X holds a NaN."""
    comptime TPB = DEVICE_TPB
    if n_acc > DEVICE_MAX_ACC:
        if dataset.weighted:
            _launch_multi_reg_score[1, True, True, MISSING](ctx, ws, dataset, d_row_ids, n_rows, k, seed, n_blocks,
                                                           n_acc)
        else:
            _launch_multi_reg_score[1, False, True, MISSING](ctx, ws, dataset, d_row_ids, n_rows, k, seed, n_blocks,
                                                            n_acc)
        return
    if dataset.weighted:
        _launch_multi_reg_score[DEVICE_MAX_ACC, True, False, MISSING](ctx, ws, dataset, d_row_ids, n_rows, k, seed,
                                                                     n_blocks, n_acc)
    else:
        _launch_multi_reg_score[DEVICE_MAX_ACC, False, False, MISSING](ctx, ws, dataset, d_row_ids, n_rows, k, seed,
                                                                      n_blocks, n_acc)


def _launch_multi_reg_score[MAX_ACC: Int, WEIGHTED: Bool, WIDE: Bool, MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_rows: Int32,
    k: Int,
    seed: UInt64,
    n_blocks: Int,
    n_acc: Int,
) raises:
    """One instantiation of `_enqueue_multi_reg_score`'s launch (audit trees-multi2)."""
    comptime TPB = DEVICE_TPB
    ctx.enqueue_function[node_feature_score_multi_reg_kernel[TPB, MAX_ACC, WEIGHTED, WIDE, MISSING]](
        ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
        ws.d_nblocks.unsafe_ptr(), ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
        dataset.search_data_ptr(), d_row_ids.unsafe_ptr(), dataset.d_labels.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
        ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(), n_rows, Int32(k), Int32(n_acc), seed,
        dataset.n_cols, dataset.weights_ptr(), ws.d_thresh.unsafe_ptr(), dataset.n_outputs,
        grid_dim=search_grid(n_blocks, Int(k)), block_dim=(TPB, 1, 1),
    )


def _enqueue_multi_reg_finalize[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    k: Int,
    seed: UInt64,
    params: DecisionTreeParams,
    n_cells: Int,
    n_acc: Int,
) raises:
    """audit trees-multi2: the multi-output regressor's finalize pass (`node_feature_score_finalize_multi_reg_kernel`,
    the row-count rejection, WEIGHTED the side test on the weight units; the key is the candidate pass's). Its
    accumulator bound is ET_MULTI_MAX_ACC + 1 (the targets and the weight units): the pass reads the cell's global
    words, no per-thread array."""
    if dataset.weighted:
        ctx.enqueue_function[node_feature_score_finalize_multi_reg_kernel[ET_MULTI_MAX_ACC + 1, True, MISSING]](
            ws.d_status.unsafe_ptr(), ws.d_thresh.unsafe_ptr(), ws.d_gnum.unsafe_ptr(), ws.d_gden.unsafe_ptr(),
            ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
            ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(),
            Int32(n_cells), Int32(k), Int32(n_acc), seed, params.min_samples_leaf,
            dataset.min_weight_units, dataset.n_outputs,
            grid_dim=ceildiv(n_cells, 64), block_dim=64,
        )
        return
    ctx.enqueue_function[node_feature_score_finalize_multi_reg_kernel[ET_MULTI_MAX_ACC + 1, False, MISSING]](
        ws.d_status.unsafe_ptr(), ws.d_thresh.unsafe_ptr(), ws.d_gnum.unsafe_ptr(), ws.d_gden.unsafe_ptr(),
        ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
        ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(),
        Int32(n_cells), Int32(k), Int32(n_acc), seed, params.min_samples_leaf, Int64(0),
        dataset.n_outputs,
        grid_dim=ceildiv(n_cells, 64), block_dim=64,
    )


def _enqueue_multi_reg_candidates(
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    params: DecisionTreeParams,
    n_cells: Int,
    n_acc: Int,
) raises:
    """audit trees-multi2: the multi-output regressor's candidate pass (`score_to_candidate_multi_reg_kernel`: the
    mean over the targets of each target's gain in its own units, `multi_reg_gain_per_split`, the metric and the
    float key), the target scales from `dataset.d_tscales`."""
    if dataset.weighted:
        ctx.enqueue_function[score_to_candidate_multi_reg_kernel[True]](
            ws.c_q.unsafe_ptr(), ws.c_c.unsafe_ptr(), ws.c_m.unsafe_ptr(), ws.c_l.unsafe_ptr(), ws.c_nu.unsafe_ptr(),
            ws.c_de.unsafe_ptr(), ws.c_v.unsafe_ptr(), ws.d_status.unsafe_ptr(), ws.d_thresh.unsafe_ptr(),
            ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
            ws.d_colids.unsafe_ptr(), Int32(n_cells), Int32(n_acc), params.min_samples_leaf,
            params.split_criterion, dataset.n_outputs, dataset.d_tscales.unsafe_ptr(),
            grid_dim=ceildiv(n_cells, 64), block_dim=64,
        )
        return
    ctx.enqueue_function[score_to_candidate_multi_reg_kernel[False]](
        ws.c_q.unsafe_ptr(), ws.c_c.unsafe_ptr(), ws.c_m.unsafe_ptr(), ws.c_l.unsafe_ptr(), ws.c_nu.unsafe_ptr(),
        ws.c_de.unsafe_ptr(), ws.c_v.unsafe_ptr(), ws.d_status.unsafe_ptr(), ws.d_thresh.unsafe_ptr(),
        ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
        ws.d_colids.unsafe_ptr(), Int32(n_cells), Int32(n_acc), params.min_samples_leaf,
        params.split_criterion, dataset.n_outputs, dataset.d_tscales.unsafe_ptr(),
        grid_dim=ceildiv(n_cells, 64), block_dim=64,
    )


def _enqueue_multi_leaves[MAX_OUT: Int, WIDE: Bool](
    ctx: DeviceContext,
    mut d_leaves: DeviceBuffer[DType.float32],
    mut d_visit: DeviceBuffer[DType.int32],
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_ranges: DeviceBuffer[DType.uint8],
    mut d_row_ids: DeviceBuffer[DType.int32],
    mut dataset: DeviceDataset,
    k_out: Int,
    total_nodes: Int,
) raises:
    """lane trees-multi2: a multi-output classifier's leaf pass WITHOUT row weights (`leaf_multi_kernel`: each output
    normalized by its own total; WIDE, audit trees-multi2 B, a leaf of more than MAX_OUT values). The weight pointer
    is the dataset's (empty) weight plane, unread. A fit with row weights: `_enqueue_weighted_classification_leaves`
    (this function's weighted launch moved there)."""
    ctx.enqueue_function[leaf_multi_kernel[DEVICE_TPB, MAX_OUT, zero_fill=True, WIDE=WIDE]](
        d_leaves.unsafe_ptr(), d_visit.unsafe_ptr(),
        d_nodes.unsafe_ptr().unsafe_bitcast[SparseTreeNode[DType.float32]](),
        d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](), d_row_ids.unsafe_ptr(),
        dataset.d_labels.unsafe_ptr(), Int32(k_out), dataset.weights_ptr(),
        dataset.n_outputs, dataset.stride,
        grid_dim=(total_nodes, 1, 1), block_dim=(DEVICE_TPB, 1, 1),
    )


def _enqueue_weighted_multi_leaves[MAX_OUT: Int, WIDE: Bool](
    ctx: DeviceContext,
    mut d_leaves: DeviceBuffer[DType.float32],
    mut d_visit: DeviceBuffer[DType.int32],
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_ranges: DeviceBuffer[DType.uint8],
    mut d_row_ids: DeviceBuffer[DType.int32],
    mut dataset: DeviceDataset,
    k_out: Int,
    total_nodes: Int,
    mut d_units: DeviceBuffer[DType.int32],
) raises:
    """A multi-output classifier's leaf pass with row weights (`leaf_multi_weighted_kernel`; `_enqueue_multi_leaves`
    with the fixed-point weight plane read and each leaf's weight units stored into `d_units`)."""
    ctx.enqueue_function[leaf_multi_weighted_kernel[DEVICE_TPB, MAX_OUT, zero_fill=True, WIDE=WIDE]](
        d_leaves.unsafe_ptr(), d_visit.unsafe_ptr(),
        d_nodes.unsafe_ptr().unsafe_bitcast[SparseTreeNode[DType.float32]](),
        d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](), d_row_ids.unsafe_ptr(),
        dataset.d_labels.unsafe_ptr(), Int32(k_out), dataset.weights_ptr(),
        dataset.n_outputs, dataset.stride, d_units.unsafe_ptr(), dataset.tree_slot_rows, dataset.n_rows,
        grid_dim=(total_nodes, 1, 1), block_dim=(DEVICE_TPB, 1, 1),
    )


def _enqueue_weighted_classification_leaves[MAX_OUT: Int](
    ctx: DeviceContext,
    mut d_leaves: DeviceBuffer[DType.float32],
    mut d_visit: DeviceBuffer[DType.int32],
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_ranges: DeviceBuffer[DType.uint8],
    mut d_row_ids: DeviceBuffer[DType.int32],
    mut dataset: DeviceDataset,
    k_out: Int,
    total_nodes: Int,
    mut d_units: DeviceBuffer[DType.int32],
) raises:
    """The classification leaf pass of a fit WITH row weights (`dataset.weighted`; the weighted launches
    `_enqueue_classification_leaves` made, moved here unchanged but for one argument): the same kernels, each leaf's
    weight units (the integer total its values are divided by) stored into `d_units`, one int32 a node (THE LEAVES'
    WEIGHT UNITS, kernels/builder_kernels_impl.mojo `_leaf_body`). One launch for the group, as before."""
    if dataset.n_outputs > Int32(1):
        if k_out > MAX_OUT:
            _enqueue_weighted_multi_leaves[MAX_OUT, True](ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids,
                                                          dataset, k_out, total_nodes, d_units)
            return
        _enqueue_weighted_multi_leaves[MAX_OUT, False](ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids, dataset,
                                                       k_out, total_nodes, d_units)
        return
    ctx.enqueue_function[
        leaf_weighted_kernel[DEVICE_TPB, MAX_OUT, zero_fill=True]
    ](
        d_leaves.unsafe_ptr(),
        d_visit.unsafe_ptr(),
        d_nodes.unsafe_ptr().unsafe_bitcast[
            SparseTreeNode[DType.float32]
        ](),
        d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](),
        d_row_ids.unsafe_ptr(),
        dataset.d_labels.unsafe_ptr(),
        Int32(k_out),
        Float32(1.0),  # classification: no fixed-point rescale
        dataset.weights_ptr(),
        d_units.unsafe_ptr(),
        dataset.tree_slot_rows,
        dataset.n_rows,
        grid_dim=(total_nodes, 1, 1),
        block_dim=(DEVICE_TPB, 1, 1),
    )


def _et_take_leaf_units(
    mut h_units: HostBuffer[DType.int32],
    mut trees_out: List[TreeMetaDataNode[DType.float32]],
    g: Int,
    weight_scale: Float32,
) raises:
    """THE LEAVES' WEIGHT UNITS of a group fitted with row weights, into its trees (`TreeMetaDataNode.leaf_units`):
    `h_units` holds the group's concatenated nodes' words (the weighted leaf kernels' `out_units`, copied back in
    the drain the group's download synchronized), the group's `g` trees are the last `g` of `trees_out`, concatenated
    in that order (`etl_tree_base_kernel`'s exclusive prefix over the slots, `_et_host_upload_nodes`). One block copy
    a tree; nothing for a fit without row weights (never called)."""
    var first_out = len(trees_out) - g
    if first_out < 0:
        raise Error("ET leaf weight units: the group's trees are not in the output")
    var up = h_units.unsafe_ptr()
    var base = 0
    for s in range(g):  # driver-loop: over the group's tree slots, one block copy each
        var n_s = len(trees_out[first_out + s].sparsetree)
        var units = List[Int32](length=n_s, fill=Int32(0))
        unsafe_memcpy(dest=units.unsafe_ptr(), src=up.unsafe_offset(base), count=n_s)
        trees_out[first_out + s].leaf_units = units^
        trees_out[first_out + s].weight_scale = weight_scale  # (lane w520-s4a) the units' scale (tree_)
        base += n_s


def _et_take_leaf_moments(
    mut h_moments: HostBuffer[DType.int64],
    mut trees_out: List[TreeMetaDataNode[DType.float32]],
    g: Int,
    label_scale: Float32,
    weight_scale: Float32,
) raises:
    """(lane w520-s4a) THE LEAVES' SECOND MOMENTS of a single-output regression group, into its trees
    (`TreeMetaDataNode.leaf_moments`, with the fit's scales): `h_moments` the group's concatenated leaf words, two
    int64 a node, word 0 the leaf's label sum q and word 1 its second moment z (`_leaf_single_body`; copied back in
    the drain the group's download synchronized), the group's `g` trees the last `g` of `trees_out`
    (`_et_take_leaf_units`' order). Two words a node, a tree at a time; nothing per row."""
    var first_out = len(trees_out) - g
    if first_out < 0:
        raise Error("ET leaf moments: the group's trees are not in the output")
    var mp = h_moments.unsafe_ptr()
    var base = 0
    for s in range(g):  # driver-loop: over the group's tree slots
        ref tree = trees_out[first_out + s]
        var n_s = len(tree.sparsetree)
        var moments = List[Int64](length=2 * n_s, fill=Int64(0))
        for i in range(n_s):  # driver-loop: over one tree's nodes
            if tree.sparsetree[i].IsLeaf():
                moments[2 * i] = mp[unsafe_offset = 2 * (base + i)]
                moments[2 * i + 1] = mp[unsafe_offset = 2 * (base + i) + 1]
        tree.leaf_moments = moments^
        tree.label_scale = label_scale
        tree.weight_scale = weight_scale
        base += n_s


def _et_take_target_moments(
    mut h_moments: HostBuffer[DType.int64],
    mut trees_out: List[TreeMetaDataNode[DType.float32]],
    g: Int,
    target_scales: List[Float32],
) raises:
    """(lane w702) `_et_take_leaf_moments` for a MULTI-OUTPUT regression group: `h_moments` the group's concatenated
    words, 2 x targets int64 a node (`_leaf_multi_reg_body`, which wrote an internal node's words 0), into the
    group's `g` trees (the last `g` of `trees_out`), one block copy a tree, with the targets' label scales. The
    weight scale of a fit with row weights is `_et_take_leaf_units`'."""
    var first_out = len(trees_out) - g
    if first_out < 0:
        raise Error("ET leaf moments: the group's trees are not in the output")
    var width = 2 * len(target_scales)
    var mp = h_moments.unsafe_ptr()
    var base = 0
    for s in range(g):  # driver-loop: over the group's tree slots, one block copy each
        ref tree = trees_out[first_out + s]
        var words = len(tree.sparsetree) * width
        var moments = List[Int64](length=words, fill=Int64(0))
        unsafe_memcpy(dest=moments.unsafe_ptr(), src=mp.unsafe_offset(base), count=words)
        tree.leaf_moments = moments^
        tree.target_scales = target_scales.copy()
        base += words


def _enqueue_classification_leaves[MAX_OUT: Int](
    ctx: DeviceContext,
    mut d_leaves: DeviceBuffer[DType.float32],
    mut d_visit: DeviceBuffer[DType.int32],
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_ranges: DeviceBuffer[DType.uint8],
    mut d_row_ids: DeviceBuffer[DType.int32],
    mut dataset: DeviceDataset,
    k_out: Int,
    total_nodes: Int,
) raises:
    """Keep the established leaf kernel for <=16 classes; admit all 32.

    The old fixed width silently zeroed probabilities above 16 classes,
    even though split search admitted 32. The wider leaf kernel performs
    the same per-class integer counts and probability normalization.

    A fit WITHOUT row weights only: the caller sends a fit with row weights
    to `_enqueue_weighted_classification_leaves` (the weighted launch this
    function made moved there; one test of `dataset.weighted` per group
    either way).
    """
    if dataset.n_outputs > Int32(1):
        # lane trees-multi2: a multi-output classifier's leaf (each output normalized by its own total); one
        # compare per tree for every other fit, the single-output launches below unchanged. A leaf wider than
        # MAX_OUT (audit trees-multi2 B: up to ET_MULTI_MAX_ACC values) takes the WIDE leaf (no per-thread array).
        if k_out > MAX_OUT:
            _enqueue_multi_leaves[MAX_OUT, True](ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids, dataset, k_out,
                                                 total_nodes)
            return
        _enqueue_multi_leaves[MAX_OUT, False](ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids, dataset, k_out,
                                              total_nodes)
        return
    # (w570a) d_ranges is handed twice (out_moments, unread by classification): one any-origin view for both, not
    # two mutable borrows of one buffer in one launch ("aliasing values passed mutably to 'args'"; the form of
    # x_neighbors/fp_dev.mojo op_fp_pairs). The same pointer as before; nothing added to the launch
    var p_ranges = d_ranges.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[
        leaf_kernel[DEVICE_TPB, MAX_OUT, True, zero_fill=True]
    ](
        d_leaves.unsafe_ptr(),
        d_visit.unsafe_ptr(),
        d_nodes.unsafe_ptr().unsafe_bitcast[
            SparseTreeNode[DType.float32]
        ](),
        p_ranges.unsafe_bitcast[InstanceRange](),
        d_row_ids.unsafe_ptr(),
        dataset.d_labels.unsafe_ptr(),
        Int32(k_out),
        Float32(1.0),  # classification: no fixed-point rescale
        p_ranges.unsafe_bitcast[Int64](),  # out_moments: classification, unread
        grid_dim=(total_nodes, 1, 1),
        block_dim=(DEVICE_TPB, 1, 1),
    )


def _enqueue_classification_score_multi[MAX_ACC: Int, MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_rows: Int32,
    k: Int,
    n_classes: Int32,
    seed: UInt64,
    params: DecisionTreeParams,
    n_cells: Int,
    n_blocks_dimx: Int,
) raises:
    """lane trees-multi2: `_enqueue_classification_score` for a MULTI-OUTPUT classifier. A cell of at most `MAX_ACC`
    accumulators (the class-count dispatch's width) takes the per-thread arrays; a wider one (audit trees-multi2 B:
    `n_outputs * stride` above the dispatch's 32, up to ET_MULTI_MAX_ACC) the WIDE passes, whose score adds straight
    into the cell's global words. One compare per level cycle, multi-output fits only."""
    if Int(n_classes) > MAX_ACC:
        _enqueue_multi_passes[1, ET_MULTI_MAX_ACC, True, MISSING](
            ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed, params, n_cells, n_blocks_dimx,
        )
        return
    _enqueue_multi_passes[MAX_ACC, MAX_ACC, False, MISSING](
        ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed, params, n_cells, n_blocks_dimx,
    )


def _enqueue_multi_passes[SCORE_ACC: Int, FINAL_ACC: Int, WIDE: Bool, MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_rows: Int32,
    k: Int,
    n_classes: Int32,
    seed: UInt64,
    params: DecisionTreeParams,
    n_cells: Int,
    n_blocks_dimx: Int,
) raises:
    """The multi-output classifier's score pass (`node_feature_score_multi_kernel`, WEIGHTED with the fixed-point
    row weights) and finalize pass (`node_feature_score_finalize_multi_kernel`), the dataset's `n_outputs` and
    `stride` handed to both, the same workspace cells, grid and block as the single-output launches. Unweighted, the
    score kernel's weight pointer is the dataset's (empty) weight plane, unread. `SCORE_ACC` the score kernel's
    per-thread slots (1 under WIDE: none used), `FINAL_ACC` the finalize's bound on a cell's accumulators."""
    comptime TPB = DEVICE_TPB
    if dataset.weighted:
        ctx.enqueue_function[node_feature_score_multi_kernel[TPB, SCORE_ACC, True, False, WIDE, MISSING]](
            ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
            ws.d_nblocks.unsafe_ptr(), ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
            dataset.search_data_ptr(), d_row_ids.unsafe_ptr(), dataset.d_labels.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(), n_rows, Int32(k), n_classes, seed,
            dataset.n_cols, dataset.weights_ptr(), ws.d_thresh.unsafe_ptr(), dataset.n_outputs, dataset.stride,
            dataset.tree_slot_rows,
            grid_dim=search_grid(n_blocks_dimx, Int(k)), block_dim=(TPB, 1, 1),
        )
        ctx.enqueue_function[node_feature_score_finalize_multi_kernel[FINAL_ACC, True, MISSING]](
            ws.d_status.unsafe_ptr(), ws.d_thresh.unsafe_ptr(), ws.d_gnum.unsafe_ptr(), ws.d_gden.unsafe_ptr(),
            ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
            ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(),
            Int32(n_cells), Int32(k), n_classes, seed, params.min_samples_leaf, dataset.min_weight_units,
            dataset.n_outputs, dataset.stride, dataset.tree_least_ptr(), dataset.tree_slot_rows,
            grid_dim=ceildiv(n_cells, 64), block_dim=64,
        )
        return
    ctx.enqueue_function[node_feature_score_multi_kernel[TPB, SCORE_ACC, False, False, WIDE, MISSING]](
        ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
        ws.d_nblocks.unsafe_ptr(), ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
        dataset.search_data_ptr(), d_row_ids.unsafe_ptr(), dataset.d_labels.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
        ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(), n_rows, Int32(k), n_classes, seed,
        dataset.n_cols, dataset.weights_ptr(), ws.d_thresh.unsafe_ptr(), dataset.n_outputs, dataset.stride, Int32(0),
        grid_dim=search_grid(n_blocks_dimx, Int(k)), block_dim=(TPB, 1, 1),
    )
    ctx.enqueue_function[node_feature_score_finalize_multi_kernel[FINAL_ACC, False, MISSING]](
        ws.d_status.unsafe_ptr(), ws.d_thresh.unsafe_ptr(), ws.d_gnum.unsafe_ptr(), ws.d_gden.unsafe_ptr(),
        ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
        ws.d_min.unsafe_ptr(), ws.d_max.unsafe_ptr(), ws.d_missing.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), ws.d_colids.unsafe_ptr(), ws.d_tree.unsafe_ptr(),
        Int32(n_cells), Int32(k), n_classes, seed, params.min_samples_leaf, Int64(0),
        dataset.n_outputs, dataset.stride, dataset.tree_least_ptr(), Int32(0),
        grid_dim=ceildiv(n_cells, 64), block_dim=64,
    )


def _enqueue_classification_score[MAX_ACC: Int, MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_rows: Int32,
    k: Int,
    n_classes: Int32,
    seed: UInt64,
    params: DecisionTreeParams,
    n_cells: Int,
    n_blocks_dimx: Int,
) raises:
    """Launch class-sized integer scoring with the selected count storage.

    Global accumulators stay packed at the runtime class count. The kernel
    chooses private arrays or sharded shared counts; both retain exactly the
    same integers, row assignment, random draws and score finalization.
    """
    comptime TPB = DEVICE_TPB
    if dataset.n_outputs > Int32(1):
        # lane trees-multi2: a multi-output classifier's score and finalize passes (one accumulator per output and
        # class; every output pure; the key over all outputs). One compare per level cycle for every other fit, beside
        # the class-count dispatch above it; the single-output launches below are unchanged
        _enqueue_classification_score_multi[MAX_ACC, MISSING](
            ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed, params, n_cells, n_blocks_dimx,
        )
        return
    # lane sk-kernels: the weighted classifier's twins (row weights in the
    # class accumulators); the unweighted launches below are unchanged.
    if dataset.weighted:
        ctx.enqueue_function[
            node_feature_score_weighted_kernel[TPB, MAX_ACC, False, MISSING]
        ](
            ws.d_nleft.unsafe_ptr(),
            ws.d_ntotal.unsafe_ptr(),
            ws.d_accl.unsafe_ptr(),
            ws.d_acct.unsafe_ptr(),
            ws.d_nblocks.unsafe_ptr(),
            ws.d_min.unsafe_ptr(),
            ws.d_max.unsafe_ptr(),
            ws.d_missing.unsafe_ptr(),
            dataset.search_data_ptr(),
            d_row_ids.unsafe_ptr(),
            dataset.d_labels.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            ws.d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            n_rows,
            Int32(k),
            n_classes,
            seed,
            dataset.n_cols,
            dataset.weights_ptr(),
            ws.d_thresh.unsafe_ptr(),
            dataset.tree_slot_rows,
            grid_dim=search_grid(n_blocks_dimx, Int(k)),
            block_dim=(TPB, 1, 1),
        )
        ctx.enqueue_function[
            node_feature_score_finalize_weighted_kernel[MAX_ACC, MISSING]
        ](
            ws.d_status.unsafe_ptr(),
            ws.d_thresh.unsafe_ptr(),
            ws.d_gnum.unsafe_ptr(),
            ws.d_gden.unsafe_ptr(),
            ws.d_nleft.unsafe_ptr(),
            ws.d_ntotal.unsafe_ptr(),
            ws.d_accl.unsafe_ptr(),
            ws.d_acct.unsafe_ptr(),
            ws.d_min.unsafe_ptr(),
            ws.d_max.unsafe_ptr(),
            ws.d_missing.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            Int32(n_cells),
            Int32(k),
            n_classes,
            seed,
            params.min_samples_leaf,
            dataset.min_weight_units,
            dataset.tree_least_ptr(),
            dataset.tree_slot_rows,
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )
        return
    ctx.enqueue_function[
        node_feature_score_kernel[TPB, MAX_ACC, True, False, MISSING]
    ](
        ws.d_nleft.unsafe_ptr(),
        ws.d_ntotal.unsafe_ptr(),
        ws.d_accl.unsafe_ptr(),
        ws.d_acct.unsafe_ptr(),
        ws.d_nblocks.unsafe_ptr(),
        ws.d_min.unsafe_ptr(),
        ws.d_max.unsafe_ptr(),
        ws.d_missing.unsafe_ptr(),
        dataset.search_data_ptr(),
        d_row_ids.unsafe_ptr(),
        dataset.d_labels.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
        ws.d_colids.unsafe_ptr(),
        ws.d_tree.unsafe_ptr(),
        n_rows,
        Int32(k),
        n_classes,
        seed,
        dataset.n_cols,
        ws.d_thresh.unsafe_ptr(),
        grid_dim=search_grid(n_blocks_dimx, Int(k)),
        block_dim=(TPB, 1, 1),
    )
    ctx.enqueue_function[
        node_feature_score_finalize_kernel[MAX_ACC, True, MISSING]
    ](
        ws.d_status.unsafe_ptr(),
        ws.d_thresh.unsafe_ptr(),
        ws.d_gnum.unsafe_ptr(),
        ws.d_gden.unsafe_ptr(),
        ws.d_nleft.unsafe_ptr(),
        ws.d_ntotal.unsafe_ptr(),
        ws.d_accl.unsafe_ptr(),
        ws.d_acct.unsafe_ptr(),
        ws.d_min.unsafe_ptr(),
        ws.d_max.unsafe_ptr(),
        ws.d_missing.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        ws.d_colids.unsafe_ptr(),
        ws.d_tree.unsafe_ptr(),
        Int32(n_cells),
        Int32(k),
        n_classes,
        seed,
        params.min_samples_leaf,
        grid_dim=ceildiv(n_cells, 64),
        block_dim=64,
    )


def _enqueue_raw_range(
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_blocks: Int,
    columns_per_node: Int,
    tiled: Bool,
) raises:
    """The raw-value range launch. The kernels' FUSED_SMALL parameter is
    always False here since the T05 sweep (2026-11-15)."""
    comptime TPB = DEVICE_TPB
    if tiled:
        ctx.enqueue_function[node_feature_range_tiled_kernel[TPB,ET_FEATURE_TILE,DType.float32,False]](
            ws.d_minkey.unsafe_ptr(),ws.d_maxkey.unsafe_ptr(),
            ws.d_missing.unsafe_ptr(),ws.d_merges.unsafe_ptr(),
            dataset.d_data_rm.unsafe_ptr(),d_row_ids.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            ws.d_colids.unsafe_ptr(),dataset.n_cols,Int32(columns_per_node),
            dataset.d_quant.unsafe_ptr(),
            grid_dim=(n_blocks,ceildiv(columns_per_node,ET_FEATURE_TILE),1),
            block_dim=(TPB,1,1),
        )
    else:
        ctx.enqueue_function[node_feature_range_kernel[TPB,False,False]](
            ws.d_minkey.unsafe_ptr(),ws.d_maxkey.unsafe_ptr(),
            ws.d_missing.unsafe_ptr(),ws.d_merges.unsafe_ptr(),
            dataset.search_data_ptr(),d_row_ids.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            ws.d_colids.unsafe_ptr(),dataset.n_rows,dataset.n_cols,
            Int32(columns_per_node),
            grid_dim=search_grid(n_blocks,columns_per_node),block_dim=(TPB,1,1),
        )


def split_tie_tally_kernel(
    out_tally: MutPointer[Int32, MutAnyOrigin],
    r_c: MutPointer[Int32, MutAnyOrigin],
    ties: MutPointer[Int32, MutAnyOrigin],
    n_nodes: Int32,
):
    """`MOJOLEARN_ET_TIE_STATS` only (a measurement define): one thread per
    node adds to `out_tally[0]` when the node's reduce decided a column and
    to `out_tally[1]` when two or more candidates tied exactly. Integer
    atomics, so the two counts are exact in any order. Replaces the host
    walk over the per-node readback (cpu4-forest)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_nodes):
        return
    if r_c[unsafe_offset=i] >= 0:
        _ = Atomic.fetch_add(out_tally, Int32(1))
        if ties[unsafe_offset=i] >= Int32(2):
            _ = Atomic.fetch_add(out_tally.unsafe_offset(1), Int32(1))


def pack_splits_kernel(
    out_splits: MutPointer[Split, MutAnyOrigin],
    r_q: MutPointer[Float32, MutAnyOrigin],
    r_c: MutPointer[Int32, MutAnyOrigin],
    r_m: MutPointer[Float32, MutAnyOrigin],
    r_v: MutPointer[Int32, MutAnyOrigin],
    r_l: MutPointer[Int32, MutAnyOrigin],
    n_nodes: Int32,
):
    """cpu3-trees: one thread per node, the batch's `Split` exactly as the
    host loop built it (`builder.cuh:492-494`): the winner's threshold,
    column, gain and left count, with the gain forced to `MIN_FINITE` when
    the node has no valid candidate (`r_v == 0`) or no column. Pure moves
    and one select: no bit moves."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_nodes):
        return
    var colid = r_c[unsafe_offset=i]
    var metric = r_m[unsafe_offset=i]
    if r_v[unsafe_offset=i] == 0 or colid < 0:
        metric = Float32.MIN_FINITE
    out_splits[unsafe_offset=i] = Split(
        r_q[unsafe_offset=i], colid, metric, r_l[unsafe_offset=i]
    )


def pack_regression_splits_kernel[
    T: DType
](
    out_splits: MutPointer[Split, MutAnyOrigin],
    r_q: MutPointer[Float32, MutAnyOrigin],
    r_c: MutPointer[Int32, MutAnyOrigin],
    r_m: MutPointer[Float32, MutAnyOrigin],
    r_nu: MutPointer[Int64, MutAnyOrigin],
    r_v: MutPointer[Int32, MutAnyOrigin],
    r_l: MutPointer[Int32, MutAnyOrigin],
    items: MutPointer[NodeWorkItem, MutAnyOrigin],
    row_ids: MutPointer[Int32, MutAnyOrigin],
    targets: MutPointer[Scalar[T], MutAnyOrigin],
    weights: MutPointer[Int32, MutAnyOrigin],
    n_out_in: Int32,
    n_nodes: Int32,
):
    """`pack_splits_kernel` for a regressor, one block of `ET_PURE_TPB` threads per node: a node whose rows all hold
    the same target is a leaf, as scikit-learn's is (`_tree.pyx`: `is_leaf or impurity <= EPSILON`), so its winner is
    packed as no split. (DEVIATION 216's companion, which only the classifier's finalize had: `SCORE_STATUS_PURE_NODE`
    reads the class tallies. A regressor's zero-gain split passes `split_not_valid`, and a node of equal targets was
    split down to single rows; lane w722.)

    `targets`, rows x `n_out_in`: the quantized labels (T int32) of an unweighted fit, the raw targets (T float32) of
    a weighted one, read on the rows of nonzero weight units.

    WHICH NODES READ ROWS. Unweighted, a node of equal targets has the winning key 0 under every criterion
    (`regression_key`, `equal_side_means`), so a node of any other key reads none: only a zero-gain node is asked, and
    a pure one is no longer grown. Weighted, each row's w * y and w are rounded on their own, so a pure node's key is
    not exactly 0 and the search holds nothing that settles it: every node is asked. The threads stride the rows, each
    to its first difference. Integer and equality tests only: the host's answer (`_exact_node_is_pure`) on every
    vendor."""
    comptime WEIGHTED = T == DType.float32
    var i = Int(block_idx.x)
    if i >= Int(n_nodes):
        return
    var sh = stack_allocation[
        ET_PURE_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED
    ]()
    var tid = Int(thread_idx.x)
    var n_out = Int(n_out_in)
    var colid = r_c[unsafe_offset=i]
    var metric = r_m[unsafe_offset=i]
    if r_v[unsafe_offset=i] == 0 or colid < 0:
        metric = Float32.MIN_FINITE
    elif WEIGHTED or r_nu[unsafe_offset=i] == Int64(0):
        var item = items[unsafe_offset=i]
        var p = Int(item.instances.begin) + tid
        var stop = Int(item.instances.begin) + Int(item.instances.count)
        var first = Int32(-1)  # this thread's first row; -1 none, -2 two of its rows differ
        while p < stop:
            var row = row_ids[unsafe_offset=p]
            p += ET_PURE_TPB
            comptime if WEIGHTED:
                if weights[unsafe_offset=Int(row)] <= Int32(0):
                    continue
            if first < Int32(0):
                first = row
                continue
            if et_targets_differ(targets, Int(row), Int(first), n_out):
                first = Int32(-2)
                break
        sh[unsafe_offset=tid] = first
        barrier()
        if tid == 0:
            var lead = Int32(-1)
            var pure = True
            for t in range(ET_PURE_TPB):  # small-loop(the block's threads)
                var held = sh[unsafe_offset=t]
                if held == Int32(-1):
                    continue
                if held == Int32(-2):
                    pure = False
                    break
                if lead < Int32(0):
                    lead = held
                    continue
                if et_targets_differ(targets, Int(held), Int(lead), n_out):
                    pure = False
                    break
            if pure:
                metric = Float32.MIN_FINITE
    if tid == 0:
        out_splits[unsafe_offset=i] = Split(
            r_q[unsafe_offset=i], colid, metric, r_l[unsafe_offset=i]
        )


# ---- scikit-learn's `monotonic_cst` (lane w707; mono_device.mojo has the state, the kernels and the rule). The four
# launches below are made for a constrained fit only (`len(dataset.mono) == 1`, tested once per batch).


def _et_mono_filter(
    ctx: DeviceContext, mut ws: LevelWorkspace, mut mono: EtMonoDevice, n_cells: Int, k: Int, n_acc: Int32,
) raises:
    """The rejected candidates out of the reduction's input."""
    ctx.enqueue_function[et_mono_filter_kernel](
        ws.c_q.unsafe_ptr(), ws.c_c.unsafe_ptr(), ws.c_m.unsafe_ptr(), ws.c_l.unsafe_ptr(), ws.c_nu.unsafe_ptr(),
        ws.c_de.unsafe_ptr(), ws.c_v.unsafe_ptr(), ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(),
        ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(), mono.cst.unsafe_ptr(), mono.bounds.unsafe_ptr(),
        Int32(n_cells), Int32(k), n_acc, Int32(1) if mono.classifier else Int32(0), mono.inv_scale,
        grid_dim=ceildiv(n_cells, ET_MONO_TPB), block_dim=ET_MONO_TPB,
    )


def _et_mono_middles(
    ctx: DeviceContext, mut ws: LevelWorkspace, mut mono: EtMonoDevice, n_cells: Int, k: Int, n_acc: Int32,
) raises:
    """The winners' middle values, after the reduction."""
    ctx.enqueue_function[et_mono_middle_kernel](
        mono.mid.unsafe_ptr(), ws.r_c.unsafe_ptr(), ws.r_v.unsafe_ptr(), ws.c_c.unsafe_ptr(), ws.c_v.unsafe_ptr(),
        ws.d_accl.unsafe_ptr(), ws.d_acct.unsafe_ptr(), ws.d_nleft.unsafe_ptr(), ws.d_ntotal.unsafe_ptr(),
        Int32(n_cells), Int32(k), n_acc, Int32(1) if mono.classifier else Int32(0), mono.inv_scale,
        grid_dim=ceildiv(n_cells, ET_MONO_TPB), block_dim=ET_MONO_TPB,
    )


def search_batch_enqueue[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_nodes: Int,
    n_blocks: Int,
    k: Int,
    params: DecisionTreeParams,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    seed: UInt64,
    use_sampler: Bool,
    range_only: Bool,
    mut clock: PhaseClock,
) raises:
    """`search_batch`'s launch sequence on a batch that is ALREADY STAGED on
    the device (cpu4-forest): steps 2 to 8 of `doSplit` with no host list,
    no host staging and no readback. `n_nodes` items sit in `ws.d_items`
    (and `d_tree`, `d_tsalt`, `d_nb`, `d_nc`), `n_blocks` workload entries
    in `ws.d_wl`. The host-list wrapper stages with `stage_batch` and reads
    the splits back; the device level loop (`EtDeviceLoop`) stages with its
    own kernels, launches at proven bounds (dummy items own no block, map
    entries past the live total carry `nodeid == -1`) and reads nothing.
    Outputs stay on the device: `ws.d_splits` (packed), `ws.d_nonconst`,
    and the range cells (`d_min`, `d_max`, `d_missing`) for the survey.
    MISSING (lane w1101b, comptime; a fit whose X holds a NaN, chosen once
    per fit): the score and finalize launches take their kernels' MISSING
    forms. False: the launches every fit made.
    """
    comptime TPB = DEVICE_TPB
    if n_nodes == 0:
        return
    var n_cells = n_nodes * Int(k)

    # --- per-batch device buffers ------------------------------------
    ref d_min = ws.d_min
    ref d_max = ws.d_max
    ref d_missing = ws.d_missing
    ref d_merges = ws.d_merges
    ref d_minkey = ws.d_minkey
    ref d_maxkey = ws.d_maxkey
    ref d_nleft = ws.d_nleft
    ref d_ntotal = ws.d_ntotal
    ref d_accl = ws.d_accl
    ref d_acct = ws.d_acct
    ref d_nblocks = ws.d_nblocks
    ref d_status = ws.d_status
    ref d_thresh = ws.d_thresh
    ref d_gnum = ws.d_gnum
    ref d_gden = ws.d_gden
    ref c_q = ws.c_q
    ref c_c = ws.c_c
    ref c_m = ws.c_m
    ref c_l = ws.c_l
    ref c_nu = ws.c_nu
    ref c_de = ws.c_de
    ref c_v = ws.c_v
    ref r_q = ws.r_q
    ref r_c = ws.r_c
    ref r_m = ws.r_m
    ref r_l = ws.r_l
    ref r_nu = ws.r_nu
    ref r_de = ws.r_de
    ref r_v = ws.r_v
    ref r_mg = ws.r_mg
    ref r_nw = ws.r_nw
    ref r_mx = ws.r_mx
    ref d_nb = ws.d_nb
    ref d_nc = ws.d_nc
    ref d_colids = ws.d_colids
    ref d_samp_scratch = ws.d_samp_scratch
    ref d_samp_report = ws.d_samp_report
    ref d_items = ws.d_items
    ref d_wl = ws.d_wl

    # =================================================================
    # DEVIATION 470 -- TWO fused seeder launches replace this cycle's
    # SIX setup enqueues: half A carries the `d_samp_report` memset,
    # range init and the `d_nonconst` memset; half B the score init,
    # the `r_mx` memset and reduce init. TWO, NOT ONE: the one-kernel
    # form's 27 pointers + 7 scalars overran Metal's 31-entry binding
    # table (MAX's ABI binds scalars too) and died in the backend with
    # no source location -- do not re-fuse them. Hoisted HERE, after
    # `stage_batch` and before the sampler: all six are pure write-only
    # seeders over disjoint buffers, and nothing enqueued between each
    # one's old position and its first reader writes any of the seeded
    # buffers, so on the in-order queue the positions are equivalent to
    # every reader (the hoist is bit-inert). The capacity extents
    # (`cap_nodes`, `cap_report`) are exactly what the three memsets
    # covered -- seeding only the live batch leaves stale cells a later
    # larger batch reads (ensemble's 1916 lesson). A ZERO extent skips
    # a region: the rescue (`not use_sampler`) seeds no report, and the
    # survey (`range_only`) skips half B outright -- every B extent
    # would be zero, exactly its old behavior.
    # THE REFUSALS, restated from the scoping pass: NO seeder fuses into
    # its CONSUMER -- `node_nonconstant_flag_kernel` does cross-block
    # `Atomic.fetch_add`, and the range/score/reduce kernels accumulate
    # grid-wide into their seeded cells; Metal has no grid sync, so a
    # seed folded into any consumer could be read before every block
    # wrote it. The seeders fuse with each other and with nothing else.
    # Under the clock, the six seeders now bill to PHASE_STAGE instead
    # of their old phases; the timed program was always the serialized
    # one, and no seeded value moves.
    # =================================================================
    var setup_nodes = ws.cap_nodes
    var setup_report = Int32(ws.cap_report) if use_sampler else Int32(0)
    var setup_a_extent = n_cells
    if Int(setup_report) > setup_a_extent:
        setup_a_extent = Int(setup_report)
    if setup_nodes > setup_a_extent:
        setup_a_extent = setup_nodes
    ctx.enqueue_function[phase_setup_a_kernel](
        d_samp_report.unsafe_ptr(),
        setup_report,
        d_min.unsafe_ptr(),
        d_max.unsafe_ptr(),
        d_minkey.unsafe_ptr(),
        d_maxkey.unsafe_ptr(),
        d_missing.unsafe_ptr(),
        d_merges.unsafe_ptr(),
        Int32(n_cells),
        ws.d_nonconst.unsafe_ptr(),
        Int32(setup_nodes),
        grid_dim=ceildiv(setup_a_extent, PHASE_SETUP_TPB),
        block_dim=PHASE_SETUP_TPB,
    )
    if not range_only:
        var setup_acc = n_cells * Int(n_classes)
        var setup_b_extent = setup_acc
        if setup_nodes > setup_b_extent:
            setup_b_extent = setup_nodes
        ctx.enqueue_function[phase_setup_b_kernel](
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_nblocks.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            Int32(n_cells),
            Int32(setup_acc),
            r_mx.unsafe_ptr(),
            Int32(setup_nodes),
            r_q.unsafe_ptr(),
            r_c.unsafe_ptr(),
            r_m.unsafe_ptr(),
            r_l.unsafe_ptr(),
            r_nu.unsafe_ptr(),
            r_de.unsafe_ptr(),
            r_v.unsafe_ptr(),
            r_mg.unsafe_ptr(),
            r_nw.unsafe_ptr(),
            Int32(n_nodes),
            grid_dim=ceildiv(setup_b_extent, PHASE_SETUP_TPB),
            block_dim=PHASE_SETUP_TPB,
        )

    clock.tick(ctx, PHASE_SEED)
    # --- 3. the range pass -------------------------------------------
    # --- feature sampling, WHERE cuML DOES IT (deviation 201), unless the
    # caller already chose the columns. DEVIATION 205's rescue does: its
    # column comes from `rescue_pick_kernel` (THE DEVICE RESCUE).
    # cpu3-trees: the rescue's columns are always the DEVICE's (the host
    # survey walk and its host column table are gone): the survey's identity
    # columns are written by `ident_colids_kernel`, the rescue's by
    # `rescue_pick_kernel` (already queued by the caller).
    var dev_colids = not use_sampler
    if range_only and not dev_colids:
        raise Error("the survey (range_only) runs on the device columns only")
    if dev_colids:
        if range_only:
            if Int(k) != Int(n_cols):
                raise Error(
                    "the device survey searches every column; got k = "
                    + String(Int(k))
                )
            ctx.enqueue_function[ident_colids_kernel](
                d_colids.unsafe_ptr(),
                Int32(n_cells),
                n_cols,
                grid_dim=ceildiv(n_cells, 256),
                block_dim=256,
            )
    if use_sampler:
        # --- feature sampling, WHERE cuML DOES IT (deviation 201) --------
        # cpu4-forest: the device sampler only. The batch's items are
        # staged on the device (by `stage_batch` or the device level loop),
        # so no host list exists to sample from; every target runs every arm
        # there (lane w524: the algo-L arm too, its double W as binary64 words).
        _ = sample_features_device(
            ctx,
            d_colids.unsafe_ptr(),
            d_samp_scratch.unsafe_ptr(),
            d_samp_report.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_tree.unsafe_ptr(),
            n_nodes,
            seed,
            Int(n_cols),
            Int(k),
        )

    clock.tick(ctx, PHASE_SAMPLER)
    # DEVIATION 470: the range cells were seeded by fused half A above.
    var tiled_range = False
    comptime if ET_RANGE_TILED:
        tiled_range = dataset.has_rm
    _enqueue_raw_range(ctx,ws,dataset,d_row_ids,n_blocks,k,tiled_range)
    # DEVIATION 204: the merge produced order-preserving KEYS; this
    # turns them back into the `(min, max)` floats every later pass
    # reads, and applies the empty-cell sentinel.
    ctx.enqueue_function[node_feature_range_decode_kernel](
        d_min.unsafe_ptr(),
        d_max.unsafe_ptr(),
        d_minkey.unsafe_ptr(),
        d_maxkey.unsafe_ptr(),
        Int32(n_cells),
        grid_dim=ceildiv(n_cells, 64),
        block_dim=64,
    )

    # --- 3b. DID ANY SAMPLED COLUMN VARY? (DEVIATION 205) -------------
    # One Int32 per node, not the 3 * n_cells the range cells would cost.
    # DEVIATION 470: `d_nonconst` was zeroed (over full capacity) by
    # fused half A above.
    ctx.enqueue_function[node_nonconstant_flag_kernel](
        ws.d_nonconst.unsafe_ptr(),
        d_min.unsafe_ptr(),
        d_max.unsafe_ptr(),
        d_missing.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        Int32(n_cells),
        Int32(k),
        grid_dim=ceildiv(n_cells, 64),
        block_dim=64,
    )
    # DEVIATION 450: the range pass drains only when the caller wants the
    # survey NOW. On the full path `h_nonconst` is not READ until after
    # the reduce readback's sync below, so its copy rides the queue and
    # this pass loses its per-cycle stall -- cuML's `doSplit` shape, which
    # drains ONCE per batch. `clock.tick` still syncs when the clock is
    # ENABLED: the timed program was always the serialized one.
    clock.tick(ctx, PHASE_RANGE)

    if range_only:
        return

    # --- 4. the draw and score pass ----------------------------------
    # DEVIATION 470: the score cells and class accumulators were seeded
    # by fused half B above (the survey skips half B and never gets here).
    # Keep the fixed-width measurement arms, including a 32-wide baseline.
    # Normal fits retain all 32 supported classes through runtime dispatch.
    # TOMBSTONE: MOJOLEARN_ET_MAX_ACC_4, MOJOLEARN_ET_MAX_ACC_8, MOJOLEARN_ET_MAX_ACC_16 (unmeasured opt-in arms) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_MAX_ACC_4.patch; experiments/removed/MOJOLEARN_ET_MAX_ACC_8.patch; experiments/removed/MOJOLEARN_ET_MAX_ACC_16.patch
    # ET_MAX_ACC_32 kept: the reference arm of check_accumulator_dispatch.sh.
    comptime FIXED_ACC = is_defined["MOJOLEARN_ET_MAX_ACC_32"]()
    comptime if FIXED_ACC:
        _enqueue_classification_score[DEVICE_MAX_ACC, MISSING](
            ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed,
            params, n_cells, n_blocks,
        )
    else:
        if n_classes <= 4:
            _enqueue_classification_score[4, MISSING](
                ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed,
                params, n_cells, n_blocks,
            )
        elif n_classes <= 8:
            _enqueue_classification_score[8, MISSING](
                ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed,
                params, n_cells, n_blocks,
            )
        elif n_classes <= 16:
            _enqueue_classification_score[16, MISSING](
                ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed,
                params, n_cells, n_blocks,
            )
        else:
            _enqueue_classification_score[32, MISSING](
                ctx, ws, dataset, d_row_ids, n_rows, k, n_classes, seed,
                params, n_cells, n_blocks,
            )

    # --- 5. scored cells into candidates (DEVIATION 182) -------------
    clock.tick(ctx, PHASE_SCORE)
    if dataset.n_outputs > Int32(1):
        # lane trees-multi2: a multi-output classifier's candidates (the mean over outputs of each output's gain);
        # one compare per level cycle for every other fit, the launches below unchanged
        if dataset.weighted:
            ctx.enqueue_function[score_to_candidate_multi_kernel[True]](
                c_q.unsafe_ptr(), c_c.unsafe_ptr(), c_m.unsafe_ptr(), c_l.unsafe_ptr(), c_nu.unsafe_ptr(),
                c_de.unsafe_ptr(), c_v.unsafe_ptr(), d_status.unsafe_ptr(), d_thresh.unsafe_ptr(),
                d_nleft.unsafe_ptr(), d_ntotal.unsafe_ptr(), d_accl.unsafe_ptr(), d_acct.unsafe_ptr(),
                d_gnum.unsafe_ptr(), d_gden.unsafe_ptr(), d_colids.unsafe_ptr(), Int32(n_cells), n_classes,
                params.min_samples_leaf, params.split_criterion, dataset.n_outputs, dataset.stride,
                grid_dim=ceildiv(n_cells, 64), block_dim=64,
            )
        else:
            ctx.enqueue_function[score_to_candidate_multi_kernel[False]](
                c_q.unsafe_ptr(), c_c.unsafe_ptr(), c_m.unsafe_ptr(), c_l.unsafe_ptr(), c_nu.unsafe_ptr(),
                c_de.unsafe_ptr(), c_v.unsafe_ptr(), d_status.unsafe_ptr(), d_thresh.unsafe_ptr(),
                d_nleft.unsafe_ptr(), d_ntotal.unsafe_ptr(), d_accl.unsafe_ptr(), d_acct.unsafe_ptr(),
                d_gnum.unsafe_ptr(), d_gden.unsafe_ptr(), d_colids.unsafe_ptr(), Int32(n_cells), n_classes,
                params.min_samples_leaf, params.split_criterion, dataset.n_outputs, dataset.stride,
                grid_dim=ceildiv(n_cells, 64), block_dim=64,
            )
    elif dataset.weighted:
        ctx.enqueue_function[score_to_candidate_weighted_kernel](
            c_q.unsafe_ptr(),
            c_c.unsafe_ptr(),
            c_m.unsafe_ptr(),
            c_l.unsafe_ptr(),
            c_nu.unsafe_ptr(),
            c_de.unsafe_ptr(),
            c_v.unsafe_ptr(),
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_colids.unsafe_ptr(),
            Int32(n_cells),
            n_classes,
            params.min_samples_leaf,
            params.split_criterion,
            Int32(k),
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )
    else:
        ctx.enqueue_function[score_to_candidate_kernel](
            c_q.unsafe_ptr(),
            c_c.unsafe_ptr(),
            c_m.unsafe_ptr(),
            c_l.unsafe_ptr(),
            c_nu.unsafe_ptr(),
            c_de.unsafe_ptr(),
            c_v.unsafe_ptr(),
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_colids.unsafe_ptr(),
            Int32(n_cells),
            n_classes,
            params.min_samples_leaf,
            params.split_criterion,
            Int32(k),
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )


    # lane w707: the candidates `monotonic_cst` rejects (one length test per batch without it)
    var mono_acc = n_classes
    if len(dataset.mono) == 1:
        _et_mono_filter(ctx, ws, dataset.mono[0], n_cells, Int(k), mono_acc)

    # --- 6. evalBestSplit's reduction ---------------------------------
    # DEVIATION 470: the reduce cells and the `r_mx` mutexes (over full
    # capacity) were seeded by fused half B above.
    var bpn = ceildiv(Int(k), ET_REDUCE_TPB)
    if bpn < 1 or ET_SPLIT_REDUCE_ONE_BLOCK:
        bpn = 1
    ctx.enqueue_function[split_reduce_kernel[ET_REDUCE_TPB]](
        r_q.unsafe_ptr(),
        r_c.unsafe_ptr(),
        r_m.unsafe_ptr(),
        r_l.unsafe_ptr(),
        r_nu.unsafe_ptr(),
        r_de.unsafe_ptr(),
        r_v.unsafe_ptr(),
        r_mg.unsafe_ptr(),
        r_nw.unsafe_ptr(),
        r_mx.unsafe_ptr(),
        c_q.unsafe_ptr(),
        c_c.unsafe_ptr(),
        c_m.unsafe_ptr(),
        c_l.unsafe_ptr(),
        c_nu.unsafe_ptr(),
        c_de.unsafe_ptr(),
        c_v.unsafe_ptr(),
        d_nb.unsafe_ptr(),
        d_nc.unsafe_ptr(),
        ws.d_tsalt.unsafe_ptr(),
        Int32(bpn),
        grid_dim=(bpn, n_nodes, 1),
        block_dim=(ET_REDUCE_TPB, 1, 1),
    )
    if len(dataset.mono) == 1:
        _et_mono_middles(ctx, ws, dataset.mono[0], n_cells, Int(k), mono_acc)
    # DEVIATION 463: the exact-tie counter, only when the build asks for it.
    comptime if is_defined["MOJOLEARN_ET_TIE_STATS"]():
        ctx.enqueue_function[split_tie_count_kernel](
            ws.d_ties.unsafe_ptr(),
            r_c.unsafe_ptr(),
            r_nu.unsafe_ptr(),
            r_de.unsafe_ptr(),
            r_v.unsafe_ptr(),
            c_nu.unsafe_ptr(),
            c_de.unsafe_ptr(),
            c_v.unsafe_ptr(),
            d_nb.unsafe_ptr(),
            d_nc.unsafe_ptr(),
            Int32(n_nodes),
            grid_dim=ceildiv(n_nodes, 64),
            block_dim=64,
        )
        # cpu4-forest: the tally runs ON THE DEVICE (two integer counters),
        # so no per-node host walk reads the readback; one line per batch.
        var d_tally = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_memset(d_tally, Int32(0))
        ctx.enqueue_function[split_tie_tally_kernel](
            d_tally.unsafe_ptr(),
            r_c.unsafe_ptr(),
            ws.d_ties.unsafe_ptr(),
            Int32(n_nodes),
            grid_dim=ceildiv(n_nodes, 64),
            block_dim=64,
        )
        var h_tally = ctx.enqueue_create_host_buffer[DType.int32](2)
        ctx.enqueue_copy(dst_buf=h_tally, src_buf=d_tally)
        ctx.synchronize()
        print(
            "ET_TIE_STATS batch decided=",
            h_tally.unsafe_ptr()[unsafe_offset=0],
            " tied=",
            h_tally.unsafe_ptr()[unsafe_offset=1],
        )
        _ = d_tally^
        _ = h_tally^

    # --- 7. the splits come back to the host, as `:492-494` does ------
    # ONLY THE SPLITS CROSS, which is exactly what
    # `raft::update_host(h_splits, splits, work_items.size())` copies back
    # at `builder.cuh:492-494`. The gain travels WITH the candidate now
    # (DEVIATION 183, second form), so no per-level readback of the node
    # totals is needed and none happens.
    # cpu3-trees: the batch's `Split` records are packed ON THE DEVICE
    # (`pack_splits_kernel`: the invalid-candidate metric mask included)
    # and cross as one block, copied into the host scheduler's list whole.
    ctx.enqueue_function[pack_splits_kernel](
        ws.d_splits.unsafe_ptr().unsafe_bitcast[Split](),
        r_q.unsafe_ptr(),
        r_c.unsafe_ptr(),
        r_m.unsafe_ptr(),
        r_v.unsafe_ptr(),
        r_l.unsafe_ptr(),
        Int32(n_nodes),
        grid_dim=ceildiv(n_nodes, 64),
        block_dim=64,
    )


def search_batch[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    work_items: List[NodeWorkItem],
    k: Int,
    params: DecisionTreeParams,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    item_trees: List[Int32],
    seed: UInt64,
    use_sampler: Bool,
    host_colids: List[Int32],
    range_only: Bool,
    mut clock: PhaseClock,
) raises -> Tuple[
    List[Split], List[Int32], List[Float32], List[Float32], List[Int32]
]:
    """One batch through the split search: steps 2 to 8 of `doSplit`.

    DEVIATION 211: `item_trees` carries one tree id PER WORK ITEM, because
    the forest trainer merges every in-flight tree's frontier into one batch.
    Every draw was already keyed by `(seed, tree, node, col)`; the only thing
    that changed is where the tree component comes from.

    Extracted from the level loop so DEVIATION 205's rescue can run the SAME
    passes on a sub-batch instead of a second copy of the launch code. A copy
    drifts from its constant; this is the one copy.

    `use_sampler` selects deviation 201's device sampler (the normal path) or
    an upload of `host_colids` (the rescue, whose column the host chose).
    `range_only` returns after the range pass with the cells, which is the
    survey the rescue needs and nothing more.

    Returns `(splits, any_nonconstant_per_node, min, max, n_missing)`. The
    ranges are empty unless `range_only`.
    """
    comptime TPB = DEVICE_TPB
    var n_nodes = len(work_items)
    if n_nodes == 0:
        # DEVIATION 466: a best-first cycle can have NOTHING to search --
        # every node popped last cycle had two unexpandable children -- and
        # still have nodes left to pop. An empty batch is a well-formed
        # request for no work, not an error. The depth-wise loop breaks
        # before it can ever ask, so this arm belongs to best-first alone.
        return (
            List[Split](),
            List[Int32](),
            List[Float32](),
            List[Float32](),
            List[Int32](),
        )
    if len(host_colids) != 0:
        raise Error(
            "host_colids: caller-chosen columns were the host rescue walk,"
            " removed (cpu3-trees); pass an empty list"
        )
    # --- 2. the ragged-batch flattening ------------------------------
    # Search tiles may cover multiple rows per thread. Coverage remains
    # complete and disjoint through the kernels' existing grid-stride loops;
    # score accumulation is integer, range merging is integer min/max, and
    # the local range fold uses total-order keys. Partitioning retains its
    # own TPB tile and therefore must restage its workload plan when R > 1.
    var plan = build_workload_info(
        work_items, TPB * SEARCH_ROWS_PER_THREAD
    )
    stage_batch(ctx, ws, work_items, item_trees, plan, Int(k))
    clock.tick(ctx, PHASE_STAGE_BATCH)
    search_batch_enqueue[MISSING](
        ctx, ws, dataset, d_row_ids, n_nodes, plan.n_blocks_dimx, Int(k),
        params, n_classes, n_rows, n_cols, seed, use_sampler, range_only,
        clock,
    )
    ctx.enqueue_copy(dst_buf=ws.h_nonconst, src_buf=ws.d_nonconst)
    if range_only:
        return (
            List[Split](), List[Int32](), List[Float32](), List[Float32](),
            List[Int32](),
        )
    ctx.enqueue_copy(dst_buf=ws.h_splits, src_buf=ws.d_splits)
    ref o_c = ws.o_c
    ref o_nu = ws.o_nu
    ref o_de = ws.o_de
    ctx.enqueue_copy(dst_buf=o_c, src_buf=ws.r_c)
    ctx.enqueue_copy(dst_buf=o_nu, src_buf=ws.r_nu)
    ctx.enqueue_copy(dst_buf=o_de, src_buf=ws.r_de)
    ctx.synchronize()
    clock.tick(ctx, PHASE_REDUCE)

    # DEVIATION 450: the deferred `h_nonconst` read. Its copy was enqueued
    # in the range pass; the sync above is the batch's ONE drain, so the
    # values are complete here and nowhere earlier did the host need them.
    var any_nonconst = List[Int32](length=n_nodes, fill=Int32(0))
    unsafe_memcpy(
        dest=any_nonconst.unsafe_ptr(),
        src=ws.h_nonconst.unsafe_ptr(),
        count=n_nodes,
    )

    # --- 8. the batch's splits, as `:492-494` hands them to the host --
    # (packed by `pack_splits_kernel` above; one block copy, no host loop)
    var splits = List[Split](length=n_nodes, fill=Split())
    unsafe_memcpy(
        dest=splits.unsafe_ptr(),
        src=ws.h_splits.unsafe_ptr().unsafe_bitcast[Split](),
        count=n_nodes,
    )

    clock.tick(ctx, PHASE_HOST_SPLITS)
    return (
        splits^,
        any_nonconst^,
        List[Float32](),
        List[Float32](),
        List[Int32](),
    )


# =============================================================================
# cpu4-forest: THE LEVEL LOOP ON THE DEVICE, for the merged-frontier forest.
#
# The forest trainers below used to pop every batch on the host (one
# `NodeQueue` per in-flight tree), read the batch's splits back, build the
# DEVIATION 205 retry list, its sub-batch and the merge on the host, and push
# the children on the host -- a node list across the bus every level. The
# queue, the retry compaction, the rescue merge, the push and (best-first)
# the frontier are now device state (`kernels/et_loop_kernels.mojo` and the
# best-first kernels here); the host enqueues `ET_LOOP_K` batches, then
# drains ONE fixed-size header (`ETL_HDR_WORDS` scalar control words) and
# reads it, never a node list. The finished trees come back once per group,
# as the model (`EtDeviceLoop.download_trees`).
#
# SAME BITS: node ids, queue order per tree and every draw are the host
# queue's (see the kernel module's doc), so the trees equal what the host
# queue produced and the host column (`train_tree_exact*`) is unchanged. This
# was the default on every vendor in IDENTICAL and FAST from 2026-10-04 to
# 2026-11-13; it is now the best-first route only, and depth-wise growth runs
# the host queue (`_et_run_depthwise_host`; the plain depth-wise device loop
# lost A/B ab3 and the early-exit device loop lost A/B nvc1-0002, see the
# tombstones above `_et_search_host`). `NodeQueue` is also the host column's queue
# (`host_builder.mojo`, `train_tree_exact`) and the checks'.
# =============================================================================

# TOMBSTONE: MOJOLEARN_ET_DEVICE_LOOP_K1, MOJOLEARN_ET_DEVICE_LOOP_K2, MOJOLEARN_ET_DEVICE_LOOP_K8 (unmeasured opt-in arms) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_ET_DEVICE_LOOP_K1.patch; experiments/removed/MOJOLEARN_ET_DEVICE_LOOP_K2.patch; experiments/removed/MOJOLEARN_ET_DEVICE_LOOP_K8.patch
# TOMBSTONE: MOJOLEARN_TREES_T11_LEVELS (DROP, EXP:1582; T11 folded to False here) deleted 2026-11-15 by lane/expdel2-40-trees; code recoverable at 6641db4b18.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T11_LEVELS.expdel2-40-trees.patch
comptime ET_LOOP_K = 4
"""Batches (best-first: cycles) enqueued per header drain. A scheduling
parameter: it moves no bit."""

comptime ETL_SRC_BATCH = 0
comptime ETL_SRC_SUB = 1
comptime ETL_SRC_PART = 2

comptime ET_BF_FRONTIER_BYTES = 1 << 28
"""Best-first: the device frontier budget per group (`g * f_cap` records).
The group width is capped to fit it -- a scheduling cap, like `group_cap`."""


def et_root_expandable(params: DecisionTreeParams, slot_rows: Int32) -> Int32:
    """`NodeQueue.is_expandable(root, 0)` with `leaf_counter == 1`."""
    if Int32(0) >= params.max_depth:
        return Int32(0)
    if slot_rows < params.min_samples_split:
        return Int32(0)
    if params.max_leaves != -1 and Int32(1) >= params.max_leaves:
        return Int32(0)
    return Int32(1)


def et_bf_frontier_cap(
    params: DecisionTreeParams, slot_rows: Int32
) -> Int:
    """Records one tree's frontier can hold: every record is a current leaf,
    and the leaf count never passes `max_leaf_nodes` (nor the tree's rows,
    each leaf holding at least one). Plus slack."""
    var cap = Int(slot_rows)
    if Int(params.max_leaf_nodes) < cap:
        cap = Int(params.max_leaf_nodes)
    if cap < 1:
        cap = 1
    return cap + 2


def et_group_cap(
    ctx: DeviceContext,
    params: DecisionTreeParams,
    slot_rows: Int32,
    trees: Int,
    row_slot_cap: Int,
    bestfirst: Bool,
    traced: Bool,
) raises -> Int:
    """The most trees one group of a fit grows together, once a fit, for both
    trainers: as many as `row_slot_cap` row slots hold, fewer where the device
    has less memory free (lane w1383; core/device_room.mojo). A tree's rows
    are drawn by its id and its nodes searched by its id and their own numbers
    (`device_batched_check`'s groups), so no tree depends on the grouping.

    `traced` (lane w1390, lane w1383's doubt): the fit records an identity
    trace, whose stages are named by the group's number and hold a group's
    buffers (`g<group>.bootstrap.rowids`, `g<group>.c<cycle>.*`,
    `g<group>.leaves`). Two devices with different memory free would group
    the trees differently and so name and fill their stages differently,
    though every tree is the same. A traced fit therefore asks no device: its
    groups are the ones the fit's own numbers give, the same on every device,
    and the group's number is an index that no device's memory moves. One
    Bool, once a fit."""
    var cap = max(1, row_slot_cap // Int(slot_rows))
    # a tree's row ids and the partition's alternate ids
    var tree_bytes = 8 * Int(slot_rows)
    if bestfirst:
        # DEVIATION 469: a best-first cycle searches at most TWO nodes
        # per in-flight tree (the children of the one node it expands),
        # so `2 * g` is the search batch's width and the workspace is
        # sized to `max_batch_size`. Capping the group here is the only place
        # `max_batch_size` bounds anything in this mode, and it keeps
        # its contract: it is a SCHEDULING parameter, and lowering it
        # runs the same trees through narrower launches.
        cap = min(cap, max(1, Int(params.max_batch_size) // 2))
        # cpu4-forest: the device frontiers hold `et_bf_frontier_cap` records
        # per tree; the group is narrowed to fit `ET_BF_FRONTIER_BYTES`.
        var records = et_bf_frontier_cap(params, slot_rows) * (
            size_of[FrontierRecord]() + 4
        )
        cap = min(cap, max(1, ET_BF_FRONTIER_BYTES // records))
        tree_bytes += records
    if traced:
        return max(1, min(cap, trees))
    return max(1, device_room(ctx, min(cap, trees), tree_bytes))


def et_bf_admit_kernel(
    hdr: MutPointer[Int32, MutAnyOrigin],
    b_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    b_slot: MutPointer[Int32, MutAnyOrigin],
    b_gpos: MutPointer[Int32, MutAnyOrigin],
    b_splits: MutPointer[Split, MutAnyOrigin],
    slot_stat: MutPointer[Int32, MutAnyOrigin],
    slot_tree: MutPointer[Int32, MutAnyOrigin],
    f_rec: MutPointer[FrontierRecord, MutAnyOrigin],
    f_gpos: MutPointer[Int32, MutAnyOrigin],
    n_items: Int32,
    f_cap: Int32,
    slot_rows: Int32,
    min_impurity_decrease: Float32,
    min_samples_leaf: Int32,
    b_units: MutPointer[Int64, MutAnyOrigin],
    slot_units: MutPointer[Int64, MutAnyOrigin],
    weighted: Int32,
):
    """`NodeQueue.bestfirst_admit` for every searched node, one thread each:
    a valid split joins its tree's frontier with `frontier_key`'s
    improvement. A record's POSITION in the frontier array is an atomic
    ticket, and is unobservable: the pop takes the maximum under
    `bestfirst_before`, a total order, which is what the host heap pops.
    Thread 0 also clears this cycle's pop count.

    `weighted` (a weighted fit): the key's size is the node's weight units
    (`b_units`, `et_bf_node_units_kernel`'s sums for this batch), the total
    the slot's root's (`slot_units`, written when the root is admitted: the
    first admission of its slot, in an earlier launch than any child's).
    Unweighted: rows and `slot_rows`, and the two arrays are not read."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j == 0:
        hdr[unsafe_offset=ETL_H_POPS] = Int32(0)
    if j >= Int(n_items):
        return
    var item = b_items[unsafe_offset=j]
    var count = item.instances.count
    if count <= Int32(0):
        return
    var sp = b_splits[unsafe_offset=j]
    var s = Int(b_slot[unsafe_offset=j])
    if split_not_valid(sp, min_impurity_decrease, min_samples_leaf, count):
        _ = Atomic.fetch_add(hdr.unsafe_offset(ETL_H_ROWS), -count)
        return
    var pos = Int(
        Atomic.fetch_add(
            slot_stat.unsafe_offset(s * ETL_STAT_INTS + ETL_ST_FRONT), Int32(1)
        )
    )
    if pos >= Int(f_cap):
        hdr[unsafe_offset=ETL_H_OVERFLOW] = Int32(4)
        return
    var at = s * Int(f_cap) + pos
    var size = Int64(Int(count))
    var total = Int64(Int(slot_rows))
    if weighted != Int32(0):
        size = b_units[unsafe_offset=j]
        if item.idx == Int32(0):
            slot_units[unsafe_offset=s] = size
        total = slot_units[unsafe_offset=s]
    f_rec[unsafe_offset=at] = FrontierRecord(
        item,
        sp,
        frontier_key(sp.best_metric_val, size, total),
        slot_tree[unsafe_offset=s],
    )
    f_gpos[unsafe_offset=at] = b_gpos[unsafe_offset=j]


def et_bf_node_units_kernel[
    TPB: Int
](
    b_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    row_ids: MutPointer[Int32, MutAnyOrigin],
    row_w: MutPointer[Int32, MutAnyOrigin],
    b_units: MutPointer[Int64, MutAnyOrigin],
    n_items: Int32,
    slot_rows: Int32,
    n_rows: Int32,
):
    """`slot_rows`: 0, or a weight plane of `n_rows` words a tree (`tree_weight_plane`).

    Best-first on a WEIGHTED fit: each searched node's weight, block `j` =
    batch item `j`, the sum of its rows' `d_weights` units (ensemble/
    best_first.mojo, THE SIZE), into `b_units[j]` for `et_bf_admit_kernel`.
    The threads stride the node's rows and fold in a shared tree; integer
    sums, so the result is exact in any order. A dummy item (count 0) sums
    to 0. Launched only on a weighted best-first fit (`enqueue_bf_admit`)."""
    comptime assert TPB * 8 <= ETL_SHARED_FITS, "best-first node units page"
    var sh = stack_allocation[
        TPB, Scalar[DType.int64], address_space=AddressSpace.SHARED
    ]()
    var j = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    if j >= Int(n_items):
        return
    var item = b_items[unsafe_offset=j]
    var begin = Int(item.instances.begin)
    var count = Int(item.instances.count)
    var plane = row_w
    if slot_rows != Int32(0) and count > 0:
        plane = tree_weight_plane(row_w, begin, slot_rows, n_rows)
    var acc = Int64(0)
    var i = tid
    while i < count:
        acc += Int64(Int(plane[unsafe_offset = Int(row_ids[unsafe_offset = begin + i])]))
        i += TPB
    sh[unsafe_offset=tid] = acc
    barrier()
    var stride = TPB // 2
    while stride > 0:
        if tid < stride:
            sh[unsafe_offset=tid] = sh[unsafe_offset=tid] + sh[unsafe_offset = tid + stride]
        barrier()
        stride //= 2
    if tid == 0:
        b_units[unsafe_offset=j] = sh[unsafe_offset=0]


def et_bf_pop_kernel[
    TPB: Int
](
    hdr: MutPointer[Int32, MutAnyOrigin],
    slot_stat: MutPointer[Int32, MutAnyOrigin],
    f_rec: MutPointer[FrontierRecord, MutAnyOrigin],
    f_gpos: MutPointer[Int32, MutAnyOrigin],
    pt_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    pt_slot: MutPointer[Int32, MutAnyOrigin],
    pt_gpos: MutPointer[Int32, MutAnyOrigin],
    pt_splits: MutPointer[Split, MutAnyOrigin],
    f_cap: Int32,
    max_leaf_nodes: Int32,
):
    """`NodeQueue.bestfirst_pop` for every tree, block `s` = tree slot `s`:
    if the tree can pop (`bestfirst_can_pop`), the frontier's first record
    under `bestfirst_before` (a block argmax over the records; the order is
    total, so the winner is the heap's), which leaves the frontier (the last
    record takes its place) and becomes partition slot `s`. A tree that
    cannot pop leaves a dummy there (count 0, invalid split)."""
    comptime assert TPB * 4 <= ETL_SHARED_FITS, "best-first pop page"
    var sh_best = stack_allocation[
        TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED
    ]()
    var s = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var base = s * Int(f_cap)
    var fsz = Int(slot_stat[unsafe_offset = s * ETL_STAT_INTS + ETL_ST_FRONT])
    var leaves = slot_stat[unsafe_offset = s * ETL_STAT_INTS + ETL_ST_LEAVES]
    var budget = leaves < max_leaf_nodes
    if fsz > Int(f_cap):
        fsz = Int(f_cap)
    if fsz <= 0 or not budget:
        if tid == 0:
            pt_items[unsafe_offset=s] = etl_dummy_item()
            pt_slot[unsafe_offset=s] = Int32(s)
            pt_gpos[unsafe_offset=s] = Int32(-1)
            pt_splits[unsafe_offset=s] = Split()
        return
    var best = -1
    var i = tid
    while i < fsz:
        if best < 0 or bestfirst_before(
            f_rec[unsafe_offset = base + i],
            f_rec[unsafe_offset = base + best],
        ):
            best = i
        i += TPB
    sh_best[unsafe_offset=tid] = Int32(best)
    barrier()
    var stride = TPB // 2
    while stride > 0:
        if tid < stride:
            var o = Int(sh_best[unsafe_offset = tid + stride])
            var m = Int(sh_best[unsafe_offset=tid])
            if o >= 0 and (
                m < 0
                or bestfirst_before(
                    f_rec[unsafe_offset = base + o],
                    f_rec[unsafe_offset = base + m],
                )
            ):
                sh_best[unsafe_offset=tid] = Int32(o)
        barrier()
        stride //= 2
    if tid == 0:
        var b = Int(sh_best[unsafe_offset=0])
        var rec = f_rec[unsafe_offset = base + b]
        pt_items[unsafe_offset=s] = rec.item
        pt_slot[unsafe_offset=s] = Int32(s)
        pt_gpos[unsafe_offset=s] = f_gpos[unsafe_offset = base + b]
        pt_splits[unsafe_offset=s] = rec.split
        var last = fsz - 1
        f_rec[unsafe_offset = base + b] = f_rec[unsafe_offset = base + last]
        f_gpos[unsafe_offset = base + b] = f_gpos[unsafe_offset = base + last]
        slot_stat[unsafe_offset = s * ETL_STAT_INTS + ETL_ST_FRONT] = Int32(last)
        _ = Atomic.fetch_add(hdr.unsafe_offset(ETL_H_POPS), Int32(1))
        _ = Atomic.fetch_add(
            hdr.unsafe_offset(ETL_H_ROWS), -rec.item.instances.count
        )


@always_inline
def _et_bf_expand_body[MONO: Bool](
    hdr: MutPointer[Int32, MutAnyOrigin],
    slot_stat: MutPointer[Int32, MutAnyOrigin],
    pt_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    pt_gpos: MutPointer[Int32, MutAnyOrigin],
    pt_splits: MutPointer[Split, MutAnyOrigin],
    g_nodes: MutPointer[SparseTreeNode[DType.float32], MutAnyOrigin],
    g_meta: MutPointer[Int32, MutAnyOrigin],
    b_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    b_slot: MutPointer[Int32, MutAnyOrigin],
    b_gpos: MutPointer[Int32, MutAnyOrigin],
    g_in: Int32,
    node_cap: Int32,
    max_depth: Int32,
    min_samples_split: Int32,
    max_leaves: Int32,
    max_leaf_nodes: Int32,
    arena_bounds: MutPointer[Float32, MutAnyOrigin],
    mono_cst: MutPointer[Int32, MutAnyOrigin],
):
    """MONO (lane w707, a constrained fit's instantiation): also the two
    children's bounds beside their records (`et_mono_expand`); the last two
    pointers are read by it only.

    `NodeQueue.bestfirst_expand`, one thread per tree slot `s`: the popped
    node becomes a split node, its two children are appended as leaves with
    local ids `n_nodes, n_nodes + 1` (adjacent, left first), the leaf and
    depth counters move, and the expandable children of a tree with budget
    left become search slots `2 s`, `2 s + 1` of the next cycle (dummies
    otherwise). One writer per tree, so the per-tree counters need no
    atomics; arena records are atomic tickets (the scatter orders them)."""
    var s = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if s >= Int(g_in):
        return
    b_slot[unsafe_offset = 2 * s] = Int32(s)
    b_slot[unsafe_offset = 2 * s + 1] = Int32(s)
    b_items[unsafe_offset = 2 * s] = etl_dummy_item()
    b_items[unsafe_offset = 2 * s + 1] = etl_dummy_item()
    b_gpos[unsafe_offset = 2 * s] = Int32(-1)
    b_gpos[unsafe_offset = 2 * s + 1] = Int32(-1)
    var gpos = Int(pt_gpos[unsafe_offset=s])
    if gpos < 0:
        return
    var item = pt_items[unsafe_offset=s]
    var sp = pt_splits[unsafe_offset=s]
    var st = s * ETL_STAT_INTS
    var bn = slot_stat[unsafe_offset = st + ETL_ST_NODES]
    var leaves = slot_stat[unsafe_offset = st + ETL_ST_LEAVES] + Int32(1)
    var gl = Int(Atomic.fetch_add(hdr.unsafe_offset(ETL_H_NODES), Int32(2)))
    if gl + 2 > Int(node_cap):
        hdr[unsafe_offset=ETL_H_OVERFLOW] = Int32(1)
        return
    slot_stat[unsafe_offset = st + ETL_ST_NODES] = bn + Int32(2)
    slot_stat[unsafe_offset = st + ETL_ST_LEAVES] = leaves
    var d1 = item.depth + Int32(1)
    if d1 > slot_stat[unsafe_offset = st + ETL_ST_DEPTH]:
        slot_stat[unsafe_offset = st + ETL_ST_DEPTH] = d1
    var begin = item.instances.begin
    var count = item.instances.count
    var nl = sp.n_left
    var nr = count - nl
    g_nodes[unsafe_offset=gpos] = SparseTreeNode[
        DType.float32
    ].CreateSplitNode(
        sp.colid, sp.quesval, sp.best_metric_val, Int64(Int(bn)), count
    )
    g_nodes[unsafe_offset=gl] = SparseTreeNode[DType.float32].CreateLeafNode(
        nl
    )
    g_meta[unsafe_offset = gl * ETL_META_INTS + 0] = Int32(s)
    g_meta[unsafe_offset = gl * ETL_META_INTS + 1] = bn
    g_meta[unsafe_offset = gl * ETL_META_INTS + 2] = begin
    g_meta[unsafe_offset = gl * ETL_META_INTS + 3] = nl
    g_nodes[unsafe_offset = gl + 1] = SparseTreeNode[
        DType.float32
    ].CreateLeafNode(nr)
    g_meta[unsafe_offset = (gl + 1) * ETL_META_INTS + 0] = Int32(s)
    g_meta[unsafe_offset = (gl + 1) * ETL_META_INTS + 1] = bn + Int32(1)
    g_meta[unsafe_offset = (gl + 1) * ETL_META_INTS + 2] = begin + nl
    g_meta[unsafe_offset = (gl + 1) * ETL_META_INTS + 3] = nr
    comptime if MONO:
        et_mono_expand(arena_bounds, mono_cst, gpos, gl, sp)
    if leaves >= max_leaf_nodes:
        return
    var cuml_ok = max_leaves == Int32(-1) or leaves < max_leaves
    if d1 < max_depth and nl >= min_samples_split and cuml_ok:
        b_items[unsafe_offset = 2 * s] = NodeWorkItem(
            bn, d1, InstanceRange(begin, nl)
        )
        b_gpos[unsafe_offset = 2 * s] = Int32(gl)
        _ = Atomic.fetch_add(hdr.unsafe_offset(ETL_H_ROWS), nl)
    if d1 < max_depth and nr >= min_samples_split and cuml_ok:
        b_items[unsafe_offset = 2 * s + 1] = NodeWorkItem(
            bn + Int32(1), d1, InstanceRange(begin + nl, nr)
        )
        b_gpos[unsafe_offset = 2 * s + 1] = Int32(gl + 1)
        _ = Atomic.fetch_add(hdr.unsafe_offset(ETL_H_ROWS), nr)


def et_bf_expand_kernel(
    hdr: MutPointer[Int32, MutAnyOrigin],
    slot_stat: MutPointer[Int32, MutAnyOrigin],
    pt_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    pt_gpos: MutPointer[Int32, MutAnyOrigin],
    pt_splits: MutPointer[Split, MutAnyOrigin],
    g_nodes: MutPointer[SparseTreeNode[DType.float32], MutAnyOrigin],
    g_meta: MutPointer[Int32, MutAnyOrigin],
    b_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    b_slot: MutPointer[Int32, MutAnyOrigin],
    b_gpos: MutPointer[Int32, MutAnyOrigin],
    g_in: Int32,
    node_cap: Int32,
    max_depth: Int32,
    min_samples_split: Int32,
    max_leaves: Int32,
    max_leaf_nodes: Int32,
):
    """The expand launch of an unconstrained fit (`_et_bf_expand_body`)."""
    _et_bf_expand_body[False](
        hdr, slot_stat, pt_items, pt_gpos, pt_splits, g_nodes, g_meta,
        b_items, b_slot, b_gpos, g_in, node_cap, max_depth,
        min_samples_split, max_leaves, max_leaf_nodes,
        # unread without MONO
        hdr.unsafe_bitcast[Float32](), hdr,
    )


def et_bf_expand_mono_kernel(
    hdr: MutPointer[Int32, MutAnyOrigin],
    slot_stat: MutPointer[Int32, MutAnyOrigin],
    pt_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    pt_gpos: MutPointer[Int32, MutAnyOrigin],
    pt_splits: MutPointer[Split, MutAnyOrigin],
    g_nodes: MutPointer[SparseTreeNode[DType.float32], MutAnyOrigin],
    g_meta: MutPointer[Int32, MutAnyOrigin],
    b_items: MutPointer[NodeWorkItem, MutAnyOrigin],
    b_slot: MutPointer[Int32, MutAnyOrigin],
    b_gpos: MutPointer[Int32, MutAnyOrigin],
    g_in: Int32,
    node_cap: Int32,
    max_depth: Int32,
    min_samples_split: Int32,
    max_leaves: Int32,
    max_leaf_nodes: Int32,
    arena_bounds: MutPointer[Float32, MutAnyOrigin],
    mono_cst: MutPointer[Int32, MutAnyOrigin],
):
    """The expand launch of a fit with `monotonic_cst` (lane w707). The
    largest bound word written is `ET_MONO_WORDS` (gl + 2) - 1, inside
    `ET_MONO_WORDS` node_cap by the capacity test."""
    _et_bf_expand_body[True](
        hdr, slot_stat, pt_items, pt_gpos, pt_splits, g_nodes, g_meta,
        b_items, b_slot, b_gpos, g_in, node_cap, max_depth,
        min_samples_split, max_leaves, max_leaf_nodes,
        arena_bounds, mono_cst,
    )


struct EtDeviceLoop(Movable):
    """One group's device level loop (best-first growth): the header, the
    node arena, the per-tree counters, the batch / rescue / partition arrays
    and the frontiers. See the block comment above."""
    # TOMBSTONE: the device FIFO (`queue`, `queue_cap`, its allocation, the
    # init kernel's seed and `ensure`'s re-pack), which only the deleted
    # depth-wise device loop popped (MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT),
    # deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at 9be94fd314.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/ET_DEVICE_LOOP_FIFO.ab-outcome-3.patch

    var g: Int
    var max_batch: Int
    var n_chunks_cap: Int
    var node_cap: Int
    var f_cap: Int
    var hdr: DeviceBuffer[DType.int32]
    var h_hdr: HostBuffer[DType.int32]
    var g_nodes: DeviceBuffer[DType.uint8]
    var g_meta: DeviceBuffer[DType.int32]
    var slot_stat: DeviceBuffer[DType.int32]
    var slot_base: DeviceBuffer[DType.int32]
    var slot_tree: DeviceBuffer[DType.int32]
    var b_items: DeviceBuffer[DType.uint8]
    var b_slot: DeviceBuffer[DType.int32]
    var b_gpos: DeviceBuffer[DType.int32]
    var b_splits: DeviceBuffer[DType.uint8]
    var s_items: DeviceBuffer[DType.uint8]
    var s_slot: DeviceBuffer[DType.int32]
    var s_idx: DeviceBuffer[DType.int32]
    var d_pick: DeviceBuffer[DType.int32]
    var x_off: DeviceBuffer[DType.int32]
    var x_nb: DeviceBuffer[DType.int32]
    var x_large: DeviceBuffer[DType.int32]
    var p_rank: DeviceBuffer[DType.int32]
    var p_valid: DeviceBuffer[DType.int32]
    var p_left: DeviceBuffer[DType.int32]
    var p_kids: DeviceBuffer[DType.int32]
    var p_aoff: DeviceBuffer[DType.int32]
    var p_eoff: DeviceBuffer[DType.int32]
    var x_chunk: DeviceBuffer[DType.int32]
    var cnt: DeviceBuffer[DType.int32]
    var f_rec: DeviceBuffer[DType.uint8]
    var f_gpos: DeviceBuffer[DType.int32]
    var pt_items: DeviceBuffer[DType.uint8]
    var pt_slot: DeviceBuffer[DType.int32]
    var pt_gpos: DeviceBuffer[DType.int32]
    var pt_splits: DeviceBuffer[DType.uint8]
    var tree_base: DeviceBuffer[DType.int32]
    #: best-first on a weighted fit (ensemble/best_first.mojo, THE SIZE): the
    #: batch's node weight units (`et_bf_node_units_kernel`) and each slot's
    #: root units (`et_bf_admit_kernel`); one word each until a weighted
    #: best-first fit sizes them (`ensure_bf_units`)
    var b_units: DeviceBuffer[DType.int64]
    var slot_units: DeviceBuffer[DType.int64]
    var bf_units_sized: Bool
    #: lane t2-trees-on-executor: the arena buffers (and the copy
    #: views onto them) a growth in `ensure` replaced, kept alive until the
    #: next header drain settles the copies that read them (`drain` clears
    #: them), so a growth enqueues its copies and drains nothing itself
    var retired_u8: List[DeviceBuffer[DType.uint8]]
    var retired_i32: List[DeviceBuffer[DType.int32]]
    #: lane w707: a constrained fit's node bounds beside the arena
    #: (`ET_MONO_WORDS` a record, `start_mono`; mono_device.mojo), grown with
    #: it; one word otherwise
    var mono: Bool
    var bounds: DeviceBuffer[DType.float32]
    var retired_f32: List[DeviceBuffer[DType.float32]]

    def __init__(
        out self, ctx: DeviceContext, g: Int, max_batch: Int, f_cap: Int
    ) raises:
        """Every buffer the loop needs, sized once per group. `f_cap` is the
        per-tree frontier capacity (0 for the depth-wise group's one-slot
        stub). The arena starts at `g + 2 * ET_LOOP_K * max_batch` and grows
        at drains (`ensure`)."""
        var nb = max_batch if max_batch > 2 * g else 2 * g
        if nb < 1:
            nb = 1
        var chunks = (nb + ETL_TPB - 1) // ETL_TPB
        var fcap = f_cap if f_cap > 0 else 1
        var cap0 = g + 2 * ET_LOOP_K * nb
        self.g = g
        self.max_batch = nb
        self.n_chunks_cap = chunks
        self.node_cap = cap0
        self.f_cap = f_cap
        self.hdr = ctx.enqueue_create_buffer[DType.int32](ETL_HDR_WORDS)
        self.h_hdr = ctx.enqueue_create_host_buffer[DType.int32](ETL_HDR_WORDS)
        self.g_nodes = ctx.enqueue_create_buffer[DType.uint8](
            cap0 * size_of[SparseTreeNode[DType.float32]]()
        )
        self.g_meta = ctx.enqueue_create_buffer[DType.int32](
            cap0 * ETL_META_INTS
        )
        self.slot_stat = ctx.enqueue_create_buffer[DType.int32](
            g * ETL_STAT_INTS
        )
        self.slot_base = ctx.enqueue_create_buffer[DType.int32](2 * g)
        self.slot_tree = ctx.enqueue_create_buffer[DType.int32](g)
        self.b_items = ctx.enqueue_create_buffer[DType.uint8](
            nb * size_of[NodeWorkItem]()
        )
        self.b_slot = ctx.enqueue_create_buffer[DType.int32](nb)
        self.b_gpos = ctx.enqueue_create_buffer[DType.int32](nb)
        self.b_splits = ctx.enqueue_create_buffer[DType.uint8](
            nb * size_of[Split]()
        )
        self.s_items = ctx.enqueue_create_buffer[DType.uint8](
            nb * size_of[NodeWorkItem]()
        )
        self.s_slot = ctx.enqueue_create_buffer[DType.int32](nb)
        self.s_idx = ctx.enqueue_create_buffer[DType.int32](nb)
        self.d_pick = ctx.enqueue_create_buffer[DType.int32](nb)
        self.x_off = ctx.enqueue_create_buffer[DType.int32](nb)
        self.x_nb = ctx.enqueue_create_buffer[DType.int32](nb)
        self.x_large = ctx.enqueue_create_buffer[DType.int32](nb)
        self.p_rank = ctx.enqueue_create_buffer[DType.int32](nb)
        self.p_valid = ctx.enqueue_create_buffer[DType.int32](nb)
        self.p_left = ctx.enqueue_create_buffer[DType.int32](nb)
        self.p_kids = ctx.enqueue_create_buffer[DType.int32](nb)
        self.p_aoff = ctx.enqueue_create_buffer[DType.int32](nb)
        self.p_eoff = ctx.enqueue_create_buffer[DType.int32](nb)
        self.x_chunk = ctx.enqueue_create_buffer[DType.int32](3 * chunks)
        self.cnt = ctx.enqueue_create_buffer[DType.int32](chunks * g)
        self.f_rec = ctx.enqueue_create_buffer[DType.uint8](
            g * fcap * size_of[FrontierRecord]()
        )
        self.f_gpos = ctx.enqueue_create_buffer[DType.int32](g * fcap)
        self.pt_items = ctx.enqueue_create_buffer[DType.uint8](
            g * size_of[NodeWorkItem]()
        )
        self.pt_slot = ctx.enqueue_create_buffer[DType.int32](g)
        self.pt_gpos = ctx.enqueue_create_buffer[DType.int32](g)
        self.pt_splits = ctx.enqueue_create_buffer[DType.uint8](
            g * size_of[Split]()
        )
        self.tree_base = ctx.enqueue_create_buffer[DType.int32](g + 1)
        self.b_units = ctx.enqueue_create_buffer[DType.int64](1)
        self.slot_units = ctx.enqueue_create_buffer[DType.int64](1)
        self.bf_units_sized = False
        self.retired_u8 = List[DeviceBuffer[DType.uint8]]()
        self.retired_i32 = List[DeviceBuffer[DType.int32]]()
        self.mono = False
        self.bounds = ctx.enqueue_create_buffer[DType.float32](1)
        self.retired_f32 = List[DeviceBuffer[DType.float32]]()

    def start_mono(mut self, ctx: DeviceContext) raises:
        """A constrained fit's bounds beside the arena, the roots unbounded
        (lane w707): `ET_MONO_WORDS` words a record."""
        self.mono = True
        self.bounds = ctx.enqueue_create_buffer[DType.float32](
            self.node_cap * ET_MONO_WORDS
        )
        ctx.enqueue_function[et_mono_roots_kernel](
            self.bounds.unsafe_ptr(),
            Int32(self.g),
            grid_dim=ceildiv(self.g, ET_MONO_TPB),
            block_dim=ET_MONO_TPB,
        )

    def enqueue_mono_stage(
        mut self, ctx: DeviceContext, mut mono: EtMonoDevice, n: Int, sub: Bool
    ) raises:
        """The staged batch's bounds from the arena (`sub`: the rescue's
        sub-batch)."""
        ctx.enqueue_function[et_mono_stage_kernel](
            self.hdr.unsafe_ptr(),
            self.b_gpos.unsafe_ptr(),
            self.s_idx.unsafe_ptr(),
            self.bounds.unsafe_ptr(),
            mono.bounds.unsafe_ptr(),
            Int32(n),
            Int32(1) if sub else Int32(0),
            grid_dim=ceildiv(n, ET_MONO_TPB),
            block_dim=ET_MONO_TPB,
        )

    def enqueue_mono_save(
        mut self, ctx: DeviceContext, mut mono: EtMonoDevice, n: Int, sub: Bool
    ) raises:
        """The searched batch's middles beside the arena (`sub`: the rescued
        nodes')."""
        ctx.enqueue_function[et_mono_save_kernel](
            self.hdr.unsafe_ptr(),
            self.b_gpos.unsafe_ptr(),
            self.s_idx.unsafe_ptr(),
            self.d_pick.unsafe_ptr(),
            mono.mid.unsafe_ptr(),
            self.bounds.unsafe_ptr(),
            Int32(n),
            Int32(1) if sub else Int32(0),
            grid_dim=ceildiv(n, ET_MONO_TPB),
            block_dim=ET_MONO_TPB,
        )

    def mono_node_bounds(
        mut self, ctx: DeviceContext, total_nodes: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """The finished trees' node bounds in `enqueue_scatter`'s order (call
        after it: `tree_base` is its), two words a node."""
        var d = ctx.enqueue_create_buffer[DType.float32](max(2 * total_nodes, 1))
        if total_nodes > 0:
            ctx.enqueue_function[et_mono_scatter_kernel](
                self.g_meta.unsafe_ptr(),
                self.tree_base.unsafe_ptr(),
                self.bounds.unsafe_ptr(),
                d.unsafe_ptr(),
                Int32(total_nodes),
                grid_dim=ceildiv(total_nodes, ET_MONO_TPB),
                block_dim=ET_MONO_TPB,
            )
        return d^

    def word(self, w: Int) -> Int:
        """Header word `w` as of the last drain."""
        return Int(self.h_hdr.unsafe_ptr()[unsafe_offset=w])

    def drain(mut self, ctx: DeviceContext) raises:
        """The loop's one readback: the header, then a synchronize."""
        ctx.enqueue_copy(dst_buf=self.h_hdr, src_buf=self.hdr)
        ctx.synchronize()
        # past the drain: the buffers an `ensure` growth replaced
        self.retired_u8.clear()
        self.retired_i32.clear()
        self.retired_f32.clear()
        var ov = self.word(ETL_H_OVERFLOW)
        if ov != 0:
            raise Error(
                "ET device level loop: header overflow code "
                + String(ov)
                + " (1 arena capacity, 2 block-map bound, 3 pop bound,"
                " 4 best-first frontier capacity) -- a host bound bug"
            )
        var pm = self.word(ETL_H_PART_MISMATCH)
        if pm != 0:
            raise Error(
                "ET device level loop: "
                + String(pm)
                + " partitioned nodes sent a different number of rows left"
                " than their split's n_left (the search and the partition"
                " disagree on the direction test) -- a builder bug"
            )

    def init_roots(
        mut self,
        ctx: DeviceContext,
        tree_ids: List[Int32],
        first: Int,
        slot_rows: Int32,
        root_expandable: Int32,
    ) raises:
        """`NodeQueue.__init__` for the group (best-first): tree ids, roots,
        header."""
        var h_tree = ctx.enqueue_create_host_buffer[DType.int32](self.g)
        ctx.synchronize()
        unsafe_memcpy(
            dest=h_tree.unsafe_ptr(),
            src=tree_ids.unsafe_ptr().unsafe_offset(first),
            count=self.g,
        )
        ctx.enqueue_copy(dst_buf=self.slot_tree, src_ptr=h_tree.unsafe_ptr())
        ctx.enqueue_function[etl_init_kernel](
            self.hdr.unsafe_ptr(),
            self.g_nodes.unsafe_ptr().unsafe_bitcast[
                SparseTreeNode[DType.float32]
            ](),
            self.g_meta.unsafe_ptr(),
            self.slot_stat.unsafe_ptr(),
            self.b_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.b_slot.unsafe_ptr(),
            self.b_gpos.unsafe_ptr(),
            Int32(self.g),
            slot_rows,
            root_expandable,
            grid_dim=ceildiv(self.g, ETL_TPB),
            block_dim=ETL_TPB,
        )
        self.drain(ctx)
        _ = h_tree^

    def ensure(mut self, ctx: DeviceContext, extra: Int) raises:
        """Call right after a drain. Grows the node arena so `extra` more
        records fit. Enqueue only (lane t2-trees-on-executor):
        the copies run in stream order before the next batch's pop, and the
        replaced buffers stay alive in `retired_*` until the next header
        drain; the three synchronizes a growth used to pay are deleted.
        The growth itself stays a host decision: Mojo has no device-side
        allocation, and a worst-case arena (2 x rows nodes per tree for the
        whole group) would cost gigabytes at the group cap."""
        comptime NB = size_of[SparseTreeNode[DType.float32]]()
        var used = self.word(ETL_H_NODES)
        if used + extra > self.node_cap:
            var cap = 2 * self.node_cap
            if cap < used + extra:
                cap = used + extra
            var nn = ctx.enqueue_create_buffer[DType.uint8](cap * NB)
            var nm = ctx.enqueue_create_buffer[DType.int32](cap * ETL_META_INTS)
            if used > 0:
                var dn = nn.create_sub_buffer[DType.uint8](0, used * NB)
                var sn = self.g_nodes.create_sub_buffer[DType.uint8](
                    0, used * NB
                )
                ctx.enqueue_copy(dst_buf=dn, src_buf=sn)
                var dm = nm.create_sub_buffer[DType.int32](
                    0, used * ETL_META_INTS
                )
                var sm = self.g_meta.create_sub_buffer[DType.int32](
                    0, used * ETL_META_INTS
                )
                ctx.enqueue_copy(dst_buf=dm, src_buf=sm)
                self.retired_u8.append(dn^)
                self.retired_u8.append(sn^)
                self.retired_i32.append(dm^)
                self.retired_i32.append(sm^)
            if self.mono:
                # lane w707: the bounds beside the records, copied with them
                var nb = ctx.enqueue_create_buffer[DType.float32](
                    cap * ET_MONO_WORDS
                )
                if used > 0:
                    var db = nb.create_sub_buffer[DType.float32](
                        0, used * ET_MONO_WORDS
                    )
                    var sb = self.bounds.create_sub_buffer[DType.float32](
                        0, used * ET_MONO_WORDS
                    )
                    ctx.enqueue_copy(dst_buf=db, src_buf=sb)
                    self.retired_f32.append(db^)
                    self.retired_f32.append(sb^)
                self.retired_f32.append(self.bounds.copy())
                self.bounds = nb^
            self.retired_u8.append(self.g_nodes.copy())
            self.retired_i32.append(self.g_meta.copy())
            self.g_nodes = nn^
            self.g_meta = nm^
            self.node_cap = cap

    def enqueue_stage(
        mut self,
        ctx: DeviceContext,
        mut ws: LevelWorkspace,
        src: Int,
        count_word: Int,
        n_bound: Int,
        k: Int,
        tile: Int,
        part_tile: Int,
        blocks_bound: Int,
        search_phase: Bool = True,
    ) raises:
        """`stage_batch` from a device list (`ETL_SRC_*`) into the search
        workspace, then its block map. The host staging's shadow copies no
        longer describe the device buffers, so they are invalidated."""
        var src_items = (
            self.b_items.unsafe_ptr()
            .unsafe_bitcast[NodeWorkItem]()
            .unsafe_origin_cast[MutAnyOrigin]()
        )
        var src_slot = self.b_slot.unsafe_ptr().unsafe_origin_cast[
            MutAnyOrigin
        ]()
        if src == ETL_SRC_SUB:
            src_items = (
                self.s_items.unsafe_ptr()
                .unsafe_bitcast[NodeWorkItem]()
                .unsafe_origin_cast[MutAnyOrigin]()
            )
            src_slot = self.s_slot.unsafe_ptr().unsafe_origin_cast[
                MutAnyOrigin
            ]()
        elif src == ETL_SRC_PART:
            src_items = (
                self.pt_items.unsafe_ptr()
                .unsafe_bitcast[NodeWorkItem]()
                .unsafe_origin_cast[MutAnyOrigin]()
            )
            src_slot = self.pt_slot.unsafe_ptr().unsafe_origin_cast[
                MutAnyOrigin
            ]()
        ctx.enqueue_function[etl_stage_kernel[ETL_TPB]](
            self.hdr.unsafe_ptr(),
            Int32(count_word),
            src_items,
            src_slot,
            self.slot_tree.unsafe_ptr(),
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_tree.unsafe_ptr(),
            ws.d_tsalt.unsafe_ptr(),
            ws.d_nb.unsafe_ptr(),
            ws.d_nc.unsafe_ptr(),
            ws.d_blk_base.unsafe_ptr(),
            self.x_off.unsafe_ptr(),
            self.x_nb.unsafe_ptr(),
            self.x_large.unsafe_ptr(),
            Int32(n_bound),
            Int32(k),
            Int32(tile),
            Int32(part_tile),
            Int32(blocks_bound),
            Int32(1) if search_phase else Int32(0),
            grid_dim=1,
            block_dim=ETL_TPB,
        )
        ctx.enqueue_function[etl_map_kernel](
            self.hdr.unsafe_ptr(),
            self.x_off.unsafe_ptr(),
            self.x_nb.unsafe_ptr(),
            self.x_large.unsafe_ptr(),
            ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            Int32(n_bound),
            Int32(blocks_bound),
            grid_dim=ceildiv(blocks_bound, ETL_TPB),
            block_dim=ETL_TPB,
        )
        ws.stage_valid = False

    def enqueue_save_splits(
        mut self, ctx: DeviceContext, mut ws: LevelWorkspace, n_bound: Int
    ) raises:
        ctx.enqueue_function[etl_copy_splits_kernel](
            self.b_splits.unsafe_ptr().unsafe_bitcast[Split](),
            ws.d_splits.unsafe_ptr().unsafe_bitcast[Split](),
            Int32(n_bound),
            grid_dim=ceildiv(n_bound, ETL_TPB),
            block_dim=ETL_TPB,
        )

    def enqueue_retry(
        mut self, ctx: DeviceContext, mut ws: LevelWorkspace, n_bound: Int
    ) raises:
        ctx.enqueue_function[etl_retry_kernel[ETL_TPB]](
            self.hdr.unsafe_ptr(),
            self.b_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.b_slot.unsafe_ptr(),
            self.b_splits.unsafe_ptr().unsafe_bitcast[Split](),
            ws.d_nonconst.unsafe_ptr(),
            self.s_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.s_slot.unsafe_ptr(),
            self.s_idx.unsafe_ptr(),
            Int32(n_bound),
            grid_dim=1,
            block_dim=ETL_TPB,
        )

    def enqueue_merge(
        mut self, ctx: DeviceContext, mut ws: LevelWorkspace, n_bound: Int
    ) raises:
        ctx.enqueue_function[etl_merge_kernel](
            self.hdr.unsafe_ptr(),
            self.b_splits.unsafe_ptr().unsafe_bitcast[Split](),
            ws.d_splits.unsafe_ptr().unsafe_bitcast[Split](),
            self.d_pick.unsafe_ptr(),
            self.s_idx.unsafe_ptr(),
            Int32(n_bound),
            grid_dim=ceildiv(n_bound, ETL_TPB),
            block_dim=ETL_TPB,
        )

    def enqueue_bf_admit(
        mut self,
        ctx: DeviceContext,
        params: DecisionTreeParams,
        n_items: Int,
        slot_rows: Int32,
        mut dataset: DeviceDataset,
        mut d_row_ids: DeviceBuffer[DType.int32],
    ) raises:
        """The admit launch; on a WEIGHTED fit (`dataset.weighted`, a fact of
        the fit) first the batch's node weight units (`et_bf_node_units_kernel`,
        one block per item), which the admit kernel sizes its keys by. An
        unweighted fit launches the admit alone, as before."""
        var weighted = Int32(1) if dataset.weighted else Int32(0)
        if dataset.weighted:
            if not self.bf_units_sized:
                # once per group: the batch's and the slots' words
                self.b_units = ctx.enqueue_create_buffer[DType.int64](self.max_batch)
                self.slot_units = ctx.enqueue_create_buffer[DType.int64](self.g)
                self.bf_units_sized = True
            ctx.enqueue_function[et_bf_node_units_kernel[ETL_TPB]](
                self.b_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
                d_row_ids.unsafe_ptr(),
                dataset.weights_ptr(),
                self.b_units.unsafe_ptr(),
                Int32(n_items),
                dataset.tree_slot_rows,
                dataset.n_rows,
                grid_dim=n_items,
                block_dim=ETL_TPB,
            )
        ctx.enqueue_function[et_bf_admit_kernel](
            self.hdr.unsafe_ptr(),
            self.b_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.b_slot.unsafe_ptr(),
            self.b_gpos.unsafe_ptr(),
            self.b_splits.unsafe_ptr().unsafe_bitcast[Split](),
            self.slot_stat.unsafe_ptr(),
            self.slot_tree.unsafe_ptr(),
            self.f_rec.unsafe_ptr().unsafe_bitcast[FrontierRecord](),
            self.f_gpos.unsafe_ptr(),
            Int32(n_items),
            Int32(self.f_cap),
            slot_rows,
            params.min_impurity_decrease,
            params.min_samples_leaf,
            self.b_units.unsafe_ptr(),
            self.slot_units.unsafe_ptr(),
            weighted,
            grid_dim=ceildiv(n_items, ETL_TPB),
            block_dim=ETL_TPB,
        )

    def enqueue_bf_pop(
        mut self,
        ctx: DeviceContext,
        params: DecisionTreeParams,
    ) raises:
        ctx.enqueue_function[et_bf_pop_kernel[ETL_TPB]](
            self.hdr.unsafe_ptr(),
            self.slot_stat.unsafe_ptr(),
            self.f_rec.unsafe_ptr().unsafe_bitcast[FrontierRecord](),
            self.f_gpos.unsafe_ptr(),
            self.pt_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.pt_slot.unsafe_ptr(),
            self.pt_gpos.unsafe_ptr(),
            self.pt_splits.unsafe_ptr().unsafe_bitcast[Split](),
            Int32(self.f_cap),
            params.max_leaf_nodes,
            grid_dim=self.g,
            block_dim=ETL_TPB,
        )

    def enqueue_bf_expand(
        mut self,
        ctx: DeviceContext,
        params: DecisionTreeParams,
    ) raises:
        ctx.enqueue_function[et_bf_expand_kernel](
            self.hdr.unsafe_ptr(),
            self.slot_stat.unsafe_ptr(),
            self.pt_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.pt_gpos.unsafe_ptr(),
            self.pt_splits.unsafe_ptr().unsafe_bitcast[Split](),
            self.g_nodes.unsafe_ptr().unsafe_bitcast[
                SparseTreeNode[DType.float32]
            ](),
            self.g_meta.unsafe_ptr(),
            self.b_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.b_slot.unsafe_ptr(),
            self.b_gpos.unsafe_ptr(),
            Int32(self.g),
            Int32(self.node_cap),
            params.max_depth,
            params.min_samples_split,
            params.max_leaves,
            params.max_leaf_nodes,
            grid_dim=ceildiv(self.g, ETL_TPB),
            block_dim=ETL_TPB,
        )

    def enqueue_bf_expand_mono(
        mut self,
        ctx: DeviceContext,
        params: DecisionTreeParams,
        mut mono: EtMonoDevice,
    ) raises:
        """`enqueue_bf_expand` of a constrained fit (lane w707)."""
        ctx.enqueue_function[et_bf_expand_mono_kernel](
            self.hdr.unsafe_ptr(),
            self.slot_stat.unsafe_ptr(),
            self.pt_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.pt_gpos.unsafe_ptr(),
            self.pt_splits.unsafe_ptr().unsafe_bitcast[Split](),
            self.g_nodes.unsafe_ptr().unsafe_bitcast[
                SparseTreeNode[DType.float32]
            ](),
            self.g_meta.unsafe_ptr(),
            self.b_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            self.b_slot.unsafe_ptr(),
            self.b_gpos.unsafe_ptr(),
            Int32(self.g),
            Int32(self.node_cap),
            params.max_depth,
            params.min_samples_split,
            params.max_leaves,
            params.max_leaf_nodes,
            self.bounds.unsafe_ptr(),
            mono.cst.unsafe_ptr(),
            grid_dim=ceildiv(self.g, ETL_TPB),
            block_dim=ETL_TPB,
        )

    def enqueue_scatter(
        mut self,
        ctx: DeviceContext,
        mut d_nodes: DeviceBuffer[DType.uint8],
        mut d_ranges: DeviceBuffer[DType.uint8],
        total_nodes: Int,
    ) raises:
        """The finished arena, tree by tree in local-id order (call after the
        last drain): `tree_base`, then the scatter."""
        ctx.enqueue_function[etl_tree_base_kernel[ETL_TPB]](
            self.slot_stat.unsafe_ptr(),
            self.tree_base.unsafe_ptr(),
            Int32(self.g),
            grid_dim=1,
            block_dim=ETL_TPB,
        )
        if total_nodes > 0:
            ctx.enqueue_function[etl_scatter_kernel](
                self.g_nodes.unsafe_ptr().unsafe_bitcast[
                    SparseTreeNode[DType.float32]
                ](),
                self.g_meta.unsafe_ptr(),
                self.tree_base.unsafe_ptr(),
                d_nodes.unsafe_ptr().unsafe_bitcast[
                    SparseTreeNode[DType.float32]
                ](),
                d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](),
                Int32(total_nodes),
                grid_dim=ceildiv(total_nodes, ETL_TPB),
                block_dim=ETL_TPB,
            )

    def download_trees(
        mut self,
        ctx: DeviceContext,
        mut d_nodes: DeviceBuffer[DType.uint8],
        mut d_leaves: DeviceBuffer[DType.float32],
        total_nodes: Int,
        k_out: Int,
        tree_ids: List[Int32],
        first: Int,
        mut trees_out: List[TreeMetaDataNode[DType.float32]],
    ) raises:
        """The group's model, once: per-tree counters and bases, the
        concatenated nodes and leaf values, one synchronize, then each tree's
        `sparsetree` and `vector_leaf` as two block copies."""
        var g = self.g
        var h_stat = ctx.enqueue_create_host_buffer[DType.int32](
            g * ETL_STAT_INTS
        )
        var h_base = ctx.enqueue_create_host_buffer[DType.int32](g + 1)
        var n_alloc = total_nodes if total_nodes > 0 else 1
        var h_nodes = ctx.enqueue_create_host_buffer[DType.uint8](
            n_alloc * size_of[SparseTreeNode[DType.float32]]()
        )
        var h_leaves = ctx.enqueue_create_host_buffer[DType.float32](
            n_alloc * k_out
        )
        ctx.enqueue_copy(dst_buf=h_stat, src_buf=self.slot_stat)
        ctx.enqueue_copy(dst_buf=h_base, src_buf=self.tree_base)
        if total_nodes > 0:
            ctx.enqueue_copy(dst_buf=h_nodes, src_buf=d_nodes)
            ctx.enqueue_copy(dst_buf=h_leaves, src_buf=d_leaves)
        ctx.synchronize()
        var sp = h_stat.unsafe_ptr()
        var bp = h_base.unsafe_ptr()
        var np = h_nodes.unsafe_ptr().unsafe_bitcast[
            SparseTreeNode[DType.float32]
        ]()
        var lp = h_leaves.unsafe_ptr()
        for s in range(g):  # small-loop(g: tree slots in this group): one output tree per slot as two block copies, g capped by group_cap
            var n_s = Int(sp[unsafe_offset = s * ETL_STAT_INTS + ETL_ST_NODES])
            var base = Int(bp[unsafe_offset=s])
            var nodes = List[SparseTreeNode[DType.float32]](
                length=n_s,
                fill=SparseTreeNode[DType.float32].CreateLeafNode(Int32(0)),
            )
            unsafe_memcpy(dest=nodes.unsafe_ptr(), src=np.unsafe_offset(base), count=n_s)
            var leaves = List[Float32](length=n_s * k_out, fill=Float32(0.0))
            unsafe_memcpy(
                dest=leaves.unsafe_ptr(),
                src=lp.unsafe_offset(base * k_out),
                count=n_s * k_out,
            )
            trees_out.append(
                TreeMetaDataNode[DType.float32](
                    treeid=tree_ids[first + s],
                    depth_counter=sp[
                        unsafe_offset = s * ETL_STAT_INTS + ETL_ST_DEPTH
                    ],
                    leaf_counter=sp[
                        unsafe_offset = s * ETL_STAT_INTS + ETL_ST_LEAVES
                    ],
                    num_outputs=Int32(k_out),
                    vector_leaf=leaves^,
                    sparsetree=nodes^,
                    leaf_units=List[Int32](),
                )
            )
        _ = h_stat^
        _ = h_base^
        _ = h_nodes^
        _ = h_leaves^


def _et_search[
    IS_CLF: Bool, MISSING: Bool = False
](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_nodes: Int,
    n_blocks: Int,
    k: Int,
    params: DecisionTreeParams,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    seed: UInt64,
    use_sampler: Bool,
    range_only: Bool,
    mut clock: PhaseClock,
) raises:
    """The objective's device search on an already-staged batch. MISSING
    (lane w1101b): the search of a fit whose X holds a NaN."""
    comptime if IS_CLF:
        search_batch_enqueue[MISSING](
            ctx, ws, dataset, d_row_ids, n_nodes, n_blocks, k, params,
            n_classes, n_rows, n_cols, seed, use_sampler, range_only, clock,
        )
    else:
        search_batch_regression_enqueue[MISSING](
            ctx, ws, dataset, d_row_ids, n_nodes, n_blocks, k, params,
            n_rows, n_cols, seed, use_sampler, range_only, clock,
        )


def _et_enqueue_partition[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    splits: MutPointer[Split, MutAnyOrigin],
    n_part: Int,
    n_blocks: Int,
    params: DecisionTreeParams,
    n_rows: Int32,
    mismatch: MutPointer[Int32, MutAnyOrigin],
    seed: UInt64 = 0,
) raises:
    """THE PARTITION, on the device (deviation 203), over the batch staged
    with the partition tile: count, scan, scatter, write back. Range-
    addressed, so nodes of different trees partition side by side; `splits`
    is the batch's split per item (an invalid split leaves its node's rows
    alone, `_skip_node`).

    MISSING (lane w1101b, comptime; a fit whose X holds a NaN): the batch's
    splits carry the side their missing rows take through the four launches
    (`et_missing_mark_kernel` before them, under `seed` and the batch's staged
    items and tree ids; `et_missing_unmark_kernel` after), and the count and
    scatter passes are their MISSING forms. Two small launches more a batch,
    in that instantiation only; `seed` is read by it alone."""
    comptime TPB = DEVICE_TPB
    comptime if MISSING:
        ctx.enqueue_function[et_missing_mark_kernel](
            splits,
            ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_tree.unsafe_ptr(),
            seed,
            Int32(n_part),
            grid_dim=ceildiv(n_part, 64),
            block_dim=64,
        )
    ctx.enqueue_function[
        partition_count_kernel[TPB, PART_ROWS_PER_THREAD, ET_PART_FLAGS, MISSING]
    ](
        ws.d_blk_left.unsafe_ptr(),
        d_row_ids.unsafe_ptr(),
        dataset.d_data.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
        splits,
        n_rows,
        params.min_impurity_decrease,
        params.min_samples_leaf,
        ws.d_part_flags.unsafe_ptr(),
        grid_dim=(n_blocks, 1, 1),
        block_dim=(TPB, 1, 1),
    )
    ctx.enqueue_function[partition_scan_kernel[TPB, PART_ROWS_PER_THREAD]](
        ws.d_blk_off.unsafe_ptr(),
        ws.d_blk_left.unsafe_ptr(),
        ws.d_blk_base.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        splits,
        params.min_impurity_decrease,
        params.min_samples_leaf,
        mismatch,
        grid_dim=(n_part, 1, 1),
        block_dim=(TPB, 1, 1),
    )
    ctx.enqueue_function[
        partition_scatter_kernel[TPB, PART_ROWS_PER_THREAD, ET_PART_FLAGS, MISSING]
    ](
        ws.d_row_alt.unsafe_ptr(),
        d_row_ids.unsafe_ptr(),
        ws.d_blk_off.unsafe_ptr(),
        dataset.d_data.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
        splits,
        n_rows,
        params.min_impurity_decrease,
        params.min_samples_leaf,
        ws.d_part_flags.unsafe_ptr(),
        grid_dim=(n_blocks, 1, 1),
        block_dim=(TPB, 1, 1),
    )
    ctx.enqueue_function[partition_writeback_kernel[TPB, PART_ROWS_PER_THREAD]](
        d_row_ids.unsafe_ptr(),
        ws.d_row_alt.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        ws.d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
        splits,
        params.min_impurity_decrease,
        params.min_samples_leaf,
        grid_dim=(n_blocks, 1, 1),
        block_dim=(TPB, 1, 1),
    )
    comptime if MISSING:
        ctx.enqueue_function[et_missing_unmark_kernel](
            splits,
            Int32(n_part),
            grid_dim=ceildiv(n_part, 64),
            block_dim=64,
        )


def _et_rescue[
    IS_CLF: Bool, MISSING: Bool = False
](
    ctx: DeviceContext,
    mut lp: EtDeviceLoop,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    params: DecisionTreeParams,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    seed: UInt64,
    n_bound: Int,
    bound_s: Int,
    tile_s: Int,
    tile_p: Int,
    mut clock: PhaseClock,
) raises:
    """DEVIATION 205 on the device (THE DEVICE RESCUE, unchanged in what it
    computes): the nodes whose sampled columns were all constant are
    compacted into a sub-batch, surveyed over every column, given a column
    by `rescue_pick_kernel`, searched with `k = 1`, and the rescued splits
    replace theirs where a column was found. Launched at the batch's bounds;
    an empty sub-batch is all dummies and does nothing."""
    # TOMBSTONE: MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT (NOISE: NV L40S 6 cells, median 1.00, 0.99..1.06) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
    lp.enqueue_retry(ctx, ws, n_bound)
    lp.enqueue_stage(
        ctx, ws, ETL_SRC_SUB, ETL_H_NSUB, n_bound, Int(n_cols), tile_s,
        tile_p, bound_s,
    )
    _et_search[IS_CLF, MISSING](
        ctx, ws, dataset, d_row_ids, n_bound, bound_s, Int(n_cols), params,
        n_classes, n_rows, n_cols, seed, False, True, clock,
    )
    ctx.enqueue_function[rescue_pick_kernel](
        lp.d_pick.unsafe_ptr(),
        ws.d_colids.unsafe_ptr(),
        ws.d_min.unsafe_ptr(),
        ws.d_max.unsafe_ptr(),
        ws.d_missing.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        ws.d_tree.unsafe_ptr(),
        Int32(n_bound),
        n_cols,
        seed,
        grid_dim=ceildiv(n_bound, 64),
        block_dim=64,
    )
    lp.enqueue_stage(
        ctx, ws, ETL_SRC_SUB, ETL_H_NSUB, n_bound, 1, tile_s, tile_p,
        bound_s,
    )
    if lp.mono:  # lane w707: the rescued nodes' bounds
        lp.enqueue_mono_stage(ctx, dataset.mono[0], n_bound, True)
    _et_search[IS_CLF, MISSING](
        ctx, ws, dataset, d_row_ids, n_bound, bound_s, 1, params, n_classes,
        n_rows, n_cols, seed, False, False, clock,
    )
    lp.enqueue_merge(ctx, ws, n_bound)
    if lp.mono:  # and their winners' middles
        lp.enqueue_mono_save(ctx, dataset.mono[0], n_bound, True)


def _et_trace_search[
    IS_CLF: Bool
](
    ctx: DeviceContext,
    mut lp: EtDeviceLoop,
    mut ws: LevelWorkspace,
    mut trace: IdentityTrace,
    tag_pre: String,
    k: Int,
) raises:
    """DEVIATION 454's hazard stages for one batch, traced runs only (rule 4:
    a traced run drains per record and is never a timing). The live count
    comes from the header, so the records hold the batch's logical slots."""
    lp.drain(ctx)
    var n = lp.word(ETL_H_CUR)
    if n <= 0:
        return
    trace.record_device(ctx, tag_pre + "colids", ws.d_colids, n * k)
    trace.record_device(ctx, tag_pre + "range.min", ws.d_min, n * k)
    trace.record_device(ctx, tag_pre + "range.max", ws.d_max, n * k)
    trace.record_device(ctx, tag_pre + "draw.thresh", ws.d_thresh, n * k)
    trace.record_device(ctx, tag_pre + "reduce.colid", ws.r_c, n)
    comptime if IS_CLF:
        trace.record_device(ctx, tag_pre + "reduce.num", ws.r_nu, n)
        trace.record_device(ctx, tag_pre + "reduce.den", ws.r_de, n)
    else:
        trace.record_device(ctx, tag_pre + "reduce.gain", ws.r_m, n)


# TOMBSTONE: MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT (NOISE: NV L40S 6 cells, median 1.00, 0.99..1.06) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
# (with it: `_et_run_depthwise`, the depth-wise device loop driver, and
# `EtDeviceLoop.enqueue_pop` / `enqueue_push` and their kernels, which only it
# ran; best-first growth never pops or pushes the FIFO.)


def _et_run_bestfirst[
    IS_CLF: Bool, MISSING: Bool = False
](
    ctx: DeviceContext,
    mut lp: EtDeviceLoop,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    params: DecisionTreeParams,
    k: Int,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    seed: UInt64,
    slot_rows: Int32,
    mut clock: PhaseClock,
    mut trace: IdentityTrace,
    gi: Int,
) raises -> Int:
    """DEVIATION 466's best-first growth for the whole group, on the device:
    per cycle, search the children the last expansions created (two search
    slots per tree), rescue, ADMIT the valid ones to their trees'
    frontiers, POP each tree's best record, partition the popped nodes and
    EXPAND them. The fit ends when a cycle pops nothing (no frontier with
    budget left), read from the header every `ET_LOOP_K` cycles; cycles
    enqueued after the end are inert. Returns the cycle count."""
    comptime TPB = DEVICE_TPB
    var tile_s = TPB * SEARCH_ROWS_PER_THREAD
    var tile_p = TPB * PART_ROWS_PER_THREAD
    var g = lp.g
    var n_s = 2 * g
    var k_drain = 1 if trace.enabled else ET_LOOP_K
    var cyc = 0
    while True:
        if cyc > 0 and lp.word(ETL_H_POPS) == 0:
            break
        var rows = lp.word(ETL_H_ROWS)
        if rows < 0:
            rows = 0
        lp.ensure(ctx, 2 * g * k_drain)
        var bound_s = 1 + n_s + rows // tile_s
        if bound_s > ws.cap_blocks:
            bound_s = ws.cap_blocks
        var bound_p = 1 + g + rows // tile_p
        if bound_p > ws.cap_blocks:
            bound_p = ws.cap_blocks
        for _ in range(k_drain):  # small-loop(k_drain: cycles per drain): enqueues one cycle each, k_drain <= 8
            var tag_pre = String("g") + String(gi) + ".c" + String(cyc) + "."
            lp.enqueue_stage(
                ctx, ws, ETL_SRC_BATCH, ETL_H_CUR, n_s, k, tile_s, tile_p,
                bound_s,
            )
            if lp.mono:  # lane w707: the batch's bounds from the arena
                lp.enqueue_mono_stage(ctx, dataset.mono[0], n_s, False)
            _et_search[IS_CLF, MISSING](
                ctx, ws, dataset, d_row_ids, n_s, bound_s, k, params,
                n_classes, n_rows, n_cols, seed, True, False, clock,
            )
            lp.enqueue_save_splits(ctx, ws, n_s)
            if lp.mono:  # and its winners' middles into it
                lp.enqueue_mono_save(ctx, dataset.mono[0], n_s, False)
            if trace.enabled:
                _et_trace_search[IS_CLF](ctx, lp, ws, trace, tag_pre, k)
            _et_rescue[IS_CLF, MISSING](
                ctx, lp, ws, dataset, d_row_ids, params, n_classes, n_rows,
                n_cols, seed, n_s, bound_s, tile_s, tile_p, clock,
            )
            lp.enqueue_bf_admit(ctx, params, n_s, slot_rows, dataset, d_row_ids)
            lp.enqueue_bf_pop(ctx, params)
            clock.tick(ctx, PHASE_HOST_QUEUE)
            lp.enqueue_stage(
                ctx, ws, ETL_SRC_PART, ETL_H_GCOUNT, g, k, tile_p, tile_p,
                bound_p, search_phase=False,
            )
            _et_enqueue_partition[MISSING](
                ctx, ws, dataset, d_row_ids,
                lp.pt_splits.unsafe_ptr()
                .unsafe_bitcast[Split]()
                .unsafe_origin_cast[MutAnyOrigin](),
                g, bound_p, params, n_rows,
                lp.hdr.unsafe_ptr().unsafe_offset(ETL_H_PART_MISMATCH).unsafe_origin_cast[MutAnyOrigin](),
                seed,
            )
            clock.tick(ctx, PHASE_PARTITION)
            if trace.enabled:
                trace.record_device(
                    ctx, tag_pre + "partition.rowids", d_row_ids
                )
            if lp.mono:
                lp.enqueue_bf_expand_mono(ctx, params, dataset.mono[0])
            else:
                lp.enqueue_bf_expand(ctx, params)
            clock.tick(ctx, PHASE_HOST_PUSH)
            cyc += 1
        lp.drain(ctx)
    return cyc


# =============================================================================
# RESTORED DEFAULT (lane restore-rf-et-forest-loop, 2026-11-13): the HOST
# QUEUE level loop for the depth-wise merged-frontier ET forest, as it ran
# before cpu4-forest (40286f2d28^, the route the 0.8.25 board measured): one
# `NodeQueue` per in-flight tree, one merged batch per level cycle, the batch's
# splits read back once, DEVIATION 205's rescue enqueued ONLY when a node needs
# it, the partition, the push on the host. Board (same output hash, same
# settings): istella NV 3,763 ms (f4c126ae66, 2026-10-01) -> 4,917 (10-09,
# device loop); taxi NV 2,520 -> 4,359; AMD 1,198 / 889 at f4c126ae66, no
# device-loop AMD row on record. Source: history audit
# hist-trees-neighbors-cluster row 2 (best_ever.txt). The device loop
# (40286f2d28) was never A/B'd against this loop. Its structural cost: the
# host cannot see whether a batch has nodes to rescue, so EVERY batch
# enqueues the rescue at the batch's proven bounds (retry compaction, an
# all-column range survey over `n_cols` columns, the pick, the restage, a
# one-column search, the merge) plus the second stage before the partition
# and the push kernels; the host loop launches the rescue only for a batch
# that has a node with all sampled columns constant.
# Same kernels, same draws keyed by (seed, tree, node), same per-tree FIFO
# order and node ids (the device loop was built to equal this queue: see
# `kernels/et_loop_kernels.mojo`'s module doc), so no output bit moves.
# Best-first growth (`max_leaf_nodes`) keeps the device loop (the board grows
# depth-wise; the host best-first forest driver is not restored).
# A/B ab3 (NVIDIA L40S, wheel d652a4b0a1, 2026-11-18, job
# nvc-ab-20261118T182558Z-cb6e02, one run per arm, digests and quality equal):
# the plain device loop for depth-wise growth was arm/base 1.030 geomean over 6
# cells (istella fit 4596 -> 4823 ms 1.05, taxi fit 4298 -> 4323 1.01; infer
# 0.93-1.11), so the host queue stays the one depth-wise route.
# TOMBSTONE: MOJOLEARN_IDN_ET_DEVICE_LOOP (LOSER: depth-wise device loop, arm/base geomean 1.030 over 6 cells, NV L40S ab3 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts2; code recoverable at 85c36e324f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ET_DEVICE_LOOP.patch; record in docs/TOMBSTONES.md.
# =============================================================================

# TOMBSTONE: MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT (NOISE: NV L40S 6 cells, median 1.00, 0.99..1.06) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_ET_DEVICE_LOOP_EARLY_EXIT.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
# (The third form: the depth-wise device loop that read each batch's 4-byte
# rescue count back and skipped an empty DEVIATION 205 rescue. Depth-wise
# growth runs the host queue; best-first growth runs the device loop with
# the rescue launched at its bound, as before the arm.)


def _et_search_host[
    IS_CLF: Bool, MISSING: Bool = False
](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    work_items: List[NodeWorkItem],
    k: Int,
    params: DecisionTreeParams,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    item_trees: List[Int32],
    seed: UInt64,
    use_sampler: Bool,
    range_only: Bool,
    mut clock: PhaseClock,
) raises -> Tuple[List[Split], List[Int32]]:
    """The objective's host-staged batch search (`search_batch` /
    `search_batch_regression`): the batch's splits and its any-non-constant
    flags, read back after the batch's one drain (both empty when
    `range_only`)."""
    comptime if IS_CLF:
        var f = search_batch[MISSING](
            ctx, ws, dataset, d_row_ids, work_items, k, params, n_classes,
            n_rows, n_cols, item_trees, seed, use_sampler, List[Int32](),
            range_only, clock,
        )
        return (f[0].copy(), f[1].copy())
    else:
        var f = search_batch_regression[MISSING](
            ctx, ws, dataset, d_row_ids, work_items, k, params, n_rows,
            n_cols, item_trees, seed, use_sampler, List[Int32](), range_only,
            clock,
        )
        return (f[0].copy(), f[1].copy())


def _et_run_depthwise_host[
    IS_CLF: Bool, MISSING: Bool = False
](
    ctx: DeviceContext,
    mut queues: List[NodeQueue[DType.float32]],
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    mut d_mismatch: DeviceBuffer[DType.int32],
    params: DecisionTreeParams,
    k: Int,
    n_classes: Int32,
    n_rows: Int32,
    n_cols: Int32,
    seed: UInt64,
    tree_ids: List[Int32],
    first: Int,
    mut clock: PhaseClock,
    mut trace: IdentityTrace,
    gi: Int,
) raises -> Int:
    """`Builder::train`'s loop for the whole group on the HOST queues
    (DEVIATION 211's merged frontier, 40286f2d28^'s body on today's search,
    partition and staging): per level cycle, pop every tree's queue into one
    batch, search, rescue the nodes whose sampled columns were all constant
    (DEVIATION 205), partition, push. Returns the cycle count. `d_mismatch`
    is the partition's direction-test tally (zeroed by the caller), read
    once here after the last cycle."""
    comptime TPB = DEVICE_TPB
    var g = len(queues)
    var max_batch = Int(params.max_batch_size)
    # lane w707: scikit-learn's `monotonic_cst` (mono_device.mojo): each
    # queue's node bounds kept beside it, the batch's sent with it and its
    # middles read back. One test per batch step for every other fit.
    var constrained = len(dataset.mono) == 1
    var middles = List[Float32]()
    if constrained:
        dataset.mono[0].open_group(g)
    var cyc = 0
    while True:  # driver-loop: over the group's level cycles
        var work_items = List[NodeWorkItem]()
        var item_trees = List[Int32]()
        var seg_queue = List[Int]()
        var seg_start = List[Int]()
        var seg_count = List[Int]()
        for s in range(g):  # driver-loop: over the group's tree slots
            if len(work_items) >= max_batch:
                break
            if not queues[s].has_work():
                continue
            var got = queues[s].pop_up_to(max_batch - len(work_items))
            if len(got) == 0:
                continue
            seg_queue.append(s)
            seg_start.append(len(work_items))
            seg_count.append(len(got))
            for i in range(len(got)):  # driver-loop: over one tree's popped nodes
                work_items.append(got[i])
                item_trees.append(tree_ids[first + s])
        if len(work_items) == 0:
            clock.tick(ctx, PHASE_HOST_QUEUE)
            break
        var n_nodes = len(work_items)
        clock.tick(ctx, PHASE_HOST_QUEUE)

        if constrained:
            for t in range(len(seg_queue)):  # driver-loop: over the batch's tree slots
                for j in range(seg_count[t]):  # driver-loop: over one tree's nodes in the batch
                    dataset.mono[0].set_item(
                        seg_start[t] + j, seg_queue[t],
                        Int(work_items[seg_start[t] + j].idx),
                    )
            dataset.mono[0].upload_items(ctx)
        var found = _et_search_host[IS_CLF, MISSING](
            ctx, ws, dataset, d_row_ids, work_items, k, params, n_classes,
            n_rows, n_cols, item_trees, seed, True, False, clock,
        )
        var splits = found[0].copy()
        var any_nonconst = found[1].copy()
        if constrained:
            middles = dataset.mono[0].middles(ctx, n_nodes)
        var tag_pre = String("")
        if trace.enabled:
            tag_pre = String("g") + String(gi) + ".c" + String(cyc) + "."
            trace.record_device(ctx, tag_pre + "colids", ws.d_colids, n_nodes * k)
            trace.record_device(ctx, tag_pre + "range.min", ws.d_min, n_nodes * k)
            trace.record_device(ctx, tag_pre + "range.max", ws.d_max, n_nodes * k)
            trace.record_device(
                ctx, tag_pre + "draw.thresh", ws.d_thresh, n_nodes * k
            )
            trace.record_device(ctx, tag_pre + "reduce.colid", ws.r_c, n_nodes)
            comptime if IS_CLF:
                trace.record_device(ctx, tag_pre + "reduce.num", ws.r_nu, n_nodes)
                trace.record_device(ctx, tag_pre + "reduce.den", ws.r_de, n_nodes)
            else:
                trace.record_device(ctx, tag_pre + "reduce.gain", ws.r_m, n_nodes)

        # DEVIATION 205: the nodes whose sampled columns were all constant
        # (`etl_retry_kernel`'s test, in batch order).
        var retry = List[Int]()
        for i in range(n_nodes):  # driver-loop: over the batch's tree nodes
            if any_nonconst[i] == 0 and work_items[i].instances.count > 0:
                retry.append(i)
        if len(retry) > 0:
            var sub = List[NodeWorkItem]()
            var sub_trees = List[Int32]()
            for j in range(len(retry)):  # driver-loop: over the batch's nodes to rescue
                sub.append(work_items[retry[j]])
                sub_trees.append(item_trees[retry[j]])
            var n_sub = len(sub)
            _ = _et_search_host[IS_CLF, MISSING](
                ctx, ws, dataset, d_row_ids, sub, Int(n_cols), params,
                n_classes, n_rows, n_cols, sub_trees, seed, False, True, clock,
            )
            var d_pick = ctx.enqueue_create_buffer[DType.int32](n_sub)
            var h_pick = ctx.enqueue_create_host_buffer[DType.int32](n_sub)
            ctx.enqueue_function[rescue_pick_kernel](
                d_pick.unsafe_ptr(),
                ws.d_colids.unsafe_ptr(),
                ws.d_min.unsafe_ptr(),
                ws.d_max.unsafe_ptr(),
                ws.d_missing.unsafe_ptr(),
                ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
                ws.d_tree.unsafe_ptr(),
                Int32(n_sub),
                n_cols,
                seed,
                grid_dim=ceildiv(n_sub, 64),
                block_dim=64,
            )
            ctx.enqueue_copy(dst_buf=h_pick, src_buf=d_pick)
            # The survey's staging copies retire before the one-column
            # search restages the same pinned slots (DEVIATION 450's
            # invariant, made explicit: this drain runs only for a batch
            # that has a node to rescue).
            ctx.synchronize()
            if constrained:
                # the sub-batch's bounds: entry j is batch item `retry[j]`
                var at = 0
                for t in range(len(seg_queue)):  # driver-loop: over the batch's tree slots
                    var stop = seg_start[t] + seg_count[t]
                    while at < n_sub and retry[at] < stop:  # driver-loop: over one tree's nodes to rescue
                        dataset.mono[0].set_item(
                            at, seg_queue[t], Int(sub[at].idx)
                        )
                        at += 1
                dataset.mono[0].upload_items(ctx)
            var res2 = _et_search_host[IS_CLF, MISSING](
                ctx, ws, dataset, d_row_ids, sub, 1, params, n_classes,
                n_rows, n_cols, sub_trees, seed, False, False, clock,
            )
            var rescued = res2[0].copy()
            var rescued_middles = List[Float32]()
            if constrained:
                rescued_middles = dataset.mono[0].middles(ctx, n_sub)
            var pick = h_pick.unsafe_ptr()
            for j in range(n_sub):  # driver-loop: over the batch's nodes to rescue
                if pick[unsafe_offset=j] >= Int32(0):
                    splits[retry[j]] = rescued[j]
                    if constrained:
                        middles[retry[j]] = rescued_middles[j]
            _ = d_pick^
            _ = h_pick^
        if trace.enabled:
            unsafe_memcpy(
                dest=ws.h_splits.unsafe_ptr().unsafe_bitcast[Split](),
                src=splits.unsafe_ptr(),
                count=n_nodes,
            )
            trace.record_host(
                tag_pre + "split.records",
                ws.h_splits.unsafe_ptr(),
                n_nodes * size_of[Split](),
            )

        # THE PARTITION (deviation 203). With equal search and partition
        # tiles and no rescue, `d_items` / `d_wl` still hold this batch's
        # search staging (`IDN_ET_PART_ROWS`); otherwise restage.
        var plan = build_workload_info(work_items, TPB * PART_ROWS_PER_THREAD)
        if len(retry) > 0 or SEARCH_ROWS_PER_THREAD != PART_ROWS_PER_THREAD:
            stage_batch(ctx, ws, work_items, item_trees, plan, k)
            ctx.synchronize()
        unsafe_memcpy(
            dest=ws.h_splits.unsafe_ptr().unsafe_bitcast[Split](),
            src=splits.unsafe_ptr(),
            count=n_nodes,
        )
        ctx.enqueue_copy(dst_buf=ws.d_splits, src_ptr=ws.h_splits.unsafe_ptr())
        _et_enqueue_partition[MISSING](
            ctx, ws, dataset, d_row_ids,
            ws.d_splits.unsafe_ptr()
            .unsafe_bitcast[Split]()
            .unsafe_origin_cast[MutAnyOrigin](),
            n_nodes, plan.n_blocks_dimx, params, n_rows,
            d_mismatch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            seed,
        )
        clock.tick(ctx, PHASE_PARTITION)
        if trace.enabled:
            trace.record_device(ctx, tag_pre + "partition.rowids", d_row_ids)
        cyc += 1

        # `NodeQueue::Push` per tree, each tree's own segment of the batch.
        for t in range(len(seg_queue)):  # driver-loop: over the batch's tree slots
            var items_s = List[NodeWorkItem]()
            var splits_s = List[Split]()
            for j in range(seg_count[t]):  # driver-loop: over one tree's nodes in the batch
                items_s.append(work_items[seg_start[t] + j])
                splits_s.append(splits[seg_start[t] + j])
            queues[seg_queue[t]].push(items_s, splits_s)
            if constrained:
                # the pushed children's bounds, in the order the push made them
                for j in range(seg_count[t]):  # driver-loop: over one tree's nodes in the batch
                    var node = Int(items_s[j].idx)
                    var left = Int(
                        queues[seg_queue[t]].tree.sparsetree[node].left_child_id
                    )
                    if left >= 0:
                        dataset.mono[0].push(
                            seg_queue[t], node, left, splits_s[j].colid,
                            middles[seg_start[t] + j],
                        )
        clock.tick(ctx, PHASE_HOST_PUSH)

    var h_mm = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=h_mm, src_buf=d_mismatch)
    ctx.synchronize()
    var pm = Int(h_mm.unsafe_ptr()[unsafe_offset=0])
    _ = h_mm^
    if pm != 0:
        raise Error(
            "ET host level loop: "
            + String(pm)
            + " partitioned nodes sent a different number of rows left"
            " than their split's n_left (the search and the partition"
            " disagree on the direction test) -- a builder bug"
        )
    return cyc


def _et_mono_finish(
    ctx: DeviceContext,
    mut mono: EtMonoDevice,
    mut lp: EtDeviceLoop,
    use_lp: Bool,
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_leaves: DeviceBuffer[DType.float32],
    total_nodes: Int,
    k_out: Int,
) raises:
    """A constrained group's leaf clip (lane w707), after its leaf launch and
    before its download: the node bounds in the concatenated trees' order,
    from the device loop's arena or the host queues, then one launch. The
    drain keeps the bounds alive past it; a constrained fit's only."""
    var d_bounds: DeviceBuffer[DType.float32]
    if use_lp:
        d_bounds = lp.mono_node_bounds(ctx, total_nodes)
    else:
        d_bounds = mono.host_node_bounds(ctx, total_nodes)
    mono.enqueue_clip(ctx, d_nodes, d_leaves, d_bounds, total_nodes, k_out)
    ctx.synchronize()
    _ = d_bounds^


def _et_host_total_nodes(queues: List[NodeQueue[DType.float32]]) -> Int:
    """The group's node count across its host queues."""
    var total = 0
    for s in range(len(queues)):  # driver-loop: over the group's tree slots
        total += len(queues[s].tree.sparsetree)
    return total


def _et_host_upload_nodes(
    ctx: DeviceContext,
    mut queues: List[NodeQueue[DType.float32]],
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_ranges: DeviceBuffer[DType.uint8],
    total_nodes: Int,
) raises:
    """The host queues' finished trees, concatenated tree by tree in local-id
    order (what `EtDeviceLoop.enqueue_scatter` builds on the device), as two
    block copies per tree and one upload each."""
    var n_alloc = total_nodes if total_nodes > 0 else 1
    var h_nodes = ctx.enqueue_create_host_buffer[DType.uint8](
        n_alloc * size_of[SparseTreeNode[DType.float32]]()
    )
    var h_ranges = ctx.enqueue_create_host_buffer[DType.uint8](
        n_alloc * size_of[InstanceRange]()
    )
    ctx.synchronize()
    var np = h_nodes.unsafe_ptr().unsafe_bitcast[
        SparseTreeNode[DType.float32]
    ]()
    var rp = h_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange]()
    var base = 0
    for s in range(len(queues)):  # driver-loop: over the group's tree slots, two block copies each
        var n_s = len(queues[s].tree.sparsetree)
        unsafe_memcpy(
            dest=np.unsafe_offset(base),
            src=queues[s].tree.sparsetree.unsafe_ptr(),
            count=n_s,
        )
        unsafe_memcpy(
            dest=rp.unsafe_offset(base),
            src=queues[s].node_instances.unsafe_ptr(),
            count=n_s,
        )
        base += n_s
    if total_nodes > 0:
        ctx.enqueue_copy(dst_buf=d_nodes, src_ptr=h_nodes.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_ranges, src_ptr=h_ranges.unsafe_ptr())
    ctx.synchronize()
    _ = h_nodes^
    _ = h_ranges^


def _et_host_download_trees(
    ctx: DeviceContext,
    mut queues: List[NodeQueue[DType.float32]],
    mut d_leaves: DeviceBuffer[DType.float32],
    total_nodes: Int,
    k_out: Int,
    mut trees_out: List[TreeMetaDataNode[DType.float32]],
) raises:
    """The group's model, once: the leaf values come back in one copy and
    each host queue's tree takes its `vector_leaf` as one block copy."""
    var n_alloc = total_nodes if total_nodes > 0 else 1
    var h_leaves = ctx.enqueue_create_host_buffer[DType.float32](
        n_alloc * k_out
    )
    if total_nodes > 0:
        ctx.enqueue_copy(dst_buf=h_leaves, src_buf=d_leaves)
    ctx.synchronize()
    var lv = h_leaves.unsafe_ptr()
    var base = 0
    for s in range(len(queues)):  # driver-loop: over the group's tree slots, one block copy each
        var tree = queues[s].get_tree()
        var n_s = len(tree.sparsetree)
        var leaves = List[Float32](length=n_s * k_out, fill=Float32(0.0))
        unsafe_memcpy(
            dest=leaves.unsafe_ptr(), src=lv.unsafe_offset(base * k_out), count=n_s * k_out
        )
        tree.vector_leaf = leaves^
        trees_out.append(tree^)
        base += n_s
    _ = h_leaves^


def train_forest_classification_device[MISSING: Bool = False, SET: Bool = False](
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    params: DecisionTreeParams,
    tree_ids: List[Int32],
    seed: UInt64,
    row_slot_cap: Int = FOREST_ROW_SLOT_CAP,
    bootstrap: Bool = False,
    n_sampled_rows: Int32 = 0,
    own_params: List[DecisionTreeParams] = List[DecisionTreeParams](),
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """The shipping entry point: an INERT clock, so no synchronize is ever
    added -- see `PhaseClock`. `_timed` below is the same function with the
    micro-step clock threaded; `bench/fit_once.mojo` calls it directly.
    A `-D MOJOLEARN_STAGE_TIMES` build enables the clock and prints
    stage -> seconds at fit end -- see `STAGE_TIMES_ON`.

    `bootstrap` / `n_sampled_rows` (DEVIATION 460): with `bootstrap` each
    tree's row slot is a with-replacement sample of `n_sampled_rows` rows
    (0 = `n_rows`) drawn by `fill_row_slots`; without it the slot is the
    identity permutation and `n_sampled_rows` must be 0 or `n_rows`.

    MISSING (lane w1101b, comptime): the fit of an X that holds a NaN
    (missing_draw.mojo; the caller's one scan of X chooses it, once per
    fit): the search and the partition take their MISSING forms and the
    trees carry `missing_left`. False: every statement a fit ran.

    SET (lane w1443, comptime; extratrees/forest_members.mojo): the trees are
    those of several fits over this dataset, `own_params` holding each tree's
    settings. What a node's queue reads is the tree's own (`max_depth`,
    `min_samples_split`, `max_leaves`); what a launch reads is `params`', on
    which the caller's fits agree: `max_features`, `min_samples_leaf`,
    `min_impurity_decrease`, `split_criterion`, `max_batch_size`, and a
    depth-wise growth. A tree is a function of (seed, its id, its settings,
    the dataset) alone (DEVIATION 211), so two fits' trees of one id stand in
    two slots and neither moves the other. False: `own_params` is unread."""
    var clock = PhaseClock(stage_times_enabled())
    var out = train_forest_classification_device_timed[MISSING, SET](
        ctx, dataset, params, tree_ids, seed, row_slot_cap, clock,
        bootstrap, n_sampled_rows, own_params,
    )
    # DEVIATION 2002: on a dead/saturated device (the 134 loaded window's
    # Metal context death) this loop's per-cycle split readbacks deliver
    # stale zeros, every node quietly becomes a leaf, and the fit returns
    # a well-formed forest of stumps with no error. The end-of-fit canary
    # (`xtrees/common/device_liveness.mojo`) raises instead. One drain per FOREST
    # fit; `_timed` direct callers (bench, checks) are check-tier and
    # uncovered on purpose.
    assert_device_alive(ctx, "extratrees classification forest fit")
    print_stage_times(clock, "extratrees classification forest fit")
    return out^


def train_forest_classification_device_timed[MISSING: Bool = False, SET: Bool = False](
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    params: DecisionTreeParams,
    tree_ids: List[Int32],
    seed: UInt64,
    row_slot_cap: Int,
    mut clock: PhaseClock,
    bootstrap: Bool = False,
    n_sampled_rows: Int32 = 0,
    own_params: List[DecisionTreeParams] = List[DecisionTreeParams](),
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """Every requested ExtraTree, with ONE merged frontier driving the GPU.

    ==================================================================
    DEVIATION BLOCK 211 -- THE BATCH SPANS TREES. cuML's cross-tree
    parallelism is a CUDA stream pool; ours is a wider grid.

    THEIRS. cuML overlaps trees with `#pragma omp parallel for
    num_threads(n_streams)` over the tree loop, one CUDA stream per
    OpenMP thread (`randomforest.cuh:336-341`), n_streams=4 shipped.
    Metal has no streams (`ctx.create_stream()` is unsupported -- the
    traps register), so their mechanism cannot be reproduced.

    OURS. The frontier batch itself spans trees. A `NodeWorkItem` never
    said which tree it belonged to -- the batch's tree id was a scalar
    kernel argument -- and NOTHING ELSE in the formulation is per-tree:
    `bootstrap=False` means every tree reads the SAME resident dataset
    (deviation 184), and every draw is a pure function of
    `(seed, tree_id, node_id, feature_id)` (deviation 130). So one
    level cycle pops work from EVERY tree's queue into one batch, the
    tree id rides per item (`item_trees`, staged in `ws.d_tree`), and
    the launches, readbacks and synchronize points that ran once per
    tree per level now run once per level for the whole forest.

    WHY THE TREES CANNOT MOVE, mechanism by mechanism:
      * feature draws / threshold draws / rescue picks: keyed per
        (tree, node); an item carries its own tree id to the kernel.
      * the score accumulation: integer atomics per (node, feature)
        cell (deviation 171); cells of different trees are different
        slots of the same launch, exactly as cells of different NODES
        already were.
      * the reduction: per node, over that node's own cells.
      * the partition: range-addressed. Tree slot `s` owns rows
        `[s * n_rows, (s + 1) * n_rows)` of ONE `d_row_ids` buffer
        (`row_ids_tiled_sequence_kernel`), every `InstanceRange` of its
        queue is carved from that slot (`NodeQueue`'s `row_base`), and
        the kernels never look outside an item's range.
      * the push: per queue, FIFO order preserved -- and the batch
        width was ALREADY a scheduling parameter that must not change
        the tree (`NodeQueue.pop`'s contract).

    GATED by `device_batched_check`: the merged forest against one-tree
    builds, node for node, plus BOTH fault arms (the patches
    w1084b_forest_scalar_tree and w1084b_forest_shared_row_base) seen to
    move the forest -- so the gate watches the two mechanisms that
    isolate the trees, not just the totals.

    THE PRICE: `2 * 4 * min(n_trees, cap) * n_rows` bytes of row-id
    buffers (`FOREST_ROW_SLOT_CAP` bounds it), against launches, host
    round-trips and synchronize points divided by the number of
    in-flight trees. The workspace is one per GROUP now, not one per
    tree -- deviation 202 taken one level further.
    ==================================================================

    Per batch, the order is `train_classification_device_resident`'s old
    body, which was `Builder::train` (`builder.cuh:344-359`) around
    `doSplit` (`:379-494`): sample features, range pass, draw-and-score,
    reduce, splits back to the host, partition, push. That function is
    now a one-tree call of this one, so there is exactly ONE copy of the
    loop.
    """
    var n_rows = dataset.n_rows
    var n_cols = dataset.n_cols
    var n_classes = dataset.n_classes
    validity_check(params)

    comptime TPB = DEVICE_TPB
    comptime MAX_ACC = DEVICE_MAX_ACC
    # audit trees-multi2 B: a multi-output classifier's cell (`n_outputs * stride`, bounded by ET_MULTI_MAX_ACC at its
    # upload) takes the WIDE passes above MAX_ACC; one compare per fit
    if Int(n_classes) > MAX_ACC and dataset.n_outputs <= Int32(1):
        raise Error(
            "the device score kernel is built for at most "
            + String(MAX_ACC)
            + " classes; got "
            + String(n_classes)
            + " (its shared memory is sized when it is compiled); use fewer classes"
        )

    # --- identity trace (`core/identity_trace.mojo`) -- NO REFERENCE FILE --------
    # Stage checkpoints so a cross-backend bit difference has an ADDRESS.
    # `MOJOLEARN_IDENTITY_TRACE` is read ONCE, here, at fit entry; unset
    # (the shipping state) every `record_*` returns on one boolean test.
    # That file's four rules govern every checkpoint below -- in
    # particular rule 4: a traced run drains the queue per record and is
    # NEVER a timing.
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("extratrees.classification.forest n_rows=")
            + String(n_rows)
            + " n_cols="
            + String(n_cols)
            + " n_classes="
            + String(n_classes)
            + " n_trees="
            + String(len(tree_ids))
            + " seed="
            + String(seed)
        )
        # The post-upload boundary. ET fits the RAW resident matrix -- this
        # implementation has no quantile/binning stage, so deviation 184's resident
        # dataset is the corresponding stage output.
        trace.record_device(ctx, "dataset.data", dataset.d_data)
        trace.record_device(ctx, "dataset.labels", dataset.d_labels)

    var k = n_sampled_cols_for(params, n_cols)
    # DEVIATION 466: the growth mode, read ONCE per fit. Every branch on it
    # below is `if bestfirst:` with the depth-wise arm textually unchanged,
    # so a fit that did not ask for best-first executes the same statements
    # in the same order as it did before this mode existed.
    var bestfirst = params.max_leaf_nodes != -1
    if bestfirst and params.max_batch_size < 2:
        # DEVIATION 469's one hard edge, refused BY NAME rather than
        # silently overrunning the workspace. A best-first cycle searches
        # the TWO children of each expanded node, so the narrowest batch the
        # mode can run in is two; the group clamp below can cap `g` at one
        # tree but it cannot cap it below that. `max_batch_size` defaults to
        # 4096 and is a scheduling parameter, so this is reachable only by a
        # caller who set it to 1 on purpose.
        raise Error(
            "max_leaf_nodes needs max_batch_size >= 2: a best-first cycle"
            " searches both children of the node it expands, and a batch of"
            " one cannot hold them. Got max_batch_size "
            + String(params.max_batch_size)
        )
    var out = List[TreeMetaDataNode[DType.float32]]()
    # `row_slot_cap` defaults to FOREST_ROW_SLOT_CAP; the batched check
    # passes a tiny cap to REACH the multi-group path at fixture sizes.
    # DEVIATION 460: the per-tree row SLOT is `n_sampled_rows` wide --
    # `selected_rows.size()` in `get_row_sample` -- which is `n_rows` unless
    # the caller bootstraps with sklearn's `max_samples`. The dataset stays
    # `n_rows` (M) wide; a slot's entries INDEX it.
    var slot_rows = n_rows
    if bootstrap:
        if n_sampled_rows > 0:
            slot_rows = n_sampled_rows
    elif n_sampled_rows != 0 and n_sampled_rows != n_rows:
        raise Error(
            "n_sampled_rows="
            + String(n_sampled_rows)
            + " without bootstrap: without bootstrap every tree sees all"
            " n_rows rows; pass bootstrap=True or max_samples=None"
        )
    var group_cap = et_group_cap(ctx, params, slot_rows, len(tree_ids), row_slot_cap, bestfirst, trace.enabled)
    clock.mark(ctx)

    var gi = 0
    var first = 0
    while first < len(tree_ids):
        var g = len(tree_ids) - first
        if g > group_cap:
            g = group_cap
        if dataset.tree_slot_rows != Int32(0):
            dataset.first_plane = first  # (lane w1343) a weight plane a tree: the group's first
        var total_rows = g * Int(slot_rows)

        # ONE row-id buffer for the whole group, slot `s` holding tree
        # `tree_ids[first + s]`'s identity permutation (deviation 200,
        # tiled) or its bootstrap sample (DEVIATION 460). The partition
        # mutates each slot in place across levels.
        var d_row_ids = ctx.enqueue_create_buffer[DType.int32](total_rows)
        fill_row_slots(
            ctx, d_row_ids, g, slot_rows, n_rows, bootstrap, tree_ids,
            first, seed,
        )
        if trace.enabled and bootstrap:
            # DEVIATION 460: the drawn row sample is a stage a bit can move
            # at (the Philox draw, its stride, its range reduction), so it
            # is recorded BEFORE any level touches it. Algorithm position
            # only, never a machine property.
            trace.record_device(
                ctx, String("g") + String(gi) + ".bootstrap.rowids", d_row_ids
            )

        # THE WORKSPACE, ONCE PER GROUP (deviation 202, further). Its two
        # row-scaled pieces -- the workload bound and the partition's
        # alternate buffer -- are sized to the GROUP's rows.
        dataset.ensure_row_major(ctx, Int(k))
        var ws = make_level_workspace(
            ctx,
            Int(params.max_batch_size),
            Int32(total_rows),
            n_cols,
            n_classes,
            Int(k),
            TPB,
        )

        # cpu4-forest: THE LEVEL LOOP ON THE DEVICE (`EtDeviceLoop`, see the
        # block comment above it). The group's queue, retry list, rescue
        # merge, push and (best-first) frontiers live on the device; the
        # host enqueues `ET_LOOP_K` batches per drain and reads one header.
        var f_cap = 0
        if bestfirst:
            f_cap = et_bf_frontier_cap(params, slot_rows)
        # The device loop runs for best-first growth; the depth-wise group
        # runs the HOST queues (`_et_run_depthwise_host`) and keeps a one-slot
        # stub loop that it never drives.
        var use_lp = bestfirst
        var lp = EtDeviceLoop(
            ctx,
            g if use_lp else 1,
            Int(params.max_batch_size) if use_lp else 1,
            f_cap,
        )
        var queues = List[NodeQueue[DType.float32]]()
        var d_mismatch = ctx.enqueue_create_buffer[DType.int32](1)
        if use_lp:
            lp.init_roots(
                ctx,
                tree_ids,
                first,
                slot_rows,
                et_root_expandable(params, slot_rows),
            )
            if len(dataset.mono) == 1:  # lane w707
                lp.start_mono(ctx)
        else:
            for s in range(g):  # driver-loop: over the group's tree slots, one queue each
                var base = Int32(s) * slot_rows
                queues.append(
                    NodeQueue[DType.float32](
                        own_params[first + s] if SET else params, slot_rows, n_classes, tree_ids[first + s], base
                    )
                )
            ctx.enqueue_memset(d_mismatch, Int32(0))
        clock.tick(ctx, PHASE_SETUP)
        var cyc: Int
        if bestfirst:
            cyc = _et_run_bestfirst[True, MISSING](
                ctx, lp, ws, dataset, d_row_ids, params, Int(k), n_classes,
                n_rows, n_cols, seed, slot_rows, clock, trace,
                gi,
            )
        else:
            cyc = _et_run_depthwise_host[True, MISSING](
                ctx, queues, ws, dataset, d_row_ids, d_mismatch, params,
                Int(k), n_classes, n_rows, n_cols, seed, tree_ids,
                first, clock, trace, gi,
            )

        # --- the LEAF VALUES, ONE launch for the whole group --------------
        # `SetLeafPredictions` (`builder.cuh:556-599`), DEVIATION 214: the
        # group's trees concatenated, one allocation set, one launch. The
        # concatenation is built ON THE DEVICE now (`etl_scatter_kernel`:
        # each tree's nodes in local-id order, its ranges beside them), and
        # the model comes back once (`download_trees`).
        var k_out = Int(n_classes)
        var total_nodes = (
            lp.word(ETL_H_NODES) if use_lp else _et_host_total_nodes(queues)
        )
        var n_alloc = total_nodes if total_nodes > 0 else 1
        var d_nodes = ctx.enqueue_create_buffer[DType.uint8](
            n_alloc * size_of[SparseTreeNode[DType.float32]]()
        )
        var d_ranges = ctx.enqueue_create_buffer[DType.uint8](
            n_alloc * size_of[InstanceRange]()
        )
        var d_leaves = ctx.enqueue_create_buffer[DType.float32](
            n_alloc * k_out
        )
        var d_visit = ctx.enqueue_create_buffer[DType.int32](n_alloc)
        if use_lp:
            lp.enqueue_scatter(ctx, d_nodes, d_ranges, total_nodes)
        else:
            _et_host_upload_nodes(ctx, queues, d_nodes, d_ranges, total_nodes)
        # `builder.cuh:582` memsets the leaf array before the launch, and an
        # internal node's ZERO IS ITS VALUE. DEVIATION 471: `zero_fill=True`
        # folds that memset and `d_visit`'s into the launch itself -- each
        # block zeroes its OWN node's `num_outputs` slot and visit cell
        # before the IsLeaf early return, and the grid is one block per
        # node over the whole concatenated buffer, so block-exclusive slot
        # ownership covers exactly what the two memsets covered.
        if dataset.weighted:
            # A fit with row weights: the same launch through the weighted
            # kernels, which also store THE LEAVES' WEIGHT UNITS (one int32 a
            # node, `d_units`); they come back in the drain the download
            # below synchronizes, and each tree takes its span. One test per
            # group for every other fit, whose statements are the `else`.
            var d_units = ctx.enqueue_create_buffer[DType.int32](n_alloc)
            var h_units = ctx.enqueue_create_host_buffer[DType.int32](n_alloc)
            if k_out <= LEAF_MAX_OUT_DEFAULT:
                _enqueue_weighted_classification_leaves[LEAF_MAX_OUT_DEFAULT](
                    ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids,
                    dataset, k_out, total_nodes, d_units,
                )
            else:
                _enqueue_weighted_classification_leaves[32](
                    ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids,
                    dataset, k_out, total_nodes, d_units,
                )
            if total_nodes > 0:
                ctx.enqueue_copy(dst_buf=h_units, src_buf=d_units)
            if len(dataset.mono) == 1:  # lane w707: the leaves clipped
                _et_mono_finish(
                    ctx, dataset.mono[0], lp, use_lp, d_nodes, d_leaves,
                    total_nodes, k_out,
                )
            if use_lp:
                lp.download_trees(
                    ctx, d_nodes, d_leaves, total_nodes, k_out, tree_ids,
                    first, out,
                )
            else:
                _et_host_download_trees(
                    ctx, queues, d_leaves, total_nodes, k_out, out
                )
            _et_take_leaf_units(h_units, out, g, Float32(dataset.weight_scale))
            _ = d_units^
            _ = h_units^
        else:
            if k_out <= LEAF_MAX_OUT_DEFAULT:
                _enqueue_classification_leaves[LEAF_MAX_OUT_DEFAULT](
                    ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids,
                    dataset, k_out, total_nodes,
                )
            else:
                _enqueue_classification_leaves[32](
                    ctx, d_leaves, d_visit, d_nodes, d_ranges, d_row_ids,
                    dataset, k_out, total_nodes,
                )
            if len(dataset.mono) == 1:  # lane w707: the leaves clipped
                _et_mono_finish(
                    ctx, dataset.mono[0], lp, use_lp, d_nodes, d_leaves,
                    total_nodes, k_out,
                )
            if use_lp:
                lp.download_trees(
                    ctx, d_nodes, d_leaves, total_nodes, k_out, tree_ids,
                    first, out,
                )
            else:
                _et_host_download_trees(
                    ctx, queues, d_leaves, total_nodes, k_out, out
                )
        comptime if MISSING:
            # (lane w1101b) the group's stored sides: one launch over its nodes, one drain, a fit with a NaN only
            _et_take_missing_sides(ctx, dataset, d_nodes, d_ranges, d_row_ids, total_nodes, out, g, seed)
        if trace.enabled:
            # The leaf pass's output for the whole group: the values the
            # model returns, still concatenated across the group's trees.
            trace.record_device(
                ctx, String("g") + String(gi) + ".leaves", d_leaves
            )
        clock.tick(ctx, PHASE_LEAF)
        # DEVIATION 2663's measurement define: what the group's level loop
        # did, from the device header's tallies.
        comptime if is_defined["MOJOLEARN_ET_CYCLE_STATS"]():
            if use_lp:
                print(
                    "ET_CYCLE_STATS group=", gi, " trees=", g, " cycles=",
                    cyc,
                    " nodes=", lp.word(ETL_H_STAT_NODES),
                    " survey_nodes=", lp.word(ETL_H_STAT_RETRY),
                    " rescued=", lp.word(ETL_H_STAT_RESCUED),
                    " max_batch=", params.max_batch_size,
                )
            else:
                print(
                    "ET_CYCLE_STATS group=", gi, " trees=", g, " cycles=",
                    cyc, " host_queue=1 max_batch=", params.max_batch_size,
                )
        else:
            _ = cyc
        # Mojo frees a buffer at its LAST USE; these must outlive every
        # launch that read them, and `download_trees` synchronized.
        _ = d_nodes^
        _ = d_ranges^
        _ = d_leaves^
        _ = d_visit^
        _ = lp^
        _ = queues^
        _ = d_mismatch^
        _ = d_row_ids^
        _ = ws^
        gi += 1
        first += g

    return out^


def _et_take_missing_sides(
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    mut d_nodes: DeviceBuffer[DType.uint8],
    mut d_ranges: DeviceBuffer[DType.uint8],
    mut d_row_ids: DeviceBuffer[DType.int32],
    total_nodes: Int,
    mut trees_out: List[TreeMetaDataNode[DType.float32]],
    g: Int,
    seed: UInt64,
) raises:
    """THE STORED SIDES of a group fitted on an X that holds a NaN (lane w1101b; missing_draw.mojo `et_missing_side`),
    into its trees (`TreeMetaDataNode.missing_left`): `et_missing_seen_kernel` over the group's concatenated nodes
    (one block a node, the leaf launch's nodes, ranges and final row ids: does a split node hold a missing row in its
    split column?), its words back in one drain, then one byte a node: the side the node's cell drew when it does,
    else the child with more training rows. The group's `g` trees are the last `g` of `trees_out`, concatenated in
    that order (`_et_take_leaf_units`). The host column: `_exact_missing_sides`. Never called by a fit without a NaN."""
    var first_out = len(trees_out) - g
    if first_out < 0:
        raise Error("ET missing sides: the group's trees are not in the output")
    var n_alloc = total_nodes if total_nodes > 0 else 1
    var d_seen = ctx.enqueue_create_buffer[DType.int32](n_alloc)
    var h_seen = ctx.enqueue_create_host_buffer[DType.int32](n_alloc)
    if total_nodes > 0:
        ctx.enqueue_function[et_missing_seen_kernel](
            d_seen.unsafe_ptr(),
            d_nodes.unsafe_ptr().unsafe_bitcast[SparseTreeNode[DType.float32]](),
            d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](),
            d_row_ids.unsafe_ptr(),
            dataset.d_data.unsafe_ptr(),
            dataset.n_rows,
            grid_dim=(total_nodes, 1, 1),
            block_dim=(ET_MISSING_TPB, 1, 1),
        )
        ctx.enqueue_copy(dst_buf=h_seen, src_buf=d_seen)
    ctx.synchronize()
    var seen = h_seen.unsafe_ptr()
    var base = 0
    for s in range(g):  # driver-loop: over the group's tree slots
        ref tree = trees_out[first_out + s]
        var n_s = len(tree.sparsetree)
        var sides = List[UInt8](length=n_s, fill=UInt8(0))
        for i in range(n_s):  # driver-loop: over one tree's nodes
            if tree.sparsetree[i].IsLeaf():
                continue
            var left = Int(tree.sparsetree[i].left_child_id)
            if left < 0 or left + 1 >= n_s:
                raise Error("ET missing sides: a split node's children are not in its tree")
            sides[i] = et_missing_side(
                seen[unsafe_offset = base + i] != Int32(0),
                key_for(seed, UInt32(Int(tree.treeid)), UInt32(i), UInt32(Int(tree.sparsetree[i].colid))),
                Int(tree.sparsetree[left].InstanceCount()),
                Int(tree.sparsetree[left + 1].InstanceCount()),
            )
        tree.missing_left = sides^
        base += n_s
    _ = d_seen^
    _ = h_seen^


def train_classification_device_resident(
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    mut row_ids: List[Int32],
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
) raises -> TreeMetaDataNode[DType.float32]:
    """One ExtraTree with its split search on the GPU: a ONE-TREE call of
    `train_forest_classification_device`, which owns the only copy of the
    level loop (DEVIATION 211). Kept so single-tree callers -- and the
    checks that compare the merged forest against one-tree builds -- are
    untouched.

    `row_ids` is deviation 185's vacuous `mut`: the device path fills its
    own row list with a sequence kernel (deviation 200) and never reads the
    host copy. Kept in the signature so the two arms of the forest file
    stay the same loop.
    """
    _ = row_ids
    var ids = List[Int32]()
    ids.append(tree_id)
    var trees = train_forest_classification_device(
        ctx, dataset, params, ids, seed
    )
    return trees[0].copy()


def search_batch_regression_enqueue[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    n_nodes: Int,
    n_blocks: Int,
    k: Int,
    params: DecisionTreeParams,
    n_rows: Int32,
    n_cols: Int32,
    seed: UInt64,
    use_sampler: Bool,
    range_only: Bool,
    mut clock: PhaseClock,
) raises:
    """`search_batch_regression`'s launch sequence on a batch that is ALREADY STAGED on
    the device (cpu4-forest): steps 2 to 8 of `doSplit` with no host list,
    no host staging and no readback. `n_nodes` items sit in `ws.d_items`
    (and `d_tree`, `d_tsalt`, `d_nb`, `d_nc`), `n_blocks` workload entries
    in `ws.d_wl`. The host-list wrapper stages with `stage_batch` and reads
    the splits back; the device level loop (`EtDeviceLoop`) stages with its
    own kernels, launches at proven bounds (dummy items own no block, map
    entries past the live total carry `nodeid == -1`) and reads nothing.
    Outputs stay on the device: `ws.d_splits` (packed), `ws.d_nonconst`,
    and the range cells (`d_min`, `d_max`, `d_missing`) for the survey.
    """
    comptime TPB = DEVICE_TPB
    comptime MAX_ACC = DEVICE_MAX_ACC
    if n_nodes == 0:
        return
    var n_cells = n_nodes * Int(k)
    # lane sk-final: the weighted regressor's cells hold two accumulators
    # (Z, W; the workspace was built with `n_classes = 2`).
    var n_acc_reg = 1
    if dataset.weighted:
        n_acc_reg = 2
    if dataset.n_outputs > Int32(1):
        # audit trees-multi2: a multi-output regressor's cell, one label sum per target (+ the weight units); one
        # compare per batch for every other fit
        n_acc_reg = Int(dataset.n_outputs) + (1 if dataset.weighted else 0)

    ref d_min = ws.d_min
    ref d_max = ws.d_max
    ref d_missing = ws.d_missing
    ref d_merges = ws.d_merges
    ref d_minkey = ws.d_minkey
    ref d_maxkey = ws.d_maxkey
    ref d_nleft = ws.d_nleft
    ref d_ntotal = ws.d_ntotal
    ref d_accl = ws.d_accl
    ref d_acct = ws.d_acct
    ref d_nblocks = ws.d_nblocks
    ref d_status = ws.d_status
    ref d_thresh = ws.d_thresh
    ref d_gnum = ws.d_gnum
    ref d_gden = ws.d_gden
    ref c_q = ws.c_q
    ref c_c = ws.c_c
    ref c_m = ws.c_m
    ref c_l = ws.c_l
    ref c_nu = ws.c_nu
    ref c_de = ws.c_de
    ref c_v = ws.c_v
    ref r_q = ws.r_q
    ref r_c = ws.r_c
    ref r_m = ws.r_m
    ref r_l = ws.r_l
    ref r_nu = ws.r_nu
    ref r_de = ws.r_de
    ref r_v = ws.r_v
    ref r_mg = ws.r_mg
    ref r_nw = ws.r_nw
    ref r_mx = ws.r_mx
    ref d_nb = ws.d_nb
    ref d_nc = ws.d_nc
    ref d_colids = ws.d_colids
    ref d_samp_scratch = ws.d_samp_scratch
    ref d_samp_report = ws.d_samp_report
    ref d_items = ws.d_items
    ref d_wl = ws.d_wl

    # DEVIATION 470: TWO fused seeder launches (halves A and B) replace
    # this cycle's six setup enqueues -- the full argument (bit-inert hoist
    # on the in-order queue, capacity extents for the three memset regions,
    # the survey skipping half B outright, the rescue's zero report extent,
    # the Metal 31-binding limit that forced the A/B split, and the refusal
    # list: no seeder fuses into its grid-accumulating consumer, Metal has
    # no grid sync) is at the classification twin's launch. The one twin
    # difference: the class-accumulator extent is `n_cells` (one output),
    # exactly what the old score-init launch passed here.
    var setup_nodes = ws.cap_nodes
    var setup_report = Int32(ws.cap_report) if use_sampler else Int32(0)
    var setup_a_extent = n_cells
    if Int(setup_report) > setup_a_extent:
        setup_a_extent = Int(setup_report)
    if setup_nodes > setup_a_extent:
        setup_a_extent = setup_nodes
    ctx.enqueue_function[phase_setup_a_kernel](
        d_samp_report.unsafe_ptr(),
        setup_report,
        d_min.unsafe_ptr(),
        d_max.unsafe_ptr(),
        d_minkey.unsafe_ptr(),
        d_maxkey.unsafe_ptr(),
        d_missing.unsafe_ptr(),
        d_merges.unsafe_ptr(),
        Int32(n_cells),
        ws.d_nonconst.unsafe_ptr(),
        Int32(setup_nodes),
        grid_dim=ceildiv(setup_a_extent, PHASE_SETUP_TPB),
        block_dim=PHASE_SETUP_TPB,
    )
    if not range_only:
        var setup_b_extent = n_cells
        if setup_nodes > setup_b_extent:
            setup_b_extent = setup_nodes
        ctx.enqueue_function[phase_setup_b_kernel](
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_nblocks.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            Int32(n_cells),
            Int32(n_cells * n_acc_reg),
            r_mx.unsafe_ptr(),
            Int32(setup_nodes),
            r_q.unsafe_ptr(),
            r_c.unsafe_ptr(),
            r_m.unsafe_ptr(),
            r_l.unsafe_ptr(),
            r_nu.unsafe_ptr(),
            r_de.unsafe_ptr(),
            r_v.unsafe_ptr(),
            r_mg.unsafe_ptr(),
            r_nw.unsafe_ptr(),
            Int32(n_nodes),
            grid_dim=ceildiv(setup_b_extent, PHASE_SETUP_TPB),
            block_dim=PHASE_SETUP_TPB,
        )

    # cpu3-trees: the rescue's columns are always the DEVICE's (the host
    # survey walk and its host column table are gone): the survey's identity
    # columns are written by `ident_colids_kernel`, the rescue's by
    # `rescue_pick_kernel` (already queued by the caller).
    var dev_colids = not use_sampler
    if range_only and not dev_colids:
        raise Error("the survey (range_only) runs on the device columns only")
    if dev_colids:
        if range_only:
            if Int(k) != Int(n_cols):
                raise Error(
                    "the device survey searches every column; got k = "
                    + String(Int(k))
                )
            ctx.enqueue_function[ident_colids_kernel](
                d_colids.unsafe_ptr(),
                Int32(n_cells),
                n_cols,
                grid_dim=ceildiv(n_cells, 256),
                block_dim=256,
            )
    else:
        # --- feature sampling, WHERE cuML DOES IT (deviation 201) --------
        # cpu4-forest: the device sampler only. The batch's items are
        # staged on the device (by `stage_batch` or the device level loop),
        # so no host list exists to sample from; every target runs every arm
        # there (lane w524: the algo-L arm too, its double W as binary64 words).
        _ = sample_features_device(
            ctx,
            d_colids.unsafe_ptr(),
            d_samp_scratch.unsafe_ptr(),
            d_samp_report.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            ws.d_tree.unsafe_ptr(),
            n_nodes,
            seed,
            Int(n_cols),
            Int(k),
        )

    clock.tick(ctx, PHASE_STAGE)
    # DEVIATION 470: the range cells were seeded by fused half A above.
    var tiled_range = False
    comptime if ET_RANGE_TILED:
        tiled_range = dataset.has_rm
    if tiled_range and dataset.bins_active():
        ctx.enqueue_function[
            node_feature_range_tiled_kernel[TPB, ET_CODE_TILE, ET_CODE]
        ](
            d_minkey.unsafe_ptr(),
            d_maxkey.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            d_merges.unsafe_ptr(),
            dataset.d_bins_rm.unsafe_ptr(),
            d_row_ids.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            d_colids.unsafe_ptr(),
            n_cols,
            Int32(k),
            dataset.d_quant.unsafe_ptr(),
            grid_dim=(n_blocks, ceildiv(Int(k), ET_CODE_TILE), 1),
            block_dim=(TPB, 1, 1),
        )
    else:
        _enqueue_raw_range(ctx,ws,dataset,d_row_ids,n_blocks,k,tiled_range)
    # DEVIATION 204: the merge produced order-preserving KEYS; this
    # turns them back into the `(min, max)` floats every later pass
    # reads, and applies the empty-cell sentinel.
    ctx.enqueue_function[node_feature_range_decode_kernel](
        d_min.unsafe_ptr(),
        d_max.unsafe_ptr(),
        d_minkey.unsafe_ptr(),
        d_maxkey.unsafe_ptr(),
        Int32(n_cells),
        grid_dim=ceildiv(n_cells, 64),
        block_dim=64,
    )

    # --- DID ANY SAMPLED COLUMN VARY? (DEVIATION 205) -----------------
    # DEVIATION 470: `d_nonconst` was zeroed (over full capacity) by
    # fused half A above.
    ctx.enqueue_function[node_nonconstant_flag_kernel](
        ws.d_nonconst.unsafe_ptr(),
        d_min.unsafe_ptr(),
        d_max.unsafe_ptr(),
        d_missing.unsafe_ptr(),
        ws.d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
        Int32(n_cells),
        Int32(k),
        grid_dim=ceildiv(n_cells, 64),
        block_dim=64,
    )
    # DEVIATION 450: drain only for the survey -- see the classification
    # twin's range pass.
    clock.tick(ctx, PHASE_RANGE)

    if range_only:
        return
    # DEVIATION 470: the score cells and the one-output accumulators were
    # seeded by fused half B above (the survey skips half B and returned
    # already).
    var tiled_score = False
    comptime if ET_SCORE_TILED:
        tiled_score = dataset.has_rm
    comptime if MISSING:
        # (lane w1101b) the tiled score kernels have no MISSING form: the one-feature kernel scores the cell, the same
        # integer counts and sums through the same publish (`node_feature_score_reg_tiled_kernel`'s own note)
        tiled_score = False
    # audit trees-multi2: a multi-output regressor's score, finalize and candidate passes (one label sum per target,
    # the mean over the targets of each target's gain in its own units) take the first arm of each of the three
    # launch chains below; one compare per chain per batch for every other fit, its launches unchanged
    var multi_reg = dataset.n_outputs > Int32(1)
    if multi_reg:
        _enqueue_multi_reg_score[MISSING](ctx, ws, dataset, d_row_ids, n_rows, k, seed, n_blocks, n_acc_reg)
    elif dataset.weighted:
        # lane sk-final: the weighted regressor's score pass, (Z, W) per
        # cell. Its trainer never bins X, so the raw thresholds stand; the
        # counts and sums are integers, the same in any kernel's order.
        ctx.enqueue_function[
            node_feature_score_weighted_reg_kernel[TPB, MAX_ACC, False, MISSING]
        ](
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_nblocks.unsafe_ptr(),
            d_min.unsafe_ptr(),
            d_max.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            dataset.search_data_ptr(),
            d_row_ids.unsafe_ptr(),
            dataset.d_labels.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            n_rows,
            Int32(k),
            Int32(2),
            seed,
            dataset.n_cols,
            dataset.weights_ptr(),
            ws.d_thresh.unsafe_ptr(),
            grid_dim=search_grid(n_blocks, Int(k)),
            block_dim=(TPB, 1, 1),
        )
    elif tiled_score and dataset.bins_active():
        ctx.enqueue_function[
            node_feature_score_reg_tiled_kernel[TPB, ET_CODE_TILE, ET_CODE]
        ](
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_nblocks.unsafe_ptr(),
            d_min.unsafe_ptr(),
            d_max.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            dataset.d_bins_rm.unsafe_ptr(),
            d_row_ids.unsafe_ptr(),
            dataset.d_labels.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            n_cols,
            Int32(k),
            seed,
            dataset.d_quant.unsafe_ptr(),
            dataset.d_nbins.unsafe_ptr(),
            ws.d_thresh.unsafe_ptr(),
            grid_dim=(n_blocks, ceildiv(Int(k), ET_CODE_TILE), 1),
            block_dim=(TPB, 1, 1),
        )
    elif tiled_score:
        ctx.enqueue_function[
            node_feature_score_reg_tiled_kernel[TPB, ET_FEATURE_TILE]
        ](
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_nblocks.unsafe_ptr(),
            d_min.unsafe_ptr(),
            d_max.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            dataset.d_data_rm.unsafe_ptr(),
            d_row_ids.unsafe_ptr(),
            dataset.d_labels.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            n_cols,
            Int32(k),
            seed,
            dataset.d_quant.unsafe_ptr(),
            dataset.d_nbins.unsafe_ptr(),
            ws.d_thresh.unsafe_ptr(),
            grid_dim=(n_blocks, ceildiv(Int(k), ET_FEATURE_TILE), 1),
            block_dim=(TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[
            node_feature_score_kernel[TPB, MAX_ACC, False, False, MISSING]
        ](
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_nblocks.unsafe_ptr(),
            d_min.unsafe_ptr(),
            d_max.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            dataset.search_data_ptr(),
            d_row_ids.unsafe_ptr(),
            dataset.d_labels.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_wl.unsafe_ptr().unsafe_bitcast[WorkloadInfo](),
            d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            n_rows,
            Int32(k),
            Int32(1),
            seed,
            dataset.n_cols,
            ws.d_thresh.unsafe_ptr(),
            grid_dim=search_grid(n_blocks, Int(k)),
            block_dim=(TPB, 1, 1),
        )
    if multi_reg:
        _enqueue_multi_reg_finalize[MISSING](ctx, ws, dataset, k, seed, params, n_cells, n_acc_reg)
    elif dataset.weighted:
        ctx.enqueue_function[
            node_feature_score_finalize_weighted_reg_kernel[MAX_ACC, MISSING]
        ](
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_min.unsafe_ptr(),
            d_max.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            Int32(n_cells),
            Int32(k),
            Int32(2),
            seed,
            params.min_samples_leaf,
            dataset.min_weight_units,
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )
    else:
        ctx.enqueue_function[
            node_feature_score_finalize_kernel[MAX_ACC, False, MISSING]
        ](
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_min.unsafe_ptr(),
            d_max.unsafe_ptr(),
            d_missing.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](),
            d_colids.unsafe_ptr(),
            ws.d_tree.unsafe_ptr(),
            Int32(n_cells),
            Int32(k),
            Int32(1),
            seed,
            params.min_samples_leaf,
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )
    # The regression candidate carries cuML's MSE gain as its exact key
    # (DEVIATION 189), so the conversion is the classification one with
    # `n_classes = 1`: the accumulator loop runs once and the metric is
    # the gain in SCALED units, which is monotone in the label's own units
    # and therefore orders identically.
    clock.tick(ctx, PHASE_SCORE)
    if multi_reg:
        _enqueue_multi_reg_candidates(ctx, ws, dataset, params, n_cells, n_acc_reg)
    elif dataset.weighted:
        ctx.enqueue_function[score_to_candidate_weighted_reg_kernel](
            c_q.unsafe_ptr(),
            c_c.unsafe_ptr(),
            c_m.unsafe_ptr(),
            c_l.unsafe_ptr(),
            c_nu.unsafe_ptr(),
            c_de.unsafe_ptr(),
            c_v.unsafe_ptr(),
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_colids.unsafe_ptr(),
            Int32(n_cells),
            Int32(2),
            params.min_samples_leaf,
            params.split_criterion,
            Int32(k),
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )
    else:
        ctx.enqueue_function[score_to_candidate_kernel](
            c_q.unsafe_ptr(),
            c_c.unsafe_ptr(),
            c_m.unsafe_ptr(),
            c_l.unsafe_ptr(),
            c_nu.unsafe_ptr(),
            c_de.unsafe_ptr(),
            c_v.unsafe_ptr(),
            d_status.unsafe_ptr(),
            d_thresh.unsafe_ptr(),
            d_nleft.unsafe_ptr(),
            d_ntotal.unsafe_ptr(),
            d_accl.unsafe_ptr(),
            d_acct.unsafe_ptr(),
            d_gnum.unsafe_ptr(),
            d_gden.unsafe_ptr(),
            d_colids.unsafe_ptr(),
            Int32(n_cells),
            Int32(1),
            params.min_samples_leaf,
            params.split_criterion,
            Int32(k),
            grid_dim=ceildiv(n_cells, 64),
            block_dim=64,
        )

    # lane w707: the candidates `monotonic_cst` rejects (one length test per batch without it); the accumulator
    # stride is 1, or 2 with row weights (never a multi-output fit: the member refuses the constraint there)
    var mono_acc = Int32(2) if dataset.weighted else Int32(1)
    if len(dataset.mono) == 1:
        _et_mono_filter(ctx, ws, dataset.mono[0], n_cells, Int(k), mono_acc)

    # DEVIATION 470: the reduce cells and the `r_mx` mutexes (over full
    # capacity) were seeded by fused half B above.
    var bpn = ceildiv(Int(k), ET_REDUCE_TPB)
    if bpn < 1 or ET_SPLIT_REDUCE_ONE_BLOCK:
        bpn = 1
    ctx.enqueue_function[split_reduce_kernel[ET_REDUCE_TPB]](
        r_q.unsafe_ptr(),
        r_c.unsafe_ptr(),
        r_m.unsafe_ptr(),
        r_l.unsafe_ptr(),
        r_nu.unsafe_ptr(),
        r_de.unsafe_ptr(),
        r_v.unsafe_ptr(),
        r_mg.unsafe_ptr(),
        r_nw.unsafe_ptr(),
        r_mx.unsafe_ptr(),
        c_q.unsafe_ptr(),
        c_c.unsafe_ptr(),
        c_m.unsafe_ptr(),
        c_l.unsafe_ptr(),
        c_nu.unsafe_ptr(),
        c_de.unsafe_ptr(),
        c_v.unsafe_ptr(),
        d_nb.unsafe_ptr(),
        d_nc.unsafe_ptr(),
        ws.d_tsalt.unsafe_ptr(),
        Int32(bpn),
        grid_dim=(bpn, n_nodes, 1),
        block_dim=(ET_REDUCE_TPB, 1, 1),
    )
    if len(dataset.mono) == 1:
        _et_mono_middles(ctx, ws, dataset.mono[0], n_cells, Int(k), mono_acc)
    # DEVIATION 463: the exact-tie counter, only when the build asks for it.
    comptime if is_defined["MOJOLEARN_ET_TIE_STATS"]():
        ctx.enqueue_function[split_tie_count_kernel](
            ws.d_ties.unsafe_ptr(),
            r_c.unsafe_ptr(),
            r_nu.unsafe_ptr(),
            r_de.unsafe_ptr(),
            r_v.unsafe_ptr(),
            c_nu.unsafe_ptr(),
            c_de.unsafe_ptr(),
            c_v.unsafe_ptr(),
            d_nb.unsafe_ptr(),
            d_nc.unsafe_ptr(),
            Int32(n_nodes),
            grid_dim=ceildiv(n_nodes, 64),
            block_dim=64,
        )
        # cpu4-forest: the tally runs ON THE DEVICE (two integer counters),
        # so no per-node host walk reads the readback; one line per batch.
        var d_tally = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_memset(d_tally, Int32(0))
        ctx.enqueue_function[split_tie_tally_kernel](
            d_tally.unsafe_ptr(),
            r_c.unsafe_ptr(),
            ws.d_ties.unsafe_ptr(),
            Int32(n_nodes),
            grid_dim=ceildiv(n_nodes, 64),
            block_dim=64,
        )
        var h_tally = ctx.enqueue_create_host_buffer[DType.int32](2)
        ctx.enqueue_copy(dst_buf=h_tally, src_buf=d_tally)
        ctx.synchronize()
        print(
            "ET_TIE_STATS batch decided=",
            h_tally.unsafe_ptr()[unsafe_offset=0],
            " tied=",
            h_tally.unsafe_ptr()[unsafe_offset=1],
        )
        _ = d_tally^
        _ = h_tally^

    if dataset.bins_active():
        ctx.enqueue_function[et_code_threshold_kernel](
            r_q.unsafe_ptr(), r_c.unsafe_ptr(), dataset.d_quant.unsafe_ptr(),
            dataset.d_nbins.unsafe_ptr(),
            Int32(n_nodes), grid_dim=ceildiv(n_nodes, 64), block_dim=64,
        )
    # cpu3-trees: the batch's `Split` records are packed ON THE DEVICE
    # (`pack_regression_splits_kernel`: the invalid-candidate metric mask and
    # the pure nodes included)
    # and cross as one block, copied into the host scheduler's list whole.
    if dataset.weighted:
        ctx.enqueue_function[pack_regression_splits_kernel[DType.float32]](
            ws.d_splits.unsafe_ptr().unsafe_bitcast[Split](), r_q.unsafe_ptr(), r_c.unsafe_ptr(), r_m.unsafe_ptr(),
            r_nu.unsafe_ptr(), r_v.unsafe_ptr(), r_l.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), d_row_ids.unsafe_ptr(),
            dataset.d_targets.unsafe_ptr(), dataset.weights_ptr(),
            dataset.n_outputs, Int32(n_nodes), grid_dim=n_nodes, block_dim=ET_PURE_TPB,
        )
    else:
        ctx.enqueue_function[pack_regression_splits_kernel[DType.int32]](
            ws.d_splits.unsafe_ptr().unsafe_bitcast[Split](), r_q.unsafe_ptr(), r_c.unsafe_ptr(), r_m.unsafe_ptr(),
            r_nu.unsafe_ptr(), r_v.unsafe_ptr(), r_l.unsafe_ptr(),
            d_items.unsafe_ptr().unsafe_bitcast[NodeWorkItem](), d_row_ids.unsafe_ptr(),
            dataset.d_labels.unsafe_ptr(), dataset.weights_ptr(),
            dataset.n_outputs, Int32(n_nodes), grid_dim=n_nodes, block_dim=ET_PURE_TPB,
        )


def search_batch_regression[MISSING: Bool = False](
    ctx: DeviceContext,
    mut ws: LevelWorkspace,
    mut dataset: DeviceDataset,
    mut d_row_ids: DeviceBuffer[DType.int32],
    work_items: List[NodeWorkItem],
    k: Int,
    params: DecisionTreeParams,
    n_rows: Int32,
    n_cols: Int32,
    item_trees: List[Int32],
    seed: UInt64,
    use_sampler: Bool,
    host_colids: List[Int32],
    range_only: Bool,
    mut clock: PhaseClock,
) raises -> Tuple[
    List[Split], List[Int32], List[Float32], List[Float32], List[Int32]
]:
    """One batch through the REGRESSION split search.

    DEVIATION 211: `item_trees` is one tree id per work item -- see
    `search_batch`'s docstring; the two twins changed together.

    `search_batch`'s twin, and it exists for the same reason: DEVIATION 205's
    rescue has to run the SAME passes on a sub-batch, and a second copy of the
    launch code would drift. The two are not merged because the score pass is
    genuinely different -- fixed-point sums (DEVIATION 135) against class
    counts, and cuML's MSE gain against Gini (DEVIATION 189) -- and merging
    them would mean a runtime branch inside every launch rather than one
    function per objective, which is how cuML templates it
    (`builder.cuh:142`).
    """
    comptime TPB = DEVICE_TPB
    comptime MAX_ACC = DEVICE_MAX_ACC
    var n_nodes = len(work_items)
    if n_nodes == 0:
        # DEVIATION 466: a best-first cycle can have NOTHING to search --
        # every node popped last cycle had two unexpandable children -- and
        # still have nodes left to pop. An empty batch is a well-formed
        # request for no work, not an error. The depth-wise loop breaks
        # before it can ever ask, so this arm belongs to best-first alone.
        return (
            List[Split](),
            List[Int32](),
            List[Float32](),
            List[Float32](),
            List[Int32](),
        )
    if len(host_colids) != 0:
        raise Error(
            "host_colids: caller-chosen columns were the host rescue walk,"
            " removed (cpu3-trees); pass an empty list"
        )
    # DEVIATION 2020: the search tile is `TPB * SEARCH_ROWS_PER_THREAD`
    # (default 1 = the exact pre-2020 program). The full block, with the
    # bit argument and the required-RED arm, is at the classification
    # twin's call site; the two twins must widen together or the two
    # objectives would launch different grids for the same frontier.
    var plan = build_workload_info(
        work_items, TPB * SEARCH_ROWS_PER_THREAD
    )
    stage_batch(ctx, ws, work_items, item_trees, plan, Int(k))
    search_batch_regression_enqueue[MISSING](
        ctx, ws, dataset, d_row_ids, n_nodes, plan.n_blocks_dimx, Int(k),
        params, n_rows, n_cols, seed, use_sampler, range_only, clock,
    )
    ctx.enqueue_copy(dst_buf=ws.h_nonconst, src_buf=ws.d_nonconst)
    if range_only:
        return (
            List[Split](), List[Int32](), List[Float32](), List[Float32](),
            List[Int32](),
        )
    ctx.enqueue_copy(dst_buf=ws.h_splits, src_buf=ws.d_splits)
    ref o_c = ws.o_c
    ref o_m = ws.o_m
    ctx.enqueue_copy(dst_buf=o_c, src_buf=ws.r_c)
    ctx.enqueue_copy(dst_buf=o_m, src_buf=ws.r_m)
    ctx.synchronize()
    clock.tick(ctx, PHASE_REDUCE)

    # DEVIATION 450: the deferred `h_nonconst` read -- see the twin.
    var any_nonconst = List[Int32](length=n_nodes, fill=Int32(0))
    unsafe_memcpy(
        dest=any_nonconst.unsafe_ptr(),
        src=ws.h_nonconst.unsafe_ptr(),
        count=n_nodes,
    )

    var splits = List[Split](length=n_nodes, fill=Split())
    unsafe_memcpy(
        dest=splits.unsafe_ptr(),
        src=ws.h_splits.unsafe_ptr().unsafe_bitcast[Split](),
        count=n_nodes,
    )

    clock.tick(ctx, PHASE_HOST_SPLITS)
    return (
        splits^,
        any_nonconst^,
        List[Float32](),
        List[Float32](),
        List[Int32](),
    )


def train_regression_device(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    labels_q: List[Int32],
    scale: Float64,
    mut row_ids: List[Int32],
    n_rows: Int32,
    n_cols: Int32,
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
) raises -> TreeMetaDataNode[DType.float32]:
    """One regression tree, uploading the dataset and building the workspace.

    DEVIATION 184's shape, which regression did not have: the upload and the
    workspace belong to the FIT, not to the tree, so `_resident` takes both
    and this two-line wrapper survives for callers that fit a single tree --
    `device_regression_check` is one, and it is untouched by the split.
    An `n_trees`-tree forest through here would upload the same immutable
    matrix `n_trees` times; `fit_regression_device` is the entry point that
    does not.
    """
    if len(x_col_major) != Int(n_rows) * Int(n_cols):
        raise Error("x_col_major must be n_rows * n_cols long, column major")
    if len(labels_q) != Int(n_rows):
        raise Error("labels_q must be n_rows long")
    validity_check(params)
    var dataset = upload_dataset(
        ctx, x_col_major, labels_q, n_rows, n_cols, 1
    )
    return train_regression_device_resident(
        ctx, dataset, scale, row_ids, n_rows, n_cols, params, tree_id,
        seed,
    )


def train_forest_regression_device[MISSING: Bool = False, SET: Bool = False](
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    scale: Float64,
    params: DecisionTreeParams,
    tree_ids: List[Int32],
    seed: UInt64,
    row_slot_cap: Int = FOREST_ROW_SLOT_CAP,
    bootstrap: Bool = False,
    n_sampled_rows: Int32 = 0,
    own_params: List[DecisionTreeParams] = List[DecisionTreeParams](),
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """The shipping entry point: an INERT clock -- see `PhaseClock` and the
    classification twin above. A `-D MOJOLEARN_STAGE_TIMES` build
    enables the clock and prints stage -> seconds at fit end. `bootstrap` /
    `n_sampled_rows` as in the classification twin (DEVIATION 460). MISSING
    (lane w1101b) as the classification twin's, and SET with `own_params`
    (lane w1443)."""
    var clock = PhaseClock(stage_times_enabled())
    var out = train_forest_regression_device_timed[MISSING, SET](
        ctx, dataset, scale, params, tree_ids, seed, row_slot_cap,
        clock, bootstrap, n_sampled_rows, own_params,
    )
    # DEVIATION 2002: same dead-device canary as the classification twin
    # directly above -- see that banner and `xtrees/common/device_liveness.mojo`.
    assert_device_alive(ctx, "extratrees regression forest fit")
    print_stage_times(clock, "extratrees regression forest fit")
    return out^


def train_forest_regression_device_timed[MISSING: Bool = False, SET: Bool = False](
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    scale: Float64,
    params: DecisionTreeParams,
    tree_ids: List[Int32],
    seed: UInt64,
    row_slot_cap: Int,
    mut clock: PhaseClock,
    bootstrap: Bool = False,
    n_sampled_rows: Int32 = 0,
    own_params: List[DecisionTreeParams] = List[DecisionTreeParams](),
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """`train_forest_classification_device`'s regression twin: the SAME
    merged-frontier forest loop (DEVIATION 211 -- read that block; it is not
    repeated here) with `search_batch_regression` in place of `search_batch`,
    the two kernels instantiated for `CLASSIFICATION = False`, and the leaf
    pass rescaling by `1 / scale` (deviation 179). The twins are not merged
    for `search_batch`'s own reason: the objectives are genuinely different
    functions, which is how cuML templates its builder (`builder.cuh:142`).

    `dataset.d_labels` holds labels ALREADY QUANTIZED by
    `fixed_point.choose_scale` / `quantize` (deviation 135); the scale is the
    forest's, chosen from the whole dataset, so every tree shares it and the
    resident labels serve every slot of the merged batch.

    One departure from the old one-tree body, recorded: the partition's
    splits now go through the WORKSPACE's `d_splits`/`h_splits` staging, as
    classification's always did, instead of allocating fresh buffers every
    level -- deviation 202's rule applied to the last per-level allocation
    this file still had.
    """
    var n_rows = dataset.n_rows
    var n_cols = dataset.n_cols
    validity_check(params)

    comptime TPB = DEVICE_TPB

    # --- identity trace -- NO REFERENCE FILE; see the classification twin --------
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("extratrees.regression.forest n_rows=")
            + String(n_rows)
            + " n_cols="
            + String(n_cols)
            + " n_trees="
            + String(len(tree_ids))
            + " seed="
            + String(seed)
        )
        # The post-quantize boundary: regression labels arrive ALREADY
        # fixed-point quantized (deviation 135), so the resident quantized
        # labels plus the forest's scale ARE this fit's binning output.
        trace.record_device(ctx, "dataset.data", dataset.d_data)
        trace.record_device(
            ctx, "dataset.labels.quantized", dataset.d_labels
        )
        # The scale, by its BITS (rule 1: never decimal text).
        var sc = List[Float64]()
        sc.append(scale)
        trace.record_host("dataset.scale", sc.unsafe_ptr(), 1)
        _ = sc^

    var k = n_sampled_cols_for(params, n_cols)
    # DEVIATION 466: the growth mode, read ONCE per fit. Every branch on it
    # below is `if bestfirst:` with the depth-wise arm textually unchanged,
    # so a fit that did not ask for best-first executes the same statements
    # in the same order as it did before this mode existed.
    var bestfirst = params.max_leaf_nodes != -1
    if bestfirst and params.max_batch_size < 2:
        # DEVIATION 469's one hard edge, refused BY NAME rather than
        # silently overrunning the workspace. A best-first cycle searches
        # the TWO children of each expanded node, so the narrowest batch the
        # mode can run in is two; the group clamp below can cap `g` at one
        # tree but it cannot cap it below that. `max_batch_size` defaults to
        # 4096 and is a scheduling parameter, so this is reachable only by a
        # caller who set it to 1 on purpose.
        raise Error(
            "max_leaf_nodes needs max_batch_size >= 2: a best-first cycle"
            " searches both children of the node it expands, and a batch of"
            " one cannot hold them. Got max_batch_size "
            + String(params.max_batch_size)
        )
    var out = List[TreeMetaDataNode[DType.float32]]()
    # `row_slot_cap` defaults to FOREST_ROW_SLOT_CAP; the batched check
    # passes a tiny cap to REACH the multi-group path at fixture sizes.
    # DEVIATION 460: the per-tree row SLOT is `n_sampled_rows` wide --
    # `selected_rows.size()` in `get_row_sample` -- which is `n_rows` unless
    # the caller bootstraps with sklearn's `max_samples`. The dataset stays
    # `n_rows` (M) wide; a slot's entries INDEX it.
    var slot_rows = n_rows
    if bootstrap:
        if n_sampled_rows > 0:
            slot_rows = n_sampled_rows
    elif n_sampled_rows != 0 and n_sampled_rows != n_rows:
        raise Error(
            "n_sampled_rows="
            + String(n_sampled_rows)
            + " without bootstrap: without bootstrap every tree sees all"
            " n_rows rows; pass bootstrap=True or max_samples=None"
        )
    var group_cap = et_group_cap(ctx, params, slot_rows, len(tree_ids), row_slot_cap, bestfirst, trace.enabled)
    clock.mark(ctx)

    var gi = 0
    var first = 0
    while first < len(tree_ids):
        var g = len(tree_ids) - first
        if g > group_cap:
            g = group_cap
        var total_rows = g * Int(slot_rows)

        var d_row_ids = ctx.enqueue_create_buffer[DType.int32](total_rows)
        # DEVIATION 460: identity permutation or bootstrap sample per slot,
        # exactly as the classification twin.
        fill_row_slots(
            ctx, d_row_ids, g, slot_rows, n_rows, bootstrap, tree_ids,
            first, seed,
        )
        if trace.enabled and bootstrap:
            trace.record_device(
                ctx, String("g") + String(gi) + ".bootstrap.rowids", d_row_ids
            )

        dataset.ensure_row_major(ctx, Int(k))
        comptime if ET_RANGE_TILED and ET_SCORE_TILED:
            # lane sk-final: a weighted fit's score pass reads raw X, so its
            # ranges must be raw too (no binned codes)
            # (audit trees-multi2: so is a multi-output regressor's, whose score pass is the raw-X body)
            if dataset.has_rm and not dataset.weighted and dataset.n_outputs <= Int32(1):
                comptime if not MISSING:  # (lane w1101b) a NaN has no code: a fit with missing values reads raw X
                    dataset.ensure_binned(ctx)
        # audit trees-multi2: a multi-output regressor's cell holds one label sum per target (+ the weight units)
        var reg_slots = Int32(2) if dataset.weighted else Int32(1)  # lane sk-final: (Z, W) slots
        if dataset.n_outputs > Int32(1):
            reg_slots = dataset.n_outputs + (Int32(1) if dataset.weighted else Int32(0))
        var ws = make_level_workspace(
            ctx,
            Int(params.max_batch_size),
            Int32(total_rows),
            n_cols,
            reg_slots,
            Int(k),
            TPB,
        )

        # cpu4-forest: THE LEVEL LOOP ON THE DEVICE (`EtDeviceLoop`, see the
        # block comment above it). The group's queue, retry list, rescue
        # merge, push and (best-first) frontiers live on the device; the
        # host enqueues `ET_LOOP_K` batches per drain and reads one header.
        var f_cap = 0
        if bestfirst:
            f_cap = et_bf_frontier_cap(params, slot_rows)
        # The device loop runs for best-first growth; the depth-wise group
        # runs the HOST queues (`_et_run_depthwise_host`) and keeps a one-slot
        # stub loop that it never drives.
        var use_lp = bestfirst
        var lp = EtDeviceLoop(
            ctx,
            g if use_lp else 1,
            Int(params.max_batch_size) if use_lp else 1,
            f_cap,
        )
        var queues = List[NodeQueue[DType.float32]]()
        var d_mismatch = ctx.enqueue_create_buffer[DType.int32](1)
        if use_lp:
            lp.init_roots(
                ctx,
                tree_ids,
                first,
                slot_rows,
                et_root_expandable(params, slot_rows),
            )
            if len(dataset.mono) == 1:  # lane w707
                lp.start_mono(ctx)
        else:
            for s in range(g):  # driver-loop: over the group's tree slots, one queue each
                var base = Int32(s) * slot_rows
                queues.append(
                    NodeQueue[DType.float32](
                        own_params[first + s] if SET else params, slot_rows, Int32(1), tree_ids[first + s], base
                    )
                )
            ctx.enqueue_memset(d_mismatch, Int32(0))
        clock.tick(ctx, PHASE_SETUP)
        var cyc: Int
        if bestfirst:
            cyc = _et_run_bestfirst[False, MISSING](
                ctx, lp, ws, dataset, d_row_ids, params, Int(k), Int32(1),
                n_rows, n_cols, seed, slot_rows, clock, trace,
                gi,
            )
        else:
            cyc = _et_run_depthwise_host[False, MISSING](
                ctx, queues, ws, dataset, d_row_ids, d_mismatch, params,
                Int(k), Int32(1), n_rows, n_cols, seed, tree_ids,
                first, clock, trace, gi,
            )

        # --- the LEAF VALUES, ONE launch for the whole group --------------
        # `SetLeafPredictions` (`builder.cuh:556-599`), DEVIATION 214: the
        # group's trees concatenated, one allocation set, one launch. The
        # concatenation is built ON THE DEVICE now (`etl_scatter_kernel`:
        # each tree's nodes in local-id order, its ranges beside them), and
        # the model comes back once (`download_trees`).
        var k_out = 1
        if dataset.n_outputs > Int32(1):
            k_out = Int(dataset.n_outputs)  # audit trees-multi2: one leaf value per target
        var total_nodes = (
            lp.word(ETL_H_NODES) if use_lp else _et_host_total_nodes(queues)
        )
        var n_alloc = total_nodes if total_nodes > 0 else 1
        var d_nodes = ctx.enqueue_create_buffer[DType.uint8](
            n_alloc * size_of[SparseTreeNode[DType.float32]]()
        )
        var d_ranges = ctx.enqueue_create_buffer[DType.uint8](
            n_alloc * size_of[InstanceRange]()
        )
        var d_leaves = ctx.enqueue_create_buffer[DType.float32](
            n_alloc * k_out
        )
        var d_visit = ctx.enqueue_create_buffer[DType.int32](n_alloc)
        # (w570) a single-output leaf's label sum q and second moment z, two int64 words a node (`_leaf_single_body`;
        # z is a sum of q^2 and does not fit the node range's int32 words). (lane w702) A multi-output group's are the
        # same two words a target (`_leaf_multi_reg_body`; k_out targets, 1 for a single output): the largest word
        # written is 2 * ((n_alloc - 1) * k_out + k_out - 1) + 1 = 2 * n_alloc * k_out - 1
        var take_moments = total_nodes > 0
        var d_moments = ctx.enqueue_create_buffer[DType.int64](2 * n_alloc * k_out)
        if use_lp:
            lp.enqueue_scatter(ctx, d_nodes, d_ranges, total_nodes)
        else:
            _et_host_upload_nodes(ctx, queues, d_nodes, d_ranges, total_nodes)
        # `builder.cuh:582` memsets the leaf array before the launch, and an
        # internal node's ZERO IS ITS VALUE. DEVIATION 471: `zero_fill=True`
        # folds that memset and `d_visit`'s into the launch itself -- the
        # block-exclusive-ownership argument is at the classification twin.
        if dataset.weighted:
            # A fit with row weights: the weighted kernels also store THE
            # LEAVES' WEIGHT UNITS (one int32 a node, `d_units`; the
            # classification twin has the note); they come back in the drain
            # the download synchronizes and each tree takes its span. One test
            # per group for every other fit, whose statements are the `else`.
            var d_units = ctx.enqueue_create_buffer[DType.int32](n_alloc)
            var h_units = ctx.enqueue_create_host_buffer[DType.int32](n_alloc)
            if dataset.n_outputs > Int32(1):
                # audit trees-multi2: a multi-output regressor's leaf, one mean per target, each at its own leaf
                # scale (`dataset.d_tscales`)
                ctx.enqueue_function[leaf_multi_reg_weighted_kernel[TPB, zero_fill=True]](
                    d_leaves.unsafe_ptr(), d_visit.unsafe_ptr(),
                    d_nodes.unsafe_ptr().unsafe_bitcast[SparseTreeNode[DType.float32]](),
                    d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](), d_row_ids.unsafe_ptr(),
                    dataset.d_labels.unsafe_ptr(), Int32(k_out), dataset.weights_ptr(),
                    dataset.d_tscales.unsafe_ptr(), d_units.unsafe_ptr(), d_moments.unsafe_ptr(),
                    grid_dim=(total_nodes, 1, 1), block_dim=(TPB, 1, 1),
                )
            else:
                # lane sk-final: the weighted mean Z / W; `scale` is the
                # label-to-weight scale ratio (`weighted_label_scale_ratio`)
                ctx.enqueue_function[
                    leaf_weighted_reg_kernel[TPB, LEAF_MAX_OUT_DEFAULT, zero_fill=True]
                ](
                    d_leaves.unsafe_ptr(),
                    d_visit.unsafe_ptr(),
                    d_nodes.unsafe_ptr().unsafe_bitcast[
                        SparseTreeNode[DType.float32]
                    ](),
                    d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](),
                    d_row_ids.unsafe_ptr(),
                    dataset.d_labels.unsafe_ptr(),
                    Int32(k_out),
                    Float32(1.0 / scale),
                    dataset.weights_ptr(),
                    d_units.unsafe_ptr(),
                    d_moments.unsafe_ptr(),
                    grid_dim=(total_nodes, 1, 1),
                    block_dim=(TPB, 1, 1),
                )
            if total_nodes > 0:
                ctx.enqueue_copy(dst_buf=h_units, src_buf=d_units)
            # (lane w520-s4a) the leaves' [q, z] (`_leaf_single_body`), back in this drain
            var h_moments = Optional[HostBuffer[DType.int64]]()  # (w570a) None unless the moments are taken
            if take_moments:
                var hm = ctx.enqueue_create_host_buffer[DType.int64](2 * n_alloc * k_out)
                ctx.enqueue_copy(dst_buf=hm, src_buf=d_moments)
                h_moments = Optional(hm^)
            if len(dataset.mono) == 1:  # lane w707: the leaves clipped
                _et_mono_finish(
                    ctx, dataset.mono[0], lp, use_lp, d_nodes, d_leaves,
                    total_nodes, k_out,
                )
            if use_lp:
                lp.download_trees(
                    ctx, d_nodes, d_leaves, total_nodes, k_out, tree_ids,
                    first, out,
                )
            else:
                _et_host_download_trees(
                    ctx, queues, d_leaves, total_nodes, k_out, out
                )
            _et_take_leaf_units(h_units, out, g, Float32(dataset.weight_scale))
            if take_moments and dataset.n_outputs > Int32(1):
                _et_take_target_moments(h_moments.value(), out, g, dataset.target_scales)  # (lane w702)
            elif take_moments:
                _et_take_leaf_moments(h_moments.value(), out, g, Float32(scale * Float64(dataset.weight_scale)
                                      if dataset.weighted else scale), Float32(dataset.weight_scale)
                                      if dataset.weighted else Float32(0))
            _ = h_moments^
            _ = d_units^
            _ = h_units^
        else:
            if dataset.n_outputs > Int32(1):
                # audit trees-multi2: a multi-output regressor's leaf, one mean per target, each at its own leaf
                # scale (`dataset.d_tscales`); one compare per group for every other fit
                ctx.enqueue_function[leaf_multi_reg_kernel[TPB, zero_fill=True]](
                    d_leaves.unsafe_ptr(), d_visit.unsafe_ptr(),
                    d_nodes.unsafe_ptr().unsafe_bitcast[SparseTreeNode[DType.float32]](),
                    d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](), d_row_ids.unsafe_ptr(),
                    dataset.d_labels.unsafe_ptr(), Int32(k_out), dataset.weights_ptr(),
                    dataset.d_tscales.unsafe_ptr(), d_moments.unsafe_ptr(),
                    grid_dim=(total_nodes, 1, 1), block_dim=(TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[
                    leaf_kernel[TPB, LEAF_MAX_OUT_DEFAULT, False, zero_fill=True]
                ](
                    d_leaves.unsafe_ptr(),
                    d_visit.unsafe_ptr(),
                    d_nodes.unsafe_ptr().unsafe_bitcast[
                        SparseTreeNode[DType.float32]
                    ](),
                    d_ranges.unsafe_ptr().unsafe_bitcast[InstanceRange](),
                    d_row_ids.unsafe_ptr(),
                    dataset.d_labels.unsafe_ptr(),
                    Int32(k_out),
                    # `inv_scale` puts the fixed-point mean back into the
                    # label's own units -- DEVIATION 179.
                    Float32(1.0 / scale),
                    d_moments.unsafe_ptr(),
                    grid_dim=(total_nodes, 1, 1),
                    block_dim=(TPB, 1, 1),
                )
            # (lane w520-s4a) the leaves' [q, z] (`_leaf_single_body`), back in this drain
            var h_moments = Optional[HostBuffer[DType.int64]]()  # (w570a) None unless the moments are taken
            if take_moments:
                var hm = ctx.enqueue_create_host_buffer[DType.int64](2 * n_alloc * k_out)
                ctx.enqueue_copy(dst_buf=hm, src_buf=d_moments)
                h_moments = Optional(hm^)
            if len(dataset.mono) == 1:  # lane w707: the leaves clipped
                _et_mono_finish(
                    ctx, dataset.mono[0], lp, use_lp, d_nodes, d_leaves,
                    total_nodes, k_out,
                )
            if use_lp:
                lp.download_trees(
                    ctx, d_nodes, d_leaves, total_nodes, k_out, tree_ids,
                    first, out,
                )
            else:
                _et_host_download_trees(
                    ctx, queues, d_leaves, total_nodes, k_out, out
                )
            if take_moments and dataset.n_outputs > Int32(1):
                _et_take_target_moments(h_moments.value(), out, g, dataset.target_scales)  # (lane w702)
            elif take_moments:
                _et_take_leaf_moments(h_moments.value(), out, g, Float32(scale * Float64(dataset.weight_scale)
                                      if dataset.weighted else scale), Float32(dataset.weight_scale)
                                      if dataset.weighted else Float32(0))
            _ = h_moments^
        _ = d_moments^
        comptime if MISSING:
            # (lane w1101b) the group's stored sides: one launch over its nodes, one drain, a fit with a NaN only
            _et_take_missing_sides(ctx, dataset, d_nodes, d_ranges, d_row_ids, total_nodes, out, g, seed)
        if trace.enabled:
            # The leaf pass's output for the whole group: the values the
            # model returns, still concatenated across the group's trees.
            trace.record_device(
                ctx, String("g") + String(gi) + ".leaves", d_leaves
            )
        clock.tick(ctx, PHASE_LEAF)
        # DEVIATION 2663's measurement define: what the group's level loop
        # did, from the device header's tallies.
        comptime if is_defined["MOJOLEARN_ET_CYCLE_STATS"]():
            if use_lp:
                print(
                    "ET_CYCLE_STATS group=", gi, " trees=", g, " cycles=",
                    cyc,
                    " nodes=", lp.word(ETL_H_STAT_NODES),
                    " survey_nodes=", lp.word(ETL_H_STAT_RETRY),
                    " rescued=", lp.word(ETL_H_STAT_RESCUED),
                    " max_batch=", params.max_batch_size,
                )
            else:
                print(
                    "ET_CYCLE_STATS group=", gi, " trees=", g, " cycles=",
                    cyc, " host_queue=1 max_batch=", params.max_batch_size,
                )
        else:
            _ = cyc
        # Mojo frees a buffer at its LAST USE; these must outlive every
        # launch that read them, and `download_trees` synchronized.
        _ = d_nodes^
        _ = d_ranges^
        _ = d_leaves^
        _ = d_visit^
        _ = lp^
        _ = queues^
        _ = d_mismatch^
        _ = d_row_ids^
        _ = ws^
        gi += 1
        first += g

    return out^


def train_regression_device_resident(
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    scale: Float64,
    mut row_ids: List[Int32],
    n_rows: Int32,
    n_cols: Int32,
    params: DecisionTreeParams,
    tree_id: Int32,
    seed: UInt64,
) raises -> TreeMetaDataNode[DType.float32]:
    """One regression ExtraTree: a ONE-TREE call of
    `train_forest_regression_device`, which owns the only copy of the loop
    (DEVIATION 211). The old per-call `LevelWorkspace` argument is gone --
    the forest trainer builds its own, once per group -- and `row_ids` is
    deviation 185's vacuous `mut`, kept so the two arms stay the same loop.
    """
    _ = row_ids
    if dataset.n_rows != n_rows or dataset.n_cols != n_cols:
        raise Error(
            "train_regression_device_resident: the dataset on the device is "
            + String(dataset.n_rows)
            + "x"
            + String(dataset.n_cols)
            + " but the caller says "
            + String(n_rows)
            + "x"
            + String(n_cols)
        )
    var ids = List[Int32]()
    ids.append(tree_id)
    var trees = train_forest_regression_device(
        ctx, dataset, scale, params, ids, seed
    )
    return trees[0].copy()


# TOMBSTONE: MOJOLEARN_ET_TPB_256 (DROPPED-slower) deleted 2026-10-03 by 4a78e109a; code recoverable at 4a78e109a^.
# Restore: git apply experiments/removed/MOJOLEARN_ET_TPB_256.patch; record in docs/TOMBSTONES.md.
