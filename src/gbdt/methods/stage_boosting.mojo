# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STAGE DRIVER (lane w707): scikit-learn's GradientBoosting stages where they do what the learner's ordinary loop
(gbdt/methods/doc_parallel_boosting.mojo `fit_with_test`) does not. `gbdt/train.mojo` calls it once per fit, in place
of that loop, for a fit whose `GbdtStageOptions.staged()` is True; no other fit reaches this file.

- `ccp_alpha`: each tree pruned before its leaves are estimated and applied.
- `bag_gain`, `leaf_fraction`: the split bound and the child bound per unit of the tree's own (bootstrapped) weight.
- `drawn_rows`: min_data_in_leaf counts a node's drawn rows (kernel/drawn_rows.mojo), the root's here, the others' in
  the search (NS_VARIANT_DRAWN).
- `class_trees`: one tree per class per stage for a MultiClass fit (gbdt/methods/stage_tree_body.mojo, the module
  note), every class tree of a stage on the stage's one bootstrap draw, as scikit-learn's sample mask. The scores are
  scikit-learn's own (lane w1067): one column a class, none held at 0, the starts centred; a class tree adds to its own
  column and to no other (one column's adds a tree, where the form that held the last class at 0 added classes - 1);
  the loss curve is the learner's Logloss value over each row's own-class margin at target 1 (`stage_own_margin`: the
  same multinomial loss; one row-a-thread launch and the Logloss value launch, where the learner's MultiClass kernel
  also wrote classes - 1 gradient planes nobody read).
- subsample < 1 (lane w1067; audit w1049a did it for the Huber loss): every loss estimates its leaves from the rows of
  the tree's own sample, as scikit-learn's `_update_terminal_regions` masks them: the weight plane the bootstrap left
  (a row's weight times its draw) is the leaf estimate's weights. The loss curve is each stage's over the rows it drew
  (audit w1067a: scikit-learn's train_score_), read by the launch that gave the loss before (the gradient's, or a class
  or Huber fit's own) from the same plane before the next stage overwrites it. Paid by a fit with subsample < 1 only:
  one copy of the weight plane a tree.

WHY A LOOP OF ITS OWN: the ordinary loop pays nothing for these options, not a test per tree. Everything a stage
computes is the learner's: the gradient launches, the bootstrap, `fit_non_symmetric_tree_selected`, the device leaf
partitioner, `_estimate_and_apply`, the non-symmetric apply, the held-out arm and the detector. Its own launches are the
class margins and the class targets (one row and class a thread), the rows' own-class margins (one row a thread) and
the leaf sums the pruning reads. Depthwise and Lossguide trees, numeric columns, one permutation. The host twin:
gbdt/host/gbdt_oracle_stages.mojo.

THE CLASS TREES OF A STAGE are built one after another, as they were: each tree's search is the learner's whole
non-symmetric driver with its own histograms, partitions and drains, and no launch of it is shared between two trees
today. The stage's shared launches (the margins of every class, the class targets, the loss) are one launch for all
classes.

THE HOST SIDE OF THE LOOP is model structure: the options, each tree's nodes and leaf values, the pruning of one tree's
nodes. Every drain beyond the ordinary loop's: one a tree for the tree's weight under those two, one a tree for the leaf
sums under `ccp_alpha`, one a class tree for its add to the class scores."""
from max.gpu import block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from xtrees.common.device_liveness import DEAD_DEVICE_POISON
from core.device_plan import DevicePlan
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.identity_trace import IdentityTrace
from gbdt.data.permutation import TRandom
from gbdt.device_units import device_multiprocessor_count
from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout, build_layout
from gbdt.gpu_data.feature_sampling import FeatureProjectionWorkspace, sample_tree_folds
from gbdt.gpu_data.gpu_structures import TTreeNode
from gbdt.gpu_util.kernel.bootstrap import (
    BOOTSTRAP_KERNEL_BERNOULLI,
    bootstrap_grid_blocks,
    create_bootstrap_seeds,
    launch_bootstrap,
    launch_bootstrap_skip,
)
from gbdt.gpu_util.kernel.fill import launch_make_sequence
from gbdt.gpu_util.kernel.partition_stats_gather import compute_partition_stats_gather
from gbdt.gpu_util.partitions_reduce import partition_stats_chunks
from gbdt.methods.cursor_rescale import rescaled_leaf
from gbdt.methods.doc_parallel_boosting import (
    FitResult,
    TEstimationWorkspace,
    TestArm,
    WarmStart,
    _apply_last_tree_to_test,
    _estimate_and_apply,
    _test_loss,
    _tree_tag,
    predict,
    seed_cursor,
    warm_test_cursor,
)
from gbdt.methods.greedy_subsets_searcher.depthwise_stage_times import StageTimes
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import TTreeWorkspace
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper_depthwise import (
    IDN_NS_SCALE_DEVICE,
    TDepthwiseWorkspace,
    fit_non_symmetric_tree_selected,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_2_one_byte_base import HIST2_SMEM_MODE
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TSplitConstraints,
    TTreeStructureSearcherOptions,
    ns_variant_for,
)
from gbdt.methods.leaves_estimation.constrained_walk import LeafValueConstraints
from gbdt.methods.leaves_estimation.doc_parallel_leaves_estimator import DeviceLeafPartitioner, LeafPartition
from gbdt.metrics.percentile_body import leaf_is_solved
from gbdt.options.split_constraints_admission import check_split_constraints_fit, split_constraints_rows_rule
from gbdt.methods.stage_tree_body import (
    STAGE_OWN_CLASS_BORDER,
    stage_abs_residual,
    stage_bag_losses,
    stage_child_bound,
    stage_class_leaves,
    stage_class_margin,
    stage_class_rate,
    stage_class_target,
    stage_constraints_check,
    stage_huber_leaf,
    stage_own_margin,
    stage_prune,
    stage_split_bound,
)
from gbdt.methods.tree_ctr_search import TreeCtrFit
from gbdt.methods.stage_score_device import StageScoreDevice  # (lane w1068) a scorer in place of the loss
from gbdt.stage_scorer import StageScorer, stage_scorer_route
from gbdt.methods.greedy_subsets_searcher.kernel.drawn_rows import TDrawnRows
from gbdt.metrics.optimal_const_device import (
    BfaScratch, class_starts_device, optimum_const_approx_device, percentile_lower_device,
)
from gbdt.models.add_non_symmetric_tree_doc_parallel import (
    add_non_symmetric_tree_to_cursor,
    compute_non_symmetric_bins_for_model,
)
from gbdt.models.non_symmetric_tree import TNonSymmetricTree
from gbdt.models.oblivious_model import BIN_SPLIT_TAKE_GREATER, TAdditiveModel
from gbdt.options.catboost_options import (
    GROW_DEPTHWISE, GROW_LOSSGUIDE, LEAF_ESTIMATION_GRADIENT, grows_leaf_by_leaf, is_second_order_score_function,
    pinned_max_leaves,
)
from gbdt.options.stage_options import GBDT_NO_SPLIT_GAIN, GbdtStageOptions
from gbdt.overfitting_detector.overfitting_detector import OD_NONE, make_overfitting_detector
from gbdt.targets.kernel.pointwise_targets import (
    MSE_BLOCK_SIZE,
    OBJECTIVE_HUBER,
    OBJECTIVE_LOGLOSS,
    OBJECTIVE_MAE,
    OBJECTIVE_MULTICLASS,
    deterministic_sum_lanes_kernel,
    launch_approximate,
)

comptime _STAGE_BLOCK = 256
comptime _STAGE_MAX_BLOCKS = 65535


def stage_margins_kernel(
    raw: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    classes_in: Int32,
    margins: MutPointer[Float32, MutAnyOrigin],
):
    """`margins[k * n + r]` = class k's margin of row r (`stage_class_margin`), one (class, row) a thread,
    grid-stride. The largest index written is classes * n - 1."""
    var n = Int(n_rows_in)
    var classes = Int(classes_in)
    var i = Int(block_idx.x) * _STAGE_BLOCK + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * _STAGE_BLOCK
    while i < n * classes:
        var k = i // n
        margins.unsafe_store(i, stage_class_margin(raw, n, i - k * n, classes, k))
        i += stride


def stage_targets_kernel(
    codes: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    classes_in: Int32,
    targets: MutPointer[Float32, MutAnyOrigin],
):
    """`targets[k * n + r]` = 1 where row r is of class k, else 0 (`stage_class_target`), one (class, row) a thread,
    grid-stride. The largest index written is classes * n - 1."""
    var n = Int(n_rows_in)
    var classes = Int(classes_in)
    var i = Int(block_idx.x) * _STAGE_BLOCK + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * _STAGE_BLOCK
    while i < n * classes:
        var k = i // n
        targets.unsafe_store(i, stage_class_target(codes.unsafe_load(i - k * n), k))
        i += stride


def stage_own_margins_kernel(
    raw: MutPointer[Float32, MutAnyOrigin],
    codes: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    classes_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """(lane w1067) `dst[r]` = the margin of row r's own class over the `classes` score planes `raw[c * n + r]`
    (`stage_own_margin`), one row a thread, grid-stride. The largest index written is n - 1. Launched once a stage (and
    once a stage over the held-out rows) by a fit of one tree per class only."""
    var n = Int(n_rows_in)
    var classes = Int(classes_in)
    var i = Int(block_idx.x) * _STAGE_BLOCK + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * _STAGE_BLOCK
    while i < n:
        dst.unsafe_store(i, stage_own_margin(raw, n, i, classes, codes.unsafe_load(i)))
        i += stride


def stage_abs_residual_kernel(
    targets: MutPointer[Float32, MutAnyOrigin],
    scores: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """(lane w1049) `dst[r]` = row r's absolute residual (`stage_abs_residual`), one row a thread, grid-stride. The
    largest index written is n - 1. Launched by a Huber fit's stages only."""
    var n = Int(n_rows_in)
    var i = Int(block_idx.x) * _STAGE_BLOCK + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * _STAGE_BLOCK
    while i < n:
        dst.unsafe_store(i, stage_abs_residual(targets.unsafe_load(i), scores.unsafe_load(i)))
        i += stride


def _stage_blocks(cells: Int) -> Int:
    return max(1, min((cells + _STAGE_BLOCK - 1) // _STAGE_BLOCK, _STAGE_MAX_BLOCKS))


struct _LeafSums(Movable):
    """The buffers of one tree's leaf sums under ccp_alpha, made once per fit for `leaves` leaves."""

    var plain: DeviceBuffer[DType.float32]  # the bootstrapped planes in row order, 2 n words
    var ids: DeviceBuffer[DType.uint32]
    var offsets: DeviceBuffer[DType.uint32]
    var sizes: DeviceBuffer[DType.uint32]
    var partials: DeviceBuffer[DType.float32]  # leaves x 2 planes x chunks
    var sums: DeviceBuffer[DType.float32]  # leaves x 2
    var h_ids: HostBuffer[DType.uint32]
    var h_offsets: HostBuffer[DType.uint32]
    var h_sizes: HostBuffer[DType.uint32]
    var h_sums: HostBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, n_rows: Int, leaves: Int, sm: Int) raises:
        self.plain = ctx.enqueue_create_buffer[DType.float32](2 * n_rows)
        self.ids = ctx.enqueue_create_buffer[DType.uint32](leaves)
        self.offsets = ctx.enqueue_create_buffer[DType.uint32](leaves)
        self.sizes = ctx.enqueue_create_buffer[DType.uint32](leaves)
        self.partials = ctx.enqueue_create_buffer[DType.float32](leaves * 2 * partition_stats_chunks(sm, 2))
        self.sums = ctx.enqueue_create_buffer[DType.float32](leaves * 2)
        self.h_ids = ctx.enqueue_create_host_buffer[DType.uint32](leaves)
        self.h_offsets = ctx.enqueue_create_host_buffer[DType.uint32](leaves)
        self.h_sizes = ctx.enqueue_create_host_buffer[DType.uint32](leaves)
        self.h_sums = ctx.enqueue_create_host_buffer[DType.float32](leaves * 2)
        ctx.synchronize()

    def of(mut self, ctx: DeviceContext, n_rows: Int, mut part: LeafPartition, sm: Int) raises -> List[Float32]:
        """[summed weight, summed weighted gradient] of every leaf of `part` over `plain`; one drain."""
        var n = len(part.sizes)
        for i in range(n):  # small-loop(one tree's leaves: their ranges)
            self.h_ids.unsafe_ptr().unsafe_store(i, UInt32(i))
            self.h_offsets.unsafe_ptr().unsafe_store(i, UInt32(part.offsets[i]))
            self.h_sizes.unsafe_ptr().unsafe_store(i, UInt32(part.sizes[i]))
        ctx.enqueue_copy(dst_buf=self.ids, src_ptr=self.h_ids.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.offsets, src_ptr=self.h_offsets.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.sizes, src_ptr=self.h_sizes.unsafe_ptr())
        compute_partition_stats_gather(
            ctx, n, n_rows, 2, n_rows, self.ids, self.offsets, self.sizes, self.plain, part.row_index, self.partials,
            self.sums, sm_count=sm,
        )
        ctx.enqueue_copy(dst_ptr=self.h_sums.unsafe_ptr(), src_buf=self.sums)
        ctx.synchronize()
        var sums = List[Float32](capacity=2 * n)
        for i in range(2 * n):  # small-loop(one tree's leaves: two words each)
            sums.append(self.h_sums.unsafe_ptr().unsafe_load(i))
        return sums^


def _prune_tree(mut tree: TNonSymmetricTree, sums: List[Float32], alpha: Float64) raises -> Bool:
    """`stage_prune` over the device tree's node records; True when the tree changed."""
    var feature = List[Int]()
    var bin = List[Int]()
    var left = List[Int]()
    var right = List[Int]()
    for i in range(len(tree.model_structure.nodes)):  # small-loop(one tree's nodes)
        ref node = tree.model_structure.nodes[i]
        feature.append(Int(node.feature_id))
        bin.append(Int(node.bin))
        left.append(Int(node.left_subtree))
        right.append(Int(node.right_subtree))
    var weights = tree.leaf_weights.copy()
    if not stage_prune(feature, bin, left, right, weights, sums, alpha):
        return False
    tree.model_structure.nodes.clear()
    tree.model_structure.split_types.clear()
    for i in range(len(feature)):  # small-loop(the pruned tree's nodes)
        tree.model_structure.nodes.append(
            TTreeNode(UInt16(feature[i]), UInt16(bin[i]), UInt32(left[i]), UInt32(right[i]))
        )
        tree.model_structure.split_types.append(Int32(BIN_SPLIT_TAKE_GREATER))
    tree.leaf_weights = weights^
    return True


def _class_test_loss(
    ctx: DeviceContext, mut test: TestArm, classes: Int, mut own: DeviceBuffer[DType.float32], alpha: Float32,
) raises -> Float64:
    """(lane w1067) The held-out multinomial loss of a fit of one tree per class, over the arm's `classes` score
    planes: the training loss's own statements (`stage_own_margins_kernel`, then the Logloss value at target 1 and the
    lane fold), divided by the held-out weight as `_test_loss` divides. One drain, as `_test_loss`'s. `own`: one word a
    held-out row."""
    var n = test.n_rows
    var blocks = (n + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    ctx.enqueue_function[stage_own_margins_kernel](
        test.cursor.unsafe_ptr(), test.targets.unsafe_ptr(), Int32(n), Int32(classes), own.unsafe_ptr(),
        grid_dim=_stage_blocks(n), block_dim=_STAGE_BLOCK,
    )
    launch_approximate[False](
        ctx, OBJECTIVE_LOGLOSS, test.targets, test.weights, Int32(n), own,
        Int32(1) if test.weighted else Int32(0), alpha, Float32(STAGE_OWN_CLASS_BORDER), test.stats, test.fv_part,
        Int32(1), test.mag_dummy, Int32(0), blocks,
    )
    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
        test.fv_part.unsafe_ptr(), Int32(blocks), test.fv.unsafe_ptr(), grid_dim=1, block_dim=256,
    )
    ctx.enqueue_copy(dst_ptr=test.h_fv.unsafe_ptr(), src_buf=test.fv)
    ctx.synchronize()
    return -Float64(test.h_fv.unsafe_ptr().unsafe_load(0)) / test.loss_weight


def fit_stage_trees[count_drawn: Bool, scored: Bool = False](
    mut model: TAdditiveModel,
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    options: GbdtStageOptions,
    n_rows: Int,
    n_estimators: Int,
    fold_counts: List[Int],
    one_hot: List[Bool],
    mut cindex: DeviceBuffer[DType.uint32],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    learning_rate: Float32,
    l2_leaf_reg: Float32,
    objective: Int,
    num_classes: Int,
    alpha: Float32,
    estimator_alpha: Float32,
    logloss_border: Float32,
    leaf_estimation_method: Int,
    leaf_estimation_iterations: Int,
    boost_from_average: Bool,
    bootstrap_type: Int,
    bootstrap_param: Float32,
    random_seed: UInt64,
    score_function: Int,
    grow_policy: Int,
    max_depth: Int,
    max_leaves: Int,
    min_data_in_leaf: Int,
    min_split_gain: Float64,
    min_child_hessian: Float64,
    feature_fraction: Float64,
    var test: Optional[TestArm],
    od_type: Int,
    od_pvalue: Float64,
    od_wait: Int,
    var warm: Optional[WarmStart],
    device_plan: DevicePlan,
    split_constraints: List[TSplitConstraints],
) raises -> FitResult:
    """`n_estimators` stages (the module note), their trees appended to `model`: one tree a stage, or `num_classes`
    with `options.class_trees`. `min_split_gain` is per unit of weight with `options.bag_gain`. The losses are one a
    stage, as the ordinary loop's; under HistGradientBoosting's stopping rule the starting point's come first, as
    scikit-learn's score lists hold them. `count_drawn` is `options.drawn_rows`, the caller's one test a fit: the other
    form holds none of the count's launches or tests. `scored` (lane w1068) is `options.scored()`: a scorer's values,
    negated, stand in the two lists and the stopping rule's in place of the losses (gbdt/stage_scorer.mojo)."""
    if options.drawn_rows != count_drawn or options.scored() != scored:
        raise Error("the stage driver counts the drawn rows, and scores, in instantiations of their own")
    if grow_policy != GROW_DEPTHWISE and not grows_leaf_by_leaf(grow_policy):
        raise Error("the stage driver grows Depthwise, Lossguide and Region trees")
    if options.class_trees != (objective == OBJECTIVE_MULTICLASS):
        raise Error("one tree per class per stage is the MultiClass loss's")
    if bootstrap_type >= 0 and bootstrap_type != BOOTSTRAP_KERNEL_BERNOULLI:
        raise Error("the stage driver draws the Bernoulli bootstrap only")
    # (lane w1070) the category-set columns of HistGradientBoosting's categorical_features are one-hot columns of this
    # driver's own (one tree per class per stage of a categorical fit): scikit-learn's bounded search grows its trees
    # (`rows_rule`), over a third plane of rows. Every other one-hot column is refused as before
    var sets_fit = len(split_constraints) == 1 and split_constraints[0].has_sets()
    var rows_rule = len(split_constraints) == 1 and split_constraints[0].rows_rule
    # (audit w1070a) A warm fit of one is not refused here any more: its grid is the kept model's, set columns
    # included (gbdt/train.mojo, `warm_sets_grid_check`), and the kept trees are read with their sets (`predict`,
    # `warm_test_cursor`: the walkers of a category-set node)
    for f in range(len(one_hot)):  # small-loop(one flag per feature): an option check that only raises
        if one_hot[f] and not sets_fit:
            raise Error("the stage driver reads numeric columns only")
    var classes = num_classes if options.class_trees else 1
    var approx_dim = num_classes if options.class_trees else 1  # (lane w1067) one score column a class, none held at 0
    var tree_objective = OBJECTIVE_LOGLOSS if options.class_trees else objective
    var border = Float32(0.5) if options.class_trees else logloss_border  # the class targets are 0 and 1
    var rate = learning_rate
    if options.class_trees:
        rate = stage_class_rate(learning_rate, classes, options.whole_step)
    var bootstrap_on = bootstrap_type >= 0
    # (lane w1049) scikit-learn's Huber stage (`GbdtStageOptions.huber_level`'s note), over an absolute-error fit
    var huber = options.huber_level > 0.0
    if huber and (options.class_trees or objective != OBJECTIVE_MAE):
        raise Error("the Huber stage runs over an absolute-error fit of one output")
    var grad_objective = OBJECTIVE_HUBER if huber else tree_objective  # the loss the tree's gradient is taken of
    var loss_objective = OBJECTIVE_HUBER if huber else objective  # the loss the curves read
    var stage_alpha = alpha  # the loss's parameter: a Huber stage's own threshold, else the fit's
    # (lane w1089b) the shift under Depthwise alone, whose depth is at most 16: a Lossguide tree's may be past an Int's
    # bits
    var leaf_cap = max_leaves if max_leaves >= 0 else 31
    if grow_policy != GROW_LOSSGUIDE:
        leaf_cap = pinned_max_leaves(grow_policy, max_depth)
    var ns_variant = ns_variant_for(
        max(min_child_hessian, 0.0) if options.leaf_fraction > 0.0 else min_child_hessian, len(split_constraints) > 0,
        count_drawn,  # (lane w707b) min_data_in_leaf counts the rows of nonzero weight
    )
    # whether a tree's own draw is read before its search: resolved once, one test a tree
    var reads_draw = options.bag_weight() or not IDN_NS_SCALE_DEVICE
    stage_constraints_check(split_constraints, len(fold_counts), scored)
    # (audit w1068a) HistGradientBoosting's bounded search beside a scorer, the ordinary loop's statements
    # (gbdt/methods/doc_parallel_boosting.mojo `rows_rule`, `second_order`, `leaf_constrained`), resolved once per fit:
    # the rows are a third search plane, which the searcher writes; the first plane is the Hessian under a Newton score;
    # and the leaves are held to the tree's bounds unless the loss solves them. Read by the `scored` form only
    var stat_planes = 2
    var hessian_plane = False
    var leaf_bounded = False
    comptime if scored:
        # (lane w1070: not one tree per class, whose bounded search is a categorical fit's over first-order planes,
        # below; the check here is of a fit of one output)
        if split_constraints_rows_rule(split_constraints) and not options.class_trees:
            check_split_constraints_fit(
                split_constraints[0], len(fold_counts), grow_policy, score_function, objective, approx_dim,
                leaf_estimation_method, leaf_estimation_iterations,
            )
            if bootstrap_on:
                raise Error("the bounded search of HistGradientBoosting runs without a bootstrap")
            stat_planes = 3
            hessian_plane = is_second_order_score_function(score_function)
            leaf_bounded = not leaf_is_solved(leaf_estimation_method)
    var sm = device_multiprocessor_count(ctx)
    var layout = build_layout(fold_counts, one_hot)

    # ---- the scores and the starting point ----
    var start = Float64(0.0)
    if boost_from_average and options.class_trees:
        # (lane w707b) the log of each class's share, a starting point an output column; (lane w1067) K of them, less
        # the mean of the K logs: scikit-learn's own starts, stored as they are
        model.set_starts(class_starts_device(ctx, targets, weights, has_weights, n_rows, num_classes, True))
        start = model.bias
    elif boost_from_average:
        start = optimum_const_approx_device(
            ctx, objective, targets, weights, has_weights, n_rows, Float64(estimator_alpha), leaf_estimation_method,
        )
        model.bias = start
    var start_rest = model.bias_rest.copy()  # columns 1, 2, ...; empty but for the class trees' start
    var cursor = ctx.enqueue_create_buffer[DType.float32](approx_dim * n_rows)
    # (lane w1072) `options.start`: each row's own starting score, another estimator's (`seed_cursor`); 0: none
    seed_cursor(ctx, cursor, start, start_rest, n_rows, approx_dim, options.start)
    if warm:
        model.bias = warm.value().kept.bias
        model.bias_rest = warm.value().kept.bias_rest.copy()
        predict(warm.value().kept, ctx, n_rows, fold_counts, cindex, cursor, one_hot, options.start)
    var class_cells = classes * n_rows if options.class_trees else 1
    var margins = ctx.enqueue_create_buffer[DType.float32](class_cells)
    var class_targets = ctx.enqueue_create_buffer[DType.float32](class_cells)
    # (lane w1067) each row's own-class margin, which the loss reads (one word for any other fit); the held-out rows'
    var own = ctx.enqueue_create_buffer[DType.float32](n_rows if options.class_trees else 1)
    var test_rows = test.value().n_rows if test.__bool__() else 0
    var test_own = ctx.enqueue_create_buffer[DType.float32](
        test_rows if options.class_trees and test_rows > 0 else 1
    )
    if options.class_trees:
        ctx.enqueue_function[stage_targets_kernel](
            targets.unsafe_ptr(), Int32(n_rows), Int32(classes), class_targets.unsafe_ptr(),
            grid_dim=_stage_blocks(class_cells), block_dim=_STAGE_BLOCK,
        )

    # ---- the planes, the row order and the reductions ----
    # (lane w1070) one tree per class of a categorical fit: the bounded search over the class's first-order planes, the
    # rows the third (the host driver's statement); the `scored` form above set the planes for a fit of one output
    if rows_rule and stat_planes == 2:
        stat_planes = 3
    var stats = ctx.enqueue_create_buffer[DType.float32](stat_planes * n_rows)
    var row_index = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var mse_blocks = (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    # (audit w1067a) one buffer: a stage's loss, then the two magnitudes of the last tree's planes, the first of them the
    # summed weights that tree's stage drew. The loss is folded before the next draw, so the copy that brings a stage's
    # loss home brings the weight it is divided by too: no copy of its own
    var sums = ctx.enqueue_create_buffer[DType.float32](3)
    var fv = sums.create_sub_buffer[DType.float32](0, 1)
    var h_fv = ctx.enqueue_create_host_buffer[DType.float32](3)
    var fv_part = ctx.enqueue_create_buffer[DType.float32](mse_blocks)
    var mag_part = ctx.enqueue_create_buffer[DType.float32](2 * mse_blocks)
    var mags = sums.create_sub_buffer[DType.float32](1, 2)
    var h_mags = ctx.enqueue_create_host_buffer[DType.float32](2)
    var boot_mag_part = ctx.enqueue_create_buffer[DType.float32](2 * bootstrap_grid_blocks(n_rows))
    # (lane w1049) a Huber fit's: the absolute residuals its threshold is a quantile of, the scores its leaf's two
    # estimates move (one word each for any other fit)
    var huber_cells = n_rows if huber else 1
    var abs_res = ctx.enqueue_create_buffer[DType.float32](huber_cells)
    var work = ctx.enqueue_create_buffer[DType.float32](huber_cells)
    # with subsample < 1 (audit w1049a: the Huber loss; lane w1067: every loss) the weights of the tree's own sample,
    # which its leaves are estimated over, as scikit-learn's masked rows (sklearn/ensemble/_gb.py
    # `_update_terminal_regions`); and the quantile's work lists
    var drawn = ctx.enqueue_create_buffer[DType.float32](n_rows if bootstrap_on else 1)
    # (audit w1067a) the weights both the leaf estimates and the stage's loss read, resolved once per fit: the rows' own,
    # or with subsample < 1 the sample's (scikit-learn's train_score_ is each stage's in-bag loss); a handle, no copy
    var bag_rows: DeviceBuffer[DType.float32] = weights.copy()
    if bootstrap_on:
        bag_rows = drawn.copy()
    var bag_weighted = has_weights or bootstrap_on
    var bag = List[Float64]()  # each stage's summed drawn weights, which its loss is divided by at the end
    var loss_rows = Float64(1.0) if bootstrap_on else Float64(n_rows)  # what a stage's summed loss is divided by as it is read
    # the gradient's launch gives the loss of the stage before; with subsample < 1 its term reads that stage's drawn
    # weights (`bag_loss`: gbdt/targets/kernel/pointwise_targets.mojo). A Huber stage's (that stage's threshold) and a
    # fit of one tree per class (the module note) launch their own
    var grad_gives_loss = not huber and not options.class_trees
    var bag_loss = bootstrap_on and grad_gives_loss
    var quantile_ws = List[BfaScratch]()
    if huber:
        quantile_ws.append(BfaScratch(ctx, n_rows))
    var kept_stages = 0
    if warm:
        kept_stages = warm.value().stages

    # ---- the random streams, where the kept stages left them ----
    var boot_seeds: DeviceBuffer[DType.uint64]
    if bootstrap_on:
        boot_seeds = create_bootstrap_seeds(ctx, random_seed)
        if kept_stages > 0:
            launch_bootstrap_skip(ctx, boot_seeds, n_rows, kept_stages)
    else:
        boot_seeds = ctx.enqueue_create_buffer[DType.uint64](1)
    # a stage's seeds before its draw: its later class trees take the same draw
    var stage_seeds = ctx.enqueue_create_buffer[DType.uint64](
        len(boot_seeds) if bootstrap_on and classes > 1 else 1
    )
    var noise_rand = TRandom(random_seed)
    var feature_random = TRandom(random_seed ^ UInt64(0x4645415455524553))
    var projection = Optional[FeatureProjectionWorkspace]()
    if feature_fraction < 1:
        projection = Optional(FeatureProjectionWorkspace(ctx, n_rows, layout))
    for _ in range(kept_stages * classes):  # driver-loop: over the kept trees' draws (serial RNG chains)
        _ = noise_rand.next_uniform_l()
        if feature_fraction < 1:
            _ = sample_tree_folds(fold_counts, feature_fraction, feature_random)

    # ---- the held-out arm ----
    var has_test = test.__bool__() and test.value().n_rows > 0
    if has_test:
        ref held_out = test.value()
        if options.start != 0 and options.start_held == 0:
            raise Error("a fit that starts from an estimator needs its predictions of the held-out rows too")
        seed_cursor(ctx, held_out.cursor, start, start_rest, held_out.n_rows, approx_dim, options.start_held)
        if warm:
            warm_test_cursor(ctx, warm.value(), fold_counts, one_hot, test.value(), options.start_held)
    if od_type != OD_NONE and not has_test:
        raise Error("od_type is set but there is no held-out set")
    var detector = make_overfitting_detector(od_type, False, od_pvalue, od_wait, has_test)
    if warm:
        detector.replay_kept(warm.value().test_losses)

    # ---- the fit's pools ----
    var ws = List[TTreeWorkspace]()
    var dws = List[TDepthwiseWorkspace]()
    var est_ws = List[TEstimationWorkspace]()
    var parts = List[DeviceLeafPartitioner]()
    var leaf_sums = List[_LeafSums]()
    var root_rows = List[TDrawnRows]()
    var stage_times = StageTimes()
    var no_folds = List[Int]()
    var not_pd = 0
    var losses = List[Float64]()
    var test_losses = List[Float64]()
    var stopped_early = False
    # (lane w1068) scikit-learn's HistGradientBoosting scores its starting point too, before the first tree: a cold fit's
    # lists begin with it. `first_loss`: the first stage whose gradient pass reads a loss the list keeps
    var starts_scored = detector.scores_start() and not warm
    var first_loss = 0 if starts_scored else 1
    var scorers = List[StageScorer]()
    var score_ws = List[StageScoreDevice]()
    # whether the held-out scores are read, so each tree is added to them: not where a scorer reads the training rows
    # alone (validation_fraction=None hands them over as the held-out rows too; audit w1068a)
    var held_moves = has_test
    comptime if scored:
        held_moves = options.score_held
        ctx.synchronize()
        scorers.append(StageScorer(
            options, stage_scorer_route[False](), n_rows, test.value().n_rows if has_test else 0, random_seed,
        ))
        scorers[0].open()
        score_ws.append(StageScoreDevice(ctx, scorers[0], approx_dim))
        if starts_scored:
            losses.append(-score_ws[0].score(ctx, scorers[0], False, cursor, n_rows, approx_dim))
            var t_start = losses[0]
            if options.score_held:
                t_start = -score_ws[0].score(ctx, scorers[0], True, test.value().cursor, test.value().n_rows, approx_dim)
            test_losses.append(t_start)
            detector.add_start(t_start)
    else:
        if starts_scored:
            var t_start: Float64
            if options.class_trees:
                t_start = _class_test_loss(ctx, test.value(), classes, test_own, alpha)
            else:
                t_start = _test_loss(
                    ctx, test.value(), loss_objective, num_classes, stage_alpha, logloss_border, approx_dim,
                )
            test_losses.append(t_start)
            detector.add_start(t_start)
    ctx.synchronize()  # the queued set-up drained once, before the loop's clock
    var fit_loop_t0 = fit_loop_start()
    var stages_run = 0
    for stage in range(n_estimators):
        if options.class_trees:
            # the stage's class scores: their loss (the last stage's: the Logloss value of each row's own-class margin
            # at target 1; `stats` is free until the first class tree's gradients), and every class's margin. (audit
            # w1068a) No loss is read under a scorer, whose value stands in its place: three launches and a copy a stage.
            # (audit w1067a) It is over the rows the last stage drew, which `bag_rows` still holds, and not launched
            # before the first stage whose loss the list keeps
            comptime if not scored:
                if stage >= first_loss:
                    ctx.enqueue_function[stage_own_margins_kernel](
                        cursor.unsafe_ptr(), targets.unsafe_ptr(), Int32(n_rows), Int32(classes), own.unsafe_ptr(),
                        grid_dim=_stage_blocks(n_rows), block_dim=_STAGE_BLOCK,
                    )
                    launch_approximate[False](
                        ctx, OBJECTIVE_LOGLOSS, targets, bag_rows, Int32(n_rows), own,
                        Int32(1) if bag_weighted else Int32(0), alpha, Float32(STAGE_OWN_CLASS_BORDER), stats, fv_part,
                        Int32(1), mag_part, Int32(0), mse_blocks,
                    )
                    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                        fv_part.unsafe_ptr(), Int32(mse_blocks), fv.unsafe_ptr(), grid_dim=1, block_dim=256,
                    )
                    ctx.enqueue_copy(dst_ptr=h_fv.unsafe_ptr(), src_buf=sums)
            ctx.enqueue_function[stage_margins_kernel](
                cursor.unsafe_ptr(), Int32(n_rows), Int32(classes), margins.unsafe_ptr(),
                grid_dim=_stage_blocks(class_cells), block_dim=_STAGE_BLOCK,
            )
            if bootstrap_on:
                ctx.enqueue_copy(dst_buf=stage_seeds, src_buf=boot_seeds)
        for k in range(classes):  # driver-loop: over the stage's class trees
            var point = cursor.copy()  # the scores the tree's gradient is taken at (a handle)
            var tree_targets = targets.copy()
            if options.class_trees:
                point = margins.create_sub_buffer[DType.float32](k * n_rows, n_rows)
                tree_targets = class_targets.create_sub_buffer[DType.float32](k * n_rows, n_rows)
            if huber:
                if stage > 0:
                    # the stage before's loss at ITS threshold and over ITS drawn rows, as scikit-learn's train_score_
                    # reads it (`bag_rows` still holds them)
                    launch_approximate[False](
                        ctx, OBJECTIVE_HUBER, tree_targets, bag_rows, Int32(n_rows), point,
                        Int32(1) if bag_weighted else Int32(0), stage_alpha, border, stats, fv_part, Int32(1),
                        mag_part, Int32(0), mse_blocks,
                    )
                    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                        fv_part.unsafe_ptr(), Int32(mse_blocks), fv.unsafe_ptr(), grid_dim=1, block_dim=256,
                    )
                    ctx.enqueue_copy(dst_ptr=h_fv.unsafe_ptr(), src_buf=sums)
                # this stage's threshold: the level's lower percentile of EVERY row's absolute residual, the rows outside
                # the tree's sample too (sklearn/ensemble/_gb.py `_fit_stage` sets it before it masks the weights), by
                # the library's one sample quantile on the device without the start's tie step, which took 1e-6 off a
                # threshold and below 0 where most residuals are 0 (audit w1049a). Its read is the one drain
                ctx.enqueue_function[stage_abs_residual_kernel](
                    tree_targets.unsafe_ptr(), point.unsafe_ptr(), Int32(n_rows), abs_res.unsafe_ptr(),
                    grid_dim=_stage_blocks(n_rows), block_dim=_STAGE_BLOCK,
                )
                stage_alpha = percentile_lower_device(
                    ctx, quantile_ws[0], abs_res, weights, has_weights, n_rows, options.huber_level,
                )
            comptime if scored:
                # (audit w1068a) the gradient planes alone (no loss is read under a scorer), the first the Hessian's for
                # the bounded search of a Newton score
                if hessian_plane:
                    launch_approximate[False, True](
                        ctx, grad_objective, tree_targets, weights, Int32(n_rows), point,
                        Int32(1) if has_weights else Int32(0), stage_alpha, border, stats, fv_part, Int32(0),
                        mag_part, Int32(0) if bootstrap_on else Int32(1), mse_blocks,
                    )
                else:
                    launch_approximate[False](
                        ctx, grad_objective, tree_targets, weights, Int32(n_rows), point,
                        Int32(1) if has_weights else Int32(0), stage_alpha, border, stats, fv_part, Int32(0),
                        mag_part, Int32(0) if bootstrap_on else Int32(1), mse_blocks,
                    )
            else:
                var gives_loss = grad_gives_loss and stage >= first_loss
                if bag_loss and gives_loss:
                    # (audit w1067a) this stage's gradient over every row, the loss of the stage before over the rows IT
                    # drew, in the one launch: `drawn` still holds their weights, and stands in the magnitudes' place,
                    # which the bootstrap computes
                    launch_approximate[False, False, True](
                        ctx, grad_objective, tree_targets, weights, Int32(n_rows), point,
                        Int32(1) if has_weights else Int32(0), stage_alpha, border, stats, fv_part, Int32(1),
                        drawn, Int32(0), mse_blocks,
                    )
                else:
                    launch_approximate[False](
                        ctx, grad_objective, tree_targets, weights, Int32(n_rows), point,
                        Int32(1) if has_weights else Int32(0), stage_alpha, border, stats, fv_part,
                        Int32(1) if gives_loss else Int32(0), mag_part, Int32(0) if bootstrap_on else Int32(1),
                        mse_blocks,
                    )
                if gives_loss:
                    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                        fv_part.unsafe_ptr(), Int32(mse_blocks), fv.unsafe_ptr(), grid_dim=1, block_dim=256,
                    )
                    ctx.enqueue_copy(dst_ptr=h_fv.unsafe_ptr(), src_buf=sums)
            var tree_cindex = cindex.copy()
            var tag = _tree_tag(stage * classes + k)
            var tree: TNonSymmetricTree
            # (audit w1086ba) from the drawn plane's copy to the search's own drain: ON A RAISE the queue is drained while
            # the fit's buffers are still owned here, then the same error passes (the handler below)
            try:
                if bootstrap_on:
                    if k > 0:
                        ctx.enqueue_copy(dst_buf=boot_seeds, src_buf=stage_seeds)
                    launch_bootstrap(
                        ctx, bootstrap_type, boot_seeds, stats, n_rows, bootstrap_param, boot_mag_part, True, 2,
                    )
                    # the weight plane (a row's weight times its draw) before the search permutes and snaps it: the leaf
                    # estimate's weights, every loss's (lane w1067; it was the Huber loss's alone). One copy a stage: its
                    # class trees share the one draw and so the plane (audit w1086b)
                    if k == 0:
                        ctx.enqueue_copy(dst_buf=drawn, src_buf=stats.create_sub_buffer[DType.float32](0, n_rows))
                    ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                        boot_mag_part.unsafe_ptr(), Int32(bootstrap_grid_blocks(n_rows)), mags.unsafe_ptr(),
                        grid_dim=1, block_dim=256,
                    )
                else:
                    ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                        mag_part.unsafe_ptr(), Int32(mse_blocks), mags.unsafe_ptr(), grid_dim=1, block_dim=256,
                    )
                var gain = min_split_gain
                var w_mag = Float32(0.0)
                var g_mag = Float32(0.0)
                var child = min_child_hessian
                if reads_draw:
                    ctx.enqueue_copy(dst_ptr=h_mags.unsafe_ptr(), src_buf=mags)
                    comptime if count_drawn:
                        if len(root_rows) == 0:
                            root_rows.append(TDrawnRows(ctx, 1, n_rows))
                        root_rows[0].enqueue_root(ctx, sm, stats, row_index)
                    ctx.synchronize()
                    w_mag = h_mags.unsafe_ptr().unsafe_load(0)
                    g_mag = h_mags.unsafe_ptr().unsafe_load(1)
                    if options.bag_gain:
                        gain = stage_split_bound(min_split_gain, w_mag)
                    if options.leaf_fraction > 0.0:
                        child = stage_child_bound(min_child_hessian, options.leaf_fraction, w_mag)
                    comptime if count_drawn:
                        if root_rows[0].rows(0) <= min_data_in_leaf:
                            gain = GBDT_NO_SPLIT_GAIN  # the root itself holds too few rows; the search tests a split's children
                if options.ccp_alpha > 0.0:
                    if len(leaf_sums) == 0:
                        leaf_sums.append(_LeafSums(ctx, n_rows, leaf_cap, sm))
                    # the search permutes and snaps its planes; the leaf sums read these
                    ctx.enqueue_copy(dst_buf=leaf_sums[0].plain, src_buf=stats)

                # ---- the tree's structure ----
                launch_make_sequence(ctx, UInt32(0), row_index, n_rows)
                var tree_folds = no_folds.copy()
                if feature_fraction < 1:
                    tree_folds = sample_tree_folds(fold_counts, feature_fraction, feature_random)
                    var tree_layout = build_layout(tree_folds, one_hot)
                    tree_cindex = projection.value().project(ctx, cindex, layout, tree_layout)
                    if len(ws) > 0 and not ws[0].refresh_sampled_layout(ctx, tree_layout):
                        ws.clear()
                var opts = TTreeStructureSearcherOptions()
                opts.policy = grow_policy
                opts.max_depth = max_depth
                opts.max_leaves = leaf_cap
                opts.l2_reg = l2_leaf_reg
                opts.score_function = score_function
                opts.min_leaf_size = Float64(min_data_in_leaf)
                opts.min_split_gain = gain
                opts.min_child_hessian = child
                opts.random_strength = Float32(0.0)
                var mags_dev = Optional[DeviceBuffer[DType.float32]]()
                comptime if IDN_NS_SCALE_DEVICE:
                    mags_dev = Optional(mags.copy())
                tree = fit_non_symmetric_tree_selected[HIST2_SMEM_MODE](
                    ns_variant, ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, opts,
                    tree_cindex, stats, row_index, w_mag, g_mag, ws, dws, trace,
                    one_hot=one_hot, approx_dim=1, multiclass_optimization=False,
                    random_seed=noise_rand.next_uniform_l(), tag_prefix=tag + ".",
                    mags_dev=mags_dev^, device_plan=device_plan, cons_spec=split_constraints,
                )
            except error:
                try:
                    ctx.synchronize()
                except:
                    pass
                # past the drain: what the queued copies and launches read or write
                _ = len(stats) + len(drawn) + len(bag_rows) + len(boot_seeds) + len(stage_seeds) + len(row_index)
                _ = len(mag_part) + len(boot_mag_part) + len(fv_part) + len(fv) + len(mags) + len(sums)
                _ = len(h_mags) + len(h_fv) + len(cursor) + len(margins) + len(class_targets) + len(own)
                _ = len(point) + len(tree_targets) + len(tree_cindex) + len(abs_res)
                _ = len(leaf_sums) + len(root_rows) + len(ws) + len(dws) + len(quantile_ws)
                _ = projection.__bool__()
                raise error^

            # ---- its rows by leaf, and the pruning ----
            var n_bins = tree.bin_count()
            if len(parts) == 0:
                parts.append(DeviceLeafPartitioner(ctx, n_rows, max(leaf_cap, n_bins)))
            compute_non_symmetric_bins_for_model(ctx, layout, tree.model_structure, cindex, n_rows, parts[0].bins)
            var part = parts[0].partition(ctx, n_rows, n_bins)
            if options.ccp_alpha > 0.0 and n_bins > 1:
                var leaf_totals = leaf_sums[0].of(ctx, n_rows, part, sm)
                if _prune_tree(tree, leaf_totals, options.ccp_alpha):
                    n_bins = tree.bin_count()
                    compute_non_symmetric_bins_for_model(
                        ctx, layout, tree.model_structure, cindex, n_rows, parts[0].bins,
                    )
                    part = parts[0].partition(ctx, n_rows, n_bins)

            # ---- its leaves, and the scores ----
            var values = List[Float32]()
            # (lane w1067) the leaf estimate's weights, `bag_rows`: the rows' own, or with subsample < 1 the tree's own
            # sample's (a row outside the draw weighs 0), as scikit-learn estimates a leaf from its in-bag rows; every
            # row of the leaf, in the bag or out of it, then takes the leaf's value
            if huber:
                # (lane w1049) the leaf's median of its residuals (the absolute error's own estimate, moved onto a
                # copy of the scores at rate 1), then the weighted mean of the residuals about it clipped at the
                # stage's threshold: the Huber loss's negative gradient at the moved scores, one Gradient step with no
                # regularization. The scores themselves take the sum, at the learning rate, below
                ctx.enqueue_copy(dst_buf=work, src_buf=cursor)
                var medians = List[Float32]()
                _estimate_and_apply(
                    ctx, n_rows, 1, len(part.sizes), part.sizes, part.offsets, part.row_index, tree_targets, bag_rows,
                    bag_weighted, work, tree_objective, alpha, estimator_alpha, border, l2_leaf_reg, sm,
                    leaf_estimation_method, 0, leaf_estimation_iterations, Float32(1.0), medians, not_pd, trace,
                    stage_times, tag + ".leaves.median", est_ws,
                )
                var clipped = List[Float32]()
                _estimate_and_apply(
                    ctx, n_rows, 1, len(part.sizes), part.sizes, part.offsets, part.row_index, tree_targets, bag_rows,
                    bag_weighted, work, OBJECTIVE_HUBER, stage_alpha, estimator_alpha, border, Float32(0.0), sm,
                    LEAF_ESTIMATION_GRADIENT, 0, 1, Float32(1.0), clipped, not_pd, trace, stage_times,
                    tag + ".leaves.clipped", est_ws,
                )
                if len(medians) != len(clipped):
                    raise Error("the Huber stage's two estimates hold " + String(len(medians)) + " and "
                        + String(len(clipped)) + " leaves")
                for i in range(len(medians)):  # driver-loop: over the tree's leaf values
                    values.append(stage_huber_leaf(medians[i], clipped[i]))
            else:
                var bounds = Optional[LeafValueConstraints]()
                comptime if scored:
                    if leaf_bounded:
                        # this tree's value bounds in the model's bin order, which the search left (the ordinary loop's)
                        if len(dws) != 1 or len(dws[0].cons) != 1:
                            raise Error("constrained fit: the searcher left no constraint workspace")
                        bounds = Optional(LeafValueConstraints(
                            dws[0].cons[0].d_bin_bounds.copy(), dws[0].cons[0].signed, Float32(0.0), Float32(0.0),
                        ))
                _estimate_and_apply(
                    ctx, n_rows, 1, len(part.sizes), part.sizes, part.offsets, part.row_index, tree_targets, bag_rows,
                    bag_weighted, point, tree_objective, alpha, estimator_alpha, border, l2_leaf_reg, sm,
                    leaf_estimation_method, 0, leaf_estimation_iterations, rate, values, not_pd, trace, stage_times,
                    tag + ".leaves.estimated", est_ws, cons=bounds^,
                )
            if len(values) != n_bins:
                raise Error("the estimator returned " + String(len(values)) + " values for a stage tree of "
                    + String(n_bins) + " leaves")
            var scaled = List[Float32](capacity=n_bins)
            for i in range(n_bins):  # driver-loop: over the tree's leaf values
                scaled.append(rescaled_leaf(values[i], rate))
            if options.class_trees:
                # (lane w1067) class k's tree adds to class k's scores and to no other class's: its one column of
                # values onto plane k of the scores (and of the held-out scores), then the model's form, `classes`
                # columns a leaf with the others 0. One plane's adds a tree; the form that held the last class at 0
                # added classes - 1 planes
                var wide = stage_class_leaves(scaled, classes, k)
                tree.leaf_values = scaled^
                tree.dim = 1
                var own_plane = cursor.create_sub_buffer[DType.float32](k * n_rows, n_rows)
                add_non_symmetric_tree_to_cursor(ctx, layout, tree, cindex, n_rows, own_plane)
                if held_moves:
                    ref arm = test.value()
                    var held_plane = arm.cursor.create_sub_buffer[DType.float32](k * arm.n_rows, arm.n_rows)
                    add_non_symmetric_tree_to_cursor(ctx, layout, tree, arm.cindex, arm.n_rows, held_plane)
                tree.leaf_values = wide^
                tree.dim = approx_dim
            else:
                tree.leaf_values = scaled^
                tree.dim = 1
                if huber:
                    # the two estimates moved `work`: the scores take the leaf's one value here
                    add_non_symmetric_tree_to_cursor(ctx, layout, tree, cindex, n_rows, cursor)
            model.add_non_symmetric_model(tree^)
            if held_moves and not options.class_trees:
                _apply_last_tree_to_test(ctx, model, layout, test.value(), approx_dim, learning_rate)
            _ = part^  # past the estimation's drain
            _ = point^
            _ = tree_targets^
            _ = tree_cindex^
        stages_run += 1
        # the loss read with this stage's gradients is the stage before's (settled: the tree above drained)
        comptime if not scored:
            if stage >= first_loss:
                losses.append(-Float64(h_fv.unsafe_ptr().unsafe_load(0)) / loss_rows)
                if bootstrap_on:
                    bag.append(Float64(h_fv.unsafe_ptr().unsafe_load(1)))  # the weight the stage before drew
        else:
            # (lane w1068) the scorer over the training rows after this stage
            losses.append(-score_ws[0].score(ctx, scorers[0], False, cursor, n_rows, approx_dim))
        if has_test:
            var t_loss: Float64
            comptime if scored:
                if options.score_held:
                    t_loss = -score_ws[0].score(
                        ctx, scorers[0], True, test.value().cursor, test.value().n_rows, approx_dim,
                    )
                else:
                    t_loss = losses[len(losses) - 1]  # validation_fraction=None: the training rows' score decides
            else:
                if options.class_trees:
                    t_loss = _class_test_loss(ctx, test.value(), classes, test_own, alpha)
                else:
                    t_loss = _test_loss(
                        ctx, test.value(), loss_objective, num_classes, stage_alpha, logloss_border, approx_dim,
                    )
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                break
    ctx.synchronize()
    var fit_loop = fit_loop_stop(fit_loop_t0, stages_run)

    # ---- the last stage's loss, one more pass over the settled scores ----
    if options.class_trees:
        ctx.enqueue_function[stage_own_margins_kernel](
            cursor.unsafe_ptr(), targets.unsafe_ptr(), Int32(n_rows), Int32(classes), own.unsafe_ptr(),
            grid_dim=_stage_blocks(n_rows), block_dim=_STAGE_BLOCK,
        )
        launch_approximate[False](
            ctx, OBJECTIVE_LOGLOSS, targets, bag_rows, Int32(n_rows), own, Int32(1) if bag_weighted else Int32(0),
            alpha, Float32(STAGE_OWN_CLASS_BORDER), stats, fv_part, Int32(1), mag_part, Int32(0), mse_blocks,
        )
    else:
        launch_approximate[False](
            ctx, loss_objective, targets, bag_rows, Int32(n_rows), cursor, Int32(1) if bag_weighted else Int32(0),
            stage_alpha, logloss_border, stats, fv_part, Int32(1), mag_part, Int32(0), mse_blocks,
        )
    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
        fv_part.unsafe_ptr(), Int32(mse_blocks), fv.unsafe_ptr(), grid_dim=1, block_dim=256,
    )
    # the ordinary loop's dead-device word (xtrees/common/device_liveness.mojo): a loss never delivered refuses the fit
    h_fv.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_store(0, DEAD_DEVICE_POISON)
    ctx.enqueue_copy(dst_ptr=h_fv.unsafe_ptr(), src_buf=sums)
    ctx.synchronize()
    if h_fv.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_load(0) == DEAD_DEVICE_POISON:
        raise Error("refusing to return this fit -- the final train loss was never delivered by the device; the "
            + "process's GPU context is not trustworthy, restart the process")
    comptime if not scored:  # (a scorer's last value is in the list already; the word above is the device's liveness)
        losses.append(-Float64(h_fv.unsafe_ptr().unsafe_load(0)) / loss_rows)
        if bootstrap_on:
            bag.append(Float64(h_fv.unsafe_ptr().unsafe_load(1)))
            losses = stage_bag_losses(losses, bag)  # each stage's over its own drawn weight (audit w1067a)
    # past the drain: everything the queued launches above read or write
    _ = len(cursor) + len(row_index) + len(stats) + len(mag_part) + len(fv_part) + len(fv) + len(mags) + len(sums)
    _ = len(margins) + len(class_targets) + len(own) + len(test_own) + len(boot_seeds) + len(stage_seeds)
    _ = len(boot_mag_part)
    _ = len(leaf_sums) + len(parts) + len(est_ws) + len(root_rows) + len(abs_res) + len(work)
    _ = len(drawn) + len(bag_rows) + len(quantile_ws)
    var notices = List[Float64]()
    comptime if scored:
        notices = scorers[0].fit_notices()
    _ = len(score_ws) + len(scorers)
    _ = h_fv^
    _ = h_mags^
    return FitResult(
        losses^, test_losses^, detector.best_iteration, stopped_early, List[TreeCtrFit](), fit_loop^, notices^,
    )
