# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GradientBoosting fit on the host, a SECOND spelling of the device
trainer on the gbdt-symmetric lane (workstream E batch 3, 2026-09-14).

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu`, a `DeviceContext` or a
module that defines a kernel. The library imports are the `checks/numerics`
seams and the GPU-free host modules the device fit ITSELF runs on the host,
unchanged: the pieces of the GreedyLogSum border search and the NaN mode
(`gbdt/data/quantization.mojo`, `gbdt/grid_creator/binarization.mojo`; the
two entry functions are restated, because the device calls them on a worker
thread that reads subnormals as zero and the host oracle calls them on its
own thread, `_calc_quantization_phase_b`), the
compressed-index layout and the policy blocks
(`gbdt/gpu_data/compressed_index_builder.mojo`,
`gbdt/gpu_data/feature_blocks.mojo`, `gbdt/gpu_data/grid_policy.mojo`) and
CatBoost's host `TRandom` (`gbdt/data/permutation.mojo`). Reusing them is not
a shared-bug risk the rf oracle's rule guards against: they are host code on
the device path too, so the host binding runs the SAME function the GPU
binding runs (the SAME function is not the SAME bits when the calling thread
differs, which is what the border search taught; see
`_calc_quantization_phase_b`). Every device KERNEL the fit reaches is
RESTATED below, with the file and line it MIRRORS.

The original `gbdt-symmetric` lane uses 20 depth-6 Logloss trees. The
current binding also admits the extensions described below; this historical
lane is not a complete list of supported configurations. Admission lives in
bindings/_mojolearn_gbdt_host.mojo.

  grow_policy SymmetricTree, loss Logloss (any loss_border),
  score_function Cosine (and, since lane gbdt-cpu-rest-4-sym, L2, NewtonL2
  and NewtonCosine: `_greedy_gains` and the second-order search planes),
  leaf_estimation_method Newton or Gradient (any iteration count, RMSE too),
  optional numeric row weights (sample_weight multiplied by binary
  class_weights when present), numeric bootstrap and score noise. One-hot
  columns use `one_hot_in` and gbdt_oracle_onehot.mojo; CTR training has its
  own owner in gbdt_oracle_ctr.mojo. The held-out cursor, stopping detector
  and best-model selection use gbdt_oracle_eval.mojo through
  gbdt_host_fit_eval. The greedy searcher (use_pointwise_searcher False),
  boost_from_average any (True is the log-odds start, the model's bias) and
  feature_fraction 1. A feature with
  exactly one border (the BINARY histogram policy) is carried since
  2026-09-22 (`_binary_block`, the nibble-combination decode of
  `hist_binary.mojo`; the gbdt-binary-columns lane). border_count, n_estimators,
  max_depth, learning_rate, l2_leaf_reg, random_state, nan_mode (Min and
  Max on an X carrying NaN since 2026-09-15, the gbdt-nan-modes lane) and
  border_build_max_samples (both border paths) are carried.

WHAT IS MIRRORED, IN THE ORDER THE FIT REACHES IT (IDENTICAL build, the
default flags: DEVIATION 2550 borrow, 2031 ridx splits OFF, 2580 level
quantize OFF, 2581 group width ON, 2030 fused move OFF)

  1. `_quantize_training_columns` (`gbdt/train.mojo:1898-2241`): the shared
     border subsample of `sample_indices_for_borders` (`:595-664`) when the
     row count exceeds `border_build_max_samples`, the device radix sort
     (`gbdt/gpu_util/kernel/radix_sort.mojo:299-395`, the twiddled key
     order) otherwise, then `calc_quantization` per float column, RESTATED
     as `_calc_quantization_phase_b` with the subnormal flush the device's
     phase B workers apply (measured on the `denormal` fixture; see there).
  2. `_build_cindex_from_columns` + `binarize_float_feature_kernel`
     (`gbdt/train.mojo:549-592`, `gbdt/gpu_data/kernel/binarize.mojo:83-160`):
     the bin is the count of borders the value exceeds, OR-ed into the word.
  3. Per tree (`gbdt/methods/doc_parallel_boosting.mojo:1427-2169`): the
     search pass of `cross_entropy_kernel[True, False]`
     (`gbdt/targets/kernel/pointwise_targets.mojo:866-1054`) with its
     per-block `two_phase_halving_sum` partials (`core/pinned_reduce.mojo:
     103-147`) folded by `deterministic_sum_lanes_kernel` (`:808-863`), and
     the scale of `choose_scale_kernel` (`kernel/histogram_utils.mojo:
     808-867`).
  4. `run_tree_layout_traced` (`gbdt/methods/greedy_subsets_searcher/
     greedy_search_helper.mojo:4677-5835`), every level of it, including the
     levels the host gate later discards, because the device splits them:
       - the histograms of `launch_histograms_for_blocks` (`:2644-3238`).
         ONE-BYTE blocks take the 2581 width arms, whose value is an Int32
         sum of `hist2_quantize(stat, scale, hist2_dither(position))` per
         (leaf, stat, bin), dequantized by `write_reduces_from_fixed_kernel
         [False]` (`histogram_utils.mojo:33-97`, `:712-805`;
         `hist_2_one_byte_base.mojo:409-573`, `:919-1251`; the per-width
         slot rule of `hist_2_one_byte_{5,6,7,8}bit.mojo`). Integer sums, so
         the thread layout does not reach the bits and is not simulated.
         HALF-BYTE blocks accumulate FLOAT per replica slice, so their
         thread layout IS the arithmetic and is simulated thread for thread:
         `half_byte_hist_gather_kernel` (`hist_half_byte.mojo:555-1040`),
         the slice geometry of `point_hist_half_byte_template.mojo:182-357`
         (512-float replicas, `& 24` sub-copies, the rotation slot), the
         pinned replication of `replication_for` (`greedy_search_helper.mojo:
         2547-2641`, sm 32), the head and tail peel with DEVIATION 2600's
         bound, the striped loop, the two reduce stages, and the flush
         (`active_block_count > 1` quantizes each block partial
         `Int32(val * scale)`, otherwise the float is stored).
       - `scan_histograms_kernel` (`histogram_utils.mojo:257-326`) over the
         computed leaves, `substract_histograms_kernel` (`:206-254`) for the
         derived siblings.
       - `compute_partition_stats` (`gbdt/gpu_util/partitions_reduce.mojo:
         104-227`) at the pinned 32 chunks.
       - `compute_optimal_splits_kernel[COSINE]` (`kernel/compute_scores.mojo:
         46-86`, `:89-266`) and `resolve_and_pack_kernel`
         (`kernel/split_resolve.mojo:90-163`): the level winner is the
         largest gain, ties to the smaller bin-feature, a gain of
         -FLOAT32_MAX or NaN never taken.
       - `split_and_make_sequence_kernel`, the three-phase stable partition
         and `launch_reorder_in_leaves` (`kernel/split_points.mojo:55-153`,
         `:1083-1338`, `:753-933`): each leaf's rows, zeros then ones, in
         order; `copy_histograms_kernel` (`histogram_utils.mojo:473-506`);
         `update_partitions_and_plan_kernel` (`split_points.mojo:250-340`,
         the tie computes the right child).
       - the post-tree gates and the rollback of `accept_symmetric_level_
         winner` (`greedy_search_helper.mojo:3835-3880`, `:5656-5682`).
  5. The estimation task (`doc_parallel_boosting.mojo:622-850`): the gathers
     by the row index, `make_bin_optimized_oracle`
     (`gbdt/methods/leaves_estimation/pointwise_oracle.mojo:968-1212`,
     unweighted `WeightsCpu` from the leaf sizes), `move_to` and
     `write_value_and_first_derivatives` (`:331-573`, the host Float32 fold
     of the value partials), `regularize` (`:954-965`), the Newton walker
     (`descent_helpers.mojo:81-100`, `:186-285`) with AnyImprovement
     (`step_estimator.mojo:50-72`), and `add_model_value_kernel`
     (`gbdt/methods/kernel_add_model_value.mojo:45-104`, the cursor update
     `cursor + round(leaf * rate)`, `rescaled_leaves` and
     `apply_scaled_leaves_host`; RMSE through the same loop since
     2026-11-22, see `gbdt_host_boost`).
  6. The weak model's rescale (`doc_parallel_boosting.mojo:2131-2133`), the
     learn loss bookkeeping (`:2158-2169`, `:2180-2259`) and the model text
     (`gbdt/models/model_text.mojo:268-312`, `:374-487`, `:601-670`).

THE FAULT ARM. gbdt/sabotage/w1084b_host_leaf_lambda_cpu.patch adds 1.0 to the Newton
walker's Hessian regularizer (`lambda_reg`, `pointwise_oracle.mojo:547-555`),
so every estimated leaf of every tree moves and every fixture's model and
predictions move with it.

The restatement is a prediction until measured. The four-column diff of
the core verify (core/schema/verify_lanes*.json; old tools/identity_break.py at 838ad63a2e) on the gbdt-symmetric lane is the measurement.
"""
from gbdt.options.catboost_options import infinite_score_message
from std.math import exp, floor, fma, isfinite, log, log2, sqrt
from std.memory import bitcast
from std.sys.compile import is_defined
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.host_parallel import (
    host_nested_units,
    host_parallelize,
    host_parallelize_pool_env,
)
from core.host_predict_threads import (
    HostF32Ptr,
    HostU32Ptr,
    host_predict_chunk,
    host_predict_task_count_work,
)

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul_add_simd,
    identical_exp,
    identical_exp64,
    identical_log,
    identical_log64,
    identical_mul_add,
    identical_pow,
)
from gbdt.data.permutation import TRandom, generate_seed_for_borders
from gbdt.gpu_util.bootstrap_body import bootstrap_draw, bootstrap_seed
from gbdt.methods.greedy_subsets_searcher.hist_scan_body import hist_scan_run, hist_subtract_cell
# (lane w1070) a category-set leaf's split: the walkers' own predicate
from gbdt.models.non_symmetric_walk_body import NS_NODE_KIND_SET, NS_SET_WORDS, ns_set_goes_right, ns_set_word_index
from gbdt.targets.pointwise_bodies import (
    BODY_OBJ_RMSE,
    cross_entropy_row,
    cross_entropy_score,
    weighted_der,
    weighted_der2,
    weighted_score,
)
from gbdt.methods.cursor_rescale import rescaled_leaves
from gbdt.methods.leaves_estimation.searcher_leaf_body import searcher_leaf_value
from gbdt.methods.random_score_bodies import score_model_length_mult, std_dev_of_sums
from gbdt.options.catboost_options import (
    LEAF_ESTIMATION_GRADIENT,
    LEAF_ESTIMATION_NEWTON,
    LEAF_ESTIMATION_SIMPLE,
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
    is_second_order_score_function,
)
from gbdt.gpu_util.kernel.random_gen import (
    advance_seed_k,
    next_normal_f,
    next_poisson_f,
    next_uniform_f,
)
from gbdt.data.quantization import (
    NAN_TREATMENT_AS_FALSE,
    NAN_TREATMENT_AS_IS,
    NAN_TREATMENT_AS_TRUE,
    ONE_HOT_MAX_CATEGORIES,
    one_hot_grid_borders,
    one_hot_grid_folds,
    compute_nan_mode,
    has_nans,
    nan_substitution,
    nan_value_treatment,
)
from gbdt.grid_creator.gls_borders_cells import (
    GLS_NAN_KEY,
    border_key,
    border_sample_row,
    gls_column,
    gls_log_table_entry,
)
from gbdt.grid_creator.border_types_cells import (
    border_table_entry,
    border_type_column,
    exact_i32_words,
)
from gbdt.grid_creator.binarization import (
    BORDER_TYPE_MAX_LOG_SUM,
    BORDER_TYPE_MIN_ENTROPY,
    TFeatureBin,
    _heap_pop,
    _heap_push,
    _sort_ascending,
    _update_best_split,
    BORDER_TYPE_GREEDY_LOG_SUM,
    select_borders,
)
# the device score kernels' AddLeaf (lane gbdt-cpu-rest-4-ns)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import add_leaf_score
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import (
    TSplitDraw,
    tree_draw_heads,
    tree_draw_take,
    tree_left_out,
)
from gbdt.host.gbdt_oracle_constrained import _constrain_point, _l1_direction
# (lane w1089d) monotone constraints on symmetric trees: the device kernels' bodies
from gbdt.methods.greedy_subsets_searcher.isotonic_body import (
    ISO_POOL_WORDS,
    iso_candidate_sums,
    iso_finish_gain,
    iso_level_masks,
    iso_linear_order,
    iso_model_shrink,
    iso_project_run,
    iso_shrink_scales,
    iso_shrunk,
    iso_shrunk_leaf,
)
from gbdt.methods.score_calcer_body import cosine_gain
# (lane w1089d) CatBoost's model_size_reg: the state `gbdt_host_boost`'s `size_reg` instantiation holds
from gbdt.methods.model_size_reg import TModelSizeReg
from gbdt.methods.greedy_subsets_searcher.hist2_quantize_body import hist2_dither, hist2_quantize
from gbdt.options.catboost_options import SCORE_FUNCTION_COSINE
from gbdt.options.data_processing_options import (
    NAN_MODE_FORBIDDEN,
    NAN_MODE_MAX,
    NAN_MODE_MIN,
    nan_mode_from_name,
)
from gbdt.gpu_data.compressed_index_builder import (
    CompressedIndexLayout,
    build_layout,
)
from gbdt.gpu_data.feature_blocks import PolicyBlock, blocks_for
from gbdt.host.gbdt_oracle_tree_ctr import GbdtTreeCtrHost
from gbdt.host.gbdt_oracle_eval import (
    GbdtHostEval,
    GbdtHostEvalFit,
    gbdt_eval_add_tree,
    gbdt_eval_detector,
    gbdt_eval_shrink_point,
    gbdt_eval_test_bins,
)
from gbdt.gpu_data.grid_policy import (
    POLICY_BINARY,
    POLICY_HALF_BYTE,
    POLICY_ONE_BYTE,
)


#: `BOOTSTRAP_KERNEL_*` (`bootstrap.mojo:106-108`); -1 is no bootstrap.
comptime GBDT_BOOT_BAYESIAN = 0
comptime GBDT_BOOT_BERNOULLI = 1
comptime GBDT_BOOT_POISSON = 2
#: `BOOTSTRAP_BLOCK_SIZE`, `BOOTSTRAP_SEED_COUNT` (`bootstrap.mojo:112-115`).
comptime GBDT_BOOT_BLOCK = 256
comptime GBDT_BOOT_SEEDS = 65536


#: `ftz` flushes only under IDENTICAL (`checks/numerics.mojo`); `_ftz_lanes` follows it.
comptime GBDT_HOST_FTZ_ON = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime GBDT_HOST_BINARIZE_LINEAR = is_defined[
    "MOJOLEARN_GBDT_HOST_BINARIZE_LINEAR"
]()
"""A/B receipt only: restore the pre-optimization linear border scan."""

#: `MSE_BLOCK_SIZE` (`pointwise_targets.mojo:143`), the target kernel's block.
comptime GBDT_MSE_BLOCK = 256
#: `REDUCE_LANES_BLOCK` (`pointwise_targets.mojo:805`).
comptime GBDT_REDUCE_LANES_BLOCK = 256
#: `STATS_BLOCK` (`partitions_reduce.mojo:101`).
comptime GBDT_STATS_BLOCK = 512
#: `PINNED_PARTITION_CHUNKS_SM` (`checks/kernel_matrix.mojo:668`), the sm
#: count every IDENTICAL chunk and replication formula reads.
comptime GBDT_PINNED_SM = 32
#: the half-byte family under IDENTICAL: `block_size_for[K_HIST_HALF_BYTE]`
#: (`checks/kernel_matrix.mojo:472-488`, 32 KB over 16 floats x 4 bytes),
#: `replication_lanes_for` 32, `LOAD_SIZE` 4, `UNROLL` 1
#: (`hist_half_byte.mojo:76-105`), 16 floats per thread.
comptime GBDT_HB_BLOCK = 512
comptime GBDT_HB_LANES = 32
comptime GBDT_HB_LOAD = 4
comptime GBDT_HB_FLOATS = 16
comptime GBDT_HB_REDUCE_WIDTH = 512
#: `FLOAT32_MAX` (`compute_scores.mojo:32`).
comptime GBDT_FLOAT32_MAX = Float32(3.4028234663852886e38)
#: `WINNER_SENTINEL` (`split_resolve.mojo:60`).
comptime GBDT_SENTINEL = UInt32(0xFFFFFFFF)
#: Logloss's Newton iteration default (`catboost_options.mojo:1304-1308`).
comptime GBDT_LOGLOSS_NEWTON_ITERATIONS = 10
#: the objectives `gbdt_host_boost` trains, the codes of
#: `gbdt_oracle_losses.mojo` (`GBDT_OBJ_RMSE`, `GBDT_OBJ_LOGLOSS`)
comptime GBDT_BOOST_RMSE = 0
comptime GBDT_BOOST_LOGLOSS = 1


# ===========================================================================
# THE PARAMETERS AND THE MODEL
# ===========================================================================


@fieldwise_init
struct GbdtHostParams(ImplicitlyCopyable, Movable):
    """What the lane's fit reads, resolved the way `gbdt_fit` and `train`
    resolve it (`bindings/_mojolearn_gbdt.mojo:345-383`,
    `gbdt/train.mojo:1560-1649`)."""

    var border_count: Int
    var border_build_max_samples: Int
    var n_estimators: Int
    var max_depth: Int
    var learning_rate: Float32
    var l2_leaf_reg: Float32
    var random_seed: UInt64
    var nan_mode: Int
    var logloss_border: Float32
    var leaf_estimation_iterations: Int
    #: `feature_border_type` (`binarization.mojo` BORDER_TYPE_*),
    #: GreedyLogSum (0) unless the fit named another
    var border_type: Int
    #: (lane w1089g) the fit's simple_ctr and combinations_ctr
    #: (`gbdt/options/ctr_descriptions.mojo`, the words), empty for the
    #: defaults: read once per categorical fit (`gbdt_ctr_host_prelude`)
    var ctr_words: String


@fieldwise_init
struct GbdtHostFitWithEval(Movable):
    """`gbdt_host_fit_eval`'s pair: the ensemble, and what the HELD-OUT arm
    reports beside it (`FitResult`, `doc_parallel_boosting.mojo:415-432`).
    `gbdt_host_fit` returns the model alone, as it always did."""

    var model: GbdtHostModel
    var eval: GbdtHostEvalFit


struct GbdtHostModel(Movable):
    """`TrainedModel` for one oblivious, one-dimensional, float-only ensemble
    (`gbdt/train.mojo:209-258`), flat: tree `t`'s splits are
    `split_*[tree_split_offsets[t] .. tree_split_offsets[t + 1])` and its
    `1 << depth` leaves `leaf_values[tree_leaf_offsets[t] .. ]`."""

    var fold_counts: List[Int]
    var borders: List[List[Float32]]
    var nan_treatment: List[Int]
    var tree_split_offsets: List[Int]
    var split_features: List[Int]
    var split_bins: List[Int]
    var tree_leaf_offsets: List[Int]
    var leaf_values: List[Float32]
    var losses: List[Float64]
    var best_iteration: Int
    var stopped_early: Bool
    #: the fit's boosting loop: its executed rounds and its time (the
    #: estimator's `fit_loop_`, core/fit_loop_clock.mojo; lane
    #: ab-loop-mode). Empty until the fit that built the model sets it after
    #: its loop.
    var fit_loop: FitLoop
    #: (lane w1089e) the starting value of a fit with monotone constraints on
    #: symmetric trees as its model shrink left it (`isotonic_body` rule 5:
    #: the start is multiplied with the trees, the device's `model.bias`
    #: statements). Written by that fit's loop only, whose caller writes it
    #: as the `bias` record; 0 and unread for every other fit.
    var shrunk_start: Float64

    def __init__(
        out self,
        var fold_counts: List[Int],
        var borders: List[List[Float32]],
        var nan_treatment: List[Int],
        var tree_split_offsets: List[Int],
        var split_features: List[Int],
        var split_bins: List[Int],
        var tree_leaf_offsets: List[Int],
        var leaf_values: List[Float32],
        var losses: List[Float64],
        best_iteration: Int,
        stopped_early: Bool,
    ):
        self.shrunk_start = 0.0
        # the former fieldwise initializer's arguments, in field order; the
        # loop record starts empty
        self.fold_counts = fold_counts^
        self.borders = borders^
        self.nan_treatment = nan_treatment^
        self.tree_split_offsets = tree_split_offsets^
        self.split_features = split_features^
        self.split_bins = split_bins^
        self.tree_leaf_offsets = tree_leaf_offsets^
        self.leaf_values = leaf_values^
        self.losses = losses^
        self.best_iteration = best_iteration
        self.stopped_early = stopped_early
        self.fit_loop = FitLoop.empty()

    def n_trees(self) -> Int:
        return len(self.tree_split_offsets) - 1


# ===========================================================================
# THE FOLDS: `two_phase_halving_sum`, `deterministic_sum_lanes_kernel`
# ===========================================================================


def _halving_fold(mut slab: List[Float32]) -> Float32:
    """The halving tree `red[t] += red[t + step]`, `step = N/2 .. 1`
    (`core/pinned_reduce.mojo:103-147`, whose three barriers fold the same
    additions in the same order; `deterministic_sum_lanes_kernel`'s stage at
    `pointwise_targets.mojo:847-858` is the same tree). `len(slab)` is a
    power of two; threads with no data hold 0.0."""
    var step = len(slab) // 2
    while step > 0:
        for t in range(step):
            slab[t] = slab[t] + slab[t + step]
        step //= 2
    return slab[0]


def _halving_fold_live(mut slab: List[Float32], live: Int, width: Int) -> Float32:
    """`_halving_fold` over `width` lanes (a power of two) of which only the
    first `live` can hold anything but +0.0, the same result with work
    proportional to `live`. The caller fills `slab[0:p]`, `p` the least power
    of two at or above `live` (lanes `live..p` at +0.0); lanes at `p` and above
    are never read.

    WHY IT IS THE SAME SUM. Every outer step with `step >= p` adds a lane at
    or above `p` (+0.0: such lanes only ever receive +0.0 + +0.0) onto each
    lane below `p`; after the first of them each lane below `p` is
    `x + 0.0`, and further `+ 0.0` adds change nothing (`x + 0.0` is its own
    fixed point in every rounding and flush mode, -0.0 included). So those
    steps are ONE `+ 0.0` pass over the prefix, kept here, then the steps
    below `p` read only lanes below `p`, exactly the full tree's adds. A
    partition-stats launch at 320 rows spent 90% of a host Ordered tree
    folding lanes that held +0.0 (lane/perf gbdt-small-round2, 2026-09-22)."""
    var p = 1
    while p < live:
        p <<= 1
    if p > width:
        p = width
    if p < width:
        for t in range(p):
            slab[t] = slab[t] + Float32(0.0)
    var step = p // 2
    while step > 0:
        for t in range(step):
            slab[t] = slab[t] + slab[t + step]
        step //= 2
    return slab[0]


def _deterministic_sum_lanes(
    partials: List[Float32], lanes: Int, count: Int
) -> List[Float32]:
    """`deterministic_sum_lanes_kernel[lanes]` (`pointwise_targets.mojo:
    808-863`): thread `t` folds slots `t, t + 256, ...` ascending from 0.0,
    then the 256-lane halving tree, per lane."""
    var out = List[Float32](length=lanes, fill=Float32(0.0))
    for lane in range(lanes):
        var slab = List[Float32](
            length=GBDT_REDUCE_LANES_BLOCK, fill=Float32(0.0)
        )
        for tid in range(GBDT_REDUCE_LANES_BLOCK):
            var acc = Float32(0.0)
            var i = tid
            while i < count:
                acc += partials[i * lanes + lane]
                i += GBDT_REDUCE_LANES_BLOCK
            slab[tid] = acc
        out[lane] = _halving_fold(slab)
    return out^


# ===========================================================================
# THE TARGET KERNEL: `cross_entropy_kernel[has_border=True]`
# ===========================================================================


@fieldwise_init
struct _CeRow(ImplicitlyCopyable, Movable):
    var weighted_direction: Float32
    var weighted_direction_raw: Float32
    var weighted_scale: Float32
    var score: Float32


@always_inline
def _cross_entropy_row(
    target_class: Float32, val: Float32, border: Float32, weight: Float32
) -> _CeRow:
    """The row whose loss term carries the gradient's own weight."""
    return _cross_entropy_row(target_class, val, border, weight, weight)


def _cross_entropy_row(
    target_class: Float32, val: Float32, border: Float32, weight: Float32, loss_weight: Float32
) -> _CeRow:
    """One in-range thread of `cross_entropy_kernel`
    (`pointwise_targets.mojo:947-1054`), term for term: the routed `exp`,
    the clamped probability, the bordered class, the flushed direction and
    scale, and the score with its isfinite fallback, at `loss_weight` (the
    kernel's `bag_loss`; the row's `weight` in every other launch)."""
    # the device kernel's own body (`pointwise_bodies.cross_entropy_row` /
    # `cross_entropy_score`, lane gbdt-one-body 2026-11-23)
    var row = cross_entropy_row[True](target_class, val, border)
    var direction = row.direction
    return _CeRow(
        ftz(weight * direction), weight * direction, ftz(weight * row.scale),
        cross_entropy_score(row, val, loss_weight),
    )


def _logloss_search_pass[bag_loss: Bool = False](
    targets: List[Float32],
    cursor: List[Float32],
    n_rows: Int,
    border: Float32,
    mut stats: List[Float32],
    mut fv_partials: List[Float32],
    mut mag_partials: List[Float32],
    weights: List[Float32] = List[Float32](),
    second_order: Bool = False,
    loss_weights: List[Float32] = List[Float32](),
):
    """`launch_approximate[False]` on Logloss with `compute_fv` and
    `compute_magnitudes` set (`doc_parallel_boosting.mojo:1544-1552`): the
    SEARCH planes (plane 0 the unit weight, plane 1 `ftz(weight * (c - p))`),
    one score partial and two magnitude partials per 256-thread block
    through the halving tree. Out-of-range threads add 0.0. `weights`
    empty is the unit weight; otherwise one weight per row, the kernel's
    `has_weights` arm (plane 0 the row's weight, the direction and score
    scaled by it): sample weights and/or binary class weights, as in `train`.

    `second_order` is `launch_approximate[False, True]`
    (`secondDerAsWeights`, the NewtonL2 / NewtonCosine search planes):
    plane 0 is then `ftz(weight * scale)` and its magnitude bounds that
    plane as stored (`cross_entropy_kernel`'s `plane0`; lane
    gbdt-cpu-rest-4-sym, 2026-11-23, which also makes the Lossguide arm's
    `logloss_search_pass_newton` a call of this one).

    `bag_loss` is the kernel's (audit w1067a): the loss term's weight is the
    row's word of `loss_weights`; chosen at compile time, unread otherwise."""
    # THE SPLIT (lane gbdt-host-par): the unit is one 256-thread device
    # block: it owns its rows' two planes and its three partials, and its
    # halving trees are the kernel's. Blocks go round robin to `_gbdt_units`
    # tasks over the rows' loss terms; a task holds three block slabs.
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var has_weights = len(weights) > 0
    var units = _gbdt_units(blocks, 16 * n_rows)
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    # an empty `weights` is never read (`has_weights` guards it)
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var fv_p = rebind[HostF32Ptr](fv_partials.unsafe_ptr())
    var mag_p = rebind[HostF32Ptr](mag_partials.unsafe_ptr())
    var bag_p = rebind[HostF32Ptr](loss_weights.unsafe_ptr())  # read under `bag_loss` only

    def score_blocks(unit: Int) {imm units, imm blocks, imm n_rows, imm border, imm has_weights, imm second_order, imm targets_p, imm cursor_p, imm weights_p, imm stats_p, imm fv_p, imm mag_p, imm bag_p}:
        var s_score = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var s_w = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var s_g = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var weight = Float32(1.0)
        var b = unit
        while b < blocks:
            for t in range(GBDT_MSE_BLOCK):
                var i = b * GBDT_MSE_BLOCK + t
                # an out-of-range thread adds 0.0 (the slab is reused)
                s_score[t] = Float32(0.0)
                s_w[t] = Float32(0.0)
                s_g[t] = Float32(0.0)
                if i < n_rows:
                    if has_weights:
                        weight = weights_p[unsafe_offset=i]
                    var loss_weight = weight
                    comptime if bag_loss:
                        loss_weight = bag_p[unsafe_offset=i]
                    var r = _cross_entropy_row(
                        targets_p[unsafe_offset=i], cursor_p[unsafe_offset=i], border, weight, loss_weight
                    )
                    var plane0 = weight
                    if second_order:
                        plane0 = r.weighted_scale
                    stats_p[unsafe_offset=i] = plane0
                    stats_p[unsafe_offset=n_rows + i] = r.weighted_direction
                    s_score[t] = r.score
                    s_w[t] = abs(plane0)
                    s_g[t] = abs(r.weighted_direction_raw)
            fv_p[unsafe_offset=b] = _halving_fold(s_score)
            mag_p[unsafe_offset=2 * b] = _halving_fold(s_w)
            mag_p[unsafe_offset=2 * b + 1] = _halving_fold(s_g)
            b += units

    host_parallelize(score_blocks, units)
    _ = len(loss_weights)
    _ = len(stats)
    _ = len(fv_partials)
    _ = len(mag_partials)


def _logloss_value(
    targets: List[Float32], cursor: List[Float32], n_rows: Int, border: Float32,
    weights: List[Float32] = List[Float32](),
) -> Float32:
    """The final learn loss pass (`doc_parallel_boosting.mojo:2199-2211`):
    the same kernel's score partials, folded by
    `deterministic_sum_lanes_kernel[1]`."""
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_partials = List[Float32](length=blocks, fill=Float32(0.0))
    var has_weights = len(weights) > 0
    # THE SPLIT (lane gbdt-host-par): one 256-thread device block per unit
    # (its own halving tree), round robin to `_gbdt_units` tasks; the lane
    # fold over the blocks runs after the join in block order.
    var units = _gbdt_units(blocks, 16 * n_rows)
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    # an empty `weights` is never read (`has_weights` guards it)
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var fv_p = rebind[HostF32Ptr](fv_partials.unsafe_ptr())

    def score_blocks(unit: Int) {imm units, imm blocks, imm n_rows, imm border, imm has_weights, imm targets_p, imm cursor_p, imm weights_p, imm fv_p}:
        var s_score = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var weight = Float32(1.0)
        var b = unit
        while b < blocks:
            for t in range(GBDT_MSE_BLOCK):
                var i = b * GBDT_MSE_BLOCK + t
                # an out-of-range thread adds 0.0 (the slab is reused)
                s_score[t] = Float32(0.0)
                if i < n_rows:
                    if has_weights:
                        weight = weights_p[unsafe_offset=i]
                    s_score[t] = _cross_entropy_row(
                        targets_p[unsafe_offset=i], cursor_p[unsafe_offset=i], border, weight
                    ).score
            fv_p[unsafe_offset=b] = _halving_fold(s_score)
            b += units

    host_parallelize(score_blocks, units)
    return _deterministic_sum_lanes(fv_partials, 1, blocks)[0]


# ===========================================================================
# THE RMSE TARGET KERNEL: `pointwise_target_kernel[OBJECTIVE_RMSE]` and the
# searcher's leaf (moved word for word from gbdt_oracle_rmse.mojo by lane
# pv-gbdt-cpu-cat, 2026-11-22, so `gbdt_host_boost` trains RMSE as well)
# ===========================================================================




@fieldwise_init
struct _RmseRow(ImplicitlyCopyable, Movable):
    var der: Float32
    var score: Float32


def _rmse_row(relev: Float32, val: Float32, weight: Float32) -> _RmseRow:
    """One in-range thread of `pointwise_target_kernel[OBJECTIVE_RMSE,
    estimation=False]` (`pointwise_targets.mojo:696-775`): `target_der` is
    `t - p` (`:421-423`), stored flushed as `ftz(weight * der)`;
    `target_score` is `(t - p) * (t - p)` (`:348-350`), accumulated as
    `-weight * score`."""
    # the bodies the device kernel calls (gbdt/targets/pointwise_bodies.mojo)
    var der = weighted_der[BODY_OBJ_RMSE](relev, val, Float32(0.0), weight)
    var score = weighted_score[BODY_OBJ_RMSE](relev, val, Float32(0.0), weight)
    return _RmseRow(der, score)


def _rmse_search_pass(
    targets: List[Float32],
    cursor: List[Float32],
    n_rows: Int,
    mut stats: List[Float32],
    mut fv_partials: List[Float32],
    mut mag_partials: List[Float32],
    weights: List[Float32] = List[Float32](),
    second_order: Bool = False,
):
    """`launch_approximate[False]` on RMSE with `compute_fv` and
    `compute_magnitudes` set: plane 0 the row's weight (unit when `weights`
    is empty), plane 1 the flushed weighted der, one score partial and two
    magnitude partials per 256-thread block through the halving tree.
    Out-of-range threads add 0.0. `weights` is the kernel's `has_weights`
    arm (`pointwise_target_kernel`), as `_logloss_search_pass`'s.
    `second_order` is the NewtonL2 / NewtonCosine plane 0,
    `weighted_der2[RMSE]` (`ftz(weight * 1)`), as the kernel stores it."""
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    # THE SPLIT (lane gbdt-host-par), the unit of `_logloss_search_pass`:
    # one 256-thread device block owns its rows' two planes and its three
    # partials, and its halving trees are the kernel's. Blocks go round
    # robin to `_gbdt_units` tasks; a task holds three block slabs.
    var units = _gbdt_units(blocks, 8 * n_rows)
    var has_weights = len(weights) > 0
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    # an empty `weights` is never read (`has_weights` guards it)
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var fv_p = rebind[HostF32Ptr](fv_partials.unsafe_ptr())
    var mag_p = rebind[HostF32Ptr](mag_partials.unsafe_ptr())

    def score_blocks(unit: Int) {imm units, imm blocks, imm n_rows, imm has_weights, imm second_order, imm targets_p, imm cursor_p, imm weights_p, imm stats_p, imm fv_p, imm mag_p}:
        var s_score = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var s_w = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var s_g = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var weight = Float32(1.0)
        var b = unit
        while b < blocks:
            for t in range(GBDT_MSE_BLOCK):
                var i = b * GBDT_MSE_BLOCK + t
                # an out-of-range thread adds 0.0 (the slabs are reused)
                s_score[t] = Float32(0.0)
                s_w[t] = Float32(0.0)
                s_g[t] = Float32(0.0)
                if i < n_rows:
                    if has_weights:
                        weight = weights_p[unsafe_offset=i]
                    var r = _rmse_row(targets_p[unsafe_offset=i], cursor_p[unsafe_offset=i], weight)
                    var plane0 = weight
                    if second_order:
                        plane0 = weighted_der2[BODY_OBJ_RMSE](targets_p[unsafe_offset=i], cursor_p[unsafe_offset=i], Float32(0.0), weight)
                    stats_p[unsafe_offset=i] = plane0
                    stats_p[unsafe_offset=n_rows + i] = r.der
                    s_score[t] = r.score
                    s_w[t] = abs(plane0)
                    s_g[t] = abs(r.der)
            fv_p[unsafe_offset=b] = _halving_fold(s_score)
            mag_p[unsafe_offset=2 * b] = _halving_fold(s_w)
            mag_p[unsafe_offset=2 * b + 1] = _halving_fold(s_g)
            b += units

    host_parallelize(score_blocks, units)
    _ = len(targets)
    _ = len(cursor)
    _ = len(weights)
    _ = len(stats)
    _ = len(fv_partials)
    _ = len(mag_partials)


def _rmse_value(
    targets: List[Float32], cursor: List[Float32], n_rows: Int,
    weights: List[Float32] = List[Float32](),
) -> Float32:
    """The final learn loss pass (`doc_parallel_boosting.mojo:2180-2211`):
    the same kernel's score partials (each row's at its weight; unit when
    `weights` is empty), folded by
    `deterministic_sum_lanes_kernel[1]`."""
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_partials = List[Float32](length=blocks, fill=Float32(0.0))
    # THE SPLIT (lane gbdt-host-par): one 256-thread device block per unit
    # (its own halving tree), round robin to `_gbdt_units` tasks; the lane
    # fold over the blocks runs after the join in block order.
    var units = _gbdt_units(blocks, 8 * n_rows)
    var has_weights = len(weights) > 0
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    # an empty `weights` is never read (`has_weights` guards it)
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var fv_p = rebind[HostF32Ptr](fv_partials.unsafe_ptr())

    def score_blocks(unit: Int) {imm units, imm blocks, imm n_rows, imm has_weights, imm targets_p, imm cursor_p, imm weights_p, imm fv_p}:
        var s_score = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var weight = Float32(1.0)
        var b = unit
        while b < blocks:
            for t in range(GBDT_MSE_BLOCK):
                var i = b * GBDT_MSE_BLOCK + t
                # an out-of-range thread adds 0.0 (the slab is reused)
                s_score[t] = Float32(0.0)
                if i < n_rows:
                    if has_weights:
                        weight = weights_p[unsafe_offset=i]
                    s_score[t] = _rmse_row(targets_p[unsafe_offset=i], cursor_p[unsafe_offset=i], weight).score
            fv_p[unsafe_offset=b] = _halving_fold(s_score)
            b += units

    host_parallelize(score_blocks, units)
    _ = len(targets)
    _ = len(cursor)
    _ = len(weights)
    return _deterministic_sum_lanes(fv_partials, 1, blocks)[0]


# ===========================================================================
# THE SEARCHER'S LEAF: `compute_leaf_values_kernel`
# ===========================================================================


def _rmse_leaf_value(w: Float32, g: Float32, l2: Float32) -> Float32:
    """`compute_leaf_values_kernel` for one leaf: the one body both columns
    call (`searcher_leaf_body.searcher_leaf_value`; lane
    gbdt-cpu-rest-4-simple, 2026-11-23, was a term-for-term restatement)."""
    var reg = l2
    return searcher_leaf_value(w, g, reg)


# ===========================================================================
# THE FIXED-POINT SCALE AND THE DITHERED QUANTIZER
# ===========================================================================


def _choose_scale_from_magnitudes(
    w: Float32, g: Float32, row_count: Int
) -> Float32:
    """`choose_scale_kernel` (`histogram_utils.mojo:808-867`), line for line."""
    var m = w
    if g > m:
        m = g
    if m == Float32(0.0):
        return Float32(1.0)
    var limit = Int64((1 << 30) - 1) - Int64(row_count)
    var floor_limit = Int64((1 << 28) - 1)
    if limit < floor_limit:
        limit = floor_limit
    var mbits = bitcast[DType.uint32](m)
    var exp_field = Int((mbits >> 23) & UInt32(0xFF))
    var mant = Int64(Int(mbits & UInt32(0x7FFFFF)))
    var s_int: Int64
    var e2: Int
    if exp_field == 0:
        s_int = mant
        e2 = -149
    else:
        s_int = mant + Int64(1 << 23)
        e2 = exp_field - 150
    var t = 30
    while (s_int << Int64(t)) > limit:
        t -= 1
    var k = t - e2
    var scale = Float32(1.0)
    if k >= 0:
        for _ in range(k):
            scale = scale * Float32(2.0)
    else:
        for _ in range(-k):
            scale = scale * Float32(0.5)
    return scale


def _snap_gradients(
    mut stats: List[Float32], n_rows: Int, stat_count: Int, fixed_scale: Float32
):
    """`snap_gradients_to_scale_kernel` (`kernel/histogram_utils.mojo`,
    lane/sym-quality): every gradient plane (1 .. stat_count - 1, line
    `n_rows`) onto the tree's fixed-point grid, keyed on the depth-0
    position (the row), dequantized as `fixed_to_float_kernel` does. The
    device launches it right after the tree's scale and before the score
    std dev and the first histogram; every host twin calls this there."""
    # THE SPLIT (lane gbdt-host-par): every (row, plane) is its own
    # statement (the device thread's); rows in `_gbdt_units` contiguous
    # ranges.
    var units = _gbdt_units(n_rows, 8 * n_rows * max(stat_count - 1, 1))
    var chunk = host_predict_chunk(n_rows, units)
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm stat_count, imm fixed_scale, imm stats_p}:
        for pos in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            var u = hist2_dither(pos)
            for st in range(1, stat_count):
                var q = hist2_quantize(stats_p[unsafe_offset=st * n_rows + pos], fixed_scale, u)
                var v = Float32(0.0)
                if q != Int32(0):
                    v = ftz(Float32(Int(q)) / fixed_scale)
                stats_p[unsafe_offset=st * n_rows + pos] = v

    host_parallelize(rows, units)
    _ = len(stats)


def _snap_plane(mut plane: List[Float32], n: Int, fixed_scale: Float32, offset: Int = 0):
    """`snap_plane_to_scale_kernel` (`kernel/histogram_utils.mojo`,
    lane/sym-quality): the pointwise searcher's gradient plane onto the
    tree's fixed-point grid, keyed on the plane index. Every index is its
    own statement; the indices run in `_gbdt_units` contiguous ranges.
    `offset` is where index 0 of the plane sits in `plane` (lane
    gbdt-one-body: the gradient plane of a two-plane stats list); the
    dither stays keyed on the plane index."""
    var units = _gbdt_units(n, 8 * n)
    var chunk = host_predict_chunk(n, units)
    var plane_p = rebind[HostF32Ptr](plane.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n, imm fixed_scale, imm plane_p, imm offset}:
        for i in range(unit * chunk, min(n, (unit + 1) * chunk)):
            var q = hist2_quantize(plane_p[unsafe_offset=offset + i], fixed_scale, hist2_dither(i))
            var v = Float32(0.0)
            if q != Int32(0):
                v = ftz(Float32(Int(q)) / fixed_scale)
            plane_p[unsafe_offset=offset + i] = v

    host_parallelize(rows, units)
    _ = len(plane)


# ===========================================================================
# THE GRID: borders, NaN treatment, the compressed index
# ===========================================================================


struct GbdtHostGrid(Movable):
    var borders: List[List[Float32]]
    var fold_counts: List[Int]
    var nan_treatment: List[Int]
    #: (lane w1089b) the input feature each column comes from, as `train`
    #: hands it to the device fit: the categorical prelude's; empty where a
    #: column is a feature. Read by the draw of a tree's features
    var source: List[Int]

    def __init__(
        out self,
        var borders: List[List[Float32]],
        var fold_counts: List[Int],
        var nan_treatment: List[Int],
        var source: List[Int] = List[Int](),
    ):
        self.borders = borders^
        self.fold_counts = fold_counts^
        self.nan_treatment = nan_treatment^
        self.source = source^


def _gls_host_grid(
    x_colmajor: List[Float32],
    n_rows: Int,
    n_features: Int,
    border_count: Int,
    sn: Int,
    random_seed: UInt64,
    nan_mode: Int,
    border_type: Int = BORDER_TYPE_GREEDY_LOG_SUM,
) raises -> GbdtHostGrid:
    """`gbdt/grid_creator/gls_borders_device.mojo::device_float_borders` on
    host memory, the same functions per column: the Feistel subsample
    (`border_sample_row`), the flushed twiddled keys (`border_key`, NaN
    last and counted), an ascending key sort, `ComputeNanMode` over the
    column's NaN flag (the full column on the sampled path), and
    `gls_column` over the soft-binary64 `log(w + 1e-8)` table; the six
    other border types run `border_types.border_type_column` over the
    type's `border_table_entry` table (cpu-gpu-cleanup w2-trees)."""
    var sampled = sn < n_rows
    var key = generate_seed_for_borders(random_seed)
    var logtab = List[UInt64](length=sn + 1, fill=UInt64(0))
    var ltp = rebind[MutPointer[UInt64, MutAnyOrigin]](logtab.unsafe_ptr())
    comptime LT_CHUNK = 4096
    var lt_tasks = (sn + 1 + LT_CHUNK - 1) // LT_CHUNK

    def _lt_task(t: Int) {imm ltp, imm sn, imm border_type}:
        var lo = t * LT_CHUNK
        var hi = min(lo + LT_CHUNK, sn + 1)
        for w in range(lo, hi):
            ltp[unsafe_offset=w] = border_table_entry(w, border_type)

    # an entry: a logarithm in integer arithmetic (core/soft_f64.mojo), some forty operations of some twenty-five each
    host_parallelize_pool_env(_lt_task, lt_tasks, 1024 * (sn + 1))
    var idx = List[UInt32](length=max(sn, 1), fill=UInt32(0))
    if sampled:
        for i in range(sn):
            idx[i] = UInt32(border_sample_row(i, n_rows, key))
    var out_cap = border_count + 1
    var heap_cap = border_count + 2
    var flat = List[Float32](length=n_features * out_cap, fill=Float32(0.0))
    var counts = List[Int](length=n_features, fill=0)
    var modes = List[Int](length=n_features, fill=0)
    var xp = rebind[MutPointer[Float32, MutUntrackedOrigin]](x_colmajor.unsafe_ptr())
    var ip = rebind[MutPointer[UInt32, MutUntrackedOrigin]](idx.unsafe_ptr())
    var fp = rebind[MutPointer[Float32, MutAnyOrigin]](flat.unsafe_ptr())
    var cp = rebind[MutPointer[Int, MutUntrackedOrigin]](counts.unsafe_ptr())
    var mp = rebind[MutPointer[Int, MutUntrackedOrigin]](modes.unsafe_ptr())

    var exact = (
        border_type == BORDER_TYPE_MAX_LOG_SUM
        or border_type == BORDER_TYPE_MIN_ENTROPY
    )

    def _col(f: Int) {imm xp, imm ip, imm fp, imm cp, imm mp, imm ltp, imm n_rows, imm sn, imm sampled, imm out_cap, imm heap_cap, imm border_count, imm nan_mode, imm border_type, imm exact}:
        var keys = List[UInt32](capacity=sn)
        var nan_s = 0
        for i in range(sn):
            var row = Int(ip[unsafe_offset=i]) if sampled else i
            var k = border_key(xp[unsafe_offset=f * n_rows + row])
            if k == GLS_NAN_KEY:
                nan_s += 1
            keys.append(k)
        var has_nan = nan_s > 0
        if sampled:
            has_nan = False
            for r in range(n_rows):
                var v = xp[unsafe_offset=f * n_rows + r]
                if v != v:
                    has_nan = True
                    break
        sort(keys)
        var m = NAN_MODE_FORBIDDEN
        if has_nan:
            if nan_mode == NAN_MODE_FORBIDDEN:
                mp[unsafe_offset=f] = -1
                return
            m = nan_mode
        var budget = border_count
        if m != NAN_MODE_FORBIDDEN:
            budget -= 1
        var hs = List[Int32](length=heap_cap, fill=Int32(0))
        var he = List[Int32](length=heap_cap, fill=Int32(0))
        var hp = List[Int32](length=heap_cap, fill=Int32(0))
        var hsc = List[UInt64](length=heap_cap, fill=UInt64(0))
        var nb: Int
        if border_type == BORDER_TYPE_GREEDY_LOG_SUM:
            nb = gls_column(
                rebind[MutPointer[UInt32, MutAnyOrigin]](keys.unsafe_ptr()),
                sn - nan_s, budget, ltp,
                rebind[MutPointer[Int32, MutAnyOrigin]](hs.unsafe_ptr()),
                rebind[MutPointer[Int32, MutAnyOrigin]](he.unsafe_ptr()),
                rebind[MutPointer[Int32, MutAnyOrigin]](hp.unsafe_ptr()),
                rebind[MutPointer[UInt64, MutAnyOrigin]](hsc.unsafe_ptr()),
                fp.unsafe_offset(f * out_cap),
            )
        else:
            # the device kernel's scratch planes, sized as
            # `device_float_borders` sizes them
            var f64s = List[UInt64](length=max(1, 4 * sn if exact else 1), fill=UInt64(0))
            var i32s = List[Int32](
                length=max(1, exact_i32_words(sn, border_count) if exact else 1),
                fill=Int32(0),
            )
            var uq = List[Float32](length=max(1, sn if exact else 1), fill=Float32(0.0))
            nb = border_type_column(
                border_type,
                rebind[MutPointer[UInt32, MutAnyOrigin]](keys.unsafe_ptr()),
                sn - nan_s, budget, ltp,
                rebind[MutPointer[Int32, MutAnyOrigin]](hs.unsafe_ptr()),
                rebind[MutPointer[Int32, MutAnyOrigin]](he.unsafe_ptr()),
                rebind[MutPointer[Int32, MutAnyOrigin]](hp.unsafe_ptr()),
                rebind[MutPointer[UInt64, MutAnyOrigin]](hsc.unsafe_ptr()),
                rebind[MutPointer[UInt64, MutAnyOrigin]](f64s.unsafe_ptr()),
                rebind[MutPointer[Int32, MutAnyOrigin]](i32s.unsafe_ptr()),
                rebind[MutPointer[Float32, MutAnyOrigin]](uq.unsafe_ptr()),
                fp.unsafe_offset(f * out_cap),
            )
            _ = len(f64s)
            _ = len(i32s)
            _ = len(uq)
        _ = len(keys)
        _ = len(hs)
        _ = len(he)
        _ = len(hp)
        _ = len(hsc)
        cp[unsafe_offset=f] = nb
        mp[unsafe_offset=f] = m

    host_parallelize_pool_env(_col, n_features, n_features * (32 * sn + 2 * n_rows))
    _ = len(logtab)
    _ = len(idx)
    var borders = List[List[Float32]]()
    var fold_counts = List[Int]()
    var nan_treatment = List[Int]()
    for f in range(n_features):
        if modes[f] < 0:
            raise Error(
                "There are nan factors and nan values for float features are"
                " not allowed. Set nan_mode != Forbidden."
            )
        var bs = List[Float32]()
        if modes[f] == NAN_MODE_MIN:
            bs.append(Float32(-3.4028234663852886e38))
        for b in range(counts[f]):
            bs.append(flat[f * out_cap + b])
        if modes[f] == NAN_MODE_MAX:
            bs.append(Float32(3.4028234663852886e38))
        fold_counts.append(len(bs))
        borders.append(bs^)
        # The treatment of the nan_mode the fit was given, as
        # `gbdt/train.mojo`'s device grid records it (the host column and the
        # device columns change together): a column with no NaN in the learn
        # rows takes Min's AsFalse or Max's AsTrue too, with no NaN border, so
        # a predict accepts a missing value there. `modes[f]` is `nan_mode` or
        # Forbidden here (a refused column raised above).
        nan_treatment.append(nan_value_treatment(nan_mode))
    return GbdtHostGrid(borders^, fold_counts^, nan_treatment^)


def gbdt_host_grid(
    x_colmajor: List[Float32],
    n_rows: Int,
    n_features: Int,
    border_count: Int,
    border_build_max_samples: Int,
    random_seed: UInt64,
    nan_mode: Int,
    border_type: Int = BORDER_TYPE_GREEDY_LOG_SUM,
) raises -> GbdtHostGrid:
    """`_quantize_training_columns` for an all-float, one-permutation fit:
    `_gls_host_grid`, the device border build (`device_float_borders`) on
    host memory, for every `feature_border_type`."""
    var border_sample_n = n_rows
    if border_build_max_samples > 0 and border_build_max_samples < n_rows:
        border_sample_n = border_build_max_samples
    # lane hr2-gbdt-host (GreedyLogSum) and cpu-gpu-cleanup w2-trees (the
    # six others): the device border build's definition, every type
    return _gls_host_grid(
        x_colmajor, n_rows, n_features, border_count, border_sample_n,
        random_seed, nan_mode, border_type,
    )


def _binarize_columns(
    x_colmajor: List[Float32],
    n_rows: Int,
    n_features: Int,
    grid: GbdtHostGrid,
    layout: CompressedIndexLayout,
) raises -> List[UInt32]:
    """`_build_cindex_from_columns` and `binarize_float_feature_kernel`
    (`gbdt/train.mojo:549-592`, `binarize.mojo:83-160`): a feature with no
    borders keeps zero bits; a NaN under `AsIs` is refused, otherwise
    substituted; the bin is the count of borders the value exceeds."""
    var cindex = List[UInt32](length=n_rows * layout.columns, fill=UInt32(0))
    # THE SPLIT (lane gbdt-host-par): features packed into one column share
    # its words, so the unit is a ROW range (it owns its rows' words in
    # every column); inside a range the features run in order, each over
    # the range's rows of its own column (the column-major read). Integer
    # work only: compares, a mask, a shift and an OR. A task cannot raise:
    # it records the first feature (its loop's order, so its lowest) that
    # met a NaN under `AsIs` and stops; the lowest over the tasks is the
    # feature the one ascending pass refused.
    var f_ids = List[Int]()
    var f_nb = List[Int]()
    var f_borders = List[Int]()
    var f_as_is = List[Int]()
    var f_sub = List[Float32]()
    var f_base = List[Int]()
    var f_mask = List[UInt32]()
    var f_shift = List[UInt32]()
    for f in range(n_features):  # driver-loop: over the features (one descriptor each)
        var nb = len(grid.borders[f])
        if nb == 0:
            continue
        ref cf = layout.features[f]
        var treat = grid.nan_treatment[f]
        f_ids.append(f)
        f_nb.append(nb)
        f_borders.append(Int(grid.borders[f].unsafe_ptr()))
        f_as_is.append(1 if treat == NAN_TREATMENT_AS_IS else 0)
        f_sub.append(nan_substitution(treat))
        f_base.append(Int(cf.offset) * n_rows)
        f_mask.append(UInt32(cf.mask))
        f_shift.append(UInt32(cf.shift))
    var n_live = len(f_ids)
    if n_live == 0 or n_rows == 0:
        return cindex^
    var units = _gbdt_units(n_rows, 8 * n_rows * n_live)
    var chunk = host_predict_chunk(n_rows, units)
    var refused = List[Int](length=units, fill=n_features)
    var x_p = rebind[HostF32Ptr](x_colmajor.unsafe_ptr())
    var c_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var ids_p = rebind[GbdtIntPtr](f_ids.unsafe_ptr())
    var nb_p = rebind[GbdtIntPtr](f_nb.unsafe_ptr())
    var borders_p = rebind[GbdtIntPtr](f_borders.unsafe_ptr())
    var as_is_p = rebind[GbdtIntPtr](f_as_is.unsafe_ptr())
    var sub_p = rebind[HostF32Ptr](f_sub.unsafe_ptr())
    var base_p = rebind[GbdtIntPtr](f_base.unsafe_ptr())
    var mask_p = rebind[HostU32Ptr](f_mask.unsafe_ptr())
    var shift_p = rebind[HostU32Ptr](f_shift.unsafe_ptr())
    var refused_p = rebind[GbdtIntPtr](refused.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm n_live, imm x_p, imm c_p, imm ids_p, imm nb_p, imm borders_p, imm as_is_p, imm sub_p, imm base_p, imm mask_p, imm shift_p, imm refused_p}:
        var first = unit * chunk
        var stop = min(n_rows, (unit + 1) * chunk)
        for k in range(n_live):
            var f = ids_p[unsafe_offset=k]
            var nb = nb_p[unsafe_offset=k]
            var borders = HostF32Ptr(unsafe_from_address=borders_p[unsafe_offset=k])
            var as_is = as_is_p[unsafe_offset=k] != 0
            var sub = sub_p[unsafe_offset=k]
            var base = base_p[unsafe_offset=k]
            var mask = mask_p[unsafe_offset=k]
            var shift = shift_p[unsafe_offset=k]
            for r in range(first, stop):
                var v = x_p[unsafe_offset=f * n_rows + r]
                if v != v:
                    if as_is:
                        refused_p[unsafe_offset=unit] = f
                        return
                    v = sub
                # the borders of a feature are ascending.  The device
                # kernel's answer is the number of borders STRICTLY below
                # `v`, i.e. lower_bound(v).  A linear walk used to repeat as
                # many as 128 comparisons for every row of every host fit;
                # binary search returns the same insertion point in
                # ceil(log2(nb)) comparisons.  Keep the comparison written
                # as `border < v` so signed zero and equality retain the
                # exact `v > border` semantics above.
                var index = UInt32(0)
                comptime if GBDT_HOST_BINARIZE_LINEAR:
                    for b in range(nb):
                        if v > borders[unsafe_offset=b]:
                            index += 1
                else:
                    var lo = 0
                    var hi = nb
                    while lo < hi:
                        var mid = lo + (hi - lo) // 2
                        if borders[unsafe_offset=mid] < v:
                            lo = mid + 1
                        else:
                            hi = mid
                    index = UInt32(lo)
                c_p[unsafe_offset=base + r] = c_p[unsafe_offset=base + r] | ((index & mask) << shift)

    host_parallelize(rows, units)
    var bad = n_features
    for unit in range(units):  # driver-loop: over the tasks' refusals
        if refused[unit] < bad:
            bad = refused[unit]
    if bad < n_features:
        raise Error(
            "There are NaNs in feature number " + String(bad)
            + " but there were no NaNs in the learn dataset"
        )
    _ = len(f_ids)
    _ = len(f_nb)
    _ = len(f_borders)
    _ = len(f_as_is)
    _ = len(f_sub)
    _ = len(f_base)
    _ = len(f_mask)
    _ = len(f_shift)
    return cindex^


# ===========================================================================
# THE HISTOGRAMS
# ===========================================================================


#: The pointers a host task reads the fit's lists through (the task of a
#: `host_parallelize` split captures addresses, never a list); the owner is
#: named again after the join.
comptime GbdtIntPtr = MutPointer[Int, MutUntrackedOrigin]
comptime GbdtI32Ptr = MutPointer[Int32, MutUntrackedOrigin]
comptime GbdtU64Ptr = MutPointer[UInt64, MutUntrackedOrigin]


def _gbdt_units(items: Int, work: Int) -> Int:
    """The task count of a host GBDT split over `items` independent units
    whose whole work is `work` scalar element operations: one task per core
    (`host_predict_workers`: MOJOLEARN_CPU_THREADS, else the physical cores
    under the cgroup quota), never more than `items`, every task at least
    `HOST_MIN_TASK_WORK` operations (below twice that the call stays on the
    calling thread). Every unit's fold is its own, so the count moves no
    bit; the tasks run in the calling thread's floating-point environment
    (`host_parallelize`), the one these statements always ran in.

    THE NESTED RULE. A host fit is also run from inside a pool task: the
    member set and the model-selection units fit their members on one host
    task per core (`bindings/member_set_door.mojo`,
    `bindings/msel_member_units_door.mojo`: bagging, stacking, voting,
    cross-validation and search on a CPU route). A split launched from a
    pool task is not run inline by the pool: its tasks are queued behind the
    outer ones and the calling worker blocks until they finish
    (`core/host_parallel.mojo`, NESTED REGIONS). So while any region is open
    (`host_nested_units`) the count is ONE: the split's whole range runs on the
    calling worker, in the environment the outer task installed. The outer
    split already has one runnable task per core, so no core is given up,
    there is never a second launch from inside a task (no deadlock) and
    never more runnable threads than cores. Every split of the host GBDT fit
    takes its count here or through `host_nested_units` (the ordered and
    tree-CTR files), or launches through `host_parallelize_items` /
    `host_parallelize_pool_env`, which apply the same rule themselves, so
    the rule holds for the whole fit."""
    return host_nested_units(host_predict_task_count_work(items, work))


def _one_byte_rows(
    lo: Int,
    hi: Int,
    n_f: Int,
    total: Int,
    stat_count: Int,
    n_rows: Int,
    fixed_scale: Float32,
    row_index: GbdtIntPtr,
    stats: HostF32Ptr,
    cindex: HostU32Ptr,
    f_base: GbdtIntPtr,
    f_shift: HostU32Ptr,
    f_mask: HostU32Ptr,
    folds: HostU32Ptr,
    fold_offset: HostU32Ptr,
    q: GbdtI32Ptr,
    acc: GbdtI32Ptr,
):
    """Positions `[lo, hi)` of one leaf added to `acc[stat * total + cell]`:
    every (row, stat) is `hist2_quantize(stat, scale, hist2_dither(position))`
    and every add is an Int32 add (`q` is `stat_count` scratch words)."""
    for pos in range(lo, hi):
        var row = row_index[unsafe_offset=pos]
        var u = hist2_dither(pos)
        for s in range(stat_count):
            q[unsafe_offset=s] = hist2_quantize(stats[unsafe_offset=s * n_rows + pos], fixed_scale, u)
        for k in range(n_f):
            var word = cindex[unsafe_offset=f_base[unsafe_offset=k] + row]
            var bin = Int((word >> f_shift[unsafe_offset=k]) & f_mask[unsafe_offset=k])
            if bin < Int(folds[unsafe_offset=k]):
                var at = Int(fold_offset[unsafe_offset=k]) + bin
                for s in range(stat_count):
                    acc[unsafe_offset=s * total + at] = acc[unsafe_offset=s * total + at] + q[unsafe_offset=s]


def _one_byte_cells(
    acc: GbdtI32Ptr, cells: Int, fixed_scale: Float32, dst: HostF32Ptr
):
    """`write_reduces_from_fixed_kernel[False]` over `cells` Int32 sums:
    `ftz(Float32(Int(q)) / scale)` when `q != 0`, else 0.0."""
    for c in range(cells):
        var qq = acc[unsafe_offset=c]
        var val = Float32(0.0)
        if qq != Int32(0):
            val = ftz(Float32(Int(qq)) / fixed_scale)
        dst[unsafe_offset=c] = val


def _one_byte_block_n(
    blk: PolicyBlock,
    block_first_bin: Int,
    hist_cells: Int,
    stat_count: Int,
    compute_ids: List[Int],
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    layout: CompressedIndexLayout,
    n_rows: Int,
    fixed_scale: Float32,
    mut hist: List[Float32],
):
    """A ONE-BYTE block on the IDENTICAL shared-Int32 route
    (`launch_one_byte_arms[False, True, ...]`, `greedy_search_helper.mojo:
    2013-2107`, `hist2_one_byte_gather_kernel` at 5/6/7 bits and
    `hist2_8bit_gather_kernel` at 8) at `stat_count` planes: every
    (row, stat) is `hist2_quantize(stat, scale, hist2_dither(position))`,
    added to its (stat, feature, bin) cell when the bin is one the writeback
    reads (`bin < folds`; a `bin == 1 << bits` skip mark is never below
    `folds`), and every add is an Int32 add, so the replica and group layout
    moves no bit. The cell is `write_reduces_from_fixed_kernel[False]`'s
    (`histogram_utils.mojo:774-805`): `ftz(Float32(Int(q)) / scale)` when
    `q != 0`, else 0.0.

    THE SPLIT (lane gbdt-host-par). The unit is a PIECE: a run of at most
    `ceil(level rows / tasks)` consecutive positions of one computed leaf.
    A leaf that is one piece is summed and written by its task. A leaf cut
    into several pieces sums each piece into that piece's own Int32 cells,
    and a second split adds a leaf's pieces cell by cell and writes them.
    The device adds the same Int32 words in whatever order its threads and
    replicas meet (wrapping adds commute and associate), so the piece
    boundaries, like the device's replica layout, move no bit; the float
    conversion is one statement per cell after the last add. The task count
    is `_gbdt_units` over the pieces at `rows x (features + planes)`
    operations; the pieces of the cut leaves are at most twice the task
    count, so the piece cells stay within `2 x tasks x planes x block bins`
    Int32 words."""
    var n_f = blk.count()
    var total = 0
    for k in range(n_f):
        total += Int(blk.folds[k])
    var n_compute = len(compute_ids)
    if n_compute == 0 or total == 0:
        return
    var f_base = List[Int](length=n_f, fill=0)
    var f_shift = List[UInt32](length=n_f, fill=UInt32(0))
    var f_mask = List[UInt32](length=n_f, fill=UInt32(0))
    for k in range(n_f):
        ref cf = layout.features[blk.feature_ids[k]]
        f_base[k] = Int(cf.offset) * n_rows
        f_shift[k] = UInt32(cf.shift)
        f_mask[k] = UInt32(cf.mask)
    var level_rows = 0
    for j in range(n_compute):
        level_rows += p_sz[compute_ids[j]]
    var units = _gbdt_units(
        max(level_rows, n_compute), level_rows * (n_f + stat_count)
    )
    var piece_rows = max(1, (level_rows + units - 1) // units)
    # the pieces: (computed leaf, first position, end position, cut slot or
    # -1 for a leaf that is one piece)
    var pc_leaf = List[Int]()
    var pc_lo = List[Int]()
    var pc_hi = List[Int]()
    var pc_cut = List[Int]()
    # the cut leaves: (computed leaf, first cut slot, cut slots)
    var cut_leaf = List[Int]()
    var cut_first = List[Int]()
    var cut_count = List[Int]()
    var n_cut = 0
    for j in range(n_compute):
        var slot = compute_ids[j]
        var off = p_off[slot]
        var sz = p_sz[slot]
        var n_pc = (sz + piece_rows - 1) // piece_rows
        if n_pc <= 1:
            pc_leaf.append(j)
            pc_lo.append(off)
            pc_hi.append(off + sz)
            pc_cut.append(-1)
            continue
        cut_leaf.append(j)
        cut_first.append(n_cut)
        cut_count.append(n_pc)
        for c in range(n_pc):
            pc_leaf.append(j)
            pc_lo.append(off + c * piece_rows)
            pc_hi.append(min(off + (c + 1) * piece_rows, off + sz))
            pc_cut.append(n_cut + c)
        n_cut += n_pc
    var n_pieces = len(pc_leaf)
    var plane = stat_count * total
    var cut_acc = List[Int32](length=max(1, n_cut * plane), fill=Int32(0))
    var task_units = min(units, n_pieces)

    var ids_p = rebind[GbdtIntPtr](compute_ids.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var cindex_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var base_p = rebind[GbdtIntPtr](f_base.unsafe_ptr())
    var shift_p = rebind[HostU32Ptr](f_shift.unsafe_ptr())
    var mask_p = rebind[HostU32Ptr](f_mask.unsafe_ptr())
    var folds_p = rebind[HostU32Ptr](blk.folds.unsafe_ptr())
    var fold_off_p = rebind[HostU32Ptr](blk.fold_offset.unsafe_ptr())
    var leaf_p = rebind[GbdtIntPtr](pc_leaf.unsafe_ptr())
    var lo_p = rebind[GbdtIntPtr](pc_lo.unsafe_ptr())
    var hi_p = rebind[GbdtIntPtr](pc_hi.unsafe_ptr())
    var cut_p = rebind[GbdtIntPtr](pc_cut.unsafe_ptr())
    var acc_p = rebind[GbdtI32Ptr](cut_acc.unsafe_ptr())
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())

    def pieces(unit: Int) {imm task_units, imm n_pieces, imm n_f, imm total, imm plane, imm stat_count, imm n_rows, imm fixed_scale, imm hist_cells, imm block_first_bin, imm ids_p, imm row_p, imm stats_p, imm cindex_p, imm base_p, imm shift_p, imm mask_p, imm folds_p, imm fold_off_p, imm leaf_p, imm lo_p, imm hi_p, imm cut_p, imm acc_p, imm hist_p}:
        # the task's own cells, for the leaves that are one piece
        var own = List[Int32](length=plane, fill=Int32(0))
        var q = List[Int32](length=stat_count, fill=Int32(0))
        var own_p = rebind[GbdtI32Ptr](own.unsafe_ptr())
        var q_p = rebind[GbdtI32Ptr](q.unsafe_ptr())
        var piece = unit
        while piece < n_pieces:
            var cut = cut_p[unsafe_offset=piece]
            if cut >= 0:
                _one_byte_rows(
                    lo_p[unsafe_offset=piece], hi_p[unsafe_offset=piece], n_f, total, stat_count, n_rows,
                    fixed_scale, row_p, stats_p, cindex_p, base_p, shift_p,
                    mask_p, folds_p, fold_off_p, q_p, acc_p.unsafe_offset(cut * plane),
                )
            else:
                for c in range(plane):
                    own_p[unsafe_offset=c] = Int32(0)
                _one_byte_rows(
                    lo_p[unsafe_offset=piece], hi_p[unsafe_offset=piece], n_f, total, stat_count, n_rows,
                    fixed_scale, row_p, stats_p, cindex_p, base_p, shift_p,
                    mask_p, folds_p, fold_off_p, q_p, own_p,
                )
                var slot = ids_p[unsafe_offset=leaf_p[unsafe_offset=piece]]
                for z in range(stat_count):
                    _one_byte_cells(
                        own_p.unsafe_offset(z * total), total, fixed_scale,
                        hist_p.unsafe_offset(
                            slot * stat_count * hist_cells + z * hist_cells
                            + block_first_bin
                        ),
                    )
            piece += task_units
        _ = len(own)
        _ = len(q)

    host_parallelize(pieces, task_units)

    # the cut leaves: (leaf, plane) is the unit; a cell is the Int32 sum of
    # its pieces, then the one conversion
    var n_cut_leaves = len(cut_leaf)
    if n_cut_leaves > 0:
        var merge_items = n_cut_leaves * stat_count
        var merge_units = _gbdt_units(merge_items, n_cut * plane)
        var cl_p = rebind[GbdtIntPtr](cut_leaf.unsafe_ptr())
        var cf_p = rebind[GbdtIntPtr](cut_first.unsafe_ptr())
        var cc_p = rebind[GbdtIntPtr](cut_count.unsafe_ptr())

        def merge(unit: Int) {imm merge_units, imm merge_items, imm total, imm plane, imm stat_count, imm fixed_scale, imm hist_cells, imm block_first_bin, imm ids_p, imm cl_p, imm cf_p, imm cc_p, imm acc_p, imm hist_p}:
            var item = unit
            while item < merge_items:
                var leaf = item // stat_count
                var z = item % stat_count
                var first = acc_p.unsafe_offset(cf_p[unsafe_offset=leaf] * plane + z * total)
                for c in range(1, cc_p[unsafe_offset=leaf]):
                    var more = acc_p.unsafe_offset((cf_p[unsafe_offset=leaf] + c) * plane + z * total)
                    for cell in range(total):
                        first[unsafe_offset=cell] = first[unsafe_offset=cell] + more[unsafe_offset=cell]
                var slot = ids_p[unsafe_offset=cl_p[unsafe_offset=leaf]]
                _one_byte_cells(
                    first, total, fixed_scale,
                    hist_p.unsafe_offset(
                        slot * stat_count * hist_cells + z * hist_cells
                        + block_first_bin
                    ),
                )
                item += merge_units

        host_parallelize(merge, merge_units)
        _ = len(cut_leaf)
        _ = len(cut_first)
        _ = len(cut_count)
    # the tasks read these through pointers: named again past the joins
    _ = len(f_base)
    _ = len(f_shift)
    _ = len(f_mask)
    _ = len(pc_leaf)
    _ = len(pc_lo)
    _ = len(pc_hi)
    _ = len(pc_cut)
    _ = len(cut_acc)


def _one_byte_block(
    blk: PolicyBlock,
    block_first_bin: Int,
    hist_cells: Int,
    compute_ids: List[Int],
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    layout: CompressedIndexLayout,
    n_rows: Int,
    fixed_scale: Float32,
    mut hist: List[Float32],
):
    """`_one_byte_block_n` at the two search planes."""
    _one_byte_block_n(
        blk, block_first_bin, hist_cells, 2, compute_ids, p_off, p_sz,
        row_index, stats, cindex, layout, n_rows, fixed_scale, hist,
    )


def _half_byte_slot(ci: UInt32, tid: Int, i: Int) -> Int:
    """`slice_offset(tid) + add_point_slot(ci, tid, i)`
    (`point_hist_half_byte_template.mojo:182-269`)."""
    var f = (tid + i) & 7
    var bin = Int((ci >> UInt32(28 - 4 * f)) & UInt32(15))
    bin <<= 5
    bin += f
    return 512 * (tid // 32) + (tid & 24) + bin


def _half_byte_one_block(
    local_block_idx: Int,
    active_block_count: Int,
    p_offset: Int,
    p_size: Int,
    stat_id: Int,
    column: Int,
    row_index: GbdtIntPtr,
    stats: HostF32Ptr,
    cindex: HostU32Ptr,
    n_rows: Int,
    dst: HostF32Ptr,
):
    """ONE grid block of `half_byte_hist_gather_kernel` (`hist_half_byte.mojo:
    592-930`; the direct kernel at depth 0 is the same arithmetic over the
    identity index), up to its `Reduce()`: writes the 128 stage-2 cells,
    `dst[feature + 8 * fold]`. It reads the fit's lists through pointers and
    writes `dst` only, so one grid block is one task of `_hist_stage2`.

    THE ORDER OF THE FLOAT ADDS IS THE ONE THE BARRIERS FIX. Every thread of
    the block makes the same number of turn syncs (DEVIATION 2600's peel
    bound, the uniform striped count), so sync window `w` of every thread
    coincides: head point turns 0..7, tail point turns 8..15, then turns
    `16 + 8 * it + i`. Within one window the 8 lanes of a tile write 8
    distinct features, and different tiles write different replicas, so a
    cell is written by at most one thread per window, in that thread's
    point order. Looping window, then thread, then point reproduces every
    cell's add sequence, the 0.0 adds of rows a thread does not own
    included."""
    var smem = List[Float32](
        length=GBDT_HB_BLOCK * GBDT_HB_FLOATS, fill=Float32(0.0)
    )
    comptime ALIGN_SIZE = GBDT_HB_LOAD * GBDT_HB_LANES * 1
    var head_len = p_size
    var to_align = ALIGN_SIZE - (p_offset % ALIGN_SIZE)
    if to_align < head_len:
        head_len = to_align
    if head_len < 0:
        head_len = 0
    var body_size = p_size - head_len
    if body_size < 0:
        body_size = 0
    var tail_len = body_size % ALIGN_SIZE
    var tail_start = p_offset + head_len + (body_size - tail_len)

    # the peel (`hist_half_byte.mojo:698-736`): one trip per thread, since
    # PEEL_END is 512 and every thread starts at its own index
    for phase in range(2):
        var plen = head_len if phase == 0 else tail_len
        var pstart = p_offset if phase == 0 else tail_start
        for i in range(8):
            for t in range(GBDT_HB_BLOCK):
                var ci = UInt32(0)
                var st = Float32(0.0)
                if local_block_idx == 0 and t < plen:
                    var pos = pstart + t
                    ci = cindex[unsafe_offset=column * n_rows + row_index[unsafe_offset=pos]]
                    st = stats[unsafe_offset=stat_id * n_rows + pos]
                var s = _half_byte_slot(ci, t, i)
                smem[s] = ftz(smem[s] + st)

    # the striped loop (`:738-900`)
    var aligned_offset = p_offset + head_len
    var aligned_size = body_size - tail_len
    var warps_per_block = GBDT_HB_BLOCK // GBDT_HB_LANES
    var entries_per_warp = GBDT_HB_LANES * 1 * GBDT_HB_LOAD
    var stripe_size = entries_per_warp * warps_per_block * active_block_count
    var max_iters = (aligned_size + stripe_size - 1) // stripe_size
    if max_iters < 1:
        max_iters = 1
    var bases = List[Int](length=GBDT_HB_BLOCK, fill=0)
    var iter_counts = List[Int](length=GBDT_HB_BLOCK, fill=0)
    for t in range(GBDT_HB_BLOCK):
        var global_warp_id = local_block_idx * warps_per_block + (
            t // GBDT_HB_LANES
        )
        var remaining = aligned_size - global_warp_id * entries_per_warp
        if remaining < 0:
            remaining = 0
        var local_idx = (t & (GBDT_HB_LANES - 1)) * GBDT_HB_LOAD
        bases[t] = aligned_offset + global_warp_id * entries_per_warp + local_idx
        iter_counts[t] = (remaining - local_idx + stripe_size - 1) // stripe_size
    for it in range(max_iters):
        for i in range(8):
            for t in range(GBDT_HB_BLOCK):
                var active = it < iter_counts[t]
                for e in range(GBDT_HB_LOAD):
                    var ci = UInt32(0)
                    var st = Float32(0.0)
                    if active:
                        var pos = bases[t] + it * stripe_size + e
                        ci = cindex[unsafe_offset=column * n_rows + row_index[unsafe_offset=pos]]
                        st = stats[unsafe_offset=stat_id * n_rows + pos]
                    var s = _half_byte_slot(ci, t, i)
                    smem[s] = ftz(smem[s] + st)

    # `Reduce()` stage 1 (`:902-918`): each of 512 slots folds its 16
    # replicas ascending from 0.0; no thread reads a slot another writes
    for s in range(GBDT_HB_REDUCE_WIDTH):
        var acc = Float32(0.0)
        var i2 = s
        while i2 < GBDT_HB_BLOCK * GBDT_HB_FLOATS:
            acc = ftz(acc + smem[i2])
            i2 += GBDT_HB_REDUCE_WIDTH
        smem[s] = acc
    # stage 2 (`:920-930`): every read precedes every write
    for t in range(128):
        var acc2 = Float32(0.0)
        for group in range(4):
            acc2 = ftz(acc2 + smem[32 * ((t >> 3) & 15) + (t & 7) + 8 * group])
        dst[unsafe_offset=t] = acc2


def _hist_replicas(base_count: Int, depth: Int) -> Int:
    """`replication_for`'s pinned grid (`greedy_search_helper.mojo:2547-
    2641`): the blocks one (leaf, plane, group) may spread over."""
    var max_active_blocks = 2 * GBDT_PINNED_SM
    if depth > 0:
        max_active_blocks = 2 * max_active_blocks
    var base = base_count
    if base < 1:
        base = 1
    var replicas = (max_active_blocks + base - 1) // base
    if replicas < 1:
        replicas = 1
    return replicas


def _hist_stage2(
    binary: Bool,
    n_compute: Int,
    stat_count: Int,
    groups: Int,
    replicas: Int,
    min_docs_per_block: Int,
    first_column: Int,
    compute_ids: List[Int],
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    n_rows: Int,
) -> List[Float32]:
    """Every grid block of a half-byte or binary launch, up to its
    `Reduce()`: the 128 stage-2 cells of block `lb` of (computed leaf `j`,
    plane `z`, group `g`) at `128 * (((j * stat_count + z) * groups + g) *
    replicas + lb)`; a block past the leaf's active count stays 0.0 and is
    never read.

    THE SPLIT (lane gbdt-host-par). The unit is ONE GRID BLOCK, the unit the
    device runs concurrently: a block reads the leaf's rows and writes its
    own shared memory and its own 128 cells, and every float add of a block
    stays in the window order `_half_byte_one_block` / `_binary_one_block`
    spell (the barriers' order). Nothing is folded across blocks here. The
    blocks are dealt to `_gbdt_units` tasks round robin (a large leaf's
    blocks are consecutive, so they land on different tasks); the work is 8
    turns per row per plane per group."""
    var per_leaf = stat_count * groups * replicas
    var n_blocks = n_compute * per_leaf
    var vals = List[Float32](length=max(1, 128 * n_blocks), fill=Float32(0.0))
    if n_blocks == 0:
        return vals^
    var level_rows = 0
    for j in range(n_compute):
        level_rows += p_sz[compute_ids[j]]
    var units = _gbdt_units(n_blocks, 8 * level_rows * stat_count * groups)
    var ids_p = rebind[GbdtIntPtr](compute_ids.unsafe_ptr())
    var off_p = rebind[GbdtIntPtr](p_off.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](p_sz.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var cindex_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var vals_p = rebind[HostF32Ptr](vals.unsafe_ptr())

    def blocks(unit: Int) {imm units, imm n_blocks, imm binary, imm stat_count, imm groups, imm replicas, imm min_docs_per_block, imm first_column, imm n_rows, imm ids_p, imm off_p, imm sz_p, imm row_p, imm stats_p, imm cindex_p, imm vals_p}:
        var block = unit
        while block < n_blocks:
            var lb = block % replicas
            var rest = block // replicas
            var g = rest % groups
            rest = rest // groups
            var z = rest % stat_count
            var slot = ids_p[unsafe_offset=rest // stat_count]
            var p_size = sz_p[unsafe_offset=slot]
            var active = (p_size + min_docs_per_block - 1) // min_docs_per_block
            if active > replicas:
                active = replicas
            if lb < active:
                if binary:
                    _binary_one_block(
                        lb, active, off_p[unsafe_offset=slot], p_size, z, first_column + g,
                        row_p, stats_p, cindex_p, n_rows, vals_p.unsafe_offset(128 * block),
                    )
                else:
                    _half_byte_one_block(
                        lb, active, off_p[unsafe_offset=slot], p_size, z, first_column + g,
                        row_p, stats_p, cindex_p, n_rows, vals_p.unsafe_offset(128 * block),
                    )
            block += units

    host_parallelize(blocks, units)
    return vals^


def _half_byte_block_n(
    blk: PolicyBlock,
    block_first_bin: Int,
    hist_cells: Int,
    stat_count: Int,
    compute_ids: List[Int],
    depth: Int,
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    n_rows: Int,
    fixed_scale: Float32,
    mut hist: List[Float32],
):
    """A HALF-BYTE block at `stat_count` planes: `launch_histograms_for_
    blocks`' half-byte arm (`greedy_search_helper.mojo:2907-2990`) over
    `replication_for`'s pinned grid (`:2547-2641`, the replication base
    `groups * n_compute * stat_count`, every plane its own grid z), then the
    flush of `AddToGlobalMemory` (`hist_half_byte.mojo:932-1040`) and the
    bridge `write_reduces_from_fixed_kernel[True]` (`histogram_utils.mojo:
    774-805`):

      active blocks > 1   q = sum over blocks with |val| > 1e-20 of
                          Int32(val * scale); the cell is
                          ftz(Float32(Int(q)) / scale) when q != 0, else the
                          memset scratch's 0.0
      one active block    val when |val| > 1e-20, else 0.0
      none (empty leaf)   0.0

    THE SPLIT (lane gbdt-host-par): the grid blocks run across the cores in
    `_hist_stage2`; the flush is split over (leaf, plane, group), each of
    which owns its features' cells and adds its blocks' Int32 words
    ascending in the block index, as before."""
    var n_f = blk.count()
    var n_compute = len(compute_ids)
    var groups = (n_f + 7) // 8
    var replicas = _hist_replicas(groups * n_compute * stat_count, depth)
    var min_docs_per_block = GBDT_HB_LANES * 1 * GBDT_HB_LOAD * (
        GBDT_HB_BLOCK // GBDT_HB_LANES
    )
    var vals = _hist_stage2(
        False, n_compute, stat_count, groups, replicas, min_docs_per_block,
        blk.first_column, compute_ids, p_off, p_sz, row_index, stats, cindex,
        n_rows,
    )
    var items = n_compute * stat_count * groups
    if items == 0:
        return
    var units = _gbdt_units(items, 128 * items * replicas)
    var ids_p = rebind[GbdtIntPtr](compute_ids.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](p_sz.unsafe_ptr())
    var folds_p = rebind[HostU32Ptr](blk.folds.unsafe_ptr())
    var fold_off_p = rebind[HostU32Ptr](blk.fold_offset.unsafe_ptr())
    var vals_p = rebind[HostF32Ptr](vals.unsafe_ptr())
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())

    def flush(unit: Int) {imm units, imm items, imm n_f, imm stat_count, imm groups, imm replicas, imm min_docs_per_block, imm fixed_scale, imm hist_cells, imm block_first_bin, imm ids_p, imm sz_p, imm folds_p, imm fold_off_p, imm vals_p, imm hist_p}:
        var item = unit
        while item < items:
            var g = item % groups
            var z = (item // groups) % stat_count
            var slot = ids_p[unsafe_offset=item // (groups * stat_count)]
            var active_block_count = (
                sz_p[unsafe_offset=slot] + min_docs_per_block - 1
            ) // min_docs_per_block
            if active_block_count > replicas:
                active_block_count = replicas
            var feature_offset = g * 8
            var f_count = n_f - feature_offset
            if f_count > 8:
                f_count = 8
            var v_p = vals_p.unsafe_offset(128 * item * replicas)
            for fid in range(f_count):
                var folds = Int(folds_p[unsafe_offset=feature_offset + fid])
                var fold_off = Int(fold_off_p[unsafe_offset=feature_offset + fid])
                for fold in range(folds):
                    var cell = Float32(0.0)
                    if active_block_count == 1:
                        var v = v_p[unsafe_offset=fid + 8 * fold]
                        if abs(v) > Float32(1e-20):
                            cell = v
                    elif active_block_count > 1:
                        var q = Int32(0)
                        for lb in range(active_block_count):
                            var v = v_p[unsafe_offset=lb * 128 + fid + 8 * fold]
                            if abs(v) > Float32(1e-20):
                                q = q + Int32(v * fixed_scale)
                        if q != Int32(0):
                            cell = ftz(Float32(Int(q)) / fixed_scale)
                    hist_p[
                        unsafe_offset=slot * stat_count * hist_cells + z * hist_cells
                        + block_first_bin + fold_off + fold
                    ] = cell
            item += units

    host_parallelize(flush, units)
    _ = len(vals)


def _half_byte_block(
    blk: PolicyBlock,
    block_first_bin: Int,
    hist_cells: Int,
    compute_ids: List[Int],
    depth: Int,
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    n_rows: Int,
    fixed_scale: Float32,
    mut hist: List[Float32],
):
    """`_half_byte_block_n` at the two search planes."""
    _half_byte_block_n(
        blk, block_first_bin, hist_cells, 2, compute_ids, depth, p_off, p_sz,
        row_index, stats, cindex, n_rows, fixed_scale, hist,
    )


#: the binary family under IDENTICAL: the half-byte accumulator
#: (`point_hist_half_byte_template.mojo`, the same block, lanes, load and
#: floats) at `UNROLL` 2 (`hist_binary.mojo:67`), 32 features to a word.
comptime GBDT_BIN_UNROLL = 2


def _binary_one_block(
    local_block_idx: Int,
    active_block_count: Int,
    p_offset: Int,
    p_size: Int,
    stat_id: Int,
    column: Int,
    row_index: GbdtIntPtr,
    stats: HostF32Ptr,
    cindex: HostU32Ptr,
    n_rows: Int,
    dst: HostF32Ptr,
):
    """ONE grid block of `binary_hist_gather_kernel` (`hist_binary.mojo:
    551-948`; the direct `binary_hist_kernel` at depth 0 is the same
    arithmetic over the identity index), up to its `Reduce()`: writes the
    128 stage-2 cells `dst[nibble + 8 * nibble value]` (pointer inputs, `dst`
    the only write: one grid block is one task of `_hist_stage2`).

    The accumulator is the half-byte one (`add_half_byte_point`,
    `add_point_slot`), so the argument of `_half_byte_one_block` holds
    unchanged: the barriers fix every cell's add order to window order, a
    cell is written by at most one thread per window, in that thread's
    point order. What differs is the loop: `UNROLL` 2, so `ALIGN_SIZE` and
    a warp's entries are 256 points, and a striped iteration is two batches
    of `LOAD_SIZE` points, each batch its own eight turns (`:377-399`), so
    the windows run (iteration, batch, turn).

    ZERO POINTS ARE SKIPPED. A thread with no row adds +0.0 to bin 0 of its
    turn's nibble. Every cell starts at +0.0 and x + (+0.0) is x for every x
    but -0.0; a cell reaches -0.0 only through `ftz` of a negative
    subnormal sum, and a signed zero, however it is spelled, is a zero to
    every later nonzero add, to the stage sums and to the writeback, whose
    `|val| > 1e-20` guard discards it. So the live points alone, in window
    order, give every bit the full block gives."""
    var smem = List[Float32](
        length=GBDT_HB_BLOCK * GBDT_HB_FLOATS, fill=Float32(0.0)
    )
    comptime ALIGN_SIZE = GBDT_HB_LOAD * GBDT_HB_LANES * GBDT_BIN_UNROLL
    var head_len = p_size
    var to_align = ALIGN_SIZE - (p_offset % ALIGN_SIZE)
    if to_align < head_len:
        head_len = to_align
    if head_len < 0:
        head_len = 0
    var body_size = p_size - head_len
    if body_size < 0:
        body_size = 0
    var tail_len = body_size % ALIGN_SIZE
    var tail_start = p_offset + head_len + (body_size - tail_len)

    # the peel (`hist_binary.mojo:718-756`): PEEL_END is 512, one trip per
    # thread, head point turns 0..7 then tail point turns 8..15; only block
    # 0 loads
    if local_block_idx == 0:
        for phase in range(2):
            var plen = head_len if phase == 0 else tail_len
            var pstart = p_offset if phase == 0 else tail_start
            if plen > GBDT_HB_BLOCK:
                plen = GBDT_HB_BLOCK
            for i in range(8):
                for t in range(plen):
                    var pos = pstart + t
                    var ci = cindex[unsafe_offset=column * n_rows + row_index[unsafe_offset=pos]]
                    var st = stats[unsafe_offset=stat_id * n_rows + pos]
                    var s = _half_byte_slot(ci, t, i)
                    smem[s] = ftz(smem[s] + st)

    # the striped loop (`:758-918`)
    var aligned_offset = p_offset + head_len
    var aligned_size = body_size - tail_len
    var warps_per_block = GBDT_HB_BLOCK // GBDT_HB_LANES
    var entries_per_warp = GBDT_HB_LANES * GBDT_BIN_UNROLL * GBDT_HB_LOAD
    var stripe_size = entries_per_warp * warps_per_block * active_block_count
    var max_iters = (aligned_size + stripe_size - 1) // stripe_size
    var bases = List[Int](length=GBDT_HB_BLOCK, fill=0)
    var iter_counts = List[Int](length=GBDT_HB_BLOCK, fill=0)
    var live_threads = 0
    for t in range(GBDT_HB_BLOCK):
        var global_warp_id = local_block_idx * warps_per_block + (
            t // GBDT_HB_LANES
        )
        var remaining = aligned_size - global_warp_id * entries_per_warp
        if remaining < 0:
            remaining = 0
        var local_idx = (t & (GBDT_HB_LANES - 1)) * GBDT_HB_LOAD
        bases[t] = aligned_offset + global_warp_id * entries_per_warp + local_idx
        var ic = (remaining - local_idx + stripe_size - 1) // stripe_size
        if ic < 0:
            ic = 0
        iter_counts[t] = ic
        if ic > 0:
            live_threads = t + 1
    for it in range(max_iters):
        for batch in range(GBDT_BIN_UNROLL):
            for i in range(8):
                for t in range(live_threads):
                    if it >= iter_counts[t]:
                        continue
                    var p0 = (
                        bases[t] + it * stripe_size
                        + GBDT_HB_LANES * GBDT_HB_LOAD * batch
                    )
                    for e in range(GBDT_HB_LOAD):
                        var pos = p0 + e
                        var ci = cindex[unsafe_offset=column * n_rows + row_index[unsafe_offset=pos]]
                        var st = stats[unsafe_offset=stat_id * n_rows + pos]
                        var s = _half_byte_slot(ci, t, i)
                        smem[s] = ftz(smem[s] + st)

    # `Reduce()`, the same two stages as `_half_byte_one_block`
    for s in range(GBDT_HB_REDUCE_WIDTH):
        var acc = Float32(0.0)
        var i2 = s
        while i2 < GBDT_HB_BLOCK * GBDT_HB_FLOATS:
            acc = ftz(acc + smem[i2])
            i2 += GBDT_HB_REDUCE_WIDTH
        smem[s] = acc
    for t in range(128):
        var acc2 = Float32(0.0)
        for group in range(4):
            acc2 = ftz(acc2 + smem[32 * ((t >> 3) & 15) + (t & 7) + 8 * group])
        dst[unsafe_offset=t] = acc2


def _binary_block_n(
    blk: PolicyBlock,
    block_first_bin: Int,
    hist_cells: Int,
    stat_count: Int,
    compute_ids: List[Int],
    depth: Int,
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    n_rows: Int,
    fixed_scale: Float32,
    mut hist: List[Float32],
):
    """A BINARY block (the BinaryFeatures policy, one border): the binary arm
    of `launch_histograms_for_blocks` (`greedy_search_helper.mojo:2853-
    2905`) over `replication_for`'s pinned grid with 32 features to a group
    (`feature_groups_for`, `:2539`), then `TPointHistBinary::
    AddToGlobalMemory` (`hist_binary.mojo:950-1064`) and the bridge
    `write_reduces_from_fixed_kernel[True]`, as `_half_byte_block`.

    THE WRITEBACK IS THE NIBBLE SUM. Feature `fid` of a group is bit
    `3 - (fid & 3)` of nibble `fid / 4`, and its one cell is the sum, from
    0.0 and ascending in the nibble value, of the eight stage-2 cells whose
    value has that bit clear. That sum carries no `ftz` (`:973-978`). The
    flush is the half-byte one at `fold` 0:

      active blocks > 1   q = sum over blocks with |val| > 1e-20 of
                          Int32(val * scale); the cell is
                          ftz(Float32(Int(q)) / scale) when q != 0, else 0.0
      one active block    val when |val| > 1e-20, else 0.0
      none (empty leaf)   0.0

    At `stat_count` planes (the multi-output and pointwise oracles) the
    replication base is `groups * n_compute * stat_count` (`replication_for`)
    and every plane is its own grid z, as `_half_byte_block_n`.

    THE SPLIT (lane gbdt-host-par): the grid blocks run across the cores in
    `_hist_stage2`; the nibble sum and the flush are split over (leaf, plane,
    group), each of which owns its features' cells, sums a block's eight
    stage-2 cells ascending in the nibble value and adds the blocks' Int32
    words ascending in the block index, as before.
    """
    var n_f = blk.count()
    var n_compute = len(compute_ids)
    var groups = (n_f + 31) // 32
    var replicas = _hist_replicas(groups * n_compute * stat_count, depth)
    var min_docs_per_block = GBDT_HB_LANES * GBDT_BIN_UNROLL * GBDT_HB_LOAD * (
        GBDT_HB_BLOCK // GBDT_HB_LANES
    )
    var vals = _hist_stage2(
        True, n_compute, stat_count, groups, replicas, min_docs_per_block,
        blk.first_column, compute_ids, p_off, p_sz, row_index, stats, cindex,
        n_rows,
    )
    var items = n_compute * stat_count * groups
    if items == 0:
        return
    var units = _gbdt_units(items, 512 * items * replicas)
    var ids_p = rebind[GbdtIntPtr](compute_ids.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](p_sz.unsafe_ptr())
    var folds_p = rebind[HostU32Ptr](blk.folds.unsafe_ptr())
    var fold_off_p = rebind[HostU32Ptr](blk.fold_offset.unsafe_ptr())
    var vals_p = rebind[HostF32Ptr](vals.unsafe_ptr())
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())

    def flush(unit: Int) {imm units, imm items, imm n_f, imm stat_count, imm groups, imm replicas, imm min_docs_per_block, imm fixed_scale, imm hist_cells, imm block_first_bin, imm ids_p, imm sz_p, imm folds_p, imm fold_off_p, imm vals_p, imm hist_p}:
        var item = unit
        while item < items:
            var g = item % groups
            var z = (item // groups) % stat_count
            var slot = ids_p[unsafe_offset=item // (groups * stat_count)]
            var active_block_count = (
                sz_p[unsafe_offset=slot] + min_docs_per_block - 1
            ) // min_docs_per_block
            if active_block_count > replicas:
                active_block_count = replicas
            var feature_offset = g * 32
            var f_count = n_f - feature_offset
            if f_count > 32:
                f_count = 32
            var v_p = vals_p.unsafe_offset(128 * item * replicas)
            for fid in range(f_count):
                if Int(folds_p[unsafe_offset=feature_offset + fid]) == 0:
                    continue
                var fold_off = Int(fold_off_p[unsafe_offset=feature_offset + fid])
                var group_id = fid // 4
                var f_mask = 1 << (3 - (fid & 3))
                var cell = Float32(0.0)
                if active_block_count >= 1:
                    var q = Int32(0)
                    for lb in range(active_block_count):
                        var v = Float32(0.0)
                        for i in range(16):
                            if (i & f_mask) == 0:
                                v += v_p[unsafe_offset=lb * 128 + 8 * i + group_id]
                        if abs(v) > Float32(1e-20):
                            if active_block_count == 1:
                                cell = v
                            else:
                                q = q + Int32(v * fixed_scale)
                    if active_block_count > 1 and q != Int32(0):
                        cell = ftz(Float32(Int(q)) / fixed_scale)
                hist_p[
                    unsafe_offset=slot * stat_count * hist_cells + z * hist_cells
                    + block_first_bin + fold_off
                ] = cell
            item += units

    host_parallelize(flush, units)
    _ = len(vals)


def _binary_block(
    blk: PolicyBlock,
    block_first_bin: Int,
    hist_cells: Int,
    compute_ids: List[Int],
    depth: Int,
    p_off: List[Int],
    p_sz: List[Int],
    row_index: List[Int],
    stats: List[Float32],
    cindex: List[UInt32],
    n_rows: Int,
    fixed_scale: Float32,
    mut hist: List[Float32],
):
    """`_binary_block_n` at the two search planes."""
    _binary_block_n(
        blk, block_first_bin, hist_cells, 2, compute_ids, depth, p_off, p_sz,
        row_index, stats, cindex, n_rows, fixed_scale, hist,
    )


#: `partition_stats_chunks` pinned at the two search planes:
#: (2 * 32 + n_stats - 1) // n_stats = 32 chunks.
comptime GBDT_PARTITION_CHUNKS = (2 * GBDT_PINNED_SM + 2 - 1) // 2


def _partition_chunk_partial(
    stats: HostF32Ptr, base: Int, size: Int, max_chunks: Int, chunk: Int
) -> Float32:
    """Phase 1 of the pinned `compute_partition_stats` launch for ONE chunk
    (one 512-thread block): thread `tid` folds `stats[base + chunk * 512 +
    tid + k * stride]` ascending in `k` from 0.0, then the block's 512-lane
    halving tree over its live lanes (`_halving_fold_live`). A chunk reads
    the leaf and writes its own partial only, so chunks are independent."""
    var stride = max_chunks * GBDT_STATS_BLOCK
    var slab = List[Float32](length=GBDT_STATS_BLOCK, fill=Float32(0.0))
    var live = min(size - chunk * GBDT_STATS_BLOCK, GBDT_STATS_BLOCK)
    var p = 1
    while p < live:
        p <<= 1
    for tid in range(p):
        var v = Float32(0.0)
        var i = chunk * GBDT_STATS_BLOCK + tid
        while i < size:
            v += stats[unsafe_offset=base + i]
            i += stride
        slab[tid] = v
    return _halving_fold_live(slab, live, GBDT_STATS_BLOCK)


def _partition_phase2(
    partials: HostF32Ptr, live_chunks: Int, max_chunks: Int
) -> Float32:
    """Phase 2: lane `t < max_chunks` holds `0.0 + partials[t] (+ ...)`, the
    dead chunks' +0.0 included; lanes past the live chunks hold +0.0; then
    the 512-lane halving tree over the live lanes."""
    var slab = List[Float32](length=GBDT_STATS_BLOCK, fill=Float32(0.0))
    var p2 = 1
    while p2 < live_chunks:
        p2 <<= 1
    for tid in range(p2):
        var acc = Float32(0.0)
        var c = tid
        while c < max_chunks:
            acc += partials[unsafe_offset=c] if c < live_chunks else Float32(0.0)
            c += GBDT_STATS_BLOCK
        slab[tid] = acc
    return _halving_fold_live(slab, live_chunks, GBDT_STATS_BLOCK)


def _partition_live_chunks(size: Int, max_chunks: Int) -> Int:
    var live_chunks = (size + GBDT_STATS_BLOCK - 1) // GBDT_STATS_BLOCK
    if live_chunks > max_chunks:
        live_chunks = max_chunks
    return live_chunks


def _pinned_partition_stats(
    stats: List[Float32],
    bases: List[Int],
    sizes: List[Int],
    max_chunks: Int,
    mut dst: List[Float32],
):
    """`_pinned_partition_stat(stats, bases[k], sizes[k], max_chunks)` into
    `dst[k]` for every `k`: the (leaf, stat) launches of one
    `compute_partition_stats` (`partitions_reduce.mojo:104-227`).

    THE SPLIT (lane gbdt-host-par). Phase 1's unit is one (sum, chunk): the
    device's 512-thread block, which folds its strided rows and its own
    halving tree and meets no other block. They are dealt round robin to
    `_gbdt_units` tasks (a large leaf's chunks land on different tasks; the
    work is the rows read). Phase 2's unit is one sum: the fold of its
    chunks' partials in the device's lane order. Both phases are the two
    functions `_pinned_partition_stat` runs, so every sum's adds are in the
    same order whatever the task count."""
    var n = len(sizes)
    if n == 0:
        return
    var partials = List[Float32](length=n * max_chunks, fill=Float32(0.0))
    var work = 0
    for k in range(n):
        work += sizes[k]
    var items = n * max_chunks
    var units = _gbdt_units(items, work)
    var sp = rebind[HostF32Ptr](stats.unsafe_ptr())
    var bp = rebind[GbdtIntPtr](bases.unsafe_ptr())
    var zp = rebind[GbdtIntPtr](sizes.unsafe_ptr())
    var pp = rebind[HostF32Ptr](partials.unsafe_ptr())
    var dp = rebind[HostF32Ptr](dst.unsafe_ptr())

    def chunks(unit: Int) {imm units, imm items, imm max_chunks, imm sp, imm bp, imm zp, imm pp}:
        var item = unit
        while item < items:
            var k = item // max_chunks
            var chunk = item % max_chunks
            if chunk < _partition_live_chunks(zp[unsafe_offset=k], max_chunks):
                pp[unsafe_offset=item] = _partition_chunk_partial(
                    sp, bp[unsafe_offset=k], zp[unsafe_offset=k], max_chunks, chunk
                )
            item += units

    host_parallelize(chunks, units)
    var fold_units = _gbdt_units(n, n * (GBDT_STATS_BLOCK + max_chunks))

    def folds(unit: Int) {imm fold_units, imm n, imm max_chunks, imm zp, imm pp, imm dp}:
        var k = unit
        while k < n:
            var value = Float32(0.0)
            if zp[unsafe_offset=k] > 0:
                value = _partition_phase2(
                    pp.unsafe_offset(k * max_chunks),
                    _partition_live_chunks(zp[unsafe_offset=k], max_chunks), max_chunks,
                )
            dp[unsafe_offset=k] = value
            k += fold_units

    host_parallelize(folds, fold_units)
    _ = len(partials)


def _partition_stats_level(
    stats: List[Float32],
    n_rows: Int,
    stat_count: Int,
    max_chunks: Int,
    p_off: List[Int],
    p_sz: List[Int],
    n_live: Int,
) -> List[Float32]:
    """`compute_partition_stats` over the live leaves: `[leaf * stat_count +
    stat]`, each `_pinned_partition_stat` over the leaf's range of plane
    `stat`, the launches split by `_pinned_partition_stats`."""
    var bases = List[Int](capacity=n_live * stat_count)
    var sizes = List[Int](capacity=n_live * stat_count)
    for i in range(n_live):
        for z in range(stat_count):
            bases.append(z * n_rows + p_off[i])
            sizes.append(p_sz[i])
    var part_stats = List[Float32](
        length=n_live * stat_count, fill=Float32(0.0)
    )
    _pinned_partition_stats(stats, bases, sizes, max_chunks, part_stats)
    return part_stats^


def _scan_histograms(
    mut hist: List[Float32],
    hist_cells: Int,
    stat_count: Int,
    compute: List[Int],
    layout: CompressedIndexLayout,
    n_features: Int,
):
    """`scan_histograms_kernel` (`histogram_utils.mojo:364`) over the
    computed leaves: one device thread per (feature, leaf, stat), a running
    `ftz` sum ascending in the fold; one-hot features and features of one
    fold or none are skipped.

    THE SPLIT (lane gbdt-host-par): the unit is the device thread's, one
    (leaf, stat, feature), which owns its feature's cells; the prefix inside
    a unit is serial by nature (each cell is the sum of the ones before it,
    in that order) and stays so. Units go round robin to `_gbdt_units` tasks
    over `leaves x stats x cells` adds."""
    var first = List[Int]()
    var folds = List[Int]()
    for f in range(n_features):
        ref cf = layout.features[f]
        if cf.one_hot_feature or Int(cf.folds) <= 1:
            continue
        first.append(Int(cf.first_fold_index))
        folds.append(Int(cf.folds))
    var n_scan = len(first)
    var n_compute = len(compute)
    var items = n_compute * stat_count * n_scan
    if items == 0:
        return
    var units = _gbdt_units(items, n_compute * stat_count * hist_cells)
    var ids_p = rebind[GbdtIntPtr](compute.unsafe_ptr())
    var first_p = rebind[GbdtIntPtr](first.unsafe_ptr())
    var folds_p = rebind[GbdtIntPtr](folds.unsafe_ptr())
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())

    var hist_a = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(hist_p))

    def scan(unit: Int) {imm units, imm items, imm n_scan, imm stat_count, imm hist_cells, imm ids_p, imm first_p, imm folds_p, imm hist_a}:
        var item = unit
        while item < items:
            var f = item % n_scan
            var z = (item // n_scan) % stat_count
            var slot = ids_p[unsafe_offset=item // (n_scan * stat_count)]
            var base = (
                slot * stat_count * hist_cells + z * hist_cells + first_p[unsafe_offset=f]
            )
            hist_scan_run(hist_a, base, folds_p[unsafe_offset=f])  # the device kernel's body
            item += units

    host_parallelize(scan, units)
    _ = len(first)
    _ = len(folds)


def _subtract_histograms(
    mut hist: List[Float32],
    hist_cells: Int,
    sub_from: List[Int],
    sub_what: List[Int],
    half: Int,
    stat_count: Int = 2,
):
    """`substract_histograms_kernel` at `stat_count` planes (two by
    default; the multiclass search has one per approx dimension and the
    weight): the larger sibling in place, `ftz(from - what)` per cell, the
    weight plane (0) clamped at 0.0. Every cell is its own statement; the
    unit is one (sibling pair, plane), dealt round robin to `_gbdt_units`
    tasks."""
    var items = stat_count * half
    if items <= 0:
        return
    var units = _gbdt_units(items, items * hist_cells)
    var from_p = rebind[GbdtIntPtr](sub_from.unsafe_ptr())
    var what_p = rebind[GbdtIntPtr](sub_what.unsafe_ptr())
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())

    var hist_a = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(hist_p))

    def subtract(unit: Int) {imm units, imm items, imm stat_count, imm hist_cells, imm from_p, imm what_p, imm hist_a}:
        var item = unit
        while item < items:
            var j = item // stat_count
            var z = item % stat_count
            var from_base = from_p[unsafe_offset=j] * stat_count * hist_cells + z * hist_cells
            var what_base = what_p[unsafe_offset=j] * stat_count * hist_cells + z * hist_cells
            for bf in range(hist_cells):
                hist_subtract_cell(hist_a, from_base + bf, what_base + bf, z == 0)  # the device kernel's body
            item += units

    host_parallelize(subtract, units)


def _gain_winner(gains: List[Float32], count: Int) -> UInt32:
    """The device winner over `count` candidate gains: the FIRST candidate
    whose gain is strictly above every earlier one and above -FLT_MAX, or
    `GBDT_SENTINEL` when none is (a NaN gain never wins: its compare is
    false). The caller reads the winner's gain at the returned index.

    THE SPLIT (lane gbdt-host-par): the candidates in `_gbdt_units`
    contiguous ranges, each task its own range's first maximum; the ranges'
    winners are then compared ascending in the range with the same strict
    `>`, so an equal gain in a later range never replaces an earlier one and
    the winner is the one ascending pass's. Compares only, no fold."""
    var units = _gbdt_units(count, count)
    var chunk = (count + units - 1) // units
    var task_bin = List[UInt32](length=units, fill=GBDT_SENTINEL)
    var gp = rebind[HostF32Ptr](gains.unsafe_ptr())
    var bp = rebind[HostU32Ptr](task_bin.unsafe_ptr())

    def scan(unit: Int) {imm chunk, imm count, imm gp, imm bp}:
        var best_gain = -GBDT_FLOAT32_MAX
        var best_bin = GBDT_SENTINEL
        for bf in range(unit * chunk, min(count, (unit + 1) * chunk)):
            var gain = gp[unsafe_offset=bf]
            if gain > best_gain:
                best_gain = gain
                best_bin = UInt32(bf)
        bp[unsafe_offset=unit] = best_bin

    host_parallelize(scan, units)
    var best_gain = -GBDT_FLOAT32_MAX
    var best_bin = GBDT_SENTINEL
    for unit in range(units):  # driver-loop: over the tasks' winners, ascending
        var bin = task_bin[unit]
        if bin != GBDT_SENTINEL and gains[Int(bin)] > best_gain:
            best_gain = gains[Int(bin)]
            best_bin = bin
    return best_bin


def _add_leaf_cosine(
    sum: Float32,
    weight: Float32,
    lambda_l2: Float32,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """`add_leaf_score[SCORE_FUNCTION_COSINE, normalize=False,
    pin_mul_add=True]`, the device score kernels' own statements
    (`gbdt/methods/greedy_subsets_searcher/leafwise_score_body.mojo`; lane
    gbdt-cpu-rest-4-ns, 2026-11-23: this was a host restatement)."""
    add_leaf_score[SCORE_FUNCTION_COSINE, False, True](
        sum, weight, lambda_l2, score, denum_sqr
    )


def _ftz_lanes[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`ftz` lane by lane as bit operations: a subnormal becomes the zero of
    its sign, everything else passes (IDENTICAL builds only, as `ftz`)."""
    comptime if GBDT_HOST_FTZ_ON:
        var b = bitcast[DType.uint32, w](x)
        var sub = (b & UInt32(0x7F800000)).eq(UInt32(0)) & (
            b & UInt32(0x007FFFFF)
        ).ne(UInt32(0))
        return sub.select(bitcast[DType.float32, w](b & UInt32(0x80000000)), x)
    return x


def _split_leaves_sets(
    cindex: List[UInt32],
    n_rows: Int,
    hist_cells: Int,
    stat_count: Int,
    left_ids: List[Int],
    right_ids: List[Int],
    l_word_base: List[Int],
    l_field: List[UInt32],
    l_value: List[UInt32],
    l_one_hot: List[Int],
    l_shift: List[UInt32],
    l_sets: List[UInt32],
    mut row_index: List[Int],
    mut stats: List[Float32],
    mut p_off: List[Int],
    mut p_sz: List[Int],
    mut hist: List[Float32],
):
    """(lane w1070) `_split_leaves` for a fit with category-set columns
    (scikit-learn's HistGradientBoosting `categorical_features`): leaf `i`
    whose `l_one_hot[i]` is `NS_NODE_KIND_SET` sends LEFT the rows whose
    category code (the feature bits shifted down by `l_shift[i]`) is in its
    set, the `NS_SET_WORDS` words `l_sets[i * NS_SET_WORDS ..]`, through the
    walkers' own predicate (gbdt/models/non_symmetric_walk_body.mojo
    `ns_set_goes_right`); every other leaf as `_split_leaves` splits it. The
    one caller is the non-symmetric driver, once a round of such a fit."""
    _split_leaves[True](
        cindex, n_rows, hist_cells, stat_count, left_ids, right_ids,
        l_word_base, l_field, l_value, l_one_hot, row_index, stats, p_off,
        p_sz, hist, True, l_shift, l_sets,
    )


def _split_leaves[sets: Bool = False](
    cindex: List[UInt32],
    n_rows: Int,
    hist_cells: Int,
    stat_count: Int,
    left_ids: List[Int],
    right_ids: List[Int],
    l_word_base: List[Int],
    l_field: List[UInt32],
    l_value: List[UInt32],
    l_one_hot: List[Int],
    mut row_index: List[Int],
    mut stats: List[Float32],
    mut p_off: List[Int],
    mut p_sz: List[Int],
    mut hist: List[Float32],
    with_histograms: Bool = True,
    # (lane w1070) read by the `sets` instantiation only (`_split_leaves_sets`);
    # every other caller leaves them empty and its row loops are the ones
    # they were
    l_shift: List[UInt32] = List[UInt32](),
    l_sets: List[UInt32] = List[UInt32](),
):
    """The split chain of a set of leaves, each by its own split
    (`l_word_base`, `l_field`, `l_value`, `l_one_hot`, one per leaf): a row
    goes right when its feature bits (`word & field`) exceed `value`, or
    equal it for a one-hot split; leaf `left_ids[i]`'s rows are reordered
    zeros then ones, each side in its old order (the device's stable
    partition, `enqueue_post_winner`), with every stat plane
    (`stat_count`); `copy_histograms_kernel` copies the parent's histogram
    into slot `right_ids[i]` (not when `with_histograms` is False: a
    caller that rebuilds every leaf's histogram each level); the sizes and
    offsets of both children are
    written (`update_partitions_and_plan_kernel` /
    `update_partitions_after_split_kernel`). The leaves' row ranges are
    disjoint and their slots distinct.

    No float is folded here: rows and stats are moved, sizes are counted.
    THE SPLIT (lane gbdt-host-par). The unit is a PIECE, a run of at most
    `ceil(rows / tasks)` consecutive positions of one leaf. Pass 1 counts
    each piece's zeros; the pieces' first zero and first one slots are then
    running sums along the leaf (a loop over pieces, at most leaves + tasks
    of them); pass 2 moves each piece's rows to those slots, which no other
    piece writes. A row's slot is its leaf's offset plus the zeros (or the
    leaf's zeros plus the ones) before it, exactly the stable order. The
    histogram copy's unit is one leaf. Task counts are `_gbdt_units`."""
    var n_split = len(left_ids)
    if n_split == 0:
        return
    var n_words = len(cindex)
    # debug builds: the contract of the unchecked loads below (lane
    # fx-gbdt-segv), once per call and per leaf, never per row
    debug_assert(
        len(row_index) >= n_rows and len(stats) >= stat_count * n_rows,
        "_split_leaves: row_index / stats shorter than n_rows planes",
    )
    debug_assert(
        len(right_ids) >= n_split and len(l_word_base) >= n_split
        and len(l_field) >= n_split and len(l_value) >= n_split
        and len(l_one_hot) >= n_split,
        "_split_leaves: a per-leaf descriptor list is shorter than left_ids",
    )
    var live_rows = 0
    for i in range(n_split):  # driver-loop: over the split leaves (sizes)
        debug_assert(
            left_ids[i] >= 0 and left_ids[i] < len(p_sz)
            and right_ids[i] >= 0 and right_ids[i] < len(p_sz)
            and right_ids[i] < len(p_off),
            "_split_leaves: a leaf id is outside p_off / p_sz",
        )
        debug_assert(
            p_off[left_ids[i]] >= 0 and p_sz[left_ids[i]] >= 0
            and p_off[left_ids[i]] + p_sz[left_ids[i]] <= n_rows,
            "_split_leaves: a leaf's row range is outside n_rows",
        )
        debug_assert(
            l_word_base[i] >= 0 and l_word_base[i] + n_rows <= n_words,
            "_split_leaves: a leaf's word_base + n_rows is outside cindex",
        )
        debug_assert(
            not with_histograms
            or (max(left_ids[i], right_ids[i]) + 1) * stat_count * hist_cells
            <= len(hist),
            "_split_leaves: a histogram slot is outside hist",
        )
        live_rows += p_sz[left_ids[i]]
    var units = _gbdt_units(max(live_rows, n_split), (2 + stat_count) * live_rows)
    var piece_rows = max(1, (live_rows + units - 1) // units)
    var pc_lo = List[Int]()
    var pc_hi = List[Int]()
    var pc_leaf = List[Int]()
    var leaf_first = List[Int](capacity=n_split + 1)
    for i in range(n_split):
        leaf_first.append(len(pc_lo))
        var off = p_off[left_ids[i]]
        var sz = p_sz[left_ids[i]]
        var c = 0
        while c * piece_rows < sz:
            pc_lo.append(off + c * piece_rows)
            pc_hi.append(min(off + (c + 1) * piece_rows, off + sz))
            pc_leaf.append(i)
            c += 1
    leaf_first.append(len(pc_lo))
    var n_pieces = len(pc_lo)
    var pc_zeros = List[Int](length=max(1, n_pieces), fill=0)
    var pc_zero_at = List[Int](length=max(1, n_pieces), fill=0)
    var pc_one_at = List[Int](length=max(1, n_pieces), fill=0)
    var new_rows = row_index.copy()
    var new_stats = stats.copy()
    var task_units = max(1, min(units, n_pieces))
    var lo_p = rebind[GbdtIntPtr](pc_lo.unsafe_ptr())
    var hi_p = rebind[GbdtIntPtr](pc_hi.unsafe_ptr())
    var leaf_p = rebind[GbdtIntPtr](pc_leaf.unsafe_ptr())
    var zeros_p = rebind[GbdtIntPtr](pc_zeros.unsafe_ptr())
    var zero_at_p = rebind[GbdtIntPtr](pc_zero_at.unsafe_ptr())
    var one_at_p = rebind[GbdtIntPtr](pc_one_at.unsafe_ptr())
    var base_p = rebind[GbdtIntPtr](l_word_base.unsafe_ptr())
    var field_p = rebind[HostU32Ptr](l_field.unsafe_ptr())
    var value_p = rebind[HostU32Ptr](l_value.unsafe_ptr())
    var hot_p = rebind[GbdtIntPtr](l_one_hot.unsafe_ptr())
    var left_p = rebind[GbdtIntPtr](left_ids.unsafe_ptr())
    var right_p = rebind[GbdtIntPtr](right_ids.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var new_row_p = rebind[GbdtIntPtr](new_rows.unsafe_ptr())
    var new_stats_p = rebind[HostF32Ptr](new_stats.unsafe_ptr())
    var cindex_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())
    var shift_p = rebind[HostU32Ptr](l_shift.unsafe_ptr())
    var sets_p = rebind[HostU32Ptr](l_sets.unsafe_ptr())
    comptime if sets:
        debug_assert(
            len(l_shift) >= n_split and len(l_sets) >= n_split * NS_SET_WORDS,
            "_split_leaves: a set leaf's shift or set words are missing",
        )

    def count_zeros(unit: Int) {imm task_units, imm n_pieces, imm n_rows, imm lo_p, imm hi_p, imm leaf_p, imm base_p, imm field_p, imm value_p, imm hot_p, imm zeros_p, imm row_p, imm cindex_p, imm shift_p, imm sets_p}:
        var piece = unit
        while piece < n_pieces:
            var leaf = leaf_p[unsafe_offset=piece]
            var word_base = base_p[unsafe_offset=leaf]
            var field = field_p[unsafe_offset=leaf]
            var value = value_p[unsafe_offset=leaf]
            var one_hot = hot_p[unsafe_offset=leaf] != 0
            var zeros = 0
            # (lane w1070) a category-set leaf, in the `sets` instantiation
            # only: its kind and its shift once a piece
            var in_set = False
            var shift = UInt32(0)
            comptime if sets:
                in_set = hot_p[unsafe_offset=leaf] == NS_NODE_KIND_SET
                shift = shift_p[unsafe_offset=leaf]
            for pos in range(lo_p[unsafe_offset=piece], hi_p[unsafe_offset=piece]):
                debug_assert(
                    row_p[unsafe_offset=pos] >= 0 and row_p[unsafe_offset=pos] < n_rows,
                    "_split_leaves: row_index holds a row outside n_rows",
                )
                var feature_val = cindex_p[unsafe_offset=word_base + row_p[unsafe_offset=pos]] & field
                var goes_right = feature_val > value
                if one_hot:
                    goes_right = feature_val == value
                comptime if sets:
                    if in_set:
                        var code = feature_val >> shift
                        goes_right = ns_set_goes_right(code, sets_p[unsafe_offset=ns_set_word_index(code, leaf)])
                if not goes_right:
                    zeros += 1
            zeros_p[unsafe_offset=piece] = zeros
            piece += task_units

    host_parallelize(count_zeros, task_units)

    # the children's sizes and offsets, and each piece's first slots
    for i in range(n_split):  # driver-loop: over the split leaves and their pieces
        var off = p_off[left_ids[i]]
        var sz = p_sz[left_ids[i]]
        var left_sz = 0
        for piece in range(leaf_first[i], leaf_first[i + 1]):
            left_sz += pc_zeros[piece]
        var zero_at = off
        var one_at = off + left_sz
        for piece in range(leaf_first[i], leaf_first[i + 1]):
            pc_zero_at[piece] = zero_at
            pc_one_at[piece] = one_at
            zero_at += pc_zeros[piece]
            one_at += (pc_hi[piece] - pc_lo[piece]) - pc_zeros[piece]
        p_sz[left_ids[i]] = left_sz
        p_off[right_ids[i]] = off + left_sz
        p_sz[right_ids[i]] = sz - left_sz

    def scatter(unit: Int) {imm task_units, imm n_pieces, imm n_rows, imm stat_count, imm lo_p, imm hi_p, imm leaf_p, imm base_p, imm field_p, imm value_p, imm hot_p, imm zero_at_p, imm one_at_p, imm row_p, imm stats_p, imm new_row_p, imm new_stats_p, imm cindex_p, imm shift_p, imm sets_p}:
        var piece = unit
        while piece < n_pieces:
            var leaf = leaf_p[unsafe_offset=piece]
            var word_base = base_p[unsafe_offset=leaf]
            var field = field_p[unsafe_offset=leaf]
            var value = value_p[unsafe_offset=leaf]
            var one_hot = hot_p[unsafe_offset=leaf] != 0
            var zero_at = zero_at_p[unsafe_offset=piece]
            var one_at = one_at_p[unsafe_offset=piece]
            var in_set = False
            var shift = UInt32(0)
            comptime if sets:
                in_set = hot_p[unsafe_offset=leaf] == NS_NODE_KIND_SET
                shift = shift_p[unsafe_offset=leaf]
            for pos in range(lo_p[unsafe_offset=piece], hi_p[unsafe_offset=piece]):
                var row = row_p[unsafe_offset=pos]
                debug_assert(
                    row >= 0 and row < n_rows,
                    "_split_leaves: row_index holds a row outside n_rows",
                )
                var feature_val = cindex_p[unsafe_offset=word_base + row] & field
                var goes_right = feature_val > value
                if one_hot:
                    goes_right = feature_val == value
                comptime if sets:
                    if in_set:
                        var code = feature_val >> shift
                        goes_right = ns_set_goes_right(code, sets_p[unsafe_offset=ns_set_word_index(code, leaf)])
                var slot = zero_at
                if goes_right:
                    slot = one_at
                    one_at += 1
                else:
                    zero_at += 1
                new_row_p[unsafe_offset=slot] = row
                for s in range(stat_count):
                    new_stats_p[unsafe_offset=s * n_rows + slot] = stats_p[unsafe_offset=s * n_rows + pos]
            piece += task_units

    host_parallelize(scatter, task_units)

    # `copy_histograms_kernel`: parent into the right slot
    var copy_units = _gbdt_units(n_split, stat_count * n_split * hist_cells)

    def copy_parent(unit: Int) {imm copy_units, imm n_split, imm stat_count, imm hist_cells, imm left_p, imm right_p, imm hist_p}:
        var i = unit
        while i < n_split:
            var src_base = left_p[unsafe_offset=i] * stat_count * hist_cells
            var dst_base = right_p[unsafe_offset=i] * stat_count * hist_cells
            for c in range(stat_count * hist_cells):
                hist_p[unsafe_offset=dst_base + c] = hist_p[unsafe_offset=src_base + c]
            i += copy_units

    if with_histograms:
        host_parallelize(copy_parent, copy_units)
    # the tasks read these through pointers: named again past the joins
    _ = len(pc_lo)
    _ = len(pc_hi)
    _ = len(pc_leaf)
    _ = len(pc_zeros)
    _ = len(pc_zero_at)
    _ = len(pc_one_at)
    # THE OLD row_index AND stats TOO (lane fx-gbdt-segv, the rc 139 of
    # gbdt_feature_freq_experimental / gbdt_public_fits / gbdt_shape_sweep at
    # cpc1-0007): both are assigned just below, so without these two names
    # their last use was the `unsafe_ptr()` above and the old storage was
    # freed BEFORE the tasks read it through `row_p` / `stats_p`; the
    # allocator's free-list link then sat in the first words (row_index[0],
    # stats[0..1]), and `cindex_p[word_base + row]` left the heap.
    _ = len(row_index)
    _ = len(stats)
    row_index = new_rows^
    stats = new_stats^


def _split_level(
    cindex: List[UInt32],
    word_base: Int,
    field: UInt32,
    value: UInt32,
    one_hot: Bool,
    n_rows: Int,
    n_live: Int,
    hist_cells: Int,
    mut row_index: List[Int],
    mut stats: List[Float32],
    mut p_off: List[Int],
    mut p_sz: List[Int],
    mut hist: List[Float32],
    mut ids_compute: List[Int],
    mut sub_from: List[Int],
    mut sub_what: List[Int],
    stat_count: Int = 2,
):
    """The split chain of one symmetric level: every live leaf `i` by the
    level's one split into `i` (zeros) and `n_live + i` (ones), through
    `_split_leaves` (the stable partition with every stat plane, the parent
    histogram copy, the sizes and offsets), then the next level's plan
    (`update_partitions_and_plan_kernel`): the smaller child is computed,
    the larger is the subtraction's target, a tie computes the right."""
    var left_ids = List[Int](capacity=n_live)
    var right_ids = List[Int](capacity=n_live)
    for i in range(n_live):  # driver-loop: over the live leaves (one descriptor each)
        left_ids.append(i)
        right_ids.append(n_live + i)
    var l_word_base = List[Int](length=n_live, fill=word_base)
    var l_field = List[UInt32](length=n_live, fill=field)
    var l_value = List[UInt32](length=n_live, fill=value)
    var l_one_hot = List[Int](length=n_live, fill=1 if one_hot else 0)
    _split_leaves(
        cindex, n_rows, hist_cells, stat_count, left_ids, right_ids,
        l_word_base, l_field, l_value, l_one_hot, row_index, stats, p_off,
        p_sz, hist,
    )
    for i in range(n_live):  # driver-loop: over the live leaves (the next level's plan)
        var left_sz = p_sz[i]
        var right_sz = p_sz[n_live + i]
        var small = n_live + i
        var big = i
        if left_sz < right_sz:
            small = i
            big = n_live + i
        ids_compute[i] = small
        sub_from[i] = big
        sub_what[i] = small


#: the SIMD width of `_cosine_gains`' candidate step
comptime _COSINE_W = 8


def _cosine_gains(
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    n_live: Int,
    lambda_l2: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    bf_feature: List[Int],
) -> List[Float32]:
    """`compute_optimal_splits_kernel[COSINE]` for every bin-feature at once: the same two
    `AddLeaf`s per leaf in dense leaf order for each candidate, turned so
    the leaf is the outer loop and 8 candidates run a step, lane by lane
    the scalar expressions (`_add_leaf_cosine`'s pinned fmas, `ftz` as bit
    operations); then the normalization and the noise per candidate, the
    noise drawn once per feature (it depends on the feature only).

    THE SPLIT (lane gbdt-host-par): the unit is one candidate, the device's
    thread (`compute_optimal_splits_kernel`, one bin-feature per thread, its
    leaves in dense order); a task takes a run of whole SIMD steps
    (`_cosine_gains_range`), the count from `_gbdt_units` over `8 x leaves x
    candidates` operations. A task draws a feature's noise again at its
    first candidate: the draw is a function of (level seed, feature)."""
    var gains = List[Float32](length=hist_cells, fill=Float32(0.0))
    if hist_cells == 0:
        return gains^
    var score = List[Float32](length=hist_cells, fill=Float32(0.0))
    var denum = List[Float32](length=hist_cells, fill=Float32(1e-10))
    # whole SIMD steps per task, so a candidate takes the vector statements
    # or the tail's scalar ones exactly as it does on one task
    var steps = (hist_cells + _COSINE_W - 1) // _COSINE_W
    var units = _gbdt_units(steps, 8 * n_live * hist_cells)
    var chunk = _COSINE_W * ((steps + units - 1) // units)
    var hp = rebind[HostF32Ptr](hist.unsafe_ptr())
    var pp = rebind[HostF32Ptr](part_stats.unsafe_ptr())
    var sp = rebind[HostF32Ptr](score.unsafe_ptr())
    var dp = rebind[HostF32Ptr](denum.unsafe_ptr())
    var gp = rebind[HostF32Ptr](gains.unsafe_ptr())
    var fp = rebind[GbdtIntPtr](bf_feature.unsafe_ptr())

    def candidates(unit: Int) {imm chunk, imm hist_cells, imm n_live, imm lambda_l2, imm score_std_dev, imm level_seed, imm hp, imm pp, imm sp, imm dp, imm gp, imm fp}:
        _cosine_gains_range(
            hp, hist_cells, pp, n_live, lambda_l2, score_std_dev, level_seed,
            fp, sp, dp, gp, unit * chunk, min((unit + 1) * chunk, hist_cells),
        )

    host_parallelize(candidates, units)
    _ = len(score)
    _ = len(denum)
    return gains^


def _cosine_gains_range(
    hp: HostF32Ptr,
    hist_cells: Int,
    part_stats: HostF32Ptr,
    n_live: Int,
    lambda_l2: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    bf_feature: GbdtIntPtr,
    sp: HostF32Ptr,
    dp: HostF32Ptr,
    gains: HostF32Ptr,
    lo: Int,
    hi: Int,
):
    """Candidates `[lo, hi)` of `_cosine_gains` (`lo` a multiple of the SIMD
    width; `hi` one too, or `hist_cells`): the leaf is the outer loop, so
    each candidate folds its leaves in dense leaf order."""
    comptime W = _COSINE_W
    var zero = SIMD[DType.float32, W](0.0)
    var lam_v = SIMD[DType.float32, W](lambda_l2)
    for i in range(n_live):
        var leaf_base = i * 2 * hist_cells
        var ps0 = part_stats[unsafe_offset=i * 2]
        var ps1 = part_stats[unsafe_offset=i * 2 + 1]
        var bf = lo
        while bf + W <= hi:
            var wl = max(hp.unsafe_load[width=W](leaf_base + bf), zero)
            var wr = _ftz_lanes[W](max(SIMD[DType.float32, W](ps0) - wl, zero))
            var sl = hp.unsafe_load[width=W](leaf_base + hist_cells + bf)
            var sr = _ftz_lanes[W](SIMD[DType.float32, W](ps1) - sl)
            var sc = sp.unsafe_load[width=W](bf)
            var dn = dp.unsafe_load[width=W](bf)
            var mu_l = _ftz_lanes[W](wl.gt(zero).select(sl / (wl + lam_v), zero))
            sc = _ftz_lanes[W](identical_mul_add_simd[W](sl, mu_l, sc))
            dn = _ftz_lanes[W](identical_mul_add_simd[W](_ftz_lanes[W](wl * mu_l), mu_l, dn))
            var mu_r = _ftz_lanes[W](wr.gt(zero).select(sr / (wr + lam_v), zero))
            sc = _ftz_lanes[W](identical_mul_add_simd[W](sr, mu_r, sc))
            dn = _ftz_lanes[W](identical_mul_add_simd[W](_ftz_lanes[W](wr * mu_r), mu_r, dn))
            sp.unsafe_store(bf, sc)
            dp.unsafe_store(bf, dn)
            bf += W
        while bf < hi:
            var weight_left = max(hp[unsafe_offset=leaf_base + bf], Float32(0.0))
            var weight_right = ftz(max(ps0 - weight_left, Float32(0.0)))
            var sum_left = hp[unsafe_offset=leaf_base + hist_cells + bf]
            var sum_right = ftz(ps1 - sum_left)
            var sc = sp[unsafe_offset=bf]
            var dn = dp[unsafe_offset=bf]
            _add_leaf_cosine(sum_left, weight_left, lambda_l2, sc, dn)
            _add_leaf_cosine(sum_right, weight_right, lambda_l2, sc, dn)
            sp[unsafe_offset=bf] = sc
            dp[unsafe_offset=bf] = dn
            bf += 1
    var last_feature = -1
    var neg_draw = Float32(0.0)
    for bf in range(lo, hi):
        var final_score = sp[unsafe_offset=bf]
        var denum_sqr = dp[unsafe_offset=bf]
        var score_before = Float32(0.0)
        final_score = cosine_gain(final_score, denum_sqr)
        if score_std_dev != Float32(0.0):
            if bf_feature[unsafe_offset=bf] != last_feature:
                var seed = advance_seed_k(level_seed + UInt64(bf_feature[unsafe_offset=bf]), 4)
                neg_draw = -next_normal_f(seed)[0]
                last_feature = bf_feature[unsafe_offset=bf]
            final_score = ftz(identical_mul_add(neg_draw, score_std_dev, final_score))
            score_before = ftz(identical_mul_add(neg_draw, score_std_dev, score_before))
        gains[unsafe_offset=bf] = ftz(ftz(final_score - score_before) * Float32(1.0))


def _l2_gains(
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    n_live: Int,
    lambda_l2: Float32,
) -> List[Float32]:
    """`compute_optimal_splits_kernel[SCORE_FUNCTION_L2]` for every
    bin-feature, the kernel the device's `enqueue_score` launches for L2 and
    NewtonL2 alike (`greedy_search_helper.mojo`, `score_std_dev` passed as
    0, so the L2 score carries no noise): per candidate the two
    `add_leaf_score[L2]`s per leaf in dense leaf order, the score is the
    sum and the gain `ftz(ftz(score - 0) * 1)` (the unit feature weight).

    THE SPLIT (lane gbdt-cpu-rest-4-sym, 2026-11-23): the unit is one
    candidate, the device's thread; a task takes a run of candidates
    (`_l2_gains_range`), the count from `_gbdt_units` over `4 x leaves x
    candidates` operations."""
    var gains = List[Float32](length=hist_cells, fill=Float32(0.0))
    if hist_cells == 0:
        return gains^
    var units = _gbdt_units(hist_cells, 4 * n_live * hist_cells)
    var chunk = (hist_cells + units - 1) // units
    var hp = rebind[HostF32Ptr](hist.unsafe_ptr())
    var pp = rebind[HostF32Ptr](part_stats.unsafe_ptr())
    var gp = rebind[HostF32Ptr](gains.unsafe_ptr())

    def candidates(unit: Int) {imm chunk, imm hist_cells, imm n_live, imm lambda_l2, imm hp, imm pp, imm gp}:
        _l2_gains_range(
            hp, hist_cells, pp, n_live, lambda_l2, gp,
            unit * chunk, min((unit + 1) * chunk, hist_cells),
        )

    host_parallelize(candidates, units)
    _ = len(hist)
    _ = len(part_stats)
    return gains^


def _l2_gains_range(
    hp: HostF32Ptr,
    hist_cells: Int,
    part_stats: HostF32Ptr,
    n_live: Int,
    lambda_l2: Float32,
    gains: HostF32Ptr,
    lo: Int,
    hi: Int,
):
    """Candidates `[lo, hi)` of `_l2_gains`, each folding its leaves in
    dense leaf order as the kernel's thread does."""
    for bf in range(lo, hi):
        var score = Float32(0.0)
        var denum_sqr = Float32(1e-10)
        for i in range(n_live):
            var leaf_base = i * 2 * hist_cells
            var weight_left = max(hp[unsafe_offset=leaf_base + bf], Float32(0.0))
            var weight_right = ftz(max(part_stats[unsafe_offset=i * 2] - weight_left, Float32(0.0)))
            var sum_left = hp[unsafe_offset=leaf_base + hist_cells + bf]
            var sum_right = ftz(part_stats[unsafe_offset=i * 2 + 1] - sum_left)
            add_leaf_score[SCORE_FUNCTION_L2, False](
                sum_left, weight_left, lambda_l2, score, denum_sqr
            )
            add_leaf_score[SCORE_FUNCTION_L2, False](
                sum_right, weight_right, lambda_l2, score, denum_sqr
            )
        gains[unsafe_offset=bf] = ftz(ftz(score - Float32(0.0)) * Float32(1.0))


def _greedy_gains(
    score_function: Int,
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    n_live: Int,
    lambda_l2: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    bf_feature: List[Int],
) raises -> List[Float32]:
    """`enqueue_score`'s dispatch (`greedy_search_helper.mojo`): the L2
    kernel for L2 and NewtonL2, the cosine kernel (with the score noise)
    for Cosine and NewtonCosine. The Newton scores differ from their
    first-order twins only in the search planes (`second_order` on the
    search passes), never here."""
    if score_function == SCORE_FUNCTION_L2 or score_function == SCORE_FUNCTION_NEWTON_L2:
        return _l2_gains(hist, hist_cells, part_stats, n_live, lambda_l2)
    if score_function != SCORE_FUNCTION_COSINE and score_function != SCORE_FUNCTION_NEWTON_COSINE:
        raise Error(
            "score_function has no calcer here; only Cosine, NewtonCosine, L2"
            " and NewtonL2 are implemented"
        )
    return _cosine_gains(
        hist, hist_cells, part_stats, n_live, lambda_l2, score_std_dev,
        level_seed, bf_feature,
    )


def _iso_gains_range[cosine: Bool](
    hist: MutPointer[Float32, MutAnyOrigin],
    hist_cells: Int,
    stat_count: Int,
    part_stats: MutPointer[Float32, MutAnyOrigin],
    n_live: Int,
    lambda_l2: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    bf_feature: GbdtIntPtr,
    order: MutPointer[UInt32, MutAnyOrigin],
    run: Int,
    cell_sign: MutPointer[Int32, MutAnyOrigin],
    gains: HostF32Ptr,
    lo: Int,
    hi: Int,
):
    """Candidates `[lo, hi)` of `_iso_gains`, each the device thread's
    statements (`kernel/isotonic_scores.iso_optimal_splits_kernel`): the
    projected leaf fold into a score from 0 and a denominator from 1e-10,
    then the plain tail at the unit feature weight. The task's own pools
    (`2 * n_live` of them, the most a line holds)."""
    var stack = List[Float32](length=max(1, 2 * n_live * ISO_POOL_WORDS), fill=Float32(0.0))
    var stack_p = rebind[MutPointer[Float32, MutAnyOrigin]](stack.unsafe_ptr())
    for bf in range(lo, hi):
        var score = Float32(0.0)
        var denum_sqr = Float32(1e-10)
        for plane in range(1, stat_count):  # driver-loop: over the outputs (one gradient plane each)
            iso_candidate_sums[cosine](
                hist, part_stats, hist_cells, stat_count, plane, bf, order,
                n_live, run, cell_sign.unsafe_load(bf), lambda_l2, stack_p, 0,
                score, denum_sqr,
            )
        gains[unsafe_offset=bf] = iso_finish_gain[cosine](
            score, denum_sqr, score_std_dev, level_seed, bf_feature[unsafe_offset=bf],
            Float32(1.0),
        )
    _ = len(stack)


def _iso_gains(
    score_function: Int,
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    n_live: Int,
    lambda_l2: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    bf_feature: List[Int],
    order: List[UInt32],
    run: Int,
    cell_sign: List[Int32],
    # the stats planes: 1 + the loss's outputs (lane w1089h: MultiRMSE)
    stat_count: Int = 2,
) raises -> List[Float32]:
    """(lane w1089d) `_greedy_gains` for a fit with monotone constraints on
    symmetric trees: `iso_optimal_splits_kernel` for every bin-feature, each
    candidate's leaves folded through the projection
    (`greedy_subsets_searcher/isotonic_body.mojo`, rule 3) in the level's
    linear order `order` (subtrees of `run` leaves; `iso_linear_order` of the
    tree so far), `cell_sign` the sign of each cell's column. The L2 scores
    carry no noise, as the plain kernel's.

    THE SPLIT: the unit is one candidate, the device's thread; a task takes a
    run of candidates (`_iso_gains_range`) with its own pools, the count from
    `_gbdt_units` over `8 x outputs x leaves x candidates` operations."""
    var gains = List[Float32](length=hist_cells, fill=Float32(0.0))
    if hist_cells == 0:
        return gains^
    var l2_score = score_function == SCORE_FUNCTION_L2 or score_function == SCORE_FUNCTION_NEWTON_L2
    if not l2_score and score_function != SCORE_FUNCTION_COSINE and score_function != SCORE_FUNCTION_NEWTON_COSINE:
        raise Error(
            "score_function has no calcer here; only Cosine, NewtonCosine, L2"
            " and NewtonL2 are implemented"
        )
    if len(order) < n_live or len(cell_sign) < hist_cells or run < 1:
        raise Error(
            "monotone_constraints on symmetric trees: the level's order or"
            " the cells' signs are short (an internal bookkeeping fault;"
            " please report it)"
        )
    var units = _gbdt_units(hist_cells, 8 * (stat_count - 1) * n_live * hist_cells)
    var chunk = (hist_cells + units - 1) // units
    var hp = rebind[MutPointer[Float32, MutAnyOrigin]](hist.unsafe_ptr())
    var pp = rebind[MutPointer[Float32, MutAnyOrigin]](part_stats.unsafe_ptr())
    var op = rebind[MutPointer[UInt32, MutAnyOrigin]](order.unsafe_ptr())
    var cp = rebind[MutPointer[Int32, MutAnyOrigin]](cell_sign.unsafe_ptr())
    var gp = rebind[HostF32Ptr](gains.unsafe_ptr())
    var fp = rebind[GbdtIntPtr](bf_feature.unsafe_ptr())
    var std = Float32(0.0) if l2_score else score_std_dev

    def candidates(unit: Int) {imm chunk, imm hist_cells, imm stat_count, imm n_live, imm lambda_l2, imm std, imm level_seed, imm l2_score, imm run, imm hp, imm pp, imm op, imm cp, imm gp, imm fp}:
        if l2_score:
            _iso_gains_range[False](
                hp, hist_cells, stat_count, pp, n_live, lambda_l2, std, level_seed, fp,
                op, run, cp, gp, unit * chunk, min((unit + 1) * chunk, hist_cells),
            )
        else:
            _iso_gains_range[True](
                hp, hist_cells, stat_count, pp, n_live, lambda_l2, std, level_seed, fp,
                op, run, cp, gp, unit * chunk, min((unit + 1) * chunk, hist_cells),
            )

    host_parallelize(candidates, units)
    _ = len(hist)
    _ = len(part_stats)
    _ = len(order)
    _ = len(cell_sign)
    _ = len(bf_feature)
    return gains^


def _iso_cell_signs(layout: CompressedIndexLayout, column_signs: List[Int32]) raises -> List[Int32]:
    """(lane w1089d) The sign of every histogram cell of `layout`: its
    column's (`column_signs`, one a column), 0 on a one-hot column. The host
    twin of `isotonic_device.TIsotonicWorkspace.stage_tree`, once per tree."""
    if len(layout.features) != len(column_signs):
        raise Error(
            "monotone_constraints on symmetric trees: a tree's layout is not"
            " the fit's (an internal bookkeeping fault; please report it)"
        )
    var cells = List[Int32](length=max(1, layout.hist_cells), fill=Int32(0))
    for f in range(len(layout.features)):  # driver-loop: over the layout's columns (their cells)
        var sign = column_signs[f]
        if layout.features[f].one_hot_feature:
            sign = Int32(0)
        var first = Int(layout.features[f].first_fold_index)
        for b in range(Int(layout.features[f].folds)):  # driver-loop: over one column's cells
            cells[first + b] = sign
    return cells^


def _iso_shrink_rows(mut values: List[Float32], scale: Float32):
    """(lane w1089e) The model shrink of a fit with monotone constraints on
    symmetric trees over one cursor (`isotonic_body` rule 5): every value
    times `scale`, the device's `iso_shrink_kernel` (`iso_shrunk` the one
    statement). One statement per row, the rows in `_gbdt_units` contiguous
    ranges."""
    var n = len(values)
    if n == 0:
        return
    var units = _gbdt_units(n, n)
    var chunk = host_predict_chunk(n, units)
    var vp = rebind[HostF32Ptr](values.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n, imm vp, imm scale}:
        for r in range(unit * chunk, min(n, (unit + 1) * chunk)):
            vp[unsafe_offset=r] = iso_shrunk(vp[unsafe_offset=r], scale)

    host_parallelize(rows, units)
    _ = len(values)


def _iso_project_point(
    mut point: List[Float32], hess: List[Float64], order: List[UInt32], run: Int
) raises:
    """(lane w1089d) A moved leaf point projected onto the monotone
    constraint, in place: the device's `walker_isotonic_kernel`
    (`leaves_estimation/isotonic_walk.mojo`), one subtree of `run` leaves
    after another in the tree's linear order `order`, each leaf weighted by
    the step's denominator `hess` (the same double bits the device keeps).
    The one body `iso_project_run` (rules 2 and 4). A loop over the tree's
    leaves, never rows."""
    var n = len(point)
    if len(order) < n or len(hess) < n or run < 1 or n % run != 0:
        raise Error(
            "monotone_constraints on symmetric trees: the tree's order does"
            " not cover its leaves (an internal bookkeeping fault; please"
            " report it)"
        )
    var hbits = List[UInt64](capacity=n)
    for i in range(n):  # driver-loop: over the leaves
        hbits.append(bitcast[DType.uint64](hess[i]))
    var pool_sum = List[UInt64](length=max(1, n), fill=UInt64(0))
    var pool_weight = List[UInt64](length=max(1, n), fill=UInt64(0))
    var pool_count = List[UInt32](length=max(1, n), fill=UInt32(0))
    var pp = rebind[MutPointer[Float32, MutAnyOrigin]](point.unsafe_ptr())
    var op = rebind[MutPointer[UInt32, MutAnyOrigin]](order.unsafe_ptr())
    var hp = rebind[MutPointer[UInt64, MutAnyOrigin]](hbits.unsafe_ptr())
    var sp = rebind[MutPointer[UInt64, MutAnyOrigin]](pool_sum.unsafe_ptr())
    var wp = rebind[MutPointer[UInt64, MutAnyOrigin]](pool_weight.unsafe_ptr())
    var cp = rebind[MutPointer[UInt32, MutAnyOrigin]](pool_count.unsafe_ptr())
    for g in range(n // run):  # driver-loop: over the tree's subtrees
        iso_project_run(pp, op, hp, g * run, run, sp, wp, cp)
    # read and written through the pointers above: named past the last use
    _ = len(point)
    _ = len(order)
    _ = len(hbits)
    _ = len(pool_sum)
    _ = len(pool_weight)
    _ = len(pool_count)


# ===========================================================================
# THE BOOTSTRAP (`gbdt/gpu_util/kernel/bootstrap.mojo`)
# ===========================================================================


def gbdt_bootstrap_seeds(base_seed: UInt64) -> List[UInt64]:
    """`create_bootstrap_seeds` (`bootstrap.mojo:249-275`): splitmix64."""
    var seeds = List[UInt64](capacity=GBDT_BOOT_SEEDS)
    for i in range(GBDT_BOOT_SEEDS):  # driver-loop: over the seed slots
        seeds.append(bootstrap_seed(base_seed, i))
    return seeds^


def _bootstrap_pass(
    kind: Int,
    mut seeds: List[UInt64],
    mut stats: List[Float32],
    n_rows: Int,
    param: Float32,
    stat_count: Int = 2,
) raises -> Tuple[Float32, Float32]:
    """`launch_bootstrap` + `bootstrap_kernel` (`bootstrap.mojo:118-246`,
    `:292-348`) at `stat_count` planes (two by default), then `deterministic_sum_lanes_kernel[2]`
    over the block magnitudes. Returns the two folded magnitudes.

    THE SPLIT (lane gbdt-host-par): the unit is one device BLOCK. Thread
    `gid` of block `b` owns seed `gid`, the rows `gid, gid + stride, ...`
    and its two magnitudes, so no block reads or writes another's seeds,
    rows or `mag_part` pair. Inside a block everything is the kernel's
    order: a thread's draws and magnitudes ascending in its rows, the
    block's halving fold, and after the join the lane fold over the blocks
    in block order. Blocks go round robin to `_gbdt_units` tasks over
    `rows x planes` draws and multiplies; a task holds two block slabs."""
    if (
        kind != GBDT_BOOT_BAYESIAN
        and kind != GBDT_BOOT_BERNOULLI
        and kind != GBDT_BOOT_POISSON
    ):
        raise Error("gbdt host: bootstrap kind " + String(kind) + " is not restated")
    var by_rows = (n_rows + GBDT_BOOT_BLOCK - 1) // GBDT_BOOT_BLOCK
    var blocks = GBDT_BOOT_SEEDS // GBDT_BOOT_BLOCK
    if by_rows < blocks:
        blocks = by_rows
    if blocks < 1:
        blocks = 1
    var stride = blocks * GBDT_BOOT_BLOCK
    var mag_part = List[Float32](length=2 * blocks, fill=Float32(0.0))
    var units = _gbdt_units(blocks, 8 * n_rows * stat_count)
    var seeds_p = rebind[GbdtU64Ptr](seeds.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var mag_p = rebind[HostF32Ptr](mag_part.unsafe_ptr())

    def block_draws(unit: Int) {imm units, imm blocks, imm stride, imm kind, imm param, imm n_rows, imm stat_count, imm seeds_p, imm stats_p, imm mag_p}:
        var s_w = List[Float32](length=GBDT_BOOT_BLOCK, fill=Float32(0.0))
        var s_g = List[Float32](length=GBDT_BOOT_BLOCK, fill=Float32(0.0))
        var b = unit
        while b < blocks:
            for tid in range(GBDT_BOOT_BLOCK):
                var gid = b * GBDT_BOOT_BLOCK + tid
                var s = seeds_p[unsafe_offset=gid]
                var mag_w = Float32(0.0)
                var mag_g = Float32(0.0)
                var i = gid
                while i < n_rows:
                    # the one draw body (gbdt/gpu_util/bootstrap_body.mojo)
                    var bw = bootstrap_draw(kind, param, s)
                    var w = stats_p[unsafe_offset=i] * bw
                    stats_p[unsafe_offset=i] = w
                    mag_w += abs(w)
                    var gmax = Float32(0.0)
                    for k in range(1, stat_count):
                        var g = stats_p[unsafe_offset=k * n_rows + i] * bw
                        stats_p[unsafe_offset=k * n_rows + i] = g
                        var a = abs(g)
                        if a > gmax:  # the kernel's compare (a NaN keeps gmax)
                            gmax = a
                    mag_g += gmax
                    i += stride
                seeds_p[unsafe_offset=gid] = s
                s_w[tid] = mag_w
                s_g[tid] = mag_g
            # the halving fold consumes the slab; every word is written
            # again by the next block's threads
            mag_p[unsafe_offset=2 * b] = _halving_fold(s_w)
            mag_p[unsafe_offset=2 * b + 1] = _halving_fold(s_g)
            b += units

    host_parallelize(block_draws, units)
    _ = len(seeds)
    _ = len(stats)
    var mags = _deterministic_sum_lanes(mag_part, 2, blocks)
    return (mags[0], mags[1])


# ===========================================================================
# THE SCORE NOISE MAGNITUDE (`compute_target_std_dev`), shared by the
# symmetric, Depthwise and Lossguide host arms (moved here from
# gbdt_oracle_depthwise.mojo, lane/catboost-parity)
# ===========================================================================


def _target_std_dev(
    stats: List[Float32], n_rows: Int, stat_count: Int = 2,
    multiclass_optimization: Bool = False,
) -> Float64:
    """`compute_target_std_dev` (`greedy_search_helper.mojo:224-280`) over
    `compute_target_variance_kernel` (`compute_scores.mojo:274-318`) at stat
    count `stat_count`: `min(4 * 32, ceil(n / 512))` blocks of 512 threads striding the
    rows, the flushed per-thread accumulations of rows with weight above
    1e-15, the per-block halving folds stored flushed, the three-lane fold,
    then `sqrt(sum2 / (weight + 1e-100))` in double."""
    comptime B = 512
    var n_blocks = (n_rows + B - 1) // B
    if 4 * 32 < n_blocks:
        n_blocks = 4 * 32
    if n_blocks < 1:
        n_blocks = 1
    var stride = n_blocks * B
    var partials = List[Float32](length=3 * n_blocks, fill=Float32(0.0))
    # THE SPLIT (lane gbdt-host-par): the unit is one device block (its 512
    # threads' strided rows, read only, and its three partials); a thread's
    # flushed sums ascending in its rows and the block's halving folds are
    # the kernel's, and the three-lane fold over the blocks runs after the
    # join in block order. Blocks go round robin to `_gbdt_units` tasks over
    # `rows x planes` accumulations; a task holds three 512-word slabs.
    var units = _gbdt_units(n_blocks, 4 * n_rows * stat_count)
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var part_p = rebind[HostF32Ptr](partials.unsafe_ptr())

    def block_sums(unit: Int) {imm units, imm n_blocks, imm stride, imm n_rows, imm stat_count, imm multiclass_optimization, imm stats_p, imm part_p}:
        var s0 = List[Float32](length=B, fill=Float32(0.0))
        var s1 = List[Float32](length=B, fill=Float32(0.0))
        var s2 = List[Float32](length=B, fill=Float32(0.0))
        var b = unit
        while b < n_blocks:
            for tid in range(B):
                var weighted_sum = Float32(0.0)
                var weighted_sum2 = Float32(0.0)
                var total_weight = Float32(0.0)
                var i = B * b + tid
                while i < n_rows:
                    var w = stats_p[unsafe_offset=i]
                    if w > Float32(1e-15):
                        var stat_sum = Float32(0.0)
                        for k in range(1, stat_count):
                            var wt = stats_p[unsafe_offset=k * n_rows + i]
                            weighted_sum = ftz(weighted_sum + wt)
                            weighted_sum2 = ftz(weighted_sum2 + ftz(ftz(wt * wt) / w))
                            stat_sum = ftz(stat_sum + wt)
                        if multiclass_optimization:
                            weighted_sum = ftz(weighted_sum + -stat_sum)
                            weighted_sum2 = ftz(weighted_sum2 + ftz(ftz(stat_sum * stat_sum) / w))
                        total_weight = ftz(total_weight + w)
                    i += stride
                s0[tid] = weighted_sum
                s1[tid] = weighted_sum2
                s2[tid] = total_weight
            # every slab word is written again by the next block's threads
            part_p[unsafe_offset=3 * b] = ftz(_halving_fold_512(s0))
            part_p[unsafe_offset=3 * b + 1] = ftz(_halving_fold_512(s1))
            part_p[unsafe_offset=3 * b + 2] = ftz(_halving_fold_512(s2))
            b += units

    host_parallelize(block_sums, units)
    var l2 = _deterministic_sum_lanes(partials, 3, n_blocks)
    var sum2 = Float64(l2[1])
    var weight = Float64(l2[2])
    return std_dev_of_sums(sum2, weight)


def _halving_fold_512(mut slab: List[Float32]) -> Float32:
    var step = len(slab) // 2
    while step > 0:
        for t in range(step):
            slab[t] = slab[t] + slab[t + step]
        step //= 2
    return slab[0]


# ===========================================================================
# THE LEAF ESTIMATOR: the oracle and the Newton walker
# ===========================================================================


def _oracle_move_to(
    new_point: List[Float32],
    mut current_point: List[Float32],
    bins: List[Int],
    mut g_cursor: List[Float32],
    n_rows: Int,
):
    """`BinOptimizedOracle.move_to` (`pointwise_oracle.mojo:331-403`) for a
    single-dimensional loss: the Float32 shift against the current point,
    then `add_bin_model_value_kernel` (`kernel_add_model_value.mojo:
    114-183`), a plain add per row."""
    var shift = List[Float32](length=len(new_point), fill=Float32(0.0))
    for i in range(len(new_point)):  # driver-loop: over the leaves
        shift[i] = new_point[i] - current_point[i]
    # rows are the units (one device thread a row, one add each)
    var units = _gbdt_units(n_rows, 2 * n_rows)
    var chunk = (n_rows + units - 1) // units
    var shift_p = rebind[HostF32Ptr](shift.unsafe_ptr())
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](g_cursor.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm shift_p, imm bins_p, imm cursor_p}:
        for pos in range(unit * chunk, min((unit + 1) * chunk, n_rows)):
            cursor_p[unsafe_offset=pos] = cursor_p[unsafe_offset=pos] + shift_p[unsafe_offset=bins_p[unsafe_offset=pos]]

    host_parallelize(rows, units)
    _ = len(shift)
    for i in range(len(new_point)):  # driver-loop: over the leaves
        current_point[i] = new_point[i]


def _oracle_eval(
    g_target: List[Float32],
    g_cursor: List[Float32],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    border: Float32,
    lambda_reg: Float64,
    mut value: Float64,
    mut gradient: List[Float64],
    mut cached_der2: List[Float64],
    g_weights: List[Float32] = List[Float32](),
    objective: Int = GBDT_BOOST_LOGLOSS,
):
    """`write_value_and_first_derivatives`' single-dimensional arm
    (`pointwise_oracle.mojo:458-573`): `cross_entropy_kernel[True, True]`
    (plane 0 `ftz(weight * (c - p))`, plane 1 `ftz(weight * p * (1 - p))`,
    one score partial per 256-thread block), `compute_partition_stats` per
    leaf over the gathered order, and the value as the HOST Float32 fold of
    the partials in block order. Under `GBDT_BOOST_RMSE` the kernel is
    `pointwise_target_kernel[OBJECTIVE_RMSE, estimation=True]` (plane 0
    `ftz(weight * (t - p))`, plane 1 `ftz(weight * 1)`, the score
    `-weight * (t - p)^2`), the terms of `gbdt_oracle_losses.mojo::_loss_row`
    at unit weight; the objective is resolved once per block, outside the
    row loop."""
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var stats = List[Float32](length=2 * n_rows, fill=Float32(0.0))
    var fv = List[Float32](length=blocks, fill=Float32(0.0))
    var has_weights = len(g_weights) > 0
    # THE SPLIT (lane gbdt-host-par): the unit is the kernel's 256-thread
    # block, which writes its rows' two planes and folds its own score
    # partial through its own halving tree; a task takes a run of blocks
    var units = _gbdt_units(blocks, 16 * n_rows)
    var chunk = (blocks + units - 1) // max(units, 1)
    var target_p = rebind[HostF32Ptr](g_target.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](g_cursor.unsafe_ptr())
    var weights_p = rebind[HostF32Ptr](g_weights.unsafe_ptr())
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var fv_p = rebind[HostF32Ptr](fv.unsafe_ptr())

    var is_rmse = objective == GBDT_BOOST_RMSE

    def score_blocks(unit: Int) {imm chunk, imm blocks, imm n_rows, imm border, imm has_weights, imm is_rmse, imm target_p, imm cursor_p, imm weights_p, imm stats_p, imm fv_p}:
        var s_score = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        for b in range(unit * chunk, min((unit + 1) * chunk, blocks)):
            if is_rmse:
                for t in range(GBDT_MSE_BLOCK):
                    var i = b * GBDT_MSE_BLOCK + t
                    var score = Float32(0.0)
                    if i < n_rows:
                        var weight = Float32(1.0)
                        if has_weights:
                            weight = weights_p[unsafe_offset=i]
                        var r = _rmse_row(target_p[unsafe_offset=i], cursor_p[unsafe_offset=i], weight)
                        stats_p[unsafe_offset=i] = r.der
                        stats_p[unsafe_offset=n_rows + i] = weighted_der2[BODY_OBJ_RMSE](target_p[unsafe_offset=i], cursor_p[unsafe_offset=i], Float32(0.0), weight)
                        score = r.score
                    s_score[t] = score
                fv_p[unsafe_offset=b] = _halving_fold(s_score)
                continue
            for t in range(GBDT_MSE_BLOCK):
                var i = b * GBDT_MSE_BLOCK + t
                var score = Float32(0.0)
                if i < n_rows:
                    var weight = Float32(1.0)
                    if has_weights:
                        weight = weights_p[unsafe_offset=i]
                    var r = _cross_entropy_row(target_p[unsafe_offset=i], cursor_p[unsafe_offset=i], border, weight)
                    stats_p[unsafe_offset=i] = r.weighted_direction
                    stats_p[unsafe_offset=n_rows + i] = r.weighted_scale
                    score = r.score
                s_score[t] = score
            fv_p[unsafe_offset=b] = _halving_fold(s_score)

    host_parallelize(score_blocks, units)
    gradient.clear()
    cached_der2.clear()
    # `compute_partition_stats` per leaf, the chunks across the cores
    var leaf_stats = _partition_stats_level(
        stats, n_rows, 2, GBDT_PARTITION_CHUNKS, offsets, sizes, len(sizes)
    )
    for leaf in range(len(sizes)):  # driver-loop: over the leaves
        gradient.append(Float64(leaf_stats[2 * leaf]))
        cached_der2.append(Float64(leaf_stats[2 * leaf + 1]) + lambda_reg)
    # lane cpu4-gbdt: the oracle's value fold is the device's
    # `deterministic_sum_lanes_kernel[1]` order (was an ascending chain)
    value = Float64(_deterministic_sum_lanes(fv, 1, blocks)[0])


def _diagonal_direction(
    gradient: List[Float64], hessian: List[Float64]
) -> List[Float32]:
    """`_diagonal_direction` (`descent_helpers.mojo:81-100`)."""
    comptime EPS_1E20F = Float64(Float32(1e-20))
    var direction = List[Float32]()
    for i in range(len(gradient)):
        if hessian[i] > 0:
            direction.append(Float32(gradient[i] / (hessian[i] + EPS_1E20F)))
        else:
            direction.append(Float32(0.0))
    return direction^


def _walker_move(
    point: List[Float32], direction: List[Float32], step: Float64
) -> List[Float32]:
    """`_move` (`descent_helpers.mojo:186-195`)."""
    var moved = List[Float32]()
    for i in range(len(point)):
        # one rounding, as the default (contract=fast) build fused it
        moved.append(Float32(fma(step, Float64(direction[i]), Float64(point[i]))))
    return moved^


def _regularize(weights_cpu: List[Float64], mut point: List[Float32]):
    """`regularize` (`pointwise_oracle.mojo:954-965`), MinLeafWeight 1e-20."""
    for leaf in range(len(weights_cpu)):
        if weights_cpu[leaf] < 1e-20:
            point[leaf] = Float32(0.0)


def _second_derivatives(
    method: Int, weights_cpu: List[Float64], lambda_reg: Float64,
    cached_der2: List[Float64],
) -> List[Float64]:
    """`write_second_derivatives` (`pointwise_oracle.mojo:341-431`): the
    leaf weight plus lambda under Gradient, the cached Hessian under Newton.
    One body for both host walkers (this one and
    `gbdt_oracle_losses.mojo::_walker_estimate`; lane gbdt-cpu-rest-4-sym,
    2026-11-23, moved it here from the losses oracle)."""
    if method == LEAF_ESTIMATION_GRADIENT:
        var out = List[Float64]()
        for leaf in range(len(weights_cpu)):  # driver-loop: over the leaves
            out.append(weights_cpu[leaf] + lambda_reg)
        return out^
    return cached_der2.copy()


def _estimate_leaves(
    targets: List[Float32],
    cursor: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    border: Float32,
    l2_leaf_reg: Float32,
    iterations: Int,
    weights: List[Float32] = List[Float32](),
    objective: Int = GBDT_BOOST_LOGLOSS,
    method: Int = LEAF_ESTIMATION_NEWTON,
) raises -> List[Float32]:
    """`_estimate_and_apply`'s estimate (`doc_parallel_boosting.mojo:
    698-797`): the gathers by the row index, the oracle, and
    `newton_like_walker_estimate` with AnyImprovement
    (`descent_helpers.mojo:198-285`, `step_estimator.mojo:50-72`).
    `objective` picks the oracle's target kernel (`_oracle_eval`).
    `method` is the walker's second derivatives (`_second_derivatives`):
    the cached Hessian under Newton, the leaf weight plus lambda under
    Gradient (lane gbdt-cpu-rest-4-sym, 2026-11-23)."""
    var none = List[Float32]()
    return _estimate_leaves_walk[False](
        targets, cursor, row_index, offsets, sizes, n_rows, border,
        l2_leaf_reg, iterations, weights, objective, method, Float32(0.0),
        Float32(0.0), False, none, none,
    )


def _estimate_leaves_constrained(
    targets: List[Float32],
    cursor: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    border: Float32,
    l2_leaf_reg: Float32,
    iterations: Int,
    weights: List[Float32],
    reg_alpha: Float32,
    max_delta_step: Float32,
    has_bounds: Bool,
    lower: List[Float32],
    upper: List[Float32],
) raises -> List[Float32]:
    """`_estimate_leaves` (its default objective and method: Logloss,
    Newton) under split constraints: the constrained instantiation of the
    one walk (`_estimate_leaves_walk`)."""
    return _estimate_leaves_walk[True](
        targets, cursor, row_index, offsets, sizes, n_rows, border,
        l2_leaf_reg, iterations, weights, GBDT_BOOST_LOGLOSS,
        LEAF_ESTIMATION_NEWTON, reg_alpha, max_delta_step, has_bounds, lower,
        upper,
    )


def _estimate_leaves_iso(
    targets: List[Float32],
    cursor: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    border: Float32,
    l2_leaf_reg: Float32,
    iterations: Int,
    weights: List[Float32],
    objective: Int,
    method: Int,
    iso_order: List[UInt32],
    iso_run: Int,
) raises -> List[Float32]:
    """(lane w1089d) `_estimate_leaves` for a fit with monotone constraints
    on symmetric trees: the one walk (`_estimate_leaves_walk`) in its
    instantiation that projects every moved point onto the constraint, along
    the tree's linear order `iso_order` (subtrees of `iso_run` leaves). The
    device's `isotonic_walk_estimate`."""
    var none = List[Float32]()
    return _estimate_leaves_walk[False, True](
        targets, cursor, row_index, offsets, sizes, n_rows, border,
        l2_leaf_reg, iterations, weights, objective, method, Float32(0.0),
        Float32(0.0), False, none, none, iso_order, iso_run,
    )


def _estimate_leaves_walk[
    constrained: Bool,
    # (lane w1089d) monotone constraints on symmetric trees: every moved
    # point but the walk's start is projected (`_iso_project_point`) before
    # `_oracle_move_to` takes it, its weights the walker's second derivatives
    # at the current point. The last two arguments are read by this
    # instantiation only.
    isotonic: Bool = False,
](
    targets: List[Float32],
    cursor: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    border: Float32,
    l2_leaf_reg: Float32,
    iterations: Int,
    weights: List[Float32],
    objective: Int,
    method: Int,
    reg_alpha: Float32,
    max_delta_step: Float32,
    has_bounds: Bool,
    lower: List[Float32],
    upper: List[Float32],
    iso_order: List[UInt32] = List[UInt32](),
    iso_run: Int = 1,
) raises -> List[Float32]:
    """`_estimate_leaves`' body: THE walk of the oracle's losses, for a
    plain fit (`constrained` False: the five last arguments are unread and
    nothing of them is compiled) and for a fit with split constraints
    (lane gbdt-constraints-4, 2026-11-29; the non-symmetric host fit,
    `gbdt_oracle_depthwise.mojo::_ns_fit_core`). The constrained
    instantiation adds the device walk's two passes at the same points
    (`gbdt/methods/leaves_estimation/constrained_walk.mojo`):

      constrain  after every move and its `_regularize`, the start point
                 included: `_constrain_point` (the leaf's value bounds in
                 the model's bin order, `lower` / `upper` read with
                 `has_bounds`, and `max_delta_step`), before
                 `_oracle_move_to`;
      L1         after every accepted evaluation, when `reg_alpha > 0`:
                 the direction is `_l1_direction`'s.

    Every leaf of a constrained result is inside its limits."""
    var n_leaves = len(sizes)
    comptime if constrained:
        if has_bounds and (len(lower) != n_leaves or len(upper) != n_leaves):
            raise Error(
                "constrained leaf walk: " + String(len(lower)) + " bounds for "
                + String(n_leaves) + " leaves"
            )
    var g_target = List[Float32](length=n_rows, fill=Float32(0.0))
    var g_cursor = List[Float32](length=n_rows, fill=Float32(0.0))
    # the weighted arm gathers the weights in the same bin order
    var has_weights = len(weights) > 0
    var g_weights = List[Float32]()
    if has_weights:
        g_weights = List[Float32](length=n_rows, fill=Float32(0.0))
    var bins = List[Int](length=n_rows, fill=0)
    # THE SPLIT (lane gbdt-host-par): the gathers and
    # `fill_bins_from_partition_kernel` (`kernel_add_model_value.mojo:186-
    # 204`) move values, one position a device thread; a task owns a run of
    # positions and writes the leaf of each (a leaf's range clipped to it)
    var units = _gbdt_units(n_rows, 6 * n_rows)
    var chunk = (n_rows + units - 1) // units
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var off_p = rebind[GbdtIntPtr](offsets.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](sizes.unsafe_ptr())
    var gt_p = rebind[HostF32Ptr](g_target.unsafe_ptr())
    var gc_p = rebind[HostF32Ptr](g_cursor.unsafe_ptr())
    var gw_p = rebind[HostF32Ptr](g_weights.unsafe_ptr())
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())

    def gather(unit: Int) {imm chunk, imm n_rows, imm n_leaves, imm has_weights, imm targets_p, imm cursor_p, imm weights_p, imm row_p, imm off_p, imm sz_p, imm gt_p, imm gc_p, imm gw_p, imm bins_p}:
        var lo = unit * chunk
        var hi = min(lo + chunk, n_rows)
        for pos in range(lo, hi):
            var row = row_p[unsafe_offset=pos]
            gt_p[unsafe_offset=pos] = targets_p[unsafe_offset=row]
            gc_p[unsafe_offset=pos] = cursor_p[unsafe_offset=row]
            if has_weights:
                gw_p[unsafe_offset=pos] = weights_p[unsafe_offset=row]
        for leaf in range(n_leaves):
            for pos in range(max(off_p[unsafe_offset=leaf], lo), min(off_p[unsafe_offset=leaf] + sz_p[unsafe_offset=leaf], hi)):
                bins_p[unsafe_offset=pos] = leaf

    host_parallelize(gather, units)
    # WeightsCpu (`pointwise_oracle.mojo`, `make_bin_optimized_oracle`): the
    # exact leaf sizes unweighted; weighted, `compute_partition_stats` of the
    # gathered weights at ONE stat, (2 * 32 + 1 - 1) // 1 = 64 chunks
    var weights_cpu = List[Float64]()
    if has_weights:
        var weight_sums = List[Float32](length=n_leaves, fill=Float32(0.0))
        _pinned_partition_stats(
            g_weights, offsets, sizes, 2 * GBDT_PINNED_SM, weight_sums
        )
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            weights_cpu.append(Float64(weight_sums[leaf]))
    else:
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            weights_cpu.append(Float64(sizes[leaf]))
    var lambda_reg = Float64(l2_leaf_reg)
    var current_point = List[Float32](length=n_leaves, fill=Float32(0.0))

    var cur_point = List[Float32](length=n_leaves, fill=Float32(0.0))
    comptime if constrained:
        # the start point: the zero point under the limits
        _regularize(weights_cpu, cur_point)
        _constrain_point(cur_point, max_delta_step, has_bounds, lower, upper)
    var cur_value = Float64(0.0)
    var cur_grad = List[Float64]()
    var cached_der2 = List[Float64]()
    _oracle_move_to(cur_point, current_point, bins, g_cursor, n_rows)
    _oracle_eval(
        g_target, g_cursor, offsets, sizes, n_rows, border, lambda_reg,
        cur_value, cur_grad, cached_der2, g_weights, objective,
    )
    var cur_hess = _second_derivatives(method, weights_cpu, lambda_reg, cached_der2)
    var direction = _diagonal_direction(cur_grad, cur_hess)
    comptime if constrained:
        if reg_alpha > Float32(0.0):
            direction = _l1_direction(cur_grad, cur_hess, cur_point, reg_alpha)

    if iterations == 1:
        var result = _walker_move(cur_point, direction, 1.0)
        _regularize(weights_cpu, result)
        comptime if constrained:
            _constrain_point(result, max_delta_step, has_bounds, lower, upper)
        comptime if isotonic:
            _iso_project_point(result, cur_hess, iso_order, iso_run)
        return result^

    var updated = False
    var iteration = 0
    while iteration < iterations:
        var function_value = cur_value
        var step = Float64(1.0)
        var accepted = False
        var next_value = Float64(0.0)
        var next_grad = List[Float64]()
        while iteration < iterations or ((not updated) and iteration < 100):
            var next_point = _walker_move(cur_point, direction, step)
            _regularize(weights_cpu, next_point)
            comptime if constrained:
                _constrain_point(next_point, max_delta_step, has_bounds, lower, upper)
            comptime if isotonic:
                _iso_project_point(next_point, cur_hess, iso_order, iso_run)
            _oracle_move_to(next_point, current_point, bins, g_cursor, n_rows)
            _oracle_eval(
                g_target, g_cursor, offsets, sizes, n_rows, border, lambda_reg,
                next_value, next_grad, cached_der2, g_weights, objective,
            )
            if function_value <= next_value:
                cur_hess = _second_derivatives(method, weights_cpu, lambda_reg, cached_der2)
                cur_point = next_point.copy()
                cur_value = next_value
                cur_grad = next_grad.copy()
                direction = _diagonal_direction(cur_grad, cur_hess)
                comptime if constrained:
                    if reg_alpha > Float32(0.0):
                        direction = _l1_direction(cur_grad, cur_hess, cur_point, reg_alpha)
                iteration += 1
                updated = True
                accepted = True
                break
            iteration += 1
            step /= 2
        if not accepted:
            break
    return cur_point^


def apply_scaled_leaves_host(
    mut cursor: List[Float32],
    scaled: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_leaves: Int,
    dim: Int = 1,
    plane: Int = 0,
):
    """The host oracles' `add_model_value_kernel`: every row of leaf `l` (its
    partition range `row_index[offsets[l] .. + sizes[l]]`) takes
    `cursor + scaled[l * dim + d]` in plane `d` (`d * plane + row`), one add
    per row, the kernel's statement. One copy for the six oracles that each
    restated it (fb11 follow-up, 2026-11-17; moved here from
    `gbdt/methods/cursor_rescale.mojo`, which the device kernels import, so
    that it can split across the host pool).

    A row is in one leaf and takes one add per plane, so positions are the
    units (one device thread a row): a task owns a run of positions and
    visits each leaf's range clipped to it; `_gbdt_units` tasks."""
    var n_rows = 0
    for leaf in range(n_leaves):  # driver-loop: over the leaves (the partition's extent)
        n_rows = max(n_rows, offsets[leaf] + sizes[leaf])
    var units = _gbdt_units(n_rows, 3 * dim * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    var scaled_p = rebind[HostF32Ptr](scaled.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var off_p = rebind[GbdtIntPtr](offsets.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](sizes.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm n_leaves, imm dim, imm plane, imm cursor_p, imm scaled_p, imm row_p, imm off_p, imm sz_p}:
        var lo = unit * chunk
        var hi = min(lo + chunk, n_rows)
        for leaf in range(n_leaves):
            var first = max(off_p[unsafe_offset=leaf], lo)
            var stop = min(off_p[unsafe_offset=leaf] + sz_p[unsafe_offset=leaf], hi)
            for d in range(dim):
                var v = scaled_p[unsafe_offset=leaf * dim + d]
                for pos in range(first, stop):
                    var at = d * plane + row_p[unsafe_offset=pos]
                    cursor_p[unsafe_offset=at] = cursor_p[unsafe_offset=at] + v

    host_parallelize(rows, units)
    _ = len(cursor)
    _ = len(scaled)
    _ = len(row_index)
    _ = len(offsets)
    _ = len(sizes)


def rescale_apply_leaves_host(
    mut cursor: List[Float32],
    leaves: List[Float32],
    learning_rate: Float32,
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_leaves: Int,
    dim: Int = 1,
    plane: Int = 0,
) -> List[Float32]:
    """THE host leaf rescale (lane gbdt-leaf-body, 2026-11-23): one tree's
    estimated leaves (leaves x dim) rescaled once (`rescaled_leaves`, the
    device's `rescaled_leaf`: `round(leaf * rate)`) and added onto every row
    of its leaf (`apply_scaled_leaves_host`, the device's
    `add_model_value_kernel`); returns the rescaled values, which the stored
    model keeps. One body for every host fit (`gbdt_host_boost`,
    `gbdt_losses_host_fit`, `gbdt_multi_host_fit`, `gbdt_pointwise_host_fit`,
    `gbdt_ranking_pointwise_host_fit`, `_ns_fit_core`), each of which wrote
    these two statements itself; the same statements, bits unchanged. The
    sabotage arms coverage-gbdt-host_leaf_ulp and
    coverage-gbdt-host_boost_fused_cursor fault it here."""
    var scaled = rescaled_leaves(leaves, learning_rate)
    apply_scaled_leaves_host(
        cursor, scaled, row_index, offsets, sizes, n_leaves, dim, plane
    )
    return scaled^


def _identity_rows(mut row_index: List[Int], n_rows: Int):
    """`row_index[r] = r` (the root partition's row order, the device's
    `make_sequence`): one statement per row, the rows in `_gbdt_units`
    contiguous ranges."""
    var units = _gbdt_units(n_rows, n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm row_p}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            row_p[unsafe_offset=r] = r

    host_parallelize(rows, units)
    _ = len(row_index)


def _gather_rows(
    src: List[Float32],
    row_index: List[Int],
    n_rows: Int,
    mut dst: List[Float32],
    planes: Int = 1,
):
    """`dst[p * n_rows + pos] = src[p * n_rows + row_index[pos]]` for every
    position and plane (the device's `gather` by the partition's row order:
    a move, one thread a position), the positions in `_gbdt_units`
    contiguous ranges."""
    var units = _gbdt_units(n_rows, 2 * planes * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var src_p = rebind[HostF32Ptr](src.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var dst_p = rebind[HostF32Ptr](dst.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm planes, imm src_p, imm row_p, imm dst_p}:
        for pos in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            var row = row_p[unsafe_offset=pos]
            for p in range(planes):
                dst_p[unsafe_offset=p * n_rows + pos] = src_p[unsafe_offset=p * n_rows + row]

    host_parallelize(rows, units)
    _ = len(src)
    _ = len(row_index)
    _ = len(dst)


def _invert_rows(row_index: List[Int], n_rows: Int, mut inverse: List[Int]):
    """`inverse[row_index[pos]] = pos` (the device's scatter of the
    sequence by the partition's row order). `row_index` is a permutation,
    so the writes of any position range land on distinct rows: the
    positions run in `_gbdt_units` contiguous ranges."""
    var units = _gbdt_units(n_rows, 2 * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var inv_p = rebind[GbdtIntPtr](inverse.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm row_p, imm inv_p}:
        for pos in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            inv_p[unsafe_offset=row_p[unsafe_offset=pos]] = pos

    host_parallelize(rows, units)
    _ = len(row_index)
    _ = len(inverse)


def _leaf_bins(
    offsets: List[Int], sizes: List[Int], n_rows: Int, mut bins: List[Int]
):
    """`fill_bins_from_partition_kernel` (`kernel_add_model_value.mojo:186-
    204`): `bins[pos] = leaf` for every position of every leaf's range. A
    position is in one leaf: a task owns a run of positions and writes each
    leaf's range clipped to it; `_gbdt_units` tasks."""
    var n_leaves = len(sizes)
    var units = _gbdt_units(n_rows, n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var off_p = rebind[GbdtIntPtr](offsets.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](sizes.unsafe_ptr())
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm n_leaves, imm off_p, imm sz_p, imm bins_p}:
        var lo = unit * chunk
        var hi = min(lo + chunk, n_rows)
        for leaf in range(n_leaves):
            for pos in range(max(off_p[unsafe_offset=leaf], lo), min(off_p[unsafe_offset=leaf] + sz_p[unsafe_offset=leaf], hi)):
                bins_p[unsafe_offset=pos] = leaf

    host_parallelize(rows, units)
    _ = len(offsets)
    _ = len(sizes)
    _ = len(bins)


# ===========================================================================
# THE FIT
# ===========================================================================


@fieldwise_init
struct _HostLeafPartition(Movable):
    """`LeafPartition` (`doc_parallel_leaves_estimator.mojo:88-105`) on the
    host: rows grouped by leaf, `offsets`/`sizes` per leaf."""

    var row_index: List[Int]
    var offsets: List[Int]
    var sizes: List[Int]


def _partition_for_model(
    cindex: List[UInt32],
    layout: CompressedIndexLayout,
    tree_features: List[Int],
    tree_bins: List[Int],
    depth: Int,
    n_rows: Int,
) raises -> _HostLeafPartition:
    """`compute_bins_for_model` + `compute_bins_kernel` then
    `partition_from_bins` (`doc_parallel_leaves_estimator.mojo:108-260`,
    `gbdt/models/kernel/add_bin_values.mojo:226-273`): each row's leaf is
    the sum of `1 << level` over the levels whose split it passes (TakeBin,
    an equality, on a one-hot feature; TakeGreater otherwise), then a
    STABLE counting sort, rows ascending within a leaf."""
    if depth <= 0:
        # the device raises the same words before any launch
        raise Error("compute_bins_for_model: depth must be positive")
    var n_leaves = 1 << depth
    var bins = List[Int](length=n_rows, fill=0)
    # THE SPLIT (lane gbdt-host-par): integers only. The unit is a row
    # range. Task `c` writes its rows' leaves and counts them per leaf; the
    # leaf offsets and each (leaf, task) start are one running sum, leaves
    # ascending and tasks ascending inside a leaf; then task `c` writes its
    # rows from its own starts. The ranges ascend in the row, so the sort
    # stays STABLE (rows ascending within a leaf) at any task count. A task
    # holds one count per leaf, so the count is also bounded by
    # `rows / leaves` (a table larger than the task's rows costs more than
    # it saves, whatever the shape).
    var l_base = List[Int](capacity=depth)
    var l_mask = List[UInt32](capacity=depth)
    var l_value = List[UInt32](capacity=depth)
    var l_eq = List[Int](capacity=depth)
    for level in range(depth):  # driver-loop: over the tree's levels (one descriptor each)
        ref cf = layout.features[tree_features[level]]
        l_base.append(Int(cf.offset) * n_rows)
        l_mask.append(UInt32(cf.mask << cf.shift))
        l_value.append(UInt32(tree_bins[level]) << cf.shift)
        l_eq.append(1 if cf.one_hot_feature else 0)
    var units = _gbdt_units(n_rows, n_rows * (depth + 4))
    units = max(1, min(units, n_rows // n_leaves))
    var chunk = host_predict_chunk(n_rows, units)
    var starts = List[Int](length=units * n_leaves, fill=0)
    var rows = List[Int](length=n_rows, fill=0)
    var c_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())
    var base_p = rebind[GbdtIntPtr](l_base.unsafe_ptr())
    var mask_p = rebind[HostU32Ptr](l_mask.unsafe_ptr())
    var value_p = rebind[HostU32Ptr](l_value.unsafe_ptr())
    var eq_p = rebind[GbdtIntPtr](l_eq.unsafe_ptr())
    var starts_p = rebind[GbdtIntPtr](starts.unsafe_ptr())
    var rows_p = rebind[GbdtIntPtr](rows.unsafe_ptr())

    def leaf_of_rows(unit: Int) {imm chunk, imm n_rows, imm depth, imm n_leaves, imm c_p, imm bins_p, imm base_p, imm mask_p, imm value_p, imm eq_p, imm starts_p}:
        var first = unit * chunk
        var stop = min(n_rows, (unit + 1) * chunk)
        for level in range(depth):
            var base = base_p[unsafe_offset=level]
            var mask = mask_p[unsafe_offset=level]
            var value = value_p[unsafe_offset=level]
            var eq = eq_p[unsafe_offset=level] != 0
            for r in range(first, stop):
                var fv = c_p[unsafe_offset=base + r] & mask
                var split = (fv == value) if eq else (fv > value)
                if split:
                    bins_p[unsafe_offset=r] += 1 << level
        for r in range(first, stop):
            starts_p[unsafe_offset=unit * n_leaves + bins_p[unsafe_offset=r]] += 1

    host_parallelize(leaf_of_rows, units)
    var sizes = List[Int](length=n_leaves, fill=0)
    var offsets = List[Int](length=n_leaves, fill=0)
    var running = 0
    for i in range(n_leaves):  # driver-loop: over the leaves (a running sum: serial by nature)
        offsets[i] = running
        for unit in range(units):
            var count = starts[unit * n_leaves + i]
            starts[unit * n_leaves + i] = running
            running += count
        sizes[i] = running - offsets[i]

    def place_rows(unit: Int) {imm chunk, imm n_rows, imm n_leaves, imm bins_p, imm starts_p, imm rows_p}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            var at = unit * n_leaves + bins_p[unsafe_offset=r]
            rows_p[unsafe_offset=starts_p[unsafe_offset=at]] = r
            starts_p[unsafe_offset=at] += 1

    host_parallelize(place_rows, units)
    _ = len(bins)
    _ = len(starts)
    _ = len(l_base)
    _ = len(l_mask)
    _ = len(l_value)
    _ = len(l_eq)
    return _HostLeafPartition(rows^, offsets^, sizes^)


def _partition_for_tree(
    cindex: List[UInt32],
    layout: CompressedIndexLayout,
    tree_features: List[Int],
    tree_bins: List[Int],
    n_rows: Int,
) raises -> _HostLeafPartition:
    """`_partition_for_model` at the tree's own depth; a tree with no split
    is one leaf holding the rows in their order (the pointwise fits grow
    such trees; `_partition_for_model` refuses depth 0 as the device does)."""
    var depth = len(tree_features)
    if depth > 0:
        return _partition_for_model(
            cindex, layout, tree_features, tree_bins, depth, n_rows
        )
    var whole = List[Int](length=n_rows, fill=0)
    _identity_rows(whole, n_rows)
    return _HostLeafPartition(
        whole^, List[Int](length=1, fill=0), List[Int](length=1, fill=n_rows)
    )


def _onehot_code_range(col: HostF32Ptr, lo: Int, hi: Int) -> Int:
    """`cat_code_scan_kernel`'s lenient arm (`gbdt/data/cat_code_scan.mojo`,
    `onehot_column_max_code`) over the rows `[lo, hi)`: the largest
    `Int(v)` of the non-negative values, 0 at least; a NaN or a negative
    value never raises it, and a value at or past 2^31 (or +inf) is
    2^31 - 1, which the 255-category limit refuses."""
    var maxc = 0
    for r in range(lo, hi):
        var v = col[unsafe_offset=r]
        if v >= Float32(0.0):
            var code = 2147483647
            if v < Float32(2147483648.0):
                code = Int(v)
            if code > maxc:
                maxc = code
    return maxc


def gbdt_onehot_max_code(col: HostF32Ptr, n: Int) -> Int:
    """The one-hot cardinality scan of one column of `n` rows, the device's
    `onehot_column_max_code` (an integer maximum: any grouping). One maximum
    a task over a contiguous row range, then the maximum of those. Lane
    gbdt-rest-3 (2026-11-23): the one body of the one-hot grid here and of
    gbdt_oracle_ctr.mojo (whose `_ctr_max_code` it replaces); `Int(NaN)`
    had no defined value on either, so a NaN in a one_hot_features column
    was refused by name."""
    var units = _gbdt_units(n, 2 * n)
    var chunk = host_predict_chunk(n, units)
    var best = List[Int](length=max(units, 1), fill=0)
    var best_p = rebind[GbdtIntPtr](best.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n, imm col, imm best_p}:
        best_p[unsafe_offset=unit] = _onehot_code_range(
            col, min(n, unit * chunk), min(n, (unit + 1) * chunk)
        )

    host_parallelize(rows, units)
    var maxc = 0
    for u in range(len(best)):  # driver-loop: over the tasks' maxima
        if best[u] > maxc:
            maxc = best[u]
    _ = len(best)
    return maxc


def gbdt_host_fit(
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostParams,
    one_hot_in: List[Bool] = List[Bool](),
    bootstrap_kind: Int = -1,
    bootstrap_param: Float32 = Float32(1.0),
    random_strength: Float32 = Float32(0.0),
) raises -> GbdtHostModel:
    """`gbdt_host_fit_eval` with NO held-out set, the entry every caller
    that does not pass an eval set uses. Its bytes are unchanged by the
    held-out arm: with `eval.n_rows == 0` nothing below reads the test
    cursor, the detector is inert by construction and `best_iteration` stays
    0, which is what this returned before the arm existed."""
    var r = gbdt_host_fit_eval(
        x_colmajor, y, n_rows, n_features, params, one_hot_in,
        bootstrap_kind, bootstrap_param, random_strength,
        GbdtHostEval.none(),
    )
    return r.model^


def gbdt_host_one_hot_grid(
    mut grid: GbdtHostGrid,
    x_colmajor: List[Float32],
    n_rows: Int,
    n_features: Int,
    one_hot_in: List[Bool],
    # (lane w1070) empty, or one word per feature: the categories a
    # category-set column's map holds, 0 for every other feature
    # (gbdt/host/gbdt_oracle_ctr.mojo `gbdt_ctr_host_prelude`'s `set_counts`,
    # the same rule): such a column has one border a category
    set_counts: List[Int] = List[Int](),
) raises -> List[Bool]:
    """`_quantize_training_columns`' one-hot arm (`gbdt/train.mojo`): each
    column `one_hot_in` names (empty for none) gets one border `code + 0.5`
    for each of its `maxc + 1` codes (`gbdt_onehot_max_code`, the device
    scan's lenient arm; gbdt/data/quantization.mojo `one_hot_grid_borders`,
    the one body of both columns: a code the fit did not see has a bin of
    its own), `maxc + 1` folds (0 for a column of one code) and AsIs NaN
    treatment, written into `grid`; returns the per-feature one-hot flags
    the layout carries. The greedy loop's one-hot arm (`gbdt_host_fit_eval`)
    and the pointwise searcher's (`gbdt_oracle_pointwise.mojo`) both call it
    (lane gbdt-cpu-rest-4-pwl, 2026-11-23: moved word for word out of
    `gbdt_host_fit_eval`)."""
    var one_hot = List[Bool](length=n_features, fill=False)
    if len(one_hot_in) == n_features:
        for f in range(n_features):  # driver-loop: over the features (the column scan inside runs across the cores)
            if not one_hot_in[f]:
                continue
            one_hot[f] = True
            var categories = gbdt_onehot_max_code(
                rebind[HostF32Ptr](x_colmajor.unsafe_ptr()).unsafe_offset(f * n_rows), n_rows
            ) + 1
            if len(set_counts) > f and set_counts[f] > 0:
                # (the code `count` itself is the unseen category's: a warm fit's rows may hold it)
                if categories > set_counts[f] + 1:
                    raise Error(
                        "categorical feature " + String(f) + " holds the code " + String(categories - 1)
                        + " past its " + String(set_counts[f]) + " categories"
                    )
                categories = set_counts[f]
            if categories > ONE_HOT_MAX_CATEGORIES:
                raise Error("one-hot feature " + String(f) + " has more than 255 categories")
            # (audit w1070a) the one-hot grid's one body: one border a
            # category, so a category the fit did not see has a bin of its
            # own (gbdt/data/quantization.mojo `one_hot_grid_borders`)
            grid.fold_counts[f] = one_hot_grid_folds(categories)
            grid.borders[f] = one_hot_grid_borders(categories)
            grid.nan_treatment[f] = NAN_TREATMENT_AS_IS
    elif len(one_hot_in) != 0:
        raise Error("one_hot flags must be empty or one per feature")
    _ = len(x_colmajor)
    return one_hot^


def gbdt_learn_permutation(
    iteration: Int, random_seed: UInt64, perm_count: Int, est_p: Int
) -> Int:
    """Which permutation tree `iteration`'s STRUCTURE is searched on
    (`doc_parallel_boosting.mojo`, their `TRandom(iteration + seed)`,
    `Advance(10)`, `% (learnPermutationCount - 1)`, the modulus kept): the
    greedy loop (`gbdt_host_boost`) and the pointwise searcher
    (`gbdt_oracle_pointwise.mojo`) both call it (lane gbdt-cpu-rest-4-pwl,
    2026-11-23: moved word for word out of `gbdt_host_boost`)."""
    var learn_perm_count = perm_count - 1 if est_p != 0 else 1
    var learn_p = est_p
    if learn_perm_count > 1:
        var rnd = TRandom(UInt64(iteration) + random_seed)
        rnd.advance(10)
        learn_p = Int(rnd.next_uniform_l() % UInt64(learn_perm_count - 1))
    return learn_p


def gbdt_host_fit_eval(
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostParams,
    one_hot_in: List[Bool],
    bootstrap_kind: Int,
    bootstrap_param: Float32,
    random_strength: Float32,
    eval: GbdtHostEval,
    weights: List[Float32] = List[Float32](),
    objective: Int = GBDT_BOOST_LOGLOSS,
    starting_approx: Float64 = 0.0,
    feature_fraction: Float64 = 1.0,
    score_function: Int = SCORE_FUNCTION_COSINE,
    leaf_method: Int = LEAF_ESTIMATION_NEWTON,
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = UInt64(0),
    # (lane w1089d) empty, or the monotone signs of the fit's columns (here
    # its features: this arm has no category statistic): the loop's
    # `monotone` instantiation
    mono_signs: List[Int32] = List[Int32](),
) raises -> GbdtHostFitWithEval:
    """`train` then `fit_with_test` on the covered configuration (see the
    module docstring for what that is and what mirrors what).

    `mono_signs` (lane w1089d): monotone constraints on symmetric trees
    (`gbdt_host_boost`'s `monotone` instantiation); empty for none.

    `level_rsm` / `draw_seed` (lane w1074b): CatBoost's rsm below 1 and the
    seed that keys its draws (`gbdt_host_boost`); 1 draws nothing.

    `objective` is `GBDT_BOOST_LOGLOSS` or `GBDT_BOOST_RMSE` and
    `starting_approx` the resolved `boost_from_average` constant every
    cursor starts at (`gbdt_host_boost`).

    `eval` is the HELD-OUT arm (`gbdt/host/gbdt_oracle_eval.mojo`): their
    `testCursor`, the held-out curve, the overfitting detector and
    `ShrinkToBestIteration`. `eval.n_rows == 0` is no eval set, and the fit
    is then byte for byte the one this function ran before the arm existed
    -- an eval set does not reach the learn cursor, the borders, the splits
    or the leaves on the Plain doc-parallel path.

    `bootstrap_kind` (`GBDT_BOOT_*`, -1 none) and `random_strength` are the
    stochastic arm CatBoost's GPU defaults select (Bayesian at temperature
    1, strength 1; lane/catboost-parity, the gbdt-catboost-defaults lane):
    the per-tree `noise_rand` draw, `_bootstrap_pass` on both planes (whose
    magnitudes then set the fixed-point scale), the tree's
    `compute_target_std_dev` over the bootstrapped planes times the
    strength and `calc_score_model_length_mult`, one `level_rand` draw per
    level and the per-feature noise in `_cosine_gains`. The leaves are
    estimated on the learn target, not the bootstrapped planes, as the
    device's `_estimate_and_apply` does.

    `one_hot_in` (empty for none) names the ONE-HOT columns
    (gbdt/host/gbdt_oracle_onehot.mojo resolves them from the flags): their
    grid is `_quantize_training_columns`' one-hot arm (`gbdt/train.mojo:
    1990-2002`, borders `code + 0.5` below the largest code, folds `maxc + 1`
    or 0, AsIs), the layout carries the flag, the scan skips them and the
    split is an equality, as the device fit does."""
    if n_rows < 1 or n_features < 1:
        raise Error("train requires at least one row and one feature")
    if len(x_colmajor) != n_rows * n_features:
        raise Error("x_colmajor size mismatch")
    if len(y) != n_rows:
        raise Error("y size mismatch")
    if params.max_depth < 0:
        raise Error("max_depth must not be negative")

    var grid = gbdt_host_grid(
        x_colmajor, n_rows, n_features, params.border_count,
        params.border_build_max_samples, params.random_seed, params.nan_mode,
        params.border_type,
    )
    var one_hot = gbdt_host_one_hot_grid(
        grid, x_colmajor, n_rows, n_features, one_hot_in
    )
    var layout = build_layout(grid.fold_counts, one_hot)
    var cindex = _binarize_columns(x_colmajor, n_rows, n_features, grid, layout)

    # ---- the HELD-OUT arm (gbdt/host/gbdt_oracle_eval.mojo) ----
    # THE TEST ROWS ARE QUANTIZED AGAINST THE MODEL'S OWN BORDERS, the
    # contract `TestArm` states in as many words: the same `grid` and the
    # same `layout`, so the same feature offsets apply and every split
    # scores against the bins it was grown on.
    var has_test = eval.n_rows > 0
    if has_test:
        if len(eval.x_colmajor) != eval.n_rows * n_features:
            raise Error("eval_set x_colmajor size mismatch")
        if len(eval.y) != eval.n_rows:
            raise Error("eval_set y size mismatch")
    var test_cindex = List[UInt32]()
    if has_test:
        test_cindex = _binarize_columns(
            eval.x_colmajor, eval.n_rows, n_features, grid, layout
        )
    var cindexes = List[List[UInt32]]()
    cindexes.append(cindex^)
    # no tree CTRs on this arm: the fused per-tree loop
    var no_tree_ctr = List[GbdtTreeCtrHost]()
    if len(mono_signs) > 0:
        # (lane w1089d) monotone constraints on symmetric trees: the loop's
        # instantiation that scores under the projection, with or without
        # the draw of features a level; one test a fit
        if level_rsm < 1.0:
            return gbdt_host_boost[True, True](
                cindexes, 0, y, n_rows, n_features, grid^, layout, params,
                bootstrap_kind, bootstrap_param, random_strength, eval, test_cindex,
                no_tree_ctr, weights, objective, starting_approx, feature_fraction,
                score_function, leaf_method, level_rsm, draw_seed, mono_signs,
            )
        return gbdt_host_boost[False, True](
            cindexes, 0, y, n_rows, n_features, grid^, layout, params,
            bootstrap_kind, bootstrap_param, random_strength, eval, test_cindex,
            no_tree_ctr, weights, objective, starting_approx, feature_fraction,
            score_function, leaf_method, 1.0, UInt64(0), mono_signs,
        )
    if level_rsm < 1.0:
        # (lane w1074b) rsm below 1: the loop's instantiation that draws
        # features a level; one test a fit
        return gbdt_host_boost[True](
            cindexes, 0, y, n_rows, n_features, grid^, layout, params,
            bootstrap_kind, bootstrap_param, random_strength, eval, test_cindex,
            no_tree_ctr, weights, objective, starting_approx, feature_fraction,
            score_function, leaf_method, level_rsm, draw_seed,
        )
    return gbdt_host_boost(
        cindexes, 0, y, n_rows, n_features, grid^, layout, params,
        bootstrap_kind, bootstrap_param, random_strength, eval, test_cindex,
        no_tree_ctr, weights, objective, starting_approx, feature_fraction,
        score_function, leaf_method,
    )


# ---- the score and the partition chunk count at `stat_count` planes,
# moved here from gbdt_oracle_multiclass.mojo (lane gbdt-cpu-rest-4-cat,
# 2026-11-23): the multiclass loop and the tree-CTR level driver below
# both call them ----


def _stat_chunks(n_stats: Int) -> Int:
    """The chunk count of `compute_partition_stats` at `n_stats` planes
    (`partitions_reduce.mojo`): `(2 * 32 + n_stats - 1) // n_stats`, at
    least one."""
    return max((2 * GBDT_PINNED_SM + n_stats - 1) // n_stats, 1)


def _cosine_gain_n(
    hist: HostF32Ptr,
    hist_cells: Int,
    stat_count: Int,
    part_stats: HostF32Ptr,
    n_live: Int,
    bin_feature_id: Int,
    lambda_l2: Float32,
    multiclass_optimization: Bool,
    score_std_dev: Float32 = Float32(0.0),
    level_seed: UInt64 = 0,
    feature_id: Int = 0,
    l2_score: Bool = False,
) -> Float32:
    """One bin-feature of `compute_optimal_splits_kernel[COSINE]`
    (`compute_scores.mojo:140-224`) at `stat_count` planes: the per-class
    `AddLeaf`s, the running totals, the multiclass optimization terms, the
    sqrt normalization, per-feature noise, feature weight 1.0. `hist` and
    `part_stats` are the level's storage by pointer (a task of
    `_cosine_gains_n` calls this).

    `l2_score` is `compute_optimal_splits_kernel[L2]` instead, the kernel
    `enqueue_score` launches for the L2 score (lane gbdt-cpu-rest-4-sym,
    2026-11-23): the same `AddLeaf` sequence through
    `add_leaf_score[L2]` (`gbdt/methods/greedy_subsets_searcher/leafwise_score_body.mojo`), no
    normalization and no noise (the device passes `score_std_dev` 0)."""
    if l2_score:
        var l2_sum = Float32(0.0)
        var l2_denum = Float32(1e-10)
        for i in range(n_live):
            var leaf_base = i * stat_count * hist_cells
            var weight_left = max(hist[unsafe_offset=leaf_base + bin_feature_id], Float32(0.0))
            var weight_right = ftz(max(part_stats[unsafe_offset=i * stat_count] - weight_left, Float32(0.0)))
            var total_sum_left = Float32(0.0)
            var total_sum_part = Float32(0.0)
            for stat_id in range(1, stat_count):
                var sum_left = hist[unsafe_offset=leaf_base + stat_id * hist_cells + bin_feature_id]
                var part_stat = part_stats[unsafe_offset=i * stat_count + stat_id]
                var sum_right = ftz(part_stat - sum_left)
                add_leaf_score[SCORE_FUNCTION_L2, False](sum_left, weight_left, lambda_l2, l2_sum, l2_denum)
                add_leaf_score[SCORE_FUNCTION_L2, False](sum_right, weight_right, lambda_l2, l2_sum, l2_denum)
                total_sum_left = ftz(total_sum_left + sum_left)
                total_sum_part = ftz(total_sum_part + part_stat)
            if multiclass_optimization:
                var total_sum_right = ftz(total_sum_part - total_sum_left)
                add_leaf_score[SCORE_FUNCTION_L2, False](-total_sum_left, weight_left, lambda_l2, l2_sum, l2_denum)
                add_leaf_score[SCORE_FUNCTION_L2, False](-total_sum_right, weight_right, lambda_l2, l2_sum, l2_denum)
        return ftz(ftz(l2_sum - Float32(0.0)) * Float32(1.0))
    var score = Float32(0.0)
    var denum_sqr = Float32(1e-10)
    for i in range(n_live):
        var leaf_base = i * stat_count * hist_cells
        var weight_left = max(hist[unsafe_offset=leaf_base + bin_feature_id], Float32(0.0))
        var weight_right = ftz(max(part_stats[unsafe_offset=i * stat_count] - weight_left, Float32(0.0)))
        var total_sum_left = Float32(0.0)
        var total_sum_part = Float32(0.0)
        for stat_id in range(1, stat_count):
            var sum_left = hist[unsafe_offset=leaf_base + stat_id * hist_cells + bin_feature_id]
            var part_stat = part_stats[unsafe_offset=i * stat_count + stat_id]
            var sum_right = ftz(part_stat - sum_left)
            _add_leaf_cosine(sum_left, weight_left, lambda_l2, score, denum_sqr)
            _add_leaf_cosine(sum_right, weight_right, lambda_l2, score, denum_sqr)
            total_sum_left = ftz(total_sum_left + sum_left)
            total_sum_part = ftz(total_sum_part + part_stat)
        if multiclass_optimization:
            var total_sum_right = ftz(total_sum_part - total_sum_left)
            _add_leaf_cosine(-total_sum_left, weight_left, lambda_l2, score, denum_sqr)
            _add_leaf_cosine(-total_sum_right, weight_right, lambda_l2, score, denum_sqr)
    var final_score = score
    var score_before = Float32(0.0)
    final_score = cosine_gain(score, denum_sqr)
    if score_std_dev != Float32(0.0):
        var seed = advance_seed_k(level_seed + UInt64(feature_id), 4)
        var draw = next_normal_f(seed)
        var neg_draw = -draw[0]
        final_score = ftz(identical_mul_add(neg_draw, score_std_dev, final_score))
        score_before = ftz(identical_mul_add(neg_draw, score_std_dev, score_before))
    return ftz(ftz(final_score - score_before) * Float32(1.0))


def _cosine_gains_n(
    hist: List[Float32],
    hist_cells: Int,
    stat_count: Int,
    part_stats: List[Float32],
    n_live: Int,
    lambda_l2: Float32,
    multiclass_optimization: Bool,
    score_std_dev: Float32,
    level_seed: UInt64,
    bf_feature: List[Int],
    l2_score: Bool = False,
) -> List[Float32]:
    """`compute_optimal_splits_kernel[COSINE]` (or `[L2]` under `l2_score`)
    at `stat_count` planes over every bin-feature of a level:
    `gains[bf] = _cosine_gain_n(bf)`.

    THE SPLIT (lane gbdt-host-par): the unit is one candidate, the device
    thread: its leaves in dense order, its planes in order, its own noise
    draw (a function of the level seed and its feature). No candidate reads
    another's sums, so the candidates run in `_gbdt_units` contiguous
    ranges over `candidates x leaves x planes` AddLeaf pairs."""
    var gains = List[Float32](length=hist_cells, fill=Float32(0.0))
    var units = _gbdt_units(hist_cells, 8 * hist_cells * n_live * stat_count)
    var chunk = host_predict_chunk(hist_cells, units)
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())
    var part_p = rebind[HostF32Ptr](part_stats.unsafe_ptr())
    var feat_p = rebind[GbdtIntPtr](bf_feature.unsafe_ptr())
    var gains_p = rebind[HostF32Ptr](gains.unsafe_ptr())

    def candidates(unit: Int) {imm chunk, imm hist_cells, imm stat_count, imm n_live, imm lambda_l2, imm multiclass_optimization, imm score_std_dev, imm level_seed, imm l2_score, imm hist_p, imm part_p, imm feat_p, imm gains_p}:
        for bf in range(unit * chunk, min(hist_cells, (unit + 1) * chunk)):
            gains_p[unsafe_offset=bf] = _cosine_gain_n(
                hist_p, hist_cells, stat_count, part_p, n_live, bf,
                lambda_l2, multiclass_optimization,
                score_std_dev, level_seed, feat_p[unsafe_offset=bf], l2_score,
            )

    host_parallelize(candidates, units)
    _ = len(hist)
    _ = len(part_stats)
    _ = len(bf_feature)
    return gains^



def _tree_ctr_levels_host[
    # (lane w1074c) rsm below 1 with feature combinations: each level draws
    # among ITS candidates (the base columns, the persist slots the tree
    # holds and the candidate slots this level's combinations sit in:
    # `split_feature_draw.mojo`, THE COMBINATION COLUMNS) and the cells of
    # the others are taken out of the level's winner. The draw is the fit's,
    # in `tc.level_draw` (appended once by a fit that draws). The three
    # boosting loops take this instantiation for such a fit; every statement
    # it adds is under `comptime if level_draws`, so the `False` one is the
    # loop as it was.
    level_draws: Bool = False,
    # (lane w1089f) CatBoost's model_size_reg with feature combinations: each
    # level's gains are taken at its columns' weights
    # (`gbdt/methods/model_size_reg.mojo`, WITH FEATURE COMBINATIONS), the
    # state the fit's, in `tc.size_state`. The `False` one is the loop as it
    # was.
    size_reg: Bool = False,
    # (lane w1089f) monotone constraints on symmetric trees with feature
    # combinations: each level's gains under the projection (`_iso_gains`),
    # `cell_signs` the sign of every cell of the layout (a combination's: 0).
    # The device's `run_tree_ctr_tree[.., .., True]`.
    monotone: Bool = False,
](
    mut tc: GbdtTreeCtrHost,
    mut cindexes: List[List[UInt32]],
    mut test_cindex: List[UInt32],
    learn_p: Int,
    layout: CompressedIndexLayout,
    blocks: List[PolicyBlock],
    bf_feature: List[Int],
    bf_bin: List[Int],
    n_rows: Int,
    n_features: Int,
    max_depth: Int,
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    fixed_scale: Float32,
    mut level_rand: TRandom,
    mut row_index: List[Int],
    mut stats: List[Float32],
    mut p_off: List[Int],
    mut p_sz: List[Int],
    mut out_features: List[Int],
    mut out_bins: List[Int],
    score_function: Int = SCORE_FUNCTION_COSINE,
    # the stats planes (1 + the approx dimension) and MultiClass's pinned-
    # class terms (lane gbdt-cpu-rest-4-cat, 2026-11-23): `run_tree_ctr_tree`
    # takes `1 + approx_dim` planes; 2 is every one-output fit
    stat_count: Int = 2,
    multiclass_optimization: Bool = False,
    # (lane w1089f) read by the `monotone` instantiation only
    cell_signs: List[Int32] = List[Int32](),
) raises -> Int:
    """One oblivious tree with tree CTRs (feature combinations) on
    permutation `learn_p`'s index: the host column of `run_tree_ctr_tree`
    (`gbdt/methods/tree_ctr_search.mojo`), level by level in its order.

      1. `search_synchronized_symmetric_level`: the histograms over the
         whole layout (every live leaf when a slot of the index changed
         since the last histograms, `cindex_changed_since_histogram`;
         otherwise the smaller siblings and the subtraction), the scan, the
         partition stats, the scores, the winner, then the gates
         (`accept_symmetric_level_winner`) BEFORE the next level exists.
      2. `GbdtTreeCtrHost.take_winner`: the winner into the tree's tensor;
         a won candidate becomes the tree's next persist slot.
      3. `enqueue_post_winner`: the partition.
      4. `GbdtTreeCtrHost.mint_level`: the next level's candidates.

    The histogram, scan, subtraction, score and partition statements are
    the fused loop's own (`gbdt_host_boost`), called in the level's order,
    so a level's cells are the device's by the same argument as there. They
    run on the calling thread, as they do for every host GBDT fit: this
    loop adds no serial pass of its own, and the tree-CTR work between the
    levels is split across the workers (`gbdt_oracle_tree_ctr.mojo`).
    Serial by nature: the levels of one tree.

    Returns the live leaf count; `out_features` / `out_bins` are the
    accepted splits (a combination names its persist slot) and `row_index`,
    `stats`, `p_off`, `p_sz` the final partition. No level is speculated, so
    there is nothing to roll back.

    At `stat_count` above 2 (MultiClass, MultiClassOneVsAll) the level's
    statements are the multiclass loop's (`gbdt_oracle_multiclass.mojo`):
    the `_n` histogram blocks, the scan, subtraction and split at every
    plane, the partition stats at `_stat_chunks(stat_count)` chunks and
    `_cosine_gains_n`; at 2 they are the one-output loop's, unchanged."""
    var hist_cells = layout.hist_cells
    var max_leaves = 1 << max_depth
    var hist = List[Float32](
        length=max_leaves * stat_count * hist_cells, fill=Float32(0.0)
    )
    var ids_compute = List[Int](length=max_leaves, fill=0)
    var sub_from = List[Int](length=max_leaves, fill=0)
    var sub_what = List[Int](length=max_leaves, fill=0)
    var n_live = 1
    tc.begin_tree(learn_p, cindexes[learn_p])
    comptime if level_draws:
        # the draw's next tree over the layout's columns (base columns,
        # persist slots, candidate slots); once per tree
        if len(tc.level_draw) != 1:
            raise Error(
                "rsm below 1: the fit's tree-CTR state holds no draw (an"
                " internal bookkeeping fault; please report it)"
            )
        var lv_folds = List[Int](capacity=len(layout.features))
        for f in range(len(layout.features)):  # driver-loop: over the layout's columns (their fold counts, once per tree)
            lv_folds.append(Int(layout.features[f].folds))
        tc.level_draw[0].begin_tree(lv_folds)
    # (lane w1089f) read by the `size_reg` instantiation only
    var sz_folds = List[Int]()
    var sz_every_column = List[UInt8]()
    comptime if size_reg:
        for f in range(len(layout.features)):  # driver-loop: over the layout's columns (their fold counts, once per tree)
            sz_folds.append(Int(layout.features[f].folds))
        tc.begin_sized_tree(sz_folds)
    # (lane w1089f) the levels' signs so far; the `monotone` instantiation's
    var iso_signs = List[Int32]()
    comptime if monotone:
        if multiclass_optimization or len(cell_signs) != hist_cells:
            raise Error(
                "monotone_constraints on symmetric trees: the level search"
                " takes no multiclass loss and a sign a cell (an internal"
                " bookkeeping fault; please report it)"
            )
    for depth in range(max_depth):
        # `Random.NextUniformL()`, one draw per level before the launch
        var level_seed = level_rand.next_uniform_l()
        var half = n_live // 2
        var planned = depth > 0 and not tc.learn_changed
        tc.learn_changed = False
        var compute = List[Int]()
        if planned:
            for j in range(half):
                compute.append(ids_compute[j])
        else:
            for j in range(n_live):
                compute.append(j)

        var block_first_bin = 0
        for b in range(len(blocks)):
            ref blk = blocks[b]
            var total = 0
            for k in range(blk.count()):
                total += Int(blk.folds[k])
            if blk.policy == POLICY_BINARY and stat_count != 2:
                _binary_block_n(
                    blk, block_first_bin, hist_cells, stat_count, compute,
                    depth, p_off, p_sz, row_index, stats, cindexes[learn_p],
                    n_rows, fixed_scale, hist,
                )
            elif blk.policy == POLICY_HALF_BYTE and stat_count != 2:
                _half_byte_block_n(
                    blk, block_first_bin, hist_cells, stat_count, compute,
                    depth, p_off, p_sz, row_index, stats, cindexes[learn_p],
                    n_rows, fixed_scale, hist,
                )
            elif blk.policy == POLICY_ONE_BYTE and stat_count != 2:
                _one_byte_block_n(
                    blk, block_first_bin, hist_cells, stat_count, compute,
                    p_off, p_sz, row_index, stats, cindexes[learn_p], layout,
                    n_rows, fixed_scale, hist,
                )
            elif blk.policy == POLICY_BINARY:
                _binary_block(
                    blk, block_first_bin, hist_cells, compute, depth,
                    p_off, p_sz, row_index, stats, cindexes[learn_p], n_rows,
                    fixed_scale, hist,
                )
            elif blk.policy == POLICY_HALF_BYTE:
                _half_byte_block(
                    blk, block_first_bin, hist_cells, compute, depth,
                    p_off, p_sz, row_index, stats, cindexes[learn_p], n_rows,
                    fixed_scale, hist,
                )
            elif blk.policy == POLICY_ONE_BYTE:
                _one_byte_block(
                    blk, block_first_bin, hist_cells, compute, p_off, p_sz,
                    row_index, stats, cindexes[learn_p], layout, n_rows,
                    fixed_scale, hist,
                )
            block_first_bin += total

        # `scan_histograms_kernel` over the computed leaves
        _scan_histograms(hist, hist_cells, stat_count, compute, layout, n_features)

        # `substract_histograms_kernel`: the larger sibling, in place
        if planned and half > 0:
            _subtract_histograms(hist, hist_cells, sub_from, sub_what, half, stat_count)

        # `compute_partition_stats` over the live leaves
        var part_stats = _partition_stats_level(
            stats, n_rows, stat_count, _stat_chunks(stat_count), p_off, p_sz,
            n_live,
        )

        # the score and the device winner (`enqueue_score`'s dispatch, lanes
        # gbdt-cpu-rest-4-sym and -cat): the multi-plane cosine / L2 kernel
        # past two stats planes, the one-output dispatch at two
        var gains: List[Float32]
        comptime if monotone:
            # (lane w1089f) every candidate under the projection, in the
            # linear order of the tree so far, one output at a time
            var iso_order = iso_linear_order(iso_signs)
            gains = _iso_gains(
                score_function, hist, hist_cells, part_stats, n_live,
                l2_leaf_reg, score_std_dev, level_seed, bf_feature,
                iso_order, 1 << iso_level_masks(iso_signs)[2], cell_signs,
                stat_count,
            )
        else:
            if stat_count != 2:
                gains = _cosine_gains_n(
                    hist, hist_cells, stat_count, part_stats, n_live, l2_leaf_reg,
                    multiclass_optimization, score_std_dev, level_seed, bf_feature,
                    score_function == SCORE_FUNCTION_L2
                    or score_function == SCORE_FUNCTION_NEWTON_L2,
                )
            else:
                gains = _greedy_gains(
                    score_function, hist, hist_cells, part_stats, n_live, l2_leaf_reg,
                    score_std_dev, level_seed, bf_feature,
                )
        comptime if level_draws:
            # this level's candidates (the slots its combinations sit in were
            # minted at the end of the level before), then its draw among
            # them; the cells of every other column are no candidates
            tc.level_draw[0].level_slots(
                tc.n_base, tc.max_depth, len(tc.persist_tensor), tc.slot_live
            )
            tc.level_draw[0].draw_level(depth)
        comptime if size_reg:
            # (lane w1089f) model_size_reg: this level's weights over what it
            # drew, then each cell's gain times its column's, as the fused
            # loop's (`gbdt_host_boost`), before the masked cells below. Loops
            # over the layout's columns and cells, model structure
            comptime if level_draws:
                tc.stage_level_sizes(sz_folds, tc.level_draw[0].row.copy())
            else:
                tc.stage_level_sizes(sz_folds, sz_every_column)
            for bf in range(hist_cells):  # driver-loop: over the level's histogram cells
                gains[bf] = ftz(gains[bf] * tc.size_state[0].level_weights[bf_feature[bf]])
        comptime if level_draws:
            tc.level_draw[0].mask_level_gains(
                bf_feature, gains, hist_cells, -GBDT_FLOAT32_MAX
            )
        var best_bin = _gain_winner(gains, hist_cells)
        var best_gain = -GBDT_FLOAT32_MAX
        if best_bin != GBDT_SENTINEL:
            best_gain = gains[Int(best_bin)]

        # ---- the gates (`accept_symmetric_level_winner`), this level ----
        if best_bin == GBDT_SENTINEL or Int(best_bin) >= hist_cells:
            raise Error(
                # the one text, both columns (lane gbdt-units-10)
                infinite_score_message(depth, n_live)
            )
        var best_score = ftz(best_gain)
        if not (best_score > Float32(0.0)):
            break
        var won_f = bf_feature[Int(best_bin)]
        var won_b = bf_bin[Int(best_bin)]
        var repeated = False
        for i in range(len(out_features)):
            if out_features[i] == won_f and out_bins[i] == won_b:
                repeated = True
        if repeated:
            break
        # a winner on a slot holding no column ends the tree
        var split_f = tc.take_winner(
            learn_p, cindexes, test_cindex, won_f, won_b
        )
        if split_f < 0:
            break
        var split_b = won_b
        out_features.append(split_f)
        out_bins.append(split_b)
        comptime if monotone:
            # (lane w1089f) the level's sign: its winner's cell's
            iso_signs.append(cell_signs[Int(best_bin)])
        comptime if size_reg:
            # (lane w1089f) a single feature's statistic scores at 1 at the
            # tree's later levels; a combination's mark is its persist slot's
            tc.size_state[0].mark_level(split_f)

        # the split chain, every live leaf (`enqueue_post_winner`); a won
        # candidate's persist slot holds the candidate slot's bins
        ref sfeat = layout.features[split_f]
        _split_level(
            cindexes[learn_p], Int(sfeat.offset) * n_rows, sfeat.mask << sfeat.shift,
            UInt32(split_b) << sfeat.shift, sfeat.one_hot_feature, n_rows,
            n_live, hist_cells, row_index, stats, p_off, p_sz, hist,
            ids_compute, sub_from, sub_what, stat_count,
        )
        n_live = n_live * 2
        if depth + 1 < max_depth:
            tc.mint_level[size_reg](learn_p, cindexes[learn_p])
    tc.end_tree()
    return n_live


# ---- the per-tree feature sample (`feature_fraction` below 1): one body
# for the symmetric loop below and the non-symmetric driver
# (gbdt_oracle_depthwise.mojo), moved here from that driver (lane
# gbdt-cpu-rest, 2026-11-23) ----


def _ns_project_range(
    lo: Int,
    hi: Int,
    n_sel: Int,
    cindex: HostU32Ptr,
    t_cindex: HostU32Ptr,
    src_word: GbdtIntPtr,
    src_shift: HostU32Ptr,
    src_mask: HostU32Ptr,
    dst_word: GbdtIntPtr,
    dst_shift: HostU32Ptr,
):
    for k in range(n_sel):
        for r in range(lo, hi):
            var value = (cindex[unsafe_offset=src_word[unsafe_offset=k] + r] >> src_shift[unsafe_offset=k]) & src_mask[unsafe_offset=k]
            t_cindex[unsafe_offset=dst_word[unsafe_offset=k] + r] = t_cindex[unsafe_offset=dst_word[unsafe_offset=k] + r] | (value << dst_shift[unsafe_offset=k])


def _ns_project_index(
    cindex: List[UInt32],
    layout: CompressedIndexLayout,
    t_layout: CompressedIndexLayout,
    tree_folds: List[Int],
    n_rows: Int,
    n_features: Int,
) -> List[UInt32]:
    """The tree's projected compressed index: every sampled feature's bins
    read off the fit's index and OR-ed into the tree layout's word. The
    features of one destination word share it, so the unit is a ROW (a
    row's words are its own): the rows run in `_gbdt_units` contiguous
    ranges, the sampled features in order inside."""
    var t_cindex = List[UInt32](length=n_rows * t_layout.columns, fill=UInt32(0))
    var src_word = List[Int]()
    var src_shift = List[UInt32]()
    var src_mask = List[UInt32]()
    var dst_word = List[Int]()
    var dst_shift = List[UInt32]()
    for f in range(n_features):  # driver-loop: over the features, naming the sampled ones
        if tree_folds[f] <= 0:
            continue
        ref src = layout.features[f]
        ref dstf = t_layout.features[f]
        src_word.append(Int(src.offset) * n_rows)
        src_shift.append(src.shift)
        src_mask.append(src.mask)
        dst_word.append(Int(dstf.offset) * n_rows)
        dst_shift.append(dstf.shift)
    var n_sel = len(src_word)
    var units = _gbdt_units(n_rows, 4 * n_rows * n_sel)
    var chunk = host_predict_chunk(n_rows, units)
    var cindex_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var t_p = rebind[HostU32Ptr](t_cindex.unsafe_ptr())
    var sw_p = rebind[GbdtIntPtr](src_word.unsafe_ptr())
    var ss_p = rebind[HostU32Ptr](src_shift.unsafe_ptr())
    var sm_p = rebind[HostU32Ptr](src_mask.unsafe_ptr())
    var dw_p = rebind[GbdtIntPtr](dst_word.unsafe_ptr())
    var ds_p = rebind[HostU32Ptr](dst_shift.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm n_sel, imm cindex_p, imm t_p, imm sw_p, imm ss_p, imm sm_p, imm dw_p, imm ds_p}:
        _ns_project_range(
            unit * chunk, min(n_rows, (unit + 1) * chunk), n_sel, cindex_p,
            t_p, sw_p, ss_p, sm_p, dw_p, ds_p,
        )

    host_parallelize(rows, units)
    _ = len(cindex)
    _ = len(src_word)
    _ = len(src_shift)
    _ = len(src_mask)
    _ = len(dst_word)
    _ = len(dst_shift)
    _ = len(t_cindex)
    return t_cindex^


def _sample_tree_folds(
    folds: List[Int], fraction: Float64, mut random: TRandom,
    source: List[Int] = List[Int](),
) raises -> List[Int]:
    """`sample_tree_folds` (`gbdt/gpu_data/feature_sampling.mojo:31-54`),
    restated because that module defines a kernel: the eligible features,
    `max(1, Int(eligible * fraction + 0.5))`, the partial Fisher-Yates over
    `TRandom.uniform`, the full-length fold vector. `source` (the grid's,
    `GbdtHostGrid.source`): a categorical feature's columns are one feature
    of the draw (`split_feature_draw.mojo`, the two helpers both columns
    call)."""
    if not (fraction > 0.0) or fraction > 1.0:
        raise Error("feature_fraction must be finite and in (0, 1]")
    var eligible = tree_draw_heads(folds, source)
    # one rounding, as the default (contract=fast) build fused it
    var count = max(1, Int(fma(Float64(len(eligible)), fraction, 0.5)))
    if count >= len(eligible):
        return folds.copy()
    var result = List[Int](length=len(folds), fill=0)
    for i in range(count):
        var j = i + Int(random.uniform(UInt64(len(eligible) - i)))
        var selected = eligible[j]
        eligible[j] = eligible[i]
        eligible[i] = selected
        tree_draw_take(folds, source, selected, result)
    return result^


def gbdt_host_boost[
    # (lane w1074b) rsm below 1: each level draws its features
    # (`split_feature_draw.mojo`, THE RULE) and the cells of the others are
    # taken out of the level's winner, as the device's score launch skips
    # them (`level_draw_device.mojo`). The caller takes this instantiation
    # for a fit that draws; every statement it adds is under `comptime if
    # level_draws`, so the `False` one is the loop as it was.
    level_draws: Bool = False,
    # (lane w1089d) monotone constraints on symmetric trees, CatBoost's rule
    # (`greedy_subsets_searcher/isotonic_body.mojo`, THE RULE): each level's
    # candidates scored under the projection (`_iso_gains`), every leaf
    # estimate projected (`_estimate_leaves_iso`), `mono_signs` the signs of
    # the learner's columns. The caller takes this instantiation for such a
    # fit; every statement it adds is under `comptime if monotone`, so the
    # `False` one is the loop as it was.
    monotone: Bool = False,
    # (lane w1089d) CatBoost's model_size_reg (`gbdt/methods/
    # model_size_reg.mojo`, THE RULE): each level's gains times the columns'
    # weights of `size_state`, and a grown tree's splits marked in it. The
    # caller takes this instantiation for a fit that gives the parameter and
    # holds category statistics; every statement it adds is under `comptime
    # if size_reg`, so the `False` one is the loop as it was.
    size_reg: Bool = False,
](
    mut cindexes: List[List[UInt32]],
    est_p: Int,
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    var grid: GbdtHostGrid,
    layout: CompressedIndexLayout,
    params: GbdtHostParams,
    bootstrap_kind: Int,
    bootstrap_param: Float32,
    random_strength: Float32,
    eval: GbdtHostEval,
    mut test_cindex: List[UInt32],
    mut tree_ctr: List[GbdtTreeCtrHost],
    weights: List[Float32] = List[Float32](),
    objective: Int = GBDT_BOOST_LOGLOSS,
    starting_approx: Float64 = 0.0,
    feature_fraction: Float64 = 1.0,
    score_function: Int = SCORE_FUNCTION_COSINE,
    leaf_method: Int = LEAF_ESTIMATION_NEWTON,
    # (lane w1074b) CatBoost's rsm and the seed that keys its draws; read by
    # the `level_draws` instantiation only
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = UInt64(0),
    # (lane w1089d) the monotone signs of the learner's columns (1, -1, or 0
    # for a column without one); read by the `monotone` instantiation only
    mono_signs: List[Int32] = List[Int32](),
    # (lane w1089d) the fit's model_size_reg state, one entry, read and
    # marked by the `size_reg` instantiation only
    var size_state: List[TModelSizeReg] = List[TModelSizeReg](),
) raises -> GbdtHostFitWithEval:
    """`fit_with_test`'s Plain SymmetricTree Logloss and RMSE loop over ONE compressed
    index PER PERMUTATION (`gbdt/methods/doc_parallel_boosting.mojo:1821-1860`,
    `:2192-2228`, `:2841-2925`), `cindexes[p]` binned against the one `grid`
    and `layout`, `est_p` the estimation permutation whose leaves the model
    exports. One cursor per permutation, all starting at zero; each tree's
    structure is searched on the LEARN permutation (their `TRandom(iteration
    + seed)`, `Advance(10)`, `% (learnPermutationCount - 1)`), on that
    permutation's cursor and index; then every permutation estimates the
    SAME structure on its own cursor: the learn permutation over the
    searcher's partition, the others over the stable counting sort of
    `compute_bins_for_model` + `partition_from_bins`
    (`leaves_estimation/doc_parallel_leaves_estimator.mojo:108-260`). The
    in-loop learn loss is the learn cursor's, the final one the estimation
    cursor's (`doc_parallel_boosting.mojo:2998-3010`).

    ONE permutation (every caller but the CTR arm,
    gbdt/host/gbdt_oracle_ctr.mojo) is `learn_p == est_p == 0` on every
    tree, which is the loop this function held before the permutations
    existed, statement for statement.

    TREE CTRS. `tree_ctr` is empty for every fit without feature
    combinations, and then nothing here differs from the loop above: the
    indexes are only read. With one entry (the CTR arm at
    `max_ctr_complexity` above 1) each tree's structure is grown by
    `_tree_ctr_levels_host`, the level-synchronized form of the device's
    `run_tree_ctr_tree`, which writes the tree-CTR slots of `cindexes` and
    `test_cindex` in place; the fused level loop and its gates then run
    zero levels, and the estimation, the held-out apply and the losses
    below are the same statements for both.

    THE OBJECTIVE (lane pv-gbdt-cpu-cat, 2026-11-22; this loop was Logloss
    only and `gbdt_oracle_rmse.mojo` held a one-permutation numeric twin).
    `GBDT_BOOST_RMSE` swaps the target kernel of the search pass, the
    estimation oracle and the loss passes (`_rmse_search_pass`,
    `_oracle_eval`'s RMSE arm, `_rmse_value`), and every cursor starts at
    `Float32(starting_approx)` (`doc_parallel_boosting.mojo`, `cursors`
    all filled with `start_value`). The leaves follow the device's
    `need_estimation`: RMSE at Newton 1 and ONE permutation takes the
    searcher's leaves (DEVIATION 64: `compute_partition_stats` over the
    final, bootstrapped and snapped stats planes, `_rmse_leaf_value`);
    with more than one permutation every permutation runs the walker, as
    Logloss always does, on the learn target. Every cursor takes
    `cursor + round(leaf * rate)` and the model stores `round(leaf * rate)`
    (`rescaled_leaves`, `apply_scaled_leaves_host`: the device's
    `add_model_value_kernel` since fb11; this loop still took the fused
    `fma(leaf, rate, cursor)` until this lane, a CPU-only difference,
    so the CPU column's Logloss bits change toward the device's).
    `starting_approx` is not written to the model here; the caller writes
    the `bias` record (`gbdt_text_with_bias`).

    THE SCORE, THE LEAVES, THE START (lane gbdt-cpu-rest-4-sym,
    2026-11-23; this loop was Cosine, Newton leaves, RMSE at one iteration
    and a zero Logloss start only). `score_function` is the device's
    `enqueue_score` dispatch (`_greedy_gains`: the L2 kernel for L2 and
    NewtonL2, the cosine kernel for Cosine and NewtonCosine) over the
    search planes `secondDerAsWeights` keys (`is_second_order_score_function`:
    plane 0 the weighted second derivative under the Newton scores).
    `leaf_method` is the walker's second derivatives (Newton or Gradient,
    `_estimate_leaves`) at `params.leaf_estimation_iterations`; the
    searcher's own leaves stand where the device's `need_estimation` is
    False: Simple (`leaf_method` LEAF_ESTIMATION_SIMPLE, every permutation
    count: only the learn permutation's cursor moves; lane
    gbdt-cpu-rest-4-simple, 2026-11-23) and DEVIATION 64 (RMSE, Newton, one
    iteration, one permutation). A Logloss fit takes `starting_approx` exactly as RMSE does
    (every cursor filled with it: `boost_from_average`)."""
    var is_rmse = objective == GBDT_BOOST_RMSE
    if not is_rmse and objective != GBDT_BOOST_LOGLOSS:
        raise Error("gbdt_host_boost: objective must be Logloss or RMSE")
    if leaf_method != LEAF_ESTIMATION_NEWTON and leaf_method != LEAF_ESTIMATION_GRADIENT and leaf_method != LEAF_ESTIMATION_SIMPLE:
        raise Error("gbdt_host_boost: leaves are Newton, Gradient or Simple here")
    var second_order = is_second_order_score_function(score_function)
    if len(tree_ctr) > 1:
        raise Error("a fit takes at most one tree-CTR state")
    var tree_on = len(tree_ctr) == 1
    comptime if monotone:
        # (lane w1089d) what the device's instantiation refuses
        # (`fit_with_test[..., True]`): the admission was the caller's
        if len(mono_signs) != n_features or leaf_method == LEAF_ESTIMATION_SIMPLE:
            raise Error(
                "gbdt_host_boost: the instantiation of monotone constraints"
                " on symmetric trees was taken for another fit (an internal"
                " bookkeeping fault; please report it)"
            )
    comptime if size_reg:
        # (lane w1089d) what the device's instantiation refuses
        # (`fit_with_test[..., True]`): the admission was the caller's
        if len(size_state) != 1 or size_state[0].n_columns != n_features:
            raise Error(
                "gbdt_host_boost: the instantiation of model_size_reg was"
                " taken for another fit (an internal bookkeeping fault;"
                " please report it)"
            )
        if tree_on:
            # (lane w1089f) feature combinations: the level loop's state lives
            # with the fit's combinations (`_tree_ctr_levels_host[.., True]`)
            tree_ctr[0].size_state.append(size_state.pop())
    var perm_count = len(cindexes)
    if perm_count < 1:
        raise Error("gbdt host: no compressed index")
    if est_p < 0 or est_p >= perm_count:
        raise Error(
            "est_permutation " + String(est_p) + " is outside the "
            + String(perm_count) + " permutations given"
        )
    var blocks = blocks_for(layout, n_rows)
    var hist_cells = layout.hist_cells
    var has_test = eval.n_rows > 0
    var n_eval = eval.n_rows if has_test else 1
    # `CreateCursors`' test seed: the same starting point as the learn
    # cursors (`doc_parallel_boosting.mojo`, the test cursor filled with
    # `start_value` under boost_from_average, zero otherwise; RMSE's
    # `starting_approx` is zero exactly when boost_from_average is off)
    var test_cursor = List[Float32](length=n_eval, fill=Float32(starting_approx))
    var detector = gbdt_eval_detector(eval)
    var test_losses = List[Float64]()
    var stopped_early = False
    # the packed per-feature records `_apply_last_tree_to_test` writes
    var feat_offset = List[UInt32](length=n_features, fill=UInt32(0))
    var feat_mask = List[UInt32](length=n_features, fill=UInt32(0))
    var feat_shift = List[UInt32](length=n_features, fill=UInt32(0))
    var feat_one_hot = List[Bool](length=n_features, fill=False)
    for f in range(n_features):
        feat_offset[f] = layout.features[f].offset
        feat_mask[f] = layout.features[f].mask
        feat_shift[f] = layout.features[f].shift
        feat_one_hot[f] = layout.features[f].one_hot_feature

    # the flat bin-feature tables (`TTreeWorkspace.refresh_layout_metadata`,
    # `greedy_search_helper.mojo:3742-3798`)
    var bf_feature = List[Int](length=hist_cells, fill=0)
    var bf_bin = List[Int](length=hist_cells, fill=0)
    for f in range(n_features):
        ref lf = layout.features[f]
        for b in range(Int(lf.folds)):
            bf_feature[Int(lf.first_fold_index) + b] = f
            bf_bin[Int(lf.first_fold_index) + b] = b

    var max_depth = params.max_depth
    var max_leaves = 1 << max_depth
    var lr = params.learning_rate
    var border = params.logloss_border

    # `enqueue_fill(ctx, cursor, start_value)` with no boost from average
    # (`doc_parallel_boosting.mojo:1159-1164`), one per permutation, all
    # written to the same starting value (`:1839-1856`)
    var start_value = Float32(starting_approx)
    var cursors = List[List[Float32]]()
    for _ in range(perm_count):
        cursors.append(List[Float32](length=n_rows, fill=start_value))
    var stats = List[Float32](length=2 * n_rows, fill=Float32(0.0))
    var mse_blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_part = List[Float32](length=mse_blocks, fill=Float32(0.0))
    var mag_part = List[Float32](length=2 * mse_blocks, fill=Float32(0.0))

    var losses = List[Float64]()
    var tree_split_offsets = List[Int]()
    tree_split_offsets.append(0)
    var split_features = List[Int]()
    var split_bins = List[Int]()
    var tree_leaf_offsets = List[Int]()
    tree_leaf_offsets.append(0)
    var model_leaves = List[Float32]()

    # the stochastic arm (`doc_parallel_boosting.mojo:1470-1523`): the
    # bootstrap seeds and the per-tree noise stream, both off `random_seed`
    var bootstrap_on = bootstrap_kind >= 0
    var boot_seeds = List[UInt64]()
    if bootstrap_on:
        boot_seeds = gbdt_bootstrap_seeds(params.random_seed)
    var noise_rand = TRandom(params.random_seed)

    # the per-tree feature sample's state (see the loop): the searcher's
    # layout tables, the fit's own unless `feature_fraction` is below 1
    var ff_on = feature_fraction < 1.0
    # (lane w1089b) with feature combinations the fit's layout is pinned: the
    # columns a tree left out are no candidates of its levels
    # (`TSplitDraw.leave_out`), and nothing is repacked
    var ff_masks = ff_on and tree_on
    comptime if not level_draws:
        if ff_masks:
            raise Error(
                "gbdt_host_boost: feature_fraction below 1 with feature"
                " combinations runs the instantiation that draws features a"
                " level (an internal bookkeeping fault; please report it)"
            )
    var s_layout = layout.copy()
    var s_blocks = blocks.copy()
    var s_hist_cells = hist_cells
    var s_bf_feature = bf_feature.copy()
    var s_bf_bin = bf_bin.copy()
    # the learn permutation's whole index while a tree searches its projection
    # (exchanged, never copied)
    var full_cindex = List[UInt32]()
    var feature_random = TRandom(params.random_seed ^ UInt64(0x4645415455524553))
    # (lane w1074b) the fit's level draw: built by the `level_draws`
    # instantiation only (an empty list otherwise, never read)
    var level_draw = List[TSplitDraw]()
    var level_folds = List[Int]()
    # (lane w1089d) the fit's monotone state: written by the `monotone`
    # instantiation only (empty lists otherwise, never read): a tree's cell
    # signs, its levels' signs as it grows, and the grown tree's linear order
    var iso_cells = List[Int32]()
    var iso_signs = List[Int32]()
    var iso_grown_order = List[UInt32]()
    var iso_grown_run = 1
    # (lane w1089e) the model_size_reg fit's view of the layout a tree is
    # searched on: written by the `size_reg` instantiation only (empty lists
    # otherwise, never read)
    var size_folds = List[Int]()
    var size_every_column = List[UInt8]()
    comptime if level_draws:
        if tree_on:
            # (lane w1074c) feature combinations: a level's candidates are
            # made inside the tree, so the draw is the level loop's, held in
            # the fit's tree-CTR state (`_tree_ctr_levels_host[True]`,
            # which begins its trees itself); the refusal of the pair stood
            # here
            if len(tree_ctr[0].level_draw) == 0:
                tree_ctr[0].level_draw.append(
                    TSplitDraw(n_features, level_rsm, draw_seed)
                )
        else:
            level_draw.append(TSplitDraw(n_features, level_rsm, draw_seed))

    # `fit_loop_` (lane ab-loop-mode): the host clock read once before the
    # first round and once after the last (nothing inside the loop); the
    # rounds executed are the trees the loop added.
    # (lane w1089e) CatBoost's model shrink of a fit with monotone
    # constraints (`isotonic_body` rule 5): the factor, once per fit; unread
    # by every other fit
    var iso_shrink = Float64(1.0)
    comptime if monotone:
        iso_shrink = iso_model_shrink(lr)
    var fit_loop_t0 = fit_loop_start()
    for iteration in range(params.n_estimators):
        comptime if monotone:
            # (lane w1089e) the device loop's statements
            # (`fit_with_test[..., True]`): before every iteration after the
            # first the whole model so far times the fit's factor: every
            # permutation's cursor and the held-out one here, the stored
            # leaves and the start once, after the loop
            if iteration > 0:
                var shrink_by = Float32(iso_shrink)
                for p in range(perm_count):  # driver-loop: over the permutations (one cursor each)
                    _iso_shrink_rows(cursors[p], shrink_by)
                if has_test:
                    _iso_shrink_rows(test_cursor, shrink_by)
        # ---- which permutation the STRUCTURE is searched on
        # (`doc_parallel_boosting.mojo:2192-2219`), their modulus kept ----
        var learn_p = gbdt_learn_permutation(
            iteration, params.random_seed, perm_count, est_p
        )
        # ---- the gradients, the learn loss and the magnitudes ----
        if is_rmse:
            _rmse_search_pass(
                y, cursors[learn_p], n_rows, stats, fv_part, mag_part, weights,
                second_order,
            )
        else:
            _logloss_search_pass(
                y, cursors[learn_p], n_rows, border, stats, fv_part, mag_part,
                weights, second_order,
            )
        var fv = _deterministic_sum_lanes(fv_part, 1, mse_blocks)[0]
        var mags = _deterministic_sum_lanes(mag_part, 2, mse_blocks)
        # `calc_score_model_length_mult` (`random_score_helper.mojo:
        # 219-243`, host libm as theirs) and the per-tree seed, drawn every
        # tree whether or not the noise is on
        var noise_mult = Float64(0.0)
        if random_strength != Float32(0.0):
            # the device's one body (gbdt/methods/random_score_bodies.mojo)
            noise_mult = score_model_length_mult(
                Float64(n_rows), iteration, params.learning_rate
            )
        var tree_seed = noise_rand.next_uniform_l()
        if bootstrap_on:
            var bm = _bootstrap_pass(
                bootstrap_kind, boot_seeds, stats, n_rows, bootstrap_param
            )
            mags[0] = bm[0]
            mags[1] = bm[1]
        var fixed_scale = _choose_scale_from_magnitudes(mags[0], mags[1], n_rows)
        _snap_gradients(stats, n_rows, 2, fixed_scale)  # lane/sym-quality
        # `run_tree_layout`'s ScoreStdDev (`greedy_search_helper.mojo:
        # 5038-5051`) over the bootstrapped planes, and its level stream
        var score_std_dev = Float32(0.0)
        if random_strength != Float32(0.0):
            score_std_dev = Float32(
                Float64(Float32(noise_mult * Float64(random_strength)))
                * _target_std_dev(stats, n_rows)
            )
        var level_rand = TRandom(tree_seed)

        # ---- `run_tree_layout_traced`, every level (TWIN: the loop in
        # `gbdt_oracle_rmse.mojo::gbdt_rmse_host_fit`; edit both) ----
        # ---- the per-tree feature sample (`doc_parallel_boosting.mojo`,
        # `feature_fraction < 1`: `sample_tree_folds` on its own stream, the
        # tree layout and the learn index projected onto it, lane
        # gbdt-cpu-rest 2026-11-23). The searcher reads the `s_` layout,
        # blocks and bin-feature tables, which are the fit's own when the
        # fraction is 1; the splits it returns name the fit's features and
        # bins, so everything after the search reads the full layout.
        var tree_folds = List[Int]()
        if ff_on:
            tree_folds = _sample_tree_folds(
                grid.fold_counts, feature_fraction, feature_random, grid.source
            )
        comptime if level_draws:
            if ff_masks:
                tree_ctr[0].level_draw[0].leave_out(
                    tree_left_out(grid.fold_counts, tree_folds, grid.source)
                )
        if ff_on and not ff_masks:
            s_layout = build_layout(tree_folds, feat_one_hot)
            s_blocks = blocks_for(s_layout, n_rows)
            full_cindex = _ns_project_index(
                cindexes[learn_p], layout, s_layout, tree_folds, n_rows, n_features
            )
            swap(full_cindex, cindexes[learn_p])
            s_hist_cells = s_layout.hist_cells
            s_bf_feature = List[Int](length=s_hist_cells, fill=0)
            s_bf_bin = List[Int](length=s_hist_cells, fill=0)
            for f in range(n_features):  # driver-loop: over the features and their borders (the tree layout)
                ref lf = s_layout.features[f]
                for b in range(Int(lf.folds)):
                    s_bf_feature[Int(lf.first_fold_index) + b] = f
                    s_bf_bin[Int(lf.first_fold_index) + b] = b
        comptime if level_draws:
            if not tree_on:
                # the draw's next tree over the layout this tree is searched
                # on (the device's `TLevelDrawWorkspace.stage_tree`); with
                # feature combinations the level loop begins it
                level_folds.clear()
                for f in range(n_features):  # driver-loop: over features (the tree layout's fold counts)
                    level_folds.append(Int(s_layout.features[f].folds))
                level_draw[0].begin_tree(level_folds)
        comptime if monotone:
            # (lane w1089d) this tree's cell signs over the layout it is
            # searched on, and its levels' signs so far (none)
            iso_cells = _iso_cell_signs(s_layout, mono_signs)
            iso_signs.clear()
        comptime if size_reg:
            # (lane w1089e) model_size_reg: the next tree's marks cleared,
            # and the fold counts of the layout it is searched on (a column
            # with none is no candidate of its levels); the device's
            # `_size_reg_stage_tree`. With feature combinations the level loop
            # begins its trees itself
            if not tree_on:
                size_state[0].begin_tree(max_depth)
                size_folds.clear()
                for f in range(n_features):  # driver-loop: over features (the tree layout's fold counts)
                    size_folds.append(Int(s_layout.features[f].folds))

        var row_index = List[Int](length=n_rows, fill=0)
        _identity_rows(row_index, n_rows)
        var p_off = List[Int](length=max_leaves, fill=0)
        var p_sz = List[Int](length=max_leaves, fill=0)
        p_sz[0] = n_rows
        var hist = List[Float32](
            length=max_leaves * 2 * s_hist_cells, fill=Float32(0.0)
        )
        var ids_compute = List[Int](length=max_leaves, fill=0)
        var sub_from = List[Int](length=max_leaves, fill=0)
        var sub_what = List[Int](length=max_leaves, fill=0)
        var winners_score = List[Float32]()
        var winners_bf = List[UInt32]()
        var n_live = 1
        # TREE CTRS: the level-synchronized levels (a drain per level on
        # the device), which leave the tree's splits in `tc_features` /
        # `tc_bins` and the partition in `row_index`, `stats`, `p_off`,
        # `p_sz`; the fused loop below then runs no level
        var tc_features = List[Int]()
        var tc_bins = List[Int]()
        if tree_on:
            # ((lane w1074c) the level loop's instantiation is this fit's:
            # under rsm below 1 each level draws among its candidates)
            n_live = _tree_ctr_levels_host[level_draws, size_reg, monotone](
                tree_ctr[0], cindexes, test_cindex, learn_p, s_layout, s_blocks,
                s_bf_feature, s_bf_bin, n_rows, n_features, max_depth,
                params.l2_leaf_reg, score_std_dev, fixed_scale, level_rand,
                row_index, stats, p_off, p_sz, tc_features, tc_bins,
                score_function, cell_signs=iso_cells,
            )
        ref cindex = cindexes[learn_p]
        for depth in range(0 if tree_on else max_depth):
            # `Random.NextUniformL()`, one draw per level before the launch
            var level_seed = level_rand.next_uniform_l()
            var half = n_live // 2
            var planned = depth > 0
            var compute = List[Int]()
            if planned:
                for j in range(half):
                    compute.append(ids_compute[j])
            else:
                for j in range(n_live):
                    compute.append(j)

            var block_first_bin = 0
            for b in range(len(s_blocks)):
                ref blk = s_blocks[b]
                var total = 0
                for k in range(blk.count()):
                    total += Int(blk.folds[k])
                if blk.policy == POLICY_BINARY:
                    _binary_block(
                        blk, block_first_bin, s_hist_cells, compute, depth,
                        p_off, p_sz, row_index, stats, cindex, n_rows,
                        fixed_scale, hist,
                    )
                elif blk.policy == POLICY_HALF_BYTE:
                    _half_byte_block(
                        blk, block_first_bin, s_hist_cells, compute, depth,
                        p_off, p_sz, row_index, stats, cindex, n_rows,
                        fixed_scale, hist,
                    )
                elif blk.policy == POLICY_ONE_BYTE:
                    _one_byte_block(
                        blk, block_first_bin, s_hist_cells, compute, p_off, p_sz,
                        row_index, stats, cindex, s_layout, n_rows, fixed_scale,
                        hist,
                    )
                block_first_bin += total

            # `scan_histograms_kernel` over the computed leaves
            _scan_histograms(hist, s_hist_cells, 2, compute, s_layout, n_features)

            # `substract_histograms_kernel`: the larger sibling, in place
            if planned and half > 0:
                _subtract_histograms(hist, s_hist_cells, sub_from, sub_what, half)

            # `compute_partition_stats` over the live leaves
            var part_stats = _partition_stats_level(
                stats, n_rows, 2, GBDT_PARTITION_CHUNKS, p_off, p_sz, n_live
            )

            # the score and the device winner
            var gains: List[Float32]
            comptime if monotone:
                # (lane w1089d) every candidate under the projection, in the
                # linear order of the tree so far (the device's order launch
                # and `iso_optimal_splits_kernel`)
                var iso_order = iso_linear_order(iso_signs)
                gains = _iso_gains(
                    score_function, hist, s_hist_cells, part_stats, n_live,
                    params.l2_leaf_reg, score_std_dev, level_seed, s_bf_feature,
                    iso_order, 1 << iso_level_masks(iso_signs)[2], iso_cells,
                )
            else:
                gains = _greedy_gains(
                    score_function, hist, s_hist_cells, part_stats, n_live,
                    params.l2_leaf_reg, score_std_dev, level_seed, s_bf_feature,
                )
            comptime if level_draws:
                # this level's draw; the cells of the features it left out
                # are no candidates (masked below, after the weights of a
                # fit with model_size_reg, which read the draw)
                level_draw[0].draw_level(depth)
            comptime if size_reg:
                # (lane w1089d, w1089e) model_size_reg: this level's row of
                # weights (its most counted over what the level drew), then
                # each cell's gain times its column's weight, the score
                # kernel's last statement (`ftz(ftz(final - before) *
                # weight)`: the gain above is the same product at the weight
                # 1, which is exact, so this is the kernel's value); a
                # statistic an earlier level of this tree split on reads 1
                # (`TModelSizeReg.level_weight`, the device's
                # `size_level_weights_kernel`). Loops over the fit's columns
                # and the level's cells, model structure.
                comptime if level_draws:
                    size_state[0].stage_level(depth, size_folds, level_draw[0].row)
                else:
                    size_state[0].stage_level(depth, size_folds, size_every_column)
                for bf in range(s_hist_cells):  # driver-loop: over the level's histogram cells
                    gains[bf] = ftz(gains[bf] * size_state[0].level_weight(depth, s_bf_feature[bf]))
            comptime if level_draws:
                level_draw[0].mask_level_gains(
                    s_bf_feature, gains, s_hist_cells, -GBDT_FLOAT32_MAX
                )
            var best_bin = _gain_winner(gains, s_hist_cells)
            comptime if size_reg:
                # (lane w1089e) the level's winner: its statistic scores at 1
                # at this tree's later levels
                if best_bin != GBDT_SENTINEL:
                    size_state[0].mark_level(s_bf_feature[Int(best_bin)])
            var best_gain = -GBDT_FLOAT32_MAX
            if best_bin != GBDT_SENTINEL:
                best_gain = gains[Int(best_bin)]
            if best_bin != GBDT_SENTINEL:
                winners_score.append(ftz(best_gain))
            else:
                winners_score.append(ftz(-GBDT_FLOAT32_MAX))
            winners_bf.append(best_bin)
            comptime if monotone:
                # (lane w1089d) the level's sign: its winner's cell's (0 for
                # a winner that names no cell), as the device's order launch
                # reads it
                var level_sign = Int32(0)
                if best_bin != GBDT_SENTINEL:
                    level_sign = iso_cells[Int(best_bin)]
                iso_signs.append(level_sign)
            var bf_split = 0
            if best_bin != GBDT_SENTINEL:
                bf_split = Int(best_bin)

            # the split chain, every live leaf
            var split_f = s_bf_feature[bf_split] if s_hist_cells > 0 else 0
            var split_b = s_bf_bin[bf_split] if s_hist_cells > 0 else 0
            ref sfeat = s_layout.features[split_f]
            _split_level(
                cindex, Int(sfeat.offset) * n_rows, sfeat.mask << sfeat.shift,
                UInt32(split_b) << sfeat.shift, sfeat.one_hot_feature, n_rows,
                n_live, s_hist_cells, row_index, stats, p_off, p_sz, hist,
                ids_compute, sub_from, sub_what,
            )
            n_live = n_live * 2

        if ff_on and not ff_masks:
            # the whole index back: every permutation's estimation reads its own
            swap(full_cindex, cindexes[learn_p])

        # ---- the gates, post-tree, and the rollback ----
        var tree_features = List[Int]()
        var tree_bins = List[Int]()
        var grown = 0
        if tree_on:
            # accepted level by level, each gate applied before the next
            # level was searched: nothing was speculated, nothing rolls back
            for i in range(len(tc_features)):
                tree_features.append(tc_features[i])
                tree_bins.append(tc_bins[i])
            grown = len(tc_features)
        for d in range(0 if tree_on else max_depth):
            var best_score = winners_score[d]
            var best_bin_u = winners_bf[d]
            if best_bin_u == GBDT_SENTINEL or Int(best_bin_u) >= s_hist_cells:
                raise Error(
                    # the one text, both columns (lane gbdt-units-10)
                    infinite_score_message(d, 1 << d)
                )
            var cf_ = s_bf_feature[Int(best_bin_u)]
            var cb_ = s_bf_bin[Int(best_bin_u)]
            if not (best_score > Float32(0.0)):
                break
            var repeated = False
            for i in range(len(tree_features)):
                if tree_features[i] == cf_ and tree_bins[i] == cb_:
                    repeated = True
            if repeated:
                break
            tree_features.append(cf_)
            tree_bins.append(cb_)
            grown += 1
        if grown < max_depth and not tree_on:
            var live = n_live
            for _ in range(max_depth - grown):
                var h2 = live // 2
                for i in range(h2):
                    p_sz[i] = p_sz[i] + p_sz[h2 + i]
                live = h2
            n_live = live
        var sizes = List[Int]()
        var offsets = List[Int]()
        var covered_rows = 0
        for i in range(n_live):
            sizes.append(p_sz[i])
            offsets.append(p_off[i])
            covered_rows += p_sz[i]
        if covered_rows != n_rows:
            raise Error(
                "gbdt host: the final leaf partitions cover "
                + String(covered_rows) + " of " + String(n_rows) + " rows"
            )

        # ---- the estimation task, ONE PER PERMUTATION
        # (`doc_parallel_boosting.mojo:2841-2925`), and `AppendModels` ----
        # `est_scaled` is the estimation permutation's `round(leaf * rate)`,
        # the stored model's values
        var est_scaled = List[Float32]()
        comptime if size_reg:
            # (lane w1089d) model_size_reg: the grown tree's splits marked
            # for the trees after it (the device's `mark_columns` after its
            # search), a loop over the tree's levels
            # (a persist slot's column names no single feature's statistic: a
            # combination is marked by the fit's list of them)
            if tree_on:
                _ = tree_ctr[0].size_state[0].mark_columns(tree_features)
            else:
                _ = size_state[0].mark_columns(tree_features)
        comptime if monotone:
            # (lane w1089d) the grown tree's linear order, once for the
            # tree's estimation tasks (the device's
            # `TIsotonicWorkspace.stage_leaf_order`): a level's sign is its
            # column's for a border split, 0 for a one-hot one
            var grown_signs = List[Int32](capacity=grown)
            for i in range(grown):  # driver-loop: over the tree's levels
                var grown_sign = Int32(0)
                if not feat_one_hot[tree_features[i]]:
                    grown_sign = mono_signs[tree_features[i]]
                grown_signs.append(grown_sign)
            iso_grown_order = iso_linear_order(grown_signs)
            iso_grown_run = 1 << iso_level_masks(grown_signs)[2]
        # ((lane w1089d) `not monotone` is a compile-time word: a fit with
        # monotone constraints takes no searcher's leaves, which are not
        # projected; for every other fit the test is the one it was)
        if (not monotone) and (leaf_method == LEAF_ESTIMATION_SIMPLE or (
            is_rmse and perm_count == 1
            and leaf_method == LEAF_ESTIMATION_NEWTON
            and params.leaf_estimation_iterations == 1
        )):
            # the device's `need_estimation` False (Simple, and DEVIATION
            # 64): the searcher's own leaves off the final partition of the
            # stats planes, the `apply_to_cursor` tail
            # (`greedy_search_helper.mojo` `run_tree_layout_traced`), added
            # to the LEARN permutation's cursor only; the model stores them,
            # and no other permutation's cursor moves (the device runs no
            # estimation loop; lane gbdt-cpu-rest-4-simple, 2026-11-23: was
            # RMSE at Newton 1 and one permutation only)
            var leaf_sums = _partition_stats_level(
                stats, n_rows, 2, GBDT_PARTITION_CHUNKS, offsets, sizes, n_live
            )
            var leaf_values = List[Float32](length=n_live, fill=Float32(0.0))
            for i in range(n_live):  # driver-loop: over the leaves
                leaf_values[i] = _rmse_leaf_value(
                    leaf_sums[2 * i], leaf_sums[2 * i + 1], params.l2_leaf_reg
                )
            est_scaled = rescale_apply_leaves_host(
                cursors[learn_p], leaf_values, lr, row_index, offsets, sizes,
                n_live,
            )
        else:
            for p in range(perm_count):  # driver-loop: over the permutations
                var est_p_leaves: List[Float32]
                var scaled: List[Float32]
                if p == learn_p:
                    # the searcher's own partition
                    comptime if monotone:
                        est_p_leaves = _estimate_leaves_iso(
                            y, cursors[p], row_index, offsets, sizes, n_rows,
                            border, params.l2_leaf_reg,
                            params.leaf_estimation_iterations, weights, objective,
                            leaf_method, iso_grown_order, iso_grown_run,
                        )
                    else:
                        est_p_leaves = _estimate_leaves(
                            y, cursors[p], row_index, offsets, sizes, n_rows,
                            border, params.l2_leaf_reg,
                            params.leaf_estimation_iterations, weights, objective,
                            leaf_method,
                        )
                    scaled = rescale_apply_leaves_host(
                        cursors[p], est_p_leaves, lr, row_index, offsets,
                        sizes, len(sizes),
                    )
                else:
                    var part = _partition_for_model(
                        cindexes[p], layout, tree_features, tree_bins, grown,
                        n_rows,
                    )
                    comptime if monotone:
                        est_p_leaves = _estimate_leaves_iso(
                            y, cursors[p], part.row_index, part.offsets,
                            part.sizes, n_rows, border, params.l2_leaf_reg,
                            params.leaf_estimation_iterations, weights, objective,
                            leaf_method, iso_grown_order, iso_grown_run,
                        )
                    else:
                        est_p_leaves = _estimate_leaves(
                            y, cursors[p], part.row_index, part.offsets,
                            part.sizes, n_rows, border, params.l2_leaf_reg,
                            params.leaf_estimation_iterations, weights, objective,
                            leaf_method,
                        )
                    scaled = rescale_apply_leaves_host(
                        cursors[p], est_p_leaves, lr, part.row_index,
                        part.offsets, part.sizes, len(part.sizes),
                    )
                # the EXPORTED ensemble is the estimation permutation's
                if p == est_p:
                    est_scaled = scaled.copy()
        for i in range(grown):
            split_features.append(tree_features[i])
            split_bins.append(tree_bins[i])
        tree_split_offsets.append(len(split_features))
        for i in range(len(est_scaled)):
            model_leaves.append(est_scaled[i])
        tree_leaf_offsets.append(len(model_leaves))

        # ---- `AppendModels(..., learnCursors, testCursor)`
        # (`doc_parallel_boosting.h:391-396`): the SAME weak model onto the
        # held-out cursor, its loss through the SAME target kernel, and the
        # detector. A depth-0 tree adds nothing, as their apply returns
        # early. The stored values ALREADY carry the learning rate.
        if has_test:
            if grown > 0:
                var tree_values = est_scaled.copy()
                var test_bins = gbdt_eval_test_bins(
                    test_cindex, n_eval, tree_features, tree_bins,
                    feat_offset, feat_mask, feat_shift, feat_one_hot,
                )
                gbdt_eval_add_tree(test_cursor, test_bins, tree_values)
            # the held-out rows at their weights (unit when none), through
            # the learn loss's target kernel (`_test_loss`,
            # `doc_parallel_boosting.mojo`)
            var t_fv: Float32
            if is_rmse:
                t_fv = _rmse_value(eval.y, test_cursor, n_eval, eval.weights)
            else:
                t_fv = _logloss_value(eval.y, test_cursor, n_eval, border, eval.weights)
            var t_loss = -Float64(t_fv) / eval.loss_weight
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                # THEIR BREAK IS HERE, BEFORE the learn loss append
                # (`doc_parallel_boosting.mojo:2395-2411`): the stopping
                # iteration contributes a held-out point and NO learn point.
                stopped_early = True
                break

        # the learn loss read alongside this iteration's gradients
        if len(losses) < params.n_estimators:
            var v = Float64(fv)
            if iteration + 1 > 1:
                losses.append(-v / Float64(n_rows))
    var fit_loop = fit_loop_stop(fit_loop_t0, len(tree_split_offsets) - 1)

    # the final tree's loss: one more pass over the settled cursor, through
    # the SAME per-block partials and fold as the loop's, whether or not the
    # detector cut the loop short (`doc_parallel_boosting.mojo:2415-2516`)
    # (the ESTIMATION permutation's cursor, `doc_parallel_boosting.mojo:
    # 3001-3052`, which is the only cursor when there is one permutation)
    if is_rmse:
        losses.append(
            -Float64(_rmse_value(y, cursors[est_p], n_rows, weights))
            / Float64(n_rows)
        )
    else:
        losses.append(
            -Float64(_logloss_value(y, cursors[est_p], n_rows, border, weights))
            / Float64(n_rows)
        )

    # ---- `ShrinkToBestIteration` (`gbdt/train.mojo:2241-2254`) ----
    # Their SECOND tracker, not the detector's: fed only the iterations at
    # or past `best_model_min_trees`, so the cut can differ from
    # `best_iteration`. The shrink drops whole trees off the flat model.
    var shrink_to = gbdt_eval_shrink_point(
        test_losses, eval.want_best_model, eval.best_model_min_trees
    )
    var n_trees = len(tree_split_offsets) - 1
    if 0 < shrink_to and shrink_to < n_trees:
        while len(tree_split_offsets) - 1 > shrink_to:
            _ = tree_split_offsets.pop()
            _ = tree_leaf_offsets.pop()
        split_features.resize(
            tree_split_offsets[len(tree_split_offsets) - 1], 0
        )
        split_bins.resize(tree_split_offsets[len(tree_split_offsets) - 1], 0)
        model_leaves.resize(
            tree_leaf_offsets[len(tree_leaf_offsets) - 1], Float32(0.0)
        )
    # (lane w1089e, w1089f) the model shrink of the stored leaves and of the
    # start, over the trees the model keeps (`train`'s statements after its
    # own cut)
    var iso_start = starting_approx
    comptime if monotone:
        var iso_scales = iso_shrink_scales(len(tree_leaf_offsets) - 1, iso_shrink)
        for t in range(len(tree_leaf_offsets) - 1):  # driver-loop: over the model's trees
            for i in range(tree_leaf_offsets[t], tree_leaf_offsets[t + 1]):  # driver-loop: over one tree's leaves
                model_leaves[i] = iso_shrunk_leaf(model_leaves[i], iso_scales[t])
        iso_start = starting_approx * iso_scales[0]

    var model = GbdtHostModel(
        grid.fold_counts.copy(), grid.borders.copy(), grid.nan_treatment.copy(),
        tree_split_offsets^, split_features^, split_bins^, tree_leaf_offsets^,
        model_leaves^, losses^, detector.best_iteration, stopped_early,
    )
    model.fit_loop = fit_loop^
    comptime if monotone:
        # (lane w1089e) the start as the model shrink left it, for the
        # caller's `bias` record
        model.shrunk_start = iso_start
    return GbdtHostFitWithEval(
        model^,
        GbdtHostEvalFit(test_losses^, detector.best_iteration, stopped_early),
    )


# ===========================================================================
# THE MODEL TEXT (`gbdt/models/model_text.mojo`)
# ===========================================================================


def _hex_fixed(v: UInt64, digits: Int) -> String:
    """`_hex_fixed` (`model_text.mojo:268-274`)."""
    var table = String("0123456789abcdef")
    var out = String("")
    for i in range(digits):
        var nib = Int((v >> UInt64((digits - 1 - i) * 4)) & UInt64(0xF))
        out += String(table[byte=nib])
    return out^


def gbdt_f32_token(v: Float32) -> String:
    """`f32_token` (`model_text.mojo:303-307`)."""
    return String(v) + "/" + _hex_fixed(UInt64(bitcast[DType.uint32](v)), 8)


def gbdt_f64_token(v: Float64) -> String:
    """`f64_token` (`model_text.mojo:310-312`)."""
    return String(v) + "/" + _hex_fixed(bitcast[DType.uint64](v), 16)


def _nan_token(treatment: Int) raises -> String:
    """`nan_treatment_token` (`model_text.mojo:232-244`)."""
    if treatment == NAN_TREATMENT_AS_IS:
        return String("as_is")
    if treatment == NAN_TREATMENT_AS_FALSE:
        return String("as_false")
    if treatment == NAN_TREATMENT_AS_TRUE:
        return String("as_true")
    raise Error("unknown nan treatment " + String(treatment))


def gbdt_host_model_text(m: GbdtHostModel) raises -> String:
    """`model_text` (`model_text.mojo:374-670`) for a float-only oblivious
    one-dimensional model with zero bias: the header comment, the four
    header records, one `feature` record per column (one-hot flags carried,
    all 0, as `train` hands `column_one_hot`), then `tree`/`split`/`leaf`
    records and the `loss` records."""
    var n_features = len(m.fold_counts)
    var out = String("")
    out += "# mojolearn model. One record per line, keyword first.\n"
    out += "# Every float is <decimal>/<IEEE-754 bits in hex>; the BITS are\n"
    out += "# what is loaded, because this toolchain's decimal formatter\n"
    out += "# loses one ULP on ~0.46% of float32 values (measured).\n"
    out += "# Format and CTR seam: gbdt/models/model_text.mojo.\n"
    out += String("format ") + String("mojolearn-model") + " " + String(2) + "\n"
    out += (
        String("features ") + String(n_features) + " "
        + String(n_features) + "\n"
    )
    out += String("trees ") + String(m.n_trees()) + "\n"
    out += String("losses ") + String(len(m.losses)) + "\n"
    for f in range(n_features):
        var line = (
            String("feature ") + String(f) + " folds "
            + String(m.fold_counts[f]) + " one_hot " + String(0)
            + " type " + String("float")
            + " nan " + _nan_token(m.nan_treatment[f])
            + " borders " + String(len(m.borders[f]))
        )
        for b in range(len(m.borders[f])):
            line += " " + gbdt_f32_token(m.borders[f][b])
        out += line + "\n"
    for t in range(m.n_trees()):
        var lo = m.tree_split_offsets[t]
        var depth = m.tree_split_offsets[t + 1] - lo
        var leaf_lo = m.tree_leaf_offsets[t]
        var n_values = (1 << depth) * 1
        if m.tree_leaf_offsets[t + 1] - leaf_lo != n_values:
            raise Error(
                "tree " + String(t) + " has depth " + String(depth)
                + ", dim 1 and "
                + String(m.tree_leaf_offsets[t + 1] - leaf_lo)
                + " leaf values, not " + String(n_values)
            )
        out += (
            String("tree ") + String(t) + " depth " + String(depth)
            + " dim " + String(1) + " weights " + String(0) + "\n"
        )
        for level in range(depth):
            out += (
                String("split ") + String(t) + " " + String(level) + " "
                + String(m.split_features[lo + level]) + " "
                + String(m.split_bins[lo + level]) + "\n"
            )
        for i in range(n_values):
            out += (
                String("leaf ") + String(t) + " " + String(i) + " "
                + gbdt_f32_token(m.leaf_values[leaf_lo + i]) + "\n"
            )
    for i in range(len(m.losses)):
        out += String("loss ") + String(i) + " " + gbdt_f64_token(m.losses[i]) + "\n"
    return out^
