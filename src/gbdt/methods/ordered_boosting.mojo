# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CatBoost's GPU Ordered boosting for `GradientBoosting(boosting_type=
'Ordered')` (lane/catboost-parity, 2026-09-19).

Reference: `catboost/cuda/methods/dynamic_boosting.h` (`TDynamicBoosting`,
CatBoost `54a8143a`), with the weak learner it runs,
`TFeatureParallelPointwiseObliviousTree` (`feature_parallel_pointwise_
oblivious_tree.h`) and its fold searcher `TFeatureParallelObliviousTreeSearcher`
(`oblivious_tree_structure_searcher.cpp`). Their GPU learner takes this arm for
every Ordered fit: `DataPartitionType` is FeatureParallel by default
(`boosting_options.cpp:25`) and only a Plain fit is moved to DocParallel
(`cuda/train_lib/train.cpp:73-84`), where Ordered is refused
(`boosting_options.cpp:71-74`).

## What one fit does, in their order

`CreateState` (`dynamic_boosting.h:555-640`):

  * `permutation_count` datasets (default 4, `boosting_options.cpp:14`), each
    `GetPermutation(dataProvider, id, blockSize)` (`data/permutation.h:98-104`)
    of the learn pool. Permutation 0 is the IDENTITY of the pool, and the pool
    their Ordered fit sees was SHUFFLED AT LOAD (`ShuffleLearnDataIfNeeded`,
    `private/libs/algo/preprocess.cpp:161-199`: `NeedShuffle` is true for an
    Ordered fit with no time column). Both are restated: `ordered_permutations`
    composes the load shuffle with each `TDataPermutation`.
  * `blockSize` is `GetPermutationBlockSize` (`dynamic_boosting.h:115-128`):
    1 below 50,000 rows, else `fold_permutation_block` (64 when unset or 0,
    `cuda/train_lib/train.cpp:115-118`) rounded to a power of two and halved
    while `block * 128 > rows`.
  * the LAST permutation is the ESTIMATION permutation; the others are LEARN
    permutations (all of them when there is more than one, else the one).
  * per learn permutation, `CreateFolds` (`:189-223`, `dynamic_boosting_folds.
    create_folds`): folds whose estimate slice is a prefix `[0, L)` of the
    permutation and whose quality slice is `[L, R)`, growing by
    `fold_len_multiplier` (default 2, `boosting_options.cpp:11`) from
    `MinEstimationSize` (`min_fold_size` 100, `:24`). One cursor per fold over
    `[0, R)` in permutation order, and one estimation cursor over every row,
    all written with the starting point.

`Fit` (`:233-469`), per iteration:

  1. the learn permutation the STRUCTURE is searched on:
     `Random.NextUniformL() % (learnPermutationCount - 1)` when there is more
     than one (`:282-289`) -- the modulus is `count - 1`, so at the default four
     permutations the structure comes from permutation 0 or 1, and permutation 2
     is estimated but never searched on, as theirs.
  2. per fold, the derivatives at the fold cursor on `[0, R)`
     (`TTargetAtPointTrait::Create`, `:307-321`), learn slice and quality slice
     concatenated fold after fold (`ComputeWeakTarget`, `oblivious_tree_
     structure_searcher.cpp:381-445`): plane 0 the weight (`weight * der2`
     under NewtonCosine), plane 1 `weight * der`.
  3. `ScoreStdDev = ModelLengthMultiplier * sqrt(sum2 / count) *
     random_strength` over the QUALITY slices only (`:430-442`), with
     `ModelLengthMultiplier = CalcScoreModelLengthMult(rows, iteration * lr)`
     (`dynamic_boosting.h:299-301`).
  4. the bootstrap (`:197-212`): one draw per concatenated position, then the
     LEARN slices' draws reset to 1 (`ObservationsToBootstrap` TestOnly, their
     default, `oblivious_tree_options.cpp:31`), both planes multiplied.
  5. the fold-based oblivious structure search (`fit_oblivious_tree_structure`
     with `folds` and the learn permutation, the dynamic Cosine / NewtonCosine
     scorer).
  6. leaves estimated per (learn permutation, fold) on the estimate slice at
     that fold's cursor, and for the estimation permutation on every row at the
     estimation cursor (`:369-411`), with the loss's own leaf estimator and the
     ORIGINAL weights (the bootstrap reaches the search only); each model
     rescaled by the learning rate and added to its cursor over `[0, R)`
     (`:413-446`); the estimation permutation's model is the one exported
     (`:448`).
  7. the learn loss at the estimation cursor (`metricCalcer.SetPoint(cursor.
     Estimation)`, `:452-455`).
  8. with an eval set, the exported model onto the test cursor (`:423-430`),
     the held-out loss and the overfitting detector, through the Plain fit's
     own `_apply_last_tree_to_test`, `_test_loss` and detector.

## What is refused, by name, and why (the caller, `gbdt/train.mojo`)

  * Depthwise / Lossguide: "Ordered boosting is not supported for nonsymmetric
    trees" (`catboost_options.cpp:757-759`).
  * MultiClass / MultiClassOneVsAll: their GPU forces Plain for these losses
    and refuses an explicit Ordered (`catboost_options.cpp:949-967`).
  * L2 / NewtonL2 scores: "can't be used with ordered boosting"
    (`catboost_options.cpp:972-978`; `FindOptimalSplitDynamic` has no arm).
  * the Exact leaf estimator: "Exact leaf estimation method don't work with
    ordered boosting on GPU" (`catboost_options.cpp:346-350`). Unset, MAE,
    Quantile and MAPE take their Gradient default under Ordered, as theirs
    (`useExact` needs Plain on GPU, `:290-293`).
  * the pointwise doc-parallel searcher flag: it names the Plain fit's
    searcher.
  * the ranking losses are not this function's: their folds follow the query
    groups, per permutation (`gbdt/methods/ordered_grouped.mojo`, lane w1089d:
    QueryRMSE, PairLogit, QuerySoftMax and YetiRank).

An eval set, the overfitting detector and use_best_model are theirs: step 8
below, their test cursor.

## THE DIMENSIONS (lane w1089d): MultiRMSE, `fit_ordered`'s `dims` instantiation

A target of D dimensions is fitted by the same eight steps with every fold of
the plan laid once a dimension: laid fold `v` is fold `v % F` of dimension
`v // F` (F the plan's folds), with its own cursor (started at its dimension's
starting point), its derivatives against its dimension's target (the one
dimension's loss, RMSE: plane 0 the weight, plane 1 `weight * (y_d - cursor)`)
and its own leaf task a learn permutation. The structure search is step 5's,
unchanged, over the D * F laid folds: its dynamic Cosine score adds a
numerator and a squared denominator term a (leaf, fold pair), so over the laid
folds it is the sum over the dimensions of each dimension's terms, the score
of a tree whose leaf holds one value a dimension. The score noise's sum and
count (step 3), the bootstrap's draws (step 4) and the histogram scale run over
the laid positions, a dimension after another. The estimation permutation has
one cursor and one leaf task a dimension, each the one-dimensional task; a
tree's leaf values are stored bin-major (`[leaf * D + d]`). The learn loss and
the held-out loss are the sums over the dimensions, in dimension order, of the
one dimension's loss (minus the summed weighted squared error), over the rows
(the held-out weight): the quantity whose root is the MultiRMSE metric.
CatBoost's own Ordered MultiRMSE is its CPU trainer's (its GPU trainer is not
in the probe machine); the leaf values of a tree whose split is forced are the
same on both (`~/mojolearn-evidence/w1089/probe_runs2/Q17`: -1/7, 2/7 at the
first tree of its twelve rows).

## The identity contract

Every reduction a decision reads is a fixed-order device fold
(`deterministic_sum_lanes_kernel`), every stored float product is flushed BY
BITS (`ftz`), the fixed-point histogram scale comes from those folds, and the
host random streams are `TRandom`, so the bits do not depend on the vendor.
`gbdt/host/gbdt_oracle_ordered.mojo::gbdt_ordered_host_fit` restates this file
on the host for the CPU column.

## Deviations from theirs (the model is theirs; the random streams are not)

  * the load shuffle is `permutation.shuffle` seeded from `random_seed` rather
    than their `TRestorableFastRng64`, and the learn-permutation and per-tree
    noise draws come from their own `TRandom` stream rather than the fit's
    shared `TGpuAwareRandom`: the same distributions, not the same draws;
  * the score noise multiplier uses the portable log/exp (the same formula);
  * a quality row of weight 0 contributes nothing to `sum2` (theirs divides by
    it, `DivideVector`, and poisons the standard deviation with a NaN);
  * fold boundaries are the ONE-device ones on every device count: their
    `CreateFolds` widens the first fold on several GPUs (`:194-198`), and a
    multi-GPU fit here must equal the one-GPU fit bit for bit.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu import block_idx, block_dim, thread_idx
from std.math import isfinite, sqrt
from std.memory import bitcast, unsafe_memcpy, stack_allocation
from gbdt.methods.leaves_estimation.device_walker import (
    PlainWalk,
    enqueue_scale_in_place,
)
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU

from core.device_zero import enqueue_fill
from core.device_plan import DevicePlan, plan_for_single
from core.identity_trace import IdentityTrace
from core.pinned_reduce import halving_block_sum
from checks.fixed_point import choose_scale
from core.soft_f64 import (
    sf64_add,
    sf64_div,
    sf64_from_f32,
    sf64_from_int,
    sf64_mul,
    sf64_sqrt,
    sf64_to_f32,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul64,
)
from gbdt.methods.cursor_rescale import rescaled_leaf
# lane fast-2-trees (2026-12-02): `fast` NVIDIA/AMD default (fast-only gate; False in identical)
from gbdt.fast_pass_switches import FAST_ORD_STD_SCALE_DEVICE
from gbdt.methods.random_score_bodies import std_dev_of_sums
from gbdt.data.ordered_plan import (
    ORDERED_BOOTSTRAP_SALT,
    ORDERED_MIN_FOLD_SIZE,
    ORDERED_STREAM_SALT,
    ordered_model_length_mult,
    ordered_permutation_block_size,
    ordered_permutations,
)
from gbdt.data.permutation import TRandom
from gbdt.gpu_util.arena import BufferArena
from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout
from gbdt.gpu_data.feature_sampling import sample_tree_folds
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import tree_left_out
from gbdt.gpu_util.kernel.bootstrap import (
    bootstrap_grid_blocks,
    create_bootstrap_seeds,
    launch_bootstrap,
)
from gbdt.methods.doc_parallel_boosting import (
    PendingEstimation,
    TEstimationWorkspace,
    _estimate_complete,
    _estimate_prepare,
    estimate_advance,
    estimate_can_batch,
    estimate_workspace,
    TestArm,
    _apply_last_tree_to_test,
    _estimate_and_apply,
    _test_loss,
)
from gbdt.overfitting_detector.overfitting_detector import (
    make_overfitting_detector,
)
from gbdt.methods.dynamic_boosting import (
    _ordered_apply_kernel,
    _ordered_gather_kernel,
)
from gbdt.options.catboost_options import LEAF_ESTIMATION_GRADIENT
from gbdt.methods.dynamic_boosting_folds import (
    EBoostingType,
    IQueriesGrouping,
    TFold,
    create_folds,
)
from gbdt.methods.greedy_subsets_searcher.depthwise_stage_times import StageTimes
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import (
    enqueue_snap_plane,
    enqueue_snap_plane_dev,
)
from gbdt.methods.leaves_estimation.doc_parallel_leaves_estimator import (
    compute_bins_for_model,
)
from gbdt.methods.ordered_fast_switches import ORD_ALL, ord_all_on
from gbdt.trees_identical_switches import (
    ORD_STD_GRIDFOLD,
    ORD_SKIP_UNSEARCHED_PERM,
    IDN_ORD_CAT_PLANES,
)
from gbdt.methods.oblivious_tree_fold_tasks import (
    fold_tasks_from_folds,
    plan_fold_layout,
)
from gbdt.methods.oblivious_tree_doc_parallel_structure_searcher import (
    PointwiseTreeWorkspace,
    fit_oblivious_tree_structure_levels,
    fit_oblivious_tree_structure_levels_drawn,
    fit_oblivious_tree_structure_levels_monotone,
    fit_oblivious_tree_structure_levels_sized,
)
from gbdt.methods.tree_ctr_search import TreeCtrFit
# (lane w1089g) model_size_reg (the `size_reg` instantiation builds these)
from gbdt.methods.model_size_reg import TModelSizeReg, no_model_size_reg
from gbdt.methods.size_reg_search import TSizedSearch
# (lane w1089g) monotone constraints on symmetric trees (the `monotone`
# instantiation builds and reads these)
from gbdt.methods.isotonic_fold_search import TIsoFoldSearch
from gbdt.methods.greedy_subsets_searcher.isotonic_body import iso_model_shrink
from gbdt.methods.greedy_subsets_searcher.isotonic_device import TIsotonicWorkspace
from gbdt.methods.greedy_subsets_searcher.kernel.isotonic_scores import (
    ISO_SHRINK_BLOCK,
    iso_shrink_kernel,
)
from gbdt.methods.leaves_estimation.isotonic_walk import IsotonicLeafOrder
from gbdt.models.oblivious_model import (
    TAdditiveModel,
    TBinarySplit,
    TObliviousTreeModel,
    TObliviousTreeStructure,
)
from gbdt.methods.kernel.pointwise_scores import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_NEWTON_COSINE,
)
from gbdt.targets.kernel.pointwise_targets import (
    MSE_BLOCK_SIZE,
    OBJECTIVE_CROSSENTROPY,
    OBJECTIVE_EXPECTILE,
    OBJECTIVE_HUBER,
    OBJECTIVE_LOGLINQUANTILE,
    OBJECTIVE_LOGLOSS,
    OBJECTIVE_LQ,
    OBJECTIVE_MAE,
    OBJECTIVE_MAPE,
    OBJECTIVE_POISSON,
    OBJECTIVE_QUANTILE,
    OBJECTIVE_RMSE,
    OBJECTIVE_TWEEDIE,
    REDUCE_LANES_BLOCK,
    deterministic_sum_lanes_kernel,
    launch_approximate,
    pinned_block_sum,
)
from gbdt.targets.pointwise_bodies import (
    cross_entropy_row,
    routed_exp,
    weighted_der,
    weighted_der2,
)

comptime ORDERED_BLOCK = 256

#: lane apple-slow-paths (2026-10-17; every vendor, every mode; default ON):
#: the per-tree scratch of the Ordered loop off the FAST wide path (the two
#: search planes, the tree's bins, the score-noise partials and terms, the
#: bootstrap draws, the scale's |planes| and magnitudes) is allocated ONCE
#: per fit and rewritten every tree, as `ord_wide`'s `fast_planes` /
#: `fast_bins` already are: every cell a tree reads it writes first (the
#: scatter covers [0, total), the bins every row, the fill and the reduce
#: kernels their whole outputs), and the queue orders the last tree's reads
#: before the next tree's writes (each tree ends on the learn-loss drain).
#: No bit moves. On Metal each allocation is a fixed host cost per tree and
#: a live buffer bound to the launches while it lives.
# TOMBSTONE: MOJOLEARN_GBDT_ORD_TREE_BUFS_OFF (DELETE-OLD-PATH, EXP:2148 the default is the recorded bit-neutral kept path, rule e) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 47147e100f.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_ORD_TREE_BUFS_OFF.patch; record in docs/TOMBSTONES.md.

#: Lane ml-gbdt T4 (roadmap T4; IDENTICAL, every vendor; default ON): the
#: batched Ordered estimation tasks (`_ordered_estimate_prepare`) take
#: `_estimate_prepare(one_step_device=True)`: a one-step diagonal Newton
#: task (`leaf_iterations == 1`, Newton, a single-dimensional pointwise
#: loss) solves its leaves on the device with lane fam2-gbdt F5's
#: `newton_one_step_kernel` (the host walker's statements in soft-float64,
#: so the host walker's bits; the host column is untouched), the weighted
#: `Regularize` decision formed on the device from the deferred weight fold.
#: The tree then skips the lock-step walk drain (no task walks), every
#: task's leaf upload (the apply reads the device leaves), and the fold
#: tasks' leaf readbacks; the estimation task's leaves come home on the
#: learn-loss drain. Bits: none move. The partition settle drain stays (the
#: oracle factory reads the host leaf sizes).
# TOMBSTONE: MOJOLEARN_IDN_ORD_ONE_STEP_DEVICE_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 632cd99677.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ORD_ONE_STEP_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (DELETE-OLD-PATH, EXP:2438 master old-path switch already deleted, rule e; non-owner fold) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 931e7ca76a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-44-trees.patch; record in docs/TOMBSTONES.md.
comptime IDN_ORD_ONE_STEP_DEVICE = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

#: Lane ml-gbdt T5 (roadmap T5; IDENTICAL, every vendor; default ON): the
#: tree's score-noise std dev and fixed-point scale are formed ON THE DEVICE
#: (`_ord_std_scale_kernel`, one thread of control plane) from the noise sum
#: and the two magnitudes, which never come to the host: the std through
#: the correctly rounded `sf64_sqrt` (core/soft_f64.mojo), the scale by
#: `choose_scale_kernel`'s exact integer search; the host does not read the
#: two floats back (see below) and does no arithmetic on the
#: data. The statements are the host's, `Float32(mult * sqrt(s2 / (count +
#: 1e-100)) * random_strength)` in binary64 with one rounding each (sqrt,
#: like every IEEE sqrt, correctly rounded), and `choose_scale(max(m0, m1),
#: total)`, so bits do not move and the host column (`gbdt_oracle_ordered`)
#: is untouched. Lane cpu3-gbdt-a removed the drain: the two floats stay
#: in `d_ss` and the snap (`enqueue_snap_plane_dev`), the histogram kernels
#: (`compute_hist2_dev`) and the score kernels (`find_optimal_split_dev`)
#: read them as device words; only a traced run reads them back.
# TOMBSTONE: MOJOLEARN_IDN_ORD_STD_SCALE_DEVICE_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at fce840609d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ORD_STD_SCALE_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_ORD_STD_SCALE_DEVICE = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or FAST_ORD_STD_SCALE_DEVICE  # fast NVIDIA/AMD default (fast_pass_switches.mojo); False in identical


def _ord_std_scale_kernel(
    s2: MutPointer[Float32, MutAnyOrigin],
    s2_at: Int32,
    has_std: Int32,
    mags: MutPointer[Float32, MutAnyOrigin],
    mag_at: Int32,
    count: Int32,
    tiny_bits: UInt64,
    mult_bits: UInt64,
    random_strength: Float32,
    row_count: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """Kernel entry; the statements are `_ord_std_scale_body` (shared with
    the T24 combined kernel: a kernel entry must not be called from another
    kernel, the offload compile drops its id)."""
    _ord_std_scale_body(s2, s2_at, has_std, mags, mag_at, count, tiny_bits,
        mult_bits, random_strength, row_count, dst)


@always_inline
def _ord_std_scale_body(
    s2: MutPointer[Float32, MutAnyOrigin],
    s2_at: Int32,
    has_std: Int32,
    mags: MutPointer[Float32, MutAnyOrigin],
    mag_at: Int32,
    count: Int32,
    tiny_bits: UInt64,
    mult_bits: UInt64,
    random_strength: Float32,
    row_count: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """IDN_ORD_STD_SCALE_DEVICE: `dst[0]` = the score std dev, `dst[1]` =
    the fixed-point scale. One thread; control plane, not compute.

    std (`has_std`), the host's binary64 statements in soft-float64 (no
    device double, so Metal compiles it):
        Float32(mult * sqrt(double(s2[s2_at]) / (double(count) + 1e-100))
                * double(random_strength))
    `tiny_bits` and `mult_bits` are the host doubles' bits (`1e-100`, and
    `ordered_model_length_mult`, a function of the fit's parameters only).

    scale: `choose_scale_kernel` (`histogram_utils.mojo`), statement for
    statement, over `mags[mag_at]`, `mags[mag_at + 1]` (the weight and the
    gradient magnitudes); that kernel is the host `choose_scale` bit for bit
    (DEVIATION 95)."""
    if Int(thread_idx.x) != 0 or Int(block_idx.x) != 0:
        return
    var std = Float32(0.0)
    if has_std != Int32(0):
        var q = sf64_div(
            sf64_from_f32(s2.unsafe_load(Int(s2_at))),
            sf64_add(sf64_from_int(Int(count)), tiny_bits),
        )
        var v = sf64_mul(
            sf64_mul(mult_bits, sf64_sqrt(q)), sf64_from_f32(random_strength)
        )
        std = sf64_to_f32(v)
    dst.unsafe_store(0, std)
    var w = mags.unsafe_load(Int(mag_at))
    var g = mags.unsafe_load(Int(mag_at) + 1)
    var m = w
    if g > m:
        m = g
    if m == Float32(0.0):
        dst.unsafe_store(1, Float32(1.0))
        return
    var limit = Int64((1 << 30) - 1) - Int64(Int(row_count))
    var floor_limit = Int64((1 << 28) - 1)
    if limit < floor_limit:
        limit = floor_limit
    var mbits = UInt32(m.to_bits())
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
    dst.unsafe_store(1, scale)


@fieldwise_init
struct OrderedFitOutput(Movable):
    """The learn curve, the held-out curve (empty without an eval set), the
    error tracker's best iteration and whether the detector stopped the
    fit -- what `fit_with_test`'s `FitResult` reports for a Plain fit."""

    var learn_losses: List[Float64]
    var test_losses: List[Float64]
    var best_iteration: Int
    var stopped_early: Bool
    #: the boosting loop's executed rounds and its time (the estimator's
    #: `fit_loop_`, core/fit_loop_clock.mojo; lane ab-loop-mode)
    var fit_loop: FitLoop


@fieldwise_init
struct OrderedBoostingOptions(Copyable, Movable):
    """Everything the Ordered loop reads that is not an array, resolved by
    `train` the way their options resolve it."""

    var objective: Int
    #: the target kernel's alpha (`TLossDescription.kernel_alpha`)
    var kernel_alpha: Float32
    #: the leaf estimator's alpha (`get_alpha`)
    var estimator_alpha: Float32
    var logloss_border: Float32
    var leaf_method: Int
    var leaf_iterations: Int
    var score_function: Int
    var learning_rate: Float32
    var l2_leaf_reg: Float32
    var random_strength: Float32
    var random_seed: UInt64
    #: `BOOTSTRAP_KERNEL_*`, -1 for none
    var bootstrap_kind: Int
    var bootstrap_param: Float32
    var permutation_count: Int
    var fold_len_multiplier: Float64
    #: the RESOLVED permutation block size (`ordered_permutation_block_size`)
    var permutation_block: Int
    var min_fold_size: Int
    #: the starting point (`boost_from_average`), 0 without it
    var start_value: Float32


def ordered_folds(n_rows: Int, fold_len_multiplier: Float64, min_fold_size: Int) raises -> List[TFold]:
    """`CreateFolds` at ONE device (see the module docstring)."""
    return create_folds(
        n_rows, fold_len_multiplier, IQueriesGrouping.without_queries(n_rows),
        EBoostingType.Ordered, min_fold_size, 1,
    )


# ===========================================================================
# KERNELS
# ===========================================================================


def _ord_gather_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    perm: MutPointer[UInt32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
):
    """`dst[i] = src[perm[i]]`: a row value into permutation order."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(size_in):
        dst.unsafe_store(i, src.unsafe_load(Int(perm.unsafe_load(i))))


def _ord_scatter_planes_kernel(
    stats: MutPointer[Float32, MutAnyOrigin],
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
    offset_in: Int32,
):
    """A fold's two search planes (`stats[i]`, `stats[size + i]`) into its
    slot of the concatenated weight and weighted-target planes."""
    var size = Int(size_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < size:
        var off = Int(offset_in)
        sw.unsafe_store(off + i, stats.unsafe_load(i))
        sg.unsafe_store(off + i, stats.unsafe_load(size + i))


def _ord_copy_into_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
    offset_in: Int32,
):
    """C IDN_ORD_CAT_PLANES: `dst[offset + i] = src[i]` for `i < size`, a
    fold's prefix of a permutation-order plane into its slot of the
    concatenated fold layout (once per fit)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(size_in):
        dst.unsafe_store(Int(offset_in) + i, src.unsafe_load(i))


def _ord_std_terms_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    quality: MutPointer[UInt32, MutAnyOrigin],
    terms: MutPointer[Float32, MutAnyOrigin],
    total_in: Int32,
):
    """Their `DivideVector(testTarget, testWeights)` then `DotProduct(t, t,
    &testWeights)` (`oblivious_tree_structure_searcher.cpp:430-438`), one term
    per QUALITY position: `((g / w)^2) * w`, 0 elsewhere and at w <= 0 (the
    DEVIATION in the module docstring)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total_in):
        var term = Float32(0.0)
        if quality.unsafe_load(i) != UInt32(0):
            var w = sw.unsafe_load(i)
            if w > Float32(0.0):
                var q = ftz(sg.unsafe_load(i) / w)
                term = ftz(ftz(q * q) * w)
        terms.unsafe_store(i, term)


def _ord_std_and_mags_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    quality: MutPointer[UInt32, MutAnyOrigin],
    total_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """ONE block of `REDUCE_LANES_BLOCK`: `dst[0]` the score-noise sum of
    `_ord_std_terms_kernel`'s terms, `dst[1]`/`dst[2]` the sums of `|sw|` and
    `|sg|` (`_ord_abs_planes_kernel`), each folded EXACTLY as
    `deterministic_sum_lanes_kernel` folds it -- thread `t` adds positions
    `t, t + 256, ...` in ascending order, then the same shared tree -- so the
    three sums are the bits of the two separate passes, from one read of the
    planes and without their two scratch arrays (lane/ordered-speed). Only
    valid when the planes are not bootstrapped between the two (the noise is
    taken BEFORE the bootstrap and the scale AFTER it)."""
    var tid = Int(thread_idx.x)
    var total = Int(total_in)
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var i = tid
    # four strides' loads issued together, then added IN ORDER: the same
    # sequence of adds as the one-stride loop, more loads in flight (the
    # block is one threadgroup, so its latency is the whole kernel's)
    comptime STEP = 4 * REDUCE_LANES_BLOCK
    while i + 3 * REDUCE_LANES_BLOCK < total:
        var w = SIMD[DType.float32, 4]()
        var g = SIMD[DType.float32, 4]()
        var qm = SIMD[DType.uint32, 4]()
        comptime for k in range(4):
            w[k] = sw.unsafe_load(i + k * REDUCE_LANES_BLOCK)
            g[k] = sg.unsafe_load(i + k * REDUCE_LANES_BLOCK)
            qm[k] = quality.unsafe_load(i + k * REDUCE_LANES_BLOCK)
        comptime for k in range(4):
            var term = Float32(0.0)
            if qm[k] != UInt32(0):
                if w[k] > Float32(0.0):
                    var q = ftz(g[k] / w[k])
                    term = ftz(ftz(q * q) * w[k])
            a0 += term
            a1 += abs(w[k])
            a2 += abs(g[k])
        i += STEP
    while i < total:
        var w = sw.unsafe_load(i)
        var g = sg.unsafe_load(i)
        var term = Float32(0.0)
        if quality.unsafe_load(i) != UInt32(0):
            if w > Float32(0.0):
                var q = ftz(g / w)
                term = ftz(ftz(q * q) * w)
        a0 += term
        a1 += abs(w)
        a2 += abs(g)
        i += REDUCE_LANES_BLOCK
    var red = stack_allocation[
        3 * REDUCE_LANES_BLOCK,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    red[unsafe_offset=tid] = a0
    red[unsafe_offset=REDUCE_LANES_BLOCK + tid] = a1
    red[unsafe_offset=2 * REDUCE_LANES_BLOCK + tid] = a2
    barrier()
    var step = REDUCE_LANES_BLOCK // 2
    while step > 0:
        if tid < step:
            comptime for lane in range(3):
                red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid] = (
                    red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid]
                    + red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid + step]
                )
        barrier()
        step //= 2
    if tid == 0:
        comptime for lane in range(3):
            dst.unsafe_store(lane, red[unsafe_offset=lane * REDUCE_LANES_BLOCK])


def _ord_std_lanes_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    quality: MutPointer[UInt32, MutAnyOrigin],
    total_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`_ord_std_and_mags_kernel`'s lane chains, spread over blocks
    (lane/neural-pass122): lane t = block * block_dim + thread runs the same
    loop over positions t, t + 256, ... and stores its three sums at
    dst[t], dst[256 + t], dst[512 + t]; `_ord_std_combine_kernel` folds
    them with the same shared tree. The one block streamed every plane
    through one SM (L40S taxi 4.1M: 13 ms a tree, the largest kernel)."""
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var total = Int(total_in)
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var i = tid
    # ORD_STD_LANE_STRIDES strides' loads in flight, the NEXT batch issued
    # before this one is folded (software pipelining; the adds keep the
    # one-stride loop's order). One warp per SM: its chain waited on DRAM
    # every few positions (peer's nsys on #122: 13 ms a tree unchanged).
    comptime SU = ORD_STD_LANE_STRIDES
    comptime STEP = SU * REDUCE_LANES_BLOCK
    var w = SIMD[DType.float32, SU]()
    var g = SIMD[DType.float32, SU]()
    var qm = SIMD[DType.uint32, SU]()
    var have = i + (SU - 1) * REDUCE_LANES_BLOCK < total
    if have:
        comptime for k in range(SU):
            w[k] = sw.unsafe_load(i + k * REDUCE_LANES_BLOCK)
            g[k] = sg.unsafe_load(i + k * REDUCE_LANES_BLOCK)
            qm[k] = quality.unsafe_load(i + k * REDUCE_LANES_BLOCK)
    while have:
        var nxt = i + STEP
        var have_next = nxt + (SU - 1) * REDUCE_LANES_BLOCK < total
        var nw = SIMD[DType.float32, SU]()
        var ng = SIMD[DType.float32, SU]()
        var nq = SIMD[DType.uint32, SU]()
        if have_next:
            comptime for k in range(SU):
                nw[k] = sw.unsafe_load(nxt + k * REDUCE_LANES_BLOCK)
                ng[k] = sg.unsafe_load(nxt + k * REDUCE_LANES_BLOCK)
                nq[k] = quality.unsafe_load(nxt + k * REDUCE_LANES_BLOCK)
        comptime for k in range(SU):
            var term = Float32(0.0)
            if qm[k] != UInt32(0):
                if w[k] > Float32(0.0):
                    var q = ftz(g[k] / w[k])
                    term = ftz(ftz(q * q) * w[k])
            a0 += term
            a1 += abs(w[k])
            a2 += abs(g[k])
        w = nw
        g = ng
        qm = nq
        i = nxt
        have = have_next
    while i < total:
        var w = sw.unsafe_load(i)
        var g = sg.unsafe_load(i)
        var term = Float32(0.0)
        if quality.unsafe_load(i) != UInt32(0):
            if w > Float32(0.0):
                var q = ftz(g / w)
                term = ftz(ftz(q * q) * w)
        a0 += term
        a1 += abs(w)
        a2 += abs(g)
        i += REDUCE_LANES_BLOCK
    dst.unsafe_store(tid, a0)
    dst.unsafe_store(REDUCE_LANES_BLOCK + tid, a1)
    dst.unsafe_store(2 * REDUCE_LANES_BLOCK + tid, a2)


#: Lane S3 `ORD_STD_GRIDFOLD`: threads per block of `_ord_std_gridfold_kernel`
#: (a power of two, at least AMD's 64-wide wavefront so no block is a
#: partial wave on any vendor). Fixed, never read from the device.
comptime ORD_STD_GRID_TPB = 64
#: Blocks of `_ord_std_gridfold_kernel`: one per partial that
#: `_ord_std_combine_kernel` already folds, so the combine is unchanged.
comptime ORD_STD_GRID_BLOCKS = REDUCE_LANES_BLOCK
#: Lanes of the grid fold (16,384): a constant, so the fold order is a pure
#: function of `total` on every vendor and in the host column.
comptime ORD_STD_GRID_LANES = ORD_STD_GRID_BLOCKS * ORD_STD_GRID_TPB


def _ord_std_gridfold_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    quality: MutPointer[UInt32, MutAnyOrigin],
    total_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """Lane S3 `MOJOLEARN_TREES_ORD_STD_GRIDFOLD` (IDENTICAL default since lane/grid-flips-1 2026-10-08; `_OFF` restores the lane chains).

    NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.

    COST REASONING. `_ord_std_lanes_kernel` runs 256 lane chains (8 blocks
    of one warp) over ~3 planes x total positions: 256 threads cannot keep
    enough loads in flight to reach DRAM bandwidth on any GPU with more than
    a handful of SMs, so the pass is latency-bound (about 13 ms a tree at
    4.1M rows on an L40S against about 0.15 ms of DRAM time). This kernel
    spreads the same statements over ORD_STD_GRID_LANES = 16,384 lanes (256
    blocks x 64 threads): 64x the loads in flight, each lane's chain 64x
    shorter (which also shortens each f32 running sum, so accuracy does not
    go down). The lane count is a constant, not a function of the device or
    of the data shape.

    THE FOLD ORDER (bits change; the same on NVIDIA, AMD and Apple, and in
    `gbdt_oracle_ordered`'s `_ord_gridfold_sum_lanes` under the same define):
      1. lane l = b * 64 + t adds, from 0.0 and in ascending order, the
         per-position values at l, l + 16384, l + 2 * 16384, ...
         (the lanes kernel's statements: the noise term, |sw|, |sg|);
      2. block b folds its 64 lanes with the halving tree
         `red[t] += red[t + s]`, s = 32 .. 1 (`halving_block_sum`, the
         repo's vendor-independent fixed tree, core/pinned_reduce.mojo);
         thread 0 stores the three partials at dst[b], dst[256 + b],
         dst[512 + b], the layout `_ord_std_lanes_kernel` writes;
      3. `_ord_std_combine_kernel` (or T24's combine+scale) folds the 256
         partials with its unchanged 256-wide halving tree.
    No atomics, no warp-width-dependent primitive, no multiply in the folds."""
    var b = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var total = Int(total_in)
    comptime L = ORD_STD_GRID_LANES
    comptime SU = ORD_STD_LANE_STRIDES
    comptime STEP = SU * L
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var i = b * ORD_STD_GRID_TPB + t
    # SU strides' loads in flight before they are added, in ascending
    # order: the same chain as the one-stride loop below
    while i + (SU - 1) * L < total:
        var w = SIMD[DType.float32, SU]()
        var g = SIMD[DType.float32, SU]()
        var qm = SIMD[DType.uint32, SU]()
        comptime for k in range(SU):
            w[k] = sw.unsafe_load(i + k * L)
            g[k] = sg.unsafe_load(i + k * L)
            qm[k] = quality.unsafe_load(i + k * L)
        comptime for k in range(SU):
            var term = Float32(0.0)
            if qm[k] != UInt32(0):
                if w[k] > Float32(0.0):
                    var q = ftz(g[k] / w[k])
                    term = ftz(ftz(q * q) * w[k])
            a0 += term
            a1 += abs(w[k])
            a2 += abs(g[k])
        i += STEP
    while i < total:
        var w = sw.unsafe_load(i)
        var g = sg.unsafe_load(i)
        var term = Float32(0.0)
        if quality.unsafe_load(i) != UInt32(0):
            if w > Float32(0.0):
                var q = ftz(g / w)
                term = ftz(ftz(q * q) * w)
        a0 += term
        a1 += abs(w)
        a2 += abs(g)
        i += L
    # every thread calls the fold (its contract); only thread 0's is used
    var s0 = halving_block_sum[ORD_STD_GRID_TPB](a0)
    var s1 = halving_block_sum[ORD_STD_GRID_TPB](a1)
    var s2 = halving_block_sum[ORD_STD_GRID_TPB](a2)
    if t == 0:
        dst.unsafe_store(b, s0)
        dst.unsafe_store(REDUCE_LANES_BLOCK + b, s1)
        dst.unsafe_store(2 * REDUCE_LANES_BLOCK + b, s2)


def _ord_std_combine_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """Kernel entry; the statements are `_ord_std_combine_body`."""
    _ord_std_combine_body(part, dst)


@always_inline
def _ord_std_combine_body(
    part: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """ONE block of `REDUCE_LANES_BLOCK`: `_ord_std_and_mags_kernel`'s
    shared tree over the lanes' sums from `_ord_std_lanes_kernel`."""
    var tid = Int(thread_idx.x)
    var red = stack_allocation[
        3 * REDUCE_LANES_BLOCK,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    comptime for lane in range(3):
        red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid] = part.unsafe_load(lane * REDUCE_LANES_BLOCK + tid)
    barrier()
    var step = REDUCE_LANES_BLOCK // 2
    while step > 0:
        if tid < step:
            comptime for lane in range(3):
                red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid] = (
                    red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid]
                    + red[unsafe_offset=lane * REDUCE_LANES_BLOCK + tid + step]
                )
        barrier()
        step //= 2
    if tid == 0:
        comptime for lane in range(3):
            dst.unsafe_store(lane, red[unsafe_offset=lane * REDUCE_LANES_BLOCK])


# (Sweep 2026-11-15: _ord_std_combine_scale_kernel, launched only under the folded T24, removed.)


def _ord_std_wide_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    quality: MutPointer[UInt32, MutAnyOrigin],
    total_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`ORD_ALL` wide score-noise reduce (Apple FAST, wide data): `_ord_std_lanes_kernel`'s three
    sums over a WIDE grid, `REDUCE_LANES_BLOCK` blocks of `ORDERED_BLOCK`
    threads (65,536 lanes instead of 256): thread `t` of block `b` folds
    positions `b * ORDERED_BLOCK + t`, stepping by the grid, four strides'
    loads issued before they are added; the block's lanes meet in
    `pinned_block_sum` (the library block sum under FAST) and thread 0
    stores the block's three sums at `dst[b]`, `dst[REDUCE_LANES_BLOCK +
    b]`, `dst[2 * REDUCE_LANES_BLOCK + b]`, where `_ord_std_combine_kernel`
    folds the blocks as it folded the lanes. The per-position statements
    are the lanes kernel's; the fold order is not (FAST bits)."""
    var b = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var total = Int(total_in)
    comptime STEP = REDUCE_LANES_BLOCK * ORDERED_BLOCK
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var i = b * ORDERED_BLOCK + t
    while i + 3 * STEP < total:
        var w = SIMD[DType.float32, 4]()
        var g = SIMD[DType.float32, 4]()
        var qm = SIMD[DType.uint32, 4]()
        comptime for k in range(4):
            w[k] = sw.unsafe_load(i + k * STEP)
            g[k] = sg.unsafe_load(i + k * STEP)
            qm[k] = quality.unsafe_load(i + k * STEP)
        comptime for k in range(4):
            var term = Float32(0.0)
            if qm[k] != UInt32(0):
                if w[k] > Float32(0.0):
                    var q = ftz(g[k] / w[k])
                    term = ftz(ftz(q * q) * w[k])
            a0 += term
            a1 += abs(w[k])
            a2 += abs(g[k])
        i += 4 * STEP
    while i < total:
        var w = sw.unsafe_load(i)
        var g = sg.unsafe_load(i)
        var term = Float32(0.0)
        if quality.unsafe_load(i) != UInt32(0):
            if w > Float32(0.0):
                var q = ftz(g / w)
                term = ftz(ftz(q * q) * w)
        a0 += term
        a1 += abs(w)
        a2 += abs(g)
        i += STEP
    var s0 = pinned_block_sum[block_size=ORDERED_BLOCK](a0)
    var s1 = pinned_block_sum[block_size=ORDERED_BLOCK](a1)
    var s2 = pinned_block_sum[block_size=ORDERED_BLOCK](a2)
    if t == 0:
        dst.unsafe_store(b, s0)
        dst.unsafe_store(REDUCE_LANES_BLOCK + b, s1)
        dst.unsafe_store(2 * REDUCE_LANES_BLOCK + b, s2)


#: Lanes per block of `_ord_std_lanes_kernel` (one warp: its loads of
#: positions t .. t + 31 are one contiguous 128-byte line per plane).
comptime ORD_STD_LANES = 32
#: Strides a lane of `_ord_std_lanes_kernel` keeps in flight.
comptime ORD_STD_LANE_STRIDES = 16


def _ord_bootstrap_apply_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    draws: MutPointer[Float32, MutAnyOrigin],
    quality: MutPointer[UInt32, MutAnyOrigin],
    total_in: Int32,
):
    """`FillBuffer(learnWeights, 1.0f)` then the two `MultiplyVector`s
    (`oblivious_tree_structure_searcher.cpp:199-211`): a quality position
    takes its draw, a learn position keeps its planes."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total_in):
        if quality.unsafe_load(i) != UInt32(0):
            var b = draws.unsafe_load(i)
            sw.unsafe_store(i, ftz(sw.unsafe_load(i) * b))
            sg.unsafe_store(i, ftz(sg.unsafe_load(i) * b))


def _ord_abs_planes_kernel(
    sw: MutPointer[Float32, MutAnyOrigin],
    sg: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total_in: Int32,
):
    """`[|sw[i]|, |sg[i]|]` interleaved, the input of the fixed-order fold
    that gives `choose_scale` its sums of magnitudes."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total_in):
        dst.unsafe_store(2 * i, abs(sw.unsafe_load(i)))
        dst.unsafe_store(2 * i + 1, abs(sg.unsafe_load(i)))


def _ord_leaf_gather_kernel(
    bins: MutPointer[UInt32, MutAnyOrigin],
    perm: MutPointer[UInt32, MutAnyOrigin],
    dst: MutPointer[UInt32, MutAnyOrigin],
    size_in: Int32,
):
    """`dst[r] = bins[perm[r]]`: permutation position `r`'s leaf, the value
    `_partition_into` read on the host through `tree_bins[permutation[r]]`
    (scalar u32 loads and stores; no vector load)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(size_in):
        dst.unsafe_store(i, bins.unsafe_load(Int(perm.unsafe_load(i))))


def _ord_segment_rows_kernel(
    sorted_rows: MutPointer[UInt32, MutAnyOrigin],
    table: MutPointer[UInt32, MutAnyOrigin],
    n_leaves_in: Int32,
    row_index: MutPointer[UInt32, MutAnyOrigin],
    size_in: Int32,
):
    """One task's partition from its permutation's FULL stable partition
    (lane/ordered-speed). `table` holds, per leaf `b`, the task's offset
    `table[3b]`, its size `table[3b + 1]` and the leaf's segment start in
    `sorted_rows` `table[3b + 2]`. Output position `i` lies in the leaf `c`
    that is the LAST with `offset <= i` (an empty leaf before it shares its
    offset; every leaf after it starts past `i`), and takes the
    `(i - offset_c)`-th row of `c`'s segment: the rows of a leaf are in
    ascending permutation position there, so a task over the prefix
    `[0, E)` owns exactly the first `size_c` of them, in the order the
    stable counting sort of `[0, E)` wrote them. Scalar u32 loads only."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(size_in):
        var lo = 0
        var hi = Int(n_leaves_in) - 1
        while lo < hi:
            var mid = (lo + hi + 1) >> 1
            if Int(table.unsafe_load(3 * mid)) <= i:
                lo = mid
            else:
                hi = mid - 1
        var off = Int(table.unsafe_load(3 * lo))
        var seg = Int(table.unsafe_load(3 * lo + 2))
        row_index.unsafe_store(i, sorted_rows.unsafe_load(seg + i - off))


def _ord_stage_in_p_kernel(
    y_p: MutPointer[Float32, MutAnyOrigin],
    w_p: MutPointer[Float32, MutAnyOrigin],
    cursor: MutPointer[Float32, MutAnyOrigin],
    row_index: MutPointer[UInt32, MutAnyOrigin],
    out_y: MutPointer[Float32, MutAnyOrigin],
    out_w: MutPointer[Float32, MutAnyOrigin],
    out_c: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
):
    """`_ord_stage_in_kernel` from the permutation's targets and weights
    already in permutation order (`y_p[j] = y[perm[j]]`, gathered once per
    fit): the same values, one indirection fewer."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(size_in):
        var j = Int(row_index.unsafe_load(i))
        out_y.unsafe_store(i, y_p.unsafe_load(j))
        out_w.unsafe_store(i, w_p.unsafe_load(j))
        out_c.unsafe_store(i, cursor.unsafe_load(j))


def _grid(n: Int) -> Int:
    return (n + ORDERED_BLOCK - 1) // ORDERED_BLOCK


# ===========================================================================
# ONE ESTIMATION TASK
# ===========================================================================


def _ord_chunk_count_kernel(
    leaf: MutPointer[UInt32, MutAnyOrigin],
    counts: MutPointer[UInt32, MutAnyOrigin],
    starts: MutPointer[UInt32, MutAnyOrigin],
    n_chunks_in: Int32,
    n_leaves_in: Int32,
):
    """Chunk `t`'s per-leaf row counts, `counts[b * n_chunks + t]`, one
    thread per chunk walking its rows in order (no atomics: a column is
    one thread's). A leaf id out of range is skipped here and caught by
    the host's total check."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nc = Int(n_chunks_in)
    if t < nc:
        var nl = Int(n_leaves_in)
        for b in range(nl):
            counts.unsafe_store(b * nc + t, UInt32(0))
        var lo = Int(starts.unsafe_load(t))
        var hi = Int(starts.unsafe_load(t + 1))
        for r in range(lo, hi):
            var b = Int(leaf.unsafe_load(r))
            if b < nl:
                var at = b * nc + t
                counts.unsafe_store(at, counts.unsafe_load(at) + 1)


#: Threads of `_ord_leaf_scan_block_kernel`'s block (one block a leaf).
comptime ORD_SCAN_TPB = 256


def _ord_leaf_scan_block_kernel(
    counts: MutPointer[UInt32, MutAnyOrigin],
    prefix: MutPointer[UInt32, MutAnyOrigin],
    totals: MutPointer[UInt32, MutAnyOrigin],
    n_chunks_in: Int32,
    n_leaves_in: Int32,
):
    """`_ord_leaf_scan_kernel` with ONE BLOCK per leaf (lane/neural-pass125):
    thread i scans a contiguous run of the leaf's chunk counts, a shared
    scan of the runs' totals gives each run its start, and the run writes
    its exclusive prefixes. Integer sums: the same prefixes. The one-thread
    form walked ~3,200 chunks per leaf on ONE block of 64 threads (L40S
    taxi 4.1M: 0.75 ms a launch, 4 a tree)."""
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nc = Int(n_chunks_in)
    if b >= Int(n_leaves_in):
        return
    var per = (nc + ORD_SCAN_TPB - 1) // ORD_SCAN_TPB
    var lo = min(nc, tid * per)
    var hi = min(nc, lo + per)
    var row = b * nc
    var s = UInt32(0)
    for t in range(lo, hi):
        s += counts.unsafe_load(row + t)
    var sh = stack_allocation[ORD_SCAN_TPB, Scalar[DType.uint32], address_space = AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = s
    barrier()
    var off = 1
    while off < ORD_SCAN_TPB:
        var v = sh[unsafe_offset=tid] + (sh[unsafe_offset=tid - off] if tid >= off else UInt32(0))
        barrier()
        sh[unsafe_offset=tid] = v
        barrier()
        off *= 2
    var run = sh[unsafe_offset=tid] - s
    for t in range(lo, hi):
        prefix.unsafe_store(row + t, run)
        run += counts.unsafe_load(row + t)
    if tid == ORD_SCAN_TPB - 1:
        totals.unsafe_store(b, sh[unsafe_offset=tid])


def _ord_snap_kernel(
    prefix: MutPointer[UInt32, MutAnyOrigin],
    totals: MutPointer[UInt32, MutAnyOrigin],
    bound_chunk: MutPointer[UInt32, MutAnyOrigin],
    snap: MutPointer[UInt32, MutAnyOrigin],
    n_bounds_in: Int32,
    n_chunks_in: Int32,
    n_leaves_in: Int32,
):
    """`snap[k * n_leaves + b]`: rows of leaf `b` below the `k`-th task
    boundary. Every boundary is a chunk start (`_PermPartition`), chunk
    `bound_chunk[k]`, so it is that chunk's exclusive prefix, or the
    leaf's total at `n_chunks` (the boundary `need`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nl = Int(n_leaves_in)
    if i < Int(n_bounds_in) * nl:
        var k = i // nl
        var b = i - k * nl
        var nc = Int(n_chunks_in)
        var c = Int(bound_chunk.unsafe_load(k))
        if c >= nc:
            snap.unsafe_store(i, totals.unsafe_load(b))
        else:
            snap.unsafe_store(i, prefix.unsafe_load(b * nc + c))


def _ord_widen_kernel(
    src: MutPointer[UInt32, MutAnyOrigin],
    dst: MutPointer[Int64, MutAnyOrigin],
    n_in: Int32,
):
    """One thread a word: a u32 count widened to the host `Int` width
    (exact), so the host takes the whole list with one copy."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, Int64(src.unsafe_load(i)))


def _ord_task_table_kernel(
    snap: MutPointer[UInt32, MutAnyOrigin],
    snap_off: MutPointer[UInt32, MutAnyOrigin],
    seg_start: MutPointer[UInt32, MutAnyOrigin],
    k_in: Int32,
    n_leaves_in: Int32,
    tab: MutPointer[UInt32, MutAnyOrigin],
):
    """One thread a leaf: the task table `_ord_segment_rows_kernel` reads,
    `(offset, size, run start)` per leaf, for the task over the `k`-th
    boundary's prefix. `snap_off` is the exclusive scan of `snap` over the
    leaves (`_ord_leaf_scan_block_kernel`, integers), so the words are the
    ones the host scan wrote."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nl = Int(n_leaves_in)
    if b < nl:
        var at = Int(k_in) * nl + b
        tab.unsafe_store(3 * b, snap_off.unsafe_load(at))
        tab.unsafe_store(3 * b + 1, snap.unsafe_load(at))
        tab.unsafe_store(3 * b + 2, seg_start.unsafe_load(b))


def _ord_chunk_scatter_kernel(
    leaf: MutPointer[UInt32, MutAnyOrigin],
    prefix: MutPointer[UInt32, MutAnyOrigin],
    seg_start: MutPointer[UInt32, MutAnyOrigin],
    sorted_rows: MutPointer[UInt32, MutAnyOrigin],
    starts: MutPointer[UInt32, MutAnyOrigin],
    n_chunks_in: Int32,
    n_leaves_in: Int32,
):
    """The stable scatter: chunk `t`'s rows, in order, to
    `seg_start[b] + prefix[b][t]` and on (the column is advanced in place;
    `_ord_snap_kernel` has read it first). Chunks are in row order and a
    chunk's rows are walked in order, so a leaf's run lists its rows
    ascending: the stable counting sort, the same list of integers."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nc = Int(n_chunks_in)
    if t < nc:
        var nl = Int(n_leaves_in)
        var lo = Int(starts.unsafe_load(t))
        var hi = Int(starts.unsafe_load(t + 1))
        for r in range(lo, hi):
            var b = Int(leaf.unsafe_load(r))
            if b < nl:
                var at = b * nc + t
                var slot = prefix.unsafe_load(at)
                prefix.unsafe_store(at, slot + 1)
                sorted_rows.unsafe_store(
                    Int(seg_start.unsafe_load(b) + slot), UInt32(r)
                )


#: the per-(leaf, chunk) count matrix is capped at this many cells; the
#: chunk grows to fit (depth 16 has 65,536 leaves)
comptime ORDERED_PART_CELLS = 1 << 22
# (lane/neural-pass125: 256, was 1024 -- the count and scatter kernels
# run one thread a chunk; the stable sort's output does not depend on it)
comptime ORDERED_PART_CHUNK = 256


struct _PermPartition(Movable):
    """One permutation's STABLE partition of its positions `[0, need)` by
    the tree's leaf, rebuilt each tree on the device (lane/ordered-speed):
    `d_sorted` lists the positions leaf by leaf, ascending within a leaf;
    `seg_start[b]` is where leaf `b`'s run begins; `snap[k * n_leaves + b]`
    counts leaf `b` among the positions below the `k`-th task boundary
    `bounds[k]` (a task over the prefix `[0, E)` reads the snapshot of
    `E`). Replaces a host counting sort per TASK (two random-access host
    passes over each prefix: 6.8 s of 13.5 s for 10 trees at 4.1M rows on
    the M2 Pro) with one device counting sort per permutation; only the
    counts come home."""

    var need: Int
    var bounds: List[Int]
    var n_chunks: Int
    #: chunk `t` is rows `[starts[t], starts[t + 1])`; every boundary is a start
    var d_starts: DeviceBuffer[DType.uint32]
    #: boundary `k`'s chunk index (`n_chunks` for `need`)
    var d_bound_chunk: DeviceBuffer[DType.uint32]
    var d_leaf: DeviceBuffer[DType.uint32]
    var d_sorted: DeviceBuffer[DType.uint32]
    var d_seg: DeviceBuffer[DType.uint32]
    var d_tot: DeviceBuffer[DType.uint32]
    var d_snap: DeviceBuffer[DType.uint32]
    #: the exclusive scan of `d_snap` over the leaves, per boundary
    var d_snap_off: DeviceBuffer[DType.uint32]
    #: per boundary, the rows below it (`_ord_leaf_scan_block_kernel`'s
    #: totals); unread, the scan writes it
    var d_snap_tot: DeviceBuffer[DType.uint32]
    #: one word: the rows that landed in a leaf (the settle check)
    var d_total: DeviceBuffer[DType.uint32]
    var d_snap64: DeviceBuffer[DType.int64]
    var d_snap_off64: DeviceBuffer[DType.int64]
    var h_total: HostBuffer[DType.uint32]
    var h_snap64: HostBuffer[DType.int64]
    var h_snap_off64: HostBuffer[DType.int64]
    var snap: List[Int]
    var snap_off: List[Int]

    def __init__(
        out self,
        ctx: DeviceContext,
        mut arena: BufferArena,
        var bounds: List[Int],
        leaf_capacity: Int,
    ) raises:
        var need = 0
        for i in range(len(bounds)):  # small-loop(bounds: fold prefixes, a handful): the largest prefix
            if bounds[i] > need:
                need = bounds[i]
        # ascending, unique (a handful of fold prefixes)
        var uniq = List[Int]()
        for i in range(len(bounds)):  # small-loop(bounds: fold prefixes, a handful): the unique sorted prefix list
            var seen = False
            for j in range(len(uniq)):  # small-loop(uniq: unique fold prefixes, a handful): the duplicate prefix test
                if uniq[j] == bounds[i]:
                    seen = True
            if not seen:
                var at = len(uniq)
                uniq.append(bounds[i])
                while at > 0 and uniq[at - 1] > uniq[at]:
                    var t = uniq[at - 1]
                    uniq[at - 1] = uniq[at]
                    uniq[at] = t
                    at -= 1
        self.need = need
        var nb = len(uniq)
        # chunks of ORDERED_PART_CHUNK rows (grown so the (leaf, chunk)
        # matrix fits ORDERED_PART_CELLS at the fit's leaf capacity), cut
        # again at every boundary so a snapshot is a chunk prefix
        var chunk = ORDERED_PART_CHUNK
        var cap = ORDERED_PART_CELLS // leaf_capacity - nb
        if cap < 1:
            cap = 1
        if (need + chunk - 1) // chunk > cap:
            chunk = (need + cap - 1) // cap
        var starts = List[Int]()
        var bound_chunk = List[Int]()
        var r = 0
        var k = 0
        while r < need:
            while k < nb and uniq[k] <= r:
                bound_chunk.append(len(starts))
                k += 1
            starts.append(r)
            var nxt = r + chunk
            if k < nb and uniq[k] < nxt:
                nxt = uniq[k]
            if nxt > need:
                nxt = need
            r = nxt
        while k < nb:
            bound_chunk.append(len(starts))
            k += 1
        self.n_chunks = len(starts)
        starts.append(need)
        self.d_starts = arena.device[DType.uint32](ctx, len(starts))
        self.d_bound_chunk = arena.device[DType.uint32](ctx, nb)
        var hs = ctx.enqueue_create_host_buffer[DType.uint32](len(starts))
        for i in range(len(starts)):
            hs.unsafe_ptr().unsafe_store(i, UInt32(starts[i]))
        var hb = ctx.enqueue_create_host_buffer[DType.uint32](nb)
        for i in range(nb):
            hb.unsafe_ptr().unsafe_store(i, UInt32(bound_chunk[i]))
        ctx.enqueue_copy(dst_buf=self.d_starts, src_ptr=hs.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.d_bound_chunk, src_ptr=hb.unsafe_ptr())
        ctx.synchronize()
        _ = hs^
        _ = hb^
        self.bounds = uniq^
        self.d_leaf = arena.device[DType.uint32](ctx, need)
        self.d_sorted = arena.device[DType.uint32](ctx, need)
        self.d_seg = arena.device[DType.uint32](ctx, leaf_capacity)
        self.d_tot = arena.device[DType.uint32](ctx, leaf_capacity)
        self.d_snap = arena.device[DType.uint32](ctx, nb * leaf_capacity)
        self.d_snap_off = arena.device[DType.uint32](ctx, nb * leaf_capacity)
        self.d_snap_tot = arena.device[DType.uint32](ctx, nb)
        self.d_total = arena.device[DType.uint32](ctx, 1)
        self.d_snap64 = arena.device[DType.int64](ctx, nb * leaf_capacity)
        self.d_snap_off64 = arena.device[DType.int64](ctx, nb * leaf_capacity)
        self.h_total = arena.host_buffer[DType.uint32](ctx, 1)
        self.h_snap64 = arena.host_buffer[DType.int64](ctx, nb * leaf_capacity)
        self.h_snap_off64 = arena.host_buffer[DType.int64](
            ctx, nb * leaf_capacity
        )
        self.snap = List[Int]()
        self.snap_off = List[Int]()

    def enqueue_sort(
        mut self,
        ctx: DeviceContext,
        mut bins: DeviceBuffer[DType.uint32],
        mut dperm: DeviceBuffer[DType.uint32],
        n_leaves: Int,
        mut counts: DeviceBuffer[DType.uint32],
        mut prefix: DeviceBuffer[DType.uint32],
        readback: Bool = True,
    ) raises:
        """The leaves in permutation order, the chunked counting sort, the
        boundary snapshots, and the counts home, all enqueued (the caller
        drains once for every permutation, then calls `settle`). `counts`
        and `prefix` are the caller's scratch of `ORDERED_PART_CELLS`,
        shared by the permutations: the queue orders one permutation's
        reads before the next one's writes. `readback=False` (Apple FAST,
        `ORD_ALL` on wide data, a caller that never calls `settle`) leaves the
        three host copies out."""
        var need = self.need
        ctx.enqueue_function[_ord_leaf_gather_kernel](
            bins.unsafe_ptr(), dperm.unsafe_ptr(), self.d_leaf.unsafe_ptr(),
            Int32(need), grid_dim=(_grid(need), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        var n_chunks = self.n_chunks
        if n_chunks * n_leaves > ORDERED_PART_CELLS:
            raise Error("ordered partition: chunk matrix over its capacity")
        ctx.enqueue_function[_ord_chunk_count_kernel](
            self.d_leaf.unsafe_ptr(), counts.unsafe_ptr(),
            self.d_starts.unsafe_ptr(), Int32(n_chunks), Int32(n_leaves),
            grid_dim=(_grid(n_chunks), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
        )
        ctx.enqueue_function[_ord_leaf_scan_block_kernel](
            counts.unsafe_ptr(), prefix.unsafe_ptr(), self.d_tot.unsafe_ptr(),
            Int32(n_chunks), Int32(n_leaves),
            grid_dim=(n_leaves, 1, 1), block_dim=(ORD_SCAN_TPB, 1, 1),
        )
        # the leaves' run starts (the exclusive scan of the totals) and the
        # rows that landed in any leaf, one block of the parallel scan
        # (integers: the starts the former one-thread seg-start kernel
        # wrote)
        ctx.enqueue_function[_ord_leaf_scan_block_kernel](
            self.d_tot.unsafe_ptr(), self.d_seg.unsafe_ptr(),
            self.d_total.unsafe_ptr(), Int32(n_leaves), Int32(1),
            grid_dim=(1, 1, 1), block_dim=(ORD_SCAN_TPB, 1, 1),
        )  # small-launch(n_leaves: leaves): one scan over the leaf totals, a model-structure size
        var nb = len(self.bounds)
        ctx.enqueue_function[_ord_snap_kernel](
            prefix.unsafe_ptr(), self.d_tot.unsafe_ptr(),
            self.d_bound_chunk.unsafe_ptr(), self.d_snap.unsafe_ptr(),
            Int32(nb), Int32(n_chunks), Int32(n_leaves),
            grid_dim=(_grid(nb * n_leaves), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        ctx.enqueue_function[_ord_chunk_scatter_kernel](
            self.d_leaf.unsafe_ptr(), prefix.unsafe_ptr(),
            self.d_seg.unsafe_ptr(), self.d_sorted.unsafe_ptr(),
            self.d_starts.unsafe_ptr(), Int32(n_chunks), Int32(n_leaves),
            grid_dim=(_grid(n_chunks), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
        )
        if readback:
            # every task's leaf offsets on the device (one block a
            # boundary scans its snapshot row over the leaves), then the
            # sizes and offsets widened for one copy each, and the total
            ctx.enqueue_function[_ord_leaf_scan_block_kernel](
                self.d_snap.unsafe_ptr(), self.d_snap_off.unsafe_ptr(),
                self.d_snap_tot.unsafe_ptr(), Int32(n_leaves), Int32(nb),
                grid_dim=(nb, 1, 1), block_dim=(ORD_SCAN_TPB, 1, 1),
            )
            ctx.enqueue_function[_ord_widen_kernel](
                self.d_snap.unsafe_ptr(), self.d_snap64.unsafe_ptr(),
                Int32(nb * n_leaves),
                grid_dim=(_grid(nb * n_leaves), 1, 1),
                block_dim=(ORDERED_BLOCK, 1, 1),
            )
            ctx.enqueue_function[_ord_widen_kernel](
                self.d_snap_off.unsafe_ptr(), self.d_snap_off64.unsafe_ptr(),
                Int32(nb * n_leaves),
                grid_dim=(_grid(nb * n_leaves), 1, 1),
                block_dim=(ORDERED_BLOCK, 1, 1),
            )
            ctx.enqueue_copy(dst_buf=self.h_total, src_buf=self.d_total)
            ctx.enqueue_copy(dst_buf=self.h_snap64, src_buf=self.d_snap64)
            ctx.enqueue_copy(
                dst_buf=self.h_snap_off64, src_buf=self.d_snap_off64
            )

    def settle(mut self, n_leaves: Int) raises:
        """After the caller's drain: the counts onto the host lists, and
        the check the host sort made row by row (every row in a leaf)."""
        # the total folded on the device (`d_total`): one scalar
        var total = Int(self.h_total.unsafe_ptr().unsafe_load(0))
        if total != self.need:
            raise Error(
                "partition_from_bins: " + String(self.need - total)
                + " rows fell outside the tree's " + String(n_leaves)
                + " leaves"
            )
        # the snapshots and their offsets, widened on the device: one bulk
        # copy each (no host element loop); the run starts stay on the
        # device for the task table
        var m = len(self.bounds) * n_leaves
        self.snap = List[Int]()
        self.snap_off = List[Int]()
        if m > 0:
            self.snap.resize(unsafe_uninit_length=m)
            self.snap_off.resize(unsafe_uninit_length=m)
            unsafe_memcpy(
                dest=self.snap.unsafe_ptr().unsafe_bitcast[Int64](),
                src=self.h_snap64.unsafe_ptr(),
                count=m,
            )
            unsafe_memcpy(
                dest=self.snap_off.unsafe_ptr().unsafe_bitcast[Int64](),
                src=self.h_snap_off64.unsafe_ptr(),
                count=m,
            )

    def task_partition(
        mut self,
        ctx: DeviceContext,
        estimate_size: Int,
        n_leaves: Int,
        mut htab: HostBuffer[DType.uint32],
        mut dtab: DeviceBuffer[DType.uint32],
        mut row_index: DeviceBuffer[DType.uint32],
        mut sizes: List[Int],
        mut offsets: List[Int],
    ) raises:
        """The partition `_partition_into` built for the prefix
        `[0, estimate_size)`: the same sizes and offsets on the host, the
        same `row_index` on the device (`_ord_segment_rows_kernel`)."""
        var k = -1
        for i in range(len(self.bounds)):  # small-loop(bounds: fold prefixes, a handful): snapshot lookup by prefix
            if self.bounds[i] == estimate_size:
                k = i
        if k < 0:
            raise Error("ordered partition: no snapshot at the task's prefix")
        # the estimator's host sizes and offsets: one copy of the row each
        # (the offsets were scanned on the device in `enqueue_sort`); the
        # task table is built on the device (`_ord_task_table_kernel`), so
        # `htab` is no longer staged
        sizes.clear()
        offsets.clear()
        if n_leaves > 0:
            sizes.resize(unsafe_uninit_length=n_leaves)
            offsets.resize(unsafe_uninit_length=n_leaves)
            unsafe_memcpy(
                dest=sizes.unsafe_ptr(),
                src=self.snap.unsafe_ptr().unsafe_offset(k * n_leaves),
                count=n_leaves,
            )
            unsafe_memcpy(
                dest=offsets.unsafe_ptr(),
                src=self.snap_off.unsafe_ptr().unsafe_offset(k * n_leaves),
                count=n_leaves,
            )
        ctx.enqueue_function[_ord_task_table_kernel](
            self.d_snap.unsafe_ptr(), self.d_snap_off.unsafe_ptr(),
            self.d_seg.unsafe_ptr(), Int32(k), Int32(n_leaves),
            dtab.unsafe_ptr(),
            grid_dim=(_grid(n_leaves), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
        )
        ctx.enqueue_function[_ord_segment_rows_kernel](
            self.d_sorted.unsafe_ptr(), dtab.unsafe_ptr(), Int32(n_leaves),
            row_index.unsafe_ptr(), Int32(estimate_size),
            grid_dim=(_grid(estimate_size), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )


# `_partition_from_host_bins` (the unbatched task's host counting sort over
# a per-tree host copy of the bins: two serial host passes over each task's
# prefix) is gone, lane cat-ctr 2026-11-21: the unbatched task reads the
# same stable partition off its permutation's `_PermPartition`, as the
# batched tasks do. Same integers (sizes, offsets, row order), no host copy
# of the bins. Recoverable at 5f9db7c709.


def _launch_iso_shrink(
    ctx: DeviceContext, mut cursor: DeviceBuffer[DType.float32], n: Int, scale: Float32
) raises:
    """(lane w1089g) `iso_shrink_kernel` over the `n` running predictions of
    `cursor`: queued, not waited on."""
    ctx.enqueue_function[iso_shrink_kernel](
        cursor.unsafe_ptr(), Int32(n), scale,
        grid_dim=((n + ISO_SHRINK_BLOCK - 1) // ISO_SHRINK_BLOCK, 1, 1),
        block_dim=(ISO_SHRINK_BLOCK, 1, 1),
    )


def _ordered_estimate_task[
    # (lane w1089g) monotone constraints on symmetric trees: the task's walk
    # projected onto the constraint (`_estimate_and_apply`'s parameter), along
    # the order `iso` holds
    isotonic: Bool = False,
](
    ctx: DeviceContext,
    estimate_size: Int,
    apply_size: Int,
    n_leaves: Int,
    mut y: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    mut permutation: DeviceBuffer[DType.uint32],
    mut part: _PermPartition,
    mut htab: HostBuffer[DType.uint32],
    mut dtab: DeviceBuffer[DType.uint32],
    mut bins: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    opts: OrderedBoostingOptions,
    sm_count: Int,
    mut est_ws: List[TEstimationWorkspace],
    mut trace: IdentityTrace,
    tag: String,
    mut est_times: StageTimes,
    mut walker_times: StageTimes,
    var iso: Optional[IsotonicLeafOrder] = None,
) raises -> List[Float32]:
    """Their `AddEstimationTask(targetSlice(estimate), cursorSlice)` then
    `AddTask(model, [0, apply))` (`dynamic_boosting.h:377-385`,
    `:431-444`): estimate on permutation positions `[0, estimate_size)` at the
    cursor, add `leaf * rate` to cursor positions `[0, apply_size)`.
    The estimator (`_estimate_and_apply`) moves a PRIVATE gathered copy of the
    cursor (its walker's `MoveTo`), never the real one.

    The task's partition is `part`'s (this permutation's device counting
    sort of the tree's leaves, sorted and settled by the caller for this
    tree): the snapshot at `estimate_size`, its row order written on the
    device. `htab` and `dtab` are the caller's leaf-table staging (three
    words a leaf at the fit's leaf capacity), shared by the tasks: each
    drains at its tail."""
    if estimate_size < 1 or estimate_size > apply_size:
        raise Error("ordered estimation requires 0 < prefix <= cursor size")
    est_times.begin(ctx)
    var gy = ctx.enqueue_create_buffer[DType.float32](estimate_size)
    var gw = ctx.enqueue_create_buffer[DType.float32](estimate_size)
    var gc = ctx.enqueue_create_buffer[DType.float32](estimate_size)
    var gb = ctx.enqueue_create_buffer[DType.uint32](estimate_size)
    ctx.enqueue_function[_ordered_gather_kernel](
        y.unsafe_ptr(), weights.unsafe_ptr(), permutation.unsafe_ptr(),
        cursor.unsafe_ptr(), bins.unsafe_ptr(), gy.unsafe_ptr(),
        gw.unsafe_ptr(), gc.unsafe_ptr(), gb.unsafe_ptr(), Int32(estimate_size),
        grid_dim=(_grid(estimate_size), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
    )
    est_times.end(ctx, "est.gather")
    est_times.begin(ctx)
    var sizes = List[Int]()
    var offsets = List[Int]()
    var row_index = ctx.enqueue_create_buffer[DType.uint32](estimate_size)
    part.task_partition(
        ctx, estimate_size, n_leaves, htab, dtab, row_index, sizes, offsets
    )
    est_times.end(ctx, "est.partition")
    var leaves = List[Float32]()
    var not_pd = 0
    est_times.begin(ctx)
    comptime if isotonic:
        _estimate_and_apply[True](
            ctx, estimate_size, 1, n_leaves, sizes, offsets,
            row_index, gy, gw, True, gc, opts.objective,
            opts.kernel_alpha, opts.estimator_alpha, opts.logloss_border,
            opts.l2_leaf_reg, sm_count, opts.leaf_method, 0,
            opts.leaf_iterations, opts.learning_rate, leaves, not_pd,
            trace, walker_times, tag, est_ws,
            iso=iso^,
        )
    else:
        _estimate_and_apply(
            ctx, estimate_size, 1, n_leaves, sizes, offsets,
            row_index, gy, gw, True, gc, opts.objective,
            opts.kernel_alpha, opts.estimator_alpha, opts.logloss_border,
            opts.l2_leaf_reg, sm_count, opts.leaf_method, 0,
            opts.leaf_iterations, opts.learning_rate, leaves, not_pd,
            trace, walker_times, tag, est_ws,
        )
    est_times.end(ctx, "est.estimate_and_apply")
    est_times.begin(ctx)
    var hl = ctx.enqueue_create_host_buffer[DType.float32](n_leaves)
    var dl = ctx.enqueue_create_buffer[DType.float32](n_leaves)
    for leaf in range(n_leaves):  # driver-loop: over the leaves, the model's rescale once per leaf
        hl.unsafe_ptr().unsafe_store(leaf, rescaled_leaf(leaves[leaf], opts.learning_rate))
    ctx.enqueue_copy(dst_buf=dl, src_ptr=hl.unsafe_ptr())
    ctx.enqueue_function[_ordered_apply_kernel[False]](
        permutation.unsafe_ptr(), bins.unsafe_ptr(), dl.unsafe_ptr(),
        cursor.unsafe_ptr(), Int32(apply_size), opts.learning_rate,
        grid_dim=(_grid(apply_size), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
    )
    ctx.synchronize()
    est_times.end(ctx, "est.apply")
    _ = hl^
    _ = dl^
    _ = gb^
    _ = gy^
    _ = gw^
    _ = gc^
    # the partition's row order, read by the estimator's launches above
    _ = row_index^
    return leaves^


struct _OrderedSlot(Movable):
    """One batched estimation task's own buffers, for the whole fit: the
    partition's row order and its leaf table (`_PermPartition.
    task_partition`) with its upload staging, and the leaf
    upload pair (at `1 << max_depth`, of which a tree reads its
    `n_leaves`). Every cell a task reads it writes first; the batch's
    closing drain orders one tree's reads before the next tree's writes."""

    var row_index: DeviceBuffer[DType.uint32]
    var htab: HostBuffer[DType.uint32]
    var dtab: DeviceBuffer[DType.uint32]
    var dl: DeviceBuffer[DType.float32]
    var hl: HostBuffer[DType.float32]

    def __init__(
        out self,
        ctx: DeviceContext,
        mut arena: BufferArena,
        estimate_size: Int,
        leaf_capacity: Int,
    ) raises:
        self.row_index = arena.device[DType.uint32](ctx, estimate_size)
        self.htab = arena.host_buffer[DType.uint32](ctx, 3 * leaf_capacity)
        self.dtab = arena.device[DType.uint32](ctx, 3 * leaf_capacity)
        self.dl = arena.device[DType.float32](ctx, leaf_capacity)
        self.hl = arena.host_buffer[DType.float32](ctx, leaf_capacity)


struct _OrderedPending(Movable):
    """One `_ordered_estimate_task` stopped at its estimator's drain
    (`_ordered_estimate_prepare`); the estimator's state lives here until
    the batch's closing drain."""

    var est: PendingEstimation[PlainWalk]
    var apply_size: Int

    def __init__(
        out self, var est: PendingEstimation[PlainWalk], apply_size: Int
    ):
        self.est = est^
        self.apply_size = apply_size


def _ordered_estimate_prepare(
    ctx: DeviceContext,
    estimate_size: Int,
    apply_size: Int,
    n_leaves: Int,
    mut y: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    mut permutation: DeviceBuffer[DType.uint32],
    mut part: _PermPartition,
    mut slot: _OrderedSlot,
    mut cursor: DeviceBuffer[DType.float32],
    opts: OrderedBoostingOptions,
    sm_count: Int,
    mut est_ws: List[TEstimationWorkspace],
    mut arena: BufferArena,
    mut est_times: StageTimes,
    mut walker_times: StageTimes,
) raises -> _OrderedPending:
    """`_ordered_estimate_task` up to its estimator's evaluation readback,
    nothing drained (`_estimate_prepare`): the same gather, the same
    partition, the same estimator launches in the same order, into the
    task's own `slot` and `est_ws` -- the batch keeps every task's buffers
    in flight at once."""
    if estimate_size < 1 or estimate_size > apply_size:
        raise Error("ordered estimation requires 0 < prefix <= cursor size")
    est_times.begin(ctx)
    var sizes = List[Int]()
    var offsets = List[Int]()
    part.task_partition(
        ctx, estimate_size, n_leaves, slot.htab, slot.dtab, slot.row_index,
        sizes, offsets,
    )
    est_times.end(ctx, "est.partition")
    est_times.begin(ctx)
    # the gather into permutation order and the estimator's stage-in, as
    # one pass straight into this task's estimation workspace
    estimate_workspace(ctx, est_ws, arena, estimate_size, n_leaves)
    # `y` and `weights` arrive in THIS permutation's order (the fit's
    # per-permutation copies), so the stage-in is one gather through the
    # partition
    ctx.enqueue_function[_ord_stage_in_p_kernel](
        y.unsafe_ptr(), weights.unsafe_ptr(),
        cursor.unsafe_ptr(), slot.row_index.unsafe_ptr(),
        est_ws[0].g_target.unsafe_ptr(), est_ws[0].g_weights.unsafe_ptr(),
        est_ws[0].g_cursor.unsafe_ptr(), Int32(estimate_size),
        grid_dim=(_grid(estimate_size), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
    )
    est_times.end(ctx, "est.gather")
    est_times.begin(ctx)
    var est = _estimate_prepare(
        ctx, estimate_size, n_leaves, sizes, offsets,
        slot.row_index, y, weights, True, cursor, opts.objective,
        opts.kernel_alpha, opts.estimator_alpha, opts.logloss_border,
        opts.l2_leaf_reg, sm_count, opts.leaf_method, est_ws, arena,
        walker_times, PlainWalk(), staged=True,
        iterations=opts.leaf_iterations,
        one_step_device=IDN_ORD_ONE_STEP_DEVICE,
    )
    est_times.end(ctx, "est.estimate_and_apply")
    return _OrderedPending(est^, apply_size)


def _ordered_estimate_complete(
    ctx: DeviceContext,
    mut pending: _OrderedPending,
    mut slot: _OrderedSlot,
    n_leaves: Int,
    mut permutation: DeviceBuffer[DType.uint32],
    mut bins: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    opts: OrderedBoostingOptions,
    mut est_ws: List[TEstimationWorkspace],
    mut trace: IdentityTrace,
    tag: String,
    mut est_times: StageTimes,
    mut walker_times: StageTimes,
    want_leaves: Bool = True,
) raises -> List[Float32]:
    """The rest of `_ordered_estimate_task` after the batch's drain: the
    estimator's host half and its `AppendModels` (`_estimate_complete`),
    then `leaf * rate` onto the real cursor, ENQUEUED; the buffers stay in
    `pending` for the batch's closing drain."""
    var leaves = List[Float32]()
    var not_pd = 0
    if pending.est.device_done:
        # IDN_ORD_ONE_STEP_DEVICE: the leaves are in `d_est`; the apply
        # reads them there, nothing is drained, read back or uploaded. The
        # caller reads the estimation task's leaves after its next drain
        # (`_ordered_device_leaves`); the list returned here is empty.
        ref d_est = est_ws[0].d_est
        trace.record_device(ctx, tag, d_est, n_leaves)
        est_times.begin(ctx)
        # ONE launch per task, as before (lane gbdt-leaf-body): the apply
        # forms `rescaled_leaf` of the raw leaf in the kernel and adds it,
        # the statements the model's rescale below takes
        ctx.enqueue_function[_ordered_apply_kernel[False, True]](
            permutation.unsafe_ptr(), bins.unsafe_ptr(), d_est.unsafe_ptr(),
            cursor.unsafe_ptr(), Int32(pending.apply_size),
            opts.learning_rate,
            grid_dim=(_grid(pending.apply_size), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        if want_leaves:
            # the model's rescale on the device, in place, after the apply
            # read the raw leaves (lane cpu4-gbdt): the same `rescaled_leaf`
            # body (`scale_in_place_kernel`), so the host model receives
            # the leaves the cursor added
            enqueue_scale_in_place(ctx, d_est, n_leaves, opts.learning_rate)
            ctx.enqueue_copy(
                dst_ptr=est_ws[0].h_est.unsafe_ptr(), src_buf=d_est
            )
        est_times.end(ctx, "est.apply")
        return leaves^
    est_times.begin(ctx)
    _estimate_complete(
        ctx, pending.est, slot.row_index, cursor, opts.learning_rate,
        leaves, not_pd, trace, walker_times, tag, est_ws,
        append_to_cursor=False,
    )
    est_times.end(ctx, "est.estimate_and_apply")
    est_times.begin(ctx)
    ref hl = slot.hl
    ref dl = slot.dl
    for leaf in range(n_leaves):  # driver-loop: over the leaves, the model's rescale once per leaf
        hl.unsafe_ptr().unsafe_store(leaf, rescaled_leaf(leaves[leaf], opts.learning_rate))
    ctx.enqueue_copy(dst_buf=dl, src_ptr=hl.unsafe_ptr())
    ctx.enqueue_function[_ordered_apply_kernel[False]](
        permutation.unsafe_ptr(), bins.unsafe_ptr(), dl.unsafe_ptr(),
        cursor.unsafe_ptr(), Int32(pending.apply_size), opts.learning_rate,
        grid_dim=(_grid(pending.apply_size), 1, 1),
        block_dim=(ORDERED_BLOCK, 1, 1),
    )
    est_times.end(ctx, "est.apply")
    return leaves^


def _ordered_device_leaves(
    mut est_ws: List[TEstimationWorkspace], n_leaves: Int
) -> List[Float32]:
    """A device-estimated task's RESCALED leaves (`leaf * learning_rate`,
    formed on the device), from the `h_est` copy `_ordered_estimate_complete`
    enqueued. The caller has drained since. One memcpy: the host model's
    download."""
    var leaves = List[Float32](unsafe_uninit_length=n_leaves)
    unsafe_memcpy(
        dest=leaves.unsafe_ptr(),
        src=est_ws[0].h_est.unsafe_ptr(),
        count=n_leaves,
    )
    return leaves^


# TOMBSTONE: MOJOLEARN_ORDERED_FOLD_DERIVS (DROPPED-slower) deleted 2026-10-03 by 219ae194a; code recoverable at 219ae194a^.
# Restore: git apply experiments/removed/MOJOLEARN_ORDERED_FOLD_DERIVS.patch; record in docs/TOMBSTONES.md.
# ===========================================================================
# APPLE FAST (lane/apple-fast-ordered, 2026-10-02): the per-fold loops of a
# tree as one launch per stage. Compiled only under FAST on an Apple GPU;
# IDENTICAL compiles the code above unchanged. BATCH_EST is the default
# (see below). The opt-in FOLD_DERIVS arm (one fold-derivative launch) was
# DROPPED-slower (282 -> 287 s); its code is on lane/apple-fast-ordered @
# 5b8722353.
#
#   ORDERED_BATCH_EST (default; -D MOJOLEARN_ORDERED_BATCH_EST_OFF to
#       disable) step 6 (the fold models and the
#       estimation model): every task of the tree in one reduce launch per
#       cursor buffer (grid over tasks x leaves x chunks, reading the
#       device partition's sorted runs and snapshots directly), one leaf
#       kernel over every (task, leaf), one apply launch per cursor buffer;
#       no host leaf arithmetic, no per-task uploads, no partition
#       readback (`_PermPartition.settle` and its drain are skipped), no
#       lock-step walk drains. The estimation task's leaves come home on
#       the learn-loss drain. The statements per (task, leaf) are the one
#       Newton / Gradient step the walker takes at `leaf_iterations == 1`
#       (`estimate_advance` phase 0 -> `_diagonal_direction`, `_move` at
#       step 1 from zero, `regularize`): `leaf = G / (H + l2 + 1e-20)` when
#       `H + l2 > 0` else 0, with `H = sum w * Der2` (Newton) or `sum w`
#       (Gradient), zeroed when `sum w < 1e-20`; `G = sum w * Der`. The
#       sums are float32 block folds (the oracle's are
#       `compute_partition_stats` folds widened to float64): same
#       statements, FAST bits.
# ===========================================================================

#: ORDERED_BATCH_EST is the FAST + Apple default since the M3 A/B of
#: 2026-10-02 (gbdt-ordered taxi 275.9 -> 264.1 s, auc .6289 -> .6285).
#: IDENTICAL and non-Apple FAST keep the code above (the flag is False).
# TOMBSTONE: MOJOLEARN_ORDERED_BATCH_EST_OFF (DELETE-OLD-PATH, EXP:117 KEPT cf45a2732 on the M3 only; FAST is Apple only, so no other vendor is owed; rule d) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at accebf0183.
# Restore: git apply experiments/removed/MOJOLEARN_ORDERED_BATCH_EST_OFF.patch; record in docs/TOMBSTONES.md.
comptime ORDERED_BATCH_EST = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: BATCH_EST keeps a learn permutation's fold cursors in one buffer
comptime ORDERED_CAT_CURSORS = ORDERED_BATCH_EST
#: chunks per (task, leaf) run in the batched reduce
comptime ORDERED_BAT_CHUNKS = 8

from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop

# TOMBSTONE: MOJOLEARN_AFT_G11 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g; non-owner fold) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 03c050a585.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_G11.expdel2-44-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_AFT_G12 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g; non-owner fold) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at bc9ffa877f.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_G12.expdel2-44-trees.patch; record in docs/TOMBSTONES.md.


def _ord_point[objective: Int](
    relev: Float32, val: Float32, weight: Float32, alpha: Float32, border: Float32
) -> SIMD[DType.float32, 2]:
    """`(weight * Der, weight * Der2)` at one row: `pointwise_target_kernel`'s
    and `cross_entropy_kernel`'s per-element statements (estimation mode),
    the same flushes."""
    comptime if objective == OBJECTIVE_LOGLOSS or objective == OBJECTIVE_CROSSENTROPY:
        # the one body (`pointwise_bodies.cross_entropy_row`, lane
        # gbdt-one-body 2026-11-23)
        var row = cross_entropy_row[objective == OBJECTIVE_LOGLOSS](relev, val, border)
        return SIMD[DType.float32, 2](
            ftz(weight * row.direction), ftz(weight * row.scale)
        )
    else:
        return SIMD[DType.float32, 2](
            weighted_der[objective](relev, val, alpha, weight),
            weighted_der2[objective](relev, val, alpha, weight),
        )


def _ord_fast_segment(
    off: MutPointer[UInt32, MutAnyOrigin], n: Int, p: Int
) -> Int:
    """The last segment `s` in `[0, n)` with `off[s] <= p` (`off` ascending,
    `off[0] == 0`): `_ord_segment_rows_kernel`'s search."""
    var lo = 0
    var hi = n - 1
    while lo < hi:
        var mid = (lo + hi + 1) >> 1
        if Int(off.unsafe_load(mid)) <= p:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _ord_bat_reduce_kernel[objective: Int](
    y_p: MutPointer[Float32, MutAnyOrigin],
    w_p: MutPointer[Float32, MutAnyOrigin],
    cursor: MutPointer[Float32, MutAnyOrigin],
    cur_off: MutPointer[UInt32, MutAnyOrigin],
    task_k: MutPointer[UInt32, MutAnyOrigin],
    sorted_rows: MutPointer[UInt32, MutAnyOrigin],
    seg_start: MutPointer[UInt32, MutAnyOrigin],
    snap: MutPointer[UInt32, MutAnyOrigin],
    n_leaves_in: Int32,
    leaf_cap_in: Int32,
    n_chunks_in: Int32,
    task_base_in: Int32,
    alpha: Float32,
    border: Float32,
    partials: MutPointer[Float32, MutAnyOrigin],
):
    """Block `(c, t * n_leaves + b)`: chunk `c` of task `t`'s leaf-`b` run
    in the permutation's stable partition (`_PermPartition`: the first
    `snap[k_t][b]` entries of leaf `b`'s run, from `seg_start[b]`), folded
    to `(sum w * Der, sum w * Der2, sum w)` at that task's cursor
    (`cursor[cur_off[t] + j]` for permutation position `j`) into
    `partials[((task_base + t) * leaf_cap + b) * n_chunks + c]` (three
    floats each). The oracle's `d_eval_stats` + `compute_partition_stats`
    and its deferred weight fold, for every task of the tree at once."""
    var nl = Int(n_leaves_in)
    var c = Int(block_idx.x)
    var tb = Int(block_idx.y)
    var tl = tb // nl
    var b = tb - tl * nl
    var k = Int(task_k.unsafe_load(tl))
    var seg = Int(seg_start.unsafe_load(b))
    var cnt = Int(snap.unsafe_load(k * nl + b))
    var nc = Int(n_chunks_in)
    var lo = seg + (cnt * c) // nc
    var hi = seg + (cnt * (c + 1)) // nc
    var coff = Int(cur_off.unsafe_load(tl))
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var idx = lo + Int(thread_idx.x)
    while idx < hi:
        var j = Int(sorted_rows.unsafe_load(idx))
        var weight = w_p.unsafe_load(j)
        var d = _ord_point[objective](
            y_p.unsafe_load(j), cursor.unsafe_load(coff + j), weight,
            alpha, border,
        )
        a0 += d[0]
        a1 += d[1]
        a2 += weight
        idx += Int(block_dim.x)
    var s0 = pinned_block_sum[block_size=ORDERED_BLOCK](a0)
    var s1 = pinned_block_sum[block_size=ORDERED_BLOCK](a1)
    var s2 = pinned_block_sum[block_size=ORDERED_BLOCK](a2)
    if Int(thread_idx.x) == 0:
        var at = 3 * (
            ((Int(task_base_in) + tl) * Int(leaf_cap_in) + b) * nc + c
        )
        partials.unsafe_store(at, s0)
        partials.unsafe_store(at + 1, s1)
        partials.unsafe_store(at + 2, s2)


def _ord_bat_leaves_kernel(
    partials: MutPointer[Float32, MutAnyOrigin],
    leaves: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    leaf_cap_in: Int32,
    n_leaves_in: Int32,
    n_chunks_in: Int32,
    lambda_reg: Float32,
    gradient_in: Int32,
):
    """Every (task, leaf): the chunk partials folded, then the walker's one
    step (see the section comment). Leaves past the tree's `n_leaves` are
    0 (never read by the apply)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        var cap = Int(leaf_cap_in)
        var b = i - (i // cap) * cap
        var out = Float32(0.0)
        if b < Int(n_leaves_in):
            var nc = Int(n_chunks_in)
            var g = Float32(0.0)
            var h = Float32(0.0)
            var w = Float32(0.0)
            for c in range(nc):
                var at = 3 * (i * nc + c)
                g += partials.unsafe_load(at)
                h += partials.unsafe_load(at + 1)
                w += partials.unsafe_load(at + 2)
            var hess = h + lambda_reg
            if gradient_in != Int32(0):
                hess = w + lambda_reg
            if hess > Float32(0.0):
                out = g / (hess + Float32(1e-20))
            if w < Float32(1e-20):
                out = Float32(0.0)
        leaves.unsafe_store(i, out)


def _ord_bat_apply_kernel(
    permutation: MutPointer[UInt32, MutAnyOrigin],
    bins: MutPointer[UInt32, MutAnyOrigin],
    leaves: MutPointer[Float32, MutAnyOrigin],
    cursor: MutPointer[Float32, MutAnyOrigin],
    off: MutPointer[UInt32, MutAnyOrigin],
    n_tasks_in: Int32,
    total_in: Int32,
    task_base_in: Int32,
    leaf_cap_in: Int32,
):
    """`_ordered_apply_kernel` for every task sharing one cursor buffer:
    position `p` belongs to the task `t` with `off[t] <= p`, at that
    task's permutation position `j = p - off[t]`."""
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p < Int(total_in):
        var t = _ord_fast_segment(off, Int(n_tasks_in), p)
        var j = p - Int(off.unsafe_load(t))
        var row = Int(permutation.unsafe_load(j))
        var leaf = Int(bins.unsafe_load(row))
        var at = (Int(task_base_in) + t) * Int(leaf_cap_in) + leaf
        cursor.unsafe_store(p, cursor.unsafe_load(p) + leaves.unsafe_load(at))


def _launch_ord_bat_reduce(
    ctx: DeviceContext,
    objective: Int,
    mut y_p: DeviceBuffer[DType.float32],
    mut w_p: DeviceBuffer[DType.float32],
    mut cursor: DeviceBuffer[DType.float32],
    mut cur_off: DeviceBuffer[DType.uint32],
    mut task_k: DeviceBuffer[DType.uint32],
    mut part: _PermPartition,
    n_tasks: Int,
    n_leaves: Int,
    leaf_cap: Int,
    task_base: Int,
    alpha: Float32,
    border: Float32,
    mut partials: DeviceBuffer[DType.float32],
) raises:
    """The objective switch for `_ord_bat_reduce_kernel`: `n_tasks` tasks
    on one cursor buffer, grid `(chunks, n_tasks * n_leaves)`."""

    @__parameter
    def _go[obj: Int]() raises:
        ctx.enqueue_function[_ord_bat_reduce_kernel[obj]](
            y_p.unsafe_ptr(), w_p.unsafe_ptr(), cursor.unsafe_ptr(),
            cur_off.unsafe_ptr(), task_k.unsafe_ptr(),
            part.d_sorted.unsafe_ptr(), part.d_seg.unsafe_ptr(),
            part.d_snap.unsafe_ptr(), Int32(n_leaves), Int32(leaf_cap),
            Int32(ORDERED_BAT_CHUNKS), Int32(task_base), alpha, border,
            partials.unsafe_ptr(),
            grid_dim=(ORDERED_BAT_CHUNKS, n_tasks * n_leaves, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )

    if objective == OBJECTIVE_RMSE:
        _go[OBJECTIVE_RMSE]()
    elif objective == OBJECTIVE_LOGLOSS:
        _go[OBJECTIVE_LOGLOSS]()
    elif objective == OBJECTIVE_CROSSENTROPY:
        _go[OBJECTIVE_CROSSENTROPY]()
    elif objective == OBJECTIVE_QUANTILE:
        _go[OBJECTIVE_QUANTILE]()
    elif objective == OBJECTIVE_MAE:
        _go[OBJECTIVE_MAE]()
    elif objective == OBJECTIVE_LOGLINQUANTILE:
        _go[OBJECTIVE_LOGLINQUANTILE]()
    elif objective == OBJECTIVE_MAPE:
        _go[OBJECTIVE_MAPE]()
    elif objective == OBJECTIVE_POISSON:
        _go[OBJECTIVE_POISSON]()
    elif objective == OBJECTIVE_LQ:
        _go[OBJECTIVE_LQ]()
    elif objective == OBJECTIVE_EXPECTILE:
        _go[OBJECTIVE_EXPECTILE]()
    elif objective == OBJECTIVE_TWEEDIE:
        _go[OBJECTIVE_TWEEDIE]()
    elif objective == OBJECTIVE_HUBER:
        _go[OBJECTIVE_HUBER]()
    else:
        raise Error(
            "ordered batched estimation: objective " + String(objective)
            + " is not a pointwise loss"
        )


def _ord_fast_init_cursors(
    ctx: DeviceContext,
    offsets: List[Int],
    total: Int,
    folds: List[TFold],
    learn_count: Int,
    start_value: Float32,
    mut cursors: List[List[DeviceBuffer[DType.float32]]],
    mut fast_cat: List[DeviceBuffer[DType.float32]],
    mut fast_fold_off: List[DeviceBuffer[DType.uint32]],
) raises:
    """`ORDERED_CAT_CURSORS`: per learn permutation, every fold's cursor in
    ONE buffer at the concatenated fold offsets (`fast_cat`), filled with
    the starting point, and the per-fold VIEWS of it into `cursors` (the
    buffers the rest of the fit reads and writes, as before); the fold
    offset table `offsets + [total]` (`fast_fold_off`, one entry)."""
    for _ in range(learn_count):
        var cat = ctx.enqueue_create_buffer[DType.float32](total)
        enqueue_fill(ctx, cat, start_value)
        var per = List[DeviceBuffer[DType.float32]]()
        for f in range(len(folds)):  # small-loop(folds: the fold plan, a handful): sub-buffer views per fold
            per.append(
                cat.create_sub_buffer[DType.float32](
                    offsets[f], folds[f].quality_evaluate_samples.right
                )
            )
        cursors.append(per^)
        fast_cat.append(cat^)
    var n_folds = len(folds)
    var h = ctx.enqueue_create_host_buffer[DType.uint32](n_folds + 1)
    for f in range(n_folds):
        h.unsafe_ptr().unsafe_store(f, UInt32(offsets[f]))
    h.unsafe_ptr().unsafe_store(n_folds, UInt32(total))
    var d = ctx.enqueue_create_buffer[DType.uint32](n_folds + 1)
    ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr())
    ctx.synchronize()
    _ = h^
    fast_fold_off.append(d^)


def _ord_fast_init_tasks(
    ctx: DeviceContext,
    mut arena: BufferArena,
    folds: List[TFold],
    parts: List[_PermPartition],
    learn_count: Int,
    est_p: Int,
    n_rows: Int,
    leaf_cap: Int,
    mut fast_task_k: List[DeviceBuffer[DType.uint32]],
    mut fast_est_off: List[DeviceBuffer[DType.uint32]],
    mut fast_est_k: List[DeviceBuffer[DType.uint32]],
    mut fast_partials: List[DeviceBuffer[DType.float32]],
    mut fast_leaves: List[DeviceBuffer[DType.float32]],
    mut fast_est_view: List[DeviceBuffer[DType.float32]],
    mut fast_h_leaves: List[HostBuffer[DType.float32]],
) raises:
    """`ORDERED_BATCH_EST`, once the partitions exist: the task tables
    (fold `f`'s snapshot index in a learn permutation's partition; the
    estimation task's `[0, n_rows]` offsets and its snapshot index), the
    chunk partials, the leaves (task `lp * n_folds + f`, the estimation
    task last, `leaf_cap` each) with the estimation task's view, and its
    host readback. Each list gets its one entry."""
    var n_folds = len(folds)
    var n_tasks = learn_count * n_folds + 1
    var hk = ctx.enqueue_create_host_buffer[DType.uint32](n_folds)
    for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): snapshot index per fold for the launch table
        var est = folds[f].estimate_samples.right
        var k = -1
        for i in range(len(parts[0].bounds)):  # small-loop(bounds: fold prefixes, a handful): snapshot lookup by prefix
            if parts[0].bounds[i] == est:
                k = i
        if k < 0:
            raise Error("ordered fast: no snapshot at a fold's prefix")
        hk.unsafe_ptr().unsafe_store(f, UInt32(k))
    var dk = ctx.enqueue_create_buffer[DType.uint32](n_folds)
    ctx.enqueue_copy(dst_buf=dk, src_ptr=hk.unsafe_ptr())
    var ke = -1
    for i in range(len(parts[est_p].bounds)):  # small-loop(bounds: fold prefixes, a handful): snapshot lookup by prefix
        if parts[est_p].bounds[i] == n_rows:
            ke = i
    if ke < 0:
        raise Error("ordered fast: no snapshot at every row")
    var he = ctx.enqueue_create_host_buffer[DType.uint32](2)
    he.unsafe_ptr().unsafe_store(0, UInt32(0))
    he.unsafe_ptr().unsafe_store(1, UInt32(n_rows))
    var de = ctx.enqueue_create_buffer[DType.uint32](2)
    ctx.enqueue_copy(dst_buf=de, src_ptr=he.unsafe_ptr())
    var hke = ctx.enqueue_create_host_buffer[DType.uint32](1)
    hke.unsafe_ptr().unsafe_store(0, UInt32(ke))
    var dke = ctx.enqueue_create_buffer[DType.uint32](1)
    ctx.enqueue_copy(dst_buf=dke, src_ptr=hke.unsafe_ptr())
    ctx.synchronize()
    _ = hk^
    _ = he^
    _ = hke^
    fast_task_k.append(dk^)
    fast_est_off.append(de^)
    fast_est_k.append(dke^)
    fast_partials.append(
        arena.device[DType.float32](
            ctx, 3 * n_tasks * leaf_cap * ORDERED_BAT_CHUNKS
        )
    )
    # its own allocation, so the estimation task's view is a plain
    # sub-buffer (not a view of an arena view)
    var leaves = ctx.enqueue_create_buffer[DType.float32](n_tasks * leaf_cap)
    fast_est_view.append(
        leaves.create_sub_buffer[DType.float32](
            (n_tasks - 1) * leaf_cap, leaf_cap
        )
    )
    fast_leaves.append(leaves^)
    fast_h_leaves.append(ctx.enqueue_create_host_buffer[DType.float32](leaf_cap))


def _ord_fast_estimate_tree(
    ctx: DeviceContext,
    n_folds: Int,
    n_leaves: Int,
    leaf_cap: Int,
    total: Int,
    n_rows: Int,
    learn_count: Int,
    est_p: Int,
    mut dys: List[DeviceBuffer[DType.float32]],
    mut dws: List[DeviceBuffer[DType.float32]],
    mut dperms: List[DeviceBuffer[DType.uint32]],
    mut parts: List[_PermPartition],
    mut est_cursor: DeviceBuffer[DType.float32],
    mut bins: DeviceBuffer[DType.uint32],
    opts: OrderedBoostingOptions,
    mut fast_cat: List[DeviceBuffer[DType.float32]],
    mut fast_fold_off: List[DeviceBuffer[DType.uint32]],
    mut fast_task_k: List[DeviceBuffer[DType.uint32]],
    mut fast_est_off: List[DeviceBuffer[DType.uint32]],
    mut fast_est_k: List[DeviceBuffer[DType.uint32]],
    mut fast_partials: List[DeviceBuffer[DType.float32]],
    mut fast_leaves: List[DeviceBuffer[DType.float32]],
    mut fast_est_view: List[DeviceBuffer[DType.float32]],
    mut fast_h_leaves: List[HostBuffer[DType.float32]],
) raises:
    """Step 6 of a tree under `ORDERED_BATCH_EST`, enqueued: the reduce per
    cursor buffer (each learn permutation's folds, then the estimation
    task), the leaves, the apply per cursor buffer, and the estimation
    task's leaves to `fast_h_leaves[0]` (read after the learn-loss drain
    by `_ord_fast_take_leaves`)."""
    var n_tasks = learn_count * n_folds + 1
    var est_task = learn_count * n_folds
    for lp in range(learn_count):
        _launch_ord_bat_reduce(
            ctx, opts.objective, dys[lp], dws[lp], fast_cat[lp],
            fast_fold_off[0], fast_task_k[0], parts[lp], n_folds, n_leaves,
            leaf_cap, lp * n_folds, opts.kernel_alpha, opts.logloss_border,
            fast_partials[0],
        )
    _launch_ord_bat_reduce(
        ctx, opts.objective, dys[est_p], dws[est_p], est_cursor,
        fast_est_off[0], fast_est_k[0], parts[est_p], 1, n_leaves, leaf_cap,
        est_task, opts.kernel_alpha, opts.logloss_border, fast_partials[0],
    )
    var n = n_tasks * leaf_cap
    ctx.enqueue_function[_ord_bat_leaves_kernel](
        fast_partials[0].unsafe_ptr(), fast_leaves[0].unsafe_ptr(),
        Int32(n), Int32(leaf_cap), Int32(n_leaves), Int32(ORDERED_BAT_CHUNKS),
        opts.l2_leaf_reg,
        Int32(1) if opts.leaf_method == LEAF_ESTIMATION_GRADIENT else Int32(0),
        grid_dim=(_grid(n), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
    )
    # the model's rescale on the device, in place, over every task's leaves
    # BEFORE the applies: each cursor adds the rescaled leaves the model
    # stores (lane gbdt-leaf-body; was one rescale of the estimation task's
    # view after the applies, which fused it). The view below is a
    # sub-buffer of these leaves, so it is rescaled here too.
    enqueue_scale_in_place(ctx, fast_leaves[0], n, opts.learning_rate)
    for lp in range(learn_count):
        ctx.enqueue_function[_ord_bat_apply_kernel](
            dperms[lp].unsafe_ptr(), bins.unsafe_ptr(),
            fast_leaves[0].unsafe_ptr(), fast_cat[lp].unsafe_ptr(),
            fast_fold_off[0].unsafe_ptr(), Int32(n_folds), Int32(total),
            Int32(lp * n_folds), Int32(leaf_cap),
            grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
        )
    ctx.enqueue_function[_ord_bat_apply_kernel](
        dperms[est_p].unsafe_ptr(), bins.unsafe_ptr(),
        fast_leaves[0].unsafe_ptr(), est_cursor.unsafe_ptr(),
        fast_est_off[0].unsafe_ptr(), Int32(1), Int32(n_rows),
        Int32(est_task), Int32(leaf_cap),
        grid_dim=(_grid(n_rows), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
    )
    ctx.enqueue_copy(dst_buf=fast_h_leaves[0], src_buf=fast_est_view[0])


def _ord_fast_take_leaves(
    fast_h_leaves: List[HostBuffer[DType.float32]], n_leaves: Int
) -> List[Float32]:
    """The estimation task's RESCALED leaves (`leaf * learning_rate`, formed
    on the device), after the drain that ran the copy; one memcpy."""
    var out = List[Float32](unsafe_uninit_length=n_leaves)
    unsafe_memcpy(dest=out.unsafe_ptr(), src=fast_h_leaves[0].unsafe_ptr(), count=n_leaves)
    return out^


# ===========================================================================
# THE FIT
# ===========================================================================


def fit_ordered[
    # (lane w1074b) CatBoost's rsm below 1: every tree's structure search in
    # its instantiation that draws features a level
    # (`fit_oblivious_tree_structure_levels[True]`). `train` takes this
    # instantiation for a fit that draws; the `False` one is the fit as it
    # was.
    level_draws: Bool = False,
    # (lane w1089d) A TARGET OF SEVERAL DIMENSIONS (MultiRMSE; the module
    # note THE DIMENSIONS): `targets` holds `dim_count` dim-major planes, the
    # fold plan is laid once a dimension (fold `v` is fold `v % base_folds`
    # of dimension `v // base_folds`), each (permutation, fold, dimension)
    # has its cursor and its task, and a tree's leaf holds one value a
    # dimension. `opts.objective` is the ONE dimension's loss (RMSE). Every
    # statement it adds is under `comptime if dims`, so the `False` one is
    # the fit as it was.
    dims: Bool = False,
    # (lane w1089g) CatBoost's model_size_reg: every tree's structure search in
    # its instantiation that weighs the category statistics
    # (`fit_oblivious_tree_structure_levels_sized`), over the fit's one
    # `size_state`. The `False` one is the fit as it was.
    size_reg: Bool = False,
    # (lane w1089g) monotone constraints on symmetric trees, CatBoost's rule
    # (`greedy_subsets_searcher/isotonic_body.mojo`): every tree's search and
    # every task's leaves under the projection (`isotonic_fold_search.mojo`,
    # `leaves_estimation/isotonic_walk.mojo`), and the model shrink. Its
    # instantiation is `[True, False, True, True]`: the search draws and weighs
    # its levels too, at a share of 1 and at weights of 1 without the two
    # options. (lane w1089i) `[True, True, True, True]` is MultiRMSE's: the
    # laid folds are projected a pair at a time, so each dimension by its own
    # means, the leaves are the plain tasks' (`isotonic_body` rule 6), and
    # every dimension's cursors are shrunk. The one-output fit's tasks run one
    # after another, each to its own drain: the batched and the fused
    # estimates have no projected form.
    monotone: Bool = False,
](
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    mut cindex: DeviceBuffer[DType.uint32],
    # One compressed index per permutation when the fit has
    # permutation-dependent CTR columns (their per-permutation dataset,
    # `feature_parallel_dataset_builder.cpp:124-160`), `cindex` being the
    # estimation permutation's; one entry or none when no column depends on
    # the permutation, and then every permutation reads `cindex`.
    perm_cindexes: List[DeviceBuffer[DType.uint32]],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_estimators: Int,
    max_depth: Int,
    sm_count: Int,
    one_hot: List[Bool],
    opts: OrderedBoostingOptions,
    mut model: TAdditiveModel,
    mut trace: IdentityTrace,
    mut test: TestArm,
    od_type: Int,
    od_pvalue: Float64,
    od_wait: Int,
    # TREE CTRS (`max_ctr_complexity` above 1): the fit's `TreeCtrFit`, one
    # entry, or empty. With it every tree is searched by the fold
    # searcher's level driver; without it nothing below differs.
    mut tree_ctr: List[TreeCtrFit],
    # The fit's device plan, read once at the binding entry and handed to
    # the structure searcher.
    device_plan: DevicePlan = plan_for_single(),
    # (lane w1074b) CatBoost's rsm and the seed that keys its draws; read by
    # the `level_draws` instantiation only
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    # (lane w1089b) the share of the input features each tree draws, and the
    # input feature of every column (`split_feature_draw.mojo`, THE
    # ONCE-A-TREE DRAW OVER CATEGORICAL FEATURES; empty: a column is a
    # feature); below 1 by the `level_draws` instantiation only
    feature_fraction: Float64 = 1.0,
    feature_source: List[Int] = List[Int](),
    # (lane w1089d) the target's dimensions and each one's starting point
    # (`model.bias` and `bias_rest`, as float32); read by the `dims`
    # instantiation only
    dim_count: Int = 1,
    dim_starts: List[Float32] = List[Float32](),
    # (lane w1089g) the `size_reg` instantiation's one entry; empty and unread
    # otherwise
    var size_state: List[TModelSizeReg] = List[TModelSizeReg](),
    # (lane w1089g) the signs over the learner's columns; read by the
    # `monotone` instantiation only
    column_signs: List[Int32] = List[Int32](),
) raises -> OrderedFitOutput:
    """Train `n_estimators` oblivious trees by their GPU Ordered boosting
    (see the module docstring) into `model`. The learn loss after each tree
    is `-functionValue / rows` at the estimation cursor, the plain fit's
    convention. `targets` and `weights` are per ORIGINAL row (weights all
    ones without sample or class weights).

    THE HELD-OUT SET (`test.n_rows > 0`): their test cursor, started at the
    starting point (`dynamic_boosting.h:627-635`) and moved by the exported
    estimation model every iteration (`:423-430`), through the Plain fit's
    own `_apply_last_tree_to_test` and `_test_loss`, and the overfitting
    detector over the held-out curve, as the Plain loop feeds it."""
    if n_rows < 4:
        # `CB_ENSURE(queryCount >= 4 * devCount)` (`dynamic_boosting.h:200`)
        raise Error(
            "Error: pool has just " + String(n_rows) + " groups or docs,"
            " can't use #1 GPUs to learn on such small pool"
        )
    if n_estimators < 1 or max_depth < 1 or max_depth > 16:
        raise Error("ordered boosting needs iterations >= 1 and depth 1..16")
    if not (
        opts.score_function == SCORE_FUNCTION_COSINE
        or opts.score_function == SCORE_FUNCTION_NEWTON_COSINE
    ):
        raise Error(
            "Score function can't be used with ordered boosting;"
            " pass score_function='Cosine' or 'NewtonCosine'"
        )
    if opts.permutation_count < 1:
        raise Error("Permutation count should be positive")
    if not (opts.fold_len_multiplier > 1.0):
        raise Error("fold len multiplier should be greater than 1")
    var second_order = opts.score_function == SCORE_FUNCTION_NEWTON_COSINE

    # ---- CreateState --------------------------------------------------
    var perms = ordered_permutations(
        n_rows, opts.permutation_count, opts.permutation_block,
        opts.random_seed,
    )
    var perm_count = len(perms)
    var est_p = perm_count - 1
    var learn_count = est_p if est_p > 0 else 1
    # F ORD_SKIP_UNSEARCHED_PERM (trees_identical_switches.mojo): the tree
    # loop draws `learn_p = rng % (learn_count - 1)`, so the last learn
    # permutation is never searched on; nothing outside its own fold tasks
    # reads its cursors, so its tasks, its partition and its resident
    # buffers are skipped. -1 = none skipped (one learn permutation, the
    # switch off, or a traced run, which keeps every task's records).
    var skip_p = -1
    comptime if ORD_SKIP_UNSEARCHED_PERM:
        if learn_count > 1 and not trace.enabled:
            skip_p = learn_count - 1
    # PERMUTATION-DEPENDENT CTR COLUMNS (lane cat-ctr, 2026-11-21). A CTR
    # column's value at a row is computed from the rows before it in ONE
    # permutation, so each permutation has its own compressed index: the
    # structure is searched on the learn permutation's index, every
    # permutation's fold tasks read the tree's leaves computed from that
    # permutation's index (`dep_bins[p]`), and the estimation task reads
    # the estimation permutation's (`bins`). Without such a column
    # (`dep_on` False) nothing below differs from the fit over one index.
    if len(perm_cindexes) > 1 and len(perm_cindexes) != perm_count:
        raise Error(
            "ordered boosting: " + String(len(perm_cindexes))
            + " permutation indexes for " + String(perm_count)
            + " permutations"
        )
    var dep_on = perm_count > 1 and len(perm_cindexes) == perm_count
    var pidx = List[DeviceBuffer[DType.uint32]]()
    var dep_bins = List[DeviceBuffer[DType.uint32]]()
    if dep_on:
        # driver-loop: over the permutations
        for p in range(perm_count):
            pidx.append(perm_cindexes[p].copy())
            # one bins buffer per learn permutation, for the whole fit; the
            # estimation permutation's leaves are the tree's `bins`, and a
            # skipped permutation has no reader (one-cell placeholders keep
            # the list indexed by permutation)
            var cells = n_rows
            if p == est_p or p == skip_p:
                cells = 1
            dep_bins.append(ctx.enqueue_create_buffer[DType.uint32](cells))
    #: TREE CTRS: every permutation's index for the level driver's slot
    #: writes (`pidx`, or the one index the permutations share); empty
    #: without tree CTRs
    var tree_idx = List[DeviceBuffer[DType.uint32]]()
    if len(tree_ctr) > 0:
        if dep_on:
            # driver-loop: over the permutations
            for p in range(perm_count):
                tree_idx.append(pidx[p].copy())
        else:
            if len(tree_ctr[0].dirty_persist) != 1 or (
                perm_count > 1 and tree_ctr[0].has_borders
            ):
                # a Borders combination is a statistic of the rows before
                # each row in ONE permutation: it needs an index per
                # permutation, which `train` builds whenever a simple CTR
                # column depends on the permutation
                raise Error(
                    "ordered boosting: a tree-CTR fit over one shared index"
                    " takes FeatureFreq combinations only"
                )
            tree_idx.append(cindex.copy())
    # the learn permutations the structure can be searched on (the tree
    # loop's draw range): only they need the derivative inputs below
    var searchable = learn_count - 1 if learn_count > 1 else 1
    var folds = ordered_folds(n_rows, opts.fold_len_multiplier, opts.min_fold_size)
    #: the fold plan's own folds; `folds` holds them once a dimension under
    #: `dims` (THE DIMENSIONS), and is the plan itself otherwise
    var base_folds = len(folds)
    comptime if dims:
        if (
            dim_count < 2 or len(dim_starts) != dim_count
            or len(targets) < dim_count * n_rows
            or opts.objective != OBJECTIVE_RMSE
        ):
            raise Error(
                "fit_ordered: the instantiation of a target of several"
                " dimensions was taken for another fit (an internal"
                " bookkeeping fault; please report it)"
            )
        for d in range(1, dim_count):  # driver-loop: over the target's dimensions, the fold plan once each
            for f in range(base_folds):
                var again = folds[f]
                folds.append(again)
    var n_folds = len(folds)
    # THE FIT'S ARENA (`gbdt/gpu_util/arena.mojo`): the long-lived per-fold
    # and per-task buffers below are carved from a few parents, because on
    # Metal every live allocation is bound to every launch
    var arena = BufferArena()
    var dperms = List[DeviceBuffer[DType.uint32]]()
    for p in range(perm_count):
        var h = ctx.enqueue_create_host_buffer[DType.uint32](n_rows)
        for i in range(n_rows):
            h.unsafe_ptr().unsafe_store(i, perms[p][i])
        var d = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr())
        ctx.synchronize()
        _ = h^
        dperms.append(d^)

    # the concatenated fold layout: fold f at [offsets[f], + R_f), its learn
    # slice first; `quality` marks the quality slices
    var offsets = List[Int]()
    var total = 0
    for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): fold offsets in the concatenated layout
        offsets.append(total)
        total += folds[f].quality_evaluate_samples.right
    # lane cpu3-gbdt-a: the mask on the device, two fills per fold (the
    # learn slice 0, the quality slice 1) instead of a host walk over every
    # position and an upload
    var quality = ctx.enqueue_create_buffer[DType.uint32](total)
    for f in range(n_folds):
        var left = folds[f].estimate_samples.right
        var right = folds[f].quality_evaluate_samples.right
        if left > 0:
            var learn_part = quality.create_sub_buffer[DType.uint32](
                offsets[f], left
            )
            enqueue_fill(ctx, learn_part, UInt32(0))
        if right > left:
            var quality_part = quality.create_sub_buffer[DType.uint32](
                offsets[f] + left, right - left
            )
            enqueue_fill(ctx, quality_part, UInt32(1))

    # cursors: [learn permutation][fold], each over [0, R_f); the
    # estimation cursor over every row in the estimation permutation's order
    var cursors = List[List[DeviceBuffer[DType.float32]]]()
    # C IDN_ORD_CAT_PLANES: per learn permutation (index lp; empty for a
    # skipped one -- always the last, so lp indexes it), the concatenated cursor parent, and per
    # SEARCHABLE permutation its own-order targets and weights in the same
    # concatenated layout; the derivative scratch over `total`
    var cat_cursors = List[DeviceBuffer[DType.float32]]()
    var cat_y = List[DeviceBuffer[DType.float32]]()
    var cat_w = List[DeviceBuffer[DType.float32]]()
    # the Apple FAST state (see the section above): empty lists unless a
    # switch is on, one entry each when it is
    var fast_cat = List[DeviceBuffer[DType.float32]]()
    var fast_fold_off = List[DeviceBuffer[DType.uint32]]()
    var fast_task_k = List[DeviceBuffer[DType.uint32]]()
    var fast_est_off = List[DeviceBuffer[DType.uint32]]()
    var fast_est_k = List[DeviceBuffer[DType.uint32]]()
    var fast_partials = List[DeviceBuffer[DType.float32]]()
    var fast_leaves = List[DeviceBuffer[DType.float32]]()
    var fast_est_view = List[DeviceBuffer[DType.float32]]()
    var fast_h_leaves = List[HostBuffer[DType.float32]]()
    # the Apple FAST Ordered bundle (`ORD_ALL`, ordered_fast_switches.mojo):
    # on whenever compiled in (any width since 2026-10-04; the old width
    # gate is MOJOLEARN_LEGACY_NARROW_ORD_ALL, default off). One
    # entry each when `ord_wide`, empty otherwise. `fast_part_off`: the
    # fold layout's partition starts plus `total` for the searcher's
    # one-launch fold bins. `fast_obs`: the searcher's per-level
    # observation scratch; `fast_planes`: the two search planes and the
    # score-noise partials; `fast_bins`: the tree's bins -- allocated once
    # and rewritten every tree.
    var ord_wide = ord_all_on(len(layout.features))
    var fast_part_off = List[DeviceBuffer[DType.uint32]]()
    var fast_obs = List[DeviceBuffer[DType.uint32]]()
    var fast_planes = List[DeviceBuffer[DType.float32]]()
    var fast_bins = List[DeviceBuffer[DType.uint32]]()
    # C IDN_ORD_CAT_PLANES reuses the same start table for the searcher's
    # one-launch fold bins on the IDENTICAL path (`ord_wide` stays False)
    if ord_wide or IDN_ORD_CAT_PLANES:
        var fl = plan_fold_layout(fold_tasks_from_folds(folds))
        var n_parts = len(fl.parts)
        var hp = ctx.enqueue_create_host_buffer[DType.uint32](n_parts + 1)
        for p in range(n_parts):
            hp.unsafe_ptr().unsafe_store(p, fl.parts[p].offset)
        hp.unsafe_ptr().unsafe_store(n_parts, UInt32(fl.total_indices))
        var dp = ctx.enqueue_create_buffer[DType.uint32](n_parts + 1)
        ctx.enqueue_copy(dst_buf=dp, src_ptr=hp.unsafe_ptr())
        ctx.synchronize()
        _ = hp^
        fast_part_off.append(dp^)
    if ord_wide:
        fast_obs.append(ctx.enqueue_create_buffer[DType.uint32](total))
        fast_planes.append(ctx.enqueue_create_buffer[DType.float32](total))
        fast_planes.append(ctx.enqueue_create_buffer[DType.float32](total))
        fast_planes.append(
            ctx.enqueue_create_buffer[DType.float32](3 * REDUCE_LANES_BLOCK)
        )
        fast_bins.append(ctx.enqueue_create_buffer[DType.uint32](n_rows))
    # the per-fit buffers: [sw, sg, noise partials, noise terms, draws,
    # |planes|, magnitudes] and the bins, once per fit (off the wide path)
    var keep_f32 = List[DeviceBuffer[DType.float32]]()
    var keep_bins = List[DeviceBuffer[DType.uint32]]()
    if not ord_wide:
        keep_f32.append(ctx.enqueue_create_buffer[DType.float32](total))
        keep_f32.append(ctx.enqueue_create_buffer[DType.float32](total))
        keep_f32.append(
            ctx.enqueue_create_buffer[DType.float32](3 * REDUCE_LANES_BLOCK)
        )
        keep_f32.append(ctx.enqueue_create_buffer[DType.float32](total))
        keep_f32.append(ctx.enqueue_create_buffer[DType.float32](total))
        keep_f32.append(ctx.enqueue_create_buffer[DType.float32](2 * total))
        keep_f32.append(ctx.enqueue_create_buffer[DType.float32](2))
        keep_bins.append(ctx.enqueue_create_buffer[DType.uint32](n_rows))
    var keep_on = len(keep_bins) > 0
    comptime if ORDERED_CAT_CURSORS:
        _ord_fast_init_cursors(
            ctx, offsets, total, folds, learn_count, opts.start_value,
            cursors, fast_cat, fast_fold_off,
        )
    else:
        for lp in range(learn_count):
            var per = List[DeviceBuffer[DType.float32]]()
            if lp == skip_p:
                # F: one-cell placeholders; no task of this permutation runs
                for _ in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): placeholder views
                    per.append(arena.device[DType.float32](ctx, 1))
                cursors.append(per^)
                continue
            comptime if IDN_ORD_CAT_PLANES:
                # C: every fold's cursor in ONE buffer at the concatenated
                # fold offsets, the per-fold buffers are views of it (the
                # tasks read and write them as before); the derivatives
                # read the whole buffer in one launch
                var cat = ctx.enqueue_create_buffer[DType.float32](total)
                enqueue_fill(ctx, cat, opts.start_value)
                for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): sub-buffer views per fold
                    per.append(
                        cat.create_sub_buffer[DType.float32](
                            offsets[f], folds[f].quality_evaluate_samples.right
                        )
                    )
                cat_cursors.append(cat^)
            else:
                for f in range(n_folds):
                    var c = arena.device[DType.float32](
                        ctx, folds[f].quality_evaluate_samples.right
                    )
                    enqueue_fill(ctx, c, opts.start_value)
                    per.append(c^)
            cursors.append(per^)
    var est_cursor = ctx.enqueue_create_buffer[DType.float32](n_rows)
    enqueue_fill(ctx, est_cursor, opts.start_value)
    # (lane w1089d) THE DIMENSIONS: each fold cursor at its dimension's
    # starting point, one estimation cursor and one copy of the target in the
    # estimation permutation's order a dimension, and the target's planes as
    # views (`dim_y[d]`: dimension d in row order). Empty lists otherwise.
    var est_cursors = List[DeviceBuffer[DType.float32]]()
    var est_ys = List[DeviceBuffer[DType.float32]]()
    var dim_y = List[DeviceBuffer[DType.float32]]()
    comptime if dims:
        for lp in range(learn_count):  # driver-loop: over the learn permutations and the laid folds, once per fit
            if lp == skip_p:
                continue
            for v in range(n_folds):
                var fold_cursor = cursors[lp][v].copy()
                enqueue_fill(ctx, fold_cursor, dim_starts[v // base_folds])
        for d in range(dim_count):  # driver-loop: over the target's dimensions, once per fit
            var one_cursor = ctx.enqueue_create_buffer[DType.float32](n_rows)
            enqueue_fill(ctx, one_cursor, dim_starts[d])
            est_cursors.append(one_cursor^)
            dim_y.append(targets.create_sub_buffer[DType.float32](d * n_rows, n_rows))
            var one_y = ctx.enqueue_create_buffer[DType.float32](n_rows)
            ctx.enqueue_function[_ord_gather_kernel](
                dim_y[d].unsafe_ptr(), dperms[est_p].unsafe_ptr(), one_y.unsafe_ptr(),
                Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
                block_dim=(ORDERED_BLOCK, 1, 1),
            )
            est_ys.append(one_y^)

    # the estimation permutation's targets and weights, for the learn loss
    var est_y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var est_w = ctx.enqueue_create_buffer[DType.float32](n_rows)
    ctx.enqueue_function[_ord_gather_kernel](
        targets.unsafe_ptr(), dperms[est_p].unsafe_ptr(), est_y.unsafe_ptr(),
        Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
        block_dim=(ORDERED_BLOCK, 1, 1),
    )
    ctx.enqueue_function[_ord_gather_kernel](
        weights.unsafe_ptr(), dperms[est_p].unsafe_ptr(), est_w.unsafe_ptr(),
        Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
        block_dim=(ORDERED_BLOCK, 1, 1),
    )

    # every permutation's targets and weights in its own order, ONCE for the
    # fit: the fold derivatives read prefixes of the learn permutation's, the
    # batched estimation's stage-in reads them through its partition
    var dys = List[DeviceBuffer[DType.float32]]()
    var dws = List[DeviceBuffer[DType.float32]]()
    for p in range(perm_count):
        if p == skip_p:
            # F: never read (only this permutation's skipped tasks would)
            dys.append(arena.device[DType.float32](ctx, 1))
            dws.append(arena.device[DType.float32](ctx, 1))
            continue
        var dy = arena.device[DType.float32](ctx, n_rows)
        var dw = arena.device[DType.float32](ctx, n_rows)
        ctx.enqueue_function[_ord_gather_kernel](
            targets.unsafe_ptr(), dperms[p].unsafe_ptr(), dy.unsafe_ptr(),
            Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        ctx.enqueue_function[_ord_gather_kernel](
            weights.unsafe_ptr(), dperms[p].unsafe_ptr(), dw.unsafe_ptr(),
            Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        dys.append(dy^)
        dws.append(dw^)
    # (lane w1089d) THE DIMENSIONS: every permutation's copy of each
    # dimension's target in its own order (`dyd[p][d]`; `dys[p]` is dimension
    # 0's and is not read under `dims`); empty otherwise
    var dyd = List[List[DeviceBuffer[DType.float32]]]()
    comptime if dims:
        for p in range(perm_count):  # driver-loop: over the permutations and dimensions, once per fit
            var per_dim = List[DeviceBuffer[DType.float32]]()
            for d in range(dim_count):
                if p == skip_p:
                    per_dim.append(arena.device[DType.float32](ctx, 1))
                    continue
                var dyp = arena.device[DType.float32](ctx, n_rows)
                ctx.enqueue_function[_ord_gather_kernel](
                    dim_y[d].unsafe_ptr(), dperms[p].unsafe_ptr(), dyp.unsafe_ptr(),
                    Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
                    block_dim=(ORDERED_BLOCK, 1, 1),
                )
                per_dim.append(dyp^)
            dyd.append(per_dim^)
    comptime if IDN_ORD_CAT_PLANES:
        # C: each searchable learn permutation's targets and weights in the
        # concatenated fold layout, ONCE for the fit: position
        # offsets[f] + i holds row i of the permutation's own order, the
        # operand the per-fold launch read at prefix index i
        for lp in range(searchable):  # small-loop(searchable: learn permutations, a handful): once-per-fit layout copies
            var yc = ctx.enqueue_create_buffer[DType.float32](total)
            var wc = ctx.enqueue_create_buffer[DType.float32](total)
            for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): once-per-fit fold slices
                var r = folds[f].quality_evaluate_samples.right
                comptime if dims:
                    # (lane w1089d) a laid fold reads its dimension's target
                    ctx.enqueue_function[_ord_copy_into_kernel](
                        dyd[lp][f // base_folds].unsafe_ptr(), yc.unsafe_ptr(), Int32(r),
                        Int32(offsets[f]), grid_dim=(_grid(r), 1, 1),
                        block_dim=(ORDERED_BLOCK, 1, 1),
                    )
                else:
                    ctx.enqueue_function[_ord_copy_into_kernel](
                        dys[lp].unsafe_ptr(), yc.unsafe_ptr(), Int32(r),
                        Int32(offsets[f]), grid_dim=(_grid(r), 1, 1),
                        block_dim=(ORDERED_BLOCK, 1, 1),
                    )
                ctx.enqueue_function[_ord_copy_into_kernel](
                    dws[lp].unsafe_ptr(), wc.unsafe_ptr(), Int32(r),
                    Int32(offsets[f]), grid_dim=(_grid(r), 1, 1),
                    block_dim=(ORDERED_BLOCK, 1, 1),
                )
            cat_y.append(yc^)
            cat_w.append(wc^)

    var bootstrap_on = opts.bootstrap_kind >= 0
    var boot_seeds: DeviceBuffer[DType.uint64]
    if bootstrap_on:
        boot_seeds = create_bootstrap_seeds(
            ctx, opts.random_seed ^ ORDERED_BOOTSTRAP_SALT
        )
    else:
        boot_seeds = ctx.enqueue_create_buffer[DType.uint64](1)
    var boot_mags = ctx.enqueue_create_buffer[DType.float32](
        2 * bootstrap_grid_blocks(total)
    )
    var rng = TRandom(opts.random_seed ^ ORDERED_STREAM_SALT)
    # the fold derivatives' gathers and planes, one set per fold for the
    # whole fit: every cell is rewritten each tree before it is read, and
    # the fit's queue orders a tree's rewrite after the last tree's reads,
    # so the per-fold drain that used to free them is gone (it was a drain
    # per fold per tree, nine a tree below 500 rows)
    var der_stats = List[DeviceBuffer[DType.float32]]()
    var der_part = List[DeviceBuffer[DType.float32]]()
    comptime if IDN_ORD_CAT_PLANES:
        # C: one scratch over the concatenated layout (`2 * total` stats,
        # the kernel's planar [weights | weighted targets] layout) and its
        # block partials (unread: compute_fv = 0)
        der_stats.append(ctx.enqueue_create_buffer[DType.float32](2 * total))
        der_part.append(
            ctx.enqueue_create_buffer[DType.float32](
                (total + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
            )
        )
    else:
        for f in range(n_folds):
            var r = folds[f].quality_evaluate_samples.right
            der_stats.append(arena.device[DType.float32](ctx, 2 * r))
            der_part.append(
                arena.device[DType.float32](
                    ctx, (r + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
                )
            )
    var pool = List[PointwiseTreeWorkspace]()
    # ONE ESTIMATION WORKSPACE PER ESTIMATE SIZE, not one for the fit.
    # `_estimate_and_apply`'s pool of one (DEVIATION 1890) is keyed on
    # the task's row count, and an Ordered tree runs tasks at every fold's
    # prefix length and then at `n_rows`, so a single pool rebuilt its
    # buffers (and dropped its oracle scratch) on EVERY task -- measured
    # as most of an Ordered tree's wall at 320 rows. Slot `f` serves fold
    # `f`'s tasks (the same size for every learn permutation, and under
    # the whole-fold fault arm too) and slot `n_folds` the estimation task, so
    # each slot sees one key for the whole fit: exactly the reuse the
    # Plain fit already makes of its one slot, under the same contract
    # (every cell a task reads is written by that task's gathers; the
    # previous task's consumers drained at its tail).
    # the unbatched tasks' leaf-table staging (`_PermPartition.
    # task_partition`): every task drains at its tail, so one pair serves
    # them all
    var task_htab = ctx.enqueue_create_host_buffer[DType.uint32](
        3 * (1 << max_depth)
    )
    var task_dtab = ctx.enqueue_create_buffer[DType.uint32](
        3 * (1 << max_depth)
    )
    var est_pools = List[List[TEstimationWorkspace]]()
    #
    # THE BATCHED ESTIMATION (`estimate_can_batch`: a single-dimensional
    # pointwise loss under the Newton or Gradient walker, which every
    # default Ordered fit is). Each task's only drains were its estimator's
    # (the oracle's weight fold, one readback per walker evaluation, the
    # estimator's tail) and its own tail; the tasks of a tree are
    # independent -- each reads the tree's bins and its OWN cursor and
    # writes only that cursor -- so the tree now enqueues every task up to
    # its first readback, then walks every task in LOCK STEP (one drain per
    # round, `estimate_advance`), finishes them in task order (the same
    # trace records in the same order), and drains once more: at the
    # default four permutations, (walker rounds + 1) drains for the tree's
    # 28 tasks instead of several per task. Each task's oracle calls run in
    # the order its own walk makes them, on its own buffers. It needs one
    # workspace and one partition staging per TASK (slot `lp * n_folds +
    # f`, the estimation task last), since all of them are in flight
    # together.
    var batch = estimate_can_batch(
        opts.objective, opts.leaf_method, opts.leaf_iterations
    )
    # the batched estimation (`_ord_fast_estimate_tree`): the batchable tasks, no
    # per-task trace records wanted
    var fast_on = False
    comptime if ORDERED_BATCH_EST:
        # The fused task kernel below implements exactly one Newton/Gradient
        # step. estimate_can_batch also admits multi-iteration walkers, so
        # its predicate alone must not select the one-step implementation.
        # Preserve every requested iteration via the existing batched walker
        # when the count exceeds one. Found while wiring G11/G12; source-only
        # repair, uncompiled/unverified/unmeasured.
        # The fused task kernel applies ONE bins buffer to every
        # permutation's cursors, so a fit with permutation-dependent CTR
        # columns takes the batched walker below it.
        fast_on = (
            batch and opts.leaf_iterations == 1 and not trace.enabled
            and not dep_on
        )
    comptime if monotone and not dims:
        # (lane w1089g) every task its own projected walk (the leaves of a
        # target of several dimensions are not projected: the plain tasks)
        batch = False
        fast_on = False
    var n_slots = learn_count * n_folds + 1 if batch else n_folds + 1
    comptime if dims:
        # (lane w1089d) no fused one-step task (it reads one target a
        # permutation), and one estimation task a dimension: `dim_count` of
        # them in flight together under the batched walk
        fast_on = False
        if batch:
            n_slots += dim_count - 1
    for _ in range(n_slots):  # small-loop(n_slots: estimation tasks, permutations times folds): empty workspace lists per task
        est_pools.append(List[TEstimationWorkspace]())
    var slots = List[_OrderedSlot]()
    if batch and not fast_on:
        for lp in range(learn_count):
            for f in range(n_folds):
                if lp == skip_p:
                    # F: a one-cell slot keeps the slot index; never used
                    slots.append(_OrderedSlot(ctx, arena, 1, 1))
                    continue
                var est = folds[f].estimate_samples.right
                slots.append(_OrderedSlot(ctx, arena, est, 1 << max_depth))
        slots.append(_OrderedSlot(ctx, arena, n_rows, 1 << max_depth))
        comptime if dims:
            for _ in range(1, dim_count):  # driver-loop: over the dimensions past the first, their estimation tasks' slots
                slots.append(_OrderedSlot(ctx, arena, n_rows, 1 << max_depth))
    # the tasks' partitions, one per permutation a task reads
    # (`_PermPartition`): the learn permutations at every fold's estimate
    # prefix, and the estimation permutation at every row. With one
    # permutation the two are the same list and one partition serves both.
    # The batched and the unbatched estimation both read them.
    var parts = List[_PermPartition]()
    for p in range(perm_count):
        if p == skip_p:
            # F: a one-row partition keeps the index; never sorted
            parts.append(_PermPartition(ctx, arena, [1], 1))
            continue
        var bounds = List[Int]()
        if p < learn_count:
            for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): fold prefixes per permutation
                var est = folds[f].estimate_samples.right
                bounds.append(est)
        if p == est_p:
            bounds.append(n_rows)
        parts.append(
            _PermPartition(ctx, arena, bounds^, 1 << max_depth)
        )
    comptime if ORDERED_BATCH_EST:
        if fast_on:
            _ord_fast_init_tasks(
                ctx, arena, folds, parts, learn_count, est_p, n_rows,
                1 << max_depth, fast_task_k, fast_est_off, fast_est_k,
                fast_partials, fast_leaves, fast_est_view, fast_h_leaves,
            )
    var part_counts = arena.device[DType.uint32](ctx, ORDERED_PART_CELLS)
    var part_prefix = arena.device[DType.uint32](ctx, ORDERED_PART_CELLS)
    var losses = List[Float64]()
    var fv_blocks = (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    var fv_part = ctx.enqueue_create_buffer[DType.float32](fv_blocks)
    var fv = ctx.enqueue_create_buffer[DType.float32](1)
    var h_fv = ctx.enqueue_create_host_buffer[DType.float32](1)
    var dummy_mag = ctx.enqueue_create_buffer[DType.float32](2)
    var d_sums = ctx.enqueue_create_buffer[DType.float32](3)
    var h_sums = ctx.enqueue_create_host_buffer[DType.float32](3)
    # IDN_ORD_STD_SCALE_DEVICE: the unfused noise sum, and the device's
    # (std dev, scale) pair with its readback
    var d_s2 = ctx.enqueue_create_buffer[DType.float32](1)
    var d_ss = ctx.enqueue_create_buffer[DType.float32](2)
    var h_ss = ctx.enqueue_create_host_buffer[DType.float32](2)
    var loss_stats = ctx.enqueue_create_buffer[DType.float32](2 * n_rows)
    var has_test = test.n_rows > 0
    if has_test:
        comptime if dims:
            # (lane w1089d) each plane of the held-out cursor at its
            # dimension's starting point
            for d in range(dim_count):  # driver-loop: over the target's dimensions, once per fit
                var t_plane = test.cursor.create_sub_buffer[DType.float32](d * test.n_rows, test.n_rows)
                enqueue_fill(ctx, t_plane, dim_starts[d])
        else:
            enqueue_fill(ctx, test.cursor, opts.start_value)
    var detector = make_overfitting_detector(
        od_type, False, od_pvalue, od_wait, has_test
    )
    var test_losses = List[Float64]()
    var stopped_early = False
    ctx.synchronize()
    # `MOJOLEARN_STAGE_TIMES=1`: the per-stage triage table (drains per
    # stage, NOT a benchmark); one Bool test per stage when unset
    var times = StageTimes()
    # the structure search's own per-level table rides the same clock only
    # when it is on; otherwise the searcher gets a disabled one
    var est_times = StageTimes()
    var walker_times = StageTimes()

    # `fit_loop_` (lane ab-loop-mode): the clock read once immediately
    # before the first round's first launch; the loop's own drain after its
    # last round ends it (no drain added). One learn loss per round.
    # `feature_fraction` below 1: the once-a-tree draw's own stream (the
    # Plain loop's) over the layout's fold counts. The fold search keeps the
    # fit's layout: the columns a tree left out are no candidates of its
    # levels, in the tables each tree stages already
    var feature_random = TRandom(opts.random_seed ^ UInt64(0x4645415455524553))
    var layout_folds = List[Int]()
    comptime if level_draws:
        if feature_fraction < 1:
            for f in range(len(layout.features)):  # small-loop(features: the layout's fold counts, once per fit)
                layout_folds.append(Int(layout.features[f].folds))
    else:
        if feature_fraction < 1:
            raise Error(
                "fit_ordered: feature_fraction below 1 runs the instantiation"
                " that draws features a level (an internal bookkeeping fault;"
                " please report it)"
            )
    # (lane w1089g) model_size_reg: the weights' tables on the device, and the
    # state with them or, with feature combinations, with the fit's tree-CTR
    # state, which marks a combination's use. Once per such a fit; empty for
    # every other one
    var sized = List[TSizedSearch]()
    # (lane w1089g) monotone constraints: the search's signs and scratch, the
    # leaf estimates' order and scratch, and the model shrink's factor. One
    # entry each in the `monotone` instantiation, empty and unread otherwise
    var iso_fold = List[TIsoFoldSearch]()
    var iso_fit = List[TIsotonicWorkspace]()
    var iso_shrink = Float32(1.0)
    comptime if monotone:
        if len(column_signs) != len(layout.features):
            raise Error(
                "fit_ordered: the instantiation of monotone constraints on"
                " symmetric trees was taken for another fit (an internal"
                " bookkeeping fault; please report it)"
            )
        iso_fold.append(TIsoFoldSearch(ctx, column_signs, max_depth))
        comptime if not dims:
            # (its search scratch is not read here: the least of it)
            iso_fit.append(TIsotonicWorkspace(ctx, column_signs, max_depth, 1, 1))
        iso_shrink = Float32(iso_model_shrink(opts.learning_rate))
        if len(size_state) == 0:
            size_state.append(no_model_size_reg(len(layout.features)))
    comptime if size_reg:
        if len(size_state) != 1:
            raise Error(
                "fit_ordered: the instantiation of model_size_reg was taken for"
                " another fit (an internal bookkeeping fault; please report it)"
            )
        sized.append(
            TSizedSearch(ctx, size_state[0].copy(), max_depth, len(tree_ctr) == 0)
        )
        if len(tree_ctr) > 0:
            tree_ctr[0].take_size_state(ctx, size_state.pop())
    var fit_loop_t0 = fit_loop_start()
    # lane loop-calls: the 2-word magnitude readback buffer is allocated once per fit
    # (first use) and reused by every tree's drain; before, a pinned host buffer per tree.
    var mags_host = Optional[HostBuffer[DType.float32]]()
    # (lane w1089d) THE DIMENSIONS: each dimension's estimation leaves of the
    # tree in hand, and the learn loss's one word a dimension with its
    # readback; the held-out loss's scratch. One set for the fit, written by
    # the `dims` instantiation only (empty and unread otherwise).
    var dim_leaves = List[List[Float32]]()
    var dim_fv = List[DeviceBuffer[DType.float32]]()
    var dim_h_fv = List[HostBuffer[DType.float32]]()
    var dim_test = List[DeviceBuffer[DType.float32]]()
    comptime if dims:
        dim_fv.append(ctx.enqueue_create_buffer[DType.float32](2 * dim_count))
        dim_h_fv.append(ctx.enqueue_create_host_buffer[DType.float32](2 * dim_count))
        if has_test:
            # the held-out loss's stats and block partials, a dimension at a
            # time (`launch_approximate`'s, at the held-out rows)
            dim_test.append(ctx.enqueue_create_buffer[DType.float32](2 * test.n_rows))
            dim_test.append(
                ctx.enqueue_create_buffer[DType.float32](
                    (test.n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
                )
            )
    for iteration in range(n_estimators):
        var tag = String("ordered.") + String(iteration)
        comptime if monotone:
            # (lane w1089g) CatBoost's model shrink (`isotonic_body` rule 5):
            # before every iteration after the first every running prediction
            # takes the fit's factor, one launch each behind the last tree's
            # apply; the stored leaves and the start take theirs once, by
            # `train`
            if iteration > 0:
                for lp in range(learn_count):  # driver-loop: over the learn permutations and folds (one cursor each)
                    if lp == skip_p:
                        continue
                    for f in range(n_folds):
                        _launch_iso_shrink(
                            ctx, cursors[lp][f], folds[f].quality_evaluate_samples.right, iso_shrink
                        )
                comptime if dims:
                    # (lane w1089i) every dimension's running predictions
                    # (`isotonic_body` rule 6); the held-out cursor holds its
                    # planes one after another
                    for d in range(dim_count):  # driver-loop: over the target's dimensions (one cursor each)
                        _launch_iso_shrink(ctx, est_cursors[d], n_rows, iso_shrink)
                    if has_test:
                        _launch_iso_shrink(ctx, test.cursor, dim_count * test.n_rows, iso_shrink)
                else:
                    _launch_iso_shrink(ctx, est_cursor, n_rows, iso_shrink)
                    if has_test:
                        _launch_iso_shrink(ctx, test.cursor, test.n_rows, iso_shrink)
        # 1. the learn permutation the structure is searched on
        var learn_p = 0
        if learn_count > 1:
            learn_p = Int(rng.next_uniform_l() % UInt64(learn_count - 1))
        var tree_seed = rng.next_uniform_l()

        # 2. the fold derivatives, concatenated
        times.begin(ctx)
        var sw: DeviceBuffer[DType.float32]
        var sg: DeviceBuffer[DType.float32]
        if ord_wide:
            # the fit's planes, every cell rewritten below before the
            # searcher reads it; the queue orders the last tree's reads
            # first
            sw = fast_planes[0].copy()
            sg = fast_planes[1].copy()
        elif keep_on:
            sw = keep_f32[0].copy()
            sg = keep_f32[1].copy()
        else:
            sw = ctx.enqueue_create_buffer[DType.float32](total)
            sg = ctx.enqueue_create_buffer[DType.float32](total)
        var cat_done = False
        comptime if IDN_ORD_CAT_PLANES:
            # C: the fold derivatives of every fold in ONE launch over the
            # concatenated layout (position offsets[f] + i is fold f's
            # prefix row i: the same targets, weights and cursor cell the
            # per-fold launch read), then ONE scatter of the two planes
            ref cs = der_stats[0]
            ref cp = der_part[0]
            var cblocks = (total + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
            if second_order:
                launch_approximate[False, True](
                    ctx, opts.objective, cat_y[learn_p], cat_w[learn_p],
                    Int32(total), cat_cursors[learn_p], Int32(1),
                    opts.kernel_alpha, opts.logloss_border, cs, cp, Int32(0),
                    dummy_mag, Int32(0), cblocks,
                )
            else:
                launch_approximate[False](
                    ctx, opts.objective, cat_y[learn_p], cat_w[learn_p],
                    Int32(total), cat_cursors[learn_p], Int32(1),
                    opts.kernel_alpha, opts.logloss_border, cs, cp, Int32(0),
                    dummy_mag, Int32(0), cblocks,
                )
            ctx.enqueue_function[_ord_scatter_planes_kernel](
                cs.unsafe_ptr(), sw.unsafe_ptr(), sg.unsafe_ptr(),
                Int32(total), Int32(0), grid_dim=(_grid(total), 1, 1),
                block_dim=(ORDERED_BLOCK, 1, 1),
            )
            cat_done = True
        comptime if dims:
            if not cat_done:
                # (lane w1089d) THE DIMENSIONS: the loop below, a laid fold
                # reading its dimension's target (`dyd`); the statements are
                # that loop's
                for f in range(n_folds):  # driver-loop: over the laid folds, a launch pair each
                    var r = folds[f].quality_evaluate_samples.right
                    ref gy = dyd[learn_p][f // base_folds]
                    ref gw = dws[learn_p]
                    ref stats = der_stats[f]
                    ref part = der_part[f]
                    var blocks = (r + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
                    if second_order:
                        launch_approximate[False, True](
                            ctx, opts.objective, gy, gw, Int32(r),
                            cursors[learn_p][f], Int32(1), opts.kernel_alpha,
                            opts.logloss_border, stats, part, Int32(0),
                            dummy_mag, Int32(0), blocks,
                        )
                    else:
                        launch_approximate[False](
                            ctx, opts.objective, gy, gw, Int32(r),
                            cursors[learn_p][f], Int32(1), opts.kernel_alpha,
                            opts.logloss_border, stats, part, Int32(0),
                            dummy_mag, Int32(0), blocks,
                        )
                    ctx.enqueue_function[_ord_scatter_planes_kernel](
                        stats.unsafe_ptr(), sw.unsafe_ptr(), sg.unsafe_ptr(),
                        Int32(r), Int32(offsets[f]), grid_dim=(_grid(r), 1, 1),
                        block_dim=(ORDERED_BLOCK, 1, 1),
                    )
                cat_done = True
        if not cat_done:
            for f in range(n_folds):
                var r = folds[f].quality_evaluate_samples.right
                # the prefix [0, r) of the learn permutation's own-order copies
                ref gy = dys[learn_p]
                ref gw = dws[learn_p]
                ref stats = der_stats[f]
                ref part = der_part[f]
                var blocks = (r + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
                if second_order:
                    launch_approximate[False, True](
                        ctx, opts.objective, gy, gw, Int32(r),
                        cursors[learn_p][f], Int32(1), opts.kernel_alpha,
                        opts.logloss_border, stats, part, Int32(0),
                        dummy_mag, Int32(0), blocks,
                    )
                else:
                    launch_approximate[False](
                        ctx, opts.objective, gy, gw, Int32(r),
                        cursors[learn_p][f], Int32(1), opts.kernel_alpha,
                        opts.logloss_border, stats, part, Int32(0),
                        dummy_mag, Int32(0), blocks,
                    )
                ctx.enqueue_function[_ord_scatter_planes_kernel](
                    stats.unsafe_ptr(), sw.unsafe_ptr(), sg.unsafe_ptr(),
                    Int32(r), Int32(offsets[f]), grid_dim=(_grid(r), 1, 1),
                    block_dim=(ORDERED_BLOCK, 1, 1),
                )

        times.end(ctx, "ord.derivatives")
        # 3. the score noise, from the UNBOOTSTRAPPED quality slices
        times.begin(ctx)
        var score_std = Float32(0.0)
        # the noise sum and the scale's two magnitudes in ONE pass when no
        # bootstrap lies between them (`_ord_std_and_mags_kernel`)
        var fused_sums = opts.random_strength != Float32(0.0) and not bootstrap_on
        var m0 = Float64(0.0)
        var m1 = Float64(0.0)
        # IDN_ORD_STD_SCALE_DEVICE: the scale the device formed, and the
        # noise statement's two parameters (`count`, `mult`: functions of the
        # fold plan and the fit's parameters, not of the data)
        var dev_scale = Float32(1.0)
        var ord_count = 0
        for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): noise count from fold sizes
            ord_count += (
                folds[f].quality_evaluate_samples.right
                - folds[f].estimate_samples.right
            )
        var ord_mult = ordered_model_length_mult(
            n_rows, identical_mul64(Float64(iteration), Float64(opts.learning_rate))
        )
        # DEVIATION 3111: ONE DRAIN FOR THE NOISE SUM, THE BOOTSTRAP AND THE
        # MAGNITUDES. Off the `fused_sums` arm the tree drained up to three
        # times here (the noise readback, a drain after the bootstrap that
        # only kept `draws` alive, the magnitudes readback). The kernels are
        # in-order on one queue, so the noise sum is still taken from the
        # unbootstrapped planes and the magnitudes from the bootstrapped
        # ones; both readbacks ride the magnitudes' drain, the host
        # arithmetic on them is the same statements run after it, and every
        # temporary is held past it.
        # TOMBSTONE: MOJOLEARN_GBDT_FUSED_LEVEL_OFF (DELETE-OLD-PATH, no A/B recorded for the old path, rule b; non-owner fold) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 037ec94044.
        # Restore: git apply experiments/removed/MOJOLEARN_GBDT_FUSED_LEVEL_OFF.expdel2-44-trees.patch; record in docs/TOMBSTONES.md.
        var defer_drain = not fused_sums
        var held = List[DeviceBuffer[DType.float32]]()
        var held_h = List[HostBuffer[DType.float32]]()
        if fused_sums:
            var part: DeviceBuffer[DType.float32]
            if ord_wide:
                part = fast_planes[2].copy()
            elif keep_on:
                part = keep_f32[2].copy()
            else:
                part = ctx.enqueue_create_buffer[DType.float32](3 * REDUCE_LANES_BLOCK)
            var std_done = False
            comptime if ORD_ALL:
                # compiled only into the bundle's builds (FAST + Apple)
                if ord_wide:
                    # the wide reduce (`_ord_std_wide_kernel`), then the
                    # same combine over its block sums; no env read
                    ctx.enqueue_function[_ord_std_wide_kernel](
                        sw.unsafe_ptr(), sg.unsafe_ptr(), quality.unsafe_ptr(),
                        Int32(total), part.unsafe_ptr(),
                        grid_dim=REDUCE_LANES_BLOCK, block_dim=ORDERED_BLOCK,
                    )
                    ctx.enqueue_function[_ord_std_combine_kernel](
                        part.unsafe_ptr(), d_sums.unsafe_ptr(),
                        grid_dim=1, block_dim=REDUCE_LANES_BLOCK,
                    )
                    std_done = True
            if not std_done:
                # Lane S3 ORD_STD_GRIDFOLD: the grid fold always (no env
                # read, so the host column knows the order from the define)
                var std_split = True
                # lane fx-env-dead (2026-11-18): was the run-time env read
                # MOJOLEARN_ORD_STD_SPLIT=0; now the build define (default
                # unchanged: split on). Read only where ORD_STD_GRIDFOLD is off
                # (fast builds), as before.
                comptime if not ORD_STD_GRIDFOLD and is_defined["MOJOLEARN_GBDT_FAST_ORD_STD_SPLIT_OFF"]():
                    std_split = False
                if std_split:
                    comptime if ORD_STD_GRIDFOLD:
                        ctx.enqueue_function[_ord_std_gridfold_kernel](
                            sw.unsafe_ptr(), sg.unsafe_ptr(), quality.unsafe_ptr(),
                            Int32(total), part.unsafe_ptr(),
                            grid_dim=ORD_STD_GRID_BLOCKS, block_dim=ORD_STD_GRID_TPB,
                        )
                    else:
                        ctx.enqueue_function[_ord_std_lanes_kernel](
                            sw.unsafe_ptr(), sg.unsafe_ptr(), quality.unsafe_ptr(),
                            Int32(total), part.unsafe_ptr(),
                            grid_dim=REDUCE_LANES_BLOCK // ORD_STD_LANES, block_dim=ORD_STD_LANES,
                        )
                    ctx.enqueue_function[_ord_std_combine_kernel](
                        part.unsafe_ptr(), d_sums.unsafe_ptr(),
                        grid_dim=1, block_dim=REDUCE_LANES_BLOCK,
                    )
                else:
                    ctx.enqueue_function[_ord_std_and_mags_kernel](
                        sw.unsafe_ptr(), sg.unsafe_ptr(), quality.unsafe_ptr(),
                        Int32(total), d_sums.unsafe_ptr(),
                        grid_dim=1, block_dim=REDUCE_LANES_BLOCK,
                    )
            comptime if IDN_ORD_STD_SCALE_DEVICE:
                # d_sums = (noise sum, weight magnitude, gradient magnitude)
                # the same buffer is read (sums) and written (scale) by
                # design; two untracked views pass the aliasing check (box-run-2).
                var sums_p = d_sums.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                var sums_w = d_sums.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                ctx.enqueue_function[_ord_std_scale_kernel](
                    sums_p, Int32(0), Int32(1), sums_w, Int32(1),
                    Int32(ord_count), bitcast[DType.uint64](Float64(1e-100)),
                    bitcast[DType.uint64](ord_mult), opts.random_strength,
                    Int32(total), d_ss.unsafe_ptr(),
                    grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
                )
                # T5 drain (cpu3-gbdt-a): (std, scale) stay in `d_ss` for
                # the snap and the searcher; no readback, no drain here.
                # `part` is held past the learn-loss drain.
                held.append(part^)
            else:
                ctx.enqueue_copy(dst_buf=h_sums, src_buf=d_sums)
                ctx.synchronize()
                _ = part^
                m0 = Float64(h_sums[1])
                m1 = Float64(h_sums[2])
                var count = 0
                for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): noise count from fold sizes
                    count += (
                        folds[f].quality_evaluate_samples.right
                        - folds[f].estimate_samples.right
                    )
                var mult = ordered_model_length_mult(
                    n_rows, identical_mul64(Float64(iteration), Float64(opts.learning_rate))
                )
                score_std = Float32(
                    mult
                    * std_dev_of_sums(Float64(h_sums[0]), Float64(count))
                    * Float64(opts.random_strength)
                )
        elif opts.random_strength != Float32(0.0):
            var terms: DeviceBuffer[DType.float32]
            if keep_on:
                terms = keep_f32[3].copy()
            else:
                terms = ctx.enqueue_create_buffer[DType.float32](total)
            ctx.enqueue_function[_ord_std_terms_kernel](
                sw.unsafe_ptr(), sg.unsafe_ptr(), quality.unsafe_ptr(),
                terms.unsafe_ptr(), Int32(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
            )
            comptime if IDN_ORD_STD_SCALE_DEVICE:
                # the noise sum stays on the device for
                # `_ord_std_scale_kernel` at the magnitudes below; `terms`
                # is held past their drain
                ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                    terms.unsafe_ptr(), Int32(total), d_s2.unsafe_ptr(),
                    grid_dim=1, block_dim=256,
                )
                held.append(terms^)
            else:
                var s2 = ctx.enqueue_create_buffer[DType.float32](1)
                ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                    terms.unsafe_ptr(), Int32(total), s2.unsafe_ptr(),
                    grid_dim=1, block_dim=256,
                )
                var hs = ctx.enqueue_create_host_buffer[DType.float32](1)
                ctx.enqueue_copy(dst_buf=hs, src_buf=s2)
                if defer_drain:
                    held.append(terms^)
                    held.append(s2^)
                    held_h.append(hs^)
                else:
                    ctx.synchronize()
                    var count = 0
                    for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): noise count from fold sizes
                        count += (
                            folds[f].quality_evaluate_samples.right
                            - folds[f].estimate_samples.right
                        )
                    # the product pinned: inlined, the default build fused it into
                    # `log(n) - model_size` (lane/pinned-mul-contract-free)
                    var mult = ordered_model_length_mult(
                        n_rows, identical_mul64(Float64(iteration), Float64(opts.learning_rate))
                    )
                    score_std = Float32(
                        mult
                        * std_dev_of_sums(Float64(hs[0]), Float64(count))
                        * Float64(opts.random_strength)
                    )
                    _ = terms^
                    _ = s2^
                    _ = hs^

        times.end(ctx, "ord.score_std")
        # 4. the bootstrap, quality slices only
        times.begin(ctx)
        if bootstrap_on:
            var draws: DeviceBuffer[DType.float32]
            if keep_on:
                draws = keep_f32[4].copy()
            else:
                draws = ctx.enqueue_create_buffer[DType.float32](total)
            enqueue_fill(ctx, draws, Float32(1.0))
            launch_bootstrap(
                ctx, opts.bootstrap_kind, boot_seeds, draws, total,
                opts.bootstrap_param, boot_mags, False, 1,
            )
            ctx.enqueue_function[_ord_bootstrap_apply_kernel](
                sw.unsafe_ptr(), sg.unsafe_ptr(), draws.unsafe_ptr(),
                quality.unsafe_ptr(), Int32(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
            )
            if defer_drain:
                held.append(draws^)
            else:
                ctx.synchronize()
                _ = draws^

        times.end(ctx, "ord.bootstrap")
        # the fixed-point scale from the planes as the searcher reads them
        times.begin(ctx)
        if not fused_sums:
            var absv: DeviceBuffer[DType.float32]
            if keep_on:
                absv = keep_f32[5].copy()
            else:
                absv = ctx.enqueue_create_buffer[DType.float32](2 * total)
            ctx.enqueue_function[_ord_abs_planes_kernel](
                sw.unsafe_ptr(), sg.unsafe_ptr(), absv.unsafe_ptr(), Int32(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
            )
            var mags: DeviceBuffer[DType.float32]
            if keep_on:
                mags = keep_f32[6].copy()
            else:
                mags = ctx.enqueue_create_buffer[DType.float32](2)
            ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                absv.unsafe_ptr(), Int32(total), mags.unsafe_ptr(),
                grid_dim=1, block_dim=256,
            )
            comptime if IDN_ORD_STD_SCALE_DEVICE:
                # the noise sum in `d_s2` (written above when the noise is
                # on), the magnitudes in `mags`
                ctx.enqueue_function[_ord_std_scale_kernel](
                    d_s2.unsafe_ptr(), Int32(0),
                    Int32(1) if opts.random_strength != Float32(0.0) else Int32(0),
                    mags.unsafe_ptr(), Int32(0),
                    Int32(ord_count), bitcast[DType.uint64](Float64(1e-100)),
                    bitcast[DType.uint64](ord_mult), opts.random_strength,
                    Int32(total), d_ss.unsafe_ptr(),
                    grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
                )
                # T5 drain (cpu3-gbdt-a): (std, scale) stay in `d_ss`; the
                # temporaries are held past the learn-loss drain
                held.append(absv^)
                held.append(mags^)
            else:
                if not mags_host:
                    mags_host = Optional(ctx.enqueue_create_host_buffer[DType.float32](2))
                ctx.enqueue_copy(dst_buf=mags_host.value(), src_buf=mags)
                ctx.synchronize()
                m0 = Float64(mags_host.value()[0])
                m1 = Float64(mags_host.value()[1])
                _ = absv^
                _ = mags^
                if len(held_h) > 0:
                    # the deferred noise readback (DEVIATION 3111), the
                    # statements of the branch above
                    var count = 0
                    for f in range(n_folds):  # small-loop(n_folds: the fold plan, a handful): noise count from fold sizes
                        count += (
                            folds[f].quality_evaluate_samples.right
                            - folds[f].estimate_samples.right
                        )
                    # the product pinned: inlined, the default build fused it into
                    # `log(n) - model_size` (lane/pinned-mul-contract-free)
                    var mult = ordered_model_length_mult(
                        n_rows, identical_mul64(Float64(iteration), Float64(opts.learning_rate))
                    )
                    score_std = Float32(
                        mult
                        * std_dev_of_sums(Float64(held_h[0][0]), Float64(count))
                        * Float64(opts.random_strength)
                    )
        _ = held_h^
        var scale: Float32
        # T5 drain (lane cpu3-gbdt-a): under IDN_ORD_STD_SCALE_DEVICE the
        # std and the scale are device words (`d_ss`) that the snap, the
        # histogram kernels and the score kernels read; the host holds
        # neither, so the per-tree drain is gone. A traced run (not a
        # timing) reads them back for its two records.
        var ss_words = List[DeviceBuffer[DType.float32]]()
        comptime if IDN_ORD_STD_SCALE_DEVICE:
            ss_words.append(d_ss.copy())
            if trace.enabled:
                ctx.enqueue_copy(dst_buf=h_ss, src_buf=d_ss)
                ctx.synchronize()
                score_std = h_ss[0]
                dev_scale = h_ss[1]
            scale = dev_scale
        else:
            scale = Float32(choose_scale(m1 if m1 > m0 else m0, total))
        trace.record_scalar_f32(tag + ".scale", scale)
        trace.record_scalar_f32(tag + ".score_std", score_std)

        # lane/sym-quality: the gradient plane onto the tree's grid before
        # the search (`enqueue_snap_plane`), after the score std dev, the
        # bootstrap and the scale, as gbdt_oracle_ordered restates it
        comptime if IDN_ORD_STD_SCALE_DEVICE:
            enqueue_snap_plane_dev(
                ctx, sg, total,
                rebind[MutPointer[Float32, MutAnyOrigin]](
                    d_ss.unsafe_ptr().unsafe_offset(1)
                ),
            )
        else:
            enqueue_snap_plane(ctx, sg, total, scale)
        times.end(ctx, "ord.scale")
        # 5. the structure, on the learn permutation's folds
        times.begin(ctx)
        # the index the structure is searched on: the learn permutation's
        # own when the fit has permutation-dependent columns
        var search_idx = cindex.copy()
        if dep_on:
            search_idx = pidx[learn_p].copy()
        # the blind per-tree search, or (tree CTRs on) its level driver:
        # `tree_ctr` empty is `fit_oblivious_tree_structure_traced`, launch
        # for launch
        var splits: List[TBinarySplit]
        comptime if level_draws:
            # (lane w1074b) the search that draws features a level; this is
            # the fit's tree `iteration`
            var tree_left = List[Bool]()
            if feature_fraction < 1:
                var tree_folds = sample_tree_folds(
                    layout_folds, feature_fraction, feature_random, feature_source
                )
                tree_left = tree_left_out(layout_folds, tree_folds, feature_source)
            comptime if monotone:
                splits = fit_oblivious_tree_structure_levels_monotone(
                    ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                    scale, opts.score_function, pool, trace, times,
                    tag + ".structure", tree_ctr, learn_p if dep_on else 0, tree_idx,
                    sized, iso_fold, opts.l2_leaf_reg, score_std, tree_seed, one_hot,
                    folds=folds, permutation=perms[learn_p], permutation_id=learn_p,
                    fold_part_off=fast_part_off, obs_scratch=fast_obs,
                    ord_wide=ord_wide, std_scale_word=ss_words^,
                    device_plan=device_plan,
                    level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                    tree_left=tree_left,
                )
                comptime if not dims:
                    # the grown tree's linear order, staged once for its tasks
                    # (each drains at its tail)
                    iso_fit[0].stage_leaf_order(ctx, splits)
            elif size_reg:
                # (lane w1089g) the same search, each level at the weights of
                # what it drew
                splits = fit_oblivious_tree_structure_levels_sized[True](
                    ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                    scale, opts.score_function, pool, trace, times,
                    tag + ".structure", tree_ctr, learn_p if dep_on else 0, tree_idx,
                    sized, opts.l2_leaf_reg, score_std, tree_seed, one_hot,
                    folds=folds, permutation=perms[learn_p], permutation_id=learn_p,
                    fold_part_off=fast_part_off, obs_scratch=fast_obs,
                    ord_wide=ord_wide, std_scale_word=ss_words^,
                    device_plan=device_plan,
                    level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                    tree_left=tree_left,
                )
            else:
                splits = fit_oblivious_tree_structure_levels_drawn(
                    ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                    scale, opts.score_function, pool, trace, times,
                    tag + ".structure", tree_ctr, learn_p if dep_on else 0, tree_idx,
                    opts.l2_leaf_reg,
                    score_std_dev=score_std, seed=tree_seed, one_hot=one_hot,
                    folds=folds, permutation=perms[learn_p], permutation_id=learn_p,
                    fold_part_off=fast_part_off, obs_scratch=fast_obs,
                    ord_wide=ord_wide, std_scale_word=ss_words^,
                    device_plan=device_plan,
                    level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                    tree_left=tree_left,
                )
        elif size_reg:
            splits = fit_oblivious_tree_structure_levels_sized[False](
                ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                scale, opts.score_function, pool, trace, times,
                tag + ".structure", tree_ctr, learn_p if dep_on else 0, tree_idx,
                sized, opts.l2_leaf_reg, score_std, tree_seed, one_hot,
                folds=folds, permutation=perms[learn_p], permutation_id=learn_p,
                fold_part_off=fast_part_off, obs_scratch=fast_obs,
                ord_wide=ord_wide, std_scale_word=ss_words^,
                device_plan=device_plan,
            )
        else:
            splits = fit_oblivious_tree_structure_levels(
                ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                scale, opts.score_function, pool, trace, times,
                tag + ".structure", tree_ctr, learn_p if dep_on else 0, tree_idx,
                opts.l2_leaf_reg,
                score_std_dev=score_std, seed=tree_seed, one_hot=one_hot,
                folds=folds, permutation=perms[learn_p], permutation_id=learn_p,
                fold_part_off=fast_part_off, obs_scratch=fast_obs,
                ord_wide=ord_wide, std_scale_word=ss_words^,
                device_plan=device_plan,
            )
        times.end(ctx, "ord.structure")
        times.begin(ctx)
        var bins: DeviceBuffer[DType.uint32]
        if ord_wide:
            # the fit's bins, every row rewritten by the fill or the model
            bins = fast_bins[0].copy()
        elif keep_on:
            bins = keep_bins[0].copy()
        else:
            bins = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        if len(splits) == 0:
            enqueue_fill(ctx, bins, UInt32(0))
        elif dep_on:
            compute_bins_for_model(
                ctx, layout, splits, len(splits), pidx[est_p], n_rows, bins
            )
        else:
            compute_bins_for_model(
                ctx, layout, splits, len(splits), cindex, n_rows, bins
            )
        if dep_on:
            # every learn permutation's leaves from its own index: one
            # launch per permutation, enqueued behind the estimation one
            # driver-loop: over the permutations
            for p in range(perm_count):
                if p == est_p or p == skip_p:
                    continue
                if len(splits) == 0:
                    enqueue_fill(ctx, dep_bins[p], UInt32(0))
                else:
                    compute_bins_for_model(
                        ctx, layout, splits, len(splits), pidx[p], n_rows,
                        dep_bins[p],
                    )
        var n_leaves = 1 << len(splits)
        if trace.enabled:
            # lane sm120-tree-identity: the tree (feature, bin) per level and
            # every row's leaf, before any estimate reads them.
            var split_words = List[Int32]()
            for si in range(len(splits)):  # small-loop(splits: tree levels, at most 16): trace record of the structure
                split_words.append(splits[si].feature_id)
                split_words.append(splits[si].bin_idx)
            trace.record_list_i32(tag + ".splits", split_words)
            trace.record_device(ctx, tag + ".bins", bins, count=n_rows)
        # one device counting sort per permutation (`_PermPartition`), one
        # drain for all of them, their counts home. The batched and the
        # unbatched tasks both read these partitions: the tree's bins stay
        # on the device.
        # driver-loop: over the permutations
        for p in range(perm_count):
            if p == skip_p:
                # F: no task reads this permutation's partition
                continue
            # the leaves this permutation's rows fall in
            var sort_bins = bins.copy()
            if dep_on and p != est_p:
                sort_bins = dep_bins[p].copy()
            if ord_wide:
                # the batched estimation reads the counts on the
                # device; the three host copies are dead under it
                parts[p].enqueue_sort(
                    ctx, sort_bins, dperms[p], n_leaves, part_counts,
                    part_prefix, readback=not fast_on,
                )
            else:
                parts[p].enqueue_sort(
                    ctx, sort_bins, dperms[p], n_leaves, part_counts, part_prefix
                )
        if not fast_on:
            ctx.synchronize()
            for p in range(perm_count):  # small-loop(perm_count: permutations, a handful): settle orchestration per permutation
                if p != skip_p:
                    parts[p].settle(n_leaves)
        if trace.enabled and batch:
            # lane sm120-tree-identity: each permutation's per-leaf row
            # counts, the estimation's partition (an empty leaf is a 0).
            for p in range(perm_count):  # small-loop(perm_count: permutations, a handful): trace records per permutation
                if p != skip_p:
                    trace.record_device(
                        ctx, tag + ".perm." + String(p) + ".leaf_counts",
                        parts[p].d_tot, count=n_leaves,
                    )

        times.end(ctx, "ord.bins")
        # 6. the fold models, then the estimation model
        times.begin(ctx)
        var leaves = List[Float32]()
        comptime if dims:
            dim_leaves.clear()
        # DEVIATION 3111: the batch's closing drain only kept its buffers
        # alive for the enqueued `AppendModels`; under the fused schedule
        # they are held here instead and released after the learn-loss
        # drain below, which then covers both (one drain, not two).
        var pend_held = List[_OrderedPending]()
        # IDN_ORD_ONE_STEP_DEVICE: the estimation task's leaves are on the
        # device; they come home on the learn-loss drain below
        var ord_dev_leaves = False
        var ord_dev_slot = 0
        if fast_on:
            comptime if ORDERED_BATCH_EST:
                _ord_fast_estimate_tree(
                    ctx, n_folds, n_leaves, 1 << max_depth, total, n_rows,
                    learn_count, est_p, dys, dws, dperms, parts, est_cursor,
                    bins, opts, fast_cat, fast_fold_off, fast_task_k,
                    fast_est_off, fast_est_k, fast_partials, fast_leaves,
                    fast_est_view, fast_h_leaves,
                )
        elif batch:
            var pend = List[_OrderedPending]()
            # F: `pend_of[slot]` is the slot's entry in `pend` (-1 for a
            # skipped permutation's slot); the estimation task is last
            var pend_of = List[Int]()
            for lp in range(learn_count):
                for f in range(n_folds):
                    if lp == skip_p:
                        pend_of.append(-1)
                        continue
                    pend_of.append(len(pend))
                    var est = folds[f].estimate_samples.right
                    var slot = lp * n_folds + f
                    comptime if dims:
                        # (lane w1089d) a laid fold's task reads its
                        # dimension's target
                        pend.append(
                            _ordered_estimate_prepare(
                                ctx, est, folds[f].quality_evaluate_samples.right,
                                n_leaves, dyd[lp][f // base_folds], dws[lp], dperms[lp], parts[lp],
                                slots[slot],
                                cursors[lp][f], opts, sm_count, est_pools[slot],
                                arena, est_times, walker_times,
                            )
                        )
                    else:
                        pend.append(
                            _ordered_estimate_prepare(
                                ctx, est, folds[f].quality_evaluate_samples.right,
                                n_leaves, dys[lp], dws[lp], dperms[lp], parts[lp],
                                slots[slot],
                                cursors[lp][f], opts, sm_count, est_pools[slot],
                                arena, est_times, walker_times,
                            )
                        )
            var est_slot = learn_count * n_folds
            var est_pend = len(pend)
            comptime if dims:
                # (lane w1089d) one estimation task a dimension, at its own
                # cursor, slot and workspace
                for d in range(dim_count):  # driver-loop: over the target's dimensions, a task each
                    pend.append(
                        _ordered_estimate_prepare(
                            ctx, n_rows, n_rows, n_leaves, dyd[est_p][d], dws[est_p],
                            dperms[est_p], parts[est_p],
                            slots[est_slot + d], est_cursors[d], opts, sm_count,
                            est_pools[est_slot + d], arena, est_times, walker_times,
                        )
                    )
            else:
                pend.append(
                    _ordered_estimate_prepare(
                        ctx, n_rows, n_rows, n_leaves, dys[est_p], dws[est_p],
                        dperms[est_p], parts[est_p],
                        slots[est_slot], est_cursor, opts, sm_count,
                        est_pools[est_slot], arena, est_times, walker_times,
                    )
                )
            # the walks in lock step: one drain per round for every task
            # still walking (a one-iteration walk is one round); none when
            # every task finished on the device (IDN_ORD_ONE_STEP_DEVICE)
            var walking = False
            for t in range(len(pend)):  # small-loop(pend: pending estimation tasks, a handful): walker phase orchestration only
                if pend[t].est.phase != 2:
                    walking = True
            while walking:
                ctx.synchronize()
                walking = False
                for t in range(len(pend)):  # small-loop(pend: pending estimation tasks, a handful): walker phase orchestration only
                    if pend[t].est.phase != 2:
                        if estimate_advance(pend[t].est):
                            walking = True
            for lp in range(learn_count):
                for f in range(n_folds):
                    var slot = lp * n_folds + f
                    if pend_of[slot] < 0:
                        continue
                    var apply_bins = bins.copy()
                    if dep_on:
                        # a learn permutation is never the estimation one
                        # when there is more than one permutation
                        apply_bins = dep_bins[lp].copy()
                    _ = _ordered_estimate_complete(
                        ctx, pend[pend_of[slot]], slots[slot], n_leaves, dperms[lp],
                        apply_bins,
                        cursors[lp][f], opts, est_pools[slot], trace,
                        tag + ".perm." + String(lp) + ".fold." + String(f),
                        est_times, walker_times, want_leaves=False,
                    )
            ord_dev_leaves = pend[est_pend].est.device_done
            ord_dev_slot = est_slot
            var estimation_bins = bins.copy()
            comptime if dims:
                # (lane w1089d) each dimension's estimation task
                for d in range(dim_count):  # driver-loop: over the target's dimensions, a task each
                    dim_leaves.append(
                        _ordered_estimate_complete(
                            ctx, pend[est_pend + d], slots[est_slot + d], n_leaves,
                            dperms[est_p], estimation_bins,
                            est_cursors[d], opts, est_pools[est_slot + d], trace,
                            tag + ".estimation." + String(d), est_times, walker_times,
                        )
                    )
            else:
                leaves = _ordered_estimate_complete(
                    ctx, pend[est_pend], slots[est_slot], n_leaves,
                    dperms[est_p], estimation_bins,
                    est_cursor, opts, est_pools[est_slot], trace,
                    tag + ".estimation", est_times, walker_times,
                )
            pend_held = pend^
        for lp in range(0 if batch else learn_count):
            if lp == skip_p:
                # F: no reader of this permutation's cursors
                continue
            var task_bins = bins.copy()
            if dep_on:
                # this permutation's own leaves, on the device
                task_bins = dep_bins[lp].copy()
            for f in range(n_folds):
                var est = folds[f].estimate_samples.right
                comptime if dims:
                    # (lane w1089d) a laid fold's task reads its dimension's
                    # target (a plane of `targets`, in row order)
                    _ = _ordered_estimate_task(
                        ctx, est, folds[f].quality_evaluate_samples.right,
                        n_leaves, dim_y[f // base_folds], weights, dperms[lp], parts[lp],
                        task_htab, task_dtab, task_bins, cursors[lp][f], opts,
                        sm_count,
                        est_pools[f], trace,
                        tag + ".perm." + String(lp) + ".fold." + String(f),
                        est_times, walker_times,
                    )
                elif monotone:
                    _ = _ordered_estimate_task[True](
                        ctx, est, folds[f].quality_evaluate_samples.right,
                        n_leaves, targets, weights, dperms[lp], parts[lp],
                        task_htab, task_dtab, task_bins, cursors[lp][f], opts,
                        sm_count,
                        est_pools[f], trace,
                        tag + ".perm." + String(lp) + ".fold." + String(f),
                        est_times, walker_times,
                        iso=Optional(iso_fit[0].leaf_order()),
                    )
                else:
                    _ = _ordered_estimate_task(
                        ctx, est, folds[f].quality_evaluate_samples.right,
                        n_leaves, targets, weights, dperms[lp], parts[lp],
                        task_htab, task_dtab, task_bins, cursors[lp][f], opts,
                        sm_count,
                        est_pools[f], trace,
                        tag + ".perm." + String(lp) + ".fold." + String(f),
                        est_times, walker_times,
                    )
        times.end(ctx, "ord.fold_estimates")
        times.begin(ctx)
        if not batch:
            comptime if dims:
                # (lane w1089d) each dimension's estimation task
                for d in range(dim_count):  # driver-loop: over the target's dimensions, a task each
                    dim_leaves.append(
                        _ordered_estimate_task(
                            ctx, n_rows, n_rows, n_leaves, dim_y[d], weights,
                            dperms[est_p], parts[est_p], task_htab, task_dtab, bins,
                            est_cursors[d], opts, sm_count, est_pools[n_folds], trace,
                            tag + ".estimation." + String(d), est_times, walker_times,
                        )
                    )
            elif monotone:
                leaves = _ordered_estimate_task[True](
                    ctx, n_rows, n_rows, n_leaves, targets, weights,
                    dperms[est_p], parts[est_p], task_htab, task_dtab, bins,
                    est_cursor, opts, sm_count, est_pools[n_folds], trace,
                    tag + ".estimation", est_times, walker_times,
                    iso=Optional(iso_fit[0].leaf_order()),
                )
            else:
                leaves = _ordered_estimate_task(
                    ctx, n_rows, n_rows, n_leaves, targets, weights,
                    dperms[est_p], parts[est_p], task_htab, task_dtab, bins,
                    est_cursor, opts, sm_count, est_pools[n_folds], trace,
                    tag + ".estimation", est_times, walker_times,
                )
        var structure = TObliviousTreeStructure()
        structure.splits = splits^
        var weak = TObliviousTreeModel(structure^)
        var weak_later = List[TObliviousTreeModel]()
        if fast_on or ord_dev_leaves:
            # its leaves come home on the learn-loss drain below
            weak_later.append(weak^)
        else:
            comptime if dims:
                # (lane w1089d) one value a dimension in every leaf,
                # bin-major (`[leaf * dim + d]`, the model's layout)
                weak.dim = dim_count
                for leaf in range(n_leaves):  # driver-loop: over the leaves and dimensions
                    for d in range(dim_count):
                        weak.leaf_values.append(rescaled_leaf(dim_leaves[d][leaf], opts.learning_rate))
                model.add_weak_model(weak^)
            else:
                # driver-loop: over the leaves
                for leaf in range(n_leaves):
                    weak.leaf_values.append(rescaled_leaf(leaves[leaf], opts.learning_rate))
                model.add_weak_model(weak^)
                trace.record_device(ctx, tag + ".estimation_cursor", est_cursor)

        times.end(ctx, "ord.estimation_estimate")
        # 7. the learn loss at the estimation cursor
        times.begin(ctx)
        comptime if dims:
            # (lane w1089d) THE DIMENSIONS: the one dimension's loss at each
            # dimension's estimation cursor, a word each (the launches below,
            # a dimension at a time: the queue runs one's fold before the
            # next rewrites the scratch), their sum in dimension order on the
            # host; one drain, the one the fit made
            for d in range(dim_count):  # driver-loop: over the target's dimensions, a launch pair each
                launch_approximate[False](
                    ctx, opts.objective, est_ys[d], est_w, Int32(n_rows), est_cursors[d],
                    Int32(1), opts.kernel_alpha, opts.logloss_border, loss_stats,
                    fv_part, Int32(1), dummy_mag, Int32(0), fv_blocks,
                )
                ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                    fv_part.unsafe_ptr(), Int32(fv_blocks),
                    dim_fv[0].unsafe_ptr().unsafe_offset(d),
                    grid_dim=1, block_dim=256,
                )
            ctx.enqueue_copy(dst_buf=dim_h_fv[0], src_buf=dim_fv[0])
            ctx.synchronize()
            _ = pend_held^
            _ = held^
            var dims_fv = Float64(0.0)
            for d in range(dim_count):  # driver-loop: over the target's dimensions
                dims_fv += Float64(dim_h_fv[0][d])
            losses.append(-dims_fv / Float64(n_rows))
            if ord_dev_leaves:
                # each dimension's leaves, already `leaf * learning_rate`
                # (rescaled on the device), laid bin-major
                var weak_dims = weak_later.pop()
                weak_dims.dim = dim_count
                dim_leaves.clear()
                for d in range(dim_count):  # driver-loop: over the target's dimensions
                    dim_leaves.append(_ordered_device_leaves(est_pools[ord_dev_slot + d], n_leaves))
                for leaf in range(n_leaves):  # driver-loop: over the leaves and dimensions
                    for d in range(dim_count):
                        weak_dims.leaf_values.append(dim_leaves[d][leaf])
                model.add_weak_model(weak_dims^)
        else:
            launch_approximate[False](
                ctx, opts.objective, est_y, est_w, Int32(n_rows), est_cursor,
                Int32(1), opts.kernel_alpha, opts.logloss_border, loss_stats,
                fv_part, Int32(1), dummy_mag, Int32(0), fv_blocks,
            )
            ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                fv_part.unsafe_ptr(), Int32(fv_blocks), fv.unsafe_ptr(),
                grid_dim=1, block_dim=256,
            )
            ctx.enqueue_copy(dst_buf=h_fv, src_buf=fv)
            ctx.synchronize()
            _ = pend_held^
            # the score-std / scale temporaries (T5 drain), past this drain
            _ = held^
            losses.append(-Float64(h_fv[0]) / Float64(n_rows))
            if ord_dev_leaves:
                # already `leaf * learning_rate` (rescaled on the device)
                var weak_dev = weak_later.pop()
                weak_dev.leaf_values = _ordered_device_leaves(
                    est_pools[ord_dev_slot], n_leaves
                )
                model.add_weak_model(weak_dev^)
                trace.record_device(ctx, tag + ".estimation_cursor", est_cursor)
        if fast_on:
            comptime if ORDERED_BATCH_EST:
                # already `leaf * learning_rate` (rescaled on the device)
                var weak_fast = weak_later.pop()
                weak_fast.leaf_values = _ord_fast_take_leaves(
                    fast_h_leaves, n_leaves
                )
                model.add_weak_model(weak_fast^)
        times.end(ctx, "ord.learn_loss")
        _ = bins^
        # 8. the held-out cursor, its loss, the detector
        if has_test:
            var t_loss: Float64
            comptime if dims:
                # (lane w1089d) THE DIMENSIONS: the tree onto the held-out
                # cursor's planes, then the one dimension's loss a plane (the
                # learn loss's launches at the held-out rows), their sum in
                # dimension order over the held-out weight
                _apply_last_tree_to_test(
                    ctx, model, layout, test, dim_count, opts.learning_rate
                )
                var t_rows = test.n_rows
                var t_blocks = (t_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
                var t_stats = dim_test[0].copy()
                var t_part = dim_test[1].copy()
                for d in range(dim_count):  # driver-loop: over the target's dimensions, a launch pair each
                    var t_y = test.targets.create_sub_buffer[DType.float32](d * t_rows, t_rows)
                    var t_c = test.cursor.create_sub_buffer[DType.float32](d * t_rows, t_rows)
                    launch_approximate[False](
                        ctx, opts.objective, t_y, test.weights, Int32(t_rows), t_c,
                        Int32(1) if test.weighted else Int32(0), opts.kernel_alpha,
                        opts.logloss_border, t_stats, t_part, Int32(1),
                        dummy_mag, Int32(0), t_blocks,
                    )
                    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                        t_part.unsafe_ptr(), Int32(t_blocks),
                        dim_fv[0].unsafe_ptr().unsafe_offset(dim_count + d),
                        grid_dim=1, block_dim=256,
                    )
                ctx.enqueue_copy(dst_buf=dim_h_fv[0], src_buf=dim_fv[0])
                ctx.synchronize()
                var t_fv = Float64(0.0)
                for d in range(dim_count):  # driver-loop: over the target's dimensions
                    t_fv += Float64(dim_h_fv[0][dim_count + d])
                t_loss = -t_fv / test.loss_weight
            else:
                _apply_last_tree_to_test(
                    ctx, model, layout, test, 1, opts.learning_rate
                )
                t_loss = _test_loss(
                    ctx, test, opts.objective, 0, opts.kernel_alpha,
                    opts.logloss_border, 1,
                )
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                break
    ctx.synchronize()
    var fit_loop = fit_loop_stop(fit_loop_t0, len(losses))
    # (lane w1089g) the weights' tables and the monotone state, past the last
    # tree's drain
    _ = len(sized) + len(size_state) + len(iso_fold) + len(iso_fit)
    times.report("ordered boosting")
    est_times.report("ordered estimation tasks")
    walker_times.report("ordered estimate_and_apply internals")
    _ = quality^
    _ = task_htab^
    # the per-permutation indexes and leaves, held past the last tree's
    # queued launches
    _ = len(pidx)
    _ = len(dep_bins)
    _ = len(tree_idx)
    _ = task_dtab^
    _ = slots^
    _ = parts^
    _ = fast_cat^
    _ = fast_fold_off^
    _ = fast_task_k^
    _ = fast_est_off^
    _ = fast_est_k^
    _ = fast_partials^
    _ = fast_leaves^
    _ = fast_est_view^
    _ = fast_h_leaves^
    _ = fast_part_off^
    _ = fast_obs^
    _ = fast_planes^
    _ = fast_bins^
    _ = part_counts^
    _ = part_prefix^
    _ = dys^
    _ = dws^
    # (lane w1089d) THE DIMENSIONS' buffers (empty lists for every other
    # fit), held past the last tree's queued launches
    _ = dyd^
    _ = dim_y^
    _ = est_cursors^
    _ = est_ys^
    _ = dim_fv^
    _ = dim_h_fv^
    _ = dim_test^
    _ = der_stats^
    _ = der_part^
    _ = cursors^
    # C: the concatenated cursor parents (the views above) and planes
    _ = cat_cursors^
    _ = cat_y^
    _ = cat_w^
    _ = arena^
    _ = boot_seeds^
    _ = boot_mags^
    _ = est_y^
    _ = est_w^
    _ = fv_part^
    _ = fv^
    _ = h_fv^
    _ = dummy_mag^
    _ = d_sums^
    _ = h_sums^
    _ = loss_stats^
    # the ERROR tracker's best: the held-out curve's with a test set, else
    # the first strict minimum of the learn curve (`error_tracker.h:58-64`)
    var best = 0
    if has_test:
        best = detector.best_iteration
    else:
        for i in range(1, len(losses)):  # small-loop(losses: one value per tree, already read): the best-iteration argmin
            if losses[i] < losses[best]:
                best = i
    return OrderedFitOutput(losses^, test_losses^, best, stopped_early, fit_loop^)
