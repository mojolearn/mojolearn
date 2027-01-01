# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Random Forest estimator surface, parameters, metrics, training dispatch, and host inference, aligned with pinned cuML behavior."""

from ensemble.bootstrap_sort import sort_passes_for, sort_selected_rows
from core.rf_notices import (
    rf_notice, RF_NOTICE_OOB_PARTIAL, RF_NOTICE_MAX_SAMPLES_IGNORED,
)
# TOMBSTONE: MOJOLEARN_TREES_RF_SAMPLE (ALWAYS_OFF_DELETE, EXP:1610) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_RF_SAMPLE.patch
from std.math import fma
from max.gpu import block_dim, block_idx, global_idx, thread_idx
from core.accelerator_target import TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU
from std.math import ceildiv as _ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    portable_log2_64,
)

from ensemble.decisiontree.batched_levelalgo.bins import Bin
from ensemble.decisiontree.batched_levelalgo.builder import (
    n_sampled_cols_for,
    Builder,
    SplitStaging,
    TreeState,
    flush_splits_downloads,
)
from ensemble.decisiontree.batched_levelalgo.kernels.builder_kernels_impl import (
    launch_bin_dataset,
)
# lane w1101: a fit whose X holds NaN (`_fit_forest_prepared_body[..., MISSING=True]`): its table and its binning
from ensemble.decisiontree.batched_levelalgo.kernels.missing_kernels import launch_bin_dataset_missing
from ensemble.decisiontree.batched_levelalgo.quantiles_missing import compute_quantiles_missing
from ensemble.flatnode import SparseTreeNode
from ensemble.decisiontree.batched_levelalgo.bins import BinScales
from ensemble.decisiontree.batched_levelalgo.objectives import ObjectiveLike
from ensemble.decisiontree.batched_levelalgo.dataset import (
    DatasetView,
    RF_BINS_ROW_MAJOR,
    RF_BINS_ROW_MAJOR_WIDE,
)
from ensemble.decisiontree.batched_levelalgo.quantiles import (
    compute_quantiles,
    QuantileResult,
    Quantiles,
)
# lane fast-4-trees (2026-12-03): `fast` builds take their own fused quantile route (fast-only file). It is NOT
# imported at module scope: the import is function-local, inside the fast branch of `_compute_quantiles_fast_arm`.
from ensemble.decisiontree.batched_levelalgo.random_utils import (
    fnv1a32_hash_seed_tree,
)
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    row_ids_tiled_sequence_kernel,
)
from xtrees.common.device_liveness import assert_device_alive
from std.memory import bitcast, unsafe_memcpy
from ensemble.oob_device import (
    OOB_STATS,
    OOB_TPB,
    OOB_WORDS,
    rf_oob_clf_stats_kernel,
    rf_oob_reg_mean_kernel,
    rf_oob_reg_sq_kernel,
    rf_oob_reg_ysum_kernel,
    rf_oob_append_tree_kernel,
    rf_oob_rows_kernel,
    rf_oob_score_kernel,
    rf_oob_multi_epilogue,
)
from xtrees.oob import (
    E64_FLAGS,
    E64_LIMBS,
    E64_MAX_ROWS,
    E64_THREADS,
    limb_reduce_kernel,
    round_kernel,
)
from ensemble.weighted_bootstrap_device import (
    build_weight_cdf_device,
    launch_weighted_bootstrap_rows,
    scan_weights_device,
)
from core.device_fold import FOLD_TOTAL_AT
from core.fold_x_device import fold_x_fill_i32  # the trees' own rows (`_fit_forest_prepared_body[..., GIVEN=True]`)
from ensemble.tree_class_weight_device import (  # class_weight='balanced_subsample'
    launch_tree_drawn_weights, launch_tree_drawn_weights_multi, tree_multi_count_words,
)
from ensemble.tree_class_weight import tree_weight_share
from core.launch_log import log_launch
from ensemble.launch_clock import log_launch_ctx
from ensemble.instruments import FitInstruments
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.lemire_draw import custom_next_uniform_int_u32
from core.philox import (
    RNG_BLOCK_THREADS,
    RNG_STRIDE,
    PhiloxState,
    launch_uniform_int,
)

# DEVIATION 2010 -- the LSD one-bit radix passes are `core/`'s, already on
# the shipping path for quantiles (`quantiles.mojo` DEVIATION 111). Driven
# here with ONE segment; no core/ file is edited.
from core.segmented_sort import (
    SORT_BLOCK,
    seg_add_block_carry_kernel,
    seg_reorder_one_bit_kernel,
    enqueue_seg_scan_block_sums,
    seg_scan_key_bit_kernel,
)
from std.math import isfinite, isinf, sqrt
from ensemble.forest_importance_body import (
    forest_export_gain_of, importance_forest_total, importance_forest_word, importance_narrow, importance_node_add,
    importance_tree_close, importance_tree_reset,
)

from ensemble.decisiontree.decisiontree import (
    CRITERION_END,
    GINI,
    MSE,
    DecisionTree,
    DecisionTreeParams,
    TreeMetaDataNode,
    criterion_name,
    set_tree_params,
)


# ---------------------------------------------------------------------------
# RF_type, task_category -- `randomforest.hpp:22-27`
# ---------------------------------------------------------------------------
# Unscoped C++ enums; the values are declaration order for `RF_type` and
# EXPLICIT for `task_category` (1 and 2, not 0 and 1).
comptime CLASSIFICATION: Int = 0
comptime REGRESSION: Int = 1


# `randomforest_common.pyx:481` -- `np.iinfo(np.int32).max`, the value
# Python sends for `max_depth=None`.
comptime INT32_MAX: Int32 = 2147483647

# Keep labels and sample weights in sampled-row order so histogram and leaf
# loops read them sequentially. They must be re-permuted with `row_ids` at
# every split; only addresses change, while integer/fixed-point accumulation
# and forest fingerprints remain unchanged.
comptime LABELS_SAMPLED_ORDER = True

# Bootstrap-row sorting preserves the drawn multiset. Stable
# partitioning then keeps node ranges ascending. Integer/fixed-point
# histograms, counts, leaves, and the resulting forest remain identical, but
# `row_ids` order and its diagnostic trace intentionally differ from the reference.
# TOMBSTONE: MOJOLEARN_2010_ROWS_SORTED (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_2010_ROWS_SORTED.patch
#
# fam2-forests' `MOJOLEARN_IDN_RF_ROWS_SORTED` (sorted bootstrap rows on
# NVIDIA/AMD, wide data only) was DELETED by lane trees-small (2026-10-07):
# a second define on the same knob as `MOJOLEARN_TREES_RF_SAMPLE=1`, which
# the grid already sweeps (docs/apple-fast/EXPERIMENTS.md row). On the
# board's shapes the column gate made it either the drawn order (narrow
# tables) or RF_SAMPLE=1 (wide tables), so the grid loses no cell.
# cpu3-trees (2026-10-04), every mode and vendor: the weighted
# non-bootstrap row set (AdaBoost members, any `sample_weight` fit with
# `bootstrap=False`) is compacted ON THE DEVICE once per forest
# (`RowSampler.prepare_weights` -> `scan_weights_device`) and each tree takes
# a device-to-device copy of it: no host pass over the weights, no upload, no
# per-tree drain. Same Int32 row ids as the host copy_if: no bit moves. (This
# replaces fam2-forests' `IDN_RF_WEIGHT_ROWS_DEVICE`, whose `_OFF` define and
# host-compacted upload are gone.)
# TOMBSTONE: MOJOLEARN_RF_ROWS_SORTED_OFF (unmeasured old path) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_ROWS_SORTED_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path switch) deleted 2026-11-15 by expdel2-39-trees (this file's read); code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-39-trees.patch
comptime ROWS_SORTED_SAMPLE = TARGET_HAS_APPLE_GPU
"""Apple, FAST since 2026-09-25 and IDENTICAL since 2026-09-28 (the drawn
multiset and every integer / fixed-point histogram, count and leaf are
unchanged; only `row_ids` order moves): sorted bootstrap rows on WIDE data (`ROWS_SORTED_MIN_COLS`
columns and up), where a node's rows then read the row-major bins in
ascending order. M4 1M rows, same forest hashes: istella 18.0-19.4 ->
13.0-14.0 s, istellareg 92 -> 88 s; taxi / taxireg (16 columns) are ~7%
slower with it (the sort costs more than the locality saves), so they keep
the drawn order.
The edge is a RANGE rule from the cache line, not a board row: below 64
columns a row's uint8 bins fit one 64-byte line (the same boundary as
`RF_BINS_ROW_MAJOR`), so ascending rows buy little locality and the sort is
pure cost; from 64 up a row spans whole lines and the ascending reads pay.
Measured at 16 and 220 columns only: NEEDS NEIGHBOR-SHAPE VALIDATION (48, 63,
64, 96, 128 columns). Bit-inert either side (same forest bytes)."""
comptime ROWS_SORTED_MIN_COLS = 64

# TOMBSTONE: MOJOLEARN_RF_FAST_QSAMPLE (DROPPED-slower: M4 DecisionTreeRegressor 1M x 32 7995 -> 8673 ms, R2 0.99118 -> 0.99159) deleted 2026-10-15 by 1a76955b5; code recoverable at 1a76955b5^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FAST_QSAMPLE.patch

# The default bootstrap sampler already
# computes each sampled row in a GPU thread, then the sampled-label staging
# kernel rereads that row id to gather its label. Fuse those address-only
# writes while the Philox row value is live. The RNG mapping and sampled row
# bytes are unchanged; weighted and non-bootstrap arms keep their old route.
# H100 Taxi and Istella repeated-fit trials were bitwise/quality identical and
# improved the median of process medians. NVIDIA therefore ships the fused
# route. HIP remains unchanged after a small Taxi regression on MI325X;
# AMD and Apple keep the two-launch route.
# TOMBSTONE: MOJOLEARN_RF_FUSED_BOOTSTRAP_GATHER (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FUSED_BOOTSTRAP_GATHER.patch
# TOMBSTONE: MOJOLEARN_RF_FUSED_BOOTSTRAP_GATHER_OFF (unmeasured old path) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_RF_FUSED_BOOTSTRAP_GATHER_OFF.patch
comptime FUSED_BOOTSTRAP_GATHER = TARGET_HAS_NVIDIA_GPU


# ---------------------------------------------------------------------------
# RF_metrics -- `randomforest.hpp:29-39`, `randomforest.cu:588-641`
# ---------------------------------------------------------------------------


@fieldwise_init
struct RF_metrics(ImplicitlyCopyable, Movable):
    """`ML::RF_metrics`, `randomforest.hpp:29-39`.

    One struct for both tasks, with the unused half filled with -1.0 by
    their own setters -- see `set_rf_metrics_classification`.
    """

    # `randomforest.hpp:30`
    var rf_type: Int
    # `randomforest.hpp:34` -- float, not double
    var accuracy: Float32
    # `randomforest.hpp:36`
    var mean_abs_error: Float64
    # `randomforest.hpp:37`
    var mean_squared_error: Float64
    # `randomforest.hpp:38`
    var median_abs_error: Float64


def set_all_rf_metrics(
    rf_type: Int,
    accuracy: Float32,
    mean_abs_error: Float64,
    mean_squared_error: Float64,
    median_abs_error: Float64,
) -> RF_metrics:
    """`ML::set_all_rf_metrics`, `randomforest.cu:588-601`."""
    return RF_metrics(
        rf_type=rf_type,
        accuracy=accuracy,
        mean_abs_error=mean_abs_error,
        mean_squared_error=mean_squared_error,
        median_abs_error=median_abs_error,
    )


def set_rf_metrics_classification(accuracy: Float32) -> RF_metrics:
    """`ML::set_rf_metrics_classification`, `randomforest.cu:608-611`.

    The three regression fields are set to -1.0, which is a SENTINEL and
    not a measurement -- a caller reading `mean_squared_error` off a
    classification result gets -1.0, not zero and not an error.
    """
    return set_all_rf_metrics(CLASSIFICATION, accuracy, -1.0, -1.0, -1.0)


def set_rf_metrics_regression(
    mean_abs_error: Float64,
    mean_squared_error: Float64,
    median_abs_error: Float64,
) -> RF_metrics:
    """`ML::set_rf_metrics_regression`, `randomforest.cu:620-626`.

    `accuracy` is set to -1.0 for the same reason.
    """
    return set_all_rf_metrics(
        REGRESSION,
        -1.0,
        mean_abs_error,
        mean_squared_error,
        median_abs_error,
    )


def print_metrics(rf_metrics: RF_metrics):
    """`ML::print(const RF_metrics)`, `randomforest.cu:633-641`.

    Renamed; DEVIATION 119f. Theirs logs at DEBUG level through
    `CUML_LOG_DEBUG` and this implementation has no logger, so it prints.
    """
    if rf_metrics.rf_type == CLASSIFICATION:
        print("Accuracy:", rf_metrics.accuracy)
    elif rf_metrics.rf_type == REGRESSION:
        print("Mean Absolute Error:", rf_metrics.mean_abs_error)
        print("Mean Squared Error:", rf_metrics.mean_squared_error)
        print("Median Absolute Error:", rf_metrics.median_abs_error)


# ---------------------------------------------------------------------------
# RF_params -- `randomforest.hpp:52-86`, `randomforest.cu:790-838`
# ---------------------------------------------------------------------------


@fieldwise_init
struct RF_params(ImplicitlyCopyable, Movable):
    """`ML::RF_params`, `randomforest.hpp:52-86`.

    Their six members in their order. Note that their comment block for
    `tree_params` is misplaced in the header (`randomforest.hpp:72-78`:
    the "Decision tree training hyper parameter struct" comment sits
    above `seed`, and `tree_params` at `:85` is undocumented) -- kept as
    a curiosity, not copied.
    """

    # `randomforest.hpp:56` -- number of decision trees in the forest
    var n_trees: Int32
    # `randomforest.hpp:67` -- if false the whole dataset builds every tree
    var bootstrap: Bool
    # `randomforest.hpp:71` -- ratio of rows used per tree; IGNORED and
    # forcibly reset to 1.0 when bootstrap is false (`randomforest.cuh:304-308`)
    var max_samples: Float32
    # `randomforest.hpp:78` -- random seed, uint64_t
    var seed: UInt64
    # `randomforest.hpp:84` -- see DEVIATION 117
    var n_streams: Int32
    # `randomforest.hpp:85`
    var tree_params: DecisionTreeParams

    def validity_check(self) raises:
        """`ML::validity_check(const RF_params)`, `randomforest.cu:794-801`.

        Their three asserts, in their order, with their messages. Note
        that this does NOT recurse into `tree_params` -- the tree half is
        validated separately by `DT::validity_check` when
        `set_tree_params` runs (`decisiontree.cu:71`).
        """
        if not (self.n_trees > 0):
            raise Error("Invalid n_trees " + String(self.n_trees))
        if not ((self.max_samples > 0) and (self.max_samples <= 1.0)):
            raise Error(
                "max_samples value "
                + String(self.max_samples)
                + " outside permitted (0, 1] range"
            )
        if not (self.n_streams > 0):
            raise Error("Invalid n_streams " + String(self.n_streams))

    def check(self) raises:
        """Refuse what is not honored, by name.

        An option that is present and ignored is worse than one that is
        absent: absent fails loudly, ignored fails silently.

        `n_streams` is the one field a caller can set today and get
        something other than what they asked for. `set_rf_params` clamps
        it the way THEIR non-OpenMP build clamps it
        (`randomforest.cu:584` with `randomforest.cuh:41-42`), but a
        caller who builds `RF_params` field by field goes around that
        clamp, so it is refused here.

        The TRAINING fields are honored: `Builder` builds the objective
        from `params` at `builder.cuh:592-596`'s call site, so
        `min_samples_leaf`, `split_criterion` and `min_impurity_decrease`
        reach the device from here and nowhere else. `criteria_check`
        arm F holds them to it.
        """
        # `n_streams` IS honored since DEVIATION 117 was implemented: the
        # forest loop pipelines that many trees over the one Metal queue,
        # matching their omp/stream pool (`randomforest.cuh:336-367`).
        # The refusal that stood here guarded the serial implementation and is gone
        # with it; no output bit depends on the value, because their
        # per-tree and per-node RNG is a pure hash of (seed, treeid[,
        # nodeid]) (`randomforest.cuh:120-122`,
        # `kernels/builder_kernels.cuh:88`) -- the fingerprint probe holds
        # K=1 and K=4 to identical forests.
        self.tree_params.check()
        self.validity_check()

def set_rf_params(
    max_depth: Int32,
    max_leaves: Int32,
    max_features: Float32,
    max_n_bins: Int32,
    min_samples_leaf: Int32,
    min_samples_split: Int32,
    min_impurity_decrease: Float32,
    bootstrap: Bool,
    n_trees: Int32,
    max_samples: Float32,
    seed: UInt64,
    split_criterion: Int,
    cfg_n_streams: Int32,
    max_batch_size: Int32,
) raises -> RF_params:
    """`ML::set_rf_params`, declared `randomforest.hpp:231-244`, defined
    `randomforest.cu:803-838`.

    THIS FUNCTION HAS NO DEFAULT ARGUMENTS in their header. Every value
    is supplied by the caller, and the caller that matters is
    `randomforest_common.pyx:539-554`. That is why the default table at
    the top of this file exists.

    Their body, line for line (`randomforest.cu:818-837`):
      * build `tree_params` through `DT::set_tree_params`, which
        validates the tree half
      * copy n_trees / bootstrap / max_samples / seed
      * `n_streams = min(cfg_n_streams, omp_get_max_threads())` -- the
        omp term models their host worker threads and drops out under
        the pipelined loop (DEVIATION 117, IMPLEMENTED)
      * clamp `n_streams` down to `n_trees` if there are fewer trees
        than streams (`randomforest.cu:585`) -- KEPT
      * `validity_check`
    """
    var tree_params = DecisionTreeParams(
        max_depth=max_depth,
        max_leaves=max_leaves,
        max_features=max_features,
        max_n_bins=max_n_bins,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        split_criterion=split_criterion,
        min_impurity_decrease=min_impurity_decrease,
        max_batch_size=max_batch_size,
    )
    set_tree_params(
        tree_params,
        cfg_max_depth=max_depth,
        cfg_max_leaves=max_leaves,
        cfg_max_features=max_features,
        cfg_max_n_bins=max_n_bins,
        cfg_min_samples_leaf=min_samples_leaf,
        cfg_min_samples_split=min_samples_split,
        cfg_min_impurity_decrease=min_impurity_decrease,
        cfg_split_criterion=split_criterion,
        cfg_max_batch_size=max_batch_size,
    )
    # `randomforest.cu:584` -- min(cfg_n_streams, omp_get_max_threads()).
    # That clamp models the HOST WORKER THREADS their omp fan-out needs,
    # one per stream. The pipelined loop (DEVIATION 117) drives every
    # slot from one host thread, so there is no thread count to clamp to
    # and the omp term drops out; what survives is `randomforest.cu:585`,
    # the clamp to the tree count. (The old text here modeled their
    # non-OpenMP `#else` build, which pins n_streams to 1 -- that was the
    # serial implementation's story and it is gone with it.)
    var n_streams = cfg_n_streams
    if n_trees < n_streams:
        n_streams = n_trees
    var rf_params = RF_params(
        n_trees=n_trees,
        bootstrap=bootstrap,
        max_samples=max_samples,
        seed=seed,
        n_streams=n_streams,
        tree_params=tree_params,
    )
    rf_params.validity_check()
    return rf_params


# ---------------------------------------------------------------------------
# max_features -- `randomforest_common.pyx:156-174`
# ---------------------------------------------------------------------------
# Their Python accepts an int, a float, None, 'sqrt' or 'log2'. Mojo has
# no such union, so the five arms are five entry points with their
# names. Every one returns a RATIO in float64, which their Cython then
# narrows to float32 (`randomforest_common.pyx:516`) -- so callers here
# narrow at the same place, not earlier.

comptime MAX_FEATURES_SQRT: Int = 0
comptime MAX_FEATURES_LOG2: Int = 1
comptime MAX_FEATURES_NONE: Int = 2


def compute_max_features_sqrt(n_cols: Int) -> Float64:
    """`randomforest_common.pyx:164-165` -- `math.sqrt(n_cols) / n_cols`.

    `sqrt` is left to `std.math`: IEEE-754 requires it correctly
    rounded, so libm cannot disagree.
    """
    return sqrt(Float64(n_cols)) / Float64(n_cols)


def compute_max_features_log2(n_cols: Int) -> Float64:
    """`randomforest_common.pyx:166-167` -- `math.log2(n_cols) / n_cols`.

    THE KNIFE EDGE: this ratio is narrowed to float32, multiplied back by
    `n_cols` and TRUNCATED to an int column count (`builder.cuh:240`,
    `n_sampled_cols` below). One ulp low at a power of two turns 4.0 into
    3.9999998 and takes a column away.

    HISTORY. The first implementation called `std.math.log2`, which this repository
    measured at ~5e-8 absolute error on the float64 host path -- enough to
    cross that edge. The recorded fix was the host libm's `log2` through
    `external_call` (CPython's `math.log2` is libm's, so libm was the
    oracle). Measured then: libm and `std.math.log2` disagree at the bit
    level on 4051 of the 4095 integer inputs in [2, 4096], first at 3, and
    on none of them does the disagreement reach the column count.

    NOW (DEVIATION 2261, 2026-09-08, IDENTITY_PATHS row 18 closed): the
    library's own `portable_log2_64` -- `portable_log64`'s Cephes reduction
    with `log2.c`'s exponent re-entry, fma and basic ops only, so it is the
    same bits on every host and every device, and it is EXACT at every
    power of two by construction (`checks/numerics.mojo`). No libm on any
    host is consulted, so macOS-vs-glibc last-bit differences can no
    longer pick the column count. Accuracy bound: within 2 ulp of libm on
    [2, 4096], gated in `ensemble/checks/predict_check.mojo`, which ALSO
    asserts that the truncated column count equals the exact integer
    `bit_length(n_cols) - 1` for every `n_cols` in [2, 4096] -- the proof
    that the replacement is inert where it matters. The float spelling is
    kept because the result is a Float64 fraction consumed as a ratio
    elsewhere (`randomforest_common.pyx:516` narrows it to float32).
    """
    return portable_log2_64(Float64(n_cols)) / Float64(n_cols)


def compute_max_features_int(max_features: Int, n_cols: Int) -> Float64:
    """`randomforest_common.pyx:160-161` -- `max_features / n_cols`.

    Python's `/` is true division even on two ints, so this is float64.
    """
    return Float64(max_features) / Float64(n_cols)


def compute_max_features_float(max_features: Float64) -> Float64:
    """`randomforest_common.pyx:162-163` -- returned unchanged."""
    return max_features


def compute_max_features_none() -> Float64:
    """`randomforest_common.pyx:168-169` -- 1.0."""
    return 1.0


def compute_max_features(kind: Int, n_cols: Int) raises -> Float64:
    """The three STRING/None arms behind one dispatch, so a caller that
    holds `'sqrt'` as a value can pass it through."""
    if kind == MAX_FEATURES_SQRT:
        return compute_max_features_sqrt(n_cols)
    if kind == MAX_FEATURES_LOG2:
        return compute_max_features_log2(n_cols)
    if kind == MAX_FEATURES_NONE:
        return compute_max_features_none()
    raise Error(
        "Expected `max_features` to be an int, float, None, or one of"
        " ['sqrt', 'log2']. Got "
        + String(kind)
        + " instead."
    )


def n_sampled_cols(max_features: Float32, n_cols: Int) -> Int32:
    """`builder.cuh:240` -- `max(1, IdxT(params.max_features * n_cols))`.

    Not in the estimator surface; restated HERE because it is the
    consumer that makes `max_features`'s last bit matter, and a reader
    of the table above needs to see the truncation to understand it. The
    multiply is float32 (`float * int` promotes the int) and the cast
    truncates toward zero.
    """
    var k = Int32(max_features * Float32(n_cols))
    if k < 1:
        return 1
    return k


# ---------------------------------------------------------------------------
# Shipped defaults -- what a Python user actually gets
# ---------------------------------------------------------------------------


def min_samples_leaf_fraction(fraction: Float64, n_rows: Int) raises -> Int32:
    """`randomforest_common.pyx:520-523`, the FLOAT arm:

        min_samples_leaf = (
            self.min_samples_leaf if isinstance(self.min_samples_leaf, int)
            else math.ceil(self.min_samples_leaf * n_rows))

    A Python caller may pass `min_samples_leaf` as a fraction of the
    training set and get an absolute count back, resolved at fit time
    against `n_rows`. Their C++ `DecisionTreeParams::min_samples_leaf` is
    an `int` (`decisiontree.hpp:39`) and never sees the fraction.

    Mojo has no `int | float` parameter, so the two arms are two entry
    points rather than one: the integer arm IS just passing the Int32, and
    this is the other. `ceil`, not round and not truncate.
    """
    if not (fraction > 0.0):
        raise Error(
            "min_samples_leaf fraction must be positive, got "
            + String(fraction)
        )
    var x = fraction * Float64(n_rows)
    var f = Float64(Int(x))
    var c = Int(f) if x == f else Int(f) + 1
    return Int32(c)


def min_samples_split_fraction(
    fraction: Float64, n_rows: Int
) raises -> Int32:
    """`randomforest_common.pyx:524-527`, the FLOAT arm:

        min_samples_split = (
            self.min_samples_split if isinstance(..., int)
            else max(2, math.ceil(self.min_samples_split * n_rows)))

    Same shape as `min_samples_leaf_fraction` with `max(2, ...)` on top --
    their `validity_check` refuses anything below 2 (`decisiontree.cu:33`),
    so the floor is what keeps a small fraction from failing that check
    rather than a separate opinion about small splits.
    """
    var c = Int(min_samples_leaf_fraction(fraction, n_rows))
    return Int32(2) if c < 2 else Int32(c)


def check_random_seed(random_state: Int) raises -> UInt64:
    """`internals/validation.py:73-79`.

        if random_state < 0 or random_state >= 2**32:
            raise ValueError(
                f"Expected `0 <= random_state <= 2**32 - 1`, ...")

    WHY THIS MATTERS MORE THAN IT LOOKS. Their per-tree seed chain folds
    the user seed in ONE round of `fnv1a32` (`randomforest.cuh:121` calls
    `fnv1a32` directly, not `fnv1a32_combine`), so the high 32 bits are
    DISCARDED. That is lossless only because this check ran first and
    capped the seed below 2^32. A caller who reaches the C API directly
    silently loses half their seed, and this implementation reproduces that
    truncation faithfully (`random_utils.mojo:107-120`).

    So this is not a bounds check for its own sake -- it is the reason the
    truncation in the reference is harmless, and a caller building `RF_params` by
    hand should run it. `RF_params.seed` stays a full UInt64 because their
    C++ field is a `uint64_t`; the restriction is the Python layer's.

    Their `random_state=None` arm draws a seed from numpy. Ours does not
    have one: `default_rf_params_*` uses 0, which is what
    `randomforest_common.pyx:517` maps None to. Unseeded does not mean
    randomly seeded on either side.
    """
    if random_state < 0:
        raise Error(
            "Expected `0 <= random_state <= 2**32 - 1`, got "
            + String(random_state)
        )
    if UInt64(random_state) >= UInt64(4294967296):
        raise Error(
            "Expected `0 <= random_state <= 2**32 - 1`, got "
            + String(random_state)
        )
    return UInt64(random_state)


def class_weight_uniform_host(n_classes: Int) -> List[Float64]:
    """`common/classification.py:70-72` -- the `class_weight is None` arm,
    `np.ones(n_classes, dtype=np.float64)`."""
    var w = List[Float64]()
    for _ in range(n_classes):
        w.append(Float64(1.0))
    return w^


def class_weight_balanced_host(
    n_classes: Int,
    y_ind: List[Int32],
    sample_weight: List[Float32] = List[Float32](),
) raises -> List[Float64]:
    """`common/classification.py:73-80` -- the `"balanced"` arm:

        counts  = cp.bincount(y_ind, weights=sample_weight)
        weights = (counts.sum() / (n_classes * counts)).astype(dtype)

    NOTE THE WEIGHTED BINCOUNT. `balanced_with_sample_weight` defaults
    True (`:15`), and their own comment says why: some cuml estimators
    "weren't doing this and we may need to maintain this bug for a bit."
    Random forest is not one of those -- `randomforestclassifier.py:279`
    takes the default -- so a class's count here is the SUM OF ITS
    SAMPLE WEIGHTS, not its row count.

    THE NARROWING IS PART OF THIS ARM AND NOT OF THE OTHERS. `.astype`
    rounds these weights to float32 before they are ever applied, while
    the uniform and explicit arms stay float64 until the `take` at `:97`.
    That asymmetry is the reference's; it is kept rather than smoothed,
    because a weight is a multiplier on a histogram accumulation and the
    two orders do not round the same.

    A class with zero total weight divides by zero and yields `inf`,
    exactly as theirs does -- no guard on either side.
    """
    var counts = List[Float64]()
    for _ in range(n_classes):
        counts.append(Float64(0.0))
    var weighted = len(sample_weight) > 0
    for i in range(len(y_ind)):
        var k = Int(y_ind[i])
        if k < 0 or k >= n_classes:
            raise Error(
                "y_ind holds " + String(k) + ", outside [0, n_classes)"
            )
        counts[k] += Float64(sample_weight[i]) if weighted else Float64(1.0)
    var total = Float64(0.0)
    for k in range(n_classes):
        total += counts[k]
    var w = List[Float64]()
    for k in range(n_classes):
        var v = total / (Float64(n_classes) * counts[k])
        # `.astype(dtype)` -- dtype is float32 here
        w.append(Float64(Float32(v)))
    return w^


def class_weight_explicit_host(
    n_classes: Int, weights: List[Float64]
) raises -> List[Float64]:
    """`common/classification.py:81-91` -- the dict arm.

    Theirs looks each class up in a mapping and leaves the ones it does
    not find at 1.0, then raises if SOME classes were missing and the
    mapping's size does not account for the rest:

        if unweighted and (n_classes - len(unweighted)) != len(class_weight):
            raise ValueError(f"The classes, ..., are not in class_weight")

    A Mojo `Dict` keyed by an arbitrary label type has no counterpart here
    -- this implementation's labels are already the indices `y_ind` holds -- so the
    mapping becomes a full per-class vector and the partial-coverage error
    cannot arise. What CAN arise is the wrong length, which is refused.

    Their `'balanced_subsample'` is refused by name for random forest
    (`randomforestclassifier.py:173-176`); there is no string argument
    here to refuse, and no subsample arm to reach.
    """
    if len(weights) != n_classes:
        raise Error(
            "class_weight must hold one weight per class: got "
            + String(len(weights))
            + " for "
            + String(n_classes)
            + " classes"
        )
    return weights.copy()


def apply_class_weight_host(
    class_weight: List[Float64],
    y_ind: List[Int32],
    sample_weight: List[Float32] = List[Float32](),
) raises -> List[Float32]:
    """`common/classification.py:93-100`:

        if (weights != 1).any():
            if sample_weight is None:
                sample_weight = cp.asarray(weights, dtype).take(y_ind)
            else:
                sample_weight = sample_weight.copy()
                for ind, weight in enumerate(weights):
                    sample_weight[y_ind == ind] *= weight

    THE `any()` GUARD IS LOAD-BEARING, not an optimization. When every
    weight is exactly 1 theirs returns `sample_weight` UNCHANGED -- which,
    when none was passed, is None. Downstream that is the difference
    between a weighted fit and an unweighted one:
    `RowSampler::use_weighted_bootstrap` (`randomforest.cuh:214`) tests
    the pointer, not the values, so materialising a vector of ones would
    silently move a default fit onto the weighted-bootstrap arm. Ours
    returns an EMPTY list for the same reason, which is what
    `has_sample_weight` reads.
    """
    var any_non_unit = False
    for k in range(len(class_weight)):
        if class_weight[k] != Float64(1.0):
            any_non_unit = True
    if not any_non_unit:
        return sample_weight.copy()

    var out = List[Float32]()
    var weighted = len(sample_weight) > 0
    for i in range(len(y_ind)):
        var k = Int(y_ind[i])
        if k < 0 or k >= len(class_weight):
            raise Error(
                "y_ind holds " + String(k) + ", outside [0, n_classes)"
            )
        if weighted:
            # `:99` -- multiply the caller's weight IN PLACE
            out.append(sample_weight[i] * Float32(class_weight[k]))
        else:
            # `:97` -- take, so the weight is narrowed once, here
            out.append(Float32(class_weight[k]))
    return out^


def preprocess_labels_host(
    n_rows: Int, mut labels: List[Int32]
) raises -> Dict[Int32, Int32]:
    """`preprocess_labels_host`, `randomforest.cu:113-131`.

        for (int i = 0; i < n_rows; i++) {
          ret = labels_map.insert(pair<int,int>(labels[i], n_unique_labels));
          if (ret.second) { n_unique_labels += 1; }
          labels[i] = ret.first->second;   // IN-PLACE
        }

    THE MAPPING IS BY FIRST APPEARANCE, NOT BY SORTED ORDER, and that is
    easy to get wrong because `std::map` IS sorted -- but the dense index
    comes from `n_unique_labels`, which increments only when `insert`
    actually inserted, so it counts the order labels were FIRST SEEN.
    `[7, 3, 7, 3]` becomes `[0, 1, 0, 1]`, not `[1, 0, 1, 0]`.

    Their Python layer does its own label encoding and never calls this;
    it is a C-API helper, and it is implemented because it is part of that
    surface, not because anything here needs it.

    `verbosity` is dropped -- this implementation has no logger (DEVIATION 119f).
    """
    if len(labels) < n_rows:
        raise Error(
            "labels holds "
            + String(len(labels))
            + " values but n_rows is "
            + String(n_rows)
        )
    var labels_map = Dict[Int32, Int32]()
    var n_unique_labels = Int32(0)
    for i in range(n_rows):
        var key = labels[i]
        if key in labels_map:
            labels[i] = labels_map[key]
        else:
            # `:124-125` -- insert succeeded, so this is a NEW label
            labels_map[key] = n_unique_labels
            labels[i] = n_unique_labels
            n_unique_labels += 1
    return labels_map^


def postprocess_labels_host(
    n_rows: Int, mut labels: List[Int32], labels_map: Dict[Int32, Int32]
) raises:
    """`postprocess_labels_host`, `randomforest.cu:140-161`.

        reverse_map.resize(labels_map.size());
        for (it = labels_map.begin(); it != labels_map.end(); it++)
          reverse_map[it->second] = it->first;
        for (int i = 0; i < n_rows; i++)
          labels[i] = reverse_map[labels[i]];

    The iteration order of their `std::map` does not matter here --
    `reverse_map` is INDEXED by the dense value, so any order fills the
    same array. That is why a Mojo `Dict`, which is not ordered, is a
    faithful stand-in for their `std::map` at this call site and would
    not be at a call site that walked it in key order.

    Theirs indexes `reverse_map[labels[i]]` with no bounds check, so a
    label outside the map reads out of bounds; ours refuses.
    """
    if len(labels) < n_rows:
        raise Error(
            "labels holds "
            + String(len(labels))
            + " values but n_rows is "
            + String(n_rows)
        )
    var n_unique = len(labels_map)
    var reverse_map = List[Int32]()
    for _ in range(n_unique):
        reverse_map.append(Int32(0))
    for entry in labels_map.items():
        reverse_map[Int(entry.value)] = entry.key
    for i in range(n_rows):
        var v = Int(labels[i])
        if v < 0 or v >= n_unique:
            raise Error(
                "label " + String(v) + " is outside the labels_map"
            )
        labels[i] = reverse_map[v]


def default_rf_params_classifier(n_cols: Int) raises -> RF_params:
    """`RandomForestClassifier.__init__`, `randomforestclassifier.py:209-230`,
    marshalled through `randomforest_common.pyx:477-554`.

    `max_features='sqrt'` needs `n_cols`, which is why this takes one --
    their Python needs it too (`randomforest_common.pyx:516`).
    `split_criterion='gini'` maps to GINI
    (`randomforest_common.pyx:105-106`). `n_streams` is 4 in their
    default and is passed as 4 here so their clamp is the thing that
    reduces it, not a value this implementation quietly substituted.
    """
    return set_rf_params(
        max_depth=INT32_MAX,
        max_leaves=-1,
        max_features=Float32(
            compute_max_features(MAX_FEATURES_SQRT, n_cols)
        ),
        max_n_bins=128,
        min_samples_leaf=1,
        min_samples_split=2,
        min_impurity_decrease=0.0,
        bootstrap=True,
        n_trees=100,
        max_samples=1.0,
        seed=0,
        split_criterion=GINI,
        cfg_n_streams=4,
        max_batch_size=4096,
    )


def default_rf_params_regressor() raises -> RF_params:
    """`RandomForestRegressor.__init__`, `randomforestregressor.py:153-172`.

    Differs from the classifier in exactly two places:
    `max_features=1.0` (`randomforestregressor.py:162`) and
    `split_criterion='mse'` -> MSE (`randomforestregressor.py:157`,
    `randomforest_common.pyx:109-110`). No `n_cols` is needed because
    1.0 is not a function of the column count.
    """
    return set_rf_params(
        max_depth=INT32_MAX,
        max_leaves=-1,
        max_features=Float32(compute_max_features_float(1.0)),
        max_n_bins=128,
        min_samples_leaf=1,
        min_samples_split=2,
        min_impurity_decrease=0.0,
        bootstrap=True,
        n_trees=100,
        max_samples=1.0,
        seed=0,
        split_criterion=MSE,
        cfg_n_streams=4,
        max_batch_size=4096,
    )


# ---------------------------------------------------------------------------
# RandomForestMetaData -- `randomforest.hpp:102-111`
# ---------------------------------------------------------------------------


@fieldwise_init
struct RandomForestMetaData[dtype: DType, label_dtype: DType](
    Copyable, Movable
):
    """`ML::RandomForestMetaData<T, L>`, `randomforest.hpp:102-111`.

    `L` is REAL here, unlike on `TreeMetaDataNode` -- it is the type
    `predict` writes (`randomforest.cuh:386`) and the type `score`
    compares (`randomforest.cuh:453`). Their four typedefs at
    `randomforest.hpp:142-143, 248-249` are (float,int), (double,int),
    (float,float), (double,double).

    `trees` is a `vector<shared_ptr<...>>` in their header; DEVIATION
    119f.
    """

    # `randomforest.hpp:104`
    var trees: List[TreeMetaDataNode[Self.dtype]]
    # `randomforest.hpp:105`
    var rf_params: RF_params
    # `randomforest.hpp:110` -- number of features in the training data,
    # `= 0` in their header and set by `fit` (`randomforest.cuh:334`)
    var n_features: Int32

    # --- OOB. NOT in their C++ struct ------------------------------------
    # These are Python ATTRIBUTES on the estimator, set by
    # `_compute_oob_score` (`randomforest_common.pyx:741-753`): the C++
    # side only ever fills the mask buffer. This implementation has no Python layer,
    # so they land on the thing a fit returns. DEVIATION 311.
    #
    # `has_oob` is False unless `fit_forest(oob_score=True)` ran, and the
    # three fields below are meaningless when it is False. Their absence
    # is `hasattr(self, 'oob_score_')` on the Python side
    # (`:276`, `:299`).
    var has_oob: Bool
    # `:748` / `:753` -- accuracy for a classifier, R^2 for a regressor.
    var oob_score_: Float64
    # `:742` -- classifier only: the averaged per-class OOB probabilities,
    # n_rows x num_outputs, row-major.
    var oob_decision_function_: List[Float64]
    # `:750` -- regressor only: the averaged OOB prediction per row.
    var oob_prediction_: List[Float64]
    var feature_importances_: List[Scalar[Self.dtype]]
    # each tree's own normalized importances, n_trees x n_features (`compute_feature_importances_host`'s `per_tree`;
    # lane w4-core-owed: a batched Bagging's member trees); empty until a fit asks for importances
    var tree_importances_: List[Scalar[Self.dtype]]
    # The fit's user notices, an `ensemble/rf_notices.mojo` bit mask. Not
    # in their struct: cuML prints them from Python and C++; the bindings
    # raise them as Python warnings from this word.
    var notices: Int
    # The fit's tree loop (lane alm-forest, 2026-11-24; the estimator's
    # `fit_loop_`): the trees `fit_forest_prepared`'s loop built and the
    # loop region's time. Not in their struct; empty until a fit records it.
    var fit_loop: FitLoop

    def __init__(
        out self,
        var trees: List[TreeMetaDataNode[Self.dtype]],
        rf_params: RF_params,
        n_features: Int32,
    ):
        """Their three real members. The OOB fields default to absent,
        which is what `hasattr(self, 'oob_score_')` tests on the Python
        side (`randomforest_common.pyx:276`, `:299`) -- they exist only
        after `_compute_oob_score` has run."""
        self.trees = trees^
        self.rf_params = rf_params
        self.n_features = n_features
        self.has_oob = False
        self.oob_score_ = Float64(0.0)
        self.oob_decision_function_ = List[Float64]()
        self.oob_prediction_ = List[Float64]()
        self.feature_importances_ = List[Scalar[Self.dtype]]()
        self.tree_importances_ = List[Scalar[Self.dtype]]()
        self.notices = 0
        self.fit_loop = FitLoop.empty()


# ---------------------------------------------------------------------------
# class RandomForest -- `randomforest.cuh:229-483`
# ---------------------------------------------------------------------------


@fieldwise_init
struct RandomForest[dtype: DType, label_dtype: DType](
    ImplicitlyCopyable, Movable
):
    """`ML::RandomForest<T, L>`, `randomforest.cuh:229-483`.

    Their two protected members and their constructor
    (`randomforest.cuh:232-233, 259-260`), whose `cfg_rf_type` defaults
    to `RF_type::CLASSIFICATION`.
    """

    # `randomforest.cuh:232`
    var rf_params: RF_params
    # `randomforest.cuh:233` -- 0 classification, 1 regression
    var rf_type: Int

    def error_checking(self, n_rows: Int, n_cols: Int) raises:
        """`RandomForest::error_checking`, `randomforest.cuh:235-251`.

        The two `is_dev_ptr` asserts (`:243-250`) and the
        `predictions != nullptr` assert (`:238`) have no counterpart;
        DEVIATION 119c. The two that remain are theirs verbatim.
        """
        if not (n_rows > 0):
            raise Error("Invalid n_rows " + String(n_rows))
        if not (n_cols > 0):
            raise Error("Invalid n_cols " + String(n_cols))

    def fit[
        O: ObjectiveLike
    ](
        mut self,
        ctx: DeviceContext,
        mut x: DeviceBuffer[DType.float32],
        mut y: DeviceBuffer[O.LabelT],
        mut sample_weight: DeviceBuffer[DType.float32],
        n_rows: Int,
        n_cols: Int,
        n_unique_labels: Int,
        scales: BinScales = BinScales(1.0, 1.0),
        sample_weight_host: List[Float32] = List[Float32](),
        row_major: Bool = False,
    ) raises -> RandomForestMetaData[O.DataT, O.LabelT] where (
        O.DataT == DType.float32
    ):
        """`RandomForest::fit`, `randomforest.cuh:286-370`.

        THIS USED TO RAISE. The body is now `fit_forest`, which IS the implementation
        of their `:286-370` -- error checking, `n_sampled_rows`, quantiles
        once for the whole forest, the row sampler, and the per-tree loop.
        It is a free function because the objective type has to come from
        somewhere and `RandomForest[T, L]` carries only two of the three
        types a fit needs; this method is the estimator-shaped door onto it
        and takes the third as a parameter.

        `self.rf_params` is passed by reference and CAN BE MUTATED, exactly
        as theirs is: their `:301-306` overwrites `max_samples` to 1.0 with
        a warning when `bootstrap` is off. A caller that reads the params
        back afterwards sees the corrected value on both sides.
        """
        return fit_forest[O](
            ctx,
            x,
            y,
            sample_weight,
            n_rows,
            n_cols,
            n_unique_labels,
            self.rf_params,
            scales,
            sample_weight_host,
            row_major,
        )

    def predict_host(
        self,
        input: List[Scalar[Self.dtype]],
        n_rows: Int,
        n_cols: Int,
        mut predictions: List[Scalar[Self.label_dtype]],
        forest: RandomForestMetaData[Self.dtype, Self.label_dtype],
    ) raises:
        """`RandomForest::predict`, `randomforest.cuh:382-436`.

        `input` is ROW-MAJOR
        (`randomforest.cuh:375`, and the indexing at `:407` proves it).
        """
        self.error_checking(n_rows, n_cols)
        # `randomforest.cu:482` -- the C-API wrapper's assert, hoisted
        # here because this implementation has no separate wrapper layer.
        if len(forest.trees) == 0:
            raise Error("Cannot predict! No trees in the forest.")
        if len(predictions) < n_rows:
            raise Error(
                "predictions holds "
                + String(len(predictions))
                + " values but n_rows is "
                + String(n_rows)
            )
        if len(input) < n_rows * n_cols:
            raise Error(
                "input holds "
                + String(len(input))
                + " values but n_rows * n_cols is "
                + String(n_rows * n_cols)
            )

        # `randomforest.cuh:399` -- row_size is n_cols, so the row stride
        # is the column count: ROW-MAJOR.
        var row_size = n_cols
        # `randomforest.cuh:403` -- num_outputs comes from TREE 0 and
        # from nowhere else.
        var num_outputs = Int(forest.trees[0].num_outputs)
        if num_outputs < 1:
            raise Error(
                "mojolearn: internal error in the forest predict: the first tree has "
                + String(num_outputs)
                + " outputs, and every row's prediction is sized from it, so it"
                " must be >= 1; please report it"
            )
        # `randomforest.cuh:404` -- the loop bound is rf_params.n_trees,
        # NOT trees.size(). If a caller hands in a forest with fewer
        # trees than n_trees claims, theirs reads out of bounds; ours
        # refuses.
        var n_trees = Int(self.rf_params.n_trees)
        if len(forest.trees) < n_trees:
            raise Error(
                "mojolearn: internal error in the forest predict: n_trees is "
                + String(n_trees)
                + " but the forest holds "
                + String(len(forest.trees))
                + " trees; please report it"
            )

        for row_id in range(n_rows):
            # `randomforest.cuh:403` -- ZERO-INITIALIZED once per ROW,
            # and every tree ADDS into it (`decisiontree.cuh:387`).
            var row_prediction = List[Scalar[Self.dtype]]()
            for _ in range(num_outputs):
                row_prediction.append(0)
            for i in range(n_trees):
                # `randomforest.cuh:405-412` -- one row at a time, with
                # the pointer offset their `&h_input[row_id * row_size]`
                # produces.
                DecisionTree.predict(
                    forest.trees[i],
                    input,
                    1,
                    n_cols,
                    row_prediction,
                    num_outputs,
                    rows_offset=row_id * row_size,
                    preds_offset=0,
                )
            # `randomforest.cuh:414-416` -- divide by n_trees BEFORE the
            # argmax.
            for k in range(num_outputs):
                row_prediction[k] = row_prediction[k] / Scalar[Self.dtype](
                    n_trees
                )
            if self.rf_type == CLASSIFICATION:
                # `randomforest.cuh:417-427`. best_class starts at 0 and
                # best_prob at 0.0, and the update is STRICT `>`: a tie
                # keeps the LOWER class index, and an all-non-positive
                # row answers class 0 rather than failing.
                var best_class: Int = 0
                var best_prob = Scalar[Self.dtype](0.0)
                for k in range(num_outputs):
                    if row_prediction[k] > best_prob:
                        best_class = k
                        best_prob = row_prediction[k]
                predictions[row_id] = Scalar[Self.label_dtype](best_class)
            else:
                # `randomforest.cuh:429` -- output 0 only.
                predictions[row_id] = row_prediction[0].cast[
                    Self.label_dtype
                ]()

    def predict_proba_host(
        self,
        input: List[Scalar[Self.dtype]],
        n_rows: Int,
        n_cols: Int,
        mut probabilities: List[Scalar[Self.dtype]],
        forest: RandomForestMetaData[Self.dtype, Self.label_dtype],
    ) raises:
        """`RandomForestClassifier.predict_proba`,
        `randomforestclassifier.py:357-...`.

        THIS IS `predict` STOPPED ONE LINE EARLY. Their `predict`
        (`randomforest.cuh:403-427`) zero-inits a row vector, lets every
        tree ADD its leaf vector into it (`decisiontree.cuh:387`), divides
        by `n_trees` at `:414-416`, and only THEN takes the argmax at
        `:417-427`. The divided vector is the class-probability estimate,
        so `predict_proba` is that vector and `predict` is its argmax --
        which is why they can never disagree.

        Their Python routes this through nvForest rather than through
        `RandomForest::predict`, and nvForest is DEVIATION 119b's declined
        path; this walks the trees on the host instead. Same definition,
        same value, different executor -- the same substitution the OOB
        pass makes for its per-tree predictions (DEVIATION 311).

        CLASSIFIER ONLY, as theirs is: `predict_proba` is defined on
        `RandomForestClassifier` and not on the regressor.
        """
        if self.rf_type != CLASSIFICATION:
            raise Error(
                "predict_proba is defined on RandomForestClassifier only;"
                " cuML's regressor has no such method"
            )
        self.error_checking(n_rows, n_cols)
        if len(forest.trees) == 0:
            raise Error("Cannot predict! No trees in the forest.")
        var num_outputs = Int(forest.trees[0].num_outputs)
        if num_outputs < 1:
            raise Error(
                "forest.trees[0].num_outputs is " + String(num_outputs)
            )
        if len(probabilities) < n_rows * num_outputs:
            raise Error(
                "probabilities holds "
                + String(len(probabilities))
                + " values but n_rows * num_outputs is "
                + String(n_rows * num_outputs)
            )
        if len(input) < n_rows * n_cols:
            raise Error(
                "input holds "
                + String(len(input))
                + " values but n_rows * n_cols is "
                + String(n_rows * n_cols)
            )
        var n_trees = Int(self.rf_params.n_trees)
        if len(forest.trees) < n_trees:
            raise Error(
                "rf_params.n_trees is "
                + String(n_trees)
                + " but the forest holds "
                + String(len(forest.trees))
                + " trees"
            )

        for row_id in range(n_rows):
            # `randomforest.cuh:403`
            var row_prediction = List[Scalar[Self.dtype]]()
            for _ in range(num_outputs):
                row_prediction.append(0)
            # `:404-412`
            for i in range(n_trees):
                DecisionTree.predict(
                    forest.trees[i],
                    input,
                    1,
                    n_cols,
                    row_prediction,
                    num_outputs,
                    rows_offset=row_id * n_cols,
                    preds_offset=0,
                )
            # `:414-416` -- and STOP. No argmax.
            for k in range(num_outputs):
                probabilities[row_id * num_outputs + k] = row_prediction[
                    k
                ] / Scalar[Self.dtype](n_trees)

    @staticmethod
    def score_host(
        ref_labels: List[Scalar[Self.label_dtype]],
        n_rows: Int,
        predictions: List[Scalar[Self.label_dtype]],
        rf_type: Int = CLASSIFICATION,
    ) raises -> RF_metrics:
        """`RandomForest::score`, `randomforest.cuh:450-482`.

        Their body dispatches on `rf_type` to one of two raft
        primitives. Those live in a DIFFERENT checkout at a DIFFERENT
        pin -- rapidsai/raft `661a3b840c3300f95f053812a560c952c9d049a4`,
        `~/CascadeProjects/upstream/raft` -- and are cited as such:

          * classification: `raft::stats::accuracy`
            (`randomforest.cuh:461`), which is
            `stats/detail/scores.cuh:96-112`: count the elements where
            `predictions - ref == 0` and return
            `correctly_predicted * 1.0f / n` -- a FLOAT32 division of an
            unsigned long long by an int.
          * regression: `raft::stats::regression_metrics`
            (`randomforest.cuh:470-476`), which is
            `stats/detail/scores.cuh:158-217`: mean of `|diff|`, mean of
            `diff*diff`, and the median of the SORTED `|diff|` array,
            averaging the two middle elements when n is even
            (`scores.cuh:211-216`).

        Summation-order and allocation differences: DEVIATION 119e.
        """
        if not (n_rows > 0):
            raise Error("Invalid n_rows " + String(n_rows))
        if len(ref_labels) < n_rows or len(predictions) < n_rows:
            raise Error(
                "ref_labels/predictions must hold at least n_rows = "
                + String(n_rows)
                + " values"
            )
        if rf_type == CLASSIFICATION:
            # raft `scores.cuh:101-111`
            var correctly_predicted: Int = 0
            for i in range(n_rows):
                if predictions[i] - ref_labels[i] == 0:
                    correctly_predicted += 1
            var accuracy = (
                Float32(correctly_predicted) * Float32(1.0) / Float32(n_rows)
            )
            return set_rf_metrics_classification(accuracy)

        # raft `scores.cuh:127-141` (the sums) and `:203-216` (the median)
        var abs_diffs = List[Float64]()
        var abs_sum: Float64 = 0.0
        var sq_sum: Float64 = 0.0
        for i in range(n_rows):
            # raft `scores.cuh:116` -- `double diff = predictions[i] -
            # ref_predictions[i];`. BOTH OPERANDS ARE `T`, which is `float`
            # for `RandomForestRegressorF`, so THE SUBTRACTION IS FLOAT32
            # and only its result is widened. Widening first is a silent
            # improvement on them: the two sums might be excused by the
            # atomic ordering already priced in DEVIATION 119e, but the
            # median is a SELECTION, so a different low bit here returns a
            # different element, not a differently-rounded one.
            var diff = Float64(predictions[i] - ref_labels[i])
            var abs_diff = diff
            if abs_diff < 0.0:
                abs_diff = -abs_diff
            abs_sum += abs_diff
            sq_sum += diff * diff
            abs_diffs.append(abs_diff)
        var mean_abs_error = abs_sum / Float64(n_rows)
        var mean_squared_error = sq_sum / Float64(n_rows)
        sort(abs_diffs)
        var middle = n_rows // 2
        var median_abs_error: Float64
        if n_rows % 2 == 1:
            median_abs_error = abs_diffs[middle]
        else:
            median_abs_error = (
                abs_diffs[middle] + abs_diffs[middle - 1]
            ) / 2.0
        return set_rf_metrics_regression(
            mean_abs_error, mean_squared_error, median_abs_error
        )


# ---------------------------------------------------------------------------
# compute_feature_importances_host -- `randomforest.cu:797-860`

# ---------------------------------------------------------------------------
# store_bootstrap_mask's two device ops -- `randomforest.cuh:170-183`
# ---------------------------------------------------------------------------
# Theirs is a `thrust::fill` followed by a `thrust::scatter` of a
# `constant_iterator(true)`. Two ops there, two kernels here, in their
# order: the fill must complete before the scatter, because a row drawn
# twice must stay `true` and a row never drawn must end `false`.


def ftz_features_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    n: Int64,
):
    """NOT THEIRS. IDENTITY_PATHS row 10 for the feature matrix, DEVIATION
    1942 (2026-08-29): under NUMERIC_IDENTICAL the device copy of X is
    flushed IN PLACE, once, before any kernel reads it, so every value a
    quantile sort, a `lower_bound` bin lookup, a split partition or the
    host predict walk ever sees is the same value on a flush-to-zero
    backend (Apple) and on a denormal-honoring one (CUDA, HIP). The
    quantiles are COPIES of X values, so flushing X here also flushes
    every `quesval` a tree stores. Launched only under the pin; under
    FAST the kernel is never enqueued."""
    var i = Int(global_idx.x)
    if Int64(i) < n:
        x[unsafe_offset=i] = ftz(x[unsafe_offset=i])


def gather_rows_colmajor_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_src_rows: Int64,
    n_sel: Int64,
    n_cols: Int64,
):
    """NOT THEIRS (trees-apple3, the data session's row gather): `dst` is
    the COLUMN-major matrix of the `n_sel` rows `rows` names, copied from
    the column-major `src`. A pure copy of float32 bits: the bytes a host
    gather of the same rows stages."""
    var i = Int(global_idx.x)
    if Int64(i) < n_sel * n_cols:
        var c = i // Int(n_sel)
        var r = i - c * Int(n_sel)
        dst[unsafe_offset=i] = src[
            unsafe_offset = c * Int(n_src_rows) + Int(rows[unsafe_offset=r])
        ]


def launch_gather_rows_colmajor(
    ctx: DeviceContext,
    mut src: DeviceBuffer[DType.float32],
    mut rows: DeviceBuffer[DType.int32],
    mut dst: DeviceBuffer[DType.float32],
    n_src_rows: Int,
    n_sel: Int,
    n_cols: Int,
) raises:
    if n_sel <= 0 or n_cols <= 0:
        return
    log_launch_ctx(ctx, "session_gather_rows")
    ctx.enqueue_function[gather_rows_colmajor_kernel](
        src.unsafe_ptr(),
        rows.unsafe_ptr(),
        dst.unsafe_ptr(),
        Int64(n_src_rows),
        Int64(n_sel),
        Int64(n_cols),
        grid_dim=_ceildiv(n_sel * n_cols, 256),
        block_dim=256,
    )


def bootstrap_mask_fill_kernel(
    masks: MutPointer[UInt8, MutAnyOrigin],
    offset: Int64,
    n_rows: Int32,
):
    """`:180` -- `thrust::fill(policy, tree_mask, tree_mask + n_rows_,
    false)`."""
    var i = Int(global_idx.x)
    if i < Int(n_rows):
        masks[unsafe_offset = Int(offset) + i] = UInt8(0)


def bootstrap_mask_scatter_kernel(
    masks: MutPointer[UInt8, MutAnyOrigin],
    offset: Int64,
    rows: MutPointer[Int32, MutAnyOrigin],
    n_selected: Int32,
    n_rows: Int32,
):
    """`:181-185`:

        thrust::scatter(policy,
                        thrust::make_constant_iterator(true),
                        thrust::make_constant_iterator(true) + selected_rows.size(),
                        selected_rows.data(),
                        tree_mask);

    A scatter of a CONSTANT is idempotent, so the duplicate row ids a
    bootstrap draw produces are not a race: every writer writes the same
    byte. That is why theirs needs no atomic and neither does this.

    The `n_rows` bound has no counterpart -- theirs would scatter out of
    bounds on a bad row id and this refuses to. It cannot fire: every arm
    of `sample` produces ids in `[0, n_rows)`.
    """
    var i = Int(global_idx.x)
    if i < Int(n_selected):
        var r = Int(rows[unsafe_offset=i])
        if r >= 0 and r < Int(n_rows):
            masks[unsafe_offset = Int(offset) + r] = UInt8(1)



struct OobForestStore(Movable):
    """The forest's flat OOB model ON THE DEVICE (cpu4-forest): per-tree
    node offsets, and per node the column, the left child, the float32
    threshold and the float32 leaf row -- the arrays `rf_oob_rows_kernel`
    walks. Each finished tree is appended straight from its builder's
    device tree (`rf_oob_append_tree_kernel`), so the model is never
    flattened on the host nor uploaded. Allocated only when the fit asks
    for an OOB score; growth doubles the node arrays with a device copy
    and keeps the old ones alive until the fit's final drain."""

    var enabled: Bool
    var n_out: Int
    var cap: Int
    var used: Int
    var d_off: DeviceBuffer[DType.int32]
    var d_col: DeviceBuffer[DType.int32]
    var d_left: DeviceBuffer[DType.int32]
    var d_q: DeviceBuffer[DType.float32]
    var d_leaf: DeviceBuffer[DType.float32]
    var retired_i: List[DeviceBuffer[DType.int32]]
    var retired_f: List[DeviceBuffer[DType.float32]]

    def __init__(
        out self, ctx: DeviceContext, n_trees: Int, n_out: Int, enabled: Bool
    ) raises:
        self.enabled = enabled
        self.n_out = max(n_out, 1)
        self.cap = 4096 if enabled else 1
        self.used = 0
        self.d_off = ctx.enqueue_create_buffer[DType.int32](
            max(n_trees, 1) if enabled else 1
        )
        self.d_col = ctx.enqueue_create_buffer[DType.int32](self.cap)
        self.d_left = ctx.enqueue_create_buffer[DType.int32](self.cap)
        self.d_q = ctx.enqueue_create_buffer[DType.float32](self.cap)
        self.d_leaf = ctx.enqueue_create_buffer[DType.float32](
            self.cap * self.n_out
        )
        self.retired_i = List[DeviceBuffer[DType.int32]]()
        self.retired_f = List[DeviceBuffer[DType.float32]]()

    def _grow(mut self, ctx: DeviceContext, need: Int) raises:
        var cap = self.cap * 2
        while cap < need:
            cap *= 2
        var nc = ctx.enqueue_create_buffer[DType.int32](cap)
        var nl = ctx.enqueue_create_buffer[DType.int32](cap)
        var nq = ctx.enqueue_create_buffer[DType.float32](cap)
        var nf = ctx.enqueue_create_buffer[DType.float32](cap * self.n_out)
        if self.used > 0:
            log_launch_ctx(ctx, "copy_oob_forest_grow")
            ctx.enqueue_copy(
                dst_buf=nc.create_sub_buffer[DType.int32](0, self.used),
                src_buf=self.d_col.create_sub_buffer[DType.int32](
                    0, self.used
                ),
            )
            ctx.enqueue_copy(
                dst_buf=nl.create_sub_buffer[DType.int32](0, self.used),
                src_buf=self.d_left.create_sub_buffer[DType.int32](
                    0, self.used
                ),
            )
            ctx.enqueue_copy(
                dst_buf=nq.create_sub_buffer[DType.float32](0, self.used),
                src_buf=self.d_q.create_sub_buffer[DType.float32](
                    0, self.used
                ),
            )
            ctx.enqueue_copy(
                dst_buf=nf.create_sub_buffer[DType.float32](
                    0, self.used * self.n_out
                ),
                src_buf=self.d_leaf.create_sub_buffer[DType.float32](
                    0, self.used * self.n_out
                ),
            )
        swap(self.d_col, nc)
        swap(self.d_left, nl)
        swap(self.d_q, nq)
        swap(self.d_leaf, nf)
        self.retired_i.append(nc^)
        self.retired_i.append(nl^)
        self.retired_f.append(nq^)
        self.retired_f.append(nf^)
        self.cap = cap

    def append[
        dtype: DType
    ](
        mut self,
        ctx: DeviceContext,
        tree: MutPointer[SparseTreeNode[dtype], MutUntrackedOrigin],
        tree_leaves: MutPointer[Scalar[dtype], MutUntrackedOrigin],
        n_nodes: Int,
        tree_idx: Int,
    ) raises:
        """Enqueue tree `tree_idx`'s append. Call while the builder's
        device tree still holds it (before that builder's next leaf
        pass, which the in-order queue guarantees for every append
        enqueued at the tree's completion)."""
        if not self.enabled or n_nodes <= 0:
            return
        if self.used + n_nodes > self.cap:
            self._grow(ctx, self.used + n_nodes)
        comptime k_app = rf_oob_append_tree_kernel[dtype]
        log_launch_ctx(ctx, "oob_append_tree")
        ctx.enqueue_function[k_app](
            tree.unsafe_origin_cast[MutAnyOrigin](),
            tree_leaves.unsafe_origin_cast[MutAnyOrigin](),
            self.d_off.unsafe_ptr(),
            self.d_col.unsafe_ptr(),
            self.d_q.unsafe_ptr(),
            self.d_left.unsafe_ptr(),
            self.d_leaf.unsafe_ptr(),
            Int32(n_nodes),
            Int32(self.n_out),
            Int32(self.used),
            Int32(tree_idx),
            grid_dim=_ceildiv(max(n_nodes, 1), OOB_TPB),
            block_dim=OOB_TPB,
        )
        self.used += n_nodes


def _oob_append_from_builder[
    O: ObjectiveLike, sampled_labels: Bool, MONO: Bool = False, MISSING: Bool = False
](
    ctx: DeviceContext,
    mut store: OobForestStore,
    mut builder: Builder[O, sampled_labels, MONO, MISSING],
    n_nodes: Int,
    tree_idx: Int,
) raises:
    """A finished tree's append from the builder that grew it: its device
    tree is `leaf_d_tree` / `leaf_d_leaves` (`set_leaf_predictions` leaves
    it there)."""
    if not store.enabled:
        return
    store.append[O.DataT](
        ctx,
        builder.leaf_d_tree.unsafe_ptr()
        .unsafe_origin_cast[MutUntrackedOrigin]()
        .unsafe_bitcast[SparseTreeNode[O.DataT]](),
        builder.leaf_d_leaves.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        n_nodes,
        tree_idx,
    )


# (lane w707a) `_oob_multi_epilogue` moved unchanged to ensemble/oob_device.mojo `rf_oob_multi_epilogue`: the
# out-of-bag pass after a fit (ensemble/forest_auxiliary_device.mojo) scores a multi-output forest by the same body.


def compute_oob_score[
    O: ObjectiveLike
](
    ctx: DeviceContext,
    mut forest: RandomForestMetaData[O.DataT, O.LabelT],
    mut store: OobForestStore,
    sampler: RowSampler,
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[O.LabelT],
    n_rows: Int,
    n_cols: Int,
    row_major: Bool,
    host_x_addr: Int = 0,
    notices_to_stderr: Bool = True,
    label_codes: Int = 0,
    label_stride: Int = 1,
) raises where O.DataT == DType.float32:
    """`RandomForestClassifier/Regressor._compute_oob_score`,
    `randomforest_common.pyx:695-753`.

    A MULTI-OUTPUT objective (lane trees-multi2; `O.labels_are_planes` False,
    comptime): `y` holds row indices, so the epilogue reads the per-output
    codes (classifier, int32 rows x n_outputs at `label_codes`, `label_stride`
    class planes an output) or targets (regressor, the objective's
    [scales | targets] buffer at `label_codes`) instead
    (`_compute_oob_multi_epilogue`); the walk and the averaged predictions
    are the single-output pass's over the whole leaf row.

    Their loop, verbatim:

        oob_predictions = cp.zeros(output_shape, dtype=cp.float64)
        oob_counts      = cp.zeros(n_samples, dtype=cp.int32)
        for tree_idx in range(self.n_estimators):
            in_bag_mask = bootstrap_masks_cp[tree_idx]
            oob_mask    = ~in_bag_mask
            oob_predictions[oob_mask] += per_tree_preds[oob_mask, tree_idx]
            oob_counts[oob_mask] += 1
        valid_oob = oob_counts > 0
        ...
        oob_predictions[valid_oob] /= oob_counts[valid_oob]

    THE MASK IS INVERTED HERE (`:718`) and nowhere else: the buffer holds
    IN-BAG, a tree scores only the rows it never saw, and forgetting the
    `~` would report a memorization score.

    ACCUMULATION IS FLOAT64 (`:711`) while the per-tree predictions are
    the model's own dtype -- so the widening happens on the way IN to the
    sum, once per tree per row, and the division at the end is float64.

    TWO DEVIATIONS, both in where the numbers come from rather than what
    is done to them:

      * PER-TREE PREDICTIONS. Theirs calls `nvforest_model
        .predict_per_tree(X)` (`:703`), the treelite/nvForest path this
        implementation declines (DEVIATION 119b). Ours walks each tree on the host
        with `DecisionTree.predict_one`, which is the same traversal
        their `decisiontree.cuh:370-389` defines -- `<=` goes left, right
        is `left_child_id + 1`, a leaf adds its whole `vector_leaf` row
        with `+=`. Same values, different executor.
      * THE WHOLE PASS IS ON THE DEVICE (`ensemble/oob_device.mojo`):
        the (tree, row) walk, the exact binary64 accumulation, the count
        division and the score epilogue. cpu3-trees (2026-10-04): the
        host walk and host epilogue (`IDN_RF_OOB_DEVICE_OFF`,
        `IDN_RF_OOB_EPILOGUE_DEVICE_OFF`) are gone from this GPU route;
        `host_x_addr` is no longer read and stays for its callers.
        DEVIATION 311.
    """
    var n_trees = len(forest.trees)
    if n_trees == 0:
        raise Error("cannot compute an OOB score for an empty forest")
    var num_outputs = Int(forest.trees[0].num_outputs)

    var oob_predictions = List[Float64]()
    # The valid row count and the score's binary64 word, computed on the
    # device (`ensemble/oob_device.mojo`).
    var dev_n_valid = 0
    var dev_score = Float64(0.0)
    # The (tree, row) walk, the binary64 accumulation and the division
    # by the count run on the device (`ensemble/oob_device.mojo`) over the
    # flat model the fit appended tree by tree (`OobForestStore`,
    # cpu4-forest); X, the masks and the model stay there. What crosses
    # the bus: the averaged predictions (an attribute the API returns),
    # the counts and the score words, once.
    if not store.enabled or store.n_out != num_outputs:
        raise Error("OOB score: the fit did not keep the device OOB model")
    # The sampler is borrowed immutably and a device buffer hands out
    # a pointer only when mutable, so the masks take one device copy.
    var d_masks = ctx.enqueue_create_buffer[DType.uint8](n_trees * n_rows)
    log_launch_ctx(ctx, "copy_oob_masks")
    ctx.enqueue_copy(dst_buf=d_masks, src_buf=sampler.bootstrap_masks)
    var d_acc = ctx.enqueue_create_buffer[DType.uint64](
        n_rows * num_outputs
    )
    var d_cnt = ctx.enqueue_create_buffer[DType.int32](n_rows)
    log_launch_ctx(ctx, "oob_rows")
    # TOMBSTONE: MOJOLEARN_TREES_T15 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T15.patch
    ctx.enqueue_function[rf_oob_rows_kernel[False]](  # (lane w1101b) the kernel's MISSING parameter: never, in a fit
        x.unsafe_ptr(),
        d_masks.unsafe_ptr(),
        store.d_off.unsafe_ptr(),
        store.d_col.unsafe_ptr(),
        store.d_q.unsafe_ptr(),
        store.d_left.unsafe_ptr(),
        store.d_leaf.unsafe_ptr(),
        d_acc.unsafe_ptr(),
        d_cnt.unsafe_ptr(),
        Int32(n_rows),
        Int32(n_cols),
        Int32(n_trees),
        Int32(num_outputs),
        Int32(1) if row_major else Int32(0),
        grid_dim=_ceildiv(n_rows, OOB_TPB),
        block_dim=OOB_TPB,
    )
    var h_acc = ctx.enqueue_create_host_buffer[DType.uint64](
        n_rows * num_outputs
    )
    # B6 (fix-r1-rescue): the score epilogue on the device
    # (`ensemble/oob_device.mojo`). Only the averaged predictions
    # (an attribute the API returns), two integers and the score
    # word come back; y and the counts stay on the device.
    if n_rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var d_words = ctx.enqueue_create_buffer[DType.uint64](OOB_WORDS)
    d_words.enqueue_fill(UInt64(0))
    var d_stats = ctx.enqueue_create_buffer[DType.int32](OOB_STATS)
    d_stats.enqueue_fill(Int32(0))
    var d_eflags = ctx.enqueue_create_buffer[DType.int32](E64_FLAGS)
    d_eflags.enqueue_fill(Int32(0))
    # The limb partials only on the regressor (2 x E64_THREADS rows).
    comptime n_part = 0 if O.LabelT.is_integral() else E64_THREADS * E64_LIMBS
    comptime n_tot = 0 if O.LabelT.is_integral() else E64_LIMBS
    var d_p1 = ctx.enqueue_create_buffer[DType.int64](max(n_part, 1))
    var d_p2 = ctx.enqueue_create_buffer[DType.int64](max(n_part, 1))
    var d_t1 = ctx.enqueue_create_buffer[DType.int64](max(n_tot, 1))
    var d_t2 = ctx.enqueue_create_buffer[DType.int64](max(n_tot, 1))
    log_launch_ctx(ctx, "oob_epilogue")
    comptime if not O.labels_are_planes:
        # lane trees-multi2: the multi-output objectives (their `y` holds row indices) score against the per-output
        # codes / targets; the words and stats end as the single-output epilogue leaves them
        rf_oob_multi_epilogue[O.BinT.is_classification](
            ctx, d_acc, d_cnt, d_words, d_stats, d_eflags, n_rows, num_outputs, label_codes, label_stride,
        )
    elif O.LabelT.is_integral():
        comptime clf_kernel = rf_oob_clf_stats_kernel[O.LabelT]
        ctx.enqueue_function[clf_kernel](
            d_acc.unsafe_ptr(),
            d_cnt.unsafe_ptr(),
            y.unsafe_ptr(),
            Int32(n_rows),
            Int32(num_outputs),
            d_stats.unsafe_ptr(),
            grid_dim=_ceildiv(n_rows, OOB_TPB),
            block_dim=OOB_TPB,
        )
        ctx.enqueue_function[rf_oob_score_kernel](
            d_words.unsafe_ptr(),
            d_stats.unsafe_ptr(),
            d_eflags.unsafe_ptr(),
            Int32(1),
            grid_dim=1,
            block_dim=1,
        )
    else:
        comptime assert (
            O.LabelT == DType.float32
        ), "the OOB r2 epilogue reads float32 labels"
        var y32 = y.unsafe_ptr().unsafe_bitcast[Float32]()
        var egrid = E64_THREADS // OOB_TPB
        ctx.enqueue_function[rf_oob_reg_ysum_kernel](
            d_cnt.unsafe_ptr(),
            y32,
            Int32(n_rows),
            d_p1.unsafe_ptr(),
            d_stats.unsafe_ptr(),
            d_eflags.unsafe_ptr(),
            grid_dim=egrid,
            block_dim=OOB_TPB,
        )
        ctx.enqueue_function[limb_reduce_kernel](
            d_p1.unsafe_ptr(), d_t1.unsafe_ptr(),
            grid_dim=1, block_dim=E64_LIMBS,
        )
        ctx.enqueue_function[round_kernel](
            d_t1.unsafe_ptr(), d_words.unsafe_ptr(), Int64(0),
            d_eflags.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[rf_oob_reg_mean_kernel](
            d_words.unsafe_ptr(), d_stats.unsafe_ptr(),
            grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[rf_oob_reg_sq_kernel](
            d_acc.unsafe_ptr(),
            d_cnt.unsafe_ptr(),
            y32,
            Int32(n_rows),
            Int32(num_outputs),
            d_words.unsafe_ptr(),
            d_p1.unsafe_ptr(),
            d_p2.unsafe_ptr(),
            d_eflags.unsafe_ptr(),
            grid_dim=egrid,
            block_dim=OOB_TPB,
        )
        ctx.enqueue_function[limb_reduce_kernel](
            d_p1.unsafe_ptr(), d_t1.unsafe_ptr(),
            grid_dim=1, block_dim=E64_LIMBS,
        )
        ctx.enqueue_function[limb_reduce_kernel](
            d_p2.unsafe_ptr(), d_t2.unsafe_ptr(),
            grid_dim=1, block_dim=E64_LIMBS,
        )
        ctx.enqueue_function[round_kernel](
            d_t1.unsafe_ptr(), d_words.unsafe_ptr(), Int64(1),
            d_eflags.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[round_kernel](
            d_t2.unsafe_ptr(), d_words.unsafe_ptr(), Int64(2),
            d_eflags.unsafe_ptr(), grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[rf_oob_score_kernel](
            d_words.unsafe_ptr(),
            d_stats.unsafe_ptr(),
            d_eflags.unsafe_ptr(),
            Int32(0),
            grid_dim=1,
            block_dim=1,
        )
    var h_words = ctx.enqueue_create_host_buffer[DType.uint64](OOB_WORDS)
    var h_stats = ctx.enqueue_create_host_buffer[DType.int32](OOB_STATS)
    log_launch_ctx(ctx, "xfer_oob_predictions")
    ctx.enqueue_copy(dst_buf=h_acc, src_buf=d_acc)
    ctx.enqueue_copy(dst_buf=h_words, src_buf=d_words)
    ctx.enqueue_copy(dst_buf=h_stats, src_buf=d_stats)
    ctx.synchronize()
    # Into the List the forest exposes (an API attribute): one bulk copy
    # of the returned binary64 words, no arithmetic.
    oob_predictions = List[Float64](
        length=n_rows * num_outputs, fill=Float64(0.0)
    )
    unsafe_memcpy(
        dest=oob_predictions.unsafe_ptr().unsafe_bitcast[UInt64](),
        src=h_acc.unsafe_ptr(),
        count=n_rows * num_outputs,
    )
    dev_n_valid = Int(h_stats.unsafe_ptr().unsafe_load(0))
    dev_score = bitcast[DType.float64](h_words.unsafe_ptr().unsafe_load(4))
    _ = d_words^
    _ = d_stats^
    _ = d_eflags^
    _ = d_p1^
    _ = d_p2^
    _ = d_t1^
    _ = d_t2^
    _ = h_words^
    _ = h_stats^
    _ = d_masks^
    _ = d_acc^
    _ = d_cnt^
    _ = h_acc^

    # `:725-732`
    var n_valid = dev_n_valid
    if n_valid != n_rows:
        rf_notice(forest.notices, RF_NOTICE_OOB_PARTIAL, notices_to_stderr)
    if n_valid == 0:
        raise Error(
            "no sample was out of bag for any tree, so there is no OOB"
            " score to report"
        )

    forest.has_oob = True
    # lane trees-multi2: keyed on the bin family (the multi-output regressor's labels are int32 row indices); the same
    # arm as before for every single-output objective (their integral labels are exactly their classification bins)
    comptime if O.BinT.is_classification:
        # `:741-748` -- argmax over the averaged class probabilities, then
        # accuracy. `cp.argmax` keeps the FIRST maximum on a tie, which is
        # what a strict `>` from index 0 does.
        forest.oob_decision_function_ = oob_predictions.copy()
        # B6: correct / n_valid formed on the device (same word).
        forest.oob_score_ = dev_score
    else:
        # `:750-753` -- r2_score over the valid rows only.
        forest.oob_prediction_ = oob_predictions.copy()
        # B6: exact binary64 sums on the device (`ensemble/oob_device.mojo`).
        forest.oob_score_ = dev_score


# ---------------------------------------------------------------------------


def compute_feature_importances_host[
    dtype: DType, label_dtype: DType
](
    forest: RandomForestMetaData[dtype, label_dtype],
    mut importances: List[Scalar[dtype]],
    mut per_tree: List[Scalar[dtype]],
    per_tree_wanted: Bool,
) raises:
    """`ML::compute_feature_importances_host`, `randomforest.cu:799-860`.

    Pure host code over `sparsetree`, so it implements whole. Their structure,
    which is not the obvious one:

      * PER TREE, two parallel accumulators are built: `finite` (sum of
        `BestMetric() * InstanceCount()` over split nodes, and ONLY where
        that product is positive, `:832`) and `infinite` (a COUNT of
        split nodes whose product is +inf, `:834`).
      * If ANY node in that tree produced +inf, the infinite vector is
        used and the finite one is discarded entirely (`:838-839`). Their
        comment at `:826-829` explains why: normalizing inf/inf gives
        NaN, and the useful signal is then which features got +inf.
      * Each tree's chosen vector is normalized to sum 1 before being
        added to the forest accumulator (`:846-850`), so every tree
        contributes equally regardless of size.
      * Trees with an empty sparsetree or a non-positive root instance
        count are SKIPPED (`:815-820`) -- and skipped before the
        per-tree vectors are used, so they contribute nothing rather
        than zeros.
      * A forest whose total is not positive returns all zeros, not
        NaN (`:858-859`).

    DEVIATION 119d: the accumulators are `double` in their code and
    binary64 here; only the final store narrows to `T`. ONE BODY (lane
    w610a): the arithmetic is ensemble/forest_importance_body.mojo's soft
    binary64 helpers, the same the host column's `rf_host_importance` and
    the member's first read (`forest_importances_from_gains`) fold through,
    so every column computes the same words; this function keeps only the
    walk over the device column's sparse trees (was its own native Float64
    copy of the arithmetic).

    `per_tree` (lane w4-core-owed): each tree's own normalized vector (the
    one added to the forest accumulator: the decision tree's
    feature_importances_), tree after tree, n_trees x n_features, narrowed
    to `T` as the forest's; zeros for a skipped tree. A Bagging's batched
    forest hands them to its member trees (ensemble/meta_admit_result.mojo
    `_batched_trees`). The same arithmetic, written once per fit, and only
    when `per_tree_wanted` (w7-audit: every other importance fit allocated
    and wrote trees x features words nobody read; it pays nothing now).
    """
    # `randomforest.cu:801`
    if forest.n_features == 0:
        return
    var n_cols = Int(forest.n_features)
    if per_tree_wanted:
        per_tree = List[Scalar[dtype]](length=len(forest.trees) * n_cols, fill=0)
    if len(importances) < n_cols:
        raise Error(
            "importances holds "
            + String(len(importances))
            + " values but n_features is "
            + String(n_cols)
        )
    # `randomforest.cu:804-808`: the forest's accumulator, and one tree's pair reused across the trees
    var accumulated_importances = List[UInt64](length=n_cols, fill=UInt64(0))
    var finite_importances = List[UInt64](length=n_cols, fill=UInt64(0))
    var infinite_importances = List[UInt64](length=n_cols, fill=UInt64(0))
    var share = List[UInt64](length=n_cols, fill=UInt64(0))

    for t in range(len(forest.trees)):  # driver-loop: over the fitted trees
        # `randomforest.cu:810`
        if len(forest.trees[t].sparsetree) == 0:
            continue
        # `randomforest.cu:811`
        var root_sample_count = Int(
            forest.trees[t].sparsetree[0].InstanceCount()
        )
        # `randomforest.cu:813`
        if root_sample_count <= 0:
            continue
        importance_tree_reset(finite_importances, infinite_importances, n_cols)
        var has_infinite_importance = False

        # `randomforest.cu:820-837`: the one body's node step (ensemble/forest_importance_body.mojo)
        for j in range(len(forest.trees[t].sparsetree)):  # small-loop(the tree's nodes)
            var node = forest.trees[t].sparsetree[j]
            if not node.IsLeaf():
                var contribution = forest_export_gain_of[dtype](node.BestMetric(), Int(node.InstanceCount()))
                if importance_node_add(finite_importances, infinite_importances, Int(node.ColumnId()), contribution):
                    has_infinite_importance = True

        # `randomforest.cu:838-850`
        if importance_tree_close(
            finite_importances, infinite_importances, has_infinite_importance, n_cols,
            accumulated_importances, share,
        ) and per_tree_wanted:
            for i in range(n_cols):  # small-loop(the features)
                per_tree[t * n_cols + i] = importance_narrow[dtype](share[i])

    # `randomforest.cu:853-866`
    var total = importance_forest_total(accumulated_importances, n_cols)
    for i in range(n_cols):  # small-loop(the features)
        importances[i] = importance_narrow[dtype](importance_forest_word(accumulated_importances, i, total))


# ===========================================================================
# `detail::RowSampler`, `randomforest.cuh:62-226`, and the forest loop,
# `RandomForest::fit`, `randomforest.cuh:286-370`.
# ===========================================================================


def bootstrap_rows_labels_kernel[
    label_dtype: DType
](
    rows: MutPointer[Int32, MutAnyOrigin],
    labels: MutPointer[Scalar[label_dtype], MutAnyOrigin],
    labels_s: MutPointer[Scalar[label_dtype], MutAnyOrigin],
    n: Int32,
    n_rows: Int32,
    seed_lo: Int32,
    seed_hi: Int32,
):
    """Default bootstrap Philox draw plus sampled-label gather in one pass.

    This is `core.philox.uniform_int_kernel` with `start=0`, `diff=n_rows`
    and the one address-only store from `gather_sampled_order_kernel`. The
    thread/subsequence mapping and rejection loop are therefore unchanged.
    """
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var length = Int(n)
    if tid >= length:
        return
    var seed = (
        (seed_hi.cast[DType.uint64]() & 0xFFFFFFFF) << 32
    ) | (seed_lo.cast[DType.uint64]() & 0xFFFFFFFF)
    var gen = PhiloxState.init(seed, UInt64(tid), UInt64(0))
    var idx = tid
    while idx < length:
        var row = custom_next_uniform_int_u32(
            gen, Int32(0), n_rows.cast[DType.uint32]()
        )
        rows[unsafe_offset=idx] = row
        var label_row = Int(row)
        labels_s[unsafe_offset=idx] = labels[unsafe_offset=label_row]
        idx += RNG_STRIDE


def launch_bootstrap_rows_labels[
    label_dtype: DType, //
](
    ctx: DeviceContext,
    mut rows: DeviceBuffer[DType.int32],
    labels: MutPointer[Scalar[label_dtype], MutUntrackedOrigin],
    labels_s: MutPointer[Scalar[label_dtype], MutUntrackedOrigin],
    n: Int,
    n_rows: Int,
    seed: UInt64,
) raises:
    """Launch the fused default-bootstrap candidate with RAFT geometry."""
    if n <= 0:
        return
    var full_blocks = RNG_STRIDE // RNG_BLOCK_THREADS
    var need_blocks = _ceildiv(n, RNG_BLOCK_THREADS)
    var n_blocks = min(full_blocks, need_blocks)
    comptime k = bootstrap_rows_labels_kernel[label_dtype]
    log_launch_ctx(ctx, "philox_uniform_int_gather")
    ctx.enqueue_function[k](
        rows.unsafe_ptr(),
        labels.unsafe_origin_cast[MutAnyOrigin](),
        labels_s.unsafe_origin_cast[MutAnyOrigin](),
        Int32(n),
        Int32(n_rows),
        (seed & 0xFFFFFFFF).cast[DType.uint32]().cast[DType.int32](),
        (seed >> 32).cast[DType.uint32]().cast[DType.int32](),
        grid_dim=n_blocks,
        block_dim=RNG_BLOCK_THREADS,
    )


struct RowSampler(Movable):
    """`ML::DT::detail::RowSampler`, `randomforest.cuh:62-226`.

    THEIR FOUR ARMS, and which one a default fit takes. `sample()`
    (`:110-165`) is a four-way branch and the ORDER of the tests is the
    dispatch:

      1. `use_weighted_bootstrap()` -- `bootstrap && sample_weight != nullptr`
         (`:214`). Draws `uniform<double>` into `[0, weight_sum)` and
         `thrust::upper_bound`s it against a prefix-summed weight CDF
         (`:125-138`).
      2. `bootstrap_` -- `raft::random::uniformInt<int>(..., 0, n_rows_)`
         (`:140-143`). **THIS IS THE DEFAULT**, because `bootstrap` defaults
         True and `sample_weight` defaults null.
      3. `sample_weight_ != nullptr` without bootstrap -- `thrust::copy_if`
         drops the zero-weight rows (`:144-154`).
      4. otherwise -- `thrust::sequence`, the identity (`:155-157`).

    ALL FOUR ARMS RUN. This paragraph used to say arms 1 and 3 "raise by
    name" because `sample_weight` was not accepted; both halves stopped
    being true and the sentence stayed.

    AND EVERY ARM RECORDS ITS BOOTSTRAP MASK. `store_bootstrap_mask` is
    called at `:163` -- after the dispatch, outside the branch -- so the
    non-bootstrap arms record one too. Their Python refuses `oob_score`
    without `bootstrap` (`randomforest_common.pyx:498`), so those masks
    are never read; recording them anyway is theirs, and it is the reason
    the call site is one line rather than four.

    THE SEED CHAIN IS PER TREE AND IS NOT A STREAM (`:119-123`):

        rs = fnv1a32_basis
        rs = fnv1a32(rs, seed_)      // ONE round on the low 32 bits
        rs = fnv1a32(rs, tree_id)
        RngState(rs, GenPhilox)

    Their comment at `:119` says why: "Hash these together so per-tree row
    samples are uncorrelated." Tree 7's rows are a pure function of
    `(seed, 7)`, so they do not depend on how many streams built the forest,
    on the order the trees were built, or on anything else. That is what
    makes DEVIATION 117's pipelined overlap free on output.

    Note `fnv1a32_hash_seed_tree` folds the uint64 seed in ONE round on its
    low 32 bits and DISCARDS the high half -- because this call site uses
    `fnv1a32` directly rather than `fnv1a32_combine`. That asymmetry with
    the per-node chain (which folds both halves) is the reference's and is
    kept, not corrected.
    """

    var bootstrap: Bool
    var seed: UInt64
    var n_rows: Int
    var n_sampled_rows: Int
    var has_sample_weight: Bool
    # `:151` -- their `selected_rows.resize(n_selected)`. The zero-weight
    # arm produces FEWER rows than `n_sampled_rows`, and the builder must
    # be told how many, or it reads past the live entries.
    var n_selected: Int
    # `:223` -- `sample_weight_cdf_`, here the UInt64 CDF of the weights'
    # integer quanta, on the device (`ensemble/weighted_bootstrap_device
    # .mojo`), the only weighted-bootstrap route in every mode. None until
    # `prepare_weights` builds it (bootstrap arms only).
    var weight_qcdf: Optional[DeviceBuffer[DType.uint64]]
    # `:144-154` -- the `copy_if` of the nonzero-weight rows, ascending, at
    # most `n_sampled_rows` of them, compacted on the device once per
    # forest by `prepare_weights`; each tree of the weighted
    # non-bootstrap arm copies it device to device. None until then.
    var kept_rows: Optional[DeviceBuffer[DType.int32]]
    # `:224` -- `std::vector<rmm::device_uvector<int>> selected_rows_`,
    # ONE PER STREAM. The pipelined forest loop (DEVIATION 117) is their
    # stream pool expressed on one queue, so the slot dimension is implemented
    # with it: each in-flight tree reads its own row buffer.
    var selected_rows_: List[DeviceBuffer[DType.int32]]
    # `:70`, `:81` -- `bool* bootstrap_masks_`, an `n_trees x n_rows`
    # DEVICE buffer the CALLER owns; theirs asserts it is a device
    # pointer (`:82-83`) and treats null as "OOB not requested".
    # `MutPointer` is non-null, so the null test becomes a Bool, the same
    # substitution DEVIATION 100 made for `sample_weight`.
    var bootstrap_masks: DeviceBuffer[DType.uint8]
    var has_masks: Bool
    # DEVIATION 2010 -- the sort's scratch (keys ping buffer, per-element
    # offsets, one row of block sums), allocated ONCE per sampler and
    # None under the default flag (the 2001 Optional pattern: the off arm
    # allocates NOTHING). One set serves all K slots: every launch rides
    # the ONE in-order queue, so two slots' sorts cannot interleave.
    var sort_keys: Optional[DeviceBuffer[DType.uint32]]
    var sort_offsets: Optional[DeviceBuffer[DType.int32]]
    var sort_block_sums: Optional[DeviceBuffer[DType.int32]]

    def __init__(
        out self,
        ctx: DeviceContext,
        bootstrap: Bool,
        seed: UInt64,
        n_rows: Int,
        n_sampled_rows: Int,
        has_sample_weight: Bool = False,
        n_trees_for_masks: Int = 0,
        n_slots: Int = 1,
        sort_rows: Bool = True,
    ) raises:
        """`:63-105`, their constructor.

        `n_trees_for_masks` is 0 when OOB was not asked for, which is
        their `bootstrap_masks == nullptr`. Theirs is allocated by the
        PYTHON layer (`randomforest_common.pyx:568`,
        `cp.zeros((n_estimators, n_rows), bool)`) and passed in; this implementation
        has no Python layer, so `fit_forest` allocates it and hands the
        size here -- the same place the `n_bins` clamp went, and for the
        same reason (DEVIATION 309).
        """
        self.bootstrap = bootstrap
        self.seed = seed
        self.n_rows = n_rows
        self.n_sampled_rows = n_sampled_rows
        self.has_sample_weight = has_sample_weight
        self.n_selected = n_sampled_rows
        self.weight_qcdf = Optional[DeviceBuffer[DType.uint64]]()
        self.kept_rows = Optional[DeviceBuffer[DType.int32]]()
        var n = n_sampled_rows if n_sampled_rows > 0 else 1
        self.selected_rows_ = List[DeviceBuffer[DType.int32]]()
        for _ in range(n_slots if n_slots > 0 else 1):
            self.selected_rows_.append(
                ctx.enqueue_create_buffer[DType.int32](n)
            )
        self.has_masks = n_trees_for_masks > 0
        var m = n_trees_for_masks * n_rows if self.has_masks else 1
        self.bootstrap_masks = ctx.enqueue_create_buffer[DType.uint8](m)
        # DEVIATION 2010 -- scratch only under the flag, and only when a
        # bootstrap arm can produce an unsorted draw.
        comptime if ROWS_SORTED_SAMPLE:
            if bootstrap and n > 1 and sort_rows:
                self.sort_keys = Optional(
                    ctx.enqueue_create_buffer[DType.uint32](n)
                )
                self.sort_offsets = Optional(
                    ctx.enqueue_create_buffer[DType.int32](n)
                )
                self.sort_block_sums = Optional(
                    ctx.enqueue_create_buffer[DType.int32](
                        _ceildiv(n, SORT_BLOCK)
                    )
                )
            else:
                self.sort_keys = Optional[DeviceBuffer[DType.uint32]]()
                self.sort_offsets = Optional[DeviceBuffer[DType.int32]]()
                self.sort_block_sums = Optional[DeviceBuffer[DType.int32]]()
        else:
            self.sort_keys = Optional[DeviceBuffer[DType.uint32]]()
            self.sort_offsets = Optional[DeviceBuffer[DType.int32]]()
            self.sort_block_sums = Optional[DeviceBuffer[DType.int32]]()
        ctx.synchronize()

    def prepare_weights(
        mut self, ctx: DeviceContext, mut weights: DeviceBuffer[DType.float32]
    ) raises:
        """`validate_sample_weight` (`:198-211`) + the `copy_if` of
        `:144-154`, both done once, ON THE DEVICE, from the fit's own
        device weights (`n_rows` Float32s).

        THEIR TWO REFUSALS ARE KEPT AND ARE NOT ADVISORY.
        `InvalidSampleWeight` rejects anything non-finite or negative
        (`:202-208`), and `compute_sample_weight_sum` asserts the total is
        strictly positive (`:93-95`). A silently-accepted bad weight would
        train a forest on a row set nobody asked for, which is the same
        failure class as a wrong bootstrap.

        cpu3-trees (2026-10-04): `scan_weights_device`
        (`ensemble/weighted_bootstrap_device.mojo`) tests every weight's
        bits, compacts the nonzero rows in order into `kept_rows` and hands
        back four words (first refused row and its bits, kept count,
        refused count): the refusals are decided from those, by the same
        value tests and in the same row order as before (the FIRST refused
        row names the error). The total is positive exactly when some
        weight is nonzero, every weight being non-negative by then. The set
        is a function of `sample_weight` alone, so every tree gets the same
        one (DEVIATION 305: once per forest, not once per tree). The
        bootstrap arms also build the integer CDF here, on the device.
        """
        var wbits = (
            weights.unsafe_ptr()
            .unsafe_origin_cast[MutAnyOrigin]()
            .unsafe_bitcast[UInt32]()
        )
        var cap = self.n_sampled_rows if self.n_sampled_rows > 0 else 1
        var kept = ctx.enqueue_create_buffer[DType.int32](cap)
        # drains before it returns: `st` is read on the host below
        var st = scan_weights_device(ctx, wbits, self.n_rows, kept, cap)
        if st[0] != UInt32(0xFFFFFFFF):
            # `:202-208` -- non-finite or negative is refused BY VALUE.
            var w = bitcast[DType.float32](st[1])
            if not (w == w):
                raise Error(
                    "sample_weight values must be finite and non-negative;"
                    " index " + String(Int(st[0])) + " is NaN"
                )
            raise Error(
                "sample_weight values must be finite and non-negative;"
                " index " + String(Int(st[0])) + " is " + String(w)
            )
        if Int(st[2]) == 0:
            raise Error(
                "sample_weight values must contain at least one positive"
                " value"
            )
        self.n_selected = min(Int(st[2]), self.n_sampled_rows)
        self.kept_rows = Optional(kept^)

        # `:84-89` -- the weighted-bootstrap CDF: the UInt64 inclusive scan
        # of the weights' integer quanta, whose LAST element is the draw
        # span (`ensemble/weighted_bootstrap_device.mojo`). The weights'
        # bits never cross the bus; every tree's draws are device work.
        if self.bootstrap:
            self.weight_qcdf = Optional(
                build_weight_cdf_device(ctx, wbits, self.n_rows)
            )
        _ = st^

    def prepare_weights(
        mut self, ctx: DeviceContext, weights: List[Float32]
    ) raises:
        """The checks' door (`ensemble/checks/`): the caller's host List
        crosses the bus once, as one bulk copy, and the device form above
        does the work. `fit_forest` calls the device form on its own
        weight buffer."""
        if len(weights) < self.n_rows:
            raise Error(
                "sample_weight holds "
                + String(len(weights))
                + " values but n_rows is "
                + String(self.n_rows)
            )
        var dw = ctx.enqueue_create_buffer[DType.float32](self.n_rows)
        log_launch_ctx(ctx, "xfer_wboot_weights")
        ctx.enqueue_copy(dst_buf=dw, src_ptr=weights.unsafe_ptr())
        # the device form drains before it returns, so `dw` may die after
        self.prepare_weights(ctx, dw)
        _ = dw^

    def rng_seed_for(self, tree_id: Int32) -> UInt32:
        """`:120-123`, the per-tree seed, exposed so a check can hold it to
        the same value the sampler uses."""
        return fnv1a32_hash_seed_tree(self.seed, tree_id)

    def sample(
        mut self, ctx: DeviceContext, tree_id: Int32, slot: Int = 0
    ) raises:
        """`RowSampler::sample`, `:110-165`.

        Their body is the four-way dispatch followed by ONE call to
        `store_bootstrap_mask` at `:163`, outside the branch, so every arm
        records its mask -- including the two that are not bootstraps at
        all. That placement is the whole reason the mask is trustworthy,
        and it is why the dispatch is a separate method here: ours has an
        early `return` in each arm, so a call per arm would be four
        chances to forget one.
        """
        self._sample_rows(ctx, tree_id, slot)
        # `:163`
        self.store_bootstrap_mask(ctx, tree_id, slot)
        # DEVIATION 2010 -- AFTER the transcription (dispatch + mask), so
        # their body above diffs untouched. The mask is an idempotent
        # scatter over the same set, so sorting before or after it is
        # equivalent; after keeps the appendix in one place. Bootstrap
        # arms only: the two non-bootstrap arms are already ascending.
        comptime if ROWS_SORTED_SAMPLE:
            if self.bootstrap and self.n_selected > 1 and self.sort_keys:
                sort_selected_rows(
                    ctx,
                    self.selected_rows_[slot],
                    self.n_selected,
                    self.n_rows,
                    self.sort_keys.value(),
                    self.sort_offsets.value(),
                    self.sort_block_sums.value(),
                )

    def store_bootstrap_mask(
        mut self, ctx: DeviceContext, tree_id: Int32, slot: Int = 0
    ) raises:
        """`RowSampler::store_bootstrap_mask`, `:170-183`.

            if (bootstrap_masks_ == nullptr) { return; }
            bool* tree_mask = bootstrap_masks_ + checked_mul(tree_id, n_rows_);
            thrust::fill(policy, tree_mask, tree_mask + n_rows_, false);
            thrust::scatter(policy, constant_iterator(true),
                            constant_iterator(true) + selected_rows.size(),
                            selected_rows.data(), tree_mask);

        THE MASK IS IN-BAG, NOT OUT-OF-BAG. `true` means the row was
        DRAWN for this tree; the OOB set is its complement, and their
        Python takes that complement at `randomforest_common.pyx:718`
        (`oob_mask = ~in_bag_mask`). Getting this backwards would score
        every tree on the rows it memorized and report a great number.

        Note it scatters `selected_rows.size()` entries, which for the
        zero-weight arm is the RESIZED count, not `n_sampled_rows`. Ours
        passes `n_selected` for the same reason.
        """
        if not self.has_masks:
            return
        # `:178` -- `checked_mul<std::size_t>(tree_id, n_rows_)`
        var offset = Int64(Int(tree_id)) * Int64(self.n_rows)
        log_launch_ctx(ctx, "bootstrap_mask_fill")
        ctx.enqueue_function[bootstrap_mask_fill_kernel](
            self.bootstrap_masks.unsafe_ptr(),
            offset,
            Int32(self.n_rows),
            grid_dim=_ceildiv(self.n_rows, 256),
            block_dim=256,
        )
        if self.n_selected > 0:
            log_launch_ctx(ctx, "bootstrap_mask_scatter")
            ctx.enqueue_function[bootstrap_mask_scatter_kernel](
                self.bootstrap_masks.unsafe_ptr(),
                offset,
                self.selected_rows_[slot].unsafe_ptr(),
                Int32(self.n_selected),
                Int32(self.n_rows),
                grid_dim=_ceildiv(self.n_selected, 256),
                block_dim=256,
            )
        # NO synchronize. Their `thrust::fill` + `thrust::scatter` run on
        # the stream and `sample()` returns without a sync (`:163-165`);
        # everything that reads the mask or `selected_rows` is enqueued on
        # this same queue afterwards, so ordering is the queue's. A sync
        # here was this implementation's own wait, with no counterpart in their
        # source -- archive/reference/HOST_AND_DEVICE.md's rule two says exactly this wait
        # is in scope to delete. Nothing host-side reads the mask before
        # `fit_forest`'s post-loop synchronize.

    def _sample_rows(
        mut self, ctx: DeviceContext, tree_id: Int32, slot: Int = 0
    ) raises:
        """`:112-161`, the four-way dispatch in their order. All four arms
        run; see the struct docstring. Every arm is device work on the
        queue: no upload, no host staging, no per-tree drain."""
        if self.bootstrap and self.has_sample_weight:
            # `:125-138` -- "Draw bootstrap rows according to sample
            # weights." fam2-forests: integer CDF + PCG bounded draw +
            # `upper_bound` (the FIRST cdf entry STRICTLY GREATER than the
            # draw, so a zero-weight row is never drawn), all on the
            # device, in every mode. The host column
            # (`rf_oracle.host_sampled_rows`) draws the same rows.
            if not self.weight_qcdf:
                raise Error(
                    "weighted bootstrap needs prepare_weights first"
                )
            self.n_selected = self.n_sampled_rows
            launch_weighted_bootstrap_rows(
                ctx,
                self.selected_rows_[slot],
                self.weight_qcdf.value(),
                self.n_sampled_rows,
                self.n_rows,
                self.rng_seed_for(tree_id),
            )
            return
        if self.bootstrap:
            # `:140-142` -- THE DEFAULT ARM.
            #
            #   raft::random::uniformInt<int>(
            #       stream_resources, rng_state,
            #       selected_rows.data(), selected_rows.size(), 0, n_rows_);
            #
            # `rng_state` is a FRESH `RngState(rs, GenPhilox)` local, built
            # at `:123` and dead at the end of this call, so its
            # `base_subsequence` is 0 on every launch and the advance
            # `call_rng_kernel` performs writes into an object nobody reads
            # again. Hence no state is threaded here -- verified in RAFT
            # rather than assumed.
            self.n_selected = self.n_sampled_rows
            launch_uniform_int(
                ctx,
                self.selected_rows_[slot],
                self.n_sampled_rows,
                Int32(0),
                Int32(self.n_rows),
                UInt64(Int(self.rng_seed_for(tree_id))),
            )
            # NO synchronize -- theirs is `uniformInt` on the stream and
            # `sample()` returns with no sync; the builder's kernels are
            # enqueued after this on the same queue and read
            # `selected_rows` in order. The host never reads it.
            return
        if self.has_sample_weight:
            # `:144-154` -- `thrust::copy_if` over `NonzeroSampleWeight`,
            # dropping the zero-weight rows and keeping the rest IN ORDER.
            # Computed once in `prepare_weights` rather than per tree: it
            # reads only `sample_weight`, so it is the same set for every
            # tree, and theirs recomputing it per tree is work, not
            # meaning. DEVIATION 305.
            if self.n_selected <= 0:
                raise Error(
                    "sample_weight values must contain at least one"
                    " positive value"
                )
            if not self.kept_rows:
                raise Error("weighted rows need prepare_weights first")
            # The device-compacted set, device to device on the queue: the
            # sampler outlives `fit_forest`'s final synchronize
            # (`_ = sampler^` after it), so no drain is needed here.
            log_launch_ctx(ctx, "copy_sampled_rows")
            ctx.enqueue_copy(
                dst_buf=self.selected_rows_[slot],
                src_buf=self.kept_rows.value(),
            )
            return
        # DEVIATION 2484: `:155-157` thrust::sequence, reusing ET's device
        # fill. Consumers use this queue, so no host staging or wait is needed.
        self.n_selected = self.n_sampled_rows
        log_launch_ctx(ctx, "sampled_rows_sequence")
        ctx.enqueue_function[row_ids_tiled_sequence_kernel](
            self.selected_rows_[slot].unsafe_ptr(),
            Int32(self.n_sampled_rows),
            Int32(self.n_rows),
            grid_dim=_ceildiv(self.n_sampled_rows, 256),
            block_dim=256,
        )

    @always_inline
    def rows_ptr(
        mut self, slot: Int = 0
    ) -> MutPointer[Int32, MutUntrackedOrigin]:
        return (
            self.selected_rows_[slot].unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )


def n_sampled_rows_for(
    bootstrap: Bool, max_samples: Float32, n_rows: Int
) -> Int:
    """`randomforest.cuh:299-309`.

        if (bootstrap) n_sampled_rows = std::round(max_samples * n_rows);
        else           n_sampled_rows = n_rows;

    THEIR ROUND IS `std::round`, i.e. round-half-AWAY-from-zero, and it is
    written out here rather than delegated to a Mojo stdlib rounding mode:
    this repository has been bitten once by assuming a Mojo numeric matched
    libm. `max_samples` is a float32 and non-negative at this call site
    (`RF_params::validity_check` refuses otherwise), so `floor(x) + (frac
    >= 0.5)` IS round-half-away here.

    Their `else` branch also WARNS and overwrites `max_samples` to 1.0 when
    it was not 1.0 (`:301-306`) -- the caller does that, because it mutates
    the params.
    """
    if not bootstrap:
        return n_rows
    # `:302` -- `std::round(this->rf_params.max_samples * n_rows)`.
    # THE PRODUCT IS FLOAT32. `max_samples` is `float` (`randomforest.hpp:71`)
    # and `n_rows` is `int`, so C++'s usual arithmetic conversions promote
    # `n_rows` TO FLOAT and the multiply rounds there -- including the
    # int->float conversion of `n_rows` itself. Computing this in Float64
    # is not a harmless widening: above 2^24 float32 cannot hold every
    # integer, so at n_rows = 20_000_001 with max_samples = 1.0 theirs
    # gives 20_000_000 and a Float64 product gives 20_000_001. That is a
    # different bootstrap size, hence a different forest, on every tree.
    var x = Float32(max_samples) * Float32(n_rows)
    var f = Float32(Int(x))
    if x - f >= 0.5:
        return Int(f) + 1
    return Int(f)


def _record_tree[
    dt: DType
](mut instr: FitInstruments, tree: TreeMetaDataNode[dt], idx: Int) raises:
    """DEVIATION 401 -- a finished tree's two identity checkpoints.

    `treeN.nodes` is the tree STRUCTURE (colid, threshold bits, metric
    bits, left child, instance count -- the same fields the fingerprint
    probe folds, plus the metric), and `treeN.leaves` is `vector_leaf`.
    Both are host lists by the time a tree lands in the forest, hashed
    FIELD BY FIELD as u32 bit patterns -- never raw struct bytes (padding)
    and never decimal text (identity_trace rule 1). `idx` is the tree's
    FOREST index, a position in the algorithm, identical under any
    pipeline width K (DEVIATION 117's output-freedom is what makes that
    true)."""
    # identity-trace only (DEVIATION 401): nothing runs unless tracing is on
    if instr.trace.enabled:
        var flat = List[UInt32]()
        for i in range(len(tree.sparsetree)):
            ref node = tree.sparsetree[i]
            flat.append(UInt32(Int(node.ColumnId()) & 0xFFFFFFFF))
            var qb = UInt64(node.QueryValue().to_bits())
            flat.append(UInt32(qb & 0xFFFFFFFF))
            flat.append(UInt32(qb >> 32))
            var mb = UInt64(node.BestMetric().to_bits())
            flat.append(UInt32(mb & 0xFFFFFFFF))
            flat.append(UInt32(mb >> 32))
            flat.append(UInt32(Int(node.LeftChildId()) & 0xFFFFFFFF))
            flat.append(UInt32(Int(node.InstanceCount()) & 0xFFFFFFFF))
        instr.trace.record_host(
            "tree" + String(idx) + ".nodes", flat.unsafe_ptr(), len(flat)
        )
        # `[[mojo-buffer-freed-at-last-use]]` -- keep the list past the hash.
        _ = flat^
        var leaves = List[UInt32]()
        for i in range(len(tree.vector_leaf)):
            var lb = UInt64(tree.vector_leaf[i].to_bits())
            leaves.append(UInt32(lb & 0xFFFFFFFF))
            leaves.append(UInt32(lb >> 32))
        instr.trace.record_host(
            "tree" + String(idx) + ".leaves", leaves.unsafe_ptr(), len(leaves)
        )
        _ = leaves^


struct ForestPrep(Movable):
    """The per-dataset tables of a forest fit: the quantile table and the
    binned dataset (DEVIATION 314), with what they were built for. One fit
    builds them and drops them; a data session (trees-apple3,
    `bindings/_mojolearn_rf.mojo`) may keep them across the member fits of
    one boosted ensemble, which all see the same X."""

    var qr: QuantileResult
    var d_bins: DeviceBuffer[DType.uint8]
    var max_n_bins: Int
    var n_rows: Int
    var n_cols: Int
    var use_bins: Bool
    var bins_row_major: Bool

    def __init__(
        out self,
        var qr: QuantileResult,
        var d_bins: DeviceBuffer[DType.uint8],
        max_n_bins: Int,
        n_rows: Int,
        n_cols: Int,
        use_bins: Bool,
        bins_row_major: Bool,
    ):
        self.qr = qr^
        self.d_bins = d_bins^
        self.max_n_bins = max_n_bins
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.use_bins = use_bins
        self.bins_row_major = bins_row_major


@always_inline
def _compute_quantiles_fast_arm(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    max_n_bins: Int,
    n_rows: Int,
    n_cols: Int,
    oversampling_factor: Int,
    seed: UInt64,
    row_major: Bool,
) raises -> QuantileResult:
    """`compute_quantiles_fast` with the same arguments, named only inside the fast branch: the import is
    function-local so that no identical build reads quantiles_fast.mojo. `fit_forest_prepared` calls it only
    in the branch an identical build does not compile."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        raise Error("compute_quantiles_fast is compiled in a fast build only")
    else:
        from ensemble.decisiontree.batched_levelalgo.quantiles_fast import compute_quantiles_fast
        return compute_quantiles_fast(
            ctx, data, max_n_bins, n_rows, n_cols, oversampling_factor, seed, row_major,
        )


def fit_forest[
    O: ObjectiveLike, MONO_SERVED: Bool = False, MISSING_SERVED: Bool = False, GIVEN_SERVED: Bool = False
](
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[O.LabelT],
    mut sample_weight: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_unique_labels: Int,
    mut rf_params: RF_params,
    scales: BinScales = BinScales(1.0, 1.0),
    sample_weight_host: List[Float32] = List[Float32](),
    row_major: Bool = False,
    oob_score: Bool = False,
    host_x_addr: Int = 0,
    tree_start: Int = 0,
    feature_importances: Bool = False,
    min_weight_leaf: Float32 = Float32(0),
    notices_to_stderr: Bool = True,
    weights_on_device: Bool = False,
    label_codes: Int = 0,
    tree_importances: Bool = False,
    monotonic: Int = 0,
    missing: Bool = False,
    tree_balanced: Bool = False,
    given_rows: Int = 0,
    given_each: Int = 0,
    given_stride: Int = 0,
) raises -> RandomForestMetaData[O.DataT, O.LabelT] where (
    O.DataT == DType.float32
):
    """`fit_forest_prepared` with this fit's own quantile table and bins,
    built at its start and dropped at its end: every caller's fit before
    the data session existed, unchanged. `monotonic` and `MONO_SERVED`, `missing` and `MISSING_SERVED`,
    `given_rows` and `GIVEN_SERVED`: `fit_forest_prepared`'s."""
    var prep = List[ForestPrep]()
    return fit_forest_prepared[O, MONO_SERVED, MISSING_SERVED, GIVEN_SERVED](
        ctx, x, y, sample_weight, n_rows, n_cols, n_unique_labels,
        rf_params, prep, False, scales, sample_weight_host, row_major,
        oob_score, host_x_addr, tree_start, feature_importances,
        min_weight_leaf, notices_to_stderr, weights_on_device, label_codes,
        tree_importances, monotonic, missing, tree_balanced, given_rows,
        given_each, given_stride,
    )


def fit_forest_prepared[
    O: ObjectiveLike, MONO_SERVED: Bool = False, MISSING_SERVED: Bool = False, GIVEN_SERVED: Bool = False
](
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[O.LabelT],
    mut sample_weight: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_unique_labels: Int,
    mut rf_params: RF_params,
    mut prep: List[ForestPrep],
    keep_prep: Bool,
    scales: BinScales = BinScales(1.0, 1.0),
    sample_weight_host: List[Float32] = List[Float32](),
    row_major: Bool = False,
    oob_score: Bool = False,
    host_x_addr: Int = 0,
    tree_start: Int = 0,
    feature_importances: Bool = False,
    min_weight_leaf: Float32 = Float32(0),
    notices_to_stderr: Bool = True,
    weights_on_device: Bool = False,
    label_codes: Int = 0,
    tree_importances: Bool = False,
    monotonic: Int = 0,
    missing: Bool = False,
    tree_balanced: Bool = False,
    given_rows: Int = 0,
    given_each: Int = 0,
    given_stride: Int = 0,
) raises -> RandomForestMetaData[O.DataT, O.LabelT] where (
    O.DataT == DType.float32
):
    """`given_rows` (lane w1397): THE TREES' OWN ROWS of a fit without a bootstrap (ensemble/forest_fit_request.mojo
    XF_W_ROWS): the address or hand-off word of `given_stride` int32 row numbers a tree, of which a tree is grown on
    the first `given_each`; 0 for every other fit. `GIVEN_SERVED` (default False): only the RF image's regressor fits
    can be handed them; they ask once a fit, here, and a fit given rows runs the body of its own
    (`_fit_forest_prepared_body[..., GIVEN=True]`): in the others' trees nothing is asked, held or copied for it.

    THE SELECTION POINT OF A FIT WITH MISSING VALUES (lane w1101), once per fit: `missing` says the fit entry's one
    device scan of X found a NaN (and no infinity). False (every fit without one, and every caller that passes
    nothing) runs the bodies below as before. True runs `_fit_forest_prepared_body[..., MISSING=True]`: the
    missing-aware table, bins, split search and partition (ensemble/missing_side.mojo;
    decisiontree/batched_levelalgo/kernels/missing_kernels.mojo), whose trees carry `missing_left`.
    `MISSING_SERVED` (default False): only the callers that can be handed such an X (the RF image's member fits)
    set it, so they alone instantiate the missing-aware body beside the others; every other caller compiles what it
    compiled before and refuses a `missing` fit in words. A fit with constraints and missing values runs the body of
    both (`Builder[..., MONO=True, MISSING=True]`), instantiated only where both are served.

    THE SELECTION POINT of scikit-learn's `monotonic_cst` (lane w652), once per fit: `monotonic` is the address
    of the fit's `n_cols` constraint words (Int32 -1 / 0 / 1, a classifier's signs flipped by the forest member,
    ensemble/forest_member_run.mojo `_monotonic_words`), 0 for every fit without the parameter. 0 runs the
    unconstrained body `_fit_forest_prepared_body[..., MONO=False]` (the builder, kernels and host steps every fit
    ran before); nonzero, the constrained builder (`Builder[..., MONO=True]`). An objective that does not serve the
    constraint (`O.monotonic_ok` False: the multi-output and survival objectives) never instantiates it; its callers
    pass no constraint (the member refuses one first).

    `MONO_SERVED` (audit w652a; default False): only the callers that can be handed a constraint (the RF image's
    member fits, ensemble/mojolearn_rf_run.mojo `_rf_classifier_fit_forest` / `_rf_regressor_fit_forest`) set it,
    so they alone instantiate the constrained body beside the unconstrained one; every other caller (AdaBoost and
    DART rounds, the data sessions, the native checks) compiles the one body it compiled before."""
    comptime if GIVEN_SERVED:
        if given_rows != 0:
            if missing or monotonic != 0 or oob_score or rf_params.bootstrap or tree_start != 0:
                raise Error("mojolearn: internal error (please report it): the trees' own rows are a whole fit's without "
                    + "a bootstrap, missing values or constraints")
            return _fit_forest_prepared_body[O, False, False, True](
                ctx, x, y, sample_weight, n_rows, n_cols, n_unique_labels,
                rf_params, prep, keep_prep, scales, sample_weight_host, row_major,
                False, host_x_addr, tree_start, feature_importances,
                min_weight_leaf, notices_to_stderr, weights_on_device, label_codes,
                tree_importances, 0, tree_balanced, given_rows, given_each, given_stride,
            )
    comptime if MISSING_SERVED:
        if missing:
            # no in-fit out-of-bag pass (its walks test `x <= threshold` alone): the forest member runs it after the
            # fit over the stored missing sides, so `oob_score` goes down False and the forest reports none
            comptime if O.monotonic_ok and MONO_SERVED:
                if monotonic != 0:
                    return _fit_forest_prepared_body[O, True, True](
                        ctx, x, y, sample_weight, n_rows, n_cols, n_unique_labels,
                        rf_params, prep, keep_prep, scales, sample_weight_host, row_major,
                        False, host_x_addr, tree_start, feature_importances,
                        min_weight_leaf, notices_to_stderr, weights_on_device, label_codes,
                        tree_importances, monotonic, tree_balanced,
                    )
            if monotonic != 0:
                raise Error("NotImplementedError: monotonic_cst is not served by this objective or fit route (several "
                    + "outputs, or a fit that takes no constraint)")
            return _fit_forest_prepared_body[O, False, True](
                ctx, x, y, sample_weight, n_rows, n_cols, n_unique_labels,
                rf_params, prep, keep_prep, scales, sample_weight_host, row_major,
                False, host_x_addr, tree_start, feature_importances,
                min_weight_leaf, notices_to_stderr, weights_on_device, label_codes,
                tree_importances, 0, tree_balanced,
            )
    if missing:
        raise Error("ValueError: X contains NaN; this fit route takes no missing values (DecisionTree*, RandomForest* "
            + "and ExtraTrees* fitted on their own do)")
    comptime if O.monotonic_ok and MONO_SERVED:
        if monotonic != 0:
            return _fit_forest_prepared_body[O, True](
                ctx, x, y, sample_weight, n_rows, n_cols, n_unique_labels,
                rf_params, prep, keep_prep, scales, sample_weight_host, row_major,
                oob_score, host_x_addr, tree_start, feature_importances,
                min_weight_leaf, notices_to_stderr, weights_on_device, label_codes,
                tree_importances, monotonic, tree_balanced,
            )
    if monotonic != 0:
        raise Error("NotImplementedError: monotonic_cst is not served by this objective or fit route (several "
            + "outputs, or a fit that takes no constraint)")
    return _fit_forest_prepared_body[O, False](
        ctx, x, y, sample_weight, n_rows, n_cols, n_unique_labels,
        rf_params, prep, keep_prep, scales, sample_weight_host, row_major,
        oob_score, host_x_addr, tree_start, feature_importances,
        min_weight_leaf, notices_to_stderr, weights_on_device, label_codes,
        tree_importances, 0, tree_balanced,
    )


@always_inline
def _weigh_tree_draws[O: ObjectiveLike](
    ctx: DeviceContext, mut weights: DeviceBuffer[DType.float32], mut counts: DeviceBuffer[DType.int32],
    mut dataset: DatasetView[O.DataT, O.LabelT], mut sums: List[DeviceBuffer[DType.float32]], codes: Int, stride: Int,
    told: Int,
) raises:
    """`fit_forest`'s `tree_balanced`, once a tree after its labels were gathered in the order of its draws: their class
    weights into the builder's own `weights` stream, which the view then reads (as `Builder.stage_sampled_order` points it
    at a weighted fit's). A multi-output fit's label word is the draw's row in the per-output codes at `codes` (the
    device's rows x outputs), `stride` classes an output, `sums` its one fold buffer, and `told` the device address of the
    tree's two words of `tree_weight_share`; no other fit reads the four."""
    var at = weights.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    comptime if O.labels_are_planes:
        launch_tree_drawn_weights(
            ctx, rebind[MutPointer[Int32, MutUntrackedOrigin]](dataset.labels), counts, at,
            Int(dataset.n_sampled_rows), Int(dataset.num_outputs),
        )
    else:
        launch_tree_drawn_weights_multi(
            ctx, rebind[MutPointer[Int32, MutUntrackedOrigin]](dataset.labels),
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes), counts, sums[0], at,
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=told),
            Int(dataset.n_sampled_rows), Int(dataset.num_outputs) // stride, stride,
        )
    dataset.sample_weight = at
    dataset.has_sample_weight = True


@always_inline
def _take_given_rows(ctx: DeviceContext, dst: DeviceBuffer[DType.int32], table: DeviceBuffer[DType.int32], first: Int, count: Int) raises:
    """One tree's own rows out of the fit's table, device to device on the queue (GIVEN bodies alone)."""
    log_launch_ctx(ctx, "copy_given_rows")
    ctx.enqueue_copy(dst_buf=dst.create_sub_buffer[DType.int32](0, count), src_buf=table.create_sub_buffer[DType.int32](first, count))


def _fit_forest_prepared_body[
    O: ObjectiveLike, MONO: Bool, MISSING: Bool = False, GIVEN: Bool = False
](
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[O.LabelT],
    mut sample_weight: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    n_unique_labels: Int,
    mut rf_params: RF_params,
    mut prep: List[ForestPrep],
    keep_prep: Bool,
    scales: BinScales = BinScales(1.0, 1.0),
    sample_weight_host: List[Float32] = List[Float32](),
    row_major: Bool = False,
    oob_score: Bool = False,
    host_x_addr: Int = 0,
    tree_start: Int = 0,
    feature_importances: Bool = False,
    min_weight_leaf: Float32 = Float32(0),
    notices_to_stderr: Bool = True,
    weights_on_device: Bool = False,
    label_codes: Int = 0,
    tree_importances: Bool = False,
    monotonic: Int = 0,
    tree_balanced: Bool = False,
    given_rows: Int = 0,
    given_each: Int = 0,
    given_stride: Int = 0,
) raises -> RandomForestMetaData[O.DataT, O.LabelT] where (
    O.DataT == DType.float32
):
    """`RandomForest::fit`, `randomforest.cuh:286-370`. THE FOREST LOOP.

    MONO (lane w652; `fit_forest_prepared` selects it once per fit): every builder is the constrained
    `Builder[..., MONO=True]`, handed the fit's constraint words (`monotonic`, n_cols Int32) once before the first
    tree; MONO False is the body every fit ran before (`monotonic` unread).

    `tree_importances` (with `feature_importances`; w7-audit): also keep
    each tree's own vector in `tree_importances_` (XF_SHAPE_TREE_IMPORTANCE,
    a Bagging's batched forest only); off, no per-tree word is made.

    `weights_on_device` (lane n5-prophet-adaboost-loops): `sample_weight`
    holds the fit's n_rows weights although `sample_weight_host` is empty
    (a caller whose weights never leave the device: AdaBoost's rounds).

    `label_codes` (audit trees-multioutput): the device address of a
    multi-output fit's per-output class codes (rows x n_outputs int32,
    indexed by the original row; `y` then holds each row's original
    index), handed to every builder (`Builder.label_codes`,
    `ObjectiveLike.SetLabelCodes`). 0 for every other fit: the
    single-output objectives ignore it. The caller keeps the buffer alive
    past this call.

    `tree_balanced`: scikit-learn's class_weight='balanced_subsample' with a
    bootstrap: each tree's draws are weighed in its split scores and leaves
    by the class weights counted over those draws
    (ensemble/tree_class_weight.mojo), over the weighted classification bin;
    `scales` is then chosen for a tree's total weight, its number of draws.
    `sample_weight`, when given, still steers the draws alone.

    `min_weight_leaf` (lane sk-kernels) is scikit-learn's least summed
    sample weight per child, read by the weighted objectives only
    (`ObjectiveLike.SetMinWeightLeaf`); 0 checks nothing.

    GENERIC OVER THE OBJECTIVE, as `Builder<ObjectiveT>` is, so a
    REGRESSION forest and a classification forest are the same code with a
    different `O`. That was not true until `objectives.mojo` declared
    `ObjectiveLike`.

    FLOAT32 FEATURES ONLY, and that is inherited rather than chosen here.
    cuML instantiates for `float` and `double` (their `-double.cu` TUs);
    this implementation has no float64 on device at all, so `computeQuantiles` is
    float32-only upstream of this function and the `double` instantiations
    are declined where the bins are (DEVIATION 114). The LABEL type is
    `O.LabelT` and is free -- Int32 for classification, Float32 for
    regression.

    Their body, in their order, with the two things that are easy to get
    wrong called out:

    1. **THE QUANTILES ARE COMPUTED ONCE FOR THE WHOLE FOREST** (`:317-325`),
       before the tree loop and outside it, from the FULL dataset and the
       FOREST's seed -- not per tree and not from the tree's bootstrap
       sample. Every tree in the forest bins against the same edges. An implementation
       that recomputed them per tree would produce a defensible-looking
       forest that is not theirs, and nothing downstream would say so.
       Note also the hard-coded `4` at `:322`: `oversampling_factor` is a
       literal at this call site, never the signature default.

    2. **`max_samples` IS IGNORED AND OVERWRITTEN when bootstrap is off**
       (`:301-306`), with a warning. Theirs mutates `rf_params`, so a caller
       that reads it back afterwards sees 1.0; ours does the same, which is
       why `rf_params` is `mut`.

    The `#pragma omp parallel for num_threads(n_streams)` at `:337` is
    DEVIATION 117, IMPLEMENTED: K = n_streams trees pipelined over the one
    queue (see the driver below), and no output bit depends on it because
    every tree's rows and every node's columns are pure hashes of
    `(seed, tree_id)` and `(seed, tree_id, node_id)`.

    Their `DT::DecisionTree::fit` call (`:353-366`) passes the FOREST seed
    and the tree INDEX separately; the per-tree hashing happens below, in
    `RowSampler` and in the builder's feature sampler. Passing an
    already-hashed seed down would double-hash and produce a different
    forest.
    """
    # fam2-forests: the two candidates may now be compiled together. A
    # tree whose bootstrap rows are sorted takes the two-launch route at
    # run time (`fused_gather_ok` below), because the fused launch stages
    # labels in DRAWN order and the sort would leave them misaligned.
    # A shard retains GLOBAL tree IDs for row and feature RNG. Quantiles
    # still use the complete data and original forest seed on each device.
    if tree_start < 0 or tree_start + Int(rf_params.n_trees) > 2147483647:
        raise Error("invalid global tree range")
    if tree_start != 0 and oob_score:
        raise Error("OOB scoring requires the complete forest")
    if n_rows <= 0:
        raise Error("Invalid n_rows " + String(n_rows))
    if n_cols <= 0:
        raise Error("Invalid n_cols " + String(n_cols))
    rf_params.validity_check()
    rf_params.check()

    # DEVIATION 401 (identity-trace checkpoints) and 402 (stage timers):
    # ONE instrument set per fit, read from the environment here and
    # threaded down by `mut` reference -- one sequence counter, so K
    # pipelined builders cannot interleave two traces into one file. Both
    # are off by default; see `ensemble/instruments.mojo`.
    var instr = FitInstruments()
    var t_fit = instr.times.start()
    if instr.trace.enabled:
        instr.trace.header(
            "fit_forest n_rows="
            + String(n_rows)
            + " n_cols="
            + String(n_cols)
            + " n_trees="
            + String(rf_params.n_trees)
            + " n_streams="
            + String(rf_params.n_streams)
            + " seed="
            + String(rf_params.seed)
            + " max_depth="
            + String(rf_params.tree_params.max_depth)
            + " max_n_bins="
            + String(rf_params.tree_params.max_n_bins)
            + " bootstrap="
            + String(rf_params.bootstrap)
        )

    # `randomforest_common.pyx:497-499` -- "Out of bag estimation only
    # available if bootstrap=True". Without a bootstrap every tree sees
    # every row, so no row is ever out of bag and the score would be
    # computed over an empty set. Refused rather than returned as a NaN.
    if oob_score and not rf_params.bootstrap:
        raise Error(
            "Out of bag estimation only available if bootstrap=True"
        )

    # `randomforest_common.pyx:529-536`. THE PYTHON LAYER CLAMPS n_bins TO
    # n_rows (cuML warns; we do not: Andrew, 2026-11-24, scikit-learn never
    # emits it and it fired in every nested fit), and it does it HERE -- inside `_fit_forest`,
    # where n_rows is finally known -- not in `__init__`. Their C++ side
    # never checks it: `validity_check` only bounds it to (0, 1024]
    # (`decisiontree.cu:26-27`), so a C-API caller keeps whatever they
    # passed. This implementation sits at the C-API shape but is the only door a
    # caller has, so the clamp lives here or nowhere, and without it the
    # quantile pass below asks for more bins than there are rows.
    var notices = 0
    # (lane w1101) MISSING: one bin of every column is the missing rows', so the clamp leaves one more
    var bins_cap = Int32(n_rows)
    comptime if MISSING:
        bins_cap += Int32(1)
    if rf_params.tree_params.max_n_bins > bins_cap:
        rf_params.tree_params.max_n_bins = bins_cap
    comptime if MISSING:
        # (lane w1101) THE MISSING-AWARE FIT's own conditions, once per fit. A column holds a bin of numbers and the
        # missing bin (so at least two), a bin index is one byte (the missing bin is read from the binned dataset: the
        # searching histogram arm has no missing bin) and the table is this fit's own.
        if rf_params.tree_params.max_n_bins < Int32(2):
            rf_params.tree_params.max_n_bins = Int32(2)
        if rf_params.tree_params.max_n_bins > Int32(256):
            raise Error("ValueError: X contains NaN and the fit asks " + String(rf_params.tree_params.max_n_bins)
                + " bins: a fit with missing values bins every column into at most 256 (one of them the missing "
                + "rows'); ask n_bins <= 256, or impute the missing values")
        if keep_prep:
            raise Error("NotImplementedError: mojolearn: a fit whose X holds NaN makes its own quantile table (no "
                + "data session's kept table)")

    # `:298-309`
    if not rf_params.bootstrap and rf_params.max_samples != Float32(1.0):
        rf_notice(notices, RF_NOTICE_MAX_SAMPLES_IGNORED, notices_to_stderr)
        rf_params.max_samples = Float32(1.0)
    var n_sampled = n_sampled_rows_for(
        rf_params.bootstrap, rf_params.max_samples, n_rows
    )
    comptime if GIVEN:  # (lane w1397) the trees' own rows
        n_sampled = given_each
    if n_sampled <= 0:
        raise Error(
            "max_samples "
            + String(rf_params.max_samples)
            + " x n_rows "
            + String(n_rows)
            + " rounds to "
            + String(n_sampled)
            + " sampled rows; a tree needs at least one"
        )

    # DEVIATION 1942, row 10: the feature matrix is flushed on the device
    # BEFORE the quantile pass, which is the first kernel that reads it.
    # See `ftz_features_kernel`. FAST never enqueues this.
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        log_launch_ctx(ctx, "ftz_features")
        ctx.enqueue_function[ftz_features_kernel](
            x.unsafe_ptr(),
            Int64(n_rows * n_cols),
            grid_dim=_ceildiv(n_rows * n_cols, 256),
            block_dim=256,
        )

    # `:317-325` -- ONCE, for the whole forest, with their literal 4.
    # `prep` (trees-apple3): with `keep_prep` a table a former fit of the
    # same data session left is used as it is (its quantile sample was
    # drawn with THAT fit's seed); otherwise the table is this fit's own.
    var t_stage = instr.times.start()
    var use_bins = Int(rf_params.tree_params.max_n_bins) <= 256
    # RF_BINS_ROW_MAJOR (Apple): row-major bins when a row's bins fit one
    # 64-byte line, or (FAST only, RF_BINS_ROW_MAJOR_WIDE) the trees
    # sample at least half the features.
    var bins_row_major = False
    comptime if RF_BINS_ROW_MAJOR:
        bins_row_major = use_bins and n_cols <= 64
        comptime if RF_BINS_ROW_MAJOR_WIDE:
            bins_row_major = use_bins and (
                n_cols <= 64
                or 2 * n_sampled_cols_for(
                    rf_params.tree_params.max_features, n_cols
                ) >= n_cols
            )
    # TOMBSTONE: MOJOLEARN_TREES_T08 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T08.patch (with _LAYOUT and _BITS)
    var prep_kept = False
    if keep_prep and len(prep) == 1:
        if (
            prep[0].max_n_bins != Int(rf_params.tree_params.max_n_bins)
            or prep[0].n_rows != n_rows
            or prep[0].n_cols != n_cols
            or prep[0].use_bins != use_bins
            or prep[0].bins_row_major != bins_row_major
        ):
            raise Error(
                "fit_forest: the kept quantile table was built for another"
                " shape or bin count"
            )
        prep_kept = True
    else:
        prep.clear()
        var qr_new: QuantileResult
        # lane fast-4-trees (2026-12-03): `fast` takes `compute_quantiles_fast` (one fused launch: sample, shared-memory
        # sort, exact bin index, parallel unique); `identical` compiles only the call below, unchanged.
        # (lane w1101) MISSING: the table with the missing bin (quantiles_missing.mojo), one rule in both modes
        comptime if MISSING:
            qr_new = compute_quantiles_missing(
                ctx,
                x,
                Int(rf_params.tree_params.max_n_bins),
                n_rows,
                n_cols,
                4,
                rf_params.seed,
                row_major,
            )
        elif GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            qr_new = compute_quantiles(
                ctx,
                x,
                Int(rf_params.tree_params.max_n_bins),
                n_rows,
                n_cols,
                # TOMBSTONE: MOJOLEARN_RF_FAST_QSAMPLE (DROPPED-slower) deleted 2026-10-15 by 1a76955b5; code recoverable at 1a76955b5^.
                # Restore: git apply experiments/removed/MOJOLEARN_RF_FAST_QSAMPLE.patch
                4,
                rf_params.seed,
                row_major,
            )
        else:
            qr_new = _compute_quantiles_fast_arm(
                ctx,
                x,
                Int(rf_params.tree_params.max_n_bins),
                n_rows,
                n_cols,
                4,
                rf_params.seed,
                row_major,
            )
        var bin_bytes = n_rows*n_cols
        var d_bins_new = ctx.enqueue_create_buffer[DType.uint8](bin_bytes if use_bins else 1)
        prep.append(
            ForestPrep(
                qr_new^, d_bins_new^,
                Int(rf_params.tree_params.max_n_bins), n_rows, n_cols,
                use_bins, bins_row_major,
            )
        )
    instr.times.stop(ctx, "quantiles", t_stage)
    # DEVIATION 401 -- the forest's ONE quantile table. `nbins` is the
    # per-feature bin count, which is where the subnormal-flush divergence
    # (DEVIATION 123) lands FIRST on a cross-backend diff; `values` is the
    # full col-major table, whose tail past `nbins[col]` is the unique
    # pass's leftover -- a pure function of the input data, deterministic
    # per backend, so hashing the whole logical allocation is sound.
    if instr.trace.enabled:
        instr.trace.record_device(
            ctx, "forest.quantiles.nbins", prep[0].qr.n_bins_array
        )
        instr.trace.record_device(
            ctx, "forest.quantiles.values", prep[0].qr.quantiles_array
        )
    # `rebind` because `O.DataT` and `DType.float32` are EQUAL by this
    # function's `where` clause but not syntactically the same expression,
    # so the pointer types do not unify on their own. This is rebind's
    # documented job and it reinterprets nothing at runtime.
    var quantiles = Quantiles[O.DataT](
        rebind[MutPointer[Scalar[O.DataT], MutUntrackedOrigin]](
            prep[0].qr.quantiles_array.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        ),
        prep[0].qr.n_bins_array.unsafe_ptr()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    # DEVIATION 314 -- the dataset is BINNED once, right here, where
    # their quantiles are computed once (`:317-325`). The histogram
    # kernel re-derives `lower_bound(quantiles[col], value)` per element
    # per LEVEL per TREE (`builder_kernels_impl.cuh:341`); that index is
    # a pure function of (row, col) once the quantiles exist, so storing
    # it as one uint8 per element makes every later lookup a 1-byte read
    # of the SAME index -- bit-identical by construction, and the launch
    # -log attribution measured that kernel at 85.3% of device time at
    # 500k x 50. uint8 caps the index at 255, so `max_n_bins > 256`
    # keeps the searching path; the buffer is a 1-byte dummy then.
    if use_bins and not prep_kept:
        t_stage = instr.times.start()
        comptime if MISSING:
            # (lane w1101) the same launch shape; a NaN's index is its column's missing bin
            launch_bin_dataset_missing(
                ctx,
                rebind[MutPointer[Scalar[O.DataT], MutUntrackedOrigin]](
                    x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                ),
                prep[0].d_bins,
                quantiles.quantiles_array,
                quantiles.n_bins_array,
                Int(rf_params.tree_params.max_n_bins),
                n_rows,
                n_cols,
                n_cols if row_major else 1,
                1 if row_major else n_rows,
                bins_row_major,
            )
        else:
            launch_bin_dataset(
                ctx,
                rebind[MutPointer[Scalar[O.DataT], MutUntrackedOrigin]](
                    x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                ),
                prep[0].d_bins,
                quantiles.quantiles_array,
                quantiles.n_bins_array,
                Int(rf_params.tree_params.max_n_bins),
                n_rows,
                n_cols,
                n_cols if row_major else 1,
                1 if row_major else n_rows,
                bins_row_major,
            )
        instr.times.stop(ctx, "bin_dataset", t_stage)
        # DEVIATION 401 -- the pre-binned index matrix (DEVIATION 314),
        # one uint8 per (row, col), fully written by the kernel above.
        # Every level of every tree reads THIS; a divergence here explains
        # every histogram downstream of it.
        if instr.trace.enabled:
            instr.trace.record_device(ctx, "forest.binned", prep[0].d_bins)

    var has_sw = len(sample_weight_host) > 0 or weights_on_device
    # DEVIATION 2510 -- "host_setup": sampler, K builders, the shared
    # splits staging and the forest preallocation, stamped host-only so
    # the stage table can split `other`. Off unless MOJOLEARN_STAGE_TIMES=1.
    var t_host = instr.times.start()
    # DEVIATION 117, IMPLEMENTED: cuML's shipped forest loop is
    # `#pragma omp parallel for num_threads(n_streams)` over trees with a
    # stream pool (`randomforest.cuh:336-367`), and their Python default
    # is n_streams=4 (`randomforestclassifier.py:94`). One Metal queue and
    # one host thread use K-WAY PIPELINING below to amortize host waits:
    # K trees in flight, each suspended at its doSplit sync points, ONE
    # synchronize per cycle serving all of them. K=1 reproduces the serial
    # loop operation for operation.
    var k_streams = Int(rf_params.n_streams)
    if k_streams > Int(rf_params.n_trees):
        k_streams = Int(rf_params.n_trees)
    if k_streams < 1:
        k_streams = 1

    # TOMBSTONE: MOJOLEARN_TREES_T12 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T12.patch (with MOJOLEARN_TREES_T12_BYTES)

    var sampler = RowSampler(
        ctx,
        rf_params.bootstrap,
        rf_params.seed,
        n_rows,
        n_sampled,
        has_sw,
        Int(rf_params.n_trees) if oob_score else 0,
        n_slots=k_streams,
        sort_rows=n_cols >= ROWS_SORTED_MIN_COLS,
    )
    if has_sw:
        if not weights_on_device and len(sample_weight_host) < n_rows:
            raise Error(
                "sample_weight holds "
                + String(len(sample_weight_host))
                + " values but n_rows is "
                + String(n_rows)
            )
        # the weights are the device buffer the objective reads too
        # (`sample_weight`, `n_rows` Float32s); the host List only says
        # that weights were given
        sampler.prepare_weights(ctx, sample_weight)
    # (lane w1397) GIVEN: the trees' own rows on the device, one upload or one device copy a fit; every tree is grown on
    # its `given_each` of them, whatever their weights. No other body holds or fills anything here
    var given_table = List[DeviceBuffer[DType.int32]]()
    comptime if GIVEN:
        var given_words = Int(rf_params.n_trees) * given_stride
        given_table.append(ctx.enqueue_create_buffer[DType.int32](max(given_words, 1)))
        fold_x_fill_i32(ctx, given_table[0], given_rows, given_words)
        ctx.synchronize()  # (host words are the caller's until its entry returns)
        sampler.n_selected = given_each
    # The fused bootstrap rows + labels launch serves the plain bootstrap
    # arm only, and only when the rows stay in drawn order.
    var fused_gather_ok = rf_params.bootstrap and not has_sw
    comptime if ROWS_SORTED_SAMPLE:
        if sampler.sort_keys:
            fused_gather_ok = False

    # `RowSampler::tree_sample_weight`, `randomforest.cuh:166-167`:
    #
    #     return bootstrap_ ? nullptr : sample_weight_;
    #
    # with their comment: "Use sample weights in impurity / objective
    # calculation only when bootstrapping is not enabled." THIS IS EASY TO
    # MISS AND CHANGES THE MODEL. When bootstrapping, the weights are
    # already expressed by DRAWING rows in proportion to them, so feeding
    # them to the objective as well would apply them twice. When not
    # bootstrapping, the objective is the only place they can act. An implementation
    # that always passed the weights down would double-count on the
    # default path and look merely "differently regularised".
    var objective_sees_weights = has_sw and not rf_params.bootstrap

    var forest = RandomForestMetaData[O.DataT, O.LabelT](
        List[TreeMetaDataNode[O.DataT]](),
        rf_params,
        Int32(n_cols),
    )
    forest.notices = notices

    # DEVIATION 313: ONE Builder for the whole forest, reset per tree.
    # Their per-tree Builder construction allocates from RMM's POOLED
    # resources, so it is pointer carving; a Metal buffer create per tree
    # is a driver cost the reference never pays. See
    # `Builder.reset_for_tree` for the full argument. `builder_rows` is
    # what `sampler.n_selected` will hold in the loop -- constant across
    # one forest in every arm: three arms set it to `n_sampled`, and the
    # no-bootstrap weighted arm's value is fixed by `prepare_weights`
    # above. `reset_for_tree` re-checks it per tree and raises rather
    # than mis-sizing.
    var builder_rows = (
        sampler.n_selected if has_sw and not rf_params.bootstrap
        else n_sampled
    )
    # Pool-of-K: one Builder per pipeline slot, their stream pool's
    # per-stream workspaces.
    # DEVIATION 2001: the one comptime flag rides the Builder parameter;
    # False (the default everywhere else) keeps this the pre-2001 loop.
    var builders = List[Builder[O, LABELS_SAMPLED_ORDER, MONO, MISSING]]()
    # (lane w652) the fit's constraint words, read once (MONO only; n_cols words at the caller's address)
    var mono_words = List[Int32]()
    comptime if MONO:
        mono_words = List[Int32](length=n_cols, fill=Int32(0))
        unsafe_memcpy(dest=mono_words.unsafe_ptr(),
                      src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=monotonic), count=n_cols)
    for _ in range(k_streams):
        builders.append(
            Builder[O, LABELS_SAMPLED_ORDER, MONO, MISSING](
                ctx,
                rf_params.tree_params,
                Int32(0),
                rf_params.seed,
                builder_rows,
                n_cols,
                Int32(n_unique_labels),
                scales,
            )
        )
        builders[len(builders) - 1].min_weight_leaf = min_weight_leaf
        builders[len(builders) - 1].label_codes = label_codes
        comptime if MONO:
            builders[len(builders) - 1].set_monotonic(ctx, mono_words)

    # DEVIATION 1908: ONE splits staging for all K slots, so the cycle
    # below reads every in-flight tree's split results back in a single
    # copy (`flush_splits_downloads`) instead of one host-priced enqueue
    # per slot. `builders[k]` owns slot k -- the flush indexes by that.
    var split_staging = SplitStaging(
        ctx, k_streams, builders[0].splits_capacity_bytes()
    )
    # cpu4-forest: the OOB model is appended on the device as each tree
    # finishes (`OobForestStore`); nothing is allocated without OOB.
    var oob_store = OobForestStore(
        ctx,
        Int(rf_params.n_trees),
        Int(builders[0].num_outputs),
        oob_score,
    )
    for k in range(k_streams):
        builders[k].adopt_shared_splits(split_staging, k)

    # `:337-367` -- their tree loop, K-WAY PIPELINED (DEVIATION 117; see
    # the block above `k_streams`). Trees finish out of order, so the
    # forest is preallocated and each tree lands at ITS index.
    var n_trees = Int(rf_params.n_trees)
    for _ in range(n_trees):  # small-loop(n_trees: empty output tree slots): preallocates the host model container, no data
        forest.trees.append(
            TreeMetaDataNode[O.DataT](
                Int32(-1),
                Int32(0),
                Int32(0),
                Float64(0),
                List[Scalar[O.DataT]](),
                List[SparseTreeNode[O.DataT]](),
                Int32(0),
                List[Int32](),
            )
        )

    instr.times.stop_host("host_setup", t_host)

    # `tree_balanced`: the class counts of the tree being staged, one buffer for every slot (the one queue runs in order)
    var tree_counts = List[DeviceBuffer[DType.int32]]()
    var tree_sums = List[DeviceBuffer[DType.float32]]()  # a multi-output fit's: the fold of the tree's weights
    var tree_stride = 0  # its classes an output (`multi_output_scales`)
    var tree_told = List[DeviceBuffer[DType.float32]]()  # and two words a tree, read once after the loop (`tree_weight_share`)
    var told_at = 0
    if tree_balanced:
        if not (rf_params.bootstrap and LABELS_SAMPLED_ORDER and O.BinT.weighted and O.BinT.is_classification):
            raise Error("mojolearn: internal error (please report it): class weights of each tree's own rows are a "
                + "weighted classifier's with a bootstrap")
        comptime if O.labels_are_planes:
            tree_counts.append(ctx.enqueue_create_buffer[DType.int32](n_unique_labels + 1))
        else:
            tree_stride = Int(scales.label_scale)
            tree_counts.append(ctx.enqueue_create_buffer[DType.int32](
                tree_multi_count_words(n_unique_labels // tree_stride, tree_stride)
            ))
            tree_sums.append(ctx.enqueue_create_buffer[DType.float32](FOLD_TOTAL_AT + 1))
            tree_told.append(ctx.enqueue_create_buffer[DType.float32](2 * max(n_trees, 1)))
            told_at = Int(tree_told[0].unsafe_ptr())

    var states = List[TreeState[O]]()
    var slot_tree = List[Int]()
    var next_tree = 0
    # The fit loop clock (lane alm-forest, 2026-11-24; core/fit_loop_clock.mojo):
    # read once here, after the quantiles, the binned dataset, the sampler,
    # the K builders and the forest preallocation, immediately before the
    # first tree's first launch; read once more after the drain that ends
    # the loop below. Nothing is read inside the loop. Measurement only: no
    # computed bit changes.
    # lane alm-left: ONE synchronization before the clock (outside the
    # loop): the binning launch, the sampler's and builders' fills and any
    # queued upload of X finish here, so the region holds tree work only.
    ctx.synchronize()
    var loop_start = fit_loop_start()
    # PRIME: one tree per slot. A tree whose root is not expandable
    # (max_depth 0, min_samples_split too big) finishes inside
    # `begin_tree` and its slot immediately takes the next tree.
    for k in range(k_streams):
        if next_tree >= n_trees:
            break
        while next_tree < n_trees:
            t_stage = instr.times.start()
            comptime if GIVEN:
                _take_given_rows(ctx, sampler.selected_rows_[k], given_table[0], next_tree * given_stride, given_each)
            elif FUSED_BOOTSTRAP_GATHER:
                if fused_gather_ok:
                    launch_bootstrap_rows_labels(
                        ctx,
                        sampler.selected_rows_[k],
                        y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                        builders[k].labels_s.value().unsafe_ptr()
                        .unsafe_origin_cast[MutUntrackedOrigin](),
                        sampler.n_selected,
                        n_rows,
                        UInt64(Int(sampler.rng_seed_for(
                            Int32(tree_start + next_tree)
                        ))),
                    )
                    sampler.store_bootstrap_mask(
                        ctx, Int32(tree_start + next_tree), k
                    )
                else:
                    sampler.sample(ctx, Int32(tree_start + next_tree), k)
            else:
                sampler.sample(ctx, Int32(tree_start + next_tree), k)
            instr.times.stop(ctx, "row_sampling", t_stage)
            # DEVIATION 401 -- the tree's sampled rows, the first per-tree
            # divergence point (a pure hash of (seed, tree_id), so K-free).
            if instr.trace.enabled:
                instr.trace.record_device(
                    ctx,
                    "tree" + String(next_tree) + ".rows",
                    sampler.selected_rows_[k],
                    sampler.n_selected,
                )
            t_host = instr.times.start()
            builders[k].reset_for_tree(Int32(tree_start + next_tree), sampler.n_selected)
            var dataset = DatasetView[O.DataT, O.LabelT](
                rebind[MutPointer[Scalar[O.DataT], MutUntrackedOrigin]](
                    x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                ),
                y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                sample_weight.unsafe_ptr()
                .unsafe_origin_cast[MutUntrackedOrigin](),
                Int64(n_rows),
                Int64(n_cols),
                # `builder.cuh:238-239` -- row_major picks the strides.
                Int64(n_cols) if row_major else Int64(1),
                Int64(1) if row_major else Int64(n_rows),
                # `:151` -- the zero-weight arm selects FEWER rows than
                # `n_sampled_rows`; the builder must see the real count.
                Int32(sampler.n_selected),
                Int32(n_cols),
                sampler.rows_ptr(k),
                Int32(n_unique_labels),
                objective_sees_weights,
                # DEVIATION 314 -- shared read-only across all K slots.
                prep[0].d_bins.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                use_bins,
                bins_row_major,
            )
            # DEVIATION 2001 -- gather this tree's sampled-order stat
            # streams and repoint the view at them; every args blob the
            # builder stages from this view then carries them. Compiled
            # out under the default.
            comptime if LABELS_SAMPLED_ORDER:
                comptime if FUSED_BOOTSTRAP_GATHER:
                    if not fused_gather_ok:
                        builders[k].stage_sampled_order(ctx, dataset)
                    else:
                        dataset.labels = (
                            builders[k].labels_s.value().unsafe_ptr()
                            .unsafe_origin_cast[MutUntrackedOrigin]()
                        )
                else:
                    builders[k].stage_sampled_order(ctx, dataset)
            # class_weight='balanced_subsample': this tree's own class weights over the labels just gathered. Compiled
            # for the weighted classifier alone, whose fits without the word pay one compare a tree
            comptime if LABELS_SAMPLED_ORDER and O.BinT.weighted and O.BinT.is_classification:
                if tree_balanced:
                    _weigh_tree_draws[O](ctx, builders[k].sample_weight_s.value(), tree_counts[0], dataset, tree_sums,
                                         label_codes, tree_stride, told_at + 8 * next_tree)
            var ts = builders[k].begin_tree(ctx, dataset, quantiles, instr)
            instr.times.stop_host("host_begin_tree", t_host)
            if ts.done:
                t_host = instr.times.start()
                _oob_append_from_builder(
                    ctx, oob_store, builders[k],
                    len(ts.tree.sparsetree), next_tree,
                )
                swap(forest.trees[next_tree], ts.tree)  # (the state ends here: its nodes change hands)
                _record_tree(instr, forest.trees[next_tree], next_tree)
                instr.times.stop_host("tree_copy", t_host)
                next_tree += 1
                continue
            states.append(ts^)
            slot_tree.append(next_tree)
            next_tree += 1
            break

    # THE CYCLE: one synchronize covers every in-flight tree's enqueued
    # phase; each consume step immediately enqueues that tree's next
    # phase (or its successor tree's first), so the queue is never empty
    # while work remains. All work is still ordered on ONE GPU queue;
    # this does not reproduce concurrent execution on cuML's streams.
    var active = len(states)
    while active > 0:
        # DEVIATION 1908 -- every in-flight tree's pending splits
        # readback rides ONE copy. Enqueued here, after the previous
        # pass's kernels (the queue is in-order) and before the drain
        # that makes the host bytes readable; the first pass flushes the
        # prime loop's enqueues. When the loop exits, nothing is
        # pending: a slot records a pending count only by enqueueing a
        # phase, and a slot that enqueued one stays active.
        t_host = instr.times.start()
        flush_splits_downloads(ctx, split_staging, builders)
        instr.times.stop_host("flush_splits", t_host)
        # DEVIATION 402 -- "device_wait" is the one drain that serves
        # every in-flight tree's enqueued phase; `stop_host` because the
        # queue is empty at the stamp by construction.
        t_stage = instr.times.start()
        ctx.synchronize()
        instr.times.stop_host("device_wait", t_stage)
        for k in range(len(states)):
            if slot_tree[k] < 0:
                continue
            if not builders[k].advance_tree(
                ctx, quantiles, states[k], instr
            ):
                continue
            while True:
                t_host = instr.times.start()
                # the host-queue tree carries its model in `states[k].tree`
                _oob_append_from_builder(
                    ctx, oob_store, builders[k],
                    len(states[k].tree.sparsetree), slot_tree[k],
                )
                # and the slot's next tree begins a state of its own, so its nodes change hands
                swap(forest.trees[slot_tree[k]], states[k].tree)
                _record_tree(
                    instr, forest.trees[slot_tree[k]], slot_tree[k]
                )
                instr.times.stop_host("tree_copy", t_host)
                if next_tree >= n_trees:
                    slot_tree[k] = -1
                    active -= 1
                    break
                t_stage = instr.times.start()
                comptime if GIVEN:
                    _take_given_rows(ctx, sampler.selected_rows_[k], given_table[0], next_tree * given_stride, given_each)
                elif FUSED_BOOTSTRAP_GATHER:
                    if fused_gather_ok:
                        launch_bootstrap_rows_labels(
                            ctx,
                            sampler.selected_rows_[k],
                            y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                            builders[k].labels_s.value().unsafe_ptr()
                            .unsafe_origin_cast[MutUntrackedOrigin](),
                            sampler.n_selected,
                            n_rows,
                            UInt64(Int(sampler.rng_seed_for(
                                Int32(tree_start + next_tree)
                            ))),
                        )
                        sampler.store_bootstrap_mask(
                            ctx, Int32(tree_start + next_tree), k
                        )
                    else:
                        sampler.sample(ctx, Int32(tree_start + next_tree), k)
                else:
                    sampler.sample(ctx, Int32(tree_start + next_tree), k)
                instr.times.stop(ctx, "row_sampling", t_stage)
                # DEVIATION 401 -- same checkpoint as the prime loop's.
                if instr.trace.enabled:
                    instr.trace.record_device(
                        ctx,
                        "tree" + String(next_tree) + ".rows",
                        sampler.selected_rows_[k],
                        sampler.n_selected,
                    )
                t_host = instr.times.start()
                builders[k].reset_for_tree(
                    Int32(tree_start + next_tree), sampler.n_selected
                )
                var dataset = DatasetView[O.DataT, O.LabelT](
                    rebind[MutPointer[Scalar[O.DataT], MutUntrackedOrigin]](
                        x.unsafe_ptr()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    ),
                    y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    sample_weight.unsafe_ptr()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                    Int64(n_rows),
                    Int64(n_cols),
                    Int64(n_cols) if row_major else Int64(1),
                    Int64(1) if row_major else Int64(n_rows),
                    Int32(sampler.n_selected),
                    Int32(n_cols),
                    sampler.rows_ptr(k),
                    Int32(n_unique_labels),
                    objective_sees_weights,
                    # DEVIATION 314.
                    prep[0].d_bins.unsafe_ptr().unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    use_bins,
                    bins_row_major,
                )
                # DEVIATION 2001 -- as in the prime loop above.
                comptime if LABELS_SAMPLED_ORDER:
                    comptime if FUSED_BOOTSTRAP_GATHER:
                        if not fused_gather_ok:
                            builders[k].stage_sampled_order(ctx, dataset)
                        else:
                            dataset.labels = (
                                builders[k].labels_s.value().unsafe_ptr()
                                .unsafe_origin_cast[MutUntrackedOrigin]()
                            )
                    else:
                        builders[k].stage_sampled_order(ctx, dataset)
                # class_weight='balanced_subsample', as in the prime loop above
                comptime if LABELS_SAMPLED_ORDER and O.BinT.weighted and O.BinT.is_classification:
                    if tree_balanced:
                        _weigh_tree_draws[O](ctx, builders[k].sample_weight_s.value(), tree_counts[0], dataset, tree_sums,
                                             label_codes, tree_stride, told_at + 8 * next_tree)
                states[k] = builders[k].begin_tree(
                    ctx, dataset, quantiles, instr
                )
                instr.times.stop_host("host_begin_tree", t_host)
                slot_tree[k] = next_tree
                next_tree += 1
                if not states[k].done:
                    break

    t_host = instr.times.start()
    var shares = List[Float32](length=2 * n_trees if len(tree_told) > 0 else 0, fill=Float32(0))
    if len(tree_told) > 0:
        ctx.enqueue_copy(dst_ptr=shares.unsafe_ptr(), src_buf=tree_told[0].create_sub_buffer[DType.float32](0, len(shares)))
    ctx.synchronize()
    # The loop's end: the drain above is the existing one after the last
    # tree's last launch (no synchronization added); `n_trees` trees built.
    forest.fit_loop = fit_loop_stop(loop_start, n_trees)
    # Mojo frees a value at its LAST USE; the builders' buffers must
    # outlive every launch that read them, so they are released only
    # after the drain above. The shared splits staging (DEVIATION 1908)
    # is under the same rule: every slot's kernels wrote into it.
    _ = builders^
    _ = len(tree_counts)
    _ = len(tree_sums)
    _ = len(tree_told)
    for t in range(len(shares) // 2):  # driver-loop: over the fitted trees
        forest.trees[t].weight_share = tree_weight_share(shares[2 * t], Int32(Int(shares[2 * t + 1])), sampler.n_selected)
    _ = split_staging^
    instr.times.stop_host("host_teardown", t_host)

    # `randomforest_common.pyx:669-670` -- after the tree loop, and only
    # if it was asked for.
    if oob_score:
        t_stage = instr.times.start()
        # lane trees-multi2: a multi-output objective (its label word a row index, `O.labels_are_planes` False) scores
        # against its per-output codes / targets at `label_codes`; the classifier's stride travels in the scales'
        # `label_scale` (multi_output_objective.mojo `multi_output_scales`). 0 / 1 for every other fit (comptime).
        var oob_stride = 1
        comptime if not O.labels_are_planes and O.BinT.is_classification:
            oob_stride = Int(scales.label_scale)
        compute_oob_score[O](
            ctx, forest, oob_store, sampler, x, y, n_rows, n_cols, row_major,
            host_x_addr, notices_to_stderr, label_codes, oob_stride,
        )
        instr.times.stop(ctx, "oob", t_stage)

    if feature_importances:
        var importance_values = List[Scalar[O.DataT]](length=n_cols,fill=0)
        var per_tree = List[Scalar[O.DataT]]()
        compute_feature_importances_host(forest,importance_values,per_tree,tree_importances)
        forest.feature_importances_ = importance_values^
        forest.tree_importances_ = per_tree^

    # Mojo frees a value at its LAST USE, and every buffer above reached a
    # kernel as a raw pointer. These uses keep them alive past the final
    # synchronize. Measured hazard, not a precaution.
    _ = sampler^
    _ = given_table^
    _ = oob_store^
    if not keep_prep:
        prep.clear()
    # DEVIATION 402 -- the stage table, printed only under
    # MOJOLEARN_STAGE_TIMES=1. `stop_host` because everything above has
    # drained.
    instr.times.stop_host("fit_total", t_fit)
    instr.times.report()
    # DEVIATION 2002: on a dead/saturated device (the 134 loaded window's
    # Metal context death) this loop's per-cycle readbacks -- the split
    # records and done flags the host queue is driven by -- deliver stale
    # zeros with no error, so every node quietly leafs out and the fit
    # returns a well-formed forest of stumps. The end-of-fit canary
    # (`xtrees/common/device_liveness.mojo`) raises instead; one drain per fit.
    assert_device_alive(ctx, "randomforest fit (fit_forest)")
    return forest^
