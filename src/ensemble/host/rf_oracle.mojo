# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The RandomForest fit on the host, a SECOND spelling of the device trainer
(workstream E batch 3, the rf-clf and rf-reg lanes, 2026-09-14).

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu`, a `DeviceContext` or
any module under `ensemble/` that defines a kernel. Constructs the device fit
reaches are RESTATED below with the file and line of the device routine they
MIRROR, except where the device's own body is GPU-free and shared (AGENTS.md
"One body per operation"): the PCG generator and the weighted-bootstrap draw
(ensemble/pcg_body.mojo, lane one-body, 2026-12-02).

WHAT IS MIRRORED, IN THE ORDER `fit_forest` REACHES IT
(`ensemble/randomforest.mojo:2299-2849`, IDENTICAL build, the default
flags: `LABELS_SAMPLED_ORDER` on, `ROWS_SORTED_SAMPLE` off,
`RETRY_PURE_NODES` off so a pure node is a leaf, `HIST_ITEMS_PER_THREAD` 4,
`HIST_SMEM_COPIES_DEFAULT` 1, the pinned split reduction)

  1. `n_bins` clamped to `n_rows` (`randomforest.mojo:2420-2426`) and
     `n_sampled_rows_for`'s Float32 round half away (`:2218-2252`).
  2. `ftz_features_kernel` (`:1260-1275`): X is flushed in place, once,
     before any reader. Every quantile, bin and partition compare below
     reads the flushed matrix.
  3. `compute_quantiles` (`batched_levelalgo/quantiles.mojo:728-925`): the
     shared row sample of `sample_owned_columns_kernel` (`:532-595`; RAFT's
     PCGenerator `:349-464` and the uint64 Lemire draw `:468-518`, the
     identity arm when `n_rows <= 4 * max_n_bins`), CUB's float twiddle
     order (`core/segmented_sort.mojo:101-105`) as an ascending sort of the
     twiddled keys, `quantile_bin_index` (`:700-725`, Float64 on the host,
     round half away), the gather and the `ftz`-compared unique of
     `compute_quantiles_batched_kernel` (`:598-660`).
  4. `bin_dataset_kernel` (`kernels/builder_kernels_impl.mojo:2971-3006`)
     with `lower_bound_aspace`'s clamped search (`:541-566`).
  5. Per tree, `RowSampler._sample_rows` (`randomforest.mojo:2093-2206`):
     the bootstrap arm is `uniform_int_kernel` (`core/philox.mojo:203-232`)
     at stride 110592, one Philox generator per output index
     (`PhiloxState` `:61-167`, `custom_next_uniform_int_u32` `:173-192`),
     seeded by `fnv1a32_hash_seed_tree`
     (`batched_levelalgo/random_utils.mojo:136-158`, DEVIATION 400's
     conditional high-half round); the no-bootstrap arm is the identity.
     The sampled-order label gather of DEVIATION 2001 is address-only and
     has no host counterpart to write: the host reads `labels[row]`.
  6. `Builder.begin_tree` / `advance_tree` (`builder.mojo:2719-2841`) over
     `NodeQueue` (`:167-433`): FIFO pops of `max_batch_size`, the
     `_is_expandable` test, `push`'s six mutations in their order.
  7. Per batch, `begin_batch_replay` / `advance_batch_replay` (`:2179-2320`): the
     sampling rounds (`max_sampling_rounds_for`, `sampled_cols_in_round`,
     `:143-164`), the column sample of `sampled_column_at`
     (`kernels/builder_kernels.mojo:315-335`, the per-node FNV seed
     `random_utils.mojo:162-176`, `core/shuffle_iterator.mojo:137-315`'s
     minstd keys and Feistel cycle walk), the histogram of
     `build_histograms_kernel` (`builder_kernels_impl.mojo:2149-2395`, an
     integer or fixed-point Int32 sum, so any order), `pdf_to_cdf`
     (`core/block_scan.mojo:288-350`, an integer prefix sum), the per-thread
     `Gain` of `find_best_splits_kernel` (`:2744-2922`, `objectives.mojo`
     Gini `:558-619`, Entropy `:622-700`, MSE `:922-978`), DEVIATION 2502's
     purity mark, the PINNED reduction `Split.eval_best_split_pinned`
     (`split.mojo:686-779`, width 32, phase 1 per group and phase 2 over
     the group results, each step a lockstep read then update),
     `_publish_to_global` (`:614-683`, the range midpoint then the slot's
     `update`), `_read_splits_host`' terminal rule (`builder.mojo:1733-1763`)
     and the retry of the invalid, non-terminal nodes.
  8. `enqueue_node_split_replay` (`builder.mojo:2357-2452`) through
     `launch_node_split_kernel` (`builder_kernels_impl.mojo:1472-1702`):
     the local left count of `count_local_left_kernel` (`:915-966`, the
     `value(row, colid) <= quesval` test on valid splits only) and the
     scan-by-key writer's placement (`:1069-1101`), which is a stable
     partition of each valid node's range; invalid nodes keep their order.
  9. `set_leaf_predictions` (`builder.mojo:2485-2666`) through
     `leaf_kernel` (`builder_kernels_impl.mojo:1837-1952`): the class-count
     or fixed-point label histogram over the leaf's range and
     `SetLeafVector` (`objectives.mojo:816-847`, `:1356-1376`).

The Split total order (`split.mojo:432-496`), the range merge and the
midpoint rule are restated as `HostSplit` below. The regression label
plane is `RegressionBin`'s (`bins.mojo:500-600`): `Int32(label * scale)`
truncated, summed in Int32, dequantized as `Float32(raw) / scale`; the
scale is the binding's `choose_scale` over the label magnitudes, as the GPU
binding computes it (`bindings/_mojolearn_rf.mojo:594-600`).

ADDED 2026-09-15 (the forest variant lanes rf-reg-poisson, rf-reg-gamma-ig
and rf-clf-balanced-parallel): the POISSON, GAMMA and INVERSE_GAUSSIAN gains
(`objectives.mojo:981-1245`, the storage-width right label sum, the `eps_`
guards, `identical_log`), and the class-weighted BOOTSTRAP, whose weights
act only through the row draw (`randomforest.mojo:2570-2582`):
`prepare_weights`' Float64 CDF and the Philox `uniform<double>` draws read
through `upper_bound` (`:2098-2135`).

ADDED 2026-09-27 (lane/algos-trees): class weights WITHOUT bootstrap, the
weighted objective (`WeightedClassificationBin`, `bins.mojo:410-497`): the
rows are the nonzero-weight rows in order (`prepare_weights`,
`randomforest.mojo:2040-2100`, the root count is theirs); each row adds one
count and `Int32(weight * weight_scale)` (`_quantize`, a Float32 product
truncated) to its class plane; the scale is `choose_scale(sum of weights,
n_rows)` (`bindings/_mojolearn_rf.mojo:439-443`); `Weight()` is
`Float32(raw) / scale`; `WeightAt` folds the class planes in class order
through `ftz`; Gini and entropy read those Float32 weights
(`objectives.mojo:548-700`) while node length, `min_samples_leaf` and the
purity test read the counts; the leaf is `SetLeafVector` over the weights
(`objectives.mojo:814-847`).

WHAT IS REFUSED BY NAME: `max_n_bins > 1024` (their own refusal). OOB
scoring never crosses the GPU binding either.

THE FAULT ARM (ensemble/sabotage/w1084e_rf_oracle_draws_host.patch) draws
every bootstrap row, weighted or not, from the NEXT Philox subsequence (`i + 1`
in place of `i`), so every tree of a bootstrap forest trains on a different row
multiset, and adds one to every node's column-sample seed. An arm on an integer
fold could not fail: every histogram here is an integer sum that no order
moves.

The restatement is a prediction until measured. The four-column diff of
the core verify (core/schema/verify_lanes*.json; the old tools/identity_break.py
lanes are at 838ad63a2e) on the rf-clf and rf-reg lanes is the measurement.
"""
# TOMBSTONE: MOJOLEARN_TREES_T14 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T14.patch
# TOMBSTONE: MOJOLEARN_TREES_T14_EXACT (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T14_EXACT.patch (same patch as T14)
from std.math import ceildiv, floor
from std.memory import bitcast, unsafe_memcpy
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop

from checks.fixed_point import choose_scale
from core.abs_sum_blocked_host import host_abs_sum_blocked
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from ensemble.host_layout import has_nan_f32_threaded
from core.lemire_draw import custom_next_uniform_int_u32
from core.philox_state import PhiloxState, custom_next_uniform_double  # the bootstrap's generator, the device's
from ensemble.gain_words import (  # the split gains, the device objectives' bodies
    dequantize as _dequantize, dequantize_wide as _dequantize_wide, entropy_gain_class, gain_inverse, gain_side_empty, gamma_gain_words, gini_gain_class, inverse_gaussian_gain_words,
    mse_gain_words, poisson_gain_words,
)
from ensemble.leaf_moment_body import leaf_moment_add  # lane w702: a multi-output leaf's moments, the device's body
from ensemble.tree_class_weight import tree_drawn_weights_host, tree_drawn_weights_multi_host
from ensemble.pcg_body import PCGenerator, custom_next_uniform_int_u64, wb_draw_row, weight_quantum
from ensemble.best_first import (
    BestFirstHeap, BestFirstRecord, frontier_key,
    max_leaf_nodes_refusal,
)
from core.rf_notices import rf_notice, RF_NOTICE_MAX_SAMPLES_IGNORED
# lane nf-portfolio-rsf (2026-12-01): the random survival forest's log-rank statistic, the body its device
# objective (survx/rsf_objective.mojo) calls
from ensemble.rsf_body import rsf_host_logrank_gain  # lane untangle2-meta: the RSF body moved to the trees family
# lane w652: scikit-learn's monotonic_cst, the one body the device's constrained builder calls
from ensemble.monotonic_cst import (
    mono_child_bounds, mono_clip, mono_highest, mono_lowest, mono_middle, mono_split_ok, mono_value,
)
# lane w1101: missing values (a NaN in X), the words and the bodies the device's missing-aware builder calls
from ensemble.missing_side import (
    MISSING_ALL_LEFT, MISSING_SIDE_LEFT, MISSING_SIDE_NONE, MISSING_SIDE_RIGHT, missing_alone_right, missing_column,
    missing_goes_left, missing_goes_left_bit, missing_is, missing_side, missing_word,
)
from core.host_finite_scan import host_any_inf_f32
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL


#: `CRITERION` (`ensemble/decisiontree/decisiontree.mojo`, cuML's
#: `algo_helper.h:10-19`).
comptime RF_GINI = 0
comptime RF_ENTROPY = 1
comptime RF_MSE = 2
comptime RF_MAE = 3
comptime RF_POISSON = 4
comptime RF_GAMMA = 5
comptime RF_INVERSE_GAUSSIAN = 6
comptime RF_CRITERION_END = 7
# lane nf-portfolio-rsf (2026-12-01): the random survival forest's criterion (survx/rsf_words.mojo
# RSF_HOST_LOGRANK), a classification forest over the time-slot codes whose gain is the log-rank statistic. Not a
# cuML CRITERION: only the survx binding passes it.
comptime RF_LOGRANK = 8

#: `TPB_DEFAULT` (`builder.mojo:57`, `builder_kernels_impl.mojo:437`): the
#: block width of `find_best_splits_kernel` and so of the Gain threads.
comptime RF_TPB = 128

#: `PINNED_SPLIT_REDUCE_LANES` (`split.mojo:202`), DEVIATION 404.
comptime RF_PINNED_LANES = 32

#: `oversampling_factor`, the literal at `randomforest.mojo:2469`.
comptime RF_QUANTILE_OVERSAMPLING = 4

#: `RNG_STRIDE` (`core/philox.mojo:200`), the bootstrap launch stride.
comptime RF_RNG_STRIDE = 110592

#: `-std::numeric_limits<float>::max()`, `Split::Min()` (`split.mojo:289-300`).
comptime RF_SPLIT_MIN = Float32(-3.4028234663852886e38)


# ===========================================================================
# THE PARAMETERS, `RF_params` + `DecisionTreeParams` as the binding fills them
# (`bindings/_mojolearn_rf.mojo:192-211`).
# ===========================================================================


@fieldwise_init
struct RfHostParams(ImplicitlyCopyable, Movable):
    var n_trees: Int
    var max_depth: Int
    var max_leaves: Int
    var max_features: Float32
    var max_n_bins: Int
    var min_samples_leaf: Int
    var min_samples_split: Int
    var min_impurity_decrease: Float32
    var bootstrap: Bool
    var max_samples: Float32
    var seed: UInt64
    var n_streams: Int
    var max_batch_size: Int
    var criterion: Int
    # scikit-learn's `max_leaf_nodes`, -1 for None: anything else grows each tree BEST-FIRST
    # (`DecisionTreeParams.max_leaf_nodes`, ensemble/best_first.mojo; `_rf_host_tree`).
    var max_leaf_nodes: Int


def rf_host_check_params(p: RfHostParams, classification: Bool) raises:
    """`RF_params.check` then `validity_check` (`randomforest.mojo:216-266`)
    and `DecisionTreeParams.check` (`decisiontree.mojo:248-319`), their
    messages, plus this file's refusals by name."""
    if p.criterion == RF_MAE:
        raise Error(
            "RuntimeError: split_criterion=MAE (absolute error) is not grown by the binned"
            " tree builder; pass another criterion"
        )
    if p.criterion < RF_GINI or (p.criterion > RF_CRITERION_END and p.criterion != RF_LOGRANK):
        raise Error(
            "split_criterion=" + String(p.criterion)
            + " is not a criterion: the codes run from 0 (gini) to 7;"
            " pass one of them"
        )
    if not (p.max_depth >= 0):
        raise Error("Invalid max depth " + String(p.max_depth))
    if not ((p.max_leaves == -1) or (p.max_leaves > 0)):
        raise Error("Invalid max leaves " + String(p.max_leaves))
    if p.max_leaf_nodes != -1 and p.max_leaf_nodes < 2:
        raise Error(max_leaf_nodes_refusal(p.max_leaf_nodes))
    if not ((p.max_features > 0) and (p.max_features <= 1.0)):
        raise Error(
            "max_features value " + String(p.max_features)
            + " outside permitted (0, 1] range"
        )
    if not (p.max_n_bins > 0):
        raise Error("Invalid max_n_bins " + String(p.max_n_bins))
    if not (p.max_n_bins <= 1024):
        raise Error("max_n_bins should not be larger than 1024")
    if not (p.min_samples_leaf >= 1):
        raise Error(
            "Invalid value for min_samples_leaf " + String(p.min_samples_leaf)
            + ". Should be >= 1."
        )
    if not (p.min_samples_split >= 2):
        raise Error(
            "Invalid value for min_samples_split: " + String(p.min_samples_split)
            + ". Should be >= 2."
        )
    if not (p.n_trees > 0):
        raise Error("Invalid n_trees " + String(p.n_trees))
    if not ((p.max_samples > 0) and (p.max_samples <= 1.0)):
        raise Error(
            "max_samples value " + String(p.max_samples)
            + " outside permitted (0, 1] range"
        )
    if not (p.n_streams > 0):
        raise Error("Invalid n_streams " + String(p.n_streams))
    if p.max_batch_size < 1:
        raise Error("rf host: max_batch_size must be >= 1")
    if classification:
        if (p.criterion != RF_GINI and p.criterion != RF_ENTROPY and p.criterion != RF_CRITERION_END
                and p.criterion != RF_LOGRANK):
            raise Error(
                "rf host: split criterion " + String(p.criterion)
                + " is not a classification criterion; pass GINI, ENTROPY or LOGRANK"
            )
    else:
        if (
            p.criterion != RF_MSE
            and p.criterion != RF_POISSON
            and p.criterion != RF_GAMMA
            and p.criterion != RF_INVERSE_GAUSSIAN
            and p.criterion != RF_CRITERION_END
        ):
            raise Error(
                "rf host: split criterion " + String(p.criterion)
                + " is not a regression criterion; pass MSE, POISSON, GAMMA or INVERSE_GAUSSIAN"
            )


# ===========================================================================
# RNG 1: RAFT's PCGenerator and the uint64 Lemire draw
# (`batched_levelalgo/quantiles.mojo:312-518`).
# ===========================================================================


# One generator for the device and the host column (lane one-body, 2026-12-02): `PCGenerator` and
# `custom_next_uniform_int_u64` from ensemble/decisiontree/batched_levelalgo/quantiles.mojo; the host's
# restated copies of the generator, its init, its bounded draw and the 128-bit product are removed (the same
# integer statements, so the same draws).


# ===========================================================================
# RNG 2: Philox4x32-10 and `uniformInt<int>` (`core/philox.mojo`).
# ===========================================================================


# The generator is core/philox_state.mojo `PhiloxState`, the device kernels' own (lane w1078: the ten-scalar copy kept
# here is gone), its bounded draw core/lemire_draw.mojo `custom_next_uniform_int_u32`.


# ===========================================================================
# RNG 3: FNV-1a seeds (`batched_levelalgo/random_utils.mojo:101-176`) and the
# feature shuffle (`core/shuffle_iterator.mojo:102-315`).
# ===========================================================================


def host_fnv1a32(hash: UInt32, txt: UInt32) -> UInt32:
    """`fnv1a32`, `random_utils.mojo:107-118`, four byte rounds low byte first."""
    var h = hash
    h ^= (txt >> 0) & UInt32(0xFF)
    h *= UInt32(16777619)
    h ^= (txt >> 8) & UInt32(0xFF)
    h *= UInt32(16777619)
    h ^= (txt >> 16) & UInt32(0xFF)
    h *= UInt32(16777619)
    h ^= (txt >> 24) & UInt32(0xFF)
    h *= UInt32(16777619)
    return h


def host_seed_tree(seed: UInt64, treeid: Int) -> UInt32:
    """`fnv1a32_hash_seed_tree`, `random_utils.mojo:136-158`, with DEVIATION
    400's high-half round exactly when the high half is nonzero."""
    var rs = UInt32(2166136261)
    rs = host_fnv1a32(rs, UInt32(seed & UInt64(0xFFFFFFFF)))
    var hi = UInt32((seed >> 32) & UInt64(0xFFFFFFFF))
    if hi != UInt32(0):
        rs = host_fnv1a32(rs, hi)
    rs = host_fnv1a32(rs, UInt32(treeid))
    return rs


def host_seed_tree_node(seed: UInt64, treeid: Int, nodeid: Int) -> UInt32:
    """`fnv1a32_hash_seed_tree_node`, `random_utils.mojo:162-176`: the uint64
    seed in two rounds (low, then high), the tree id, the node's TREE index."""
    var h = UInt32(2166136261)
    h = host_fnv1a32(h, UInt32(seed & UInt64(0xFFFFFFFF)))
    h = host_fnv1a32(h, UInt32((seed >> 32) & UInt64(0xFFFFFFFF)))
    h = host_fnv1a32(h, UInt32(treeid))
    h = host_fnv1a32(h, UInt32(nodeid))
    return h


def _host_lcg_next(mut x: UInt64) -> UInt64:
    """`lcg_next`, `shuffle_iterator.mojo:153-162`: advance, then return."""
    x = (UInt64(48271) * x) % UInt64(2147483647)
    return x


struct HostFeistel(Movable):
    """`FeistelBijection`, `core/shuffle_iterator.mojo:195-295`, built once per
    node. The device rebuilds it per sampled index; the keys and the walk
    are a pure function of `(num_elements, seed)`, so the values agree."""

    var num_elements: UInt64
    var left_bits: UInt64
    var right_bits: UInt64
    var left_mask: UInt64
    var right_mask: UInt64
    var keys: List[UInt32]

    def __init__(out self, num_elements: Int, seed: UInt32):
        self.num_elements = UInt64(max(1, num_elements))
        var max_index = self.num_elements - UInt64(1)
        # `bit_width(max_index)` with the `max(8, ...)` floor (`:232-239`).
        var width = 0
        var probe = max_index
        while probe != UInt64(0):
            width += 1
            probe >>= 1
        var total_bits = UInt64(max(8, width))
        self.left_bits = total_bits // UInt64(2)
        self.right_bits = total_bits - self.left_bits
        self.left_mask = (UInt64(1) << UInt64(self.left_bits)) - UInt64(1)
        self.right_mask = (UInt64(1) << UInt64(self.right_bits)) - UInt64(1)
        # `lcg_seed` (`:137-149`): `s % M`, a zero state rescued to 1.
        var x = UInt64(Int(seed)) % UInt64(2147483647)
        if x == UInt64(0):
            x = UInt64(1)
        self.keys = List[UInt32](capacity=24)
        for _ in range(24):
            # `key_stream_next` (`:166-191`): two rejection-tested draws,
            # high half first.
            var sp = UInt64(0)
            for _ in range(2):
                var u = _host_lcg_next(x) - UInt64(1)
                while u >= UInt64(2147418112):
                    u = _host_lcg_next(x) - UInt64(1)
                sp = ((sp << 16) + (u & UInt64(0xFFFF))) & UInt64(0xFFFFFFFF)
            self.keys.append(UInt32(Int(sp)))

    def _round_trip(self, val: UInt64) -> UInt64:
        """`_round_trip`, `shuffle_iterator.mojo:247-278`, 24 rounds, the
        32-bit shifts kept."""
        var l = (val >> self.right_bits) & UInt64(0xFFFFFFFF)
        var r = val & self.right_mask
        for i in range(24):
            var product = UInt64(0xD2B74407B1CE6E93) * l
            var f_k = ((product >> 32) & UInt64(0xFFFFFFFF)) ^ UInt64(Int(self.keys[i]))
            var b_k = product & UInt64(0xFFFFFFFF)
            var l_prime = f_k ^ r
            var r_prime = (
                (b_k << (self.right_bits - self.left_bits)) & UInt64(0xFFFFFFFF)
            ) | (r >> self.left_bits)
            l = l_prime & self.left_mask
            r = r_prime & self.right_mask
        return (l << self.right_bits) | r

    def at(self, index: Int) -> Int:
        """`__call__`, `shuffle_iterator.mojo:280-295`: a do-while cycle walk."""
        var n = UInt64(index)
        while True:
            n = self._round_trip(n)
            if n < self.num_elements:
                break
        return Int(n)


# ===========================================================================
# THE SPLIT CANDIDATE AND ITS TOTAL ORDER (`split.mojo:243-496`).
# ===========================================================================


@fieldwise_init
struct HostSplit(ImplicitlyCopyable, Movable):
    var pure: Int32
    var quesval: Float32
    var colid: Int32
    var best_metric_val: Float32
    var global_n_left: Int64
    var local_n_left: Int64
    var split_start: Int32
    var split_end: Int32

    @staticmethod
    def empty() -> HostSplit:
        """`Split()`, `split.mojo:302-312`."""
        return HostSplit(
            Int32(0), RF_SPLIT_MIN, Int32(-1), RF_SPLIT_MIN,
            Int64(0), Int64(0), Int32(-1), Int32(-1),
        )

    def is_valid(self) -> Bool:
        return self.colid != Int32(-1)

    def has_valid_split_range(self) -> Bool:
        """`split.mojo:339-342`."""
        return self.split_start >= Int32(0) and self.split_end >= self.split_start

    def replace_with(mut self, o: HostSplit) -> Bool:
        """`replace_with`, `split.mojo:383-402`; `local_nLeft` reset to 0."""
        self.quesval = o.quesval
        self.colid = o.colid
        self.best_metric_val = o.best_metric_val
        self.global_n_left = o.global_n_left
        self.local_n_left = 0
        self.split_start = o.split_start
        self.split_end = o.split_end
        return True

    def update(mut self, o: HostSplit) -> Bool:
        """`update`, `split.mojo:431-496`, branch for branch."""
        if o.best_metric_val > self.best_metric_val:
            return self.replace_with(o)
        if o.best_metric_val != self.best_metric_val:
            return False
        if o.colid > self.colid:
            return self.replace_with(o)
        if o.colid != self.colid:
            return False
        # `can_merge_equivalent_split_range` (`:344-357`).
        if (
            self.global_n_left == o.global_n_left
            and self.has_valid_split_range()
            and o.split_start >= Int32(0)
            and o.split_end >= o.split_start
        ):
            # `merge_equivalent_split_range` (`:359-381`).
            if o.split_start < self.split_start:
                self.split_start = o.split_start
            if o.split_end > self.split_end:
                self.split_end = o.split_end
            if o.quesval > self.quesval:
                self.quesval = o.quesval
            return True
        if o.quesval > self.quesval:
            return self.replace_with(o)
        return False


def host_pinned_reduce(mut threads: List[HostSplit], tpb: Int) raises -> HostSplit:
    """`eval_best_split_pinned`, `split.mojo:686-779`, for one block of `tpb`
    threads, returning thread 0's value before the publish.

    Phase 1 is the width-32 rotate-and-reduce per group of 32 threads: each
    step every thread reads its neighbor's PRE-step value (the read sits
    before a barrier, the update and store after it), so the step is a
    synchronous update. Phase 2 seeds group 0's lanes with the group
    results (lanes past the group count seed `Split()`) and runs the same
    steps over those 32 lanes."""
    comptime L = RF_PINNED_LANES
    if tpb % L != 0:
        raise Error("rf host: the pinned split reduction needs TPB % 32 == 0; pass a thread count that is a multiple of 32")
    var n_groups = tpb // L
    for g in range(n_groups):
        var off = L // 2
        while off >= 1:
            var snap = List[HostSplit](capacity=L)
            for v in range(L):
                snap.append(threads[g * L + v])
            for v in range(L):
                var cur = threads[g * L + v]
                _ = cur.update(snap[(v + off) % L])
                threads[g * L + v] = cur
            off = off // 2
    var lanes = List[HostSplit](capacity=L)
    for v in range(L):
        if v < n_groups:
            lanes.append(threads[v * L])
        else:
            lanes.append(HostSplit.empty())
    var off2 = L // 2
    while off2 >= 1:
        var snap2 = List[HostSplit](capacity=L)
        for v in range(L):
            snap2.append(lanes[v])
        for v in range(L):
            var cur2 = lanes[v]
            _ = cur2.update(snap2[(v + off2) % L])
            lanes[v] = cur2
        off2 = off2 // 2
    return lanes[0]


# ===========================================================================
# THE GAINS (`objectives.mojo`), Float32 through the IDENTICAL seams.
# ===========================================================================


def _cls_weight_at(hist: List[UInt32], i: Int, n_bins: Int, n_classes: Int) -> Int64:
    """`WeightAt`, `objectives.mojo:533-555`, the exact Int64 count."""
    var weight = Int64(0)
    for j in range(n_classes):
        weight = weight + Int64(Int(hist[n_bins * j + i]))
    return weight


def host_gini_gain(hist: List[UInt32], i: Int, n_bins: Int, n_classes: Int) -> Float32:
    """`GiniGain`, `objectives.mojo:557-619`."""
    var total_weight = _cls_weight_at(hist, n_bins - 1, n_bins, n_classes)
    var left_weight = _cls_weight_at(hist, i, n_bins, n_classes)
    var right_weight = total_weight - left_weight
    if gain_side_empty(total_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var inv_len = gain_inverse[DType.float32](total_weight)
    var inv_left = gain_inverse[DType.float32](left_weight)
    var inv_right = gain_inverse[DType.float32](right_weight)
    var gain = Float32(0.0)
    for j in range(n_classes):
        gain = gini_gain_class(gain, Int64(Int(hist[n_bins * j + i])), Int64(Int(hist[n_bins * j + n_bins - 1])),
                               inv_len, inv_left, inv_right)
    return gain


def host_entropy_gain(hist: List[UInt32], i: Int, n_bins: Int, n_classes: Int) -> Float32:
    """`EntropyGain`, `objectives.mojo:621-700`; `raft::log(2)` recomputed per
    term where they compute it."""
    var total_weight = _cls_weight_at(hist, n_bins - 1, n_bins, n_classes)
    var left_weight = _cls_weight_at(hist, i, n_bins, n_classes)
    var right_weight = total_weight - left_weight
    if gain_side_empty(total_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var gain = Float32(0.0)
    var inv_left = gain_inverse[DType.float32](left_weight)
    var inv_right = gain_inverse[DType.float32](right_weight)
    var inv_len = gain_inverse[DType.float32](total_weight)
    for c in range(n_classes):
        gain = entropy_gain_class(gain, Int64(Int(hist[n_bins * c + i])), Int64(Int(hist[n_bins * c + n_bins - 1])),
                                  inv_len, inv_left, inv_right)
    return gain


def _wcls_weight(wraw: List[Int32], off: Int, wscale: Float32) -> Float32:
    """`WeightedClassificationBin.Weight`, `bins.mojo:479-482`: the raw
    fixed-point weight over the scale (a power of two, so exact)."""
    return Float32(Int(wraw[off])) / wscale


def _wcls_weight_at(wraw: List[Int32], i: Int, n_bins: Int, n_classes: Int, wscale: Float32) -> Float32:
    """`WeightAt`, `objectives.mojo:548-570`, on the weighted bin: Float32,
    each partial through `ftz`, class order."""
    var weight = Float32(0)
    for j in range(n_classes):
        weight = ftz(weight + _wcls_weight(wraw, n_bins * j + i, wscale))
    return weight


def host_weighted_gini_gain(
    wraw: List[Int32], i: Int, n_bins: Int, n_classes: Int, wscale: Float32
) -> Float32:
    """`GiniGain`, `objectives.mojo:572-634`, on the weighted bin."""
    var total_weight = _wcls_weight_at(wraw, n_bins - 1, n_bins, n_classes, wscale)
    var left_weight = _wcls_weight_at(wraw, i, n_bins, n_classes, wscale)
    var right_weight = total_weight - left_weight
    if gain_side_empty(total_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var inv_len = gain_inverse[DType.float32](total_weight)
    var inv_left = gain_inverse[DType.float32](left_weight)
    var inv_right = gain_inverse[DType.float32](right_weight)
    var gain = Float32(0.0)
    for j in range(n_classes):
        gain = gini_gain_class(gain, _wcls_weight(wraw, n_bins * j + i, wscale),
                               _wcls_weight(wraw, n_bins * j + n_bins - 1, wscale), inv_len, inv_left, inv_right)
    return gain


def host_weighted_entropy_gain(
    wraw: List[Int32], i: Int, n_bins: Int, n_classes: Int, wscale: Float32
) -> Float32:
    """`EntropyGain`, `objectives.mojo:636-715`, on the weighted bin."""
    var total_weight = _wcls_weight_at(wraw, n_bins - 1, n_bins, n_classes, wscale)
    var left_weight = _wcls_weight_at(wraw, i, n_bins, n_classes, wscale)
    var right_weight = total_weight - left_weight
    if gain_side_empty(total_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var gain = Float32(0.0)
    var inv_left = gain_inverse[DType.float32](left_weight)
    var inv_right = gain_inverse[DType.float32](right_weight)
    var inv_len = gain_inverse[DType.float32](total_weight)
    for c in range(n_classes):
        gain = entropy_gain_class(gain, _wcls_weight(wraw, n_bins * c + i, wscale),
                                  _wcls_weight(wraw, n_bins * c + n_bins - 1, wscale), inv_len, inv_left, inv_right)
    return gain


def host_poisson_gain(
    counts: List[UInt32], label_sums: List[Int32], i: Int, n_bins: Int, scale: Float32
) -> Float32:
    """`PoissonGain`, `objectives.mojo:981-1064`: the right label sum
    subtracted at storage width (`LabelSumMinus`, `bins.mojo`), the `eps_`
    guards, every `raft::log` through `identical_log` (`core/tree_math.mojo`
    for Float32), each store flushed."""
    var parent_weight = Int64(Int(counts[n_bins - 1]))
    var left_weight = Int64(Int(counts[i]))
    var right_weight = parent_weight - left_weight
    if gain_side_empty(parent_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var label_sum = ftz(_dequantize(label_sums[n_bins - 1], scale))
    var left_label_sum = ftz(_dequantize(label_sums[i], scale))
    var right_label_sum = ftz(_dequantize_wide(
        Int64(Int(label_sums[n_bins - 1])) - Int64(Int(label_sums[i])), scale
    ))
    return poisson_gain_words(parent_weight, left_weight, right_weight, label_sum, left_label_sum, right_label_sum)


def host_gamma_gain(
    counts: List[UInt32], label_sums: List[Int32], i: Int, n_bins: Int, scale: Float32
) -> Float32:
    """`GammaGain`, `objectives.mojo:1067-1156`, `host_poisson_gain`'s shape
    with the weights as the log factors."""
    var parent_weight = Int64(Int(counts[n_bins - 1]))
    var left_weight = Int64(Int(counts[i]))
    var right_weight = parent_weight - left_weight
    if gain_side_empty(parent_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var label_sum = ftz(_dequantize(label_sums[n_bins - 1], scale))
    var left_label_sum = ftz(_dequantize(label_sums[i], scale))
    var right_label_sum = ftz(_dequantize_wide(
        Int64(Int(label_sums[n_bins - 1])) - Int64(Int(label_sums[i])), scale
    ))
    return gamma_gain_words(parent_weight, left_weight, right_weight, label_sum, left_label_sum, right_label_sum)


def host_inverse_gaussian_gain(
    counts: List[UInt32], label_sums: List[Int32], i: Int, n_bins: Int, scale: Float32
) -> Float32:
    """`InverseGaussianGain`, `objectives.mojo:1159-1245`: no transcendental."""
    var parent_weight = Int64(Int(counts[n_bins - 1]))
    var left_weight = Int64(Int(counts[i]))
    var right_weight = parent_weight - left_weight
    if gain_side_empty(parent_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var label_sum = ftz(_dequantize(label_sums[n_bins - 1], scale))
    var left_label_sum = ftz(_dequantize(label_sums[i], scale))
    var right_label_sum = ftz(_dequantize_wide(
        Int64(Int(label_sums[n_bins - 1])) - Int64(Int(label_sums[i])), scale
    ))
    return inverse_gaussian_gain_words(
        parent_weight, left_weight, right_weight, label_sum, left_label_sum, right_label_sum
    )


def host_mse_gain(
    counts: List[UInt32], label_sums: List[Int32], i: Int, n_bins: Int, scale: Float32
) -> Float32:
    """`MSEGain`, `objectives.mojo:921-978`, over `RegressionBin`'s count and
    fixed-point label planes."""
    var parent_weight = Int64(Int(counts[n_bins - 1]))
    var left_weight = Int64(Int(counts[i]))
    var right_weight = parent_weight - left_weight
    if gain_side_empty(parent_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var label_sum = ftz(_dequantize(label_sums[n_bins - 1], scale))
    var left_label_sum = ftz(_dequantize(label_sums[i], scale))
    return mse_gain_words(parent_weight, left_weight, right_weight, label_sum, left_label_sum)


def host_weighted_reg_gain(
    criterion: Int, wraw: List[Int32], label_sums: List[Int32], i: Int, n_bins: Int,
    scale: Float32, wscale: Float32,
) -> Float32:
    """The weighted regression gains (`WeightedRegressionBin`, the device's
    `RegressionObjectiveFunction[..., WeightedRegressionBin]`: `MSEGain`,
    `PoissonGain`, `GammaGain`, `InverseGaussianGain`, `objectives.mojo`)
    on the host column (lane sk-last): the statements of the count gains
    above with the weights the dequantized Float32 weight plane
    (`Weight()`), the right weight their Float32 difference, as the device
    computes it. `label_sums` holds the fixed-point label * weight sums."""
    var parent_weight = _dequantize(wraw[n_bins - 1], wscale)
    var left_weight = _dequantize(wraw[i], wscale)
    var right_weight = parent_weight - left_weight
    if gain_side_empty(parent_weight, left_weight, right_weight):
        return RF_SPLIT_MIN
    var label_sum = ftz(_dequantize(label_sums[n_bins - 1], scale))
    var left_label_sum = ftz(_dequantize(label_sums[i], scale))
    if criterion == RF_POISSON or criterion == RF_GAMMA or criterion == RF_INVERSE_GAUSSIAN:
        var right_label_sum = ftz(_dequantize_wide(
            Int64(Int(label_sums[n_bins - 1])) - Int64(Int(label_sums[i])), scale
        ))
        if criterion == RF_POISSON:
            return poisson_gain_words(
                parent_weight, left_weight, right_weight, label_sum, left_label_sum, right_label_sum
            )
        if criterion == RF_GAMMA:
            return gamma_gain_words(
                parent_weight, left_weight, right_weight, label_sum, left_label_sum, right_label_sum
            )
        return inverse_gaussian_gain_words(
            parent_weight, left_weight, right_weight, label_sum, left_label_sum, right_label_sum
        )
    return mse_gain_words(parent_weight, left_weight, right_weight, label_sum, left_label_sum)


# ===========================================================================
# THE QUANTILES AND THE BINNED MATRIX, once per forest.
# ===========================================================================


struct RfHostQuantiles(Movable):
    var values: List[Float32]
    var n_bins: List[Int32]
    var bins: List[Int32]

    def __init__(out self):
        self.values = List[Float32]()
        self.n_bins = List[Int32]()
        self.bins = List[Int32]()


# the device sort's key and its inverse (CUB TwiddleIn / TwiddleOut; a NaN keyed as the one quiet NaN in `identical`)
from core.sort_key_words import float_to_sortable as _float_to_sortable, sortable_to_float as _sortable_to_float


def host_quantile_bin_index(bin: Int, sample_count: Int, max_n_bins: Int) -> Int:
    """`quantile_bin_index`, `quantiles.mojo:700-725`, Float64 round half away.

    fam2-forests `IDN_RF_QBIN_DEVICE`: the device computes the index in
    exact integers (`quantile_bin_index_exact`), and this host column
    computes the same expression. Other modes keep the Float64 form."""
    # TOMBSTONE: MOJOLEARN_IDN_RF_QBIN_DEVICE_OFF (unmeasured old path) deleted 2026-11-15 by expdel2-39-trees (this file's read); code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_RF_QBIN_DEVICE_OFF.expdel2-39-trees.patch
    # TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path switch) deleted 2026-11-15 by expdel2-39-trees (this file's read); code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-39-trees.patch (same hunk as the QBIN patch)
    # lane/review-fixes: the device gate's mode term too (quantiles.mojo)
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var ri = (2 * (bin + 1) * sample_count + max_n_bins) // (2 * max_n_bins)
        var idx_i = ri - 1
        if idx_i < 0:
            idx_i = 0
        if idx_i > sample_count - 1:
            idx_i = sample_count - 1
        return idx_i
    else:
        var bin_width = Float64(sample_count) / Float64(max_n_bins)
        var x = Float64(bin + 1) * bin_width
        var r = floor(x)
        if x - r >= Float64(0.5):
            r = r + Float64(1.0)
        var idx = Int(r) - 1
        if idx < 0:
            idx = 0
        if idx > sample_count - 1:
            idx = sample_count - 1
        return idx


def host_lower_bound(values: List[Float32], base: Int, n: Int, element: Float32) -> Int:
    """`lower_bound_aspace`, `builder_kernels_impl.mojo:541-566`: the search
    runs over `[0, n - 1]`, which clamps a value past the last quantile to
    `n - 1`."""
    var start = 0
    var end = n - 1
    while start < end:
        var mid = (start + end) // 2
        if values[base + mid] < element:
            start = mid + 1
        else:
            end = mid
    return start


def host_compute_quantiles[MISSING: Bool = False](
    x: List[Float32], n_rows: Int, n_cols: Int, max_n_bins: Int, seed: UInt64
) raises -> RfHostQuantiles:
    """`compute_quantiles` (`quantiles.mojo:728-925`) then `bin_dataset_kernel`
    (`builder_kernels_impl.mojo:2971-3006`). `x` is the FLUSHED column-major
    matrix.

    MISSING (lane w1101, selected once per fit by `rf_host_fit`): the device's `compute_quantiles_missing`
    (quantiles_missing.mojo, its module note's four steps) and `bin_dataset_missing_kernel` restated: the same
    sample; every sampled NaN as the one positive quiet NaN, so the sorted keys put the missing values last; the
    edges read from the column's non-missing samples into at most `max_n_bins - 1` bins by the exact integer index;
    the duplicates collapsed; the last non-missing edge and the missing bin's edge both the largest finite float32;
    a NaN binned at `n_bins - 1` and every other value among the edges before it. MISSING False: every statement
    it ran."""
    if max_n_bins <= 0:
        raise Error("max_n_bins must be positive")
    if n_rows <= 0:
        raise Error("n_rows must be positive")
    if n_cols <= 0:
        raise Error("n_cols must be positive")
    var global_rows = UInt64(n_rows)
    var budget = UInt64(max_n_bins) * UInt64(RF_QUANTILE_OVERSAMPLING)
    var sample_count = Int(global_rows if global_rows < budget else budget)
    var out = RfHostQuantiles()

    # `sample_owned_columns_kernel` (`:532-595`): ONE row per sample index,
    # shared by every column; the identity when the budget covers the data.
    var sample_rows = List[Int](capacity=sample_count)
    for sample_idx in range(sample_count):
        var global_row = UInt64(sample_idx)
        if UInt64(sample_count) != global_rows:
            var gen = PCGenerator.init_pcg(seed, UInt64(sample_idx), UInt64(0))
            global_row = custom_next_uniform_int_u64(gen, UInt64(0), global_rows)
        sample_rows.append(Int(global_row))

    var bin_idx = List[Int](capacity=max_n_bins)
    for b in range(max_n_bins):
        bin_idx.append(host_quantile_bin_index(b, sample_count, max_n_bins))

    out.values = List[Float32](length=n_cols * max_n_bins, fill=Float32(0.0))
    out.n_bins = List[Int32](length=n_cols, fill=Int32(0))
    for col in range(n_cols):
        # The segmented radix sort (`core/segmented_sort.mojo`) over CUB's
        # twiddled keys: an ascending sort of the keys, which moves bits
        # and sums nothing.  The production host path may use the standard
        # integer sort here: the keys already encode the complete float
        # total order, and equal keys are identical bits, so stability is
        # unobservable while avoiding quadratic quantile preprocessing.
        var keys = List[UInt32](capacity=sample_count)
        comptime if MISSING:
            # `canonical_missing_kernel`, then the same keys: a missing sample's key is above every number's
            var known = 0
            for s in range(sample_count):
                var word = bitcast[DType.uint32](x[col * n_rows + sample_rows[s]])
                if (word & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
                    word = UInt32(0x7FC00000)
                else:
                    known += 1
                keys.append(_float_to_sortable(word))
            sort(keys)
            # `compute_quantiles_missing_kernel`: the edges of the non-missing samples (the sorted head, `known` of
            # them), the unique, the two closing edges
            var col_m = col * max_n_bins
            var real = max_n_bins - 1
            for b in range(real):
                var edge = MISSING_ALL_LEFT
                if known > 0:
                    var ri = (2 * (b + 1) * known + real) // (2 * real)  # `quantile_bin_index_exact(b, known, real)`
                    var at = ri - 1
                    if at < 0:
                        at = 0
                    if at > known - 1:
                        at = known - 1
                    edge = bitcast[DType.float32](_sortable_to_float(keys[at]))
                out.values[col_m + b] = edge
            var wm = 1
            for r in range(1, real):
                var prev_m = out.values[col_m + wm - 1]
                var cur_m = out.values[col_m + r]
                if ftz(cur_m) != ftz(prev_m):
                    out.values[col_m + wm] = cur_m
                    wm += 1
            out.values[col_m + wm - 1] = MISSING_ALL_LEFT
            out.values[col_m + wm] = MISSING_ALL_LEFT
            out.n_bins[col] = Int32(wm + 1)
            continue
        for s in range(sample_count):
            keys.append(_float_to_sortable(bitcast[DType.uint32](x[col * n_rows + sample_rows[s]])))
        sort(keys)
        var col_q = col * max_n_bins
        # `compute_quantiles_batched_kernel` (`:598-660`): the gather, then
        # the sequential unique over `ftz`-flushed operands (DEVIATION 403).
        for b in range(max_n_bins):
            out.values[col_q + b] = bitcast[DType.float32](_sortable_to_float(keys[bin_idx[b]]))
        var w = 1
        for r in range(1, max_n_bins):
            var prev = out.values[col_q + w - 1]
            var cur = out.values[col_q + r]
            if ftz(cur) != ftz(prev):
                out.values[col_q + w] = cur
                w += 1
        out.n_bins[col] = Int32(w)

    # DEVIATION 314's binned matrix, the same index `lower_bound` returns.
    var bins = List[Int32](length=n_rows * n_cols, fill=Int32(0))
    var bin_tasks = host_predict_task_count_work(n_cols, 16 * n_rows * n_cols)
    var bin_chunk = host_predict_chunk(n_cols, bin_tasks)
    def _bin_columns(task: Int) {imm x, imm out, mut bins, imm n_rows, imm n_cols, imm max_n_bins, imm bin_chunk}:
        var lo = task * bin_chunk
        var hi = min(lo + bin_chunk, n_cols)
        for col in range(lo, hi):
            var nb = Int(out.n_bins[col])
            comptime if MISSING:
                # `bin_dataset_missing_kernel`: a NaN at the missing bin, every other value among the edges before it
                for row in range(n_rows):
                    var value = x[col * n_rows + row]
                    var bm = nb - 1
                    if not missing_is(value):
                        bm = host_lower_bound(out.values, col * max_n_bins, nb - 1, value)
                    bins[col * n_rows + row] = Int32(bm)
                continue
            for row in range(n_rows):
                var b = host_lower_bound(
                    out.values, col * max_n_bins, nb, x[col * n_rows + row]
                )
                bins[col * n_rows + row] = Int32(b)
    if bin_tasks == 1:
        _bin_columns(0)
    else:
        host_parallelize(_bin_columns, bin_tasks)
    out.bins = bins^
    return out^


# ===========================================================================
# THE FOREST.
# ===========================================================================


struct RfHostForest(Movable):
    """The five model arrays `_forest_out` and `forest_export` publish
    (`bindings/_mojolearn_rf.mojo:214-316`), flat, plus the counts."""

    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left_child: List[Int32]
    var leaves: List[Float32]
    var metrics: List[Float32]
    var counts: List[Int32]
    # A fit over the weighted objective only (row weights without bootstrap), else empty: one word a node, aligned
    # with `counts`; a LEAF's word is its summed row weights in the fit's fixed-point weight units (the integer total
    # its leaf value was divided by, `_rf_host_tree`), an internal node's word 0. The export folds them into each
    # node's cover (ensemble/forest_export_binding_impl.mojo `forest_export_tree_covers`).
    var leaf_units: List[Int32]
    # (lane w520-s4a) a single-output regression fit only: two words a node, aligned with `counts` (the device's
    # `TreeMetaDataNode.leaf_moments`: a leaf's fixed-point label sum and second moment), and the fit's two scales
    var leaf_moments: List[Int64]
    var label_scale: Float32
    var weight_scale: Float32
    # (lane w702) a multi-output regression fit only, else empty: each target's label scale; `leaf_moments` then holds
    # 2 x targets words a node (the device's `TreeMetaDataNode.target_scales`)
    var target_scales: List[Float32]
    # (lane w1101) a fit whose X held a NaN only, else empty: one byte a node, aligned with `counts` (the device's
    # `TreeMetaDataNode.missing_left`: 1 when the node's missing values go left; a leaf's 0)
    var missing_left: List[UInt8]
    # (lane w1385) class_weight='balanced_subsample' over several outputs only, else empty: the device trees'
    # `TreeMetaDataNode.weight_share`, one a tree
    var weight_shares: List[Float64]
    var n_trees: Int
    var num_outputs: Int
    # The fit's user notices, an `ensemble/rf_notices.mojo` bit mask (the
    # device forest's `RandomForestMetaData.notices`).
    var notices: Int
    # The fit's tree loop (the device forest's `RandomForestMetaData.fit_loop`;
    # lane alm-forest): the trees `rf_host_fit` built and the loop's time.
    var fit_loop: FitLoop

    def __init__(out self):
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left_child = List[Int32]()
        self.leaves = List[Float32]()
        self.metrics = List[Float32]()
        self.counts = List[Int32]()
        self.leaf_units = List[Int32]()
        self.leaf_moments = List[Int64]()
        self.label_scale = Float32(0)
        self.weight_scale = Float32(0)
        self.target_scales = List[Float32]()
        self.missing_left = List[UInt8]()
        self.weight_shares = List[Float64]()
        self.n_trees = 0
        self.num_outputs = 1
        self.notices = 0
        self.fit_loop = FitLoop.empty()

    def n_nodes(self) -> Int:
        return len(self.colid)


@fieldwise_init
struct HostWorkItem(ImplicitlyCopyable, Movable):
    """`NodeWorkItem` (`kernels/builder_kernels.mojo:141-157`): the node's TREE
    index, its depth and its instance range as it stood when pushed."""

    var idx: Int
    var depth: Int
    var begin: Int
    var count: Int


def n_sampled_rows_host(bootstrap: Bool, max_samples: Float32, n_rows: Int) -> Int:
    """`n_sampled_rows_for`, `randomforest.mojo:2218-2252`."""
    if not bootstrap:
        return n_rows
    var x = Float32(max_samples) * Float32(n_rows)
    var f = Float32(Int(x))
    if x - f >= 0.5:
        return Int(f) + 1
    return Int(f)


def host_weight_cdf(weights: List[Float32], n_rows: Int) raises -> List[Float64]:
    """`RowSampler.prepare_weights`, `randomforest.mojo:1931-2000`: their two
    refusals by value, then the inclusive Float64 scan whose LAST element is
    the draw span."""
    if len(weights) < n_rows:
        raise Error(
            "sample_weight holds " + String(len(weights)) + " values but n_rows is "
            + String(n_rows)
        )
    var total = Float64(0.0)
    for i in range(n_rows):
        var w = weights[i]
        if not (w == w):
            raise Error(
                "sample_weight values must be finite and non-negative; index "
                + String(i) + " is NaN"
            )
        if w < Float32(0.0):
            raise Error(
                "sample_weight values must be finite and non-negative; index "
                + String(i) + " is " + String(w)
            )
        total += Float64(w)
    if total <= 0.0:
        raise Error(
            "sample_weight values must contain at least one positive value"
        )
    var cdf = List[Float64](capacity=n_rows)
    var run = Float64(0.0)
    for i in range(n_rows):
        run += Float64(weights[i])
        cdf.append(run)
    return cdf^


# (Sweep 2026-11-15: the always-True RF_ORACLE_WBOOT_INT constant was folded into its two readers.)
# fam2-forests `IDN_RF_WEIGHTED_BOOTSTRAP_DEVICE`: the weighted bootstrap
# in exact integers, the host column of
# `ensemble/weighted_bootstrap_device.mojo` (quantum, UInt64 CDF, PCG bounded
# draw, upper_bound). cpu3-trees (2026-10-04): the device form is the only
# weighted route in IDENTICAL and FAST alike (its host Float64 arm and the
# `_OFF` define are gone), so the host column draws the integer stream in
# every mode too; the Float64 `weight_cdf` arm below is no longer reached
# for a weighted bootstrap.


def host_weight_qcdf(weights: List[Float32], n_rows: Int) -> List[UInt64]:
    """`build_weight_cdf_device`: the largest weight's bit pattern (sign
    cleared), then the inclusive UInt64 sum of the quanta. Integer adds,
    so the device's tiled scan and this row-order chain are the same
    numbers."""
    var max_bits = UInt32(0)
    for i in range(n_rows):
        var b = bitcast[DType.uint32](weights[i]) & UInt32(0x7FFFFFFF)
        if b > max_bits:
            max_bits = b
    var cdf = List[UInt64](capacity=n_rows)
    var run = UInt64(0)
    for i in range(n_rows):
        run += weight_quantum(bitcast[DType.uint32](weights[i]), max_bits)
        cdf.append(run)
    return cdf^


def host_sampled_rows(
    seed: UInt64,
    tree_id: Int,
    bootstrap: Bool,
    n_rows: Int,
    n_sampled: Int,
    weight_cdf: List[Float64] = List[Float64](),
    weight_qcdf: List[UInt64] = List[UInt64](),
) raises -> List[Int32]:
    """`RowSampler._sample_rows`, `randomforest.mojo:2093-2206`: the two
    unweighted arms and the weighted bootstrap (`weight_cdf` non-empty;
    the integer `weight_qcdf` decides when it is non-empty)."""
    var rows = List[Int32](capacity=n_sampled)
    if bootstrap and len(weight_qcdf) > 0:
        # the device kernel's body (`wb_draw_row`): seed = the tree's hashed 32-bit seed,
        # subsequence = the sample index, Lemire's bounded draw over [0, total), then upper_bound.
        var qseed = UInt64(Int(host_seed_tree(seed, tree_id)) & 0xFFFFFFFF)
        var qcdf = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(weight_qcdf.unsafe_ptr()))
        for i in range(n_sampled):
            var qsub = UInt64(i)
            rows.append(wb_draw_row(qcdf, n_rows, qseed, qsub))
        _ = len(weight_qcdf)  # `qcdf` reads it through the loop
        return rows^
    if bootstrap and len(weight_cdf) > 0:
        # `:2098-2135`: `uniform_double_host` over `[0, weight_sum)` at stride
        # 110592 (`core/philox.mojo:357-379`, one generator per subsequence),
        # then `std::upper_bound` over the CDF.
        var weight_sum = weight_cdf[n_rows - 1]
        var draw_seed = UInt64(Int(host_seed_tree(seed, tree_id)))
        for i in range(n_sampled):
            var sub = UInt64(i % RF_RNG_STRIDE)
            var gen = PhiloxState.init(draw_seed, sub, UInt64(0))
            for _ in range(i // RF_RNG_STRIDE):
                _ = custom_next_uniform_double(gen, Float64(0.0), weight_sum)
            var d = custom_next_uniform_double(gen, Float64(0.0), weight_sum)
            var lo = 0
            var hi = n_rows
            while lo < hi:
                var mid = (lo + hi) // 2
                if weight_cdf[mid] <= d:
                    lo = mid + 1
                else:
                    hi = mid
            rows.append(Int32(lo))
        return rows^
    if not bootstrap:
        # DEVIATION 2484's sequence, the device's tiled row-id kernel: the index rule i mod n_rows.
        for i in range(n_sampled):
            rows.append(Int32(i - (i // n_rows) * n_rows))
        return rows^
    if n_rows <= 0:
        raise Error("random integers: 'end' must be greater than 'start'; got start=0 end=" + String(n_rows))
    var rng_seed = UInt64(Int(host_seed_tree(seed, tree_id)))
    var diff = Int32(n_rows).cast[DType.uint32]() - Int32(0).cast[DType.uint32]()
    for i in range(n_sampled):
        # `uniform_int_kernel` (`core/philox.mojo:203-232`): the stride is
        # 110592, so every index at or below it owns a fresh generator on
        # subsequence `i`; an index past the stride continues its thread's.
        var sub = UInt64(i % RF_RNG_STRIDE)
        var gen = PhiloxState.init(rng_seed, sub, UInt64(0))
        var draws = i // RF_RNG_STRIDE
        for _ in range(draws):
            _ = custom_next_uniform_int_u32(gen, Int32(0), diff)
        rows.append(custom_next_uniform_int_u32(gen, Int32(0), diff))
    return rows^


def host_multi_output_gain(
    subs: List[List[UInt32]],
    wsubs: List[List[Int32]],
    i: Int,
    n_bins: Int,
    stride: Int,
    criterion: Int,
    weighted: Bool,
    wscale: Float32,
    min_weight_leaf: Float32,
) -> Float32:
    """THE MULTI-OUTPUT GAIN (lane trees-multioutput), the host spelling of
    `MultiOutputClassificationObjective.GainPerSplit`
    (ensemble/decisiontree/batched_levelalgo/multi_output_objective.mojo):
    each output's gain is this file's single-output gain over that output's
    `stride` class planes (`subs[o]` the counts, `wsubs[o]` the fixed-point
    weights, cumulative), with the weighted bin's `min_weight_leaf` test of
    `GainPerSplit` per output; the outputs' gains are folded in output order
    through `ftz`, then divided by the output count through `ftz`. A
    candidate any output rejects returns the sentinel."""
    var total = Float32(0)
    var n_out = len(subs)
    for o in range(n_out):  # small-loop(the outputs: the fixed fold order 0 .. n_outputs - 1)
        var g: Float32
        if weighted:
            if min_weight_leaf > Float32(0):
                var mw_total = _wcls_weight_at(wsubs[o], n_bins - 1, n_bins, stride, wscale)
                var mw_left = _wcls_weight_at(wsubs[o], i, n_bins, stride, wscale)
                var mw_right = mw_total - mw_left
                if mw_left < min_weight_leaf or mw_right < min_weight_leaf:
                    return RF_SPLIT_MIN
            if criterion == RF_ENTROPY:
                g = host_weighted_entropy_gain(wsubs[o], i, n_bins, stride, wscale)
            else:
                g = host_weighted_gini_gain(wsubs[o], i, n_bins, stride, wscale)
        elif criterion == RF_ENTROPY:
            g = host_entropy_gain(subs[o], i, n_bins, stride)
        else:
            g = host_gini_gain(subs[o], i, n_bins, stride)
        if g == RF_SPLIT_MIN:
            return RF_SPLIT_MIN
        total = ftz(total + g)
    return ftz(total / Float32(n_out))


def _host_multi_threads(
    mut threads: List[HostSplit],
    counts: List[UInt32],
    wraw: List[Int32],
    nb: Int,
    global_sample_count: Int64,
    mo_outputs: Int,
    mo_stride: Int,
    criterion: Int,
    weighted: Bool,
    wscale: Float32,
    min_weight_leaf: Float32,
    p: RfHostParams,
    q: RfHostQuantiles,
    col_q: Int,
    col: Int,
):
    """THE MULTI-OUTPUT `GainStrided` of one (node, column), thread by thread
    (lane trees-multioutput; the device's
    `MultiOutputClassificationObjective.GainStrided`): the node's count is
    the plane total over `mo_outputs`; each output's cumulative planes are
    copied once into its own list (the single-output gains read a plane
    list from its first plane); no candidate when every output is pure and
    `min_impurity_decrease >= 0`; thread `t` strides the bins from `t` by
    the block width, `n_left` is output 0's (`count_left` over its
    planes), and the gain is `host_multi_output_gain`."""
    var count = global_sample_count // Int64(mo_outputs)
    var subs = List[List[UInt32]](capacity=mo_outputs)
    var wsubs = List[List[Int32]](capacity=mo_outputs)
    var all_pure = count > Int64(0)
    for o in range(mo_outputs):  # small-loop(the outputs, once per node and column)
        var sub = List[UInt32](length=mo_stride * nb, fill=UInt32(0))
        var largest = Int64(0)
        for c in range(mo_stride):  # small-loop(one output's classes)
            for b in range(nb):  # small-loop(one class plane's bins)
                sub[c * nb + b] = counts[(o * mo_stride + c) * nb + b]
            var total = Int64(Int(sub[c * nb + nb - 1]))
            if total > largest:
                largest = total
        if largest != count:
            all_pure = False
        subs.append(sub^)
        var wsub = List[Int32](length=mo_stride * nb if weighted else 0, fill=Int32(0))
        if weighted:
            for w in range(mo_stride * nb):  # small-loop(one output's weight planes)
                wsub[w] = wraw[o * mo_stride * nb + w]
        wsubs.append(wsub^)
    var none = all_pure and p.min_impurity_decrease >= Float32(0)
    var msl = Int64(p.min_samples_leaf)
    for t in range(RF_TPB):
        var sp = HostSplit.empty()
        var i = t
        while i < nb and not none:
            # `count_left` over output 0's planes
            var acc = UInt64(Int(counts[i]))
            for jj in range(1, mo_stride):
                acc += UInt64(Int(counts[jj * nb + i]))
            var n_left = Int64(Int(acc))
            var n_right = count - n_left
            if n_left >= msl and n_right >= msl:
                var gain = host_multi_output_gain(
                    subs, wsubs, i, nb, mo_stride, criterion, weighted, wscale, min_weight_leaf
                )
                if gain > p.min_impurity_decrease:
                    _ = sp.update(HostSplit(
                        Int32(0), q.values[col_q + i], Int32(col), gain,
                        n_left, Int64(0), Int32(i), Int32(i),
                    ))
            i += RF_TPB
        threads.append(sp)


def host_multi_output_reg_gain(
    csubs: List[List[UInt32]],
    lsubs: List[List[Int32]],
    wsubs: List[List[Int32]],
    i: Int,
    n_bins: Int,
    criterion: Int,
    weighted: Bool,
    wscale: Float32,
    scales: List[Float32],
) -> Float32:
    """THE MULTI-OUTPUT REGRESSION GAIN (lane trees-multi2), the host spelling of
    `MultiOutputRegressionObjective.GainPerSplit`
    (ensemble/decisiontree/batched_levelalgo/multi_output_objective.mojo): each
    output's gain is this file's single-output regression gain over that
    output's plane (`csubs[o]` counts, `lsubs[o]` fixed-point label sums,
    `wsubs[o]` fixed-point weights, cumulative) with that output's label scale,
    folded in output order through `ftz`, then divided by the output count
    through `ftz`. A candidate any output rejects returns the sentinel. The
    weighted bin's min_weight_leaf test is the caller's (the same rows in
    every plane)."""
    var total = Float32(0)
    var n_out = len(csubs)
    for o in range(n_out):  # small-loop(the outputs: the fixed fold order 0 .. n_outputs - 1)
        var g: Float32
        if weighted:
            g = host_weighted_reg_gain(criterion, wsubs[o], lsubs[o], i, n_bins, scales[o], wscale)
        elif criterion == RF_POISSON:
            g = host_poisson_gain(csubs[o], lsubs[o], i, n_bins, scales[o])
        elif criterion == RF_GAMMA:
            g = host_gamma_gain(csubs[o], lsubs[o], i, n_bins, scales[o])
        elif criterion == RF_INVERSE_GAUSSIAN:
            g = host_inverse_gaussian_gain(csubs[o], lsubs[o], i, n_bins, scales[o])
        else:
            g = host_mse_gain(csubs[o], lsubs[o], i, n_bins, scales[o])
        if g == RF_SPLIT_MIN:
            return RF_SPLIT_MIN
        total = ftz(total + g)
    return ftz(total / Float32(n_out))


def _host_multi_reg_threads(
    mut threads: List[HostSplit],
    counts: List[UInt32],
    label_sums: List[Int32],
    wraw: List[Int32],
    nb: Int,
    global_sample_count: Int64,
    mo_outputs: Int,
    criterion: Int,
    weighted: Bool,
    wscale: Float32,
    scales: List[Float32],
    min_weight_leaf: Float32,
    p: RfHostParams,
    q: RfHostQuantiles,
    col_q: Int,
    col: Int,
):
    """THE MULTI-OUTPUT REGRESSION `GainStrided` of one (node, column), thread
    by thread (lane trees-multi2; the device's
    `MultiOutputRegressionObjective.GainStrided`): the node's count is the
    plane total over `mo_outputs`, `n_left` plane 0's; each output's cumulative
    plane copied once into its own lists; the weighted bin's min_weight_leaf on
    plane 0's weights (every plane holds the same rows); the gain is
    `host_multi_output_reg_gain`."""
    var count = global_sample_count // Int64(mo_outputs)
    var csubs = List[List[UInt32]](capacity=mo_outputs)
    var lsubs = List[List[Int32]](capacity=mo_outputs)
    var wsubs = List[List[Int32]](capacity=mo_outputs)
    for o in range(mo_outputs):  # small-loop(the outputs, once per node and column)
        var c = List[UInt32](length=nb, fill=UInt32(0))
        var l = List[Int32](length=nb, fill=Int32(0))
        var w = List[Int32](length=nb if weighted else 0, fill=Int32(0))
        for b in range(nb):  # small-loop(one plane's bins)
            c[b] = counts[o * nb + b]
            l[b] = label_sums[o * nb + b]
            if weighted:
                w[b] = wraw[o * nb + b]
        csubs.append(c^)
        lsubs.append(l^)
        wsubs.append(w^)
    var msl = Int64(p.min_samples_leaf)
    for t in range(RF_TPB):
        var sp = HostSplit.empty()
        var i = t
        while i < nb:
            var n_left = Int64(Int(counts[i]))
            var n_right = count - n_left
            var mw_ok = True
            if weighted and min_weight_leaf > Float32(0):
                var mw_total = _dequantize(wraw[nb - 1], wscale)
                var mw_left = _dequantize(wraw[i], wscale)
                var mw_right = mw_total - mw_left
                mw_ok = not (mw_left < min_weight_leaf or mw_right < min_weight_leaf)
            if n_left >= msl and n_right >= msl and mw_ok:
                var gain = host_multi_output_reg_gain(csubs, lsubs, wsubs, i, nb, criterion, weighted, wscale, scales)
                if gain > p.min_impurity_decrease:
                    _ = sp.update(HostSplit(
                        Int32(0), q.values[col_q + i], Int32(col), gain,
                        n_left, Int64(0), Int32(i), Int32(i),
                    ))
            i += RF_TPB
        threads.append(sp)


def _host_mono_values(
    classification: Bool,
    weighted: Bool,
    counts: List[UInt32],
    label_sums: List[Int32],
    wraw: List[Int32],
    i: Int,
    nb: Int,
    n_classes: Int,
    label_scale: Float32,
    wscale: Float32,
) -> SIMD[DType.float32, 2]:
    """(lane w652) The device objectives' `MonoChildValues` (ensemble/decisiontree/batched_levelalgo/objectives.mojo)
    restated over this column's cumulative planes: the [left, right] children's values of the split at bin `i`, the
    gains' own operands in the device's statements (a classifier's class-0 weight over the child's `WeightAt`; a
    regressor's label sum over its weight, the right child's the parent's minus the left's), each divided by
    ensemble/monotonic_cst.mojo `mono_value`. Read only by the constrained search (`_node_best_split[MONO]`)."""
    if classification:
        if weighted:
            var total_w = _wcls_weight_at(wraw, nb - 1, nb, n_classes, wscale)
            var left_w = _wcls_weight_at(wraw, i, nb, n_classes, wscale)
            var right_w = total_w - left_w
            var left_c0 = _wcls_weight(wraw, i, wscale)
            var right_c0 = _wcls_weight(wraw, nb - 1, wscale) - left_c0
            return SIMD[DType.float32, 2](mono_value(left_c0, left_w), mono_value(right_c0, right_w))
        var total_n = _cls_weight_at(counts, nb - 1, nb, n_classes)
        var left_n = _cls_weight_at(counts, i, nb, n_classes)
        var right_n = total_n - left_n
        var left_k = Int64(Int(counts[i]))
        var right_k = Int64(Int(counts[nb - 1])) - left_k
        return SIMD[DType.float32, 2](
            mono_value(left_k.cast[DType.float32](), left_n.cast[DType.float32]()),
            mono_value(right_k.cast[DType.float32](), right_n.cast[DType.float32]()),
        )
    var label_sum = ftz(_dequantize(label_sums[nb - 1], label_scale))
    var left_sum = ftz(_dequantize(label_sums[i], label_scale))
    var right_sum = ftz(label_sum - left_sum)
    if weighted:
        var parent_w = _dequantize(wraw[nb - 1], wscale)
        var left_w = _dequantize(wraw[i], wscale)
        var right_w = parent_w - left_w
        return SIMD[DType.float32, 2](mono_value(left_sum, left_w), mono_value(right_sum, right_w))
    var parent_n = Int64(Int(counts[nb - 1]))
    var left_n = Int64(Int(counts[i]))
    var right_n = parent_n - left_n
    return SIMD[DType.float32, 2](
        mono_value(left_sum, left_n.cast[DType.float32]()), mono_value(right_sum, right_n.cast[DType.float32]())
    )


struct _HostMissingCells(Movable):
    """(lane w1101) One (node, column)'s missing rows' statistics, a word a plane: what `add_left` put on the cells of
    the second pass, kept to read a first-pass winner's children (`take_back`)."""
    var first: Int
    var counts: List[UInt32]
    var weights: List[Int32]
    var labels: List[Int32]

    def __init__(out self):
        self.first = 0
        self.counts = List[UInt32]()
        self.weights = List[Int32]()
        self.labels = List[Int32]()

    def add_left(mut self, mut counts: List[UInt32], mut wraw: List[Int32], mut label_sums: List[Int32], planes: Int,
                 label_planes: Int, nb: Int, weighted: Bool):
        """The device's step between its two passes (kernels/missing_kernels.mojo): the missing cell of every plane, the
        last less the one before it, added to every cell before the last from the first bin that holds a row
        (`_first_known_bin`): integer adds. Once per column in which the node holds missing rows."""
        self.first = nb - 1
        for b in range(nb - 1):  # small-loop(the column's bins)
            var held = False
            for pl in range(planes):  # small-loop(the planes)
                held = held or counts[pl * nb + b] != UInt32(0)
            if held:
                self.first = b
                break
        for pl in range(planes):  # small-loop(the planes)
            var gone = counts[pl * nb + nb - 1] - counts[pl * nb + nb - 2]
            self.counts.append(gone)
            for z in range(self.first, nb - 1):
                counts[pl * nb + z] = counts[pl * nb + z] + gone
            if weighted:
                var gone_w = wraw[pl * nb + nb - 1] - wraw[pl * nb + nb - 2]
                self.weights.append(gone_w)
                for z in range(self.first, nb - 1):
                    wraw[pl * nb + z] = wraw[pl * nb + z] + gone_w
        for pl in range(label_planes):  # small-loop(the regression planes)
            var gone_l = label_sums[pl * nb + nb - 1] - label_sums[pl * nb + nb - 2]
            self.labels.append(gone_l)
            for z in range(self.first, nb - 1):
                label_sums[pl * nb + z] = label_sums[pl * nb + z] + gone_l

    def take_back(self, mut counts: List[UInt32], mut wraw: List[Int32], mut label_sums: List[Int32], nb: Int, i: Int):
        """Bin `i`'s cells as the first pass read them."""
        for pl in range(len(self.counts)):  # small-loop(the planes)
            counts[pl * nb + i] = counts[pl * nb + i] - self.counts[pl]
        for pl in range(len(self.weights)):  # small-loop(the planes of a weighted fit)
            wraw[pl * nb + i] = wraw[pl * nb + i] - self.weights[pl]
        for pl in range(len(self.labels)):  # small-loop(the regression planes)
            label_sums[pl * nb + i] = label_sums[pl * nb + i] - self.labels[pl]


def _host_fold_side(mut threads: List[HostSplit], t: Int, found: HostSplit):
    """(lane w1101) Thread `t`'s better of its two sides, by the record's own order (a tie: the first pass's, whose
    column word is the higher), as the device kernel folds its second search into its first."""
    if found.is_valid():
        var kept = threads[t]
        _ = kept.update(found)
        threads[t] = kept


def _node_best_split[MULTI: Bool = False, MREG: Bool = False, MONO: Bool = False, MISSING: Bool = False](
    item: HostWorkItem,
    row_ids: List[Int32],
    q: RfHostQuantiles,
    labels_i: List[Int32],
    labels_f: List[Float32],
    classification: Bool,
    n_classes: Int,
    n_rows: Int,
    n_cols: Int,
    max_n_bins: Int,
    p: RfHostParams,
    criterion: Int,
    label_scale: Float32,
    tree_id: Int,
    k: Int,
    sample_offset: Int,
    weights: List[Float32] = List[Float32](),
    wscale: Float32 = Float32(0),
    min_weight_leaf: Float32 = Float32(0),
    mo_outputs: Int = 0,
    mo_stride: Int = 0,
    mo_codes: Int = 0,
    mo_scales: List[Float32] = List[Float32](),
    mono_cst: Int = 0,
    mono_lower: Float32 = Float32(0),
    mono_upper: Float32 = Float32(0),
    mono_out: Int = 0,
) raises -> HostSplit:
    """MONO (lane w652, selected once per fit by `rf_host_fit`): the device's `find_best_splits_mono_kernel` and
    its fold restated: on a column whose constraint (the Int32 word at `mono_cst`, the fit's n_cols words; scalar
    defaults, so an unconstrained call materializes no list) is +1 / -1 every admitted candidate is then tested
    against the constraint and the node's bounds [`mono_lower`, `mono_upper`] (`mono_split_ok`); each column's
    winner's children values (`_host_mono_values` at its bin) ride the slot's `update`, and the node's are written to
    the two Float32 words at `mono_out` (zeros when no split). MONO False: every statement it ran.

    MISSING (lane w1101, selected once per fit by `rf_host_fit`, with any of the three others): the device's
    `_find_best_splits_missing_body` restated (kernels/missing_kernels.mojo, its module note's item 3). Every column's
    last bin is the missing rows'. After the cumulative scans the node holds missing rows in the column when the cell
    before the last is not the node's count. Each thread scores its bins with the missing rows on the right (the cells
    as scanned) and, when the node holds any, again with them on the left (`_HostMissingCells.add_left`); the thread's
    second result is folded into its first (`_host_fold_side`). A winner that parts the missing rows from all others
    stores MISSING_ALL_LEFT (`missing_alone_right`). The returned slot's `colid` is then the COLUMN WORD of
    ensemble/missing_side.mojo (4 x column + side), which `_rf_host_tree` reads through `missing_column` and
    `missing_goes_left`. MISSING False: every statement it ran (`col_word` is the column and the thread loop runs its
    RF_TPB trips).

    MREG (lane trees-multi2, selected once per fit by `rf_host_fit`): a
    multi-output REGRESSOR, `labels_i` each row's original index, `mo_codes`
    the address of the float32 targets (original rows x `mo_outputs`,
    row-major), `mo_scales` each output's label scale: one regression plane
    per output (each row's target of output o into plane o with output o's
    scale, the weighted bin's label * weight likewise), the gain
    `host_multi_output_reg_gain` on the node's count with plane 0's left
    count (the device's `MultiOutputRegressionObjective`).

    One node of one sampling round: `phase_setup_kernel`'s column sample,
    then per sampled column `build_histograms_kernel`, `pdf_to_cdf`,
    `Gain` per thread, the pinned reduction and `_publish_to_global`, then
    DEVIATION 2502's purity store. Returns the node's slot.

    MULTI (lane trees-multioutput, selected once per fit by `rf_host_fit`):
    a multi-output classifier, `labels_i` each row's ORIGINAL index and
    `mo_codes` the address of the per-output codes (original rows x
    `mo_outputs` int32, row-major; audit trees-multioutput: no packed
    code), `n_classes` the `mo_outputs * mo_stride` planes; the histogram
    adds each row to one plane per output (that output's code), the gain is
    `host_multi_output_gain` on the node's count (the planes sum to
    `mo_outputs` times it) with output 0's left count, no candidate when
    every output is pure, and DEVIATION 2502's mark stays 0 (the device's
    `MultiOutputClassificationObjective.GainStrided`)."""
    var slot = HostSplit.empty()
    var pure_flag = Int32(0)
    var slot_vals = SIMD[DType.float32, 2](0.0, 0.0)  # (lane w652) MONO: the slot's children values
    var node_seed = host_seed_tree_node(p.seed, tree_id, item.idx)
    var bijection = HostFeistel(n_cols, node_seed)
    for c in range(k):
        # `sampled_column_at` (`builder_kernels.mojo:315-335`).
        var col = bijection.at(sample_offset + c)
        var col_cst = Int32(0)  # (lane w652) MONO: this column's constraint (0: free; read once a column)
        comptime if MONO:
            col_cst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mono_cst)[unsafe_offset=col]
        var nb = Int(q.n_bins[col])
        var col_q = col * max_n_bins
        var planes = n_classes if classification else 1
        comptime if MREG:
            planes = mo_outputs  # one regression plane per output (lane trees-multi2)
        var counts = List[UInt32](length=nb * planes, fill=UInt32(0))
        var label_sums = List[Int32](length=nb * planes if MREG else nb, fill=Int32(0))
        # The weighted bin's fixed-point weight plane (empty when unweighted).
        var weighted = wscale > Float32(0)
        var wraw = List[Int32](length=nb * planes if weighted else 0, fill=Int32(0))
        # `_histogram_inner_loop_binned` (`builder_kernels_impl.mojo:2099-2146`)
        # with `IncrementHistogram` (`bins.mojo:341-358`, `:521-544`).
        for j in range(item.begin, item.begin + item.count):
            var row = Int(row_ids[j])
            var b = Int(q.bins[col * n_rows + row])
            comptime if MULTI:
                # the multi-output objective's `IncrementHistogram`: output o's code (by the row's original
                # index) in output o's planes, output 0 first
                var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mo_codes)
                var base = Int(labels_i[row]) * mo_outputs
                for o in range(mo_outputs):  # small-loop(the outputs of one row)
                    var moff = (o * mo_stride + Int(codes[unsafe_offset=base + o])) * nb + b
                    counts[moff] = counts[moff] + UInt32(1)
                    if weighted:
                        wraw[moff] = wraw[moff] + Int32(weights[row] * wscale)
                continue
            comptime if MREG:
                # the multi-output regression objective's `IncrementHistogram`: output o's target (by the row's
                # original index) into plane o with output o's scale, output 0 first (the bins' quantizer)
                var targets = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=mo_codes)
                var tbase = Int(labels_i[row]) * mo_outputs
                for o in range(mo_outputs):  # small-loop(the outputs of one row)
                    var roff = o * nb + b
                    if weighted:
                        label_sums[roff] = label_sums[roff] + Int32((targets[unsafe_offset=tbase + o] * weights[row]) * mo_scales[o])
                        counts[roff] = counts[roff] + UInt32(1)
                        wraw[roff] = wraw[roff] + Int32(weights[row] * wscale)
                    else:
                        label_sums[roff] = label_sums[roff] + Int32(targets[unsafe_offset=tbase + o] * mo_scales[o])
                        counts[roff] = counts[roff] + UInt32(1)
                continue
            if classification:
                var off = Int(labels_i[row]) * nb + b
                counts[off] = counts[off] + UInt32(1)
                if weighted:
                    # `_quantize` (`bins.mojo:251-260`): a Float32 product, truncated.
                    wraw[off] = wraw[off] + Int32(weights[row] * wscale)
            elif weighted:
                # `WeightedRegressionBin.IncrementHistogram`: the Float32
                # product label * weight quantized, the count, the weight
                label_sums[b] = label_sums[b] + Int32((labels_f[row] * weights[row]) * label_scale)
                counts[b] = counts[b] + UInt32(1)
                wraw[b] = wraw[b] + Int32(weights[row] * wscale)
            else:
                label_sums[b] = label_sums[b] + Int32(labels_f[row] * label_scale)
                counts[b] = counts[b] + UInt32(1)
        # `pdf_to_cdf` per class plane (`ensemble/block_scan.mojo:288-350`).
        var global_sample_count = Int64(0)
        var max_class_count = Int64(0)
        for pl in range(planes):
            for b in range(1, nb):
                counts[pl * nb + b] = counts[pl * nb + b] + counts[pl * nb + b - 1]
            if weighted:
                for b in range(1, nb):
                    wraw[pl * nb + b] = wraw[pl * nb + b] + wraw[pl * nb + b - 1]
            var class_count = Int64(Int(counts[pl * nb + nb - 1]))
            if class_count > max_class_count:
                max_class_count = class_count
            global_sample_count += class_count
        comptime if MREG:
            for pl in range(planes):  # small-loop(the outputs' planes)
                for b in range(1, nb):
                    label_sums[pl * nb + b] = label_sums[pl * nb + b] + label_sums[pl * nb + b - 1]
        else:
            if not classification:
                for b in range(1, nb):
                    label_sums[b] = label_sums[b] + label_sums[b - 1]
        # `Gain` (`objectives.mojo:777-812`, `:1316-1352`): thread `t` strides
        # the bins from `t` by the block width.
        var threads = List[HostSplit](capacity=RF_TPB)
        var col_word = Int32(col)  # the candidate's column word (MISSING: ensemble/missing_side.mojo's)
        var seen = False  # (lane w1101) MISSING: whether this node holds missing rows in this column
        comptime if MISSING:
            # the cell before the last against the node's count
            var known_rows = Int64(0)
            for pl in range(planes):  # small-loop(the class planes)
                known_rows += Int64(Int(counts[pl * nb + nb - 2]))
            seen = known_rows != global_sample_count
            col_word = missing_word(Int32(col), Int32(MISSING_SIDE_RIGHT) if seen else Int32(MISSING_SIDE_NONE))
        comptime if MULTI:
            # the multi-output objective's `GainStrided` per thread (lane trees-multioutput); the loop below then
            # runs no trips
            _host_multi_threads(
                threads, counts, wraw, nb, global_sample_count, mo_outputs, mo_stride, criterion, weighted,
                wscale, min_weight_leaf, p, q, col_q, Int(col_word),
            )
        comptime if MREG:
            # the multi-output regression objective's `GainStrided` per thread (lane trees-multi2)
            _host_multi_reg_threads(
                threads, counts, label_sums, wraw, nb, global_sample_count, mo_outputs, criterion, weighted,
                wscale, mo_scales, min_weight_leaf, p, q, col_q, Int(col_word),
            )
        # MISSING: each thread's second pass too, the missing rows on the left (left at its first trip where the node
        # holds no missing row in this column); every other fit's loop has the trips it had
        comptime TRIPS = 0 if (MULTI or MREG) else (2 * RF_TPB if MISSING else RF_TPB)
        var gone = _HostMissingCells()  # MISSING alone reads or writes it: empty, and dropped, in every other form
        comptime if MISSING:
            comptime if MULTI or MREG:
                if seen:
                    # the second pass, the missing rows on the left, over the same per-thread searches
                    gone.add_left(counts, wraw, label_sums, planes, 0 if classification else planes, nb, weighted)
                    col_word = missing_word(Int32(col), Int32(MISSING_SIDE_LEFT))
                    var left_threads = List[HostSplit](capacity=RF_TPB)
                    comptime if MULTI:
                        _host_multi_threads(
                            left_threads, counts, wraw, nb, global_sample_count, mo_outputs, mo_stride, criterion,
                            weighted, wscale, min_weight_leaf, p, q, col_q, Int(col_word),
                        )
                    else:
                        _host_multi_reg_threads(
                            left_threads, counts, label_sums, wraw, nb, global_sample_count, mo_outputs, criterion,
                            weighted, wscale, mo_scales, min_weight_leaf, p, q, col_q, Int(col_word),
                        )
                    for t in range(RF_TPB):
                        _host_fold_side(threads, t, left_threads[t])
        for t in range(TRIPS):
            var sp = HostSplit.empty()
            var i = t
            comptime if MISSING:
                if t == RF_TPB:
                    if not seen:
                        break
                    # THE SECOND PASS BEGINS (once a column)
                    gone.add_left(counts, wraw, label_sums, planes, 0 if classification else planes, nb, weighted)
                    col_word = missing_word(Int32(col), Int32(MISSING_SIDE_LEFT))
                if t >= RF_TPB:
                    i = t - RF_TPB
            while i < nb:
                var n_left: Int64
                if classification:
                    # `count_left` (`split.mojo:205-240`).
                    var acc = UInt64(Int(counts[i]))
                    for jj in range(1, n_classes):
                        acc += UInt64(Int(counts[jj * nb + i]))
                    n_left = Int64(Int(acc))
                else:
                    n_left = Int64(Int(counts[i]))
                var n_right = global_sample_count - n_left
                var msl = Int64(p.min_samples_leaf)
                # scikit-learn's min_weight_leaf on the weighted bin, the
                # device's `GainPerSplit` test (`objectives.mojo`, lane
                # sk-kernels): the same `WeightAt` sums, compared in Float32.
                var mw_ok = True
                if classification and weighted and min_weight_leaf > Float32(0):
                    var mw_total = _wcls_weight_at(wraw, nb - 1, nb, n_classes, wscale)
                    var mw_left = _wcls_weight_at(wraw, i, nb, n_classes, wscale)
                    var mw_right = mw_total - mw_left
                    mw_ok = not (mw_left < min_weight_leaf or mw_right < min_weight_leaf)
                elif weighted and min_weight_leaf > Float32(0):
                    var mw_total = _dequantize(wraw[nb - 1], wscale)
                    var mw_left = _dequantize(wraw[i], wscale)
                    var mw_right = mw_total - mw_left
                    mw_ok = not (mw_left < min_weight_leaf or mw_right < min_weight_leaf)
                if n_left >= msl and n_right >= msl and mw_ok:
                    var gain: Float32
                    if classification and weighted:
                        if criterion == RF_ENTROPY:
                            gain = host_weighted_entropy_gain(wraw, i, nb, n_classes, wscale)
                        else:
                            gain = host_weighted_gini_gain(wraw, i, nb, n_classes, wscale)
                    elif classification and criterion == RF_LOGRANK:
                        # lane nf-portfolio-rsf: survx/rsf_body.mojo F1, F2 (the device objective's statistic)
                        gain = rsf_host_logrank_gain(counts, i, nb, n_classes)
                    elif classification:
                        if criterion == RF_ENTROPY:
                            gain = host_entropy_gain(counts, i, nb, n_classes)
                        else:
                            gain = host_gini_gain(counts, i, nb, n_classes)
                    elif weighted:
                        gain = host_weighted_reg_gain(criterion, wraw, label_sums, i, nb, label_scale, wscale)
                    elif criterion == RF_POISSON:
                        gain = host_poisson_gain(counts, label_sums, i, nb, label_scale)
                    elif criterion == RF_GAMMA:
                        gain = host_gamma_gain(counts, label_sums, i, nb, label_scale)
                    elif criterion == RF_INVERSE_GAUSSIAN:
                        gain = host_inverse_gaussian_gain(counts, label_sums, i, nb, label_scale)
                    else:
                        gain = host_mse_gain(counts, label_sums, i, nb, label_scale)
                    if gain > p.min_impurity_decrease:
                        comptime if MONO:
                            # (lane w652) `GainStridedMono`: a constrained column's candidate also passes the
                            # constraint and the node's bounds; a free column's is `Gain`'s (no test)
                            var admit = True
                            if col_cst != Int32(0):
                                var values = _host_mono_values(
                                    classification, weighted, counts, label_sums, wraw, i, nb, n_classes,
                                    label_scale, wscale,
                                )
                                admit = mono_split_ok(col_cst, mono_lower, mono_upper, values[0], values[1])
                            if admit:
                                _ = sp.update(HostSplit(
                                    Int32(0), q.values[col_q + i], col_word, gain,
                                    n_left, Int64(0), Int32(i), Int32(i),
                                ))
                        else:
                            # `update_bin` (`split.mojo:498-519`).
                            _ = sp.update(HostSplit(
                                Int32(0), q.values[col_q + i], col_word, gain,
                                n_left, Int64(0), Int32(i), Int32(i),
                            ))
                i += RF_TPB
            comptime if MISSING:
                if t >= RF_TPB:
                    _host_fold_side(threads, t - RF_TPB, sp)
                    continue
            threads.append(sp)
        var node_pure = (
            classification
            and n_classes > 1
            and global_sample_count > 0
            and max_class_count == global_sample_count
            and p.min_impurity_decrease >= Float32(0)
        )
        var winner = host_pinned_reduce(threads, RF_TPB)
        winner.pure = Int32(1) if node_pure else Int32(0)
        if winner.is_valid():
            # `select_split_range_midpoint` (`split.mojo:404-429`).
            if winner.has_valid_split_range() and Int(winner.split_end) < nb:
                var mid = winner.split_start + (winner.split_end - winner.split_start + Int32(1)) // Int32(2)
                winner.quesval = q.values[col_q + Int(mid)]
                winner.split_start = mid
                winner.split_end = mid
            comptime if MISSING:
                if seen:
                    # "every number left, the missing rows right": read from the cells as the second pass left them
                    # (that candidate's cell then holds the whole node), as the device's thread 0 does
                    var at_split = Int64(0)
                    for pl in range(planes):  # small-loop(the planes)
                        at_split += Int64(Int(counts[pl * nb + Int(winner.split_start)]))
                    if missing_alone_right(winner.colid, at_split, global_sample_count):
                        winner.quesval = MISSING_ALL_LEFT
                        winner.split_start = Int32(nb - 2)
                        winner.split_end = Int32(nb - 2)
                    comptime if MONO:
                        if missing_side(winner.colid) == Int32(MISSING_SIDE_RIGHT):
                            # a first-pass winner: its children's values below read the cells that pass read
                            gone.take_back(counts, wraw, label_sums, nb, Int(winner.split_start))
            if slot.update(winner):
                slot.pure = winner.pure
                comptime if MONO:
                    # (lane w652) the device fold's carried values: this column's winner's children values
                    slot_vals = _host_mono_values(
                        classification, weighted, counts, label_sums, wraw, Int(winner.split_start), nb,
                        n_classes, label_scale, wscale,
                    )
        # The store at `block_idx.y == 0` (`builder_kernels_impl.mojo:2917-2922`);
        # every column of a node computes the same flag.
        pure_flag = Int32(1) if node_pure else Int32(0)
    slot.pure = pure_flag
    comptime if MONO:
        var out_vals = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=mono_out)
        out_vals[unsafe_offset=0] = slot_vals[0]
        out_vals[unsafe_offset=1] = slot_vals[1]
    return slot


def _is_expandable(count: Int, depth: Int, leaf_counter: Int, p: RfHostParams) -> Bool:
    """`NodeQueue._is_expandable`, `builder.mojo:262-284`."""
    if depth >= p.max_depth:
        return False
    if count < p.min_samples_split:
        return False
    if p.max_leaves != -1 and leaf_counter >= p.max_leaves:
        return False
    return True


def _bestfirst_budget_left(leaf_counter: Int, p: RfHostParams) -> Bool:
    """`NodeQueue.bestfirst_budget_left` (builder.mojo): fewer leaves than `max_leaf_nodes` and, when set, than
    cuML's `max_leaves`."""
    if leaf_counter >= p.max_leaf_nodes:
        return False
    if p.max_leaves != -1 and leaf_counter >= p.max_leaves:
        return False
    return True


def _host_node_units(
    row_ids: List[Int32], begin: Int, count: Int, weights: List[Float32], wscale: Float32
) -> Int64:
    """A node's weight in the weighted bins' integer units: each row's `Int32(w * wscale)` (`_quantize`, the
    histogram's own quantization in `_node_best_split`) summed exactly. Best-first's frontier size on a weighted
    fit (ensemble/best_first.mojo, THE SIZE); read once per admitted node."""
    var units = Int64(0)
    for j in range(begin, begin + count):  # the host column: the node's rows, as its histogram pass reads them
        units += Int64(Int(Int32(weights[Int(row_ids[j])] * wscale)))
    return units


@fieldwise_init
struct _HostFrontierRecord(BestFirstRecord):
    """`RfFrontierRecord` (builder.mojo) on the host: the node and the split found when it was searched."""

    var item: HostWorkItem
    var split: HostSplit
    var key: Float32
    var tree_id: Int32

    @always_inline
    def bf_key(self) -> Float32:
        return self.key

    @always_inline
    def bf_tree(self) -> Int32:
        return self.tree_id

    @always_inline
    def bf_node(self) -> Int:
        return self.item.idx


def rf_host_fit[MULTI: Bool = False, MREG: Bool = False, MONO: Bool = False, GIVEN_SERVED: Bool = False](
    var x: List[Float32],
    labels_i: List[Int32],
    labels_f: List[Float32],
    n_rows: Int,
    n_cols: Int,
    n_unique_labels: Int,
    classification: Bool,
    params: RfHostParams,
    label_scale: Float32,
    tree_start: Int = 0,
    weights: List[Float32] = List[Float32](),
    min_weight_leaf: Float32 = Float32(0),
    notices_to_stderr: Bool = True,
    mo_outputs: Int = 0,
    mo_stride: Int = 0,
    mo_codes: Int = 0,
    mo_rows: Int = 0,
    mo_scales: List[Float32] = List[Float32](),
    mono: List[Int32] = List[Int32](),
    tree_balanced: Bool = False,
    given_rows: Int = 0,
    given_each: Int = 0,
    given_stride: Int = 0,
) raises -> RfHostForest:
    """`_rf_host_fit_body` of the instantiation this fit's X asks, chosen once (lane w1101; ensemble/missing_side.mojo
    states the rule). The one scan the fit always made (`has_nan_f32_threaded`: a NaN in the unaware builder bins left
    but partitions right, and at unlimited depth the fit never returned) SELECTS: an X with a NaN is fitted by the
    missing-aware body (the device's `Builder[..., MISSING=True]` restated: the table with the missing bin, the
    two-sided search, the missing-aware partition, one stored bit a node), an X without one runs every statement it
    ran. Every criterion is served, the survival forest's log-rank statistic too (it reads the cumulative cells it is
    given). The parameters are the body's. `GIVEN_SERVED` (lane w1397): only the regressor fits can be handed the
    trees' own rows; they ask once a fit, here, and a fit given them runs the body of its own."""
    var has_nan = has_nan_f32_threaded(x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), len(x))
    comptime if GIVEN_SERVED:
        if given_rows != 0:
            if has_nan or params.bootstrap or tree_start != 0:
                raise Error("mojolearn: internal error (please report it): the trees' own rows are a whole fit's without "
                    + "a bootstrap, missing values or constraints")
            return _rf_host_fit_body[MULTI, MREG, False, False, True](
                x^, labels_i, labels_f, n_rows, n_cols, n_unique_labels, classification, params, label_scale,
                tree_start, weights, min_weight_leaf, notices_to_stderr, mo_outputs, mo_stride, mo_codes, mo_rows,
                mo_scales, mono, tree_balanced, given_rows, given_each, given_stride,
            )
    if has_nan:
        return _rf_host_fit_body[MULTI, MREG, MONO, True](
            x^, labels_i, labels_f, n_rows, n_cols, n_unique_labels, classification, params, label_scale,
            tree_start, weights, min_weight_leaf, notices_to_stderr, mo_outputs, mo_stride, mo_codes, mo_rows,
            mo_scales, mono, tree_balanced,
        )
    return _rf_host_fit_body[MULTI, MREG, MONO, False](
        x^, labels_i, labels_f, n_rows, n_cols, n_unique_labels, classification, params, label_scale,
        tree_start, weights, min_weight_leaf, notices_to_stderr, mo_outputs, mo_stride, mo_codes, mo_rows,
        mo_scales, mono, tree_balanced,
    )


def _rf_host_fit_body[MULTI: Bool, MREG: Bool, MONO: Bool, MISSING: Bool, GIVEN: Bool = False](
    var x: List[Float32],
    labels_i: List[Int32],
    labels_f: List[Float32],
    n_rows: Int,
    n_cols: Int,
    n_unique_labels: Int,
    classification: Bool,
    params: RfHostParams,
    label_scale: Float32,
    tree_start: Int = 0,
    weights: List[Float32] = List[Float32](),
    min_weight_leaf: Float32 = Float32(0),
    notices_to_stderr: Bool = True,
    mo_outputs: Int = 0,
    mo_stride: Int = 0,
    mo_codes: Int = 0,
    mo_rows: Int = 0,
    mo_scales: List[Float32] = List[Float32](),
    mono: List[Int32] = List[Int32](),
    tree_balanced: Bool = False,
    given_rows: Int = 0,
    given_each: Int = 0,
    given_stride: Int = 0,
) raises -> RfHostForest:
    """`fit_forest`, `ensemble/randomforest.mojo:2299-2849`, on the host.

    GIVEN (lane w1397), selected ONCE per fit (`rf_host_fit`): the trees' own rows of a regressor without a bootstrap
    (ensemble/forest_fit_request.mojo XF_W_ROWS), `given_rows` the address of `given_stride` int32 row numbers a tree,
    each tree grown on the first `given_each`. GIVEN False: every statement it ran.

    MONO (lane w652, scikit-learn's `monotonic_cst`), selected ONCE per fit by the caller
    (ensemble/mojolearn_rf_host_run.mojo `_rf_fit_colmajor`): `mono` holds the fit's n_cols constraint words (a
    classifier's signs flipped), and every tree is `_rf_host_tree[..., MONO=True]`, the device's constrained builder
    restated (ensemble/monotonic_cst.mojo the one body). MONO False: every statement it ran.

    MREG (lane trees-multi2): a multi-output REGRESSOR, selected ONCE per fit
    by the caller: `labels_i` each row's original index (below `mo_rows`),
    `mo_codes` the address of the float32 targets (`mo_rows` x `mo_outputs`,
    row-major), `mo_scales` each output's label scale, `n_unique_labels` the
    `mo_outputs` planes, `classification` False; the device's
    `fit_forest(label_codes=...)` over `MultiOutputRegressionObjective`
    (`_node_best_split`, `_rf_host_tree`). MREG False: every statement it ran.

    MULTI (lane trees-multioutput): a multi-output classifier, selected ONCE
    per fit by the caller (ensemble/mojolearn_rf_host_run.mojo): `labels_i`
    each row's ORIGINAL index (below `mo_rows`), `mo_codes` the address of
    the per-output codes (`mo_rows` x `mo_outputs` int32, row-major, each
    below `mo_stride`: checked by the caller; audit trees-multioutput: no
    packed code), `n_unique_labels` the `mo_outputs * mo_stride` planes;
    the device's `fit_forest(label_codes=...)` over
    `MultiOutputClassificationObjective` (`_node_best_split`, `_rf_host_tree`).
    A single-output fit instantiates MULTI False: every statement it ran.

    `min_weight_leaf` is scikit-learn's least summed weight per child on
    the weighted objective (`fit_forest`'s keyword); 0 checks nothing.

    `tree_balanced` (`fit_forest`'s): class_weight='balanced_subsample' of a
    classifier with a bootstrap: each tree's draws are weighed by
    the class weights counted over them (`_rf_host_tree_balanced`); `weights`
    steer the draws alone.

    Every fit keeps each node's split metric (`RfHostForest.metrics`, one
    word a node, 0 for a leaf), as the device node keeps `BestMetric`: the
    export's split gains (feature_importances_ at its first read) and the
    importance pass read it, so every host forest answers them.

    `x` is COLUMN-major float32 (the GPU binding's stage), `labels_i` the
    int32 class codes (classification) and `labels_f` the float32 targets
    (regression); the other is empty. `n_unique_labels` is `n_classes`, or
    1 for regression. `label_scale` is the regression plane's fixed-point
    scale; the classifier ignores it."""
    var p = params
    if tree_start < 0 or tree_start + p.n_trees > 2147483647:
        raise Error("invalid global tree range")
    if n_rows <= 0:
        raise Error("Invalid n_rows " + String(n_rows))
    if n_cols <= 0:
        raise Error("Invalid n_cols " + String(n_cols))
    if len(x) != n_rows * n_cols:
        raise Error("rf host: x must hold n_rows * n_cols values")
    if classification:
        if len(labels_i) != n_rows:
            raise Error("rf host: y must hold n_rows class codes")
        comptime if MULTI:
            # the rows' original indices (the codes' own range is the caller's check)
            if mo_outputs < 2 or mo_stride < 2 or mo_outputs * mo_stride != n_unique_labels:
                raise Error("rf host: a multi-output fit needs n_outputs x stride class planes")
            if mo_codes == 0 or mo_rows < n_rows:
                raise Error("rf host: a multi-output fit needs its per-output codes")
            for r in range(n_rows):
                if Int(labels_i[r]) < 0 or Int(labels_i[r]) >= mo_rows:
                    raise Error("rf host: a multi-output row index lies outside the codes")
        else:
            for r in range(n_rows):
                if Int(labels_i[r]) < 0 or Int(labels_i[r]) >= n_unique_labels:
                    raise Error("rf host: class codes must lie in [0, n_classes)")
    else:
        comptime if MREG:
            # lane trees-multi2: the rows' original indices into the targets (rows x outputs)
            if mo_outputs < 2 or mo_outputs != n_unique_labels or len(mo_scales) != mo_outputs:
                raise Error("rf host: a multi-output regressor fit needs one plane and one scale per output")
            if mo_codes == 0 or mo_rows < n_rows or len(labels_i) != n_rows:
                raise Error("rf host: a multi-output regressor fit needs its targets and row indices")
            for r in range(n_rows):
                if Int(labels_i[r]) < 0 or Int(labels_i[r]) >= mo_rows:
                    raise Error("rf host: a multi-output row index lies outside the targets")
        else:
            if len(labels_f) != n_rows:
                raise Error("rf host: y must hold n_rows targets")
    rf_host_check_params(p, classification)
    comptime if MONO:
        comptime assert not (MULTI or MREG), "monotonic_cst is a one-output fit's (scikit-learn refuses several)"
        if len(mono) != n_cols:
            raise Error("monotonic_cst: " + String(len(mono)) + " constraint words for " + String(n_cols)
                + " features")
    comptime if MISSING:
        # (lane w1101) an infinity beside the NaN is refused as the device fit refuses it
        if host_any_inf_f32(x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), len(x)):
            raise Error(RF_NONFINITE_REFUSAL)
    # The weighted objective: class weights WITHOUT bootstrap
    # (`bindings/_mojolearn_rf.mojo:437-447`, classifier only).
    # Regression too (lane sk-last): `WeightedRegressionBin`, the GPU
    # binding's `rf_regressor_fit_weighted` arm; its `label_scale` is the
    # caller's, sized by the largest weight.
    var weighted_obj = (len(weights) > 0 and not p.bootstrap) or tree_balanced
    if tree_balanced and (not classification or not p.bootstrap):
        raise Error("mojolearn: internal error (please report it): class weights of each tree's own rows are a "
            + "classifier's with a bootstrap")
    # `Builder.__init__`'s criterion resolution (`builder.mojo:1224-1228`).
    var criterion = p.criterion
    if criterion == RF_CRITERION_END:
        criterion = RF_GINI if classification else RF_MSE
    # `:2420-2426` -- the n_bins clamp, silent (no notice: Andrew,
    # 2026-11-24; ensemble/rf_notices.mojo).
    var notices = 0
    var bins_cap = n_rows
    comptime if MISSING:
        bins_cap += 1  # (lane w1101) one bin of every column is the missing rows' (`_fit_forest_prepared_body`)
    if p.max_n_bins > bins_cap:
        p.max_n_bins = bins_cap
    comptime if MISSING:
        # (lane w1101) the missing-aware fit's own conditions, the device fit's: a column holds a bin of numbers and
        # the missing bin, and a bin index is one byte there
        if p.max_n_bins < 2:
            p.max_n_bins = 2
        if p.max_n_bins > 256:
            raise Error("ValueError: X contains NaN and the fit asks " + String(p.max_n_bins)
                + " bins: a fit with missing values bins every column into at most 256 (one of them the missing "
                + "rows'); ask n_bins <= 256, or impute the missing values")
    # `:2429-2434`
    if not p.bootstrap and p.max_samples != Float32(1.0):
        rf_notice(notices, RF_NOTICE_MAX_SAMPLES_IGNORED, notices_to_stderr)
        p.max_samples = Float32(1.0)
    var n_sampled = n_sampled_rows_host(p.bootstrap, p.max_samples, n_rows)
    comptime if GIVEN:  # (lane w1397) the trees' own rows
        n_sampled = given_each
    if n_sampled <= 0:
        raise Error(
            "max_samples " + String(p.max_samples) + " x n_rows " + String(n_rows)
            + " rounds to " + String(n_sampled) + " sampled rows; a tree needs at least one"
        )
    # `ftz_features_kernel` (`:1260-1275`), in place, once.
    var n_cells = n_rows * n_cols
    var flush_tasks = host_predict_task_count_work(n_cells, n_cells)
    var flush_chunk = host_predict_chunk(n_cells, flush_tasks)
    def _flush_cells(task: Int) {mut x, imm n_cells, imm flush_chunk}:
        var lo = task * flush_chunk
        var hi = min(lo + flush_chunk, n_cells)
        for i in range(lo, hi):
            x[i] = ftz(x[i])
    if flush_tasks == 1:
        _flush_cells(0)
    else:
        host_parallelize(_flush_cells, flush_tasks)
    var q = host_compute_quantiles[MISSING](x, n_rows, n_cols, p.max_n_bins, p.seed)
    # `fit_forest` calls `prepare_weights` before the first tree
    # (`randomforest.mojo:2567-2568`).
    var weight_cdf = List[Float64]()
    var weight_qcdf = List[UInt64]()
    var wscale = Float32(0)
    var weighted_rows = List[Int32]()
    if len(weights) > 0:
        # Their two refusals by value (`prepare_weights`), both arms.
        weight_cdf = host_weight_cdf(weights, n_rows)
        if p.bootstrap:
            weight_qcdf = host_weight_qcdf(weights, n_rows)
    if tree_balanced:
        # a tree's weights sum to its number of draws (ensemble/tree_class_weight.mojo): one scale for every tree
        wscale = Float32(choose_scale(Float64(n_sampled), n_sampled))
    elif weighted_obj:
        # `bindings/_mojolearn_rf.mojo` (cpu3-bindings): the total in the
        # blocked binary64 order the device scan uses
        # (`core/weight_scan_device` -> `core/abs_sum_blocked`; weights are
        # nonnegative, so |w| = w), `choose_scale(total, n_rows)`, its
        # Float32 range check.
        var total = host_abs_sum_blocked(Int(weights.unsafe_ptr()), n_rows)
        _ = len(weights)
        var scale = choose_scale(total, n_rows)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(3.4028234663852886e38):
            raise Error(
                (String("class") if classification else String("sample")) + " weights exceed Float32 fixed-point scale range"
            )
        wscale = Float32(scale)
        # `prepare_weights`' copy_if (`randomforest.mojo:2084-2100`): the
        # nonzero-weight rows in order, at most n_sampled of them.
        for i in range(n_rows):
            if weights[i] != Float32(0.0) and len(weighted_rows) < n_sampled:
                weighted_rows.append(Int32(i))
        weight_cdf = List[Float64]()
    comptime if GIVEN:
        # (lane w1397) every tree's own rows, tree after tree, in the list a weighted fit's rows stand in
        var given_words = p.n_trees * given_stride
        weighted_rows = List[Int32](length=given_words, fill=Int32(0))
        unsafe_memcpy(dest=weighted_rows.unsafe_ptr(),
                      src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=given_rows), count=given_words)

    # `Builder.__init__` (`builder.mojo:1230-1242`): `n_sampled_cols_for`.
    var original_cols = Int(Float32(n_cols) * p.max_features)
    if original_cols < 1:
        original_cols = 1
    if original_cols > n_cols:
        raise Error("n_sampled_cols must be in [1, n_cols]; got " + String(original_cols))
    var max_rounds = ceildiv(n_cols, original_cols)
    var n_classes = n_unique_labels if classification else 1
    if n_classes < 1:
        raise Error("n_classes should be at least 1")

    var forest = RfHostForest()
    forest.n_trees = p.n_trees
    forest.num_outputs = n_unique_labels
    forest.notices = notices
    forest.offsets.append(Int32(0))
    # THE TREES, ONE TASK PER CONTIGUOUS TREE RANGE (lane/trees-cpu,
    # 2026-09-28). Each tree is `_rf_host_tree`, whose statements run in
    # their serial order on one thread; every task runs in the calling
    # thread's floating-point environment (`core/host_parallel.mojo::
    # host_parallelize`; the pool's FTZ+DAZ is DEVIATION 5900), and the trees
    # are appended in tree order after the join. So the forest is the bytes
    # of the serial walk at every MOJOLEARN_CPU_THREADS.
    var trees = List[_RfHostTree](capacity=p.n_trees)
    for _ in range(p.n_trees):
        trees.append(_RfHostTree(List[Int32](), List[Float32](), List[Int32](), List[Float32](), List[Float32](), List[Int32](), List[Int32](), List[Int64](), List[UInt8](), 1.0))
    var tree_tasks = host_predict_task_count_work(p.n_trees, 16 * p.n_trees * n_sampled * n_cols)
    # (lane w652; audit w652a) MONO: one constrained tree state a task (`_HostMonoTree`), made here once per fit and
    # handed to each tree by address; MONO False makes none (an empty list, no allocation) and hands every tree 0
    var mono_states = List[_HostMonoTree]()
    comptime if MONO:
        for _ in range(max(tree_tasks, 1)):  # small-loop(the tree tasks, once per fit)
            mono_states.append(_HostMonoTree(Int(mono.unsafe_ptr())))
    # The fit loop clock (lane alm-forest, 2026-11-24): read once after the
    # tree slots are allocated, immediately before the first tree, and once
    # after the tree tasks join (the host column has no device to wait on).
    # Nothing is read inside the loop. Measurement only: no bit changes.
    var loop_start = fit_loop_start()
    if tree_tasks <= 1:
        var serial_state = 0  # (lane w652) MONO: the one task's state; 0 (never read) otherwise
        comptime if MONO:
            serial_state = Int(Pointer(to=mono_states[0]))
        for t in range(p.n_trees if tree_balanced else 0):  # driver-loop: over the trees of 'balanced_subsample'
            trees[t] = _rf_host_tree_balanced[MULTI, MONO, MISSING](
                t, x, q, labels_i, weight_cdf, wscale, n_rows, n_cols, n_classes, p, criterion, tree_start, n_sampled,
                original_cols, max_rounds, weight_qcdf, min_weight_leaf, serial_state, mo_outputs, mo_stride, mo_codes,
            )
        for t in range(0 if tree_balanced else p.n_trees):
            trees[t] = _rf_host_tree[MULTI, MREG, MONO, MISSING, GIVEN](
                t, x, q, labels_i, labels_f, weights, weight_cdf,
                weighted_rows, weighted_obj, wscale, n_rows, n_cols,
                n_unique_labels, n_classes, classification, p, criterion,
                label_scale, tree_start, n_sampled, original_cols, max_rounds,
                weight_qcdf=weight_qcdf,
                min_weight_leaf=min_weight_leaf, mo_outputs=mo_outputs, mo_stride=mo_stride, mo_codes=mo_codes, mo_scales=mo_scales,
                mono_state=serial_state,
            )
    else:
        var tree_chunk = host_predict_chunk(p.n_trees, tree_tasks)
        var failed = List[Bool](length=tree_tasks, fill=False)
        var messages = List[String](length=tree_tasks, fill=String(""))
        var n_trees = p.n_trees
        def _tree_task(task: Int) {mut trees, mut failed, mut messages, imm x, imm q, imm labels_i, imm labels_f, imm weights, imm weight_cdf, imm weight_qcdf, imm weighted_rows, imm weighted_obj, imm wscale, imm n_rows, imm n_cols, imm n_unique_labels, imm n_classes, imm classification, imm p, imm criterion, imm label_scale, imm tree_start, imm n_sampled, imm original_cols, imm max_rounds, imm tree_chunk, imm n_trees, imm min_weight_leaf, imm mo_outputs, imm mo_stride, imm mo_codes, imm mo_scales, imm mono_states, imm tree_balanced}:
            var lo = task * tree_chunk
            var hi = min(lo + tree_chunk, n_trees)
            var task_state = 0  # (lane w652) MONO: this task's own state (no two tasks share one); 0 otherwise
            comptime if MONO:
                task_state = Int(Pointer(to=mono_states[task]))
            try:
                if tree_balanced:  # (one test a task)
                    for t in range(lo, hi):  # driver-loop: over this task's trees
                        trees[t] = _rf_host_tree_balanced[MULTI, MONO, MISSING](
                            t, x, q, labels_i, weight_cdf, wscale, n_rows, n_cols, n_classes, p, criterion, tree_start,
                            n_sampled, original_cols, max_rounds, weight_qcdf, min_weight_leaf, task_state, mo_outputs,
                            mo_stride, mo_codes,
                        )
                    return
                for t in range(lo, hi):
                    trees[t] = _rf_host_tree[MULTI, MREG, MONO, MISSING, GIVEN](
                        t, x, q, labels_i, labels_f, weights, weight_cdf,
                        weighted_rows, weighted_obj, wscale, n_rows, n_cols,
                        n_unique_labels, n_classes, classification, p,
                        criterion, label_scale, tree_start, n_sampled,
                        original_cols, max_rounds,
                        weight_qcdf=weight_qcdf,
                        min_weight_leaf=min_weight_leaf, mo_outputs=mo_outputs, mo_stride=mo_stride, mo_codes=mo_codes, mo_scales=mo_scales,
                        mono_state=task_state,
                    )
            except e:
                failed[task] = True
                messages[task] = String(e)
        host_parallelize(_tree_task, tree_tasks)
        # the serial walk raises its first failing tree's error; the lowest
        # failing task holds the lowest trees, and stops at its first
        for k in range(tree_tasks):
            if failed[k]:
                raise Error(messages[k])
    _ = len(mono_states)  # (lane w652) the trees reached the task states by address: named again past them
    forest.fit_loop = fit_loop_stop(loop_start, p.n_trees)
    # (lane w610a) the forest's node arrays reserved once at their final length, so the copy below appends without a
    # regrowth (was a doubling regrowth of each array as the trees were appended)
    var total_nodes = 0
    for t in range(p.n_trees):  # driver-loop: over the fitted trees
        total_nodes += len(trees[t].colid)
    forest.colid.reserve(total_nodes)
    forest.quesval.reserve(total_nodes)
    forest.left_child.reserve(total_nodes)
    forest.counts.reserve(total_nodes)
    forest.metrics.reserve(total_nodes)
    for t in range(p.n_trees):
        ref tr = trees[t]
        for node in range(len(tr.colid)):
            forest.colid.append(tr.colid[node])
            forest.quesval.append(tr.quesval[node])
            forest.left_child.append(tr.left_child[node])
            forest.counts.append(tr.counts[node])  # every fit (THE NODE COUNTS, `_rf_host_tree`)
            # every fit (lane w610): the split metric the export's gains and the importance pass read; a fit that
            # kept it only when the caller asked for importances crashed the export of every other fit
            forest.metrics.append(tr.metrics[node])
        for v in range(len(tr.leaves)):
            forest.leaves.append(tr.leaves[v])
        forest.offsets.append(Int32(len(forest.colid)))
    if weighted_obj:
        # the leaves' weight units, tree after tree (aligned with `counts`); one test a fit for every other fit
        for t in range(p.n_trees):  # driver-loop: over the fitted trees
            ref tr = trees[t]
            for node in range(len(tr.leaf_units)):  # driver-loop: over one tree's nodes
                forest.leaf_units.append(tr.leaf_units[node])
    comptime if MISSING:
        # (lane w1101) the nodes' missing sides, tree after tree (aligned with `counts`); a fit without a NaN keeps
        # the list empty and runs none of this
        forest.missing_left.reserve(total_nodes)
        for t in range(p.n_trees):  # driver-loop: over the fitted trees
            ref tr = trees[t]
            for node in range(len(tr.missing_left)):  # driver-loop: over one tree's nodes
                forest.missing_left.append(tr.missing_left[node])
    forest.label_scale = label_scale  # (lane w520-s4a) the scales the leaves' units and moments are in
    forest.weight_scale = wscale
    comptime if MULTI:
        for t in range(p.n_trees if tree_balanced else 0):  # driver-loop: over the trees of 'balanced_subsample'
            forest.weight_shares.append(trees[t].weight_share)
    comptime if MREG:
        forest.target_scales = mo_scales.copy()  # (lane w702) the scales its leaves' moments are in, once per fit
    if p.n_trees > 0 and len(trees[0].leaf_moments) > 0:
        # (lane w520-s4a) the leaves' second moments, tree after tree (aligned with `counts`), and the fit's scales
        for t in range(p.n_trees):  # driver-loop: over the fitted trees
            ref tr = trees[t]
            for k in range(len(tr.leaf_moments)):  # driver-loop: over one tree's nodes (two words each)
                forest.leaf_moments.append(tr.leaf_moments[k])
    return forest^


def _host_multi_leaf(
    mut vleaf: List[Float32],
    at: Int,
    row_ids: List[Int32],
    begin: Int,
    count: Int,
    labels_i: List[Int32],
    weights: List[Float32],
    weighted_obj: Bool,
    wscale: Float32,
    mo_outputs: Int,
    mo_stride: Int,
    mo_codes: Int,
    mut units: List[Int32],
    node: Int,
):
    """One leaf of a multi-output tree at `vleaf[at ..]` (lane trees-multioutput): the device's `leaf_kernel` over
    `MultiOutputClassificationObjective` (its `IncrementHistogram` and `SetLeafVector`): counts (or fixed-point
    weights) per output plane, then per output the single-output leaf rule of this file's `_rf_host_tree` over that
    output's planes (the total in class order, Int64 counts or Float32 weights through `ftz`; a zero total leaves the
    output's values 0). `units[node]` (the weighted objective only; `_rf_host_tree` THE LEAVES' WEIGHT UNITS) takes
    the leaf's weight units: the integer total of the FIRST output's planes (every output's total is the same sum of
    the leaf's row weights)."""
    var planes = mo_outputs * mo_stride
    var hist = List[UInt32](length=planes, fill=UInt32(0))
    var whist = List[Int32](length=planes if weighted_obj else 0, fill=Int32(0))
    var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=mo_codes)
    for j in range(begin, begin + count):  # native data loop (the leaf's rows)
        var row = Int(row_ids[j])
        # `labels_i` holds the row's original index; its per-output codes are at `codes[orig * mo_outputs + o]`
        var base = Int(labels_i[row]) * mo_outputs
        for o in range(mo_outputs):  # small-loop(the outputs of one row)
            var plane = o * mo_stride + Int(codes[unsafe_offset=base + o])
            if weighted_obj:
                whist[plane] = whist[plane] + Int32(weights[row] * wscale)
            else:
                hist[plane] = hist[plane] + UInt32(1)
    if weighted_obj:
        var wunits = Int32(0)
        for c in range(mo_stride):  # small-loop(the first output's classes)
            wunits = wunits + whist[c]
        units[node] = wunits
    for o in range(mo_outputs):  # small-loop(the outputs of one leaf)
        var first = o * mo_stride
        if weighted_obj:
            var wtotal = Float32(0)
            for c in range(mo_stride):  # small-loop(one output's classes)
                wtotal = ftz(wtotal + _wcls_weight(whist, first + c, wscale))
            if wtotal <= 0:
                continue
            for c in range(mo_stride):  # small-loop(one output's classes)
                vleaf[at + first + c] = ftz(_wcls_weight(whist, first + c, wscale) / wtotal)
        else:
            var total = Int64(0)
            for c in range(mo_stride):  # small-loop(one output's classes)
                total = total + Int64(Int(hist[first + c]))
            if total <= 0:
                continue
            for c in range(mo_stride):  # small-loop(one output's classes)
                vleaf[at + first + c] = ftz(
                    Int64(Int(hist[first + c])).cast[DType.float32]() / total.cast[DType.float32]()
                )


def _host_multi_reg_leaf(
    mut vleaf: List[Float32],
    at: Int,
    row_ids: List[Int32],
    begin: Int,
    count: Int,
    labels_i: List[Int32],
    weights: List[Float32],
    weighted_obj: Bool,
    wscale: Float32,
    mo_outputs: Int,
    mo_codes: Int,
    mo_scales: List[Float32],
    mut units: List[Int32],
    mut moments: List[Int64],
    node: Int,
):
    """One leaf of a multi-output regression tree at `vleaf[at ..]` (lane trees-multi2): the device's `leaf_kernel`
    over `MultiOutputRegressionObjective` (`IncrementHistogram`, `SetLeafVectorOwn`): per output the fixed-point label
    sum with that output's scale and the count (or the fixed-point weights), then the single-output regression leaf
    rule of `_rf_host_tree` (the dequantized sum over the count, or over the dequantized weight; `units[node]`, the
    weighted objective only, takes the leaf's weight units, the first output's integer weight sum; a zero total leaves
    0). `moments` (lane w702; 2 x mo_outputs words a node) takes each output's label sum and second moment in the loop
    that sums its labels, by the device pass's row term (ensemble/leaf_moment_body.mojo; `leaf_target_moments_kernel`):
    words 2 * (node * mo_outputs + o) and the next, Int64.MIN for a label past the 32-bit scale."""
    var targets = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=mo_codes)
    for o in range(mo_outputs):  # small-loop(the outputs of one leaf)
        var scale = mo_scales[o]
        var label_sum = Int32(0)
        var cnt = UInt32(0)
        var wsum = Int32(0)
        var m_q = Int64(0)
        var m_z = Int64(0)
        var m_bad = False
        for j in range(begin, begin + count):  # native data loop (the leaf's rows)
            var row = Int(row_ids[j])
            var y = targets[unsafe_offset=Int(labels_i[row]) * mo_outputs + o]
            var qn: Int32
            if weighted_obj:
                qn = Int32((y * weights[row]) * scale)
                wsum = wsum + Int32(weights[row] * wscale)
            else:
                qn = Int32(y * scale)
                cnt = cnt + UInt32(1)
            label_sum = label_sum + qn
            if leaf_moment_add(Int64(qn), y * scale, m_q, m_z):
                m_bad = True
        moments[2 * (node * mo_outputs + o)] = m_q
        moments[2 * (node * mo_outputs + o) + 1] = Int64.MIN if m_bad else m_z
        if weighted_obj:
            if o == 0:
                units[node] = wsum
            var wleaf = _dequantize(wsum, wscale)
            if wleaf > 0:
                vleaf[at + o] = ftz(_dequantize(label_sum, scale) / wleaf)
        else:
            var weight = Int64(Int(cnt))
            if weight > 0:
                vleaf[at + o] = ftz(_dequantize(label_sum, scale) / weight.cast[DType.float32]())


@fieldwise_init
struct _RfHostTree(Movable):
    """One fitted tree's node arrays, in node order (`_rf_host_tree`)."""

    var colid: List[Int32]
    var quesval: List[Float32]
    var left_child: List[Int32]
    var leaves: List[Float32]
    var metrics: List[Float32]
    var counts: List[Int32]
    var leaf_units: List[Int32]
    var leaf_moments: List[Int64]  # (lane w520-s4a) two words a node (`RfHostForest.leaf_moments`), else empty
    var missing_left: List[UInt8]  # (lane w1101) one byte a node of a fit with missing values, else empty
    var weight_share: Float64  # (lane w1385) `RfHostForest.weight_shares`' word, else 1


struct _HostMonoTree(Movable):
    """(lane w652; audit w652a) THE CONSTRAINED TREE'S STATE of one tree task of `rf_host_fit[MONO=True]`, made once
    a task and reused by each of its trees (cleared at the tree's start), so a constrained tree allocates no list of
    its own and an unconstrained fit makes none at all: `lo` / `hi` each node's bounds and `mid` its split's middle
    value, in node order; `vals` the node search's [left, right] children values; `cst` the address of the fit's
    n_cols constraint words (rf_host_fit's `mono`, alive through the fit)."""

    var cst: Int
    var lo: List[Float32]
    var hi: List[Float32]
    var mid: List[Float32]
    var vals: List[Float32]

    def __init__(out self, cst: Int):
        self.cst = cst
        self.lo = List[Float32]()
        self.hi = List[Float32]()
        self.mid = List[Float32]()
        self.vals = List[Float32](length=2, fill=Float32(0))


@always_inline
def _host_mono_state(addr: Int) -> MutPointer[_HostMonoTree, MutUntrackedOrigin]:
    """The task's `_HostMonoTree` at `addr` (rf_host_fit's `mono_states`, one a task; read only under MONO)."""
    return MutPointer[_HostMonoTree, MutUntrackedOrigin](unsafe_from_address=addr)


def _rf_host_tree_balanced[MULTI: Bool, MONO: Bool, MISSING: Bool](
    t: Int,
    x: List[Float32],
    q: RfHostQuantiles,
    labels_i: List[Int32],
    weight_cdf: List[Float64],
    wscale: Float32,
    n_rows: Int,
    n_cols: Int,
    n_classes: Int,
    p: RfHostParams,
    criterion: Int,
    tree_start: Int,
    n_sampled: Int,
    original_cols: Int,
    max_rounds: Int,
    weight_qcdf: List[UInt64],
    min_weight_leaf: Float32,
    mono_state: Int,
    mo_outputs: Int,
    mo_stride: Int,
    mo_codes: Int,
) raises -> _RfHostTree:
    """Tree `t` of a fit with class_weight='balanced_subsample' and a bootstrap: its draws (`host_sampled_rows`, the ones
    the fit makes without the word), their class weights (ensemble/tree_class_weight.mojo; every draw of a row has its
    class's), then `_rf_host_tree` on those draws under the weighted objective. MULTI: the weights over the codes of
    every output at `mo_codes`, read at the row's original index, its label word (`rf_host_fit`)."""
    var drawn = host_sampled_rows(
        p.seed, tree_start + t, p.bootstrap, n_rows, n_sampled, weight_cdf, weight_qcdf,
    )
    var of_draw: List[Float32]
    var share = 1.0
    comptime if MULTI:
        var rows = List[Int32](capacity=len(drawn))
        for i in range(len(drawn)):  # native data loop (one tree's draws; the trees run in parallel)
            rows.append(labels_i[Int(drawn[i])])
        of_draw = tree_drawn_weights_multi_host(rows, mo_codes, mo_outputs, mo_stride, share)
    else:
        of_draw = tree_drawn_weights_host(drawn, labels_i, n_classes)
    var own = List[Float32](length=n_rows, fill=Float32(0))
    for i in range(len(drawn)):  # native data loop (one tree's draws; the trees run in parallel)
        own[Int(drawn[i])] = of_draw[i]
    var tree = _rf_host_tree[MULTI, False, MONO, MISSING](
        t, x, q, labels_i, List[Float32](), own, List[Float64](), drawn, True, wscale, n_rows, n_cols, n_classes,
        n_classes, True, p, criterion, Float32(1.0), tree_start, n_sampled, original_cols, max_rounds,
        min_weight_leaf=min_weight_leaf, mo_outputs=mo_outputs, mo_stride=mo_stride, mo_codes=mo_codes,
        mono_state=mono_state,
    )
    tree.weight_share = share
    return tree^


def _rf_host_tree[MULTI: Bool = False, MREG: Bool = False, MONO: Bool = False, MISSING: Bool = False, GIVEN: Bool = False](
    t: Int,
    x: List[Float32],
    q: RfHostQuantiles,
    labels_i: List[Int32],
    labels_f: List[Float32],
    weights: List[Float32],
    weight_cdf: List[Float64],
    weighted_rows: List[Int32],
    weighted_obj: Bool,
    wscale: Float32,
    n_rows: Int,
    n_cols: Int,
    n_unique_labels: Int,
    n_classes: Int,
    classification: Bool,
    p: RfHostParams,
    criterion: Int,
    label_scale: Float32,
    tree_start: Int,
    n_sampled: Int,
    original_cols: Int,
    max_rounds: Int,
    weight_qcdf: List[UInt64] = List[UInt64](),
    min_weight_leaf: Float32 = Float32(0),
    mo_outputs: Int = 0,
    mo_stride: Int = 0,
    mo_codes: Int = 0,
    mo_scales: List[Float32] = List[Float32](),
    mono_state: Int = 0,
) raises -> _RfHostTree:
    """Tree `t` of `rf_host_fit`: its row sample, `NodeQueue` walk, splits,
    partitions and leaves (`fit_forest`'s per-tree body,
    `ensemble/randomforest.mojo:2600-2849`). A tree reads the flushed X,
    the quantiles, the labels and its own seed only, and writes nothing
    another tree reads, so trees may run on different threads with every
    statement of a tree kept in its order (`rf_host_fit`).

    MONO (lane w652): the device's constrained builder (`Builder[..., MONO=True]`) restated: each node's bounds
    (`_HostMonoTree.lo` / `hi`, the root's (-inf, inf)), the search with them (`_node_best_split[..., MONO=True]`,
    which returns the winner's children values), each split node's middle value (`mid`), the children's bounds where
    the push creates them, and the leaves clipped after the leaf loop (`mono_clip`). `mono_state` is the address of
    the calling task's `_HostMonoTree` (audit w652a: one state a task, cleared per tree, so a tree allocates no list
    of its own for the constraint); MONO False never reads it (0).

    MISSING (lane w1101): the device's missing-aware builder (`Builder[..., MISSING=True]`) restated: the search's
    slot holds the column word (`_node_best_split[..., MISSING=True]`), the partition is `missing_goes_left`, and the
    push writes the node's true column and its missing side (`missing_goes_left_bit`: the side the search scored the
    missing rows on, or, for a node that held none in its split column, the child with more training rows). MISSING
    False: every statement it ran, and an empty `missing_left`."""
    var tree_id = tree_start + t
    var row_ids: List[Int32]
    var n_root = n_sampled
    comptime if GIVEN:  # (lane w1397) this tree's own rows, the device's copy: the fit's table, as long a part a tree
        row_ids = List[Int32](length=n_sampled, fill=Int32(0))
        var given_first = t * (len(weighted_rows) // p.n_trees)
        for i in range(n_sampled):  # native data loop (one tree's rows; the trees run in parallel)
            row_ids[i] = weighted_rows[given_first + i]
    else:
        if weighted_obj:
            row_ids = weighted_rows.copy()
            n_root = len(weighted_rows)
        else:
            row_ids = host_sampled_rows(
                p.seed, tree_id, p.bootstrap, n_rows, n_sampled, weight_cdf,
                weight_qcdf,
            )

    # `NodeQueue.__init__` (`builder.mojo:197-232`).
    var t_colid = List[Int32]()
    var t_quesval = List[Float32]()
    var t_left = List[Int32]()
    var t_count = List[Int32]()
    var t_metric = List[Float32]()
    var r_begin = List[Int]()
    var r_count = List[Int]()
    var leaf_counter = 1
    t_colid.append(Int32(0))
    t_quesval.append(Float32(0.0))
    t_left.append(Int32(-1))
    t_count.append(Int32(n_root))
    t_metric.append(Float32(0))  # every fit (lane w610): the device node's BestMetric, one word a node
    r_begin.append(0)
    r_count.append(n_root)
    var t_missing = List[UInt8]()  # (lane w1101) MISSING: one byte a node, in node order; empty otherwise
    comptime if MISSING:
        t_missing.append(UInt8(0))
    # (lane w652) MONO: each node's bounds and its split's middle value, in node order, in the task's state (audit
    # w652a: cleared here, the root's bounds appended; MONO False declares nothing)
    comptime if MONO:
        ref ms = _host_mono_state(mono_state)[]
        ms.lo.clear()
        ms.hi.clear()
        ms.mid.clear()
        ms.lo.append(mono_lowest())
        ms.hi.append(mono_highest())
        ms.mid.append(Float32(0))
    var work = List[HostWorkItem]()
    var head = 0
    if _is_expandable(n_root, 0, leaf_counter, p):
        work.append(HostWorkItem(0, 0, 0, n_root))

    # BEST-FIRST GROWTH (`p.max_leaf_nodes`; `NodeQueue`'s best-first half, builder.mojo, states the cycle the
    # device runs and this loop restates): the batch is the nodes admitted since the last cycle (the root, then
    # the two children of the last expansion); its valid splits join the tree's frontier (ensemble/best_first.mojo,
    # the one body: key, tie rule, heap); the best record is popped while the leaf budget lasts and becomes the
    # one-item batch the partition and the push below run, unchanged. Depth-wise fits never touch the frontier.
    var bestfirst = p.max_leaf_nodes != -1
    var frontier = BestFirstHeap[_HostFrontierRecord]()
    var total_units = Int64(0)  # a weighted fit's root weight units, set when the root is admitted
    var pending = List[HostWorkItem]()
    if bestfirst:
        while head < len(work):  # small-loop(the root: none or one item)
            pending.append(work[head])
            head += 1
    while bestfirst or len(work) - head > 0:
        # `pop` (`:239-260`).
        var items = List[HostWorkItem]()
        if bestfirst:
            items = pending^
            pending = List[HostWorkItem]()
        while head < len(work) and len(items) < p.max_batch_size:
            items.append(work[head])
            head += 1
        var n = len(items)
        var final_splits = List[HostSplit](capacity=n)
        for _ in range(n):
            final_splits.append(HostSplit.empty())
        var active = List[Int](capacity=n)
        for i in range(n):
            active.append(i)
        var sampling_round = 0
        while True:
            var k = min(original_cols, n_cols - sampling_round * original_cols)
            var sample_offset = sampling_round * original_cols
            var retry = List[Int]()
            for a in range(len(active)):
                var orig = active[a]
                var s: HostSplit
                comptime if MONO:
                    # (lane w652) the node's bounds; the winner's children values come back in the state's `vals`
                    ref ms = _host_mono_state(mono_state)[]
                    var node = items[orig].idx
                    s = _node_best_split[MULTI, MREG, MONO, MISSING](
                        items[orig], row_ids, q, labels_i, labels_f,
                        classification, n_classes, n_rows, n_cols, p.max_n_bins,
                        p, criterion, label_scale, tree_id, k, sample_offset,
                        weights, wscale, min_weight_leaf, mo_outputs, mo_stride, mo_codes, mo_scales,
                        ms.cst, ms.lo[node], ms.hi[node], Int(ms.vals.unsafe_ptr()),
                    )
                else:
                    s = _node_best_split[MULTI, MREG, False, MISSING](
                        items[orig], row_ids, q, labels_i, labels_f,
                        classification, n_classes, n_rows, n_cols, p.max_n_bins,
                        p, criterion, label_scale, tree_id, k, sample_offset,
                        weights, wscale, min_weight_leaf, mo_outputs, mo_stride, mo_codes, mo_scales,
                    )
                # `_read_splits_host` (`builder.mojo:1733-1763`): a pure node
                # is a leaf whatever its slot holds.
                var terminal = s.pure != Int32(0)
                if terminal:
                    s.colid = Int32(-1)
                final_splits[orig] = s
                comptime if MONO:
                    # the device's `_mono_take_vals`: a node that found a split keeps its children's middle value
                    if s.is_valid():
                        ref ms = _host_mono_state(mono_state)[]
                        ms.mid[items[orig].idx] = mono_middle(ms.vals[0], ms.vals[1])
                if not s.is_valid() and not terminal:
                    retry.append(orig)
            # `advance_batch_replay`'s retry test (`:2290-2301`).
            if len(retry) > 0 and sampling_round + 1 < max_rounds:
                active = retry^
                sampling_round += 1
                continue
            break

        if bestfirst:
            # ADMIT the searched nodes' valid splits, then POP this tree's best record (the budget: `NodeQueue.
            # bestfirst_budget_left`, scikit-learn's `max_leaf_nodes` and cuML's `max_leaves`, the tighter binds).
            for i in range(n):  # small-loop(the searched nodes of one cycle: one or two)
                var found = final_splits[i]
                if found.is_valid():
                    # THE SIZE (ensemble/best_first.mojo): rows; on a weighted fit the node's weight units as the
                    # device's `Split.node_units` sums them (every histogram plane's last cumulative bin: each
                    # row's `Int32(w * wscale)` once per output plane), the root's being the tree's total.
                    var size = Int64(items[i].count)
                    var total = Int64(n_root)
                    if weighted_obj:
                        size = _host_node_units(row_ids, items[i].begin, items[i].count, weights, wscale)
                        comptime if MULTI or MREG:
                            size = size * Int64(mo_outputs)
                        if items[i].idx == 0:
                            total_units = size
                        total = total_units
                    frontier.push(
                        _HostFrontierRecord(
                            items[i], found,
                            frontier_key(found.best_metric_val, size, total),
                            Int32(0),
                        ),
                    )
            if len(frontier) == 0 or not _bestfirst_budget_left(leaf_counter, p):
                break
            var rec = frontier.pop()
            items = List[HostWorkItem]()
            items.append(rec.item)
            final_splits = List[HostSplit]()
            final_splits.append(rec.split)
            n = 1

        # `enqueue_node_split_replay` (`builder.mojo:2357-2452`): the splits go
        # back with `split_start`/`split_end` -1 and `pure` 0, the local
        # left count is taken on valid splits, and each valid node's
        # range is stably partitioned.
        for i in range(n):
            var s = final_splits[i]
            s.pure = Int32(0)
            s.local_n_left = Int64(0)
            if s.is_valid():
                var it = items[i]
                var left_rows = List[Int32]()
                var right_rows = List[Int32]()
                comptime if MISSING:
                    # (lane w1101) the missing-aware partition (`missing_goes_left`; the slot holds the column word)
                    var true_col = Int(missing_column(s.colid))
                    for j in range(it.begin, it.begin + it.count):
                        var row = row_ids[j]
                        if missing_goes_left(x[true_col * n_rows + Int(row)], s.quesval, s.colid):
                            left_rows.append(row)
                        else:
                            right_rows.append(row)
                else:
                    for j in range(it.begin, it.begin + it.count):
                        var row = row_ids[j]
                        if x[Int(s.colid) * n_rows + Int(row)] <= s.quesval:
                            left_rows.append(row)
                        else:
                            right_rows.append(row)
                s.local_n_left = Int64(len(left_rows))
                var w = it.begin
                for li in range(len(left_rows)):
                    row_ids[w] = left_rows[li]
                    w += 1
                for ri in range(len(right_rows)):
                    row_ids[w] = right_rows[ri]
                    w += 1
            final_splits[i] = s

        # `NodeQueue.push` (`builder.mojo:286-433`).
        for i in range(n):
            var s = final_splits[i]
            var it = items[i]
            if not s.is_valid():
                continue
            if p.max_leaves != -1 and leaf_counter >= p.max_leaves:
                break
            var local_left_count = Int(s.local_n_left)
            var parent_begin = r_begin[it.idx]
            var parent_count = r_count[it.idx]
            var left_child_id = len(t_colid)
            comptime if MISSING:
                # (lane w1101) the node's true column and its missing side; the two children's bytes (leaves until
                # they split) follow in their node order
                t_colid[it.idx] = missing_column(s.colid)
                t_missing[it.idx] = missing_goes_left_bit(s.colid, Int(s.global_n_left), parent_count)
                t_missing.append(UInt8(0))
                t_missing.append(UInt8(0))
            else:
                t_colid[it.idx] = s.colid
            t_quesval[it.idx] = s.quesval
            t_left[it.idx] = Int32(left_child_id)
            t_count[it.idx] = Int32(parent_count)
            t_metric[it.idx] = s.best_metric_val
            leaf_counter += 1
            var left_count = Int(Int32(Int(s.global_n_left)))
            t_colid.append(Int32(0))
            t_quesval.append(Float32(0.0))
            t_left.append(Int32(-1))
            t_count.append(Int32(left_count))
            t_metric.append(Float32(0))
            r_begin.append(parent_begin)
            r_count.append(local_left_count)
            # best-first: a child is searched only while this tree's budget lasts (`NodeQueue.bestfirst_expand`)
            var searchable = not bestfirst or _bestfirst_budget_left(leaf_counter, p)
            if _is_expandable(left_count, it.depth + 1, leaf_counter, p):
                if not bestfirst:
                    work.append(HostWorkItem(len(t_colid) - 1, it.depth + 1, parent_begin, local_left_count))
                elif searchable:
                    pending.append(HostWorkItem(len(t_colid) - 1, it.depth + 1, parent_begin, local_left_count))
            var right_count = Int(Int32(Int(t_count[it.idx]) - Int(s.global_n_left)))
            t_colid.append(Int32(0))
            t_quesval.append(Float32(0.0))
            t_left.append(Int32(-1))
            t_count.append(Int32(right_count))
            t_metric.append(Float32(0))
            r_begin.append(parent_begin + local_left_count)
            r_count.append(parent_count - local_left_count)
            comptime if MONO:
                # (lane w652) the two children's bounds (`_tree.pyx:266-300`; the device's `_mono_push`), in their
                # node order: the left child then the right one
                ref ms = _host_mono_state(mono_state)[]
                var col_cst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ms.cst)[unsafe_offset=Int(t_colid[it.idx])]
                var b = mono_child_bounds(col_cst, ms.lo[it.idx], ms.hi[it.idx], ms.mid[it.idx])
                ms.lo.append(b[0])
                ms.hi.append(b[1])
                ms.mid.append(Float32(0))
                ms.lo.append(b[2])
                ms.hi.append(b[3])
                ms.mid.append(Float32(0))
            if _is_expandable(right_count, it.depth + 1, leaf_counter, p):
                var right_item = HostWorkItem(
                    len(t_colid) - 1, it.depth + 1,
                    parent_begin + local_left_count, parent_count - local_left_count,
                )
                if not bestfirst:
                    work.append(right_item)
                elif searchable:
                    pending.append(right_item)

    # `set_leaf_predictions` (`builder.mojo:2485-2666`) through
    # `leaf_kernel` (`builder_kernels_impl.mojo:1837-1952`); internal
    # nodes keep the zero fill.
    var n_nodes = len(t_colid)
    var n_out = n_unique_labels
    var vleaf = List[Float32](length=n_nodes * n_out, fill=Float32(0.0))
    # THE LEAVES' WEIGHT UNITS (the weighted objective only; `RfHostForest.leaf_units`): each leaf's integer total of
    # its rows' fixed-point weights, the sum its leaf value is divided by below (the device's leaf kernel keeps the
    # same integer: kernels/builder_kernels_impl.mojo `leaf_kernel`, `cover`). One Int32 store a leaf, no pass over
    # the rows beyond the leaf's own; empty for every other fit.
    var t_units = List[Int32](length=n_nodes if weighted_obj else 0, fill=Int32(0))
    # (lane w520-s4a) THE LEAVES' SECOND MOMENTS (a single-output regression fit only; the device's leaf kernel,
    # LEAF_MOMENTS): each leaf's fixed-point label sum q and sum q r in the loop that sums its labels, integers, the
    # same words on every column; Int64.MIN marks a leaf whose label overflowed the 32-bit scale
    # (lane w702) a multi-output regressor's: the same two words per output (`_host_multi_reg_leaf`)
    var moment_words = 0 if classification else 2 * n_nodes
    comptime if MULTI:
        moment_words = 0
    comptime if MREG:
        moment_words = 2 * n_nodes * mo_outputs
    var t_moments = List[Int64](length=moment_words, fill=Int64(0))
    for node in range(n_nodes):
        if t_left[node] != Int32(-1):
            continue
        var begin = r_begin[node]
        var count = r_count[node]
        comptime if MULTI:
            # the multi-output objective's leaf (lane trees-multioutput): each row in one plane per output (that
            # output's code), then each output's single-output `SetLeafVector` over its `mo_stride`
            # planes, output after output
            _host_multi_leaf(vleaf, node * n_out, row_ids, begin, count, labels_i, weights, weighted_obj, wscale,
                             mo_outputs, mo_stride, mo_codes, t_units, node)
            continue
        comptime if MREG:
            # the multi-output regression objective's leaf (lane trees-multi2): each output's mean with its own
            # scale, the single-output regression leaf rule per output
            _host_multi_reg_leaf(vleaf, node * n_out, row_ids, begin, count, labels_i, weights, weighted_obj, wscale,
                                 mo_outputs, mo_codes, mo_scales, t_units, t_moments, node)
            continue
        if classification and weighted_obj:
            # `leaf_kernel` over `WeightedClassificationBin`, then
            # `SetLeafVector` (`objectives.mojo:814-847`) on the Float32
            # weights: the total through `ftz` in class order.
            var whist = List[Int32](length=n_out, fill=Int32(0))
            for j in range(begin, begin + count):
                var row = Int(row_ids[j])
                var lab = Int(labels_i[row])
                whist[lab] = whist[lab] + Int32(weights[row] * wscale)
            # the leaf's weight units: the class planes' integer total (THE LEAVES' WEIGHT UNITS above)
            var wunits = Int32(0)
            for c in range(n_out):
                wunits = wunits + whist[c]
            t_units[node] = wunits
            var wtotal = Float32(0)
            for c in range(n_out):
                wtotal = ftz(wtotal + _wcls_weight(whist, c, wscale))
            if wtotal <= 0:
                continue
            for c in range(n_out):
                vleaf[node * n_out + c] = ftz(_wcls_weight(whist, c, wscale) / wtotal)
        elif classification:
            var hist = List[UInt32](length=n_out, fill=UInt32(0))
            for j in range(begin, begin + count):
                var lab = Int(labels_i[Int(row_ids[j])])
                hist[lab] = hist[lab] + UInt32(1)
            # `SetLeafVector` (`objectives.mojo:814-847`).
            var total = Int64(0)
            for c in range(n_out):
                total = total + Int64(Int(hist[c]))
            if total <= 0:
                continue
            for c in range(n_out):
                vleaf[node * n_out + c] = ftz(
                    Int64(Int(hist[c])).cast[DType.float32]() / total.cast[DType.float32]()
                )
        elif weighted_obj:
            # `leaf_kernel` over `WeightedRegressionBin`, then `SetLeafVector`
            # (`objectives.mojo`): label * weight sum over the weight sum
            var wlabel_sum = Int32(0)
            var wsum = Int32(0)
            var m_q = Int64(0)
            var m_z = Int64(0)
            var m_bad = False
            for j in range(begin, begin + count):
                var row = Int(row_ids[j])
                var qn = Int32((labels_f[row] * weights[row]) * label_scale)
                wlabel_sum = wlabel_sum + qn
                wsum = wsum + Int32(weights[row] * wscale)
                var rf = labels_f[row] * label_scale  # (lane w520-s4a) the second moment, as the leaf kernel's
                if rf > Float32(2147483520.0) or rf < Float32(-2147483520.0):
                    m_bad = True
                else:
                    m_q += Int64(qn)
                    m_z += Int64(qn) * Int64(Int32(rf))
            t_moments[2 * node] = Int64(Int32(m_q & Int64(0xFFFFFFFF)))
            t_moments[2 * node + 1] = Int64.MIN if m_bad else m_z
            t_units[node] = wsum  # the leaf's weight units (THE LEAVES' WEIGHT UNITS above)
            var wleaf = _dequantize(wsum, wscale)
            if wleaf > 0:
                vleaf[node * n_out] = ftz(_dequantize(wlabel_sum, label_scale) / wleaf)
        else:
            var label_sum = Int32(0)
            var cnt = UInt32(0)
            var m_q = Int64(0)
            var m_z = Int64(0)
            var m_bad = False
            for j in range(begin, begin + count):
                var qn = Int32(labels_f[Int(row_ids[j])] * label_scale)
                label_sum = label_sum + qn
                cnt = cnt + UInt32(1)
                var rf = labels_f[Int(row_ids[j])] * label_scale  # (lane w520-s4a) the second moment
                if rf > Float32(2147483520.0) or rf < Float32(-2147483520.0):
                    m_bad = True
                else:
                    m_q += Int64(qn)
                    m_z += Int64(qn) * Int64(Int32(rf))
            t_moments[2 * node] = Int64(Int32(m_q & Int64(0xFFFFFFFF)))
            t_moments[2 * node + 1] = Int64.MIN if m_bad else m_z
            # `SetLeafVector` (`objectives.mojo:1354-1376`).
            var weight = Int64(Int(cnt))
            if weight > 0:
                vleaf[node * n_out] = ftz(
                    _dequantize(label_sum, label_scale) / weight.cast[DType.float32]()
                )

    comptime if MONO:
        # (lane w652) `clip_node_value` on every leaf, after the leaf loop: the device's `mono_clip_leaves_kernel`
        # (the leaf clipped into its bounds; a binary classifier's second word then its unclipped class-0 probability,
        # lane w707a, which the member turns into 1 - p0 after the export)
        ref ms = _host_mono_state(mono_state)[]
        for node in range(n_nodes):  # driver-loop: over one tree's nodes
            if t_left[node] != Int32(-1):
                continue
            var raw = vleaf[node * n_out]
            vleaf[node * n_out] = mono_clip(raw, ms.lo[node], ms.hi[node])
            if classification:
                vleaf[node * n_out + 1] = raw
    # THE NODE COUNTS (2026-12-15): every fit keeps them (the export's optional sixth array, the forest member's
    # FM_BLOCK_NODE_COUNTS, TreeExplainer's path-dependent covers); was cleared here unless the importances asked
    # for them. They are the split search's own counts (one Int32 a node, already written above): no extra pass.
    return _RfHostTree(t_colid^, t_quesval^, t_left^, vleaf^, t_metric^, t_count^, t_units^, t_moments^, t_missing^, 1.0)
