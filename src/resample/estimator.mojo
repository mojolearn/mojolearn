# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host-visible surface: `bootstrap`, `permutation_test`,
`monte_carlo_integrate`.

What the public functions of `resample` reach (resample/fn_entry.mojo).

WHAT THESE THREE ARE, AND WHAT THEY ARE NOT. They take host lists, refuse
BY NAME everything they cannot do, upload, run the device path with the
environment's identity trace (`MOJOLEARN_IDENTITY_TRACE`), and return host
results. Every parameter means what SciPy's parameter of that name means, or
is named differently; `resample/README.md` carries the mapping table and it is
part of the contract rather than documentation of it.

WHAT RUNS WHERE, once, so no reader has to work it out from the code:

  * the DRAWS and the PER-REPLICATE FOLDS: device, one block per replicate;
  * the SORTS: device, `core/segmented_sort.mojo`;
  * the POINT ESTIMATE, the INTERVAL, the STANDARD ERROR and the P-VALUE:
    host, over the same pinned tree
    (`metrics/checks/pinned_sum.mojo::host_tree_sum`), because they are
    O(1) or O(R) scalar work on data that has to come back anyway, and
    because a host float32 add/multiply/divide/sqrt is correctly rounded on
    every host this runs on with NOT ONE LIBM CALL among them
    (`intervals.mojo`'s header).
"""

# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.device_plan import DevicePlan, plan_for_single
from core.hostptr import copy_f32, f32_ptr, i32_ptr
from core.transfer import (
    TRANSFER_TIER_IDENTICAL,
    transfer_download_f32_list,
    transfer_download_i32_list,
    transfer_download_list,
    transfer_upload_list,
)
from resample.gather_fast import GATHER_COLS, GATHER_ROWS, gather_rows_f32_kernel, gather_rows_tiled_f32_kernel, permutation_positions_kernel, permutation_merge_kernel
# `perm_select_fast` (resample/fast_apple.mojo, fast-only) is NOT imported at module scope: its import is
# function-local, inside `comptime if RESAMPLE_FAST_PERM_SELECT` in `permutation_test_host_into`. The switch
# is read from its own module, which every build reads.
from resample.fast_apple_switch import RESAMPLE_FAST_APPLE
from std.math import ceildiv
from std.os import getenv
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.device_lent import device_view
from core.device_write import DEVICE_ARRAY_BIT, land_words
from core.member_dtypes import MEMBER_F32
from resample.lent_rows import rows_held
from resample.resample_store import RESAMPLE_CTX_SLOT, resample_store_buffer

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
#: The resident store's slots are made on it (resample/resample_store.mojo).
comptime _DEVCTX_SLOT = RESAMPLE_CTX_SLOT


from core.identity_trace import IdentityTrace
from core.segmented_sort import SORT_BLOCK, segmented_sort_keys_f32
from resample.order_select import IDN_BOOT_SELECT, boot_quantile_select_kernel
from resample.multi_gpu import (
    bootstrap_theta_dispatch,
    mc_partials_dispatch,
    perm_null_dispatch,
    resample_device_count,
)
from metrics.checks.pinned_sum import (
    PINNED_SUM_TPB,
    PINNED_SUM_W,
    canonicalize_nan,
    chunk_count,
    host_fold_partials,
    host_tree_sum,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_mul,
    identical_sqrt,
)
from core.resample_index_map import (
    RESAMPLE_KIND_BOOTSTRAP,
    RESAMPLE_KIND_BOOTSTRAP_SECOND,
    RESAMPLE_KIND_MONTE_CARLO,
    RESAMPLE_KIND_PERM_SAMPLES,
    RESAMPLE_KIND_UTILS_PERMUTE,
    RESAMPLE_KIND_UTILS_REPLACE,
    utils_validate,
    RESAMPLE_KIND_PERMUTATION,
    bootstrap_index_kernel,
    key_hi,
    key_lo,
    monte_carlo_point_kernel,
    resample_key,
    PERM_MAX_POOLED,
    validate_positions,
)
from core.device_sort64 import device_sort_ids64
from core.resample_index_map import RESAMPLE_KIND_PERM_PAIRINGS
from resample.device_post import (
    device_point_moments,
    device_tree_sum_into,
    pe_map_kernel,
    device_bca_moments,
    device_counts,
    device_standard_error,
    enqueue_diff_map,
)
from resample.resample_intervals import (
    ALT_TWO_SIDED,
    bca_accel_of,
    bca_bias_of_counts,
    permutation_pvalue_of_counts,
    permutation_test_bounds,
    pvalue_of_observed,
    BcaEnds,
    Interval,
    METHOD_BASIC,
    METHOD_BCA,
    PValue,
    alpha_for,
    basic_interval,
    bca_acceleration,
    bca_acceleration_two,
    bca_bias_percentile,
    bca_interval,
    bca_validate,
    distribution_standard_error,
    jackknife_stat_kernel,
    narrow_for_alternative,
    order_position,
    percentile_interval,
    permutation_pvalue,
)
from resample.resample_statistics import (
    MC_DIMS,
    RESAMPLE_MAX_SORT_CELLS,
    STAT_DIFF_MEANS,
    STAT_MEAN,
    STAT_PEARSON,
    STAT_QUANTILE,
    STAT_STD,
    STAT_TRIMMED_MEAN,
    _mean_of_sum,
    bootstrap_stat_kernel,
    host_sort_stable,
    materialize_resample_kernel,
    mc_box_volume,
    mc_closed_form,
    monte_carlo_chunk_kernel,
    mc_finish_host,
    order_stat_kernel,
    perm_observed_chunks_kernel,
    perm_observed_fold_kernel,
    perm_select_stat_kernel,
    perm_stat_kernel,
    quantile_of_sorted_host,
    quantile_interpolate,
    quantile_lower_index,
    quantile_position,
    stat_columns_needed,
    stat_name,
    stat_needs_sort,
    trim_count,
    PERM_SRC_CHOICE,
    PERM_SRC_CHOICE_EXACT,
    PERM_HOLDS_INFINITY,
    PERM_HOLDS_NAN,
    perm_not_finite,
    perm_nan_join,
    perm_nan_join_kernel,
    perm_nan_part_kernel,
    PERM_SRC_FLIP,
    PERM_SRC_FLIP_EXACT,
    PERM_SRC_PARTITION,
    PERM_SRC_REDRAWN,
    PERM_SRC_SHUFFLE,
    PERM_SRC_STANDS,
    host_pair_deviations,
    host_products,
    pair_correlation,
    pair_spread,
    pearson_point_kernel,
    perm_split_validate,
    redrawn_pairs_validate,
    perm_samples_kernel,
    perm_samples_mirror_kernel,
    perm_samples_pearson_kernel,
    perm_samples_split_kernel,
    perm_samples_stat_validate,
    perm_samples_validate,
    perm_order_fill_kernel,
    perm_order_keys_kernel,
    perm_order_validate,
    perm_order_words,
    perm_pairings_kernel,
    perm_pairs_setup_kernel,
    perm_pairs_validate,
    perm_unpaired_refusal,
    utils_draw_kernel,
)


#: SCHEDULING. Threads per block for every kernel in this lane that folds.
#: It divides `PINNED_SUM_W`, and `virtual_block_sum` folds the same tree at
#: any such value -- `check_launch_invariance` runs 256 and 64 and requires
#: byte equality. `PINNED_SUM_W` itself is NUMERIC and is not a knob here.
comptime RESAMPLE_TPB = 256

#: SCHEDULING. Threads per block for the map-only kernels (one thread per
#: position, no fold at all), so this one is not even constrained to divide
#: `PINNED_SUM_W`.
comptime RESAMPLE_MAP_TPB = 256


# ===========================================================================
# FAST + Apple candidates recovered from lane/apple-fast-resample@50b96e795
# (lane apple-fast-rec-resample, 2026-10-04). Build-time defines only (no
# env read), every one OFF by default and compiled under RESAMPLE_FAST_APPLE
# (resample/fast_apple.mojo: GLOBAL_NUMERIC_MODE == NUMERIC_FAST and the
# Apple GPU target). IDENTICAL compiles main's path exactly, whatever is
# defined. The old branch never compiled: M3 job resample-rs-idxbulk-taxi
# failed to parse at estimator.mojo:2096 ("expected argument name": a
# parameter named `out`, now an argument convention). Recovered from it and
# NOT ported: RESAMPLE_FAST_IDX_BULK (main's default RESAMPLE_IDX_DIRECT,
# below, already copies the drawn rows straight into the caller's buffer)
# and RESAMPLE_FAST_GATHER (main carries its own recovery, RESAMPLE_GPU_GATHER).
# ===========================================================================

#: TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_RANK_SORT (DROPPED-slower: bootstrap taxi 14.38 -> 13.64 ms but istella 11.59 -> 14.46)
#: deleted 2026-10-09 on lane/owed-deletions-D1 (the bootstrap distribution sorted by one rank launch); code recoverable at
#: b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_RANK_SORT.patch; record in docs/TOMBSTONES.md.

#: TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_ONE_FOLD (DROPPED-slower: bootstrap taxi 16.31 -> 13.89 ms but istella 12.84 -> 14.23)
#: deleted 2026-10-09 on lane/owed-deletions-D1 (mean / diff_means replicates folded once per block); code recoverable at
#: b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_ONE_FOLD.patch; record in docs/TOMBSTONES.md.

#: `-D MOJOLEARN_RESAMPLE_FAST_PERM_SELECT` (permutation_test_host): the null
#: by fast_apple.mojo's 4-bit radix select (16 counters per thread in a SIMD
#: register, no atomics, keys recomputed from Philox, FAST's own fold)
#: instead of main's `perm_select_stat_kernel` (8 byte passes, 256-bucket
#: atomic histogram, the pinned fold). Same n_x smallest keys, so the same
#: permutation; the fold order differs (quality is |p - scipy's p|). Mean and
#: diff_means, single owner. Source lane/apple-fast-resample@50b96e795.
#: Known: never compiled, never measured; main's select already runs the
#: board's 20,000 + 20,000 (no refusal to lift), so this is an A/B of two
#: selects. 16 KB + 64 B threadgroup memory per block (Apple: 32 KB).
#: FAST + Apple DEFAULT.
#: M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04 (ab1 d51f4b4bf):
#: permutation-test taxi 55.41 -> 35.49 ms, istella 55.28 -> 35.28 ms;
#: pvalue identical.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_PERM_SELECT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 1b6a31e9a1.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_PERM_SELECT_OFF.patch; record in docs/TOMBSTONES.md.
comptime RESAMPLE_FAST_PERM_SELECT = RESAMPLE_FAST_APPLE

# TOMBSTONE: MOJOLEARN_CV_FAST_SLICE_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 289e8ff918.
# Restore: git apply experiments/removed/MOJOLEARN_CV_FAST_SLICE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CV_FAST_SLICE (FAST+Apple default, plumbing folded into the typed search RUN's views of a side that is one run of rows, rule 2026-11-22) deleted 2026-11-23 by lane/mf-msel5b; code recoverable at 6f0a3de6ed.
# Restore: git apply experiments/removed/MOJOLEARN_CV_FAST_SLICE.patch; record in docs/TOMBSTONES.md.

#: `-D MOJOLEARN_CV_FAST_TRUST_FOLDS` (model_selection.py _prepare_folds):
#: the native default folds (`fold_ids` + `select_fold_i64`, a partition by
#: construction) skip `_indices` (range + duplicate pass) and `_overlap` on
#: every fold's two int64 arrays. A splitter, groups, a bool cv or the
#: sabotage control: as before. Source lane/apple-fast-resample@50b96e795.
#: Known: never compiled, never measured.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04, tag
#: rab1d-cvtrust): cross-val-score taxi 161.86 -> 142.47 ms (-12.0%), istella
#: 3099.08 -> 3089.22 ms (-0.3%); mean_r2 and output digest identical. KEEP:
#: the FAST + Apple default since then (the old -D name is harmless).
# TOMBSTONE: MOJOLEARN_CV_FAST_TRUST_FOLDS_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 8258512ade.
# Restore: git apply experiments/removed/MOJOLEARN_CV_FAST_TRUST_FOLDS_OFF.patch; record in docs/TOMBSTONES.md.
# (Lane w1141, 2026-12-30: comptime CV_FAST_TRUST_FOLDS and `resample_fast_defines`, the mask the old package's
# model_selection.py read, removed; nothing read them. The passes they skipped went with that package: the default folds
# are made and used in the search RUN, model_selection/msel_search_run.mojo.)


# ===========================================================================
# Results
# ===========================================================================


@fieldwise_init
struct BootstrapResult(Movable):
    """`scipy.stats.bootstrap`'s `BootstrapResult`, plus the sorted
    distribution (which the caller has paid for and would otherwise have to
    recompute) and the two order-statistic positions the interval used."""

    var point_estimate: Float32
    var distribution: List[Float32]
    var sorted_distribution: List[Float32]
    var standard_error: Float32
    var interval: Interval
    var order_low: Int
    var order_high: Int


@fieldwise_init
struct PermutationResult(Movable):
    """`scipy.stats.permutation_test`'s `PermutationTestResult`."""

    var observed: Float32
    var null_distribution: List[Float32]
    var pvalue: PValue


@fieldwise_init
struct MonteCarloResult(Movable):
    """No SciPy counterpart; see `statistics.mojo`'s Monte Carlo header."""

    var integral: Float32
    var mean: Float32
    var volume: Float32


# ===========================================================================
# Upload / download: core/transfer.mojo's forms
# ===========================================================================

#: The pinned download stages of this module and tier (core/transfer.mojo).
comptime _XFER_POOL = "MojolearnResampleTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnResampleTransferStagesFastV1"
#: The pinned int32 stages (a slot holds stages of one element type).
comptime _XFER_I32_POOL = "MojolearnResampleTransferI32StagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnResampleTransferI32StagesFastV1"


def _upload(
    ctx: DeviceContext, values: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): read in place
    # from the caller's list. Gone: the pinned staging buffer per call, the
    # wait before it was touched and the host copy into it. One wait.
    return transfer_upload_list[DType.float32](ctx, values, len(values), len(values))


#: The caller-pointer type of the `*_into` entries: the binding's own
#: (`core/hostptr.mojo::f32_ptr`), so an address goes straight through.
comptime ResampleF32Ptr = MutPointer[Float32, MutUntrackedOrigin]


def _list_f32_ptr(values: List[Float32]) -> ResampleF32Ptr:
    """A List's storage as the `*_into` pointer (the List outlives the call)."""
    return ResampleF32Ptr(unsafe_from_address=Int(values.unsafe_ptr()))


def _upload_from(
    ctx: DeviceContext, src: ResampleF32Ptr, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """`_upload` of `n` words read in place at `src` (lane ne2-b-rounds,
    N078): one host-to-device copy from the caller's buffer, no List and no
    staging copy. The same words."""
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    if n > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=src)
    ctx.synchronize()
    return buf^


def _resample_input(
    ctx: DeviceContext, src: ResampleF32Ptr, n: Int, slot: Int
) raises -> DeviceBuffer[DType.float32]:
    """The `n` input words on the device. `slot >= 0` (inside a `resident()`
    scope, lane gd-rf-resample): the resident store's buffer holding the
    caller's words, read IN PLACE (resample/resample_store.mojo; no kernel
    writes its input), with no host-to-device copy. `slot < 0`: one upload
    from `src` (`_upload_from`), as before. The same words either way."""
    if slot >= 0:
        return resample_store_buffer(slot, n)
    return _upload_from(ctx, src, n)


def _upload_pooled(
    ctx: DeviceContext, xp: ResampleF32Ptr, n_x: Int, yp: ResampleF32Ptr, n_y: Int
) raises -> DeviceBuffer[DType.float32]:
    """The pooled sample `x ++ y` on the device, each half copied from its
    caller buffer into its place (the permutation test's `_upload(pooled)`
    without the host concatenation)."""
    var buf = ctx.enqueue_create_buffer[DType.float32](n_x + n_y)
    if n_x > 0:
        var head = buf.create_sub_buffer[DType.float32](0, n_x)
        ctx.enqueue_copy(dst_buf=head, src_ptr=xp)
        ctx.synchronize()
        _ = head^
    if n_y > 0:
        var tail = buf.create_sub_buffer[DType.float32](n_x, n_y)
        ctx.enqueue_copy(dst_buf=tail, src_ptr=yp)
        ctx.synchronize()
        _ = tail^
    ctx.synchronize()
    return buf^


def _resample_pooled(
    ctx: DeviceContext, xp: ResampleF32Ptr, n_x: Int, x_slot: Int, yp: ResampleF32Ptr, n_y: Int, y_slot: Int
) raises -> DeviceBuffer[DType.float32]:
    """The pooled sample `x ++ y` on the device (lane gd-rf-resample). No
    slot (outside a `resident()` scope): `_upload_pooled`, unchanged. A half
    whose slot is >= 0 is copied DEVICE TO DEVICE from the resident store's
    buffer of the caller's words (resample/resample_store.mojo) into its
    place; a half without one is copied from its host buffer. The same words
    in the same places either way."""
    if x_slot < 0 and y_slot < 0:
        return _upload_pooled(ctx, xp, n_x, yp, n_y)
    var buf = ctx.enqueue_create_buffer[DType.float32](n_x + n_y)
    for h in range(2):  # driver-loop: over the two halves of the pool
        var n = n_x if h == 0 else n_y
        if n <= 0:
            continue
        var slot = x_slot if h == 0 else y_slot
        var part = buf.create_sub_buffer[DType.float32](0 if h == 0 else n_x, n)
        if slot >= 0:
            var held = resample_store_buffer(slot, n)
            ctx.enqueue_copy(dst_buf=part, src_buf=held.create_sub_buffer[DType.float32](0, n))
            ctx.synchronize()
            _ = held^  # the store's buffer stays referenced through the copy above
        else:
            ctx.enqueue_copy(dst_buf=part, src_ptr=xp if h == 0 else yp)
            ctx.synchronize()
        _ = part^
    return buf^


def _download_f32_into(
    ctx: DeviceContext, buf: DeviceBuffer[DType.float32], dst: ResampleF32Ptr, n: Int
) raises:
    """The `n` words of `buf` (its whole length) straight into the caller's
    buffer `dst`: one device-to-host copy, no List."""
    if n > 0:
        ctx.enqueue_copy(dst_ptr=dst, src_buf=buf)
    ctx.synchronize()


def _answer_f32(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], dst: ResampleF32Ptr, n: Int, there: Bool
) raises:
    """`_download_f32_into`, or, of a call whose samples lie on the device
    (`there`, lane w1280), the `n` words copied into the entry's device words
    at `dst` and published. Waits."""
    if there:
        land_words[DType.float32](ctx, buf, Int(dst), n, MEMBER_F32 | DEVICE_ARRAY_BIT)
        ctx.synchronize()
        return
    _download_f32_into(ctx, buf, dst, n)


def _not_finite(values: ResampleF32Ptr, n: Int, there: Bool) raises -> Int:
    """`perm_not_finite` of a sample in host memory, or (`there`) on the device."""
    return rows_held(Int(values), n).what if there else perm_not_finite(values, n)


def _prior_in(ctx: DeviceContext, mut head: DeviceBuffer[DType.float32], prior_at: Int, n_prior: Int, there: Bool) raises:
    """bootstrap_result's `n_prior` values at the front of the distribution, from the host or from the device (`there`). Waits."""
    if there:
        var given = device_view[DType.float32](ctx, prior_at, n_prior)
        ctx.enqueue_copy(dst_buf=head, src_buf=given)
        ctx.synchronize()
        _ = given^
        return
    ctx.enqueue_copy(dst_buf=head, src_ptr=ResampleF32Ptr(unsafe_from_address=prior_at))
    ctx.synchronize()


def _level_there(ctx: DeviceContext, mut sorted_buf: DeviceBuffer[DType.float32], total: Int, level: Float32) raises -> List[Float32]:
    """The value of a sorted distribution on the device at `level`, in a list of its own: the two order statistics that
    `quantile_of_sorted_host` reads are all that comes home. A level that is NaN reads nothing."""
    if level != level:
        return List[Float32](length=1, fill=level)
    var h = quantile_position(total, level)
    var lo = 0 if total == 1 else quantile_lower_index(h, total)
    var count = min(2, total - lo)
    var part = sorted_buf.create_sub_buffer[DType.float32](lo, count)
    var cells = _download_f32_list(ctx, part, count)
    _ = part^
    if total == 1:
        return cells^
    return List[Float32](length=1, fill=quantile_interpolate(cells[0], cells[count - 1], ftz(h - Float32(lo))))


def _interval_there(
    ctx: DeviceContext, mut sorted_buf: DeviceBuffer[DType.float32], total: Int, method: Int, alpha: Float32, theta_hat: Float32,
    z0p: Float32, ahat: Float32,
) raises -> BcaEnds:
    """The interval, and the levels it is read at, of a sorted distribution that stays on the device: the host's own rules
    (resample/resample_intervals.mojo) over a distribution of the one value each end reads."""
    var one = List[Float32](length=1, fill=Float32(0.0))
    var ends = BcaEnds(alpha, ftz(Float32(1.0) - alpha), Float32(0.0), Interval(Float32(0.0), Float32(0.0)))
    if method == METHOD_BCA:
        ends = bca_interval(one, 1, alpha, z0p, ahat)
        if ends.interval.low != ends.interval.low:  # (degenerate data: NaN ends)
            return ends
    var low = _level_there(ctx, sorted_buf, total, ends.alpha_1)
    var high = _level_there(ctx, sorted_buf, total, ends.alpha_2)
    if method == METHOD_BASIC:
        ends.interval = Interval(basic_interval(high, 1, alpha, theta_hat).low, basic_interval(low, 1, alpha, theta_hat).high)
    else:
        ends.interval = Interval(low[0], high[0])
    return ends


def _download_f32_list(
    ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    """`_download_f32` copied straight into the List's storage (no staging
    buffer, no per-word append)."""
    var out = List[Float32](unsafe_uninit_length=n)
    _download_f32_into(ctx, buf, _list_f32_ptr(out), n)
    return out^


def _download_f32(
    ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): the copy
    # engine writes the list's own words. Gone: a pinned buffer per call and
    # one append per word into a growing list.
    return transfer_download_f32_list[_XFER_POOL](ctx, buf, n)


def _perm_observed(
    ctx: DeviceContext,
    mut dpool: DeviceBuffer[DType.float32],
    n_pooled: Int,
    n_x: Int,
    n_y: Int,
    statistic: Int,
) raises -> Float32:
    """The permutation test's observed statistic on the device
    (`perm_observed_chunks_kernel` / `perm_observed_fold_kernel`); one
    scalar comes home."""
    var chunks = chunk_count(n_pooled)
    var parts = ctx.enqueue_create_buffer[DType.float32](3 * max(chunks, 1))
    var stats = ctx.enqueue_create_buffer[DType.float32](2)
    comptime ck = perm_observed_chunks_kernel[PINNED_SUM_TPB]
    ctx.enqueue_function[ck](
        parts.unsafe_ptr(), dpool.unsafe_ptr(), stats.unsafe_ptr(),
        Int32(n_pooled), Int32(n_x), Int32(0),
        grid_dim=(max(chunks, 1), 1, 1), block_dim=(PINNED_SUM_TPB, 1, 1),
    )
    if statistic == STAT_DIFF_MEANS:
        comptime fk = perm_observed_fold_kernel[STAT_DIFF_MEANS]
        ctx.enqueue_function[fk](
            stats.unsafe_ptr(), parts.unsafe_ptr(), Int32(chunks), Int32(n_x),
            Int32(n_y), Int32(0), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
    else:
        comptime fm = perm_observed_fold_kernel[STAT_MEAN]
        ctx.enqueue_function[fm](
            stats.unsafe_ptr(), parts.unsafe_ptr(), Int32(chunks), Int32(n_x),
            Int32(n_y), Int32(0), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        if statistic == STAT_STD:
            ctx.enqueue_function[ck](
                parts.unsafe_ptr(), dpool.unsafe_ptr(), stats.unsafe_ptr(),
                Int32(n_pooled), Int32(n_x), Int32(1),
                grid_dim=(max(chunks, 1), 1, 1), block_dim=(PINNED_SUM_TPB, 1, 1),
            )
            ctx.enqueue_function[fm](
                stats.unsafe_ptr(), parts.unsafe_ptr(), Int32(chunks), Int32(n_x),
                Int32(n_y), Int32(1), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
    var h = _download_f32(ctx, stats, 2)
    _ = parts^
    _ = stats^
    return h[0]


def _download_i32(
    ctx: DeviceContext, buf: DeviceBuffer[DType.int32], n: Int
) raises -> List[Int32]:
    # core/transfer.mojo: the drawn row indices (`count` of them) straight
    # into the list's own words; from DOWNLOAD_STAGE_MIN words through the
    # pooled pinned int32 stages (lane fx-dup-next, 2026-11-19: millions of
    # indices went down in one copy into fresh pageable pages).
    return transfer_download_i32_list[_XFER_I32_POOL](ctx, buf, n)


# ===========================================================================
# THE LAUNCH DISPATCHES
#
# `stat` and `tpb` are both COMPTIME parameters of the kernels (the caller
# composes rather than passes a pointer; `statistics.mojo`'s header), so the
# runtime ids have to be resolved to comptime ones here. Two nested `if`
# ladders, written out rather than generated, because a reader auditing which
# arm ran should be able to see it.
#
# THIS IS CONTRIBUTING.md RULE 8'S SITE. Every arm below is a switch that
# selects a kernel, so every arm needs a named check that runs it with the
# switch set explicitly. `resample_check.mojo` enumerates them.
# ===========================================================================


def _launch_bootstrap_stat_at[
    tpb: Int
](
    ctx: DeviceContext,
    mut theta: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    key: UInt64,
    r_first: Int,
    n_replicates: Int,
    n: Int,
    n_rows: Int,
    n_features: Int,
    stat: Int,
) raises:
    if stat == STAT_MEAN:
        comptime kern = bootstrap_stat_kernel[STAT_MEAN, tpb]
        ctx.enqueue_function[kern](
            theta.unsafe_ptr(),
            x.unsafe_ptr(),
            key_lo(key),
            key_hi(key),
            Int32(r_first),
            Int32(n_replicates),
            Int32(n),
            Int32(n_rows),
            Int32(n_features),
            grid_dim=(n_replicates, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_STD:
        comptime kern2 = bootstrap_stat_kernel[STAT_STD, tpb]
        ctx.enqueue_function[kern2](
            theta.unsafe_ptr(),
            x.unsafe_ptr(),
            key_lo(key),
            key_hi(key),
            Int32(r_first),
            Int32(n_replicates),
            Int32(n),
            Int32(n_rows),
            Int32(n_features),
            grid_dim=(n_replicates, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_PEARSON:
        comptime kern3 = bootstrap_stat_kernel[STAT_PEARSON, tpb]
        ctx.enqueue_function[kern3](
            theta.unsafe_ptr(),
            x.unsafe_ptr(),
            key_lo(key),
            key_hi(key),
            Int32(r_first),
            Int32(n_replicates),
            Int32(n),
            Int32(n_rows),
            Int32(n_features),
            grid_dim=(n_replicates, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_DIFF_MEANS:
        comptime kern4 = bootstrap_stat_kernel[STAT_DIFF_MEANS, tpb]
        ctx.enqueue_function[kern4](
            theta.unsafe_ptr(),
            x.unsafe_ptr(),
            key_lo(key),
            key_hi(key),
            Int32(r_first),
            Int32(n_replicates),
            Int32(n),
            Int32(n_rows),
            Int32(n_features),
            grid_dim=(n_replicates, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    else:
        raise Error(
            "resample: statistic '"
            + stat_name(stat)
            + "' has no fold arm; the order statistics go through the sort"
            " path (bootstrap_order_statistic)"
        )
    # `[[mojo-buffer-freed-at-last-use]]`: a DeviceBuffer handed to a kernel
    # as a raw pointer is dead at `.unsafe_ptr()`. Keep a use past the
    # enqueue on both buffers.
    _ = theta.unsafe_ptr()
    _ = x.unsafe_ptr()


def _launch_bootstrap_stat(
    ctx: DeviceContext,
    mut theta: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    key: UInt64,
    r_first: Int,
    n_replicates: Int,
    n: Int,
    n_rows: Int,
    n_features: Int,
    stat: Int,
    tpb: Int,
) raises:
    """Resolve `tpb` to a comptime value. The three admitted widths all
    divide `PINNED_SUM_W = 256`, which `virtual_block_sum` requires and
    `comptime assert`s."""
    if tpb == 256:
        _launch_bootstrap_stat_at[256](
            ctx, theta, x, key, r_first, n_replicates, n, n_rows, n_features, stat
        )
    elif tpb == 128:
        _launch_bootstrap_stat_at[128](
            ctx, theta, x, key, r_first, n_replicates, n, n_rows, n_features, stat
        )
    elif tpb == 64:
        _launch_bootstrap_stat_at[64](
            ctx, theta, x, key, r_first, n_replicates, n, n_rows, n_features, stat
        )
    else:
        raise Error(
            "resample: threads-per-block must be 64, 128 or 256 (it must"
            " divide the pinned sum width "
            + String(PINNED_SUM_W)
            + "); got "
            + String(tpb)
        )


#: The default selects the first group's threshold by radix select at every
#: pooled length.
# TOMBSTONE: MOJOLEARN_PERM_COUNT_RANK (opt-in B arm keeping the counting-rank kernel, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_PERM_COUNT_RANK.patch; record in docs/TOMBSTONES.md.
def perm_uses_select(n_pooled: Int) -> Bool:
    return True


def _launch_perm_stat_at[
    tpb: Int
](
    ctx: DeviceContext,
    mut null_dist: DeviceBuffer[DType.float32],
    mut pooled: DeviceBuffer[DType.float32],
    key: UInt64,
    r_first: Int,
    n_replicates: Int,
    n_pooled: Int,
    n_x: Int,
    stat: Int,
    select: Bool,
    infinite: Bool = False,
) raises:
    """`infinite`: a quantile's pool holds an infinity (its own kernel, lane w793)."""
    if stat == STAT_DIFF_MEANS:
        if select:
            comptime kern = perm_select_stat_kernel[STAT_DIFF_MEANS, tpb]
            ctx.enqueue_function[kern](
                null_dist.unsafe_ptr(),
                pooled.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first),
                Int32(n_replicates),
                Int32(n_pooled),
                Int32(n_x),
                grid_dim=(n_replicates, 1, 1),
                block_dim=(tpb, 1, 1),
            )
        else:
            comptime kern = perm_stat_kernel[STAT_DIFF_MEANS, tpb]
            ctx.enqueue_function[kern](
                null_dist.unsafe_ptr(),
                pooled.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first),
                Int32(n_replicates),
                Int32(n_pooled),
                Int32(n_x),
                grid_dim=(n_replicates, 1, 1),
                block_dim=(tpb, 1, 1),
            )
    elif stat == STAT_MEAN:
        if select:
            comptime kern = perm_select_stat_kernel[STAT_MEAN, tpb]
            ctx.enqueue_function[kern](
                null_dist.unsafe_ptr(),
                pooled.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first),
                Int32(n_replicates),
                Int32(n_pooled),
                Int32(n_x),
                grid_dim=(n_replicates, 1, 1),
                block_dim=(tpb, 1, 1),
            )
        else:
            comptime kern = perm_stat_kernel[STAT_MEAN, tpb]
            ctx.enqueue_function[kern](
                null_dist.unsafe_ptr(),
                pooled.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first),
                Int32(n_replicates),
                Int32(n_pooled),
                Int32(n_x),
                grid_dim=(n_replicates, 1, 1),
                block_dim=(tpb, 1, 1),
            )
    elif stat == STAT_STD:
        if select:
            comptime kern = perm_select_stat_kernel[STAT_STD, tpb]
            ctx.enqueue_function[kern](
                null_dist.unsafe_ptr(),
                pooled.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first),
                Int32(n_replicates),
                Int32(n_pooled),
                Int32(n_x),
                grid_dim=(n_replicates, 1, 1),
                block_dim=(tpb, 1, 1),
            )
        else:
            comptime kern = perm_stat_kernel[STAT_STD, tpb]
            ctx.enqueue_function[kern](
                null_dist.unsafe_ptr(),
                pooled.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first),
                Int32(n_replicates),
                Int32(n_pooled),
                Int32(n_x),
                grid_dim=(n_replicates, 1, 1),
                block_dim=(tpb, 1, 1),
            )
    elif stat == STAT_QUANTILE and infinite:
        comptime ki = perm_select_stat_kernel[STAT_QUANTILE, tpb, ~UInt64(0), False, True]
        ctx.enqueue_function[ki](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), key_lo(key), key_hi(key), Int32(r_first),
            Int32(n_replicates), Int32(n_pooled), Int32(n_x),
            grid_dim=(n_replicates, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_QUANTILE:
        comptime kq = perm_select_stat_kernel[STAT_QUANTILE, tpb]
        ctx.enqueue_function[kq](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), key_lo(key), key_hi(key), Int32(r_first),
            Int32(n_replicates), Int32(n_pooled), Int32(n_x),
            grid_dim=(n_replicates, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_TRIMMED_MEAN:
        comptime kt = perm_select_stat_kernel[STAT_TRIMMED_MEAN, tpb]
        ctx.enqueue_function[kt](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), key_lo(key), key_hi(key), Int32(r_first),
            Int32(n_replicates), Int32(n_pooled), Int32(n_x),
            grid_dim=(n_replicates, 1, 1), block_dim=(tpb, 1, 1),
        )
    else:
        raise Error(perm_unpaired_refusal(stat))
    _ = null_dist.unsafe_ptr()
    _ = pooled.unsafe_ptr()


def _perm_order_pool(
    ctx: DeviceContext, mut pool: DeviceBuffer[DType.float32], n_pooled: Int, q_or_prop: Float32
) raises -> DeviceBuffer[DType.float32]:
    """The pool with its one sorted order and the order statistic's parameter
    behind it (`perm_order_words`), made on the device once a call (lane w777):
    what `quantile` and `trimmed_mean` read in place of a sort a replicate."""
    var words = ctx.enqueue_create_buffer[DType.float32](perm_order_words(n_pooled))
    var head = words.create_sub_buffer[DType.float32](0, n_pooled)
    ctx.enqueue_copy(dst_buf=head, src_buf=pool)
    var keys = ctx.enqueue_create_buffer[DType.uint64](n_pooled)
    var ids = ctx.enqueue_create_buffer[DType.uint32](n_pooled)
    var grid = (n_pooled + RESAMPLE_TPB - 1) // RESAMPLE_TPB
    ctx.enqueue_function[perm_order_keys_kernel](
        keys.unsafe_ptr(), words.unsafe_ptr(), Int32(n_pooled), grid_dim=(grid, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
    )
    device_sort_ids64(ctx, keys, n_pooled, ids)
    ctx.enqueue_function[perm_order_fill_kernel](
        words.unsafe_ptr(), ids.unsafe_ptr(), Int32(n_pooled), q_or_prop,
        grid_dim=(grid, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = head^
    _ = keys^
    _ = ids^
    return words^


def _perm_order_observed(
    ctx: DeviceContext, mut pool: DeviceBuffer[DType.float32], n_pooled: Int, n_x: Int, stat: Int, infinite: Bool
) raises -> Float32:
    """The observed order statistic: the null's own kernel on the split as it
    stands. A key mask of 0 makes every key equal, so the select falls to the
    positions and takes the first n_x."""
    var one = ctx.enqueue_create_buffer[DType.float32](1)
    if stat == STAT_QUANTILE and infinite:
        comptime ki = perm_select_stat_kernel[STAT_QUANTILE, RESAMPLE_TPB, UInt64(0), False, True]
        ctx.enqueue_function[ki](
            one.unsafe_ptr(), pool.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(1), Int32(n_pooled), Int32(n_x),
            grid_dim=(1, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
    elif stat == STAT_QUANTILE:
        comptime kq = perm_select_stat_kernel[STAT_QUANTILE, RESAMPLE_TPB, UInt64(0)]
        ctx.enqueue_function[kq](
            one.unsafe_ptr(), pool.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(1), Int32(n_pooled), Int32(n_x),
            grid_dim=(1, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
    else:
        comptime kt = perm_select_stat_kernel[STAT_TRIMMED_MEAN, RESAMPLE_TPB, UInt64(0)]
        ctx.enqueue_function[kt](
            one.unsafe_ptr(), pool.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(1), Int32(n_pooled), Int32(n_x),
            grid_dim=(1, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
    var got = _download_f32(ctx, one, 1)
    _ = one^
    return got[0]


def _launch_perm_stat(
    ctx: DeviceContext,
    mut null_dist: DeviceBuffer[DType.float32],
    mut pooled: DeviceBuffer[DType.float32],
    key: UInt64,
    r_first: Int,
    n_replicates: Int,
    n_pooled: Int,
    n_x: Int,
    stat: Int,
    tpb: Int,
    force_count: Bool = False,
    infinite: Bool = False,
) raises:
    """`force_count`: main's counting-rank kernel (a check's A arm; it holds
    only up to `PERM_MAX_POOLED`, above which the select kernel runs)."""
    var use = (
        perm_uses_select(n_pooled) and not force_count
    ) or n_pooled > PERM_MAX_POOLED
    if tpb == 256:
        _launch_perm_stat_at[256](
            ctx, null_dist, pooled, key, r_first, n_replicates, n_pooled, n_x, stat, use, infinite
        )
    elif tpb == 128:
        _launch_perm_stat_at[128](
            ctx, null_dist, pooled, key, r_first, n_replicates, n_pooled, n_x, stat, use, infinite
        )
    elif tpb == 64:
        _launch_perm_stat_at[64](
            ctx, null_dist, pooled, key, r_first, n_replicates, n_pooled, n_x, stat, use, infinite
        )
    else:
        raise Error(
            "permutation_test: threads-per-block must be 64, 128 or 256; got "
            + String(tpb)
        )


def _launch_perm_exact_at[
    tpb: Int
](
    ctx: DeviceContext,
    mut null_dist: DeviceBuffer[DType.float32],
    mut pooled: DeviceBuffer[DType.float32],
    n_partitions: Int,
    n_pooled: Int,
    n_x: Int,
    stat: Int,
    infinite: Bool,
) raises:
    """SciPy's exact null of permutation_type='independent' (lane w602, T2): one block per partition, the sampled
    null's own kernel with the enumeration as the membership's source (`perm_select_stat_kernel[..., exact=True]`,
    lane w602a: one statistic body; no key words, r_first 0). The statistic's refusal is `_launch_perm_stat_at`'s."""
    if stat == STAT_DIFF_MEANS:
        comptime kern = perm_select_stat_kernel[STAT_DIFF_MEANS, tpb, ~UInt64(0), True]
        ctx.enqueue_function[kern](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(n_partitions),
            Int32(n_pooled), Int32(n_x),
            grid_dim=(n_partitions, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_MEAN:
        comptime kern2 = perm_select_stat_kernel[STAT_MEAN, tpb, ~UInt64(0), True]
        ctx.enqueue_function[kern2](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(n_partitions),
            Int32(n_pooled), Int32(n_x),
            grid_dim=(n_partitions, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_STD:
        comptime kern3 = perm_select_stat_kernel[STAT_STD, tpb, ~UInt64(0), True]
        ctx.enqueue_function[kern3](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(n_partitions),
            Int32(n_pooled), Int32(n_x),
            grid_dim=(n_partitions, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_QUANTILE and infinite:
        comptime kern6 = perm_select_stat_kernel[STAT_QUANTILE, tpb, ~UInt64(0), True, True]
        ctx.enqueue_function[kern6](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(n_partitions),
            Int32(n_pooled), Int32(n_x),
            grid_dim=(n_partitions, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_QUANTILE:
        comptime kern4 = perm_select_stat_kernel[STAT_QUANTILE, tpb, ~UInt64(0), True]
        ctx.enqueue_function[kern4](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(n_partitions),
            Int32(n_pooled), Int32(n_x),
            grid_dim=(n_partitions, 1, 1), block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_TRIMMED_MEAN:
        comptime kern5 = perm_select_stat_kernel[STAT_TRIMMED_MEAN, tpb, ~UInt64(0), True]
        ctx.enqueue_function[kern5](
            null_dist.unsafe_ptr(), pooled.unsafe_ptr(), Int32(0), Int32(0), Int32(0), Int32(n_partitions),
            Int32(n_pooled), Int32(n_x),
            grid_dim=(n_partitions, 1, 1), block_dim=(tpb, 1, 1),
        )
    else:
        raise Error(perm_unpaired_refusal(stat))
    _ = null_dist.unsafe_ptr()
    _ = pooled.unsafe_ptr()


def _launch_perm_exact(
    ctx: DeviceContext,
    mut null_dist: DeviceBuffer[DType.float32],
    mut pooled: DeviceBuffer[DType.float32],
    n_partitions: Int,
    n_pooled: Int,
    n_x: Int,
    stat: Int,
    tpb: Int,
    infinite: Bool = False,
) raises:
    if tpb == 256:
        _launch_perm_exact_at[256](ctx, null_dist, pooled, n_partitions, n_pooled, n_x, stat, infinite)
    elif tpb == 128:
        _launch_perm_exact_at[128](ctx, null_dist, pooled, n_partitions, n_pooled, n_x, stat, infinite)
    elif tpb == 64:
        _launch_perm_exact_at[64](ctx, null_dist, pooled, n_partitions, n_pooled, n_x, stat, infinite)
    else:
        raise Error("permutation_test: threads-per-block must be 64, 128 or 256; got " + String(tpb))


def _launch_order_stat_at[
    tpb: Int, leave_out: Bool = False
](
    ctx: DeviceContext,
    mut theta: DeviceBuffer[DType.float32],
    mut sorted_vals: DeviceBuffer[DType.float32],
    n_replicates: Int,
    n: Int,
    q_or_prop: Float32,
    stat: Int,
) raises:
    """`leave_out` (lane w602a): the jackknife's view, `sorted_vals` ONE sorted sample of n + 1 values and block j
    its j-th value left out (`order_stat_kernel`'s `_segment_at`)."""
    if stat == STAT_QUANTILE:
        comptime kern = order_stat_kernel[STAT_QUANTILE, tpb, leave_out]
        ctx.enqueue_function[kern](
            theta.unsafe_ptr(),
            sorted_vals.unsafe_ptr(),
            Int32(n_replicates),
            Int32(n),
            q_or_prop,
            grid_dim=(n_replicates, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    else:
        comptime kern2 = order_stat_kernel[STAT_TRIMMED_MEAN, tpb, leave_out]
        ctx.enqueue_function[kern2](
            theta.unsafe_ptr(),
            sorted_vals.unsafe_ptr(),
            Int32(n_replicates),
            Int32(n),
            q_or_prop,
            grid_dim=(n_replicates, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    _ = theta.unsafe_ptr()
    _ = sorted_vals.unsafe_ptr()


def _launch_jackknife_at[
    tpb: Int
](
    ctx: DeviceContext,
    mut theta_i: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    stat: Int,
) raises:
    if stat == STAT_MEAN:
        comptime kern = jackknife_stat_kernel[STAT_MEAN, tpb]
        ctx.enqueue_function[kern](
            theta_i.unsafe_ptr(),
            x.unsafe_ptr(),
            Int32(n),
            Int32(n_features),
            grid_dim=(n, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_STD:
        comptime kern2 = jackknife_stat_kernel[STAT_STD, tpb]
        ctx.enqueue_function[kern2](
            theta_i.unsafe_ptr(),
            x.unsafe_ptr(),
            Int32(n),
            Int32(n_features),
            grid_dim=(n, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_DIFF_MEANS:
        comptime kern3 = jackknife_stat_kernel[STAT_DIFF_MEANS, tpb]
        ctx.enqueue_function[kern3](
            theta_i.unsafe_ptr(),
            x.unsafe_ptr(),
            Int32(n),
            Int32(n_features),
            grid_dim=(n, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    elif stat == STAT_PEARSON:
        # lane w602 (T2): BCa, SciPy's default method, for the paired correlation
        comptime kern4 = jackknife_stat_kernel[STAT_PEARSON, tpb]
        ctx.enqueue_function[kern4](
            theta_i.unsafe_ptr(),
            x.unsafe_ptr(),
            Int32(n),
            Int32(n_features),
            grid_dim=(n, 1, 1),
            block_dim=(tpb, 1, 1),
        )
    else:
        raise Error(
            "bootstrap: the jackknife of statistic '" + stat_name(stat) + "' reads the sorted sample "
            + "(_jackknife_order_device), not a fold arm"
        )
    _ = theta_i.unsafe_ptr()
    _ = x.unsafe_ptr()


def _jackknife_order_device[
    tpb: Int
](
    ctx: DeviceContext,
    mut theta_i: DeviceBuffer[DType.float32],
    mut dx: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    stat: Int,
    q_or_prop: Float32,
) raises:
    """The order statistics' leave-one-out values (lane w602, T2: BCa is SciPy's default method): column 0 flushed
    and sorted once on the device (`point_estimate_device`'s lines), then `order_stat_kernel`, the bootstrap's own
    quantile / trimmed-mean body, through its leave-one-out view (lane w602a: block j reads the sorted sample
    without its j-th value in place; the lane's n x (n - 1) rows buffer and their RESAMPLE_MAX_SORT_CELLS refusal are
    deleted, so the memory is the 3 n words below at every n). `theta_i[j]` is the statistic without the j-th
    smallest value; the host column (resample/host/resample_host.mojo `host_jackknife`) answers the same order. Paid
    only by method='BCa'. One sort, one launch of n blocks."""
    var m = n - 1
    if m < 1:
        raise Error("bootstrap: the jackknife needs at least 2 observations; got n=" + String(n))
    var col = ctx.enqueue_create_buffer[DType.float32](max(2 * n, 1))
    var sorted_col = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var cp = col.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[pe_map_kernel](
        cp, dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(n), Int32(n_features), cp, Int32(0),
        grid_dim=((n + 255) // 256, 1, 1), block_dim=(256, 1, 1),
    )
    var a_col = col.create_sub_buffer[DType.float32](0, n)
    _sort_segments(ctx, a_col, sorted_col, 1, n)
    ctx.synchronize()
    _launch_order_stat_at[tpb, True](ctx, theta_i, sorted_col, n, m, q_or_prop, stat)
    ctx.synchronize()
    _ = a_col^
    _ = col^
    _ = sorted_col^


def _launch_jackknife(
    ctx: DeviceContext,
    mut theta_i: DeviceBuffer[DType.float32],
    mut dx: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    stat: Int,
    q_or_prop: Float32,
    tpb: Int,
) raises:
    """The jackknife of any statistic at the launch's block width (lane w602, T2): the fold arms
    (`_launch_jackknife_at`) or the order statistics' sorted rows (`_jackknife_order_device`)."""
    if stat_needs_sort(stat):
        if tpb == 256:
            _jackknife_order_device[256](ctx, theta_i, dx, n, n_features, stat, q_or_prop)
        elif tpb == 128:
            _jackknife_order_device[128](ctx, theta_i, dx, n, n_features, stat, q_or_prop)
        else:
            _jackknife_order_device[64](ctx, theta_i, dx, n, n_features, stat, q_or_prop)
    elif tpb == 256:
        _launch_jackknife_at[256](ctx, theta_i, dx, n, n_features, stat)
    elif tpb == 128:
        _launch_jackknife_at[128](ctx, theta_i, dx, n, n_features, stat)
    else:
        _launch_jackknife_at[64](ctx, theta_i, dx, n, n_features, stat)


# ===========================================================================
# The host point estimate and the sorts
# ===========================================================================


def point_estimate_host(
    x: List[Float32], n: Int, n_features: Int, stat: Int, q_or_prop: Float32
) raises -> Float32:
    """`statistic(sample)` -- SciPy's `theta_hat`, which `method='basic'` and
    the BCa bias correction both read.

    HOST, over `host_tree_sum`, which is the SAME tree the device folds. Not
    a device launch because it is one statistic over one sample, and not an
    unpinned loop because `basic_interval` reflects the whole interval
    through it: a last bit here moves both endpoints.
    """
    var a = List[Float32]()
    var b = List[Float32]()
    for i in range(n):
        a.append(ftz(x[i * n_features]))
        if n_features > 1:
            b.append(ftz(x[i * n_features + 1]))
        else:
            b.append(Float32(0.0))

    if stat == STAT_MEAN:
        return _mean_of_sum(host_tree_sum(a, n), n)
    if stat == STAT_DIFF_MEANS:
        return ftz(
            _mean_of_sum(host_tree_sum(a, n), n)
            - _mean_of_sum(host_tree_sum(b, n), n)
        )
    if stat == STAT_STD:
        var m = _mean_of_sum(host_tree_sum(a, n), n)
        var sq = List[Float32]()
        for i in range(n):
            var d = ftz(a[i] - m)
            sq.append(ftz(identical_mul(d, d)))
        return ftz(
            identical_sqrt(
                ftz(identical_div(host_tree_sum(sq, n), Float32(n - 1)))
            )
        )
    if stat == STAT_PEARSON:
        var mx = _mean_of_sum(host_tree_sum(a, n), n)
        var my = _mean_of_sum(host_tree_sum(b, n), n)
        # a constant column is SciPy's NaN, the canonical word in every mode (lane w602a); every interval method
        # carries it
        var seen_a = Int32(0)
        var seen_b = Int32(0)
        var da = host_pair_deviations(a, n, mx, -1, seen_a)
        var db = host_pair_deviations(b, n, my, -1, seen_b)
        return canonicalize_nan(pair_correlation(
            host_tree_sum(host_products(da, db, n), n),
            pair_spread(seen_a, host_tree_sum(host_products(da, da, n), n)),
            pair_spread(seen_b, host_tree_sum(host_products(db, db, n), n)),
        ))

    # The two order arms, over the ONE host stable sort this lane has
    # (`statistics.mojo::host_sort_stable`, keyed by
    # `core/segmented_sort.mojo::float_to_sortable` -- the same twiddle the
    # device radix passes use).
    var s = host_sort_stable(a, 0, n)
    if stat == STAT_QUANTILE:
        return quantile_of_sorted_host(s, 0, n, q_or_prop)
    var k = trim_count(n, q_or_prop)
    var kept = n - 2 * k
    if kept < 1:
        raise Error(
            "bootstrap: trimmed_mean's proportiontocut leaves "
            + String(kept)
            + " observations of "
            + String(n)
            + "; scipy.stats.trim_mean cuts int(n * proportiontocut) from"
            " EACH end, so the proportion must be below 0.5"
        )
    var keptv = List[Float32]()
    for i in range(kept):
        keptv.append(s[k + i])
    return _mean_of_sum(host_tree_sum(keptv, kept), kept)


def point_estimate_device(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], n: Int, n_features: Int, stat: Int, q_or_prop: Float32,
) raises -> Float32:
    """`point_estimate_host`'s value with the sample on the device (lane
    cgr5-owed2): the folds are `resample/device_post.mojo`'s chunk trees and
    chunk chain (`host_tree_sum`'s words), the order arms the device sort;
    only the sums (or the two quantile cells) come back. The scalar
    finishing lines are `point_estimate_host`'s."""
    if stat == STAT_MEAN or stat == STAT_DIFF_MEANS:
        var s2 = device_point_moments(ctx, dx, n, n_features, 0)
        if stat == STAT_MEAN:
            return _mean_of_sum(s2[0], n)
        return ftz(_mean_of_sum(s2[0], n) - _mean_of_sum(s2[1], n))
    if stat == STAT_STD:
        var s3 = device_point_moments(ctx, dx, n, n_features, 1)
        return ftz(identical_sqrt(ftz(identical_div(s3[2], Float32(n - 1)))))
    if stat == STAT_PEARSON:
        var whole = ctx.enqueue_create_buffer[DType.float32](1)
        comptime point = pearson_point_kernel[RESAMPLE_TPB]
        ctx.enqueue_function[point](
            whole.unsafe_ptr(), dx.unsafe_ptr(), Int32(n), Int32(n_features),
            grid_dim=(1, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
        var got = _download_f32(ctx, whole, 1)
        _ = whole^
        return got[0]
    # the order arms: column 0 flushed, sorted on the device (the replicates' sort)
    var col = ctx.enqueue_create_buffer[DType.float32](max(2 * n, 1))
    var sorted_col = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var cp = col.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[pe_map_kernel](
        cp, dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(n), Int32(n_features), cp, Int32(0),
        grid_dim=((n + 255) // 256, 1, 1), block_dim=(256, 1, 1),
    )
    var a_col = col.create_sub_buffer[DType.float32](0, n)
    _sort_segments(ctx, a_col, sorted_col, 1, n)
    var result: Float32
    if stat == STAT_QUANTILE:
        if n == 1:
            result = _download_f32(ctx, sorted_col, 1)[0]
        else:
            var h = quantile_position(n, q_or_prop)
            var lo = quantile_lower_index(h, n)
            var hi = min(lo + 1, n - 1)
            var cells = _download_f32(ctx, sorted_col.create_sub_buffer[DType.float32](lo, hi - lo + 1), hi - lo + 1)
            result = quantile_interpolate(cells[0], cells[hi - lo], ftz(h - Float32(lo)))
    else:
        var k = trim_count(n, q_or_prop)
        var kept = n - 2 * k
        if kept < 1:
            raise Error(
                "bootstrap: trimmed_mean's proportiontocut leaves "
                + String(kept)
                + " observations of "
                + String(n)
                + "; scipy.stats.trim_mean cuts int(n * proportiontocut) from"
                " EACH end, so the proportion must be below 0.5"
            )
        var part = ctx.enqueue_create_buffer[DType.float32](max(chunk_count(kept), 1))
        var one = ctx.enqueue_create_buffer[DType.float32](1)
        device_tree_sum_into(
            ctx, one.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            sorted_col.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(k), kept, part,
        )
        result = _mean_of_sum(_download_f32(ctx, one, 1)[0], kept)
        _ = part^
        _ = one^
    _ = a_col^
    _ = col^
    _ = sorted_col^
    return result


def _sort_segments(
    ctx: DeviceContext,
    mut src: DeviceBuffer[DType.float32],
    mut dst: DeviceBuffer[DType.float32],
    n_segments: Int,
    seg_size: Int,
) raises:
    """`core/segmented_sort.mojo::segmented_sort_keys_f32` with its four
    scratch buffers allocated here, which is CUB's contract too (the caller
    supplies every temporary).

    THE ORDER THIS SORT PRODUCES IS THE ORDER THIS LANE PINS, and it is worth
    naming because the sort is where a tie stops being invisible. The keys
    are `cub::NumericTraits<float>::TwiddleIn` of the float32 bits, so `-0.0`
    (key `0x7FFFFFFF`) sorts strictly BELOW `+0.0` (key `0x80000000`) even
    though they compare equal as floats, and the LSD radix is STABLE (its own
    `seg_reorder_one_bit_kernel` docstring states and relies on it), so
    bitwise-equal values come out in ascending replicate order. The full
    total order is therefore `(twiddle_in(theta_r), r)`.

    STATED HONESTLY: the replicate index half of that order is NOT OBSERVABLE
    in this lane's output. The interval reads VALUES at ranks, and two
    bitwise-equal values are the same bits whichever order they are in, so a
    stability defect could not move an endpoint. What IS observable, and is
    gated, is the zero half -- an endpoint can be `-0.0` or `+0.0` and those
    are different bits. `check_percentile_interval` asserts the zero
    ordering on a planted distribution and REPORTS the stability against a
    host stable sort rather than claiming a gate it cannot have.
    """
    var total = n_segments * seg_size
    var blocks_wide = ceildiv(seg_size, SORT_BLOCK)
    var work_a = ctx.enqueue_create_buffer[DType.uint32](total)
    var work_b = ctx.enqueue_create_buffer[DType.uint32](total)
    var offsets = ctx.enqueue_create_buffer[DType.int32](total)
    var block_sums = ctx.enqueue_create_buffer[DType.int32](
        n_segments * blocks_wide
    )
    ctx.synchronize()
    segmented_sort_keys_f32(
        ctx,
        n_segments,
        seg_size,
        src,
        dst,
        work_a,
        work_b,
        offsets,
        block_sums,
    )
    ctx.synchronize()
    _ = work_a^
    _ = work_b^
    _ = offsets^
    _ = block_sums^


# ===========================================================================
# ENTRY POINT 1: bootstrap
# ===========================================================================


def _resample_plan(plan: Optional[DevicePlan]) raises -> DevicePlan:
    """The device plan an entry runs under: the value its binding entry read
    once (`device_plan_current()`), or one device for a direct caller that
    passes none (checks, the speed bench, `resample_main`). The owner loops
    and their dispatchers live in `resample/multi_gpu.mojo`; nothing in this
    file reads the thread-scoped plan."""
    if plan:
        return plan.value().copy()
    return plan_for_single()


def _launch_boot_select_at[
    tpb: Int
](
    ctx: DeviceContext,
    mut theta: DeviceBuffer[DType.float32],
    mut dx: DeviceBuffer[DType.float32],
    key: UInt64,
    r_first: Int,
    n_resamples: Int,
    n: Int,
    n_features: Int,
    q: Float32,
) raises:
    """K12: `boot_quantile_select_kernel`, one block per replicate."""
    comptime kern = boot_quantile_select_kernel[tpb]
    ctx.enqueue_function[kern](
        theta.unsafe_ptr(),
        dx.unsafe_ptr(),
        key_lo(key),
        key_hi(key),
        Int32(r_first),
        Int32(n_resamples),
        Int32(n),
        Int32(n),
        Int32(n_features),
        Int32(0),
        q,
        grid_dim=(n_resamples, 1, 1),
        block_dim=(tpb, 1, 1),
    )
    _ = theta.unsafe_ptr()
    _ = dx.unsafe_ptr()


def _bootstrap_theta(
    ctx: DeviceContext,
    mut theta: DeviceBuffer[DType.float32],
    mut dx: DeviceBuffer[DType.float32],
    key: UInt64,
    r_first: Int,
    n_resamples: Int,
    n: Int,
    n_features: Int,
    statistic: Int,
    q_or_prop: Float32,
    tpb: Int,
    map_tpb: Int,
    batch: Int = 0,
) raises:
    """Replicates `[r_first, r_first + n_resamples)` into `theta`. Every
    replicate is a pure function of its global index and the sample
    (DEVIATION 1690(b), the r_first batch-invariance handle).

    BATCH (lane w602a, T2; SciPy's `batch`, the resamples processed per call
    of the statistic, a memory bound): the order statistics' sort path is the
    one that materialises the replicates (n words each, twice: drawn and
    sorted), so it runs in chunks of at most `batch` replicates (0: SciPy's
    None) and never more than RESAMPLE_MAX_SORT_CELLS // n, each chunk its
    own launches into its slice of `theta` at `r_first + done`: a PURE SPLIT
    of independent replicates, so the bits are the one-launch bits at every
    batch (a replicate's draws, sort and fold read only its global index).
    The fold statistics and the bisection quantile materialise nothing (one
    block a replicate, O(1) words each), so they need no chunk at any batch.
    The memory of a chunk: 2 * per * n float32 words."""
    # K12 (IDENTICAL): the quantile by bisection on the draws' sorting keys,
    # one block per replicate, nothing materialized or sorted
    # (resample/order_select.mojo; the same words as the sort path)
    comptime if IDN_BOOT_SELECT:
        if statistic == STAT_QUANTILE:
            if tpb == 256:
                _launch_boot_select_at[256](ctx, theta, dx, key, r_first, n_resamples, n, n_features, q_or_prop)
            elif tpb == 128:
                _launch_boot_select_at[128](ctx, theta, dx, key, r_first, n_resamples, n, n_features, q_or_prop)
            elif tpb == 64:
                _launch_boot_select_at[64](ctx, theta, dx, key, r_first, n_resamples, n, n_features, q_or_prop)
            else:
                raise Error(
                    "bootstrap: threads-per-block must be 64, 128 or 256; got "
                    + String(tpb)
                )
            ctx.synchronize()
            return
    if stat_needs_sort(statistic):
        var per = max(RESAMPLE_MAX_SORT_CELLS // max(n, 1), 1)
        if batch > 0 and batch < per:
            per = batch
        if per > n_resamples:
            per = n_resamples
        var cap = per * n
        var vals = ctx.enqueue_create_buffer[DType.float32](max(cap, 1))
        var svals = ctx.enqueue_create_buffer[DType.float32](max(cap, 1))
        ctx.synchronize()
        var done = 0
        while done < n_resamples:  # driver-loop: over replicate chunks (the memory bound), a few launches each
            var cnt = min(per, n_resamples - done)
            var cells = cnt * n
            var part = theta.create_sub_buffer[DType.float32](done, cnt)
            ctx.enqueue_function[materialize_resample_kernel](
                vals.unsafe_ptr(),
                dx.unsafe_ptr(),
                key_lo(key),
                key_hi(key),
                Int32(r_first + done),
                Int32(cnt),
                Int32(n),
                Int32(n),
                Int32(n_features),
                Int32(0),
                grid_dim=(ceildiv(cells, map_tpb), 1, 1),
                block_dim=(map_tpb, 1, 1),
            )
            _ = vals.unsafe_ptr()
            _ = dx.unsafe_ptr()
            ctx.synchronize()
            _sort_segments(ctx, vals, svals, cnt, n)
            if tpb == 256:
                _launch_order_stat_at[256](
                    ctx, part, svals, cnt, n, q_or_prop, statistic
                )
            elif tpb == 128:
                _launch_order_stat_at[128](
                    ctx, part, svals, cnt, n, q_or_prop, statistic
                )
            elif tpb == 64:
                _launch_order_stat_at[64](
                    ctx, part, svals, cnt, n, q_or_prop, statistic
                )
            else:
                raise Error(
                    "bootstrap: threads-per-block must be 64, 128 or 256; got "
                    + String(tpb)
                )
            ctx.synchronize()
            _ = part^
            done += cnt
        _ = vals^
        _ = svals^
    else:
        # TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_ONE_FOLD (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1; code
        # recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_ONE_FOLD.patch.
        _launch_bootstrap_stat(
            ctx,
            theta,
            dx,
            key,
            r_first,
            n_resamples,
            n,
            n,
            n_features,
            statistic,
            tpb,
        )
        ctx.synchronize()


def _mc_partials[
    f_id: Int
](
    ctx: DeviceContext,
    mut partials: DeviceBuffer[DType.float32],
    mut dlower: DeviceBuffer[DType.float32],
    mut dspan: DeviceBuffer[DType.float32],
    key: UInt64,
    i_first: Int,
    n_samples: Int,
    n_chunks: Int,
    blocks: Int,
    tpb: Int,
) raises:
    if tpb == 256:
        _launch_mc_at[f_id, 256](
            ctx, partials, dlower, dspan, key, i_first, n_samples, n_chunks, blocks
        )
    elif tpb == 128:
        _launch_mc_at[f_id, 128](
            ctx, partials, dlower, dspan, key, i_first, n_samples, n_chunks, blocks
        )
    elif tpb == 64:
        _launch_mc_at[f_id, 64](
            ctx, partials, dlower, dspan, key, i_first, n_samples, n_chunks, blocks
        )
    else:
        raise Error(
            "monte_carlo_integrate: threads-per-block must be 64, 128 or 256;"
            " got " + String(tpb)
        )

def bootstrap_host(
    x: List[Float32],
    n: Int,
    n_features: Int,
    statistic: Int,
    n_resamples: Int,
    seed: UInt64,
    method: Int,
    confidence_level: Float32 = Float32(0.95),
    alternative: Int = ALT_TWO_SIDED,
    q_or_prop: Float32 = Float32(0.5),
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    with_bca_diagnostics: Bool = False,
    map_tpb: Int = RESAMPLE_MAP_TPB,
    plan: Optional[DevicePlan] = None,
) raises -> BootstrapResult:
    """`bootstrap_host_into` over a List sample, the distribution returned as a
    List (the checks, the speed driver and `resample_main` read it). The
    refusals and the bits are `bootstrap_host_into`'s."""
    var dist = List[Float32](length=max(n_resamples, 0), fill=Float32(0.0))
    var r = bootstrap_host_into(
        _list_f32_ptr(x), len(x), n, n_features, statistic, n_resamples, seed, method,
        _list_f32_ptr(dist), confidence_level, alternative, q_or_prop, r_first,
        tpb, with_bca_diagnostics, map_tpb, plan,
    )
    r.distribution = dist^
    return r^


def bootstrap_host_into(
    xp: ResampleF32Ptr,
    x_words: Int,
    n: Int,
    n_features: Int,
    statistic: Int,
    n_resamples: Int,
    seed: UInt64,
    method: Int,
    dist_out: ResampleF32Ptr,
    confidence_level: Float32 = Float32(0.95),
    alternative: Int = ALT_TWO_SIDED,
    q_or_prop: Float32 = Float32(0.5),
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    with_bca_diagnostics: Bool = False,
    map_tpb: Int = RESAMPLE_MAP_TPB,
    plan: Optional[DevicePlan] = None,
    x_slot: Int = -1,
    prior_at: Int = 0,
    n_prior: Int = 0,
    batch: Int = 0,
    sorted_there: Int = 0,
) raises -> BootstrapResult:
    """`scipy.stats.bootstrap((x,), statistic, n_resamples=..., rng=seed,
    method=..., confidence_level=..., alternative=..., batch=...)`, one shot.

    BATCH (lane w602a, T2): SciPy's memory bound, 0 for None: the replicates
    the sort path materialises at once (`_bootstrap_theta`); the answer and
    its bits do not depend on it.

    BOOTSTRAP_RESULT (lane w602, T2; SciPy's `bootstrap_result`): `n_prior`
    float32 words at `prior_at` are a previous bootstrap distribution; they
    are the first `n_prior` values of this call's distribution and the
    `n_resamples` new replicates follow them (SciPy's concatenation), so the
    interval, the standard error and the BCa bias read all `n_prior +
    n_resamples` values; `n_resamples` may then be 0 (the interval re-read
    without resampling). `dist_out` holds `n_prior + n_resamples` slots.
    `n_prior = 0` is the call as before, instruction for instruction.

    `x` is row major, `n x n_features`. The resample draws a ROW, so a
    two-column sample keeps its pairing -- SciPy's `paired=True` -- which is
    what `pearson` and `diff_means` need and what "1-D or 2-D sample" means
    here.

    `r_first` IS THE BATCH-INVARIANCE HANDLE and it is part of the public
    surface, not a test hook: a caller who wants replicates 10000..99999 of a
    run whose first 10000 they already have passes `r_first=10000`, and the
    answers are bit-identical to the corresponding slice of the whole run.
    SciPy's equivalent -- passing `bootstrap_result` back in -- CONTINUES a
    stream and therefore cannot make that promise.

    POINTER FORM (lane ne2-b-rounds, N078): the sample is read in place at
    `xp` (`x_words` float32 words, at least n * n_features) and its n *
    n_features words are uploaded straight from it; the replicate
    distribution is downloaded straight into `dist_out` (n_resamples
    float32 slots), so the returned `distribution` is EMPTY.
    The sorted distribution comes back once into the returned List the
    interval reads. The same words reach the same kernels as before.

    RESIDENT FORM (lane gd-rf-resample, 2026-11-25): `x_slot >= 0` is the
    slot of the resample store (resample/resample_store.mojo) holding the
    caller's n * n_features words, kept there once by a `resident()` scope;
    the kernels read it in place and nothing is uploaded. The host words at
    `xp` are still the refusal checks' and the multi-device split's source.

    ON THE DEVICE (lane w1280): `sorted_there` not 0 says that the sample at
    `xp` (in `x_slot` too), the prior and `dist_out` are device memory, and is
    itself the device address the sorted distribution is left at: both
    distributions stay there, the returned lists are empty, and what comes
    home are the numbers the interval, the error and the estimate are made
    of. One device, whatever the plan.
    """
    var there = sorted_there != 0
    # lane w602: n_resamples 0 re-reads a given distribution (n_prior > 0); every other count is the map's
    if n_resamples != 0 or n_prior <= 0:
        validate_positions(n_resamples, n)
    if r_first < 0:
        raise Error(
            "bootstrap: r_first must be non-negative; got " + String(r_first)
        )
    if n_resamples > 0:
        validate_positions(r_first + n_resamples, n)
    var total = n_prior + n_resamples
    if n_features < stat_columns_needed(statistic):
        raise Error(
            "bootstrap: statistic '"
            + stat_name(statistic)
            + "' reads "
            + String(stat_columns_needed(statistic))
            + " column(s) of the sample and n_features is "
            + String(n_features)
        )
    if statistic == STAT_STD and n < 2:
        raise Error(
            "bootstrap: statistic 'std' is the sample standard deviation (ddof=1) and needs"
            " at least 2 observations; got n=" + String(n)
        )
    if x_words < n * n_features:
        raise Error(
            "bootstrap: the sample holds "
            + String(x_words)
            + " values but n * n_features is "
            + String(n * n_features)
        )
    if there:
        var first = rows_held(Int(xp), n * n_features).first
        if first < n * n_features:
            raise Error("bootstrap: the sample contains NaN or infinity at position " + String(first)
                        + "; every value of the sample must be finite.")
    for i in range(0 if there else n * n_features):
        var v = xp[unsafe_offset=i]
        if v != v or v > Float32(3.4e38) or v < Float32(-3.4e38):
            raise Error(
                "bootstrap: the sample contains NaN or infinity at position "
                + String(i)
                + "; every value of the sample must be finite."
            )
    if confidence_level <= Float32(0.0) or confidence_level >= Float32(1.0):
        raise Error(
            "bootstrap: confidence_level must be in (0, 1); got "
            + String(confidence_level)
        )
    if method == METHOD_BCA:
        bca_validate(statistic, n)
    if stat_needs_sort(statistic):
        # (the replicates are sorted in chunks, one replicate at the least: `_bootstrap_theta`)
        if statistic == STAT_QUANTILE:
            if q_or_prop < Float32(0.0) or q_or_prop > Float32(1.0):
                raise Error(
                    "bootstrap: statistic 'quantile' needs q in [0, 1]; got "
                    + String(q_or_prop)
                )
        else:
            if q_or_prop < Float32(0.0) or q_or_prop >= Float32(0.5):
                raise Error(
                    "bootstrap: statistic 'trimmed_mean' needs"
                    " proportiontocut in [0, 0.5); got "
                    + String(q_or_prop)
                )

    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "resample bootstrap: n="
        + String(n)
        + " d="
        + String(n_features)
        + " statistic="
        + stat_name(statistic)
        + " n_resamples="
        + String(n_resamples)
        + " r_first="
        + String(r_first)
        + " method="
        + String(method)
        + " confidence_level="
        + String(confidence_level)
    )

    var key = resample_key(seed, RESAMPLE_KIND_BOOTSTRAP)
    var key_words: List[Int32] = [key_lo(key), key_hi(key)]
    trace.record_list_i32("resample.key", key_words)

    # x_slot >= 0 (a resident() scope): the store's copy of the caller's
    # sample, read in place; else the one upload (`_resample_input`).
    var dx = _resample_input(ctx, xp, n * n_features, x_slot)
    # lane w602: `total` = the given distribution (bootstrap_result, first) + the new replicates
    var theta = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.synchronize()
    if n_prior > 0:
        var head = theta.create_sub_buffer[DType.float32](0, n_prior)
        _prior_in(ctx, head, prior_at, n_prior, there)
        _ = head^

    # The index map, recorded on a bounded window so the card stays a fixed
    # size whatever `n_resamples` is (rule 3 of core/identity_trace.mojo:
    # hash the logical buffer, and here the logical buffer is the WINDOW the
    # card is defined over). No new replicate (a re-read of bootstrap_result):
    # no map.
    var win_r = 4 if n_resamples > 4 else n_resamples
    var win_i = 32 if n > 32 else n
    var idx_buf = ctx.enqueue_create_buffer[DType.int32](max(win_r * win_i, 1))
    ctx.synchronize()
    if win_r > 0:
        ctx.enqueue_function[bootstrap_index_kernel](
            idx_buf.unsafe_ptr(),
            key_lo(key),
            key_hi(key),
            Int32(r_first),
            Int32(win_r),
            Int32(n),
            Int32(win_i),
            grid_dim=(ceildiv(win_r * win_i, map_tpb), 1, 1),
            block_dim=(map_tpb, 1, 1),
        )
        _ = idx_buf.unsafe_ptr()
        ctx.synchronize()
        trace.record_device(ctx, "resample.index_map", idx_buf, win_r * win_i)

    var dplan = _resample_plan(plan)
    var owners = 1 if there else resample_device_count(dplan)
    if n_resamples > 0 and n_prior > 0:
        var tail = theta.create_sub_buffer[DType.float32](n_prior, n_resamples)
        bootstrap_theta_dispatch(
            dplan, owners, ctx, tail, dx, xp, n * n_features, key, r_first,
            n_resamples, n, n_features, statistic, q_or_prop, tpb, map_tpb, batch,
        )
        _ = tail^
    elif n_resamples > 0:
        bootstrap_theta_dispatch(
            dplan, owners, ctx, theta, dx, xp, n * n_features, key, r_first,
            n_resamples, n, n_features, statistic, q_or_prop, tpb, map_tpb, batch,
        )
    trace.record_device(ctx, "resample.theta", theta, total)
    _answer_f32(ctx, theta, dist_out, total, there)

    var sorted_buf = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.synchronize()
    # TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_RANK_SORT (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1; code
    # recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_RANK_SORT.patch.
    _sort_segments(ctx, theta, sorted_buf, 1, total)
    trace.record_device(ctx, "resample.sorted", sorted_buf, total)
    var sorted_dist = List[Float32]()
    if there:
        _answer_f32(ctx, sorted_buf, ResampleF32Ptr(unsafe_from_address=sorted_there), total, True)
    else:
        sorted_dist = _download_f32_list(ctx, sorted_buf, total)

    var theta_hat = point_estimate_device(ctx, dx, n, n_features, statistic, q_or_prop)
    trace.record_scalar_f32("resample.point", theta_hat)

    # BCa (DEVIATION 1699, closed by 5410) needs the bias percentile and the
    # jackknife BEFORE the interval; the diagnostics record the same values
    # below, where they always were on the card. 'percentile' and 'basic'
    # compute neither (need_jack False: no count, no jackknife launch).
    var need_jack = with_bca_diagnostics or method == METHOD_BCA
    var jack = ctx.enqueue_create_buffer[DType.float32](n if need_jack else 1)
    var z0p = Float32(0.0)
    var ahat = Float32(0.0)
    if need_jack:
        # the bias percentile's counts and the jackknife moments on the
        # device (resample/device_post.mojo)
        var cz = device_counts(ctx, sorted_buf, total, theta_hat, theta_hat, 1)
        z0p = bca_bias_of_counts(cz[0], cz[1], total)
        ctx.synchronize()
        # lane w602: every statistic's jackknife (the fold arms, or the order statistics' sorted rows)
        _launch_jackknife(ctx, jack, dx, n, n_features, statistic, q_or_prop, tpb)
        var mom = device_bca_moments(ctx, jack, n)
        ahat = bca_accel_of(mom.num, mom.den)

    var alpha = alpha_for(confidence_level, alternative)
    var interval: Interval
    var lvl_lo = alpha
    var lvl_hi = ftz(Float32(1.0) - alpha)
    if there:
        var ends = _interval_there(ctx, sorted_buf, total, method, alpha, theta_hat, z0p, ahat)
        interval = ends.interval
        lvl_lo = ends.alpha_1
        lvl_hi = ends.alpha_2
    elif method == METHOD_BASIC:
        interval = basic_interval(sorted_dist, total, alpha, theta_hat)
    elif method == METHOD_BCA:
        var ends = bca_interval(sorted_dist, total, alpha, z0p, ahat)
        interval = ends.interval
        lvl_lo = ends.alpha_1
        lvl_hi = ends.alpha_2
    else:
        interval = percentile_interval(sorted_dist, total, alpha)
    interval = narrow_for_alternative(interval, alternative)

    # The two order-statistic POSITIONS the interval read, recorded because a
    # cross-vendor difference in an endpoint is either a different position
    # or a different value at the same position, and those have different
    # causes and different fixes.
    # (lane w602a: a NaN level, the degenerate BCa answer, is position -1, never an Int of a NaN)
    var pos_lo = order_position(total, lvl_lo)
    var pos_hi = order_position(total, lvl_hi)
    var pos_words: List[Int32] = [Int32(pos_lo), Int32(pos_hi)]
    trace.record_list_i32("resample.order_pos", pos_words)

    var se = device_standard_error(ctx, theta, total)
    trace.record_scalar_f32("resample.se", se)
    var ends: List[Float32] = [interval.low, interval.high]
    trace.record_list_f32("resample.interval", ends)
    if method == METHOD_BCA:
        var levels: List[Float32] = [lvl_lo, lvl_hi]
        trace.record_list_f32("resample.bca.levels", levels)

    if with_bca_diagnostics:
        # DEVIATION 1699's diagnostics: the bias percentile, the jackknife
        # and the acceleration, recorded for every statistic with an arm.
        trace.record_scalar_f32("resample.bca.z0p", z0p)
        trace.record_device(ctx, "resample.jackknife", jack, n)
        trace.record_scalar_f32("resample.bca.ahat", ahat)
    _ = jack^

    _ = dx^
    _ = idx_buf^
    _ = theta^
    _ = sorted_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return BootstrapResult(
        theta_hat, List[Float32](), sorted_dist^, se, interval, pos_lo, pos_hi
    )


def bootstrap_unpaired_host(
    x: List[Float32],
    n_x: Int,
    y: List[Float32],
    n_y: Int,
    n_resamples: Int,
    seed: UInt64,
    method: Int,
    confidence_level: Float32 = Float32(0.95),
    alternative: Int = ALT_TWO_SIDED,
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
) raises -> BootstrapResult:
    """`bootstrap_unpaired_host_into` over List samples, the distribution
    returned as a List. The refusals and the bits are the pointer form's."""
    var dist = List[Float32](length=max(n_resamples, 0), fill=Float32(0.0))
    var r = bootstrap_unpaired_host_into(
        _list_f32_ptr(x), len(x), n_x, _list_f32_ptr(y), len(y), n_y,
        n_resamples, seed, method, _list_f32_ptr(dist), confidence_level,
        alternative, r_first, tpb,
    )
    r.distribution = dist^
    return r^


def _bootstrap_redrawn_pearson(
    xp: ResampleF32Ptr, yp: ResampleF32Ptr, n: Int, n_y: Int, n_resamples: Int, key: UInt64, method: Int,
    dist_out: ResampleF32Ptr, confidence_level: Float32, alternative: Int, r_first: Int, x_slot: Int, y_slot: Int,
    prior_at: Int, n_prior: Int, sorted_there: Int = 0,
) raises -> BootstrapResult:
    """`bootstrap_unpaired_host_into` of `pearson` (its caller refused what it refuses): one pool x ++ y, a block a
    replicate that draws each sample by itself (`perm_samples_pearson_kernel`, PERM_SRC_REDRAWN), the point estimate the
    same kernel over the samples as they stand."""
    redrawn_pairs_validate(n, n_y, r_first + n_resamples if n_resamples > 0 else 0, method == METHOD_BCA)
    var total = n_prior + n_resamples
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var pool = _resample_pooled(ctx, xp, n, x_slot, yp, n, y_slot)
    var theta = ctx.enqueue_create_buffer[DType.float32](total)
    var one = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.synchronize()
    if n_prior > 0:
        var head = theta.create_sub_buffer[DType.float32](0, n_prior)
        _prior_in(ctx, head, prior_at, n_prior, sorted_there != 0)
        _ = head^
    if n_resamples > 0:
        var tail = theta.create_sub_buffer[DType.float32](n_prior, n_resamples)
        _launch_arranged_pearson[PERM_SRC_REDRAWN](ctx, tail, pool, key, r_first, n_resamples, n)
        ctx.synchronize()
        _ = tail^
    _launch_arranged_pearson[PERM_SRC_STANDS](ctx, one, pool, key, 0, 1, n)
    var theta_hat = _download_f32(ctx, one, 1)[0]
    _answer_f32(ctx, theta, dist_out, total, sorted_there != 0)
    var sorted_buf = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.synchronize()
    _sort_segments(ctx, theta, sorted_buf, 1, total)
    var alpha = alpha_for(confidence_level, alternative)
    var sorted_dist = List[Float32]()
    var interval: Interval
    if sorted_there != 0:
        _answer_f32(ctx, sorted_buf, ResampleF32Ptr(unsafe_from_address=sorted_there), total, True)
        interval = _interval_there(ctx, sorted_buf, total, method, alpha, theta_hat, Float32(0.0), Float32(0.0)).interval
    else:
        sorted_dist = _download_f32_list(ctx, sorted_buf, total)
        interval = basic_interval(sorted_dist, total, alpha, theta_hat) if method == METHOD_BASIC else percentile_interval(
            sorted_dist, total, alpha)
    interval = narrow_for_alternative(interval, alternative)
    var se = device_standard_error(ctx, theta, total)
    _ = pool^
    _ = theta^
    _ = one^
    _ = sorted_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return BootstrapResult(
        theta_hat, List[Float32](), sorted_dist^, se, interval, order_position(total, alpha),
        order_position(total, ftz(Float32(1.0) - alpha))
    )


def bootstrap_unpaired_host_into(
    xp: ResampleF32Ptr,
    x_words: Int,
    n_x: Int,
    yp: ResampleF32Ptr,
    y_words: Int,
    n_y: Int,
    n_resamples: Int,
    seed: UInt64,
    method: Int,
    dist_out: ResampleF32Ptr,
    confidence_level: Float32 = Float32(0.95),
    alternative: Int = ALT_TWO_SIDED,
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    x_slot: Int = -1,
    y_slot: Int = -1,
    prior_at: Int = 0,
    n_prior: Int = 0,
    statistic: Int = STAT_DIFF_MEANS,
    sorted_there: Int = 0,
) raises -> BootstrapResult:
    """`scipy.stats.bootstrap((x, y), diff_means, paired=False, ...)`: the
    two samples resampled INDEPENDENTLY (2026-09-28), each by its own map --
    sample 0 under kind 1 (so its replicate is exactly the one-sample
    bootstrap's), sample 1 under kind 4 -- and `theta[r] = mean(x*_r) -
    mean(y*_r)`, each mean the pinned tree of the one-sample `mean` arm, the
    difference one flushed subtraction (the paired `diff_means` spelling).
    BCa uses SciPy's multi-sample acceleration (`bca_acceleration_two`)
    over each sample's leave-one-out means with the other sample whole.

    POINTER FORM (lane ne2-b-rounds, N078): both samples are read in place
    and uploaded straight from `xp` / `yp`; the distribution is downloaded
    into `dist_out` (n_resamples slots), so the returned `distribution` is
    EMPTY. The same words reach the same kernels.

    BOOTSTRAP_RESULT (lane w602, T2): `n_prior` words at `prior_at` come
    first in the distribution, as `bootstrap_host_into`'s; `dist_out` holds
    `n_prior + n_resamples` slots; `n_prior = 0` is the call as before.

    `statistic` STAT_PEARSON: the correlation of the two resamples, paired as
    they are drawn (`_bootstrap_redrawn_pearson`).

    `sorted_there`: `bootstrap_host_into`'s ON THE DEVICE."""
    var there = sorted_there != 0
    # the refusals (the host twin keeps the same words,
    # resample/host/resample_host.mojo `_host_unpaired_validate`)
    if n_resamples != 0 or n_prior <= 0:
        validate_positions(n_resamples, n_x)
        validate_positions(n_resamples, n_y)
    if r_first < 0:
        raise Error(
            "bootstrap: r_first must be non-negative; got " + String(r_first)
        )
    if n_resamples > 0:
        validate_positions(r_first + n_resamples, n_x)
        validate_positions(r_first + n_resamples, n_y)
    var total = n_prior + n_resamples
    if x_words < n_x or y_words < n_y:
        raise Error("bootstrap: paired=False: a sample holds fewer values than its n")
    for k in range(2):
        var m = n_x if k == 0 else n_y
        if there:
            var first = rows_held(Int(xp) if k == 0 else Int(yp), m).first
            if first < m:
                raise Error("bootstrap: sample " + String(k) + " contains NaN or infinity at position " + String(first)
                            + "; every value must be finite")
        for i in range(0 if there else m):
            var v = xp[unsafe_offset=i] if k == 0 else yp[unsafe_offset=i]
            if v != v or v > Float32(3.4e38) or v < Float32(-3.4e38):
                raise Error(
                    "bootstrap: sample " + String(k) + " contains NaN or"
                    " infinity at position " + String(i) + "; every value must"
                    " be finite"
                )
    if confidence_level <= Float32(0.0) or confidence_level >= Float32(1.0):
        raise Error(
            "bootstrap: confidence_level must be in (0, 1); got "
            + String(confidence_level)
        )
    if method == METHOD_BCA and (n_x < 2 or n_y < 2):
        raise Error(
            "bootstrap: method='BCa' needs at least 2 observations in each"
            " sample (each leave-one-out sample must itself have a mean); got"
            " n_x=" + String(n_x) + ", n_y=" + String(n_y)
        )
    var kx = resample_key(seed, RESAMPLE_KIND_BOOTSTRAP)
    if statistic == STAT_PEARSON:
        return _bootstrap_redrawn_pearson(
            xp, yp, n_x, n_y, n_resamples, kx, method, dist_out, confidence_level, alternative, r_first, x_slot, y_slot,
            prior_at, n_prior, sorted_there)
    var ky = resample_key(seed, RESAMPLE_KIND_BOOTSTRAP_SECOND)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    # x_slot / y_slot >= 0 (a resident() scope, lane gd-rf-resample): the
    # store's copy of the caller's words, read in place (`_resample_input`).
    var dxb = _resample_input(ctx, xp, x_words, x_slot)
    var dyb = _resample_input(ctx, yp, y_words, y_slot)
    var tx = ctx.enqueue_create_buffer[DType.float32](max(n_resamples, 1))
    var ty = ctx.enqueue_create_buffer[DType.float32](max(n_resamples, 1))
    ctx.synchronize()
    if n_resamples > 0:
        _launch_bootstrap_stat(ctx, tx, dxb, kx, r_first, n_resamples, n_x, n_x, 1, STAT_MEAN, tpb)
        _launch_bootstrap_stat(ctx, ty, dyb, ky, r_first, n_resamples, n_y, n_y, 1, STAT_MEAN, tpb)
        ctx.synchronize()
    # the replicate differences on the device, after bootstrap_result's values
    # (lane w602); the distribution comes back once (it is returned)
    var theta = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.synchronize()
    if n_prior > 0:
        var head = theta.create_sub_buffer[DType.float32](0, n_prior)
        _prior_in(ctx, head, prior_at, n_prior, there)
        _ = head^
        if n_resamples > 0:
            var tail = theta.create_sub_buffer[DType.float32](n_prior, n_resamples)
            enqueue_diff_map(ctx, tail, tx, ty.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n_resamples,
                             Float32(0.0), 0)
            ctx.synchronize()
            _ = tail^
    else:
        enqueue_diff_map(ctx, theta, tx, ty.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n_resamples, Float32(0.0), 0)
    _answer_f32(ctx, theta, dist_out, total, there)
    var sorted_buf = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.synchronize()
    # TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_RANK_SORT (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1: see bootstrap_host.
    _sort_segments(ctx, theta, sorted_buf, 1, total)
    var sorted_dist = List[Float32]()
    if there:
        _answer_f32(ctx, sorted_buf, ResampleF32Ptr(unsafe_from_address=sorted_there), total, True)
    else:
        sorted_dist = _download_f32_list(ctx, sorted_buf, total)

    var mx = point_estimate_device(ctx, dxb, n_x, 1, STAT_MEAN, Float32(0.5))
    var my = point_estimate_device(ctx, dyb, n_y, 1, STAT_MEAN, Float32(0.5))
    var theta_hat = ftz(mx - my)
    var alpha = alpha_for(confidence_level, alternative)
    var interval: Interval
    var lvl_lo = alpha
    var lvl_hi = ftz(Float32(1.0) - alpha)
    if method == METHOD_BASIC:
        if there:
            interval = _interval_there(ctx, sorted_buf, total, method, alpha, theta_hat, Float32(0.0), Float32(0.0)).interval
        else:
            interval = basic_interval(sorted_dist, total, alpha, theta_hat)
    elif method == METHOD_BCA:
        var cz = device_counts(ctx, sorted_buf, total, theta_hat, theta_hat, 1)
        var z0p = bca_bias_of_counts(cz[0], cz[1], total)
        var jx = ctx.enqueue_create_buffer[DType.float32](n_x)
        var jy = ctx.enqueue_create_buffer[DType.float32](n_y)
        ctx.synchronize()
        if tpb == 256:
            _launch_jackknife_at[256](ctx, jx, dxb, n_x, 1, STAT_MEAN)
            _launch_jackknife_at[256](ctx, jy, dyb, n_y, 1, STAT_MEAN)
        elif tpb == 128:
            _launch_jackknife_at[128](ctx, jx, dxb, n_x, 1, STAT_MEAN)
            _launch_jackknife_at[128](ctx, jy, dyb, n_y, 1, STAT_MEAN)
        else:
            _launch_jackknife_at[64](ctx, jx, dxb, n_x, 1, STAT_MEAN)
            _launch_jackknife_at[64](ctx, jy, dyb, n_y, 1, STAT_MEAN)
        # SciPy's multi-sample acceleration (`bca_acceleration_two`): each
        # sample's shifted leave-one-out statistics and their moments on the
        # device, the two moments added in sample order
        var j0 = ctx.enqueue_create_buffer[DType.float32](n_x)
        var j1 = ctx.enqueue_create_buffer[DType.float32](n_y)
        enqueue_diff_map(ctx, j0, jx, jx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n_x, my, 1)
        enqueue_diff_map(ctx, j1, jy, jy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n_y, mx, 2)
        var m0 = device_bca_moments(ctx, j0, n_x)
        var m1 = device_bca_moments(ctx, j1, n_y)
        var ahat = bca_accel_of(ftz(m0.num + m1.num), ftz(m0.den + m1.den))
        var ends = _interval_there(ctx, sorted_buf, total, method, alpha, theta_hat, z0p, ahat) if there else bca_interval(
            sorted_dist, total, alpha, z0p, ahat)
        interval = ends.interval
        lvl_lo = ends.alpha_1
        lvl_hi = ends.alpha_2
        _ = j0^
        _ = j1^
        _ = jx^
        _ = jy^
    elif there:
        interval = _interval_there(ctx, sorted_buf, total, method, alpha, theta_hat, Float32(0.0), Float32(0.0)).interval
    else:
        interval = percentile_interval(sorted_dist, total, alpha)
    interval = narrow_for_alternative(interval, alternative)
    var pos_lo = order_position(total, lvl_lo)
    var pos_hi = order_position(total, lvl_hi)
    var se = device_standard_error(ctx, theta, total)
    _ = dxb^
    _ = dyb^
    _ = tx^
    _ = ty^
    _ = theta^
    _ = sorted_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return BootstrapResult(
        theta_hat, List[Float32](), sorted_dist^, se, interval, pos_lo, pos_hi
    )


# ===========================================================================
# ENTRY POINT 2: permutation_test
# ===========================================================================


def permutation_test_host(
    x: List[Float32],
    y: List[Float32],
    statistic: Int,
    n_resamples: Int,
    seed: UInt64,
    alternative: Int,
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    plan: Optional[DevicePlan] = None,
) raises -> PermutationResult:
    """`permutation_test_host_into` over List samples, the null returned as a
    List. The refusals and the bits are the pointer form's."""
    var null_dist = List[Float32](length=max(n_resamples, 0), fill=Float32(0.0))
    var r = permutation_test_host_into(
        _list_f32_ptr(x), len(x), _list_f32_ptr(y), len(y), statistic,
        n_resamples, seed, alternative, _list_f32_ptr(null_dist), r_first, tpb,
        plan,
    )
    r.null_distribution = null_dist^
    return r^


def permutation_test_host_into(
    xp: ResampleF32Ptr,
    n_x: Int,
    yp: ResampleF32Ptr,
    n_y: Int,
    statistic: Int,
    n_resamples: Int,
    seed: UInt64,
    alternative: Int,
    null_out: ResampleF32Ptr,
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    plan: Optional[DevicePlan] = None,
    x_slot: Int = -1,
    y_slot: Int = -1,
    exact: Int = 0,
    q_or_prop: Float32 = Float32(0.5),
    there: Bool = False,
) raises -> PermutationResult:
    """`scipy.stats.permutation_test((x, y), statistic,
    permutation_type='independent', n_resamples=..., rng=seed,
    alternative=...)`.

    THE ORDER STATISTICS (lane w777): `quantile` (q `q_or_prop`) and
    `trimmed_mean` (proportiontocut `q_or_prop`) of the first sample, on one
    device whatever the plan: the pool is sorted once (`_perm_order_pool`)
    and a replicate walks that order.

    THE EXACT TEST (lane w602, T2; until then this lane always sampled and
    always adjusted): `exact > 0` is SciPy's n_max, C(n_x + n_y, n_x), which the
    function entry found at most n_resamples and passes AS n_resamples: the
    null is every partition once, in SciPy's order (`perm_select_stat_kernel[exact=True]`,
    one device: the partitions are few by construction), no seed is read and
    the p-value drops the `+1` (adjustment 0). `exact = 0`: the sampled null,
    as before.

    ONE-DIMENSIONAL `x` and `y`; the two-sample independent null pools them
    and re-splits, so a second column would have no meaning under it (a
    paired statistic is SciPy's `permutation_type='pairings'`,
    `permutation_pairings_host_into`).

    POINTER FORM (lane ne2-b-rounds, N078): `x` (n_x words at `xp`) and `y`
    (n_y words at `yp`) are read in place and each is copied into its half
    of the pooled device buffer (no host concatenation); the null comes back
    straight into `null_out` (n_resamples slots), so the returned
    `null_distribution` is EMPTY. The pooled words are the ones the host
    concatenation built, in the same order.

    `there` (lane w1280; every permutation entry's): `xp`, `yp` (in their
    slots too) and `null_out` are device memory, and the null stays there; one
    device, whatever the plan.
    """
    var n_pooled = n_x + n_y
    if n_x <= 0 or n_y <= 0:
        raise Error(
            "permutation_test: both samples must be non-empty; got n_x="
            + String(n_x)
            + " n_y="
            + String(n_y)
        )
    validate_positions(n_resamples, n_pooled)
    validate_positions(r_first + n_resamples, n_pooled)
    if statistic == STAT_STD and n_x < 2:
        raise Error(
            "permutation_test: statistic 'std' is ddof=1 and needs at least"
            " 2 observations in the first sample; got n_x=" + String(n_x)
        )
    var ordered = stat_needs_sort(statistic)
    var held = 0
    if ordered:
        perm_order_validate(statistic, n_x, q_or_prop)
        held = _not_finite(xp, n_x, there) | _not_finite(yp, n_y, there)
    var marked = held & PERM_HOLDS_NAN != 0
    var infinite = held & PERM_HOLDS_INFINITY != 0

    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "resample permutation_test: n_x="
        + String(n_x)
        + " n_y="
        + String(n_y)
        + " statistic="
        + stat_name(statistic)
        + " n_resamples="
        + String(n_resamples)
        + " r_first="
        + String(r_first)
    )
    var key = resample_key(seed, RESAMPLE_KIND_PERMUTATION)
    var key_words: List[Int32] = [key_lo(key), key_hi(key)]
    trace.record_list_i32("resample.key", key_words)

    # x_slot / y_slot >= 0 (a resident() scope, lane gd-rf-resample): that
    # half comes from the store's copy of the caller's words, device to device.
    var dpool = _resample_pooled(ctx, xp, n_x, x_slot, yp, n_y, y_slot)
    var marks = List[DeviceBuffer[DType.float32]]()  # the pool's and their null, where it holds a NaN (lane w793)
    if marked:
        marks.append(_perm_nan_part(ctx, dpool, n_pooled))
    if ordered:
        dpool = _perm_order_pool(ctx, dpool, n_pooled, q_or_prop)
    var null_buf = ctx.enqueue_create_buffer[DType.float32](n_resamples)
    ctx.synchronize()
    var dplan = _resample_plan(plan)
    var owners = 1 if there else resample_device_count(dplan)
    # RESAMPLE_FAST_PERM_SELECT (FAST + Apple default): the
    # null by fast_apple.mojo's 4-bit radix select (no atomics, FAST's fold);
    # the same permutation. Mean and diff_means; anything else: main's launch.
    # (Owners > 1 is IDENTICAL only, resample/multi_gpu.mojo::resample_device_count.)
    var selected = False
    if exact > 0:
        # lane w602 (T2): SciPy's exact test, every partition once (the select arms below draw)
        _launch_perm_exact(ctx, null_buf, dpool, n_resamples, n_pooled, n_x, statistic, tpb, infinite)
        selected = True
    elif ordered:
        _launch_perm_stat(
            ctx, null_buf, dpool, key, r_first, n_resamples, n_pooled, n_x, statistic, tpb, infinite=infinite
        )
        selected = True
    comptime if RESAMPLE_FAST_PERM_SELECT:
        from resample.fast_apple import perm_select_fast
        if not selected:
            selected = perm_select_fast(
                ctx, null_buf, dpool, key, r_first, n_resamples, n_pooled, n_x,
                statistic,
            )
    if not selected:
        perm_null_dispatch(
            dplan, owners, ctx, null_buf, dpool, xp, yp, key, r_first,
            n_resamples, n_pooled, n_x, statistic, tpb,
        )
    if marked:  # the same rearrangements' mean of the marks
        var marked_null = ctx.enqueue_create_buffer[DType.float32](n_resamples)
        if exact > 0:
            _launch_perm_exact(ctx, marked_null, marks[0], n_resamples, n_pooled, n_x, STAT_MEAN, tpb)
        else:
            _launch_perm_stat(ctx, marked_null, marks[0], key, r_first, n_resamples, n_pooled, n_x, STAT_MEAN, tpb)
        _perm_nan_join(ctx, null_buf, marked_null, n_resamples)
        marks.append(marked_null^)  # held to the wait below
    ctx.synchronize()
    trace.record_device(ctx, "resample.null", null_buf, n_resamples)
    _answer_f32(ctx, null_buf, null_out, n_resamples, there)

    # The OBSERVED statistic is the pooled sample split where it already is,
    # i.e. the identity permutation, over `host_tree_sum`'s pinned tree (the
    # p-value's tolerance `gamma` is a multiple of it, so a last bit here
    # moves a count). lane/apple-fast-purity2: on the device -- a block per
    # chunk, then one thread over the chunk totals -- where it was a host
    # loop over the pooled sample; the same words.
    var observed = _perm_order_observed(ctx, dpool, n_pooled, n_x, statistic, infinite) if ordered else _perm_observed(
        ctx, dpool, n_pooled, n_x, n_y, statistic
    )
    if marked:
        observed = perm_nan_join(observed, _perm_observed(ctx, marks[0], n_pooled, n_x, n_y, STAT_MEAN))
    observed = canonicalize_nan(observed)
    trace.record_scalar_f32("resample.observed", observed)

    var bounds = permutation_test_bounds(observed)
    var cnt = device_counts(ctx, null_buf, n_resamples, bounds[0], bounds[1], 0)
    var pv = pvalue_of_observed(
        permutation_pvalue_of_counts(cnt[0], cnt[1], n_resamples, alternative, 0 if exact > 0 else 1), observed
    )
    trace.record_scalar_f32("resample.pvalue", pv.p)

    _ = dpool^
    _ = marks^
    _ = null_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return PermutationResult(observed, List[Float32](), pv)


def _perm_nan_part(
    ctx: DeviceContext, mut pool: DeviceBuffer[DType.float32], n: Int
) raises -> DeviceBuffer[DType.float32]:
    """The marks of the pool's n values, whose NaNs become 0 in it (resample_statistics.mojo, DATA THAT ARE NOT FINITE;
    lane w793). Enqueued."""
    var marks = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[perm_nan_part_kernel](
        pool.unsafe_ptr(), marks.unsafe_ptr(), Int32(n),
        grid_dim=((n + RESAMPLE_TPB - 1) // RESAMPLE_TPB, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
    )
    return marks^


def _perm_nan_join(
    ctx: DeviceContext, mut values: DeviceBuffer[DType.float32], mut marks: DeviceBuffer[DType.float32], n: Int
) raises:
    """Every value of a null, NaN where its rearrangement's mark is. Enqueued."""
    ctx.enqueue_function[perm_nan_join_kernel](
        values.unsafe_ptr(), marks.unsafe_ptr(), Int32(n),
        grid_dim=((n + RESAMPLE_TPB - 1) // RESAMPLE_TPB, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
    )


def permutation_pairings_host_into(
    xp: ResampleF32Ptr, n: Int, yp: ResampleF32Ptr, n_y: Int, n_resamples: Int, seed: UInt64, alternative: Int,
    null_out: ResampleF32Ptr, r_first: Int = 0, x_slot: Int = -1, y_slot: Int = -1, exact: Int = 0, there: Bool = False,
) raises -> PermutationResult:
    """`scipy.stats.permutation_test((x, y), pearsonr's statistic,
    permutation_type='pairings', ...)` (lane w777): one block a replicate
    (`perm_pairings_kernel`) over the samples' pool. `exact > 0` is
    SciPy's n_max, factorial(n)**2, passed AS n_resamples: every pairing once
    in SciPy's order, no seed read, no `+1`. The null comes back into
    `null_out`."""
    perm_pairs_validate(n, n_y, n_resamples, r_first)
    var key = resample_key(seed, RESAMPLE_KIND_PERM_PAIRINGS)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var pool = _resample_pooled(ctx, xp, n, x_slot, yp, n, y_slot)
    var stats = ctx.enqueue_create_buffer[DType.float32](8)
    var null_buf = ctx.enqueue_create_buffer[DType.float32](n_resamples)
    comptime setup = perm_pairs_setup_kernel[RESAMPLE_TPB]
    ctx.enqueue_function[setup](
        stats.unsafe_ptr(), pool.unsafe_ptr(), Int32(n),
        grid_dim=(1, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
    )
    if exact > 0:
        comptime every = perm_pairings_kernel[RESAMPLE_TPB, True]
        ctx.enqueue_function[every](
            null_buf.unsafe_ptr(), pool.unsafe_ptr(), stats.unsafe_ptr(), Int32(0), Int32(0), Int32(0),
            Int32(n_resamples), Int32(n), grid_dim=(n_resamples, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
    else:
        comptime drawn = perm_pairings_kernel[RESAMPLE_TPB, False]
        ctx.enqueue_function[drawn](
            null_buf.unsafe_ptr(), pool.unsafe_ptr(), stats.unsafe_ptr(), key_lo(key), key_hi(key),
            Int32(r_first), Int32(n_resamples), Int32(n),
            grid_dim=(n_resamples, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
    ctx.synchronize()
    _answer_f32(ctx, null_buf, null_out, n_resamples, there)
    var observed = _download_f32(ctx, stats, 8)[0]
    var bounds = permutation_test_bounds(observed)
    var cnt = device_counts(ctx, null_buf, n_resamples, bounds[0], bounds[1], 0)
    var pv = pvalue_of_observed(
        permutation_pvalue_of_counts(cnt[0], cnt[1], n_resamples, alternative, 0 if exact > 0 else 1), observed
    )
    _ = pool^
    _ = stats^
    _ = null_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return PermutationResult(observed, List[Float32](), pv)


def permutation_samples_host(
    x: List[Float32],
    y: List[Float32],
    two: Bool,
    n_resamples: Int,
    seed: UInt64,
    alternative: Int,
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
) raises -> PermutationResult:
    """`permutation_samples_host_into` over List samples, the null returned as a
    List. The refusals and the bits are the pointer form's."""
    var null_dist = List[Float32](length=max(n_resamples, 0), fill=Float32(0.0))
    var r = permutation_samples_host_into(
        _list_f32_ptr(x), len(x), _list_f32_ptr(y), len(y), two, n_resamples,
        seed, alternative, _list_f32_ptr(null_dist), r_first, tpb,
    )
    r.null_distribution = null_dist^
    return r^


def permutation_samples_host_into(
    xp: ResampleF32Ptr,
    n: Int,
    yp: ResampleF32Ptr,
    n_y: Int,
    two: Bool,
    n_resamples: Int,
    seed: UInt64,
    alternative: Int,
    null_out: ResampleF32Ptr,
    r_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    x_slot: Int = -1,
    y_slot: Int = -1,
    exact: Int = 0,
    there: Bool = False,
) raises -> PermutationResult:
    """`scipy.stats.permutation_test(data, statistic,
    permutation_type='samples', ...)` (2026-09-28): `two` is `(x, y)` with
    `diff_means`, else `(x,)` with `mean` (SciPy's sign-flip convention).
    `perm_samples_kernel` draws each pair's coin at its own Philox position
    (kind 5); the observed statistic is the identity arrangement, the pinned
    tree on the device; the p-value is `permutation_pvalue`'s (DEVIATION 1702)
    from device counts.

    THE EXACT TEST (lane w602, T2): `exact > 0` is SciPy's n_max, 2**n,
    passed AS n_resamples: replicate r is arrangement r (`perm_samples_kernel`'s
    comptime `exact` arm, `exact_flip`), no seed is read and the p-value drops
    the `+1`. With r_first 0 only (the entry decides it).

    POINTER FORM (lane ne2-b-rounds, N078): `x` (n words at `xp`) and, when
    `two`, `y` (n_y words at `yp`) are read in place and uploaded straight
    from the caller's buffers; the null comes back into `null_out`
    (n_resamples slots), so the returned `null_distribution` is EMPTY."""
    perm_samples_validate(n, n_y, two, n_resamples, r_first)
    var key = resample_key(seed, RESAMPLE_KIND_PERM_SAMPLES)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    # x_slot / y_slot >= 0 (a resident() scope, lane gd-rf-resample): the
    # store's copy of the caller's words, read in place (`_resample_input`).
    var dx = _resample_input(ctx, xp, n, x_slot)
    # one sample: the kernel's second operand is unread, so it is a second
    # reference to x's buffer (lane gd-rf-resample; before, x was uploaded a
    # second time for it)
    var dy = _resample_input(ctx, yp, n_y, y_slot) if two else dx.copy()
    var null_buf = ctx.enqueue_create_buffer[DType.float32](n_resamples)
    ctx.synchronize()
    if tpb != 256 and tpb != 128 and tpb != 64:
        raise Error("permutation_test: threads-per-block must be 64, 128 or 256; got " + String(tpb))
    comptime for t in range(3):
        comptime width = 256 if t == 0 else (128 if t == 1 else 64)
        if tpb == width:
            if exact > 0 and two:
                # lane w602 (T2): every arrangement once (the comptime arm reads no key)
                comptime k4 = perm_samples_kernel[True, width, True]
                ctx.enqueue_function[k4](
                    null_buf.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(), key_lo(key), key_hi(key),
                    Int32(0), Int32(n_resamples), Int32(n),
                    grid_dim=(n_resamples, 1, 1), block_dim=(width, 1, 1),
                )
            elif exact > 0:
                comptime k3 = perm_samples_kernel[False, width, True]
                ctx.enqueue_function[k3](
                    null_buf.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(), key_lo(key), key_hi(key),
                    Int32(0), Int32(n_resamples), Int32(n),
                    grid_dim=(n_resamples, 1, 1), block_dim=(width, 1, 1),
                )
            elif two:
                comptime k2 = perm_samples_kernel[True, width]
                ctx.enqueue_function[k2](
                    null_buf.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(), key_lo(key), key_hi(key),
                    Int32(r_first), Int32(n_resamples), Int32(n),
                    grid_dim=(n_resamples, 1, 1), block_dim=(width, 1, 1),
                )
            else:
                comptime k1 = perm_samples_kernel[False, width]
                ctx.enqueue_function[k1](
                    null_buf.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(), key_lo(key), key_hi(key),
                    Int32(r_first), Int32(n_resamples), Int32(n),
                    grid_dim=(n_resamples, 1, 1), block_dim=(width, 1, 1),
                )
    ctx.synchronize()
    _answer_f32(ctx, null_buf, null_out, n_resamples, there)
    # the identity arrangement's statistic and the p-value's counts on the
    # device (resample/device_post.mojo), the replicate kernels' tree
    var observed = _perm_observed(ctx, dx, n, n, 0, STAT_MEAN)
    if two:
        observed = ftz(observed - _perm_observed(ctx, dy, n, n, 0, STAT_MEAN))
    observed = canonicalize_nan(observed)
    var bounds = permutation_test_bounds(observed)
    var cnt = device_counts(ctx, null_buf, n_resamples, bounds[0], bounds[1], 0)
    var pv = pvalue_of_observed(
        permutation_pvalue_of_counts(cnt[0], cnt[1], n_resamples, alternative, 0 if exact > 0 else 1), observed
    )
    _ = dx^
    _ = dy^
    _ = null_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return PermutationResult(observed, List[Float32](), pv)


def _launch_samples_stat[src: Int](
    ctx: DeviceContext, mut values: DeviceBuffer[DType.float32], mut pool: DeviceBuffer[DType.float32], key: UInt64,
    r_first: Int, count: Int, n: Int, stat: Int, samples: Int, infinite: Bool = False,
) raises:
    """`count` arrangements of the pool of `samples` samples of n (2 of a sample alone), one block each, the statistic a
    comptime arm (lane w782); `src` says where a pair's coin comes from (`_pair_trades`), or which sample a place's
    observation does (PERM_SRC_CHOICE; lane w793). `infinite`: a quantile's pool holds an infinity (its own kernel)."""
    if infinite and stat == STAT_QUANTILE:
        comptime ends = perm_samples_split_kernel[STAT_QUANTILE, RESAMPLE_TPB, src, True]
        ctx.enqueue_function[ends](
            values.unsafe_ptr(), pool.unsafe_ptr(), key_lo(key), key_hi(key), Int32(r_first), Int32(count), Int32(n),
            Int32(samples), grid_dim=(count, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
        return
    comptime for t in range(4):
        comptime arm = STAT_MEAN if t == 0 else (STAT_STD if t == 1 else (STAT_QUANTILE if t == 2 else STAT_TRIMMED_MEAN))
        if stat == arm:
            comptime kern = perm_samples_split_kernel[arm, RESAMPLE_TPB, src]
            ctx.enqueue_function[kern](
                values.unsafe_ptr(), pool.unsafe_ptr(), key_lo(key), key_hi(key), Int32(r_first), Int32(count), Int32(n),
                Int32(samples), grid_dim=(count, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
            )
    comptime if src < PERM_SRC_CHOICE:
        if stat == STAT_PEARSON:
            _launch_arranged_pearson[src](ctx, values, pool, key, r_first, count, n)


def _launch_samples_null(
    ctx: DeviceContext, mut values: DeviceBuffer[DType.float32], mut pool: DeviceBuffer[DType.float32], key: UInt64,
    r_first: Int, count: Int, n: Int, stat: Int, samples: Int, exact: Bool, infinite: Bool = False,
) raises:
    """The null of permutation_type='samples': `count` drawn arrangements from the r_first-th on, or (`exact`) every one."""
    if exact and samples > 2:
        _launch_samples_stat[PERM_SRC_CHOICE_EXACT](ctx, values, pool, key, 0, count, n, stat, samples, infinite)
    elif samples > 2:
        _launch_samples_stat[PERM_SRC_CHOICE](ctx, values, pool, key, r_first, count, n, stat, samples, infinite)
    elif exact:
        _launch_samples_stat[PERM_SRC_FLIP_EXACT](ctx, values, pool, key, 0, count, n, stat, samples, infinite)
    else:
        _launch_samples_stat[PERM_SRC_FLIP](ctx, values, pool, key, r_first, count, n, stat, samples, infinite)


def _launch_arranged_pearson[src: Int](
    ctx: DeviceContext, mut values: DeviceBuffer[DType.float32], mut pool: DeviceBuffer[DType.float32], key: UInt64,
    r_first: Int, count: Int, n: Int,
) raises:
    """`count` correlations of the rearranged 2 n pool, one block each (`src`: `_arranged_place`'s)."""
    comptime pairs = perm_samples_pearson_kernel[RESAMPLE_TPB, src]
    ctx.enqueue_function[pairs](
        values.unsafe_ptr(), pool.unsafe_ptr(), key_lo(key), key_hi(key), Int32(r_first), Int32(count), Int32(n),
        grid_dim=(count, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
    )


def permutation_samples_stat_host_into(
    xp: ResampleF32Ptr, n: Int, yp: ResampleF32Ptr, n_y: Int, two: Bool, statistic: Int, n_resamples: Int,
    seed: UInt64, alternative: Int, null_out: ResampleF32Ptr, r_first: Int = 0, x_slot: Int = -1, y_slot: Int = -1,
    exact: Int = 0, q_or_prop: Float32 = Float32(0.5), split: Bool = False, there: Bool = False,
) raises -> PermutationResult:
    """`permutation_type='samples'` of every statistic that
    `permutation_samples_host_into` (the two means' kernel) does not run (lane
    w782): `mean`, `std`, `quantile` and `trimmed_mean` of the first sample
    after the trades, one sample (its signs) or two, and `pearson` of two.
    The coins are the same words (kind 5), so a seed names one arrangement
    under every statistic. The samples are one pool, sorted once for the
    order statistics (`_perm_order_pool`); the observed value is the null's
    own kernel with no pair traded.

    `split`: permutation_type='independent' of `pearson` (two samples of one
    length). The pool is put in a drawn order (kind 8's permutation, of the
    2 n positions), or in partition r's, and its halves are paired as they
    then stand, as SciPy hands them to its statistic.

    MORE THAN TWO SAMPLES (lane w793): `yp` holds the others side by side,
    n_y = n (samples - 1) values, for a statistic of the first sample. An
    arrangement permutes the observations of each place over the samples, so
    the first sample takes one of them, each as likely
    (`perm_samples_split_kernel`, PERM_SRC_CHOICE)."""
    perm_samples_validate(n, n_y, two, n_resamples, r_first, statistic != STAT_PEARSON)
    perm_samples_stat_validate(statistic, n, two, q_or_prop)
    var samples = 1 + n_y // n if two else 2
    var n_pooled = samples * n
    var held = 0
    if stat_needs_sort(statistic):
        held = _not_finite(xp, n, there)
        if two:
            held |= _not_finite(yp, n_y, there)
    var marked = held & PERM_HOLDS_NAN != 0
    var infinite = held & PERM_HOLDS_INFINITY != 0
    if split:
        perm_split_validate(statistic, n, n_resamples, r_first)
    var key = resample_key(seed, RESAMPLE_KIND_PERM_PAIRINGS if split else RESAMPLE_KIND_PERM_SAMPLES)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    # the pool x ++ y; one sample: x ++ -x, its second half written on the device over a second copy of x
    var pool = _resample_pooled(ctx, xp, n, x_slot, yp if two else xp, n_pooled - n, y_slot if two else x_slot)
    if not two:
        ctx.enqueue_function[perm_samples_mirror_kernel](
            pool.unsafe_ptr(), Int32(n),
            grid_dim=((n + RESAMPLE_TPB - 1) // RESAMPLE_TPB, 1, 1), block_dim=(RESAMPLE_TPB, 1, 1),
        )
    var marks = List[DeviceBuffer[DType.float32]]()  # the pool's and their null's, where it holds a NaN (lane w793)
    if marked:
        marks.append(_perm_nan_part(ctx, pool, n_pooled))
    if stat_needs_sort(statistic):
        pool = _perm_order_pool(ctx, pool, n_pooled, q_or_prop)
    var null_buf = ctx.enqueue_create_buffer[DType.float32](n_resamples)
    var one = ctx.enqueue_create_buffer[DType.float32](1)
    if split and exact > 0:
        _launch_arranged_pearson[PERM_SRC_PARTITION](ctx, null_buf, pool, key, 0, n_resamples, n)
    elif split:
        _launch_arranged_pearson[PERM_SRC_SHUFFLE](ctx, null_buf, pool, key, r_first, n_resamples, n)
    else:
        _launch_samples_null(
            ctx, null_buf, pool, key, r_first, n_resamples, n, statistic, samples, exact > 0, infinite
        )
    _launch_samples_stat[PERM_SRC_STANDS](ctx, one, pool, key, 0, 1, n, statistic, samples, infinite)
    if marked:  # the same arrangements' mean of the marks
        var marked_null = ctx.enqueue_create_buffer[DType.float32](n_resamples)
        var marked_one = ctx.enqueue_create_buffer[DType.float32](1)
        _launch_samples_null(ctx, marked_null, marks[0], key, r_first, n_resamples, n, STAT_MEAN, samples, exact > 0)
        _launch_samples_stat[PERM_SRC_STANDS](ctx, marked_one, marks[0], key, 0, 1, n, STAT_MEAN, samples)
        _perm_nan_join(ctx, null_buf, marked_null, n_resamples)
        _perm_nan_join(ctx, one, marked_one, 1)
        marks.append(marked_null^)  # held to the wait below
        marks.append(marked_one^)
    ctx.synchronize()
    _answer_f32(ctx, null_buf, null_out, n_resamples, there)
    var observed = _download_f32(ctx, one, 1)[0]
    var bounds = permutation_test_bounds(observed)
    var cnt = device_counts(ctx, null_buf, n_resamples, bounds[0], bounds[1], 0)
    var pv = pvalue_of_observed(
        permutation_pvalue_of_counts(cnt[0], cnt[1], n_resamples, alternative, 0 if exact > 0 else 1), observed
    )
    _ = pool^
    _ = marks^
    _ = one^
    _ = null_buf^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return PermutationResult(observed, List[Float32](), pv)


# ===========================================================================
# ENTRY POINT 3: monte_carlo_integrate
# ===========================================================================


def _launch_mc_at[
    f_id: Int, tpb: Int
](
    ctx: DeviceContext,
    mut partials: DeviceBuffer[DType.float32],
    mut lower: DeviceBuffer[DType.float32],
    mut span: DeviceBuffer[DType.float32],
    key: UInt64,
    i_first: Int,
    n_samples: Int,
    n_chunks: Int,
    grid_blocks: Int,
) raises:
    comptime kern = monte_carlo_chunk_kernel[f_id, tpb]
    ctx.enqueue_function[kern](
        partials.unsafe_ptr(),
        lower.unsafe_ptr(),
        span.unsafe_ptr(),
        key_lo(key),
        key_hi(key),
        Int32(i_first),
        Int32(n_samples),
        Int32(n_chunks),
        grid_dim=(grid_blocks, 1, 1),
        block_dim=(tpb, 1, 1),
    )
    _ = partials.unsafe_ptr()
    _ = lower.unsafe_ptr()
    _ = span.unsafe_ptr()


def monte_carlo_integrate_host[
    f_id: Int
](
    lower: List[Float32],
    upper: List[Float32],
    n_samples: Int,
    seed: UInt64,
    i_first: Int = 0,
    tpb: Int = RESAMPLE_TPB,
    grid_blocks: Int = 0,
    map_tpb: Int = RESAMPLE_MAP_TPB,
    plan: Optional[DevicePlan] = None,
) raises -> MonteCarloResult:
    """`volume * mean(f(x_i))` over `n_samples` points drawn uniformly from
    the rectangle `[lower, upper)`.

    `f_id` IS A COMPTIME PARAMETER of this function, so the integrand is
    chosen at the call site and compiled in -- there is no runtime dispatch
    and no pointer. `statistics.mojo`'s Monte Carlo header says why.

    `grid_blocks = 0` means `ceil(n_chunks / 1)` blocks, one per chunk;
    anything else is a SCHEDULING choice and the answer does not move,
    because a physical block serves chunks `linear_block_id(),
    + physical_block_count(), ...` and the chunk INDEX -- not the block that
    computed it -- decides which values share a tree.
    """
    if n_samples <= 0:
        raise Error(
            "monte_carlo_integrate: n_samples must be positive; got "
            + String(n_samples)
        )
    if i_first < 0:
        raise Error(
            "monte_carlo_integrate: i_first must be non-negative; got "
            + String(i_first)
        )
    validate_positions(i_first + n_samples, MC_DIMS)
    if len(lower) != MC_DIMS or len(upper) != MC_DIMS:
        raise Error(
            "monte_carlo_integrate: the supplied integrands are"
            " "
            + String(MC_DIMS)
            + "-dimensional; got lower of length "
            + String(len(lower))
            + " and upper of length "
            + String(len(upper))
        )
    for d in range(MC_DIMS):
        if not (upper[d] > lower[d]):
            raise Error(
                "monte_carlo_integrate: upper must exceed lower in every"
                " dimension; dimension "
                + String(d)
                + " has lower="
                + String(lower[d])
                + " upper="
                + String(upper[d])
                + ". A degenerate or inverted box has no uniform measure, and"
                " a negative span would silently return a negative-volume"
                " answer rather than raising."
            )

    var span = List[Float32]()
    for d in range(MC_DIMS):
        span.append(ftz(upper[d] - lower[d]))
    var volume = mc_box_volume(lower, upper)

    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "resample monte_carlo_integrate: n_samples="
        + String(n_samples)
        + " i_first="
        + String(i_first)
        + " dims="
        + String(MC_DIMS)
    )
    var key = resample_key(seed, RESAMPLE_KIND_MONTE_CARLO)
    var key_words: List[Int32] = [key_lo(key), key_hi(key)]
    trace.record_list_i32("resample.key", key_words)

    var dlower = _upload(ctx, lower)
    var dspan = _upload(ctx, span)
    var n_chunks = chunk_count(n_samples)
    var partials = ctx.enqueue_create_buffer[DType.float32](n_chunks)
    ctx.synchronize()

    var blocks = grid_blocks if grid_blocks > 0 else n_chunks
    var dplan = _resample_plan(plan)
    var owners = resample_device_count(dplan)
    mc_partials_dispatch[f_id](
        dplan, owners, ctx, partials, dlower, dspan, lower, span, key,
        i_first, n_samples, n_chunks, blocks, tpb,
    )
    ctx.synchronize()

    # A bounded window of coordinates, for the card and for the map gate.
    var win = 32 if n_samples > 32 else n_samples
    var pts = ctx.enqueue_create_buffer[DType.float32](win * MC_DIMS)
    ctx.synchronize()
    ctx.enqueue_function[monte_carlo_point_kernel](
        pts.unsafe_ptr(),
        dlower.unsafe_ptr(),
        dspan.unsafe_ptr(),
        key_lo(key),
        key_hi(key),
        Int32(i_first),
        Int32(win),
        Int32(MC_DIMS),
        grid_dim=(ceildiv(win * MC_DIMS, map_tpb), 1, 1),
        block_dim=(map_tpb, 1, 1),
    )
    _ = pts.unsafe_ptr()
    ctx.synchronize()
    trace.record_device(ctx, "resample.mc.points", pts, win * MC_DIMS)
    trace.record_device(ctx, "resample.mc.partials", partials, n_chunks)

    var host_partials = _download_f32(ctx, partials, n_chunks)
    var integral = mc_finish_host(host_partials, n_chunks, n_samples, volume)
    var mean = _mean_of_sum(
        host_fold_partials(host_partials, n_chunks), n_samples
    )
    trace.record_scalar_f32("resample.mc.mean", mean)
    trace.record_scalar_f32("resample.mc.integral", integral)

    _ = dlower^
    _ = dspan^
    _ = partials^
    _ = pts^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^
    return MonteCarloResult(integral, mean, volume)


def mc_closed_form_for[
    f_id: Int
](lower: List[Float32], upper: List[Float32]) -> Float32:
    """The hand-derived exact integral; re-exported so a caller (and
    `resample_main.mojo`) does not have to import `statistics.mojo`."""
    return mc_closed_form[f_id](lower, upper)


# ===========================================================================
# ENTRY POINT: sklearn.utils.resample's row indices (2026-09-28)
# ===========================================================================


# lane/apple-fast-gap-manprep (2026-10-03): resample(replace=True)'s draw
# copied the device rows into a host buffer, then appended them one by one
# into a List, then the binding stored them one by one into the caller's
# Array (1,000,000 rows at the board). On FAST + Apple the device rows go
# straight into the caller's int32 buffer in one copy. The same integers.
# Default since the M3 A/B gmp-rs-idx-* (resample taxi 71.7 -> 62.8 ms,
# istella -1.8%, max_mean_shift the same). Every tier now takes the direct
# copy (bindings/_mojolearn_resample.mojo); the switch and its List-route
# B arm are gone.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_IDX_DIRECT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 080e0e6f72.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_IDX_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.


def resample_indices_replace_into(
    n: Int, count: Int, seed: UInt64, dst: MutPointer[Int32, MutUntrackedOrigin], tpb: Int = 256
) raises:
    """`resample_indices_host(n, count, True, seed)` written into `dst`
    (count int32 slots) by one device-to-host copy."""
    utils_validate(n, count, True)
    var key = resample_key(seed, RESAMPLE_KIND_UTILS_REPLACE)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var rows = ctx.enqueue_create_buffer[DType.int32](max(count, 1))
    var keys = ctx.enqueue_create_buffer[DType.uint64](1)
    if count > 0:
        ctx.enqueue_function[utils_draw_kernel](
            rows.unsafe_ptr(), keys.unsafe_ptr(), key_lo(key), key_hi(key),
            Int32(n), Int32(count), Int32(1),
            grid_dim=(ceildiv(count, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=dst, src_buf=rows.create_sub_buffer[DType.int32](0, count))
    ctx.synchronize()
    _ = rows^
    _ = keys^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^


def _permutation_order_device(
    ctx: DeviceContext,
    n: Int,
    mut keys: DeviceBuffer[DType.uint64],
    mut a: DeviceBuffer[DType.int32],
    mut b: DeviceBuffer[DType.int32],
    tpb: Int,
) raises -> Bool:
    """The positions `0..n-1` in the total order `permutation_key_lt` over
    `keys` (n device words), sorted ON THE DEVICE: the identity into `a`,
    then ceil(log2 n) stable merge passes (`permutation_merge_kernel`, one
    thread per slot, ping-pong between `a` and `b`). Returns True when the
    order ends in `a`, False when in `b`. Enqueued only: the caller keeps
    `keys`, `a` and `b` alive past its synchronize. lane vdf-misc3
    (2026-11-24): replaces the download of the n keys and the serial host
    merge sort inside the GPU call; the order is total, so it is the same
    integers as the host column (`host_permutation_order`)."""
    var grid = ceildiv(n, tpb)
    ctx.enqueue_function[permutation_positions_kernel](
        a.unsafe_ptr(), Int32(n), grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1)
    )
    var width = 1
    var in_a = True
    # driver-loop: over the ceil(log2 n) merge passes
    while width < n:
        if in_a:
            ctx.enqueue_function[permutation_merge_kernel](
                b.unsafe_ptr(), a.unsafe_ptr(), keys.unsafe_ptr(), Int32(n), Int32(width),
                grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1),
            )
        else:
            ctx.enqueue_function[permutation_merge_kernel](
                a.unsafe_ptr(), b.unsafe_ptr(), keys.unsafe_ptr(), Int32(n), Int32(width),
                grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1),
            )
        in_a = not in_a
        width *= 2
    return in_a


def resample_indices_permute_into(
    n: Int, count: Int, seed: UInt64, dst: MutPointer[Int32, MutUntrackedOrigin], tpb: Int = 256
) raises:
    """`resample_indices_host(n, count, False, seed)` written into `dst`
    (count int32 slots): the device draws every position's 64-bit key
    (kind 7), sorts the positions by the total order on the device
    (`_permutation_order_device`) and the first `count` positions come home
    in one copy straight into the caller's buffer. Nothing else crosses."""
    utils_validate(n, count, False)
    var key = resample_key(seed, RESAMPLE_KIND_UTILS_PERMUTE)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var rows = ctx.enqueue_create_buffer[DType.int32](n)
    var scratch = ctx.enqueue_create_buffer[DType.int32](n)
    var keys = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[utils_draw_kernel](
        rows.unsafe_ptr(), keys.unsafe_ptr(), key_lo(key), key_hi(key),
        Int32(n), Int32(n), Int32(0),
        grid_dim=(ceildiv(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    if _permutation_order_device(ctx, n, keys, rows, scratch, tpb):
        ctx.enqueue_copy(dst_ptr=dst, src_buf=rows.create_sub_buffer[DType.int32](0, count))
    else:
        ctx.enqueue_copy(dst_ptr=dst, src_buf=scratch.create_sub_buffer[DType.int32](0, count))
    ctx.synchronize()
    _ = scratch^
    _ = rows^
    _ = keys^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^


def resample_indices_there(
    n: Int, count: Int, replace: Bool, seed: UInt64, address: Int, tpb: Int = 256
) raises:
    """`resample_indices_host(n, count, replace, seed)` written into the
    `count` int32 slots of device memory at `address`, which stay there: the
    draw writes them itself with replacement; without, the first `count`
    sorted positions are copied device to device. Nothing crosses."""
    utils_validate(n, count, replace)
    var key = resample_key(
        seed, RESAMPLE_KIND_UTILS_REPLACE if replace else RESAMPLE_KIND_UTILS_PERMUTE
    )
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dst = device_view[DType.int32](ctx, address, count)
    if replace:
        var none = ctx.enqueue_create_buffer[DType.uint64](1)
        ctx.enqueue_function[utils_draw_kernel](
            dst.unsafe_ptr(), none.unsafe_ptr(), key_lo(key), key_hi(key),
            Int32(n), Int32(count), Int32(1),
            grid_dim=(ceildiv(count, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        _ = none^
        _ = dst^  # a view: the answer owns the words
        return
    var rows = ctx.enqueue_create_buffer[DType.int32](n)
    var scratch = ctx.enqueue_create_buffer[DType.int32](n)
    var keys = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[utils_draw_kernel](
        rows.unsafe_ptr(), keys.unsafe_ptr(), key_lo(key), key_hi(key),
        Int32(n), Int32(n), Int32(0),
        grid_dim=(ceildiv(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    if _permutation_order_device(ctx, n, keys, rows, scratch, tpb):
        ctx.enqueue_copy(dst_buf=dst, src_buf=rows.create_sub_buffer[DType.int32](0, count))
    else:
        ctx.enqueue_copy(dst_buf=dst, src_buf=scratch.create_sub_buffer[DType.int32](0, count))
    ctx.synchronize()
    _ = dst^
    _ = scratch^
    _ = rows^
    _ = keys^


def resample_indices_host(
    n: Int, count: Int, replace: Bool, seed: UInt64, tpb: Int = 256
) raises -> List[Int32]:
    """The `count` row indices `sklearn.utils.resample(..., replace=...,
    n_samples=count, random_state=seed)` gathers: replace=True position `i`
    is `draw_row_index(key6, 0, i, n)` on the device; replace=False the
    device draws every position's 64-bit key (kind 7), sorts the positions
    by the total order on the device and the first `count` come home."""
    utils_validate(n, count, replace)
    var key = resample_key(
        seed, RESAMPLE_KIND_UTILS_REPLACE if replace else RESAMPLE_KIND_UTILS_PERMUTE
    )
    var m = count if replace else n
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var rows = ctx.enqueue_create_buffer[DType.int32](m)
    var scratch = ctx.enqueue_create_buffer[DType.int32](1 if replace else m)
    var keys = ctx.enqueue_create_buffer[DType.uint64](1 if replace else m)
    ctx.enqueue_function[utils_draw_kernel](
        rows.unsafe_ptr(), keys.unsafe_ptr(), key_lo(key), key_hi(key),
        Int32(n), Int32(m), Int32(1) if replace else Int32(0),
        grid_dim=(ceildiv(m, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    var out: List[Int32]
    if replace:
        ctx.synchronize()
        out = _download_i32(ctx, rows, m)
    elif _permutation_order_device(ctx, n, keys, rows, scratch, tpb):
        ctx.synchronize()
        out = _download_i32(ctx, rows, count)
    else:
        ctx.synchronize()
        out = _download_i32(ctx, scratch, count)
    _ = scratch^
    _ = rows^
    _ = keys^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^
    return out^


# Apple FAST default ON by owner decision, 2026-10-06: enable gather with
# F04 paired completion and F19 tiled gather (details and full evidence below).
# Combined B/A: Istella 0.90023, taxi 0.93010; exact output/index hashes match.
# One excluded warmup + one scored sample/arm is the accepted decision policy.
# Limits: both full-data arms used gather; the old gather-OFF default was NOT
# retimed. This is an explicit promotion of the measured combined configuration,
# not a measured speedup versus that old default. IDENTICAL is unchanged;
# NVIDIA/AMD do not execute these Apple FAST switches or vote on this decision.
# Later AF.X.complete-proposed full pairs (55a815e13) are a separate combined
# experiment: Istella candidate/baseline time=0.999712, Taxi=1.020928, one
# warmup+score/arm. Both arms have equal output hashes and task metrics;
# Istella fails the matched-opponent mean-shift gate in BOTH arms (inherited
# deficit), while Taxi passes. These results do not isolate or reverse F04/F19.
# Combined decision/receipt IDs: tools/six_lane_catalog.py, beside the complete
# configuration; retained-pairs.json and apple-qr-resample-source-diagnosis.json
# under experiments/six_lane_integration/measurements/20261006/. Defaults below
# retain the earlier six-pair promotion and its explicit gather-OFF limitation.
# Historical MIXED timing, 2026-10-04, compiled 7eacaa2b2 (then default OFF):
# resample-gpu-recovered-q-r2-20261004: exact output/draw/refusal/lifetime
# gates PASS with actual native reach. Timing harness 0c7066aae, r2 tags:
# taxi A68.488292 -> B58.820584 ms; istella A390.820083 -> B805.391583 ms.
# Both output checks PASS; matched board warmup + one scored call/arm.
# Historical wide-row regression retained; no dataset-specific switch.
# Initial metadata failures produced NO scores. Full receipt hashes are in
# docs/apple-fast/ab/resample-gpu-recovery.md@d1c4050591.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C11_DRAW_GATHER (opt-in IDENTICAL arm, no A/B recorded; non-owner site, owner expdel2-07-base) folded to False 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C11_DRAW_GATHER.expdel2-37-series.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_GATHER_OFF (old path, EXP:1131 reconciled; the FAST + Apple gather default kept) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_GATHER_OFF.patch; record in docs/TOMBSTONES.md.
# The gate RESAMPLE_GPU_GATHER (FAST + Apple only) is gone (lane
# gd-rf-resample, 2026-11-25): resample.resample gathers its rows on the
# device on EVERY GPU image, vendor and tier (`resample_rows_device`), the
# GPU-path rule (no host row gather inside a GPU call). The F04 numbers above
# stay as the record of the Apple FAST decision that first moved it there.


# Pair independent array transfers on one stream. Source/output DeviceBuffers
# remain owned until the single completion; direct host transport avoids a
# second packed copy. This is default-on and applies to the supported
# float32 all-GPU gather entrance, never the hybrid narrow route.
# Full M3 FAST F04 resample, freeze 265872c29 (2026-10-06), one excluded
# warmup and one score per arm: all Istella 2,043,304 rows, A=1381.708 ms,
# B=1271.052 ms (0.91991); all taxi 5,250,086 rows, A=209.237 ms,
# B=199.579 ms (0.95384). Preparation, paired X/y draw and consumed outputs
# included. Exact full output/indices/repeat checks passed. Owner-approved ON
# with tiled gather; prior small-workload losses and unmeasured call shapes
# remain limitations. Explicit *_OFF flags take precedence over old opt-ins.
# Evidence: experiments/performance_ideas/measurements/full_ab_20261006/
# resample-full-summary.json; model is stateless, output/index hashes saved.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_WAIT_PAIR_OFF (old path beside the Apple FAST default, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_WAIT_PAIR_OFF.patch; record in docs/TOMBSTONES.md.
# RESAMPLE_FAST_WAIT_PAIR (the switch between this one-completion form and a
# per-array pinned-staging loop that no build reached: both switches were the
# same FAST + Apple condition) is gone with RESAMPLE_GPU_GATHER (lane
# gd-rf-resample): the one-completion form above is the device gather's only
# form, `_resample_rows_gather`.

# F19 M3 2026-10-06 public resample shapes(1,37)/(3,129)/(1,7,67):
# B/A1.0402/0.9868/1.7701, quality equal, one warmup+score. Historical losses.
# Full M3 FAST F19, freeze 265872c29: all Istella rows A=1268.163 ms,
# B=1233.142 ms (0.97238); all taxi rows A=195.661 ms, B=190.365 ms
# (0.97293). One excluded warmup/one score; exact output/indices/repeat PASS.
# Combined WAIT_PAIR+TILED versus GATHER-only was also measured on full data:
# Istella 1379.800 -> 1242.142 ms (0.90023), taxi 212.941 -> 198.057 ms
# (0.93010), exact checks PASS. Owner-approved ON with WAIT_PAIR and GATHER;
# these are scoped gather-enabled comparisons, with no fresh gather-OFF
# control. Earlier small-workload losses remain. F19 permutation stays OFF.
# Evidence beside the F04 summary: resample-combined-summary.json and boards.
# Decision: resample-promotion.json in the same evidence directory.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_TILED_GATHER_OFF (old path beside the Apple FAST default, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_TILED_GATHER_OFF.patch; record in docs/TOMBSTONES.md.
comptime RESAMPLE_FAST_TILED_GATHER = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU)


def _resample_rows_gather(
    ctx: DeviceContext, mut rows: DeviceBuffer[DType.int32], n: Int, count: Int, idx_dst: Int,
    srcs: List[Int], dsts: List[Int], words: List[Int], slots: List[Int],
) raises:
    """Rows `rows[0, count)` of every array `a` with `words[a] > 0` (its rows
    as `words[a]` 4-byte words) gathered ON THE DEVICE into the caller's
    output `dsts[a]` (count x words[a] words), downloaded once each; the
    `count` row numbers into the caller's int32 buffer `idx_dst` when it is
    not 0 (the caller gathers an array the device cannot hold, an object or
    an odd-width row, with them). The source is the resident store's slot
    `slots[a]` of the caller's buffer (inside a `resident()` scope: read in
    place) or one upload from `srcs[a]`. A word is copied, never converted:
    the outputs are the bytes a host gather of the same rows writes. One
    completion for every array (the F04 pairing above)."""
    if idx_dst != 0:
        ctx.enqueue_copy(dst_ptr=i32_ptr(idx_dst), src_buf=rows.create_sub_buffer[DType.int32](0, count))
    var keep = List[DeviceBuffer[DType.float32]]()
    for a in range(len(srcs)):  # driver-loop: over the gathered arrays (argument spans)
        var d = words[a]
        if d <= 0:
            continue
        var source: DeviceBuffer[DType.float32]
        if slots[a] >= 0:
            source = resample_store_buffer(slots[a], n * d)
        else:
            source = ctx.enqueue_create_buffer[DType.float32](n * d)
            ctx.enqueue_copy(dst_buf=source, src_ptr=f32_ptr(srcs[a]))
        var output = ctx.enqueue_create_buffer[DType.float32](count * d)
        comptime if RESAMPLE_FAST_TILED_GATHER:
            ctx.enqueue_function[gather_rows_tiled_f32_kernel](
                output.unsafe_ptr(), source.unsafe_ptr(), rows.unsafe_ptr(), Int32(count), Int32(d),
                grid_dim=(ceildiv(d, GATHER_COLS), ceildiv(count, GATHER_ROWS), 1), block_dim=(256, 1, 1),
            )
        else:
            ctx.enqueue_function[gather_rows_f32_kernel](
                output.unsafe_ptr(), source.unsafe_ptr(), rows.unsafe_ptr(), Int32(count), Int32(d),
                grid_dim=(ceildiv(count * d, 256), 1, 1), block_dim=(256, 1, 1),
            )
        ctx.enqueue_copy(dst_ptr=f32_ptr(dsts[a]), src_buf=output)
        keep.append(source^)
        keep.append(output^)
    ctx.synchronize()
    _ = keep^  # every source and output stays referenced until the one completion above


# F19 M3 permutation complete calls B/A2.0031/2.1569/1.0847 at509x3/521x129/997x67;
# resample control1.6429/0.6770/0.4746. Quality equal, one warmup+score; keep OFF.
# Evidence ab-20261006/repairs-54c1f35a5/F19; no unmeasured combination promotion.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_DEVICE_PERMUTE (opt-in FAST arm, F19 slower, no promotion) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_DEVICE_PERMUTE.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime RESAMPLE_FAST_DEVICE_PERMUTE removed; always False, nothing read it.)
# lane gd-rf-resample (2026-11-25): replace=False now gathers on the device
# too (`resample_rows_device`), by the GPU-path rule; the F19 numbers above
# are the Apple FAST record of that choice.
# TOMBSTONE: resample_gather_gpu, resample_permutation_gather_gpu, resample_gather_grouped (the FAST + Apple
# gather entrances reached through Python-list binding entries; replaced by `resample_rows_device`, every GPU
# image, through op 8 of the typed table) deleted 2026-11-25 by lane gd-rf-resample; code recoverable at the
# parent of that commit on lane/gd-resident-functions (no patch: never a define, AGENTS.md "Deleting an
# experiment" part 3).


def resample_rows_device(
    n: Int, count: Int, replace: Bool, seed: UInt64, idx_dst: Int,
    srcs: List[Int], dsts: List[Int], words: List[Int], slots: List[Int],
) raises:
    """`sklearn.utils.resample(*arrays, replace=..., n_samples=count,
    random_state=seed)` on the device (lane gd-rf-resample, 2026-11-25): the
    row numbers are `resample_indices_host`'s (the same draw launch, and for
    replace=False the same device order), never leave the device unless
    `idx_dst` asks for them, and every array with `words[a] > 0` is gathered
    there (`_resample_rows_gather`). Before, outside FAST + Apple, the rows
    were drawn here, downloaded, and gathered ON THE HOST by the public
    door. Gathered rows are copies: the bits do not change."""
    utils_validate(n, count, replace)
    if len(srcs) != len(dsts) or len(srcs) != len(words) or len(srcs) != len(slots):
        raise Error("resample: invalid gather array spans")
    if count <= 0:
        return
    var key = resample_key(seed, RESAMPLE_KIND_UTILS_REPLACE if replace else RESAMPLE_KIND_UTILS_PERMUTE)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var m = count if replace else n
    var rows = ctx.enqueue_create_buffer[DType.int32](m)
    var scratch = ctx.enqueue_create_buffer[DType.int32](1 if replace else n)
    var keys = ctx.enqueue_create_buffer[DType.uint64](1 if replace else n)
    ctx.enqueue_function[utils_draw_kernel](
        rows.unsafe_ptr(), keys.unsafe_ptr(), key_lo(key), key_hi(key),
        Int32(n), Int32(m), Int32(1) if replace else Int32(0),
        grid_dim=(ceildiv(m, 256), 1, 1), block_dim=(256, 1, 1),
    )
    var in_rows = True
    if not replace:
        in_rows = _permutation_order_device(ctx, n, keys, rows, scratch, 256)
    if in_rows:
        _resample_rows_gather(ctx, rows, n, count, idx_dst, srcs, dsts, words, slots)
    else:
        _resample_rows_gather(ctx, scratch, n, count, idx_dst, srcs, dsts, words, slots)
    _ = scratch^
    _ = rows^
    _ = keys^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^


#: Formerly `-D MOJOLEARN_RESAMPLE_FAST_GATHER_NARROW` (lane apple-fast-s-shap,
#: 2026-10-04; READY-AB, opt-in, FAST + Apple, removed unmeasured): resample(replace=True)'s
#: gather on the device for NARROW rows only. RESAMPLE_GPU_GATHER (above)
#: was mixed: taxi (11 floats = 44 B a row) 68.5 -> 58.8 ms, istella (220
#: floats = 880 B) 390.8 -> 805.4 ms. Why, from the Apple transfer costs
#: (memory metal-transfer-costs-on-apple): the host gather (numpy fancy
#: indexing, main's route) pays about one cache miss per row plus its
#: bytes, so narrow rows are latency-bound; the device route pays bytes:
#: a raw upload at ~30 GB/s and a raw download at ~3 GB/s. At 44 B a row the
#: download (~15 ms for 1M rows) undercuts ~1M row misses; at 880 B the
#: 880 MB download (~290 ms) loses to the host's streaming copy. The
#: crossover sits near 100-150 B a row, so arrays whose row is at most
#: GATHER_NARROW_MAX_BYTES gather here and wider ones keep the host gather
#: with the same indices. Also unlike RESAMPLE_GPU_GATHER: no pinned host
#: copies (raw upload from the caller's array, raw download into the
#: caller's output), and the indices come back in the same launch. The draw
#: is `resample_indices_replace_into`'s launch: the same integers, the same
#: rows, bit-identical outputs.
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_GATHER_NARROW, MOJOLEARN_RESAMPLE_GATHER_NARROW_BYTES (opt-in FAST arm and its width knob, EXP:1404 READY-AB, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6b87cc7de9.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_GATHER_NARROW.patch and experiments/removed/MOJOLEARN_RESAMPLE_GATHER_NARROW_BYTES.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime RESAMPLE_FAST_GATHER_NARROW removed; always False, nothing read it.)
# TOMBSTONE: GATHER_NARROW_MAX_BYTES, resample_gather_narrow (the stub left by the define's deletion above: it
# returned -1, "not taken", in every build; its door route and binding entries went with it) deleted 2026-11-25
# by lane gd-rf-resample: `resample_rows_device` gathers every row width on the device. Recoverable at the parent
# of that commit on lane/gd-resident-functions.
