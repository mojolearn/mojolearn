# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""`bootstrap`, `permutation_test` and `monte_carlo_integrate` on the host,
for a box with no GPU (the bootstrap, permutation-test and monte-carlo lanes
of the old tools/identity_break.py, at 838ad63a2e; lane/cpu-training-misc, 2026-09-15).

HOST ONLY. No DeviceContext, no kernel launch, nothing here imports
`max.gpu` or `std.gpu`. `resample/estimator.mojo` is the device path this
restates: its three entry points validate on the host, launch one block per
replicate (or per sample chunk), sort on the device, download, and finish on
the host. The host half (the validation, the point estimate, the interval,
the standard error, the p-value, the Monte Carlo finish) is ALREADY host
code, and this file calls the same functions it calls, in its order, from
the same modules (`resample/checks/intervals.mojo`, `resample/checks/
statistics.mojo`, `metrics/checks/pinned_sum.mojo`). The device half is
spelled a SECOND time here, from its kernels:

  `host_bootstrap_fold_statistic`
                    `bootstrap_stat_kernel` (`statistics.mojo:496`) through
                    `_chunked_sum` (`:299`): replicate `r` draws row
                    `draw_row_index(key, r, i, n)` at position `i`, and each
                    pass folds `ftz(x[row, col])`, `ftz(identical_mul(d, d))`
                    or `ftz(identical_mul(da, db))` with `d = ftz(v - centre)`
                    over the fixed 256-wide slab tree, chunk totals folded
                    ascending from `+0.0`. The centre is thread 0's mean
                    (`_block_broadcast`), the same float. The draws are
                    computed once per replicate and reused by every pass;
                    the kernel recomputes them, and a pure function of
                    `(key, r, i)` gives the same row either way.
  `host_bootstrap_order_statistic`
                    `materialize_resample_kernel` (`:597`), the device
                    segmented sort (`core/segmented_sort.mojo`, the LSD radix
                    over `float_to_sortable` keys) and `order_stat_kernel`
                    (`:631`): the quantile's three lines, or the trimmed
                    mean's cut and the same tree over the kept values.
  `host_sorted_by_key`
                    `_sort_segments` (`estimator.mojo:629`): ascending by the
                    twiddled key. Two values with one key are the same bits,
                    so any sort by the key returns the radix sort's bits.
  `host_permutation_statistic`
                    `perm_stat_kernel` (`:707`): the 64-bit keys
                    `draw_permutation_key(key, r, j)`, every position's rank
                    under the total order `(key, position)`
                    (`permutation_key_lt`; the kernel COUNTS, this sorts the
                    keys and counts only inside a tie, the same rank), then
                    the membership-masked trees over the original positions.
  `host_mc_partials`
                    `monte_carlo_chunk_kernel` (`:960`): chunk `c` holds
                    `mc_integrand` at samples `[c*256, (c+1)*256)`, one tree
                    total per chunk.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize

from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from core.segmented_sort import float_to_sortable
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from metrics.checks.pinned_sum import (
    PINNED_SUM_W,
    canonicalize_nan,
    chunk_count,
    host_fold_partials,
    host_tree_sum,
)
from core.resample_index_map import (
    RESAMPLE_KIND_BOOTSTRAP,
    RESAMPLE_KIND_BOOTSTRAP_SECOND,
    RESAMPLE_KIND_MONTE_CARLO,
    RESAMPLE_KIND_PERM_SAMPLES,
    RESAMPLE_KIND_UTILS_PERMUTE,
    RESAMPLE_KIND_UTILS_REPLACE,
    permutation_merge_place,
    utils_validate,
    draw_pair_flip,
    RESAMPLE_KIND_PERMUTATION,
    draw_permutation_key,
    draw_row_index,
    draw_uniform_in,
    resample_key,
    validate_positions,
)
from resample.resample_intervals import (
    ALT_TWO_SIDED,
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
    narrow_for_alternative,
    order_position,
    percentile_interval,
    permutation_pvalue,
)
from core.host_sort64 import host_sort_ids64
from core.resample_index_map import RESAMPLE_KIND_PERM_PAIRINGS
from randstreams.stream import rs_permutation_half
from resample.resample_statistics import (
    EXACT_PAIR_MAX,
    exact_pairing_map,
    host_pair_deviations,
    host_products,
    pair_correlation,
    pair_spread,
    perm_split_validate,
    redrawn_pairs_validate,
    pair_partner,
    perm_order_validate,
    perm_order_words,
    perm_pairs_validate,
    perm_samples_stat_validate,
    perm_samples_validate,
    perm_unpaired_refusal,
    exact_choice,
    perm_nan_join,
    perm_nan_mark,
    PERM_HOLDS_INFINITY,
    perm_not_finite,
    perm_quantile_value,
    quantile_interpolate,
    quantile_lower_index,
    quantile_position,
    EXACT_MINOR_MAX,
    exact_flip,
    exact_minor_positions,
    MC_DIMS,
    MC_F_CONST,
    MC_F_SUM,
    STAT_DIFF_MEANS,
    STAT_MEAN,
    STAT_PEARSON,
    STAT_QUANTILE,
    STAT_STD,
    STAT_TRIMMED_MEAN,
    _mean_of_sum,
    mc_box_volume,
    mc_finish_host,
    quantile_of_sorted_host,
    stat_columns_needed,
    stat_name,
    stat_needs_sort,
    trim_count,
)


# ===========================================================================
# Results, the device entry points' structs without the device
# ===========================================================================


@fieldwise_init
struct HostBootstrapResult(Movable):
    """`estimator.mojo::BootstrapResult`."""

    var point_estimate: Float32
    var distribution: List[Float32]
    var sorted_distribution: List[Float32]
    var standard_error: Float32
    var interval: Interval
    var order_low: Int
    var order_high: Int


@fieldwise_init
struct HostPermutationResult(Movable):
    """`estimator.mojo::PermutationResult`."""

    var observed: Float32
    var null_distribution: List[Float32]
    var pvalue: PValue


@fieldwise_init
struct HostMonteCarloResult(ImplicitlyCopyable, Movable):
    """`estimator.mojo::MonteCarloResult`."""

    var integral: Float32
    var mean: Float32
    var volume: Float32


# ===========================================================================
# The kernel tree
# ===========================================================================


def host_chunk_partials(values: List[Float32], n: Int) -> List[Float32]:
    """One `virtual_block_sum` total per `PINNED_SUM_W` chunk of
    `values[0:n]`: slot `t` of chunk `c` holds `ftz(values[c*W + t])`
    (`+0.0` past `n`), the halving tree `slab[t] = ftz(slab[t] +
    slab[t + step])` (`pinned_sum.mojo:108-135`)."""
    var chunks = chunk_count(n)
    var partials = List[Float32](capacity=chunks)
    var slab = List[Float32](length=PINNED_SUM_W, fill=Float32(0.0))
    for c in range(chunks):
        for t in range(PINNED_SUM_W):
            var i = c * PINNED_SUM_W + t
            slab[t] = ftz(values[i]) if i < n else Float32(0.0)
        partials.append(_halving_tree(slab))
    return partials^


@always_inline
def _halving_tree(mut slab: List[Float32]) -> Float32:
    """`virtual_block_sum`'s halving tree over one filled `PINNED_SUM_W`
    slab, `slab[t] = ftz(slab[t] + slab[t + step])`; returns `slab[0]`.
    The one body of `host_chunk_partials` and `host_mc_partials`."""
    var step = PINNED_SUM_W // 2
    while step > 0:
        for t in range(step):
            slab[t] = ftz(slab[t] + slab[t + step])
        step //= 2
    return slab[0]


def host_kernel_fold(values: List[Float32], n: Int) -> Float32:
    """A kernel's whole fold: the chunk totals, then thread 0's ascending
    chain from `+0.0` through `ftz` (`_chunked_sum`'s `acc`)."""
    var partials = host_chunk_partials(values, n)
    return host_fold_partials(partials, chunk_count(n))


def host_sorted_by_key(values: List[Float32], base: Int, m: Int) -> List[Float32]:
    """`values[base : base + m]` ascending by `float_to_sortable`, the
    device radix sort's key (`core/segmented_sort.mojo:101`). The key is a
    bijection of the bits, so the sorted keys invert to the sorted values."""
    var keys = List[UInt32](capacity=m)
    for i in range(m):
        keys.append(float_to_sortable(bitcast[DType.uint32](values[base + i])))
    sort(keys)
    var out = List[Float32](capacity=m)
    for i in range(m):
        var k = keys[i]
        var bits: UInt32
        if (k & UInt32(0x80000000)) != UInt32(0):
            bits = k & UInt32(0x7FFFFFFF)
        else:
            bits = ~k
        out.append(bitcast[DType.float32](bits))
    return out^


# ===========================================================================
# The bootstrap replicate
# ===========================================================================


def _replicate_column(
    x: List[Float32], rows: List[Int], n: Int, n_features: Int, col: Int
) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(ftz(x[rows[i] * n_features + col]))
    return out^


def _replicate_rows(key: UInt64, r: Int, n: Int) -> List[Int]:
    var rows = List[Int](capacity=n)
    for i in range(n):
        rows.append(Int(draw_row_index(key, r, i, Int32(n))))
    return rows^


def host_bootstrap_fold_statistic(
    x: List[Float32], n: Int, n_features: Int, key: UInt64, r: Int, stat: Int
) -> Float32:
    """`bootstrap_stat_kernel[stat]`'s `theta[r]` for mean, std, pearson and
    diff_means: replicate r's drawn columns through the one host body
    (`host_fold_columns`, lane w602a)."""
    var rows = _replicate_rows(key, r, n)
    var a = _replicate_column(x, rows, n, n_features, 0)
    var b = List[Float32]()
    if stat == STAT_DIFF_MEANS or stat == STAT_PEARSON:
        b = _replicate_column(x, rows, n, n_features, 1)
    return host_fold_columns[False](a, b, n, stat, -1)


def host_bootstrap_order_statistic(
    x: List[Float32], n: Int, n_features: Int, key: UInt64, r: Int, stat: Int,
    q_or_prop: Float32,
) -> Float32:
    """`materialize_resample_kernel` + the segment sort + `order_stat_kernel`
    for replicate `r`."""
    var rows = _replicate_rows(key, r, n)
    var vals = _replicate_column(x, rows, n, n_features, 0)
    var s = host_sorted_by_key(vals, 0, n)
    return host_order_value(s, n, stat, q_or_prop)


def host_order_value(s: List[Float32], m: Int, stat: Int, q_or_prop: Float32) -> Float32:
    """`order_stat_kernel[stat]`'s value of one SORTED segment `s[0:m]`: the
    quantile's three lines, or the trimmed mean's cut and the kernel's tree
    over the kept values. The one host body of a bootstrap replicate's order
    statistic and (lane w602, T2) of a jackknife row's (`host_jackknife`)."""
    if stat == STAT_QUANTILE:
        return canonicalize_nan(quantile_of_sorted_host(s, 0, m, q_or_prop))
    var k = trim_count(m, q_or_prop)
    var kept = m - 2 * k
    if kept < 1:
        return canonicalize_nan(Float32(0.0) / Float32(0.0))
    var keptv = List[Float32](capacity=kept)
    for i in range(kept):
        keptv.append(ftz(s[k + i]))
    return canonicalize_nan(_mean_of_sum(host_kernel_fold(keptv, kept), kept))


def host_point_estimate(
    x: List[Float32], n: Int, n_features: Int, stat: Int, q_or_prop: Float32
) raises -> Float32:
    """`estimator.mojo::point_estimate_host` (`:537`), line for line, with
    `host_sorted_by_key` for its stable insertion sort (the same bits)."""
    var a = List[Float32](capacity=n)
    for i in range(n):
        a.append(ftz(x[i * n_features]))
    var b = List[Float32]()
    if stat_columns_needed(stat) > 1:  # (the one-column statistics read `a` alone)
        b = List[Float32](capacity=n)
        for i in range(n):
            b.append(ftz(x[i * n_features + 1]) if n_features > 1 else Float32(0.0))

    if stat == STAT_MEAN:
        return _mean_of_sum(host_tree_sum(a, n), n)
    if stat == STAT_DIFF_MEANS:
        return ftz(
            _mean_of_sum(host_tree_sum(a, n), n)
            - _mean_of_sum(host_tree_sum(b, n), n)
        )
    if stat == STAT_STD:
        var m = _mean_of_sum(host_tree_sum(a, n), n)
        var sq = List[Float32](capacity=n)
        for i in range(n):
            var d = ftz(a[i] - m)
            sq.append(ftz(identical_mul(d, d)))
        return ftz(
            identical_sqrt(
                ftz(identical_div(host_tree_sum(sq, n), Float32(n - 1)))
            )
        )
    if stat == STAT_PEARSON:
        # the replicate's own body over the sample as it stands (`pearson_point_kernel`)
        return host_fold_columns[False](a, b, n, STAT_PEARSON, -1)

    var s = host_sorted_by_key(a, 0, n)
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
    var keptv = List[Float32](capacity=kept)
    for i in range(kept):
        keptv.append(s[k + i])
    return _mean_of_sum(host_tree_sum(keptv, kept), kept)


def host_resample_tasks(count: Int, batch: Int, work: Int) -> Int:
    """The host column's task count over `count` independent replicates (`work` its scalar operations), at most SciPy's
    `batch` when one is given (lane w602a, T2; 0: None): each task holds one replicate's n words at a time, so `batch`
    bounds the replicates held at once. A pure split of independent replicates: the bits do not depend on it. Once
    per call."""
    var tasks = host_predict_task_count_work(count, work)
    if batch > 0 and tasks > batch:
        tasks = batch
    return tasks


@always_inline
def _host_view_sum[leave_out: Bool](v: List[Float32], n: Int, left_out: Int) -> Float32:
    """`host_kernel_fold` of the view's `n` terms: the terms as given, or (`leave_out`) with slot `left_out` +0.0
    (DEVIATION 1700: the same chunk slots, the same tree). The bootstrap's form is the old call, no copy."""
    comptime if leave_out:
        var kept = v.copy()
        kept[left_out] = Float32(0.0)
        return host_kernel_fold(kept, n)
    else:
        return host_kernel_fold(v, n)


def host_fold_columns[leave_out: Bool](
    a: List[Float32], b: List[Float32], n: Int, stat: Int, left_out: Int
) -> Float32:
    """THE ONE HOST BODY of the fold statistics (lane w602a, T2; it was written twice, as the bootstrap replicate's
    `host_bootstrap_fold_statistic` and the jackknife's `host_jackknife_one`): `resample_statistics.mojo`'s
    `resample_fold_value`, line for line, over the flushed columns `a` (and `b`: the second column, read by
    `diff_means` and `pearson` only) of `n` positions. `leave_out` False: a bootstrap replicate's drawn columns,
    divisor n. True: the sample's own columns with position `left_out` left out (its terms +0.0), divisor n - 1.
    A constant pearson column is the canonical NaN (DEVIATION 1696), its deviations are scaled (`pair_unit_scale`)."""
    var m = n
    comptime if leave_out:
        m = n - 1
    var sa = _host_view_sum[leave_out](a, n, left_out)
    var value = Float32(0.0)
    if stat == STAT_MEAN:
        value = _mean_of_sum(sa, m)
    elif stat == STAT_DIFF_MEANS:
        value = ftz(_mean_of_sum(sa, m) - _mean_of_sum(_host_view_sum[leave_out](b, n, left_out), m))
    elif stat == STAT_STD:
        var mb = _mean_of_sum(sa, m)
        var sq = List[Float32](capacity=n)
        for i in range(n):
            var d = ftz(a[i] - mb)
            sq.append(ftz(identical_mul(d, d)))
        value = ftz(identical_sqrt(ftz(identical_div(_host_view_sum[leave_out](sq, n, left_out), Float32(m - 1)))))
    else:
        var mx = _mean_of_sum(sa, m)
        var my = _mean_of_sum(_host_view_sum[leave_out](b, n, left_out), m)
        var out_at = -1
        comptime if leave_out:
            out_at = left_out
        var seen_a = Int32(0)
        var seen_b = Int32(0)
        var dx = host_pair_deviations(a, n, mx, out_at, seen_a)
        var dy = host_pair_deviations(b, n, my, out_at, seen_b)
        var sxy = _host_view_sum[leave_out](host_products(dx, dy, n), n, left_out)
        var sxx = _host_view_sum[leave_out](host_products(dx, dx, n), n, left_out)
        var syy = _host_view_sum[leave_out](host_products(dy, dy, n), n, left_out)
        value = pair_correlation(sxy, pair_spread(seen_a, sxx), pair_spread(seen_b, syy))
    return canonicalize_nan(value)


def host_jackknife(
    x: List[Float32], n: Int, n_features: Int, stat: Int, q_or_prop: Float32 = Float32(0.5)
) -> List[Float32]:
    """The `n` leave-one-out statistics, `jackknife_stat_kernel`'s output.
    Each owns one slot, so splitting the range over tasks changes nothing.
    The fold statistics: the sample's flushed columns, built ONCE per call,
    through the one host body with slot i left out (`host_fold_columns[True]`,
    lane w602a). Lane w602 (T2): the order statistics read column 0 sorted
    once (`host_sorted_by_key`, the device sort's order) with its j-th value
    left out (`order_stat_kernel[..., leave_out=True]`'s view),
    `host_order_value` of the n - 1 values (`order_stat_kernel`'s body): slot
    j is the statistic without the j-th SMALLEST value, the device's order.
    Memory: one row of n - 1 values per task."""
    var out = List[Float32](length=n, fill=Float32(0.0))
    var op = out.unsafe_ptr()
    var tasks = host_predict_task_count_work(n, 4 * n * n)
    var chunk = host_predict_chunk(n, tasks)
    var order = stat_needs_sort(stat)
    var sorted_col = List[Float32]()
    var col_a = List[Float32](capacity=n)
    var col_b = List[Float32]()
    for i in range(n):  # column 0 flushed, once per call
        col_a.append(ftz(x[i * n_features]))
    if order:
        sorted_col = host_sorted_by_key(col_a, 0, n)
    elif stat == STAT_DIFF_MEANS or stat == STAT_PEARSON:
        col_b = List[Float32](capacity=n)
        for i in range(n):  # column 1 flushed, once per call
            col_b.append(ftz(x[i * n_features + 1]))

    def _rows(c: Int) {imm op, imm chunk, imm n, imm stat, imm order, imm sorted_col, imm col_a, imm col_b, imm q_or_prop}:
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            if order:
                var row = List[Float32](capacity=n - 1)
                for t in range(n - 1):  # the sorted sample without its i-th value
                    row.append(sorted_col[t if t < i else t + 1])
                op.unsafe_store(i, host_order_value(row, n - 1, stat, q_or_prop))
            else:
                op.unsafe_store(i, host_fold_columns[True](col_a, col_b, n, stat, i))

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    return out^


def host_bootstrap(
    x: List[Float32],
    n: Int,
    n_features: Int,
    statistic: Int,
    n_resamples: Int,
    seed: UInt64,
    method: Int,
    confidence_level: Float32,
    alternative: Int,
    q_or_prop: Float32,
    r_first: Int,
    prior_at: Int = 0,
    n_prior: Int = 0,
    batch: Int = 0,
) raises -> HostBootstrapResult:
    """`estimator.mojo::bootstrap_host` (`:951`) without the device: the
    same refusals in the same order and words, the replicates restated
    above, then the host finish it runs. Lane w602 (T2): `n_prior` float32
    words at `prior_at` (SciPy's `bootstrap_result`) are the first values of
    the distribution, the replicates follow (`bootstrap_host_into`'s
    order); `n_resamples` may then be 0."""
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
    if len(x) < n * n_features:
        raise Error(
            "bootstrap: the sample holds "
            + String(len(x))
            + " values but n * n_features is "
            + String(n * n_features)
        )
    for i in range(n * n_features):
        var v = x[i]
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
    elif statistic != STAT_MEAN and statistic != STAT_STD and statistic != STAT_PEARSON and statistic != STAT_DIFF_MEANS:
        # `_launch_bootstrap_stat_at`'s last arm (`estimator.mojo:298`).
        raise Error(
            "resample: statistic '"
            + stat_name(statistic)
            + "' has no fold arm; the order statistics go through the sort"
            " path (bootstrap_order_statistic)"
        )

    var key = resample_key(seed, RESAMPLE_KIND_BOOTSTRAP)
    var dist = List[Float32](length=total, fill=Float32(0.0))
    if n_prior > 0:
        var pp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=prior_at)
        for i in range(n_prior):  # bootstrap_result's values, first (one copy each, once per call)
            dist[i] = pp[unsafe_offset=i]
    var dp = dist.unsafe_ptr().unsafe_offset(n_prior)
    var tasks = host_resample_tasks(n_resamples, batch, 32 * n_resamples * n)
    var chunk = host_predict_chunk(n_resamples, tasks)
    var needs_sort = stat_needs_sort(statistic)
    # A replicate reads only the sample and its global replicate id, and owns
    # exactly one output slot.  Splitting contiguous replicate ranges changes
    # no statement inside a replicate; MOJOLEARN_CPU_THREADS=1 is the serial
    # form of this same walk.

    def _replicates(c: Int) {imm x, imm dp, imm chunk, imm n_resamples, imm n, imm n_features, imm key, imm r_first, imm statistic, imm q_or_prop, imm needs_sort}:
        var lo = c * chunk
        var hi = min(lo + chunk, n_resamples)
        for rr in range(lo, hi):
            if needs_sort:
                dp.unsafe_store(rr, host_bootstrap_order_statistic(
                    x, n, n_features, key, r_first + rr, statistic, q_or_prop
                ))
            else:
                dp.unsafe_store(rr, host_bootstrap_fold_statistic(
                    x, n, n_features, key, r_first + rr, statistic
                ))

    if n_resamples > 0:
        if tasks == 1:
            _replicates(0)
        else:
            host_parallelize(_replicates, tasks)
    var sorted_dist = host_sorted_by_key(dist, 0, total)

    var theta_hat = host_point_estimate(x, n, n_features, statistic, q_or_prop)
    var alpha = alpha_for(confidence_level, alternative)
    var interval: Interval
    var lvl_lo = alpha
    var lvl_hi = ftz(Float32(1.0) - alpha)
    if method == METHOD_BASIC:
        interval = basic_interval(sorted_dist, total, alpha, theta_hat)
    elif method == METHOD_BCA:
        var z0p = bca_bias_percentile(sorted_dist, total, theta_hat)
        var jack = host_jackknife(x, n, n_features, statistic, q_or_prop)
        var ends = bca_interval(
            sorted_dist, total, alpha, z0p, bca_acceleration(jack, n)
        )
        interval = ends.interval
        lvl_lo = ends.alpha_1
        lvl_hi = ends.alpha_2
    else:
        interval = percentile_interval(sorted_dist, total, alpha)
    interval = narrow_for_alternative(interval, alternative)
    # (lane w602a: a NaN level, the degenerate BCa answer, is position -1, never an Int of a NaN)
    var pos_lo = order_position(total, lvl_lo)
    var pos_hi = order_position(total, lvl_hi)
    var se = distribution_standard_error(dist, total)
    return HostBootstrapResult(
        theta_hat, dist^, sorted_dist^, se, interval, pos_lo, pos_hi
    )


def _host_unpaired_validate(
    x: List[Float32], n_x: Int, y: List[Float32], n_y: Int, n_resamples: Int,
    method: Int, confidence_level: Float32, r_first: Int, n_prior: Int = 0,
) raises:
    """`estimator.mojo::_unpaired_validate`, word for word (lane w602: n_resamples 0 with a prior)."""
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
    if len(x) < n_x or len(y) < n_y:
        raise Error("bootstrap: paired=False: a sample holds fewer values than its n")
    for k in range(2):
        var m = n_x if k == 0 else n_y
        for i in range(m):
            var v = x[i] if k == 0 else y[i]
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


def _host_redrawn_pearson(x: List[Float32], y: List[Float32], n: Int, key: UInt64, r: Int) -> Float32:
    """Replicate `r` of the unpaired bootstrap of `pearson` (`_arranged_place`'s PERM_SRC_REDRAWN)."""
    var a = List[Float32](capacity=n)
    var b = List[Float32](capacity=n)
    for i in range(n):
        a.append(ftz(x[Int(draw_row_index(key, r, i, Int32(n)))]))
        b.append(ftz(y[Int(draw_row_index(key, r, n + i, Int32(n)))]))
    return canonicalize_nan(host_fold_columns[False](a, b, n, STAT_PEARSON, -1))


def _host_pearson_as_given(x: List[Float32], y: List[Float32], n: Int) -> Float32:
    """The same of the samples as they stand (PERM_SRC_STANDS): the point estimate."""
    var a = List[Float32](capacity=n)
    var b = List[Float32](capacity=n)
    for i in range(n):
        a.append(ftz(x[i]))
        b.append(ftz(y[i]))
    return canonicalize_nan(host_fold_columns[False](a, b, n, STAT_PEARSON, -1))


def host_bootstrap_unpaired(
    x: List[Float32],
    n_x: Int,
    y: List[Float32],
    n_y: Int,
    n_resamples: Int,
    seed: UInt64,
    method: Int,
    confidence_level: Float32,
    alternative: Int,
    r_first: Int,
    prior_at: Int = 0,
    n_prior: Int = 0,
    batch: Int = 0,
    statistic: Int = STAT_DIFF_MEANS,
) raises -> HostBootstrapResult:
    """`estimator.mojo::bootstrap_unpaired_host` without the device: each
    replicate's two means are `host_bootstrap_fold_statistic`'s `mean` arm
    under the two keys, the difference one flushed subtraction; of `pearson`,
    `_host_redrawn_pearson`. Lane w602
    (T2): bootstrap_result's `n_prior` values first, as `host_bootstrap`."""
    _host_unpaired_validate(x, n_x, y, n_y, n_resamples, method, confidence_level, r_first, n_prior)
    var pairs = statistic == STAT_PEARSON
    if pairs:
        redrawn_pairs_validate(n_x, n_y, r_first + n_resamples if n_resamples > 0 else 0, method == METHOD_BCA)
    var total = n_prior + n_resamples
    var kx = resample_key(seed, RESAMPLE_KIND_BOOTSTRAP)
    var ky = resample_key(seed, RESAMPLE_KIND_BOOTSTRAP_SECOND)
    var dist = List[Float32](length=total, fill=Float32(0.0))
    if n_prior > 0:
        var pp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=prior_at)
        for i in range(n_prior):  # bootstrap_result's values, first (one copy each, once per call)
            dist[i] = pp[unsafe_offset=i]
    var dp = dist.unsafe_ptr().unsafe_offset(n_prior)
    var tasks = host_resample_tasks(n_resamples, batch, 32 * n_resamples * (n_x + n_y))
    var chunk = host_predict_chunk(n_resamples, tasks)

    def _replicates(c: Int) {imm x, imm y, imm dp, imm chunk, imm n_resamples, imm n_x, imm n_y, imm kx, imm ky, imm r_first, imm pairs}:
        var lo = c * chunk
        var hi = min(lo + chunk, n_resamples)
        if pairs:
            for rr in range(lo, hi):
                dp.unsafe_store(rr, _host_redrawn_pearson(x, y, n_x, kx, r_first + rr))
            return
        for rr in range(lo, hi):
            var a = host_bootstrap_fold_statistic(x, n_x, 1, kx, r_first + rr, STAT_MEAN)
            var b = host_bootstrap_fold_statistic(y, n_y, 1, ky, r_first + rr, STAT_MEAN)
            dp.unsafe_store(rr, canonicalize_nan(ftz(a - b)))

    if n_resamples > 0:
        if tasks == 1:
            _replicates(0)
        else:
            host_parallelize(_replicates, tasks)
    var sorted_dist = host_sorted_by_key(dist, 0, total)
    var mx = Float32(0.0)
    var my = Float32(0.0)
    var theta_hat: Float32
    if pairs:  # (the two means are the difference's, and its BCa interval's, which pairs refuse)
        theta_hat = _host_pearson_as_given(x, y, n_x)
    else:
        mx = host_point_estimate(x, n_x, 1, STAT_MEAN, Float32(0.5))
        my = host_point_estimate(y, n_y, 1, STAT_MEAN, Float32(0.5))
        theta_hat = ftz(mx - my)
    var alpha = alpha_for(confidence_level, alternative)
    var interval: Interval
    var lvl_lo = alpha
    var lvl_hi = ftz(Float32(1.0) - alpha)
    if method == METHOD_BASIC:
        interval = basic_interval(sorted_dist, total, alpha, theta_hat)
    elif method == METHOD_BCA:
        var z0p = bca_bias_percentile(sorted_dist, total, theta_hat)
        var jxh = host_jackknife(x, n_x, 1, STAT_MEAN)
        var jyh = host_jackknife(y, n_y, 1, STAT_MEAN)
        var j0 = List[Float32](capacity=n_x)
        for i in range(n_x):
            j0.append(ftz(jxh[i] - my))
        var j1 = List[Float32](capacity=n_y)
        for i in range(n_y):
            j1.append(ftz(mx - jyh[i]))
        var ends = bca_interval(
            sorted_dist, total, alpha, z0p, bca_acceleration_two(j0, n_x, j1, n_y)
        )
        interval = ends.interval
        lvl_lo = ends.alpha_1
        lvl_hi = ends.alpha_2
    else:
        interval = percentile_interval(sorted_dist, total, alpha)
    interval = narrow_for_alternative(interval, alternative)
    var pos_lo = order_position(total, lvl_lo)
    var pos_hi = order_position(total, lvl_hi)
    var se = distribution_standard_error(dist, total)
    return HostBootstrapResult(
        theta_hat, dist^, sorted_dist^, se, interval, pos_lo, pos_hi
    )


@always_inline
def _host_arrange(
    x: List[Float32], y: List[Float32], two: Bool, i: Int, flip: Bool, mut ax: List[Float32], mut ay: List[Float32]
):
    """Pair `i` of a 'samples' arrangement (`perm_samples_kernel`'s lane): two samples trade their values when
    `flip`, one sample's value changes sign."""
    var a = ftz(x[i])
    if two:
        var b = ftz(y[i])
        ax[i] = b if flip else a
        ay[i] = a if flip else b
    else:
        ax[i] = -a if flip else a


def host_permutation_samples(
    x: List[Float32],
    y: List[Float32],
    two: Bool,
    n_resamples: Int,
    seed: UInt64,
    alternative: Int,
    r_first: Int,
    exact: Int = 0,
    batch: Int = 0,
) raises -> HostPermutationResult:
    """`estimator.mojo::permutation_samples_host` without the device: each
    replicate's arranged columns (`perm_samples_kernel`'s lanes) folded by
    `host_kernel_fold`, the kernel's tree and chain. Lane w602 (T2): `exact >
    0` (SciPy's 2**n, passed as n_resamples): replicate r is arrangement r
    (`exact_flip`, the kernel's exact arm), the p-value without the `+1`."""
    perm_samples_validate(len(x), len(y), two, n_resamples, r_first)
    var n = len(x)
    var key = resample_key(seed, RESAMPLE_KIND_PERM_SAMPLES)
    var null_dist = List[Float32](length=n_resamples, fill=Float32(0.0))
    var np_ = null_dist.unsafe_ptr()
    var tasks = host_resample_tasks(n_resamples, batch, 32 * n_resamples * n)
    var chunk = host_predict_chunk(n_resamples, tasks)

    def _replicates(c: Int) {imm x, imm y, imm two, imm np_, imm chunk, imm n_resamples, imm n, imm key, imm r_first, imm exact}:
        var lo = c * chunk
        var hi = min(lo + chunk, n_resamples)
        var ax = List[Float32](length=n, fill=Float32(0.0))
        var ay = List[Float32](length=n, fill=Float32(0.0))
        for rr in range(lo, hi):
            var r = r_first + rr
            # lane w602 (T2): the exact test's arrangement or the drawn coins, chosen once per replicate (the
            # sampled path's inner loop is the old one, plus nothing)
            if exact > 0:
                for i in range(n):
                    _host_arrange(x, y, two, i, exact_flip(rr, n, i), ax, ay)
            else:
                for i in range(n):
                    _host_arrange(x, y, two, i, draw_pair_flip(key, r, i), ax, ay)
            var value = _mean_of_sum(host_kernel_fold(ax, n), n)
            if two:
                value = ftz(value - _mean_of_sum(host_kernel_fold(ay, n), n))
            np_.unsafe_store(rr, canonicalize_nan(value))

    if tasks == 1:
        _replicates(0)
    else:
        host_parallelize(_replicates, tasks)
    var vx = List[Float32](capacity=n)
    for i in range(n):
        vx.append(ftz(x[i]))
    var observed = _mean_of_sum(host_tree_sum(vx, n), n)
    if two:
        var vy = List[Float32](capacity=n)
        for i in range(n):
            vy.append(ftz(y[i]))
        observed = ftz(observed - _mean_of_sum(host_tree_sum(vy, n), n))
    observed = canonicalize_nan(observed)
    var pv = permutation_pvalue(null_dist, n_resamples, observed, alternative, 0 if exact > 0 else 1)
    return HostPermutationResult(observed, null_dist^, pv)


def _host_arranged_pearson(pool: List[Float32], n: Int, ranks: List[Int]) -> Float32:
    """`perm_samples_pearson_kernel`'s value: the pairs (a, b) of the 2 n pool, traded where position i has left the
    first sample (`ranks[i] >= n`), through the fold statistics' one host body."""
    var a = List[Float32](length=n, fill=Float32(0.0))
    var b = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        var trades = ranks[i] >= n
        a[i] = ftz(pool[n + i if trades else i])
        b[i] = ftz(pool[i if trades else n + i])
    return host_fold_columns[False](a, b, n, STAT_PEARSON, -1)


def _host_split_pearson(pool: List[Float32], n: Int, exact: Bool, key: UInt64, r: Int) -> Float32:
    """The same for the pool reassigned (`_arranged_place`'s PERM_SRC_PARTITION, or PERM_SRC_SHUFFLE)."""
    var a = List[Float32](capacity=n)
    var b = List[Float32](capacity=n)
    if exact:
        var ranks = host_exact_ranks(r, 2 * n, n)
        for j in range(2 * n):  # each sample's positions ascending
            if ranks[j] < n:
                a.append(ftz(pool[j]))
            else:
                b.append(ftz(pool[j]))
    else:
        var half = rs_permutation_half(UInt64(2 * n))
        for i in range(n):
            a.append(ftz(pool[pair_partner(key, r, 2 * n, half, i)]))
            b.append(ftz(pool[pair_partner(key, r, 2 * n, half, n + i)]))
    return host_fold_columns[False](a, b, n, STAT_PEARSON, -1)


def _host_holds_infinity(x: List[Float32], y: List[Float32], stat: Int) -> Bool:
    """Whether the samples of a quantile hold an infinity (`_perm_order_value`'s comptime arm `infinite`). Once per call."""
    return stat == STAT_QUANTILE and (
        perm_not_finite(host_list_ptr(x), len(x)) | perm_not_finite(host_list_ptr(y), len(y))) & PERM_HOLDS_INFINITY != 0


def _host_samples_value[infinite: Bool](pool: List[Float32], ranks: List[Int], n: Int, stat: Int) -> Float32:
    """The statistic of one 'samples' arrangement (`_launch_samples_stat`'s arms on the host): a rank word for every
    observation of the samples' pool."""
    if stat == STAT_PEARSON:
        return _host_arranged_pearson(pool, n, ranks)
    return host_permutation_statistic_ranked[infinite](pool, ranks, len(ranks), n, stat)


def host_perm_nan_part(mut x: List[Float32]) -> List[Float32]:
    """The marks of a sample, whose NaNs become 0 in it (`perm_nan_part_kernel`)."""
    var marks = List[Float32](capacity=len(x))
    for i in range(len(x)):
        marks.append(perm_nan_mark(x[i]))
        if x[i] != x[i]:
            x[i] = Float32(0.0)
    return marks^


def _host_nan_joined(
    var values: HostPermutationResult, marks: HostPermutationResult, alternative: Int, exact: Int
) raises -> HostPermutationResult:
    """An order statistic's null and observed value over samples whose NaNs are 0, NaN where the same rearrangement's
    marks are, and their p-value (`estimator.mojo::_perm_nan_join`; lane w793)."""
    var n = len(values.null_distribution)
    for i in range(n):
        values.null_distribution[i] = perm_nan_join(values.null_distribution[i], marks.null_distribution[i])
    values.observed = perm_nan_join(values.observed, marks.observed)
    values.pvalue = permutation_pvalue(
        values.null_distribution, n, values.observed, alternative, 0 if exact > 0 else 1
    )
    return values^


def host_permutation_undefined(
    x_in: List[Float32], y_in: List[Float32], two: Bool, statistic: Int, n_resamples: Int, seed: UInt64,
    alternative: Int, r_first: Int, exact: Int, batch: Int, q_or_prop: Float32, samples: Bool,
) raises -> HostPermutationResult:
    """The order statistics' tests of samples that hold a NaN (resample_statistics.mojo, DATA THAT ARE NOT FINITE):
    `host_permutation_test`, or (`samples`) `host_permutation_samples_stat`, twice, of the samples with 0 for each NaN
    and of their marks' mean."""
    var x = x_in.copy()
    var y = y_in.copy()
    var mark_x = host_perm_nan_part(x)
    var mark_y = host_perm_nan_part(y)
    if samples:
        return _host_nan_joined(
            host_permutation_samples_stat(x, y, two, statistic, n_resamples, seed, alternative, r_first, exact, batch,
                                          q_or_prop),
            host_permutation_samples_stat(mark_x, mark_y, two, STAT_MEAN, n_resamples, seed, alternative, r_first, exact,
                                          batch, q_or_prop),
            alternative, exact,
        )
    return _host_nan_joined(
        host_permutation_test(x, y, statistic, n_resamples, seed, alternative, r_first, exact, batch, q_or_prop),
        host_permutation_test(mark_x, mark_y, STAT_MEAN, n_resamples, seed, alternative, r_first, exact, batch),
        alternative, exact,
    )


def host_permutation_samples_stat[infinite: Bool = False](
    x: List[Float32], y: List[Float32], two: Bool, statistic: Int, n_resamples: Int, seed: UInt64, alternative: Int,
    r_first: Int, exact: Int = 0, batch: Int = 0, q_or_prop: Float32 = Float32(0.5), split: Bool = False,
) raises -> HostPermutationResult:
    """`estimator.mojo::permutation_samples_stat_host_into` without the device (lane w782): the pool x ++ y (one
    sample: x ++ -x), a pair's trade the rank words of its two positions (0 in the first sample, n out of it), the
    statistic the independent null's host body; the replicates split across the workers. y may hold more samples of n side
    by side (lane w793): a place's observation in the first sample is then the drawn or the enumerated sample's.
    `infinite` is this function's own choice."""
    comptime if not infinite:
        if _host_holds_infinity(x, y, statistic):
            return host_permutation_samples_stat[True](
                x, y, two, statistic, n_resamples, seed, alternative, r_first, exact, batch, q_or_prop, split
            )
    var n = len(x)
    perm_samples_validate(n, len(y), two, n_resamples, r_first, statistic != STAT_PEARSON)
    perm_samples_stat_validate(statistic, n, two, q_or_prop)
    if split:
        perm_split_validate(statistic, n, n_resamples, r_first)
    var samples = 1 + len(y) // n if two else 2
    var n_pooled = samples * n
    var pool = List[Float32](capacity=n_pooled)
    for i in range(n):
        pool.append(x[i])
    for i in range(n_pooled - n):
        pool.append(y[i] if two else -x[i])
    if stat_needs_sort(statistic):
        pool = host_perm_order_pool(pool, q_or_prop)
    var key = resample_key(seed, RESAMPLE_KIND_PERM_PAIRINGS if split else RESAMPLE_KIND_PERM_SAMPLES)
    var null_dist = List[Float32](length=n_resamples, fill=Float32(0.0))
    var np_ = null_dist.unsafe_ptr()
    var tasks = host_resample_tasks(n_resamples, batch, 32 * n_resamples * n_pooled)
    var chunk = host_predict_chunk(n_resamples, tasks)

    def _replicates(c: Int) {imm pool, imm np_, imm chunk, imm n_resamples, imm n, imm key, imm r_first, imm exact,
                             imm statistic, imm split, imm samples, imm n_pooled}:
        if split:
            for rr in range(c * chunk, min((c + 1) * chunk, n_resamples)):
                np_[unsafe_offset=rr] = _host_split_pearson(pool, n, exact > 0, key, rr if exact > 0 else r_first + rr)
            return
        if samples > 2:
            var taken = List[Int](length=n_pooled, fill=n)
            for rr in range(c * chunk, min((c + 1) * chunk, n_resamples)):
                for i in range(n):
                    var chosen = exact_choice(rr, n, i, samples) if exact > 0 else Int(
                        draw_row_index(key, r_first + rr, i, Int32(samples)))
                    for s in range(samples):
                        taken[s * n + i] = 0 if s == chosen else n
                np_[unsafe_offset=rr] = _host_samples_value[infinite](pool, taken, n, statistic)
            return
        var ranks = List[Int](length=2 * n, fill=0)
        for rr in range(c * chunk, min((c + 1) * chunk, n_resamples)):
            # the enumeration or the drawn coins, chosen once per replicate
            if exact > 0:
                for i in range(n):
                    ranks[i] = n if exact_flip(rr, n, i) else 0
            else:
                for i in range(n):
                    ranks[i] = n if draw_pair_flip(key, r_first + rr, i) else 0
            for i in range(n):
                ranks[n + i] = n - ranks[i]
            np_[unsafe_offset=rr] = _host_samples_value[infinite](pool, ranks, n, statistic)

    if tasks == 1:
        _replicates(0)
    else:
        host_parallelize(_replicates, tasks)
    var stands = List[Int](length=n_pooled, fill=0)
    for i in range(n, n_pooled):
        stands[i] = n
    var observed = _host_samples_value[infinite](pool, stands, n, statistic)
    var pv = permutation_pvalue(null_dist, n_resamples, observed, alternative, 0 if exact > 0 else 1)
    return HostPermutationResult(observed, null_dist^, pv)


# ===========================================================================
# The permutation replicate
# ===========================================================================


def host_permutation_ranks(key: UInt64, r: Int, n_pooled: Int) -> List[Int]:
    """Every pooled position's rank under replicate `r`'s total order
    `(draw_permutation_key(key, r, j), j)`, the count `perm_stat_kernel`'s
    phase 2 takes: the number of positions strictly below in that order."""
    var keys = List[UInt64](capacity=n_pooled)
    for j in range(n_pooled):
        keys.append(draw_permutation_key(key, r, j))
    var sorted_keys = keys.copy()
    sort(sorted_keys)
    var ranks = List[Int](capacity=n_pooled)
    for j in range(n_pooled):
        var kj = keys[j]
        # lower bound of kj: how many keys are strictly below it
        var lo = 0
        var hi = n_pooled
        while lo < hi:
            var mid = (lo + hi) // 2
            if sorted_keys[mid] < kj:
                lo = mid + 1
            else:
                hi = mid
        var rank = lo
        # a tie is broken by position (`permutation_key_lt`)
        if lo + 1 < n_pooled and sorted_keys[lo + 1] == kj:
            for l in range(j):
                if keys[l] == kj:
                    rank += 1
        ranks.append(rank)
    return ranks^


def host_permutation_statistic[infinite: Bool](
    pooled: List[Float32], key: UInt64, r: Int, n_pooled: Int, n_x: Int, stat: Int
) -> Float32:
    """`perm_stat_kernel[stat]`'s `null_dist[r]`."""
    var ranks = host_permutation_ranks(key, r, n_pooled)
    return host_permutation_statistic_ranked[infinite](pooled, ranks, n_pooled, n_x, stat)


def host_exact_ranks(k: Int, n_pooled: Int, n_x: Int) -> List[Int]:
    """Partition `k` of SciPy's exact enumeration (lane w602, T2;
    `perm_select_stat_kernel[exact=True]`'s membership) as rank words the ranked fold
    reads: 0 for a position of the first sample, n_x for the second (`rank <
    n_x` is the membership). The partition is `exact_minor_positions`, the
    device's thread-0 body."""
    var minor = List[Int32](length=EXACT_MINOR_MAX, fill=Int32(0))
    var mp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(minor.unsafe_ptr()))
    var s = exact_minor_positions(mp, k, n_pooled, n_x)
    var x_minor = n_x <= n_pooled - n_x
    var ranks = List[Int](length=n_pooled, fill=0 if not x_minor else n_x)
    for t in range(s):  # small-loop(the smaller sample's positions, at most 17)
        ranks[Int(minor[t])] = 0 if x_minor else n_x
    _ = len(minor)  # written through `mp` above
    return ranks^


def host_permutation_statistic_ranked[infinite: Bool](
    pooled: List[Float32], ranks: List[Int], n_pooled: Int, n_x: Int, stat: Int
) -> Float32:
    """The permutation statistic of the split `ranks[i] < n_x` (the first
    sample): the membership-masked trees over the original positions, the
    one host body of the sampled null (`host_permutation_ranks`) and the
    exact one (`host_exact_ranks`). An order statistic's `pooled` is
    `host_perm_order_pool`'s (`_perm_order_value` states the walk)."""
    if stat == STAT_QUANTILE or stat == STAT_TRIMMED_MEAN:
        var arg = pooled[3 * n_pooled]
        var cut = trim_count(n_x, arg)
        var h = quantile_position(n_x, arg)
        var lo = quantile_lower_index(h, n_x)
        var low = Float32(0.0)
        var high = Float32(0.0)
        var hi = min(lo + 1, n_x - 1)
        var trimmed = stat == STAT_TRIMMED_MEAN
        var kept = List[Float32](length=n_pooled if trimmed else 0, fill=Float32(0.0))  # (a quantile sums nothing)
        var rank = 0
        for k in range(n_pooled):  # the sorted places, ascending
            if ranks[Int(bitcast[DType.int32](pooled[2 * n_pooled + k]))] >= n_x:
                continue
            var v = ftz(pooled[n_pooled + k])
            if rank == lo:
                low = v
            if rank == hi:
                high = v
            if trimmed and rank >= cut and rank < n_x - cut:
                kept[k] = v
            rank += 1
        if stat == STAT_QUANTILE:
            # (+0.0: the device's value is a pinned sum with zeros, whose zero is +0)
            comptime if infinite:
                return canonicalize_nan(perm_quantile_value(
                    ftz(low + Float32(0.0)), ftz(high + Float32(0.0)), ftz(h - Float32(lo))
                ))
            else:
                return canonicalize_nan(quantile_interpolate(
                    ftz(low + Float32(0.0)), ftz(high + Float32(0.0)), ftz(h - Float32(lo))
                ))
        return canonicalize_nan(_mean_of_sum(host_kernel_fold(kept, n_pooled), n_x - 2 * cut))
    var n_y = n_pooled - n_x
    var vx = List[Float32](capacity=n_pooled)
    for i in range(n_pooled):
        vx.append(ftz(pooled[i]) if ranks[i] < n_x else Float32(0.0))
    var sum_x = host_kernel_fold(vx, n_pooled)
    var value = Float32(0.0)
    if stat == STAT_DIFF_MEANS:  # (the one statistic that reads the second sample)
        var vy = List[Float32](capacity=n_pooled)
        for i in range(n_pooled):
            vy.append(Float32(0.0) if ranks[i] < n_x else ftz(pooled[i]))
        value = ftz(_mean_of_sum(sum_x, n_x) - _mean_of_sum(host_kernel_fold(vy, n_pooled), n_y))
    elif stat == STAT_MEAN:
        value = _mean_of_sum(sum_x, n_x)
    else:
        var mx = _mean_of_sum(sum_x, n_x)
        var vs = List[Float32](capacity=n_pooled)
        for i in range(n_pooled):
            if ranks[i] < n_x:
                var dv = ftz(ftz(pooled[i]) - mx)
                vs.append(ftz(identical_mul(dv, dv)))
            else:
                vs.append(Float32(0.0))
        value = ftz(identical_sqrt(ftz(identical_div(host_kernel_fold(vs, n_pooled), Float32(n_x - 1)))))
    return canonicalize_nan(value)


def host_perm_order_pool(pooled: List[Float32], q_or_prop: Float32) -> List[Float32]:
    """`estimator.mojo::_perm_order_pool` (`perm_order_words`' layout) on the host: the pool, its values ascending,
    their positions, the parameter. The one sort of the call."""
    var n = len(pooled)
    var keys = List[Float64](length=n, fill=0.0)
    for i in range(n):
        keys[i] = Float64(ftz(pooled[i]))
    var ids = host_sort_ids64(rebind[MutPointer[Float64, MutUntrackedOrigin]](keys.unsafe_ptr()), n)
    _ = len(keys)  # read through its address above
    var words = List[Float32](capacity=perm_order_words(n))
    for i in range(n):
        words.append(pooled[i])
    for k in range(n):
        words.append(pooled[ids[k]])
    for k in range(n):
        words.append(bitcast[DType.float32](Int32(ids[k])))
    words.append(q_or_prop)
    return words^


def _host_pair_fold(dx: List[Float32], dy: List[Float32], at: List[Int]) -> Float32:
    """The pinned cross product of x's scaled deviations with y's in the order `at` (`perm_pairings_kernel`'s sum)."""
    var n = len(dx)
    var terms = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        terms[i] = ftz(identical_mul(dx[i], dy[at[i]]))
    return host_kernel_fold(terms, n)


def host_permutation_pairings(
    x: List[Float32], y: List[Float32], n_resamples: Int, seed: UInt64, alternative: Int, r_first: Int,
    exact: Int = 0, batch: Int = 0,
) raises -> HostPermutationResult:
    """`estimator.mojo::permutation_pairings_host_into` without the device (lane w777): the pairing of a replicate is
    `pair_partner`'s, or `exact_pairing_map`'s for the exact test; the replicates split across the workers."""
    var n = len(x)
    perm_pairs_validate(n, len(y), n_resamples, r_first)
    var fx = List[Float32](length=n, fill=Float32(0.0))
    var fy = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        fx[i] = ftz(x[i])
        fy[i] = ftz(y[i])
    var seen_x = Int32(0)
    var seen_y = Int32(0)
    # an order changes neither sample's scale, mean or spread: its deviations are made once
    var dx = host_pair_deviations(fx, n, _mean_of_sum(host_kernel_fold(fx, n), n), -1, seen_x)
    var dy = host_pair_deviations(fy, n, _mean_of_sum(host_kernel_fold(fy, n), n), -1, seen_y)
    var sxx = pair_spread(seen_x, host_kernel_fold(host_products(dx, dx, n), n))
    var syy = pair_spread(seen_y, host_kernel_fold(host_products(dy, dy, n), n))
    var observed = canonicalize_nan(pair_correlation(host_kernel_fold(host_products(dx, dy, n), n), sxx, syy))
    var key = resample_key(seed, RESAMPLE_KIND_PERM_PAIRINGS)
    var half = rs_permutation_half(UInt64(n))
    var null_dist = List[Float32](length=n_resamples, fill=Float32(0.0))
    var np_ = null_dist.unsafe_ptr()
    var tasks = host_resample_tasks(n_resamples, batch, 64 * n_resamples * n)
    var chunk = host_predict_chunk(n_resamples, tasks)

    def _replicates(c: Int) {imm dx, imm dy, imm np_, imm chunk, imm n_resamples, imm n, imm key, imm half, imm r_first,
                             imm exact, imm sxx, imm syy}:
        var at = List[Int](length=n, fill=0)
        var orders = List[Int32](length=3 * EXACT_PAIR_MAX, fill=Int32(0))
        for rr in range(c * chunk, min((c + 1) * chunk, n_resamples)):
            if exact > 0:
                exact_pairing_map(orders.unsafe_ptr(), rr, n)
                for i in range(n):
                    at[i] = Int(orders[i])
            else:
                for i in range(n):
                    at[i] = pair_partner(key, r_first + rr, n, half, i)
            np_[unsafe_offset=rr] = canonicalize_nan(pair_correlation(_host_pair_fold(dx, dy, at), sxx, syy))

    if tasks == 1:
        _replicates(0)
    else:
        host_parallelize(_replicates, tasks)
    var pv = permutation_pvalue(null_dist, n_resamples, observed, alternative, 0 if exact > 0 else 1)
    return HostPermutationResult(observed, null_dist^, pv)


def host_permutation_test[infinite: Bool = False](
    x: List[Float32],
    y: List[Float32],
    statistic: Int,
    n_resamples: Int,
    seed: UInt64,
    alternative: Int,
    r_first: Int,
    exact: Int = 0,
    batch: Int = 0,
    q_or_prop: Float32 = Float32(0.5),
) raises -> HostPermutationResult:
    """`estimator.mojo::permutation_test_host` (`:1191`) without the device.
    Lane w602 (T2): `exact > 0` (SciPy's n_max, passed as n_resamples) is the
    exact test: slot k is partition k (`host_exact_ranks`), no seed is read,
    the p-value drops the `+1`. `infinite` is this function's own choice (lane
    w793)."""
    comptime if not infinite:
        if _host_holds_infinity(x, y, statistic):
            return host_permutation_test[True](
                x, y, statistic, n_resamples, seed, alternative, r_first, exact, batch, q_or_prop
            )
    var n_x = len(x)
    var n_y = len(y)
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
    var pooled = List[Float32](capacity=n_pooled)
    for i in range(n_x):
        pooled.append(x[i])
    for i in range(n_y):
        pooled.append(y[i])
    if statistic == STAT_PEARSON:
        raise Error(perm_unpaired_refusal(statistic))  # `_launch_perm_stat_at`'s last arm
    var ordered = stat_needs_sort(statistic)
    if ordered:
        # lane w777: the pool with its one sorted order behind it
        perm_order_validate(statistic, n_x, q_or_prop)
        pooled = host_perm_order_pool(pooled, q_or_prop)

    var key = resample_key(seed, RESAMPLE_KIND_PERMUTATION)
    var null_dist = List[Float32](length=n_resamples, fill=Float32(0.0))
    var np = null_dist.unsafe_ptr()
    var tasks = host_resample_tasks(n_resamples, batch, 32 * n_resamples * n_pooled)
    var chunk = host_predict_chunk(n_resamples, tasks)
    # As above, the total order and both pinned folds remain wholly inside one
    # replicate.  Only independent output slots are assigned to workers.

    def _replicates(c: Int) {imm pooled, imm np, imm chunk, imm n_resamples, imm key, imm r_first, imm n_pooled, imm n_x, imm statistic, imm exact}:
        var lo = c * chunk
        var hi = min(lo + chunk, n_resamples)
        if exact > 0:
            # lane w602 (T2): partition rr of SciPy's enumeration, the branch taken once per task
            for rr in range(lo, hi):
                np.unsafe_store(rr, host_permutation_statistic_ranked[infinite](
                    pooled, host_exact_ranks(rr, n_pooled, n_x), n_pooled, n_x, statistic
                ))
        else:
            for rr in range(lo, hi):
                np.unsafe_store(rr, host_permutation_statistic[infinite](
                    pooled, key, r_first + rr, n_pooled, n_x, statistic
                ))

    if tasks == 1:
        _replicates(0)
    else:
        host_parallelize(_replicates, tasks)

    if ordered:
        # `_perm_order_observed`: the null's own body on the split as it stands
        var stands = List[Int](length=n_pooled, fill=0)
        for j in range(n_pooled):
            stands[j] = j
        var seen = host_permutation_statistic_ranked[infinite](pooled, stands, n_pooled, n_x, statistic)
        var share = permutation_pvalue(null_dist, n_resamples, seen, alternative, 0 if exact > 0 else 1)
        return HostPermutationResult(seen, null_dist^, share)

    # The observed statistic, `estimator.mojo:1299-1333`.
    var vx = List[Float32](capacity=n_pooled)
    for j in range(n_pooled):
        vx.append(ftz(pooled[j]) if j < n_x else Float32(0.0))
    var sx = host_tree_sum(vx, n_pooled)
    var observed: Float32
    if statistic == STAT_DIFF_MEANS:
        var vy = List[Float32](capacity=n_pooled)
        for j in range(n_pooled):
            vy.append(Float32(0.0) if j < n_x else ftz(pooled[j]))
        observed = ftz(_mean_of_sum(sx, n_x) - _mean_of_sum(host_tree_sum(vy, n_pooled), n_y))
    elif statistic == STAT_MEAN:
        observed = _mean_of_sum(sx, n_x)
    else:
        var mx = _mean_of_sum(sx, n_x)
        var sq = List[Float32](capacity=n_pooled)
        for j in range(n_pooled):
            if j < n_x:
                var d = ftz(ftz(pooled[j]) - mx)
                sq.append(ftz(identical_mul(d, d)))
            else:
                sq.append(Float32(0.0))
        observed = ftz(
            identical_sqrt(
                ftz(
                    identical_div(
                        host_tree_sum(sq, n_pooled), Float32(n_x - 1)
                    )
                )
            )
        )
    observed = canonicalize_nan(observed)
    var pv = permutation_pvalue(null_dist, n_resamples, observed, alternative, 0 if exact > 0 else 1)
    return HostPermutationResult(observed, null_dist^, pv)


# ===========================================================================
# Monte Carlo
# ===========================================================================


def host_mc_partials[
    f_id: Int
](
    lower: List[Float32], span: List[Float32], key: UInt64, i_first: Int, n_samples: Int
) -> List[Float32]:
    """`monte_carlo_chunk_kernel[f_id]`'s `partials`: `mc_integrand` at
    samples `[c*256, (c+1)*256)`, one tree per chunk. Each chunk owns one
    output slot and its tree is fixed by `n_samples` alone, so the chunks
    run as host tasks (`host_parallelize`) and the task count moves no bit;
    the caller folds the partials in ascending chunk order, the device's
    order. No sample list is materialised: each chunk draws its own 256."""
    var n_chunks = chunk_count(n_samples)
    var partials = List[Float32](length=n_chunks, fill=Float32(0.0))
    var pp = partials.unsafe_ptr()
    var tasks = host_predict_task_count_work(n_chunks, 32 * n_samples)
    var chunk = host_predict_chunk(n_chunks, tasks)

    def _chunks(w: Int) {imm lower, imm span, imm key, imm i_first, imm n_samples, imm n_chunks, imm pp, imm chunk}:
        var slab = List[Float32](length=PINNED_SUM_W, fill=Float32(0.0))
        var lo = w * chunk
        var hi = min(lo + chunk, n_chunks)
        for c in range(lo, hi):
            for t in range(PINNED_SUM_W):
                var i = c * PINNED_SUM_W + t
                if i >= n_samples:
                    slab[t] = Float32(0.0)
                    continue
                comptime if f_id == MC_F_CONST:
                    slab[t] = Float32(1.0)
                else:
                    var x0 = draw_uniform_in(key, i_first + i, 0, lower[0], span[0])
                    var x1 = draw_uniform_in(key, i_first + i, 1, lower[1], span[1])
                    comptime if f_id == MC_F_SUM:
                        slab[t] = ftz(x0 + x1)
                    else:
                        slab[t] = ftz(identical_mul(x0, x1))
            pp.unsafe_store(c, ftz(_halving_tree(slab)))

    if tasks == 1:
        _chunks(0)
    else:
        host_parallelize(_chunks, tasks)
    return partials^


def host_monte_carlo_integrate[
    f_id: Int
](
    lower: List[Float32],
    upper: List[Float32],
    n_samples: Int,
    seed: UInt64,
    i_first: Int,
) raises -> HostMonteCarloResult:
    """`estimator.mojo::monte_carlo_integrate_host` (`:1382`) without the
    device."""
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
    var key = resample_key(seed, RESAMPLE_KIND_MONTE_CARLO)
    var n_chunks = chunk_count(n_samples)
    var partials = host_mc_partials[f_id](lower, span, key, i_first, n_samples)
    var integral = mc_finish_host(partials, n_chunks, n_samples, volume)
    var mean = _mean_of_sum(host_fold_partials(partials, n_chunks), n_samples)
    return HostMonteCarloResult(integral, mean, volume)


def host_permutation_order(
    keys: MutPointer[UInt64, MutAnyOrigin],
    n: Int,
    a: MutPointer[Int32, MutAnyOrigin],
    b: MutPointer[Int32, MutAnyOrigin],
) -> Bool:
    """The host column of `estimator.mojo::_permutation_order_device`: the
    positions `0..n-1` in the total order `permutation_key_lt` over `keys`,
    the identity into `a`, then the SAME ceil(log2 n) merge passes, each
    pass's slots split over the host cores (every slot writes its own
    destination: `permutation_merge_place`, the device kernel's body).
    Returns True when the order ends in `a`, False when in `b`. The order
    is total, so the integers are the device's whatever the split."""
    # Every pass touches n slots with at most ceil(log2 n) search steps each.
    var steps = 1
    while (1 << steps) < n:
        steps += 1
    var tasks = host_predict_task_count_work(n, n * steps)
    var chunk = host_predict_chunk(n, tasks)

    def _identity(c: Int) {imm a, imm chunk, imm n}:
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            a[unsafe_offset=i] = Int32(i)

    if tasks == 1:
        _identity(0)
    else:
        host_parallelize(_identity, tasks)
    var width = 1
    var in_a = True
    # driver-loop: over the ceil(log2 n) merge passes
    while width < n:
        var src = a if in_a else b
        var dst = b if in_a else a

        def _pass(c: Int) {imm src, imm dst, imm keys, imm chunk, imm n, imm width}:
            var lo = c * chunk
            var hi = min(lo + chunk, n)
            for i in range(lo, hi):
                permutation_merge_place(dst, src, keys, n, width, i)

        if tasks == 1:
            _pass(0)
        else:
            host_parallelize(_pass, tasks)
        in_a = not in_a
        width *= 2
    return in_a


def host_resample_indices(n: Int, count: Int, replace: Bool, seed: UInt64) raises -> List[Int32]:
    """`estimator.mojo::resample_indices_host` without the device: the same
    draws position by position; replace=False the same total order, sorted
    by the device's merge passes split over the host cores
    (`host_permutation_order`; lane vdf-misc3 replaced the serial merge sort)."""
    utils_validate(n, count, replace)
    var key = resample_key(
        seed, RESAMPLE_KIND_UTILS_REPLACE if replace else RESAMPLE_KIND_UTILS_PERMUTE
    )
    if replace:
        # each draw a pure function of (key, i): its own slot, so the draws run as host tasks (lane core-owed-e; was
        # one serial loop over `count`) and the task count moves no bit
        var out = List[Int32](length=count, fill=Int32(0))
        var dp = out.unsafe_ptr()
        var rt = host_predict_task_count_work(count, 32 * count)
        var rc = host_predict_chunk(count, rt)

        def _rows(c: Int) {imm dp, imm key, imm rc, imm count, imm n}:
            for i in range(c * rc, min((c + 1) * rc, count)):
                dp.unsafe_store(i, draw_row_index(key, 0, i, Int32(n)))

        if rt == 1:
            _rows(0)
        else:
            host_parallelize(_rows, rt)
        return out^
    var kl = List[UInt64](length=n, fill=UInt64(0))
    var kp = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(kl.unsafe_ptr()))
    var tasks = host_predict_task_count_work(n, 32 * n)
    var chunk = host_predict_chunk(n, tasks)

    def _draw(c: Int) {imm kp, imm key, imm chunk, imm n}:
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for j in range(lo, hi):
            kp[unsafe_offset=j] = draw_permutation_key(key, 0, j)

    if tasks == 1:
        _draw(0)
    else:
        host_parallelize(_draw, tasks)
    var a = List[Int32](length=n, fill=Int32(0))
    var b = List[Int32](length=n, fill=Int32(0))
    var ap = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(a.unsafe_ptr()))
    var bp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
    var in_a = host_permutation_order(kp, n, ap, bp)
    var out = List[Int32](capacity=count)
    var op = ap if in_a else bp
    for q in range(count):
        out.append(op[unsafe_offset=q])
    _ = kl^
    _ = a^
    _ = b^
    return out^
