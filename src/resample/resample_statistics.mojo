# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The statistic kernels, comptime-selected, each with its own pinned fold.

NO UPSTREAM. `scipy.stats.bootstrap` and `scipy.stats.permutation_test` take
the statistic as a CALLABLE and vectorise it over an axis, so there is no
reference file holding a mean kernel to cite. What SciPy defines is
the SEMANTICS of each statistic, and the semantics are what is honoured here,
name for name (`resample/README.md` carries the mapping table). SciPy's statistics
are `numpy` reductions over the last axis: serial, CPU-shaped, and free to
choose any summation order they like because they ship one backend.

A CALLER COMPOSES, IT DOES NOT PASS A POINTER. Every statistic is a comptime
arm of one kernel, selected by `STAT_*` at the launch site (`launch_bootstrap_
statistic`). A function pointer would put the fold inside the caller's code
where nothing in this lane could pin it, and the pin is the product.

============ WHAT IS PINNED, AND WHERE IT COMES FROM ============

EVERY FOLD IN THIS FILE IS `metrics/checks/pinned_sum.mojo`'s TREE. Not a
copy of it, not a sibling of it: the same `virtual_block_sum` and the same
`PINNED_SUM_W = 256` slab, called from here. That file's whole reason for
existing is that `pinned_block_sum[block_size]` makes the fold a function of
the LAUNCH, where `virtual_block_sum` folds a fixed 256-wide tree that a
64-thread block and a 256-thread block fill identically. This lane needs
exactly that property, because `check_launch_invariance` is one of its gates
and a statistic whose fold shape moved with the block size could not pass it.

So: the statistic of replicate `r` is a pure function of

    (the drawn values in ascending position order, n, PINNED_SUM_W = 256)

and of nothing else. Chunk `c` holds positions `[c*256, (c+1)*256)`, positions
past `n` hold `+0.0`, each chunk folds as a halving tree, and thread 0 folds
the chunk totals ASCENDING through `ftz` -- `host_fold_partials`' sequence,
executed in the kernel because the whole statistic has to land in one device
scalar before the distribution can be sorted.

============ TWO-PASS, NEVER ONE-PASS ============

`std`, `pearson` and the centred sums are TWO-PASS: the mean first, then the
deviations. The one-pass alternatives (a raw sum of squares minus n*mean^2, or
a streaming Welford) are both rejected, and not for accuracy:

  * the raw-moment form is catastrophic cancellation at large offsets and
    would make the answer a function of where the data sits on the number
    line, which is a worse thing to publish than a slow kernel;
  * Welford's update is SEQUENTIAL -- element k's update reads the state
    element k-1 left -- so its parallel form is a pairwise merge whose tree
    shape is a launch property. That is the exact hazard `virtual_block_sum`
    exists to remove, reintroduced one level up.

The price is one extra pass over the drawn values per centred statistic, and
the draws are recomputed rather than stored (DEVIATION 1694).

============ ROW 39 (signed zero, NaN) IN THIS FILE ============

  * Every fold is seeded `+0.0` and every pad is `+0.0`, both inside
    `virtual_block_sum` and in the chunk chain. `x + (+0.0) == x` for every
    finite x, every infinity and every NaN EXCEPT `x = -0.0`, so a sample
    whose drawn values are all `-0.0` sums to `+0.0` here. That is the
    documented behaviour of the shared tree, it is the same on every vendor
    (row 39 answer (a): a seed separates PROFILES, not vendors), and
    `check_percentile_interval`'s signed-zero fixture plants it.
  * NO `max`/`min` OF FLOATS APPEARS ANYWHERE IN THIS FILE. The order
    statistics are an INDEX into a sorted array, not a selection, so row 39's
    answer (b) -- the one place a vendor may legitimately disagree -- has no
    site here at all.
  * A statistic that can be NaN (`pearson` at a degenerate sample) is passed
    through `canonicalize_nan` before it is stored, because a COMPUTED NaN
    carries the vendor's payload (Apple 0x7fc00000, NVIDIA 0x7fffffff, AMD
    0xffc00000) and `resample.theta` is a certified card stage. DEVIATION
    1696.

================= DEVIATION BLOCK =================

DEVIATION 1694. THE DRAWN VALUES ARE RECOMPUTED PER PASS, NOT MATERIALISED.
A two-pass statistic needs the same `n` drawn values twice. Storing them costs
`n_resamples * n` floats -- 40 GB at a million resamples of a thousand
observations -- and recomputing them costs one `PhiloxState.init` per value
per pass. The map is a pure function of `(key, r, i)` (DEVIATION 1690), so the
second pass provably sees the same values as the first; that is a property of
the design rather than a hope about a cache. PRICE: ~20 Philox rounds per
value per extra pass. That price has never been measured.

The ORDER statistics are the exception and they materialise, because a sort
has nothing to recompute from. See `RESAMPLE_MAX_SORT_CELLS`.

DEVIATION 1696. A DEGENERATE `pearson` RETURNS THE CANONICAL NaN, NOT THE
VENDOR'S. A constant sample (a resample that drew one observation `n` times)
makes the correlation `0/0`. numpy returns NaN and warns. Ours returns
`metrics/checks/pinned_sum.mojo::CANONICAL_NAN_BITS` -- one payload, chosen
once -- because IDENTITY_PATHS row 39 FACT 2 measured three payloads for one
IEEE answer across the three vendors and `resample.theta` is a recorded stage.
This is reachable at small `n` with real probability (`n^(1-n)` per replicate,
1/1024 at n = 2), so it is not a corner.

DEVIATION 1697. `std` IS ddof = 1 AND `standard_error` IS ddof = 1, MATCHING
SciPy. `scipy.stats.bootstrap` computes its returned `standard_error` as
`xp.std(theta_hat_b, correction=1, axis=-1)` (`_resampling.py`), i.e. the
sample standard deviation of the bootstrap distribution with one degree of
freedom removed. `STAT_STD` uses the same convention so a caller who bootstraps
`np.std(..., ddof=1)` gets the statistic they named. `ddof = 0` is NOT offered
under a different name and is not silently available; add it as `STAT_STD_POP`
if it is ever wanted, and give it its own gate.

DEVIATION 1698. THE INTERPOLATION BETWEEN ORDER STATISTICS IS PINNED HERE AND
NOT INHERITED. `quantile_position` and `quantile_interpolate` spell out
Hyndman-Fan type 7 (numpy's and `scipy.stats.quantile`'s default `'linear'`
method) as

    h    = Float32(m - 1) * q          one multiply, correctly rounded
    lo   = floor(h)                    exact, h >= 0 and finite
    frac = h - Float32(lo)             one subtraction, correctly rounded
    v    = identical_mul_add(frac, ftz(a[lo+1] - a[lo]), a[lo])

rather than calling anything. THREE REASONS, in order of how much they cost if
ignored: (1) the last line is a multiply-add and therefore IDENTITY_PATHS row
9's contraction hazard, so it must be an `identical_mul_add` and not an
expression; (2) a library is free to change its default method between
versions, and a confidence interval that moves when a dependency is upgraded
is the same defect as one that moves when the machine changes; (3) `h` landing
exactly on an integer is a knife edge -- `frac` is then `+0.0` and the second
order statistic must contribute nothing -- and `check_percentile_interval`
gates BOTH sides of it by construction rather than by luck of the fixture.
=================================================================
"""

from std.sys.compile import is_defined
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from std.math import floor
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.primitives.block import prefix_sum as block_prefix_sum
from max.gpu.sync import barrier

from metrics.checks.pinned_sum import (
    PINNED_SUM_W,
    canonicalize_nan,
    chunk_count,
    host_fold_partials,
    linear_block_id,
    physical_block_count,
    virtual_block_sum,
)
from core.segmented_sort import float_to_sortable
from checks.numerics import (
    ftz,
    identical_div,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)
from core.d64_words import dfrom_f32
from randstreams.stream import rs_permutation_half, rs_permutation_walk, rs_stream
from core.resample_index_map import (
    PERM_MAX_POOLED,
    draw_pair_flip,
    draw_permutation_key,
    draw_row_index,
    draw_uniform_in,
    key_join,
    permutation_key_lt,
    validate_positions,
)


# ===========================================================================
# The statistic ids
# ===========================================================================

#: `np.mean(sample)` of column 0.
comptime STAT_MEAN = 0

#: `np.std(sample, ddof=1)` of column 0. DEVIATION 1697.
comptime STAT_STD = 1

#: `np.quantile(sample, q, method='linear')` of column 0, DEVIATION 1698.
#: `q = 0.5` IS the median and is not a separate arm.
comptime STAT_QUANTILE = 2

#: `scipy.stats.pearsonr(x, y).statistic` over columns 0 and 1 of the SAME
#: resampled rows (the pairing is preserved; SciPy calls that `paired=True`).
comptime STAT_PEARSON = 3

#: `np.mean(col0) - np.mean(col1)` over the same resampled rows, paired.
#: For `permutation_test` the same id means the BETWEEN-GROUP difference,
#: which is a different fold and a different kernel; see `perm_stat_kernel`.
comptime STAT_DIFF_MEANS = 4

#: `scipy.stats.trim_mean(sample, proportiontocut)` of column 0.
comptime STAT_TRIMMED_MEAN = 5

comptime STAT_COUNT = 6

#: The cells one chunk of replicates of the sorting arms holds. 4.2 million
#: cells is ~17 MB of keys plus the sort's four scratch buffers of the same
#: count. More replicates are sorted chunk after chunk (`_bootstrap_theta`); a
#: sample of more values than this is a chunk by itself.
comptime RESAMPLE_MAX_SORT_CELLS = 1 << 22


def stat_from_name(name: String) raises -> Int:
    """The SciPy-facing name of each statistic. Anything else is refused BY
    NAME with the list, in scikit-learn's `Unknown metric` idiom."""
    if name == "mean":
        return STAT_MEAN
    if name == "std":
        return STAT_STD
    if name == "quantile" or name == "median":
        return STAT_QUANTILE
    if name == "pearson":
        return STAT_PEARSON
    if name == "diff_means":
        return STAT_DIFF_MEANS
    if name == "trimmed_mean":
        return STAT_TRIMMED_MEAN
    raise Error(
        "resample: unknown statistic '"
        + name
        + "'. The supplied statistics are mean, std, quantile (median is"
        " quantile at q=0.5), pearson, diff_means and trimmed_mean; a"
        " statistic cannot be passed as a callable."
    )


def stat_needs_sort(stat: Int) -> Bool:
    """Whether the arm needs the replicate SORTED. Everything else folds in
    place and materialises nothing (DEVIATION 1694)."""
    return stat == STAT_QUANTILE or stat == STAT_TRIMMED_MEAN


def stat_columns_needed(stat: Int) -> Int:
    """How many columns of the sample the arm reads. Checked at the host
    entry against the caller's `n_features`, refused by name on a
    mismatch -- a `pearson` bootstrap of a one-column sample would
    otherwise read past the row and correlate the data with whatever
    followed it in memory."""
    if stat == STAT_PEARSON or stat == STAT_DIFF_MEANS:
        return 2
    return 1


def stat_name(stat: Int) -> String:
    if stat == STAT_MEAN:
        return String("mean")
    if stat == STAT_STD:
        return String("std")
    if stat == STAT_QUANTILE:
        return String("quantile")
    if stat == STAT_PEARSON:
        return String("pearson")
    if stat == STAT_DIFF_MEANS:
        return String("diff_means")
    if stat == STAT_TRIMMED_MEAN:
        return String("trimmed_mean")
    return String("?")


# ===========================================================================
# The two pinned building blocks, both `metrics/checks/pinned_sum.mojo`'s
# ===========================================================================


@always_inline
def _block_broadcast[tpb: Int](value: Float32) -> Float32:
    """Thread 0's `value` to every thread of the block, through one
    threadgroup float.

    Needed because `virtual_block_sum` returns a meaningful value on thread
    0 only, and a two-pass statistic has to hand the first pass's mean to
    every thread of the second. No warp primitive: a `warp.broadcast` would
    be a lane-width read on a numeric path and this repository does not put
    one there (IDENTITY_PATHS row 17's class). Two barriers, so the slab is
    safe to reuse at the next call site.
    """
    var slot = stack_allocation[
        1,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    barrier()
    if Int(thread_idx.x) == 0:
        slot[unsafe_offset=0] = value
    barrier()
    var got = slot[unsafe_offset=0]
    barrier()
    return got


@always_inline
def _chunked_sum[tpb: Int, mode: Int, leave_out: Bool = False](
    x: MutPointer[Float32, MutAnyOrigin],
    key: UInt64,
    r: Int,
    n: Int,
    n_features: Int,
    n_rows: Int32,
    col_a: Int,
    col_b: Int,
    centre_a: Float32,
    centre_b: Float32,
) -> Float32:
    """`_chunked_fold`'s sum of unscaled terms."""
    return _chunked_fold[tpb, mode, leave_out, False](
        x, key, r, n, n_features, n_rows, col_a, col_b, centre_a, centre_b, Float32(1.0), Float32(1.0)
    )[0]


@always_inline
def _chunked_fold[tpb: Int, mode: Int, leave_out: Bool, scaled: Bool](
    x: MutPointer[Float32, MutAnyOrigin],
    key: UInt64,
    r: Int,
    n: Int,
    n_features: Int,
    n_rows: Int32,
    col_a: Int,
    col_b: Int,
    centre_a: Float32,
    centre_b: Float32,
    scale_a: Float32,
    scale_b: Float32,
) -> Tuple[Float32, Int32]:
    """One pinned sum over a replicate's `n` drawn positions.

    `mode` selects the per-position TERM and nothing else -- the fold is the
    same tree in every mode, which is the point:

        0  x[row, col_a]                              raw sum
        1  (x[row, col_a] - centre_a)^2               centred square
        2  (x[row, col_a] - centre_a) *
           (x[row, col_b] - centre_b)                 centred cross product

    EVERY THREAD REACHES `virtual_block_sum` on every chunk. Returning early
    from a block-wide primitive is how this construction breaks
    (`core/segmented_sort.mojo` records the same rule); the bound check
    supplies `+0.0` instead.

    `leave_out` (lane w602a, T2: the jackknife's VIEW of the same sample,
    chosen at compile time): position `i` is row `i` of the sample itself
    and `r` is the LEFT-OUT position, whose term is `+0.0` (DEVIATION 1700:
    the same multiset in the same chunk slots, the divisor the caller's);
    no draw. The bootstrap's form (False) compiles to the old instructions.

    `scaled` (lane w782, `pearson`'s; chosen at compile time): modes 1 and 2
    take `pair_deviation`s (the centres are the scaled means), and mode 0
    also answers this thread's `pair_scale_word` of the values it read.

    Only thread 0's sum is meaningful.
    """
    comptime lanes = PINNED_SUM_W // tpb
    comptime assert lanes * tpb == PINNED_SUM_W, (
        "resample: the statistic block width must divide PINNED_SUM_W"
    )
    var tid = Int(thread_idx.x)
    var chunks = chunk_count(n)
    var acc = Float32(0.0)
    var seen = Int32(0)
    var first = Float32(0.0)
    comptime if scaled and mode == 0:
        var at = 1 if r == 0 else 0
        comptime if not leave_out:
            at = Int(draw_row_index(key, r, 0, n_rows))
        first = ftz(x.unsafe_load(at * n_features + col_a))
    for c in range(chunks):
        var vals = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = c * PINNED_SUM_W + tid + lane * tpb
            var take = i < n
            comptime if leave_out:
                take = take and i != r
            if take:
                var row = i
                comptime if not leave_out:
                    row = Int(draw_row_index(key, r, i, n_rows))
                var va = ftz(x.unsafe_load(row * n_features + col_a))
                comptime if mode == 0:
                    vals[lane] = va
                    comptime if scaled:
                        seen = pair_scale_join(seen, pair_scale_word(va, first))
                comptime if mode == 1:
                    var da = Float32(0.0)
                    comptime if scaled:
                        da = pair_deviation(va, centre_a, scale_a)
                    else:
                        da = ftz(va - centre_a)
                    vals[lane] = ftz(identical_mul(da, da))
                comptime if mode == 2:
                    # the cross product is `pearson`'s alone, scaled
                    comptime assert scaled, "_chunked_fold: mode 2 is pearson's"
                    var vb = ftz(x.unsafe_load(row * n_features + col_b))
                    vals[lane] = ftz(identical_mul(
                        pair_deviation(va, centre_a, scale_a), pair_deviation(vb, centre_b, scale_b)
                    ))
        var total = virtual_block_sum[tpb](vals)
        if tid == 0:
            acc = ftz(acc + total)
    return (acc, seen)


@always_inline
def _mean_of_sum(total: Float32, n: Int) -> Float32:
    """`sum / n`, through `identical_div`.

    `identical_div` is DEVIATION 740's `portable_divf` under IDENTICAL --
    operands flushed to signed zero BY BITS, one hardware division, result
    flushed -- and a plain `/` under FAST. It is here rather than a plain
    `/` because a vendor may substitute a fast reciprocal (IDENTITY_PATHS
    row 49) and `n` is not always a power of two.
    """
    return ftz(identical_div(total, Float32(n)))


# ===========================================================================
# The order-statistic rule (DEVIATION 1698)
# ===========================================================================


@always_inline
def quantile_position(m: Int, q: Float32) -> Float32:
    """`h = (m - 1) * q`, Hyndman-Fan type 7. One multiply, correctly
    rounded. PINNED: inlined, every caller's `h - lo` had this product
    fused into it by the default build (lane/pinned-mul-contract-free)."""
    return identical_mul(Float32(m - 1), q)


@always_inline
def quantile_lower_index(h: Float32, m: Int) -> Int:
    """`floor(h)`, clamped into `[0, m - 1]`.

    The clamp is not decoration: `q = 1.0` gives `h = m - 1` exactly and
    `lo + 1` would read one past the segment. It is an INTEGER clamp on an
    integer, so no row-39 zero-sign question arises.
    """
    var lo = Int(floor(h))
    if lo < 0:
        lo = 0
    if lo > m - 1:
        lo = m - 1
    return lo


@always_inline
def quantile_interpolate(a_lo: Float32, a_hi: Float32, frac: Float32) -> Float32:
    """`a_lo + frac * (a_hi - a_lo)`, spelled as ONE `identical_mul_add`.

    Written this way and not as `(1 - frac) * a_lo + frac * a_hi`: the
    two-term form is two multiplies and an add, three roundings against
    this form's two, and it does NOT return `a_lo` exactly at `frac = 0`
    for every `a_lo` (it returns `1.0 * a_lo + 0.0 * a_hi`, which is `a_lo`
    unless `a_hi` is an infinity or a NaN, where this form is also
    well-behaved because `0.0 * inf` never arises). At `frac = +0.0` this
    form is `fma(+0.0, d, a_lo) == a_lo` for every finite `d`, which is the
    knife-edge property `check_percentile_interval` asserts.
    """
    return ftz(identical_mul_add(frac, ftz(a_hi - a_lo), a_lo))


@always_inline
def quantile_of_sorted_host(
    a: List[Float32], base: Int, m: Int, q: Float32
) -> Float32:
    """The same three lines on the host, over `a[base : base + m]` already
    ascending. The host mirror the gates compare against, and the routine
    `intervals.mojo` calls for the two interval endpoints (four scalars: the
    host is where they belong)."""
    if m == 1:
        return a[base]
    var h = quantile_position(m, q)
    var lo = quantile_lower_index(h, m)
    var frac = ftz(h - Float32(lo))
    var hi = lo + 1
    if hi > m - 1:
        hi = m - 1
    return quantile_interpolate(a[base + lo], a[base + hi], frac)


@always_inline
def trim_count(m: Int, proportion: Float32) -> Int:
    """`int(m * proportiontocut)`, `scipy.stats.trim_mean`'s own truncation.

    Their line is `lowercut = int(proportiontocut * nobs)` with a C-style
    truncation towards zero, and `nobs` up to 2^24 keeps the product exact
    in float32 for the proportions anyone writes down. Kept as written rather
    than improved: a rounded cut would silently disagree with every
    published `trim_mean` number.
    """
    return Int(Float32(m) * proportion)


# ===========================================================================
# SciPy's exact permutation test (lane w602, task T2 of
# docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): every distinct
# rearrangement enumerated, once, in SciPy's order, when they number at most
# n_resamples (scipy/stats/_resampling.py `_calculate_null_both` :1461-1471,
# `_calculate_null_pairings` :1521-1525). The count is decided ONCE per call
# by the function entry (resample/fn_entry.mojo); a replicate k of the exact
# null is a pure function of k, so the device kernel, the host column and
# every block order give the same null.
# ===========================================================================

#: The smaller sample of an enumerated partition, at most this many positions
#: (threadgroup words of `perm_select_stat_kernel[exact=True]`, the first words
#: of its `hist`). C(2s, s) <= n_resamples < 2^32 (RESAMPLE_MAX_REPLICATES)
#: bounds s at 17; 64 is the margin.
comptime EXACT_MINOR_MAX = 64


def exact_partition_count(n_pooled: Int, n_x: Int, cap: Int) -> Int:
    """SciPy's `n_max` of permutation_type='independent' for two samples,
    `math.comb(n_x + n_y, n_x)`, when it is at most `cap` (n_resamples);
    else 0: the null is sampled. Also 0 when the enumeration's unranking
    could pass an Int64 (`exact_minor_positions` multiplies a binomial by a
    position count: `n_max * n_pooled` must stay below 2^62). The product is
    built up over the smaller sample's size and stops as soon as it passes
    the cap, so at most 33 steps run."""
    var s = min(n_x, n_pooled - n_x)
    if s < 1 or cap <= 0:
        return 0
    var b = 1
    for j in range(s):  # small-loop(at most 33 steps: C(n, j) grows past the cap, a 32-bit count, by j = 33)
        if b > (1 << 62) // max(n_pooled - j, 1):
            return 0
        b = b * (n_pooled - j) // (j + 1)
        if b > cap:
            return 0
    if b > (1 << 62) // max(n_pooled, 1):
        return 0
    return b


def exact_sign_count(n: Int, cap: Int, samples: Int = 2) -> Int:
    """SciPy's `n_max` of permutation_type='samples' (`factorial(2)**n`: each
    of the n pairs swapped or not, or one sample's n signs flipped or not;
    `factorial(samples)**n` of more samples), when it is at most `cap`; else 0."""
    if n < 1:
        return 0
    return _power_within(_factorial_within(samples, cap), n, cap)


def _factorial_within(n: Int, cap: Int) -> Int:
    """factorial(n), or 0 when it passes `cap`."""
    var f = 1
    for j in range(2, n + 1):  # small-loop(ends once the product passes the cap, a 32-bit count)
        if f > cap // j:
            return 0
        f *= j
    return f if f <= cap else 0


def _power_within(base: Int, n: Int, cap: Int) -> Int:
    """base**n, or 0 when it passes `cap` (or `base` is 0: it already did)."""
    if base < 1:
        return 0
    if base == 1:
        return 1 if cap >= 1 else 0
    var count = 1
    for _ in range(n):  # small-loop(ends once the product passes the cap, a 32-bit count)
        if count > cap // base:
            return 0
        count *= base
    return count


def exact_partitions_count(sizes: List[Int], cap: Int) -> Tuple[Int, Int]:
    """SciPy's `n_max` of permutation_type='independent' for samples of these
    sizes, the product of comb(n_i + the later samples' sizes, n_i), when it
    is at most `cap`; else 0; and how many of its rearrangements leave the
    first sample as it is, which SciPy enumerates one after another."""
    var left = 0
    for s in range(len(sizes)):  # small-loop(the samples)
        left += sizes[s]
    var count = 1
    var rest = 1
    for s in range(len(sizes) - 1):  # small-loop(the samples; the last one takes what is left)
        var ways = exact_partition_count(left, sizes[s], cap // count)
        if ways == 0:
            return (0, 0)
        count *= ways
        if s > 0:
            rest *= ways
        left -= sizes[s]
    return (count, rest)


@always_inline
def exact_choice(k: Int, n: Int, i: Int, samples: Int) -> Int:
    """Which of the `samples` samples' observations at place i of n comes to the
    first one in arrangement `k` of permutation_type='samples': SciPy's
    `itertools.product` over the places of the samples' `itertools.permutations`,
    the last place varying fastest; an order's first element is its number over
    factorial(samples - 1)."""
    var orders = 1
    for j in range(2, samples):  # small-loop(the samples: factorial(samples)**n is a 32-bit count)
        orders *= j
    var every = orders * samples
    var rest = k
    for _ in range(n - 1 - i):  # small-loop(the places, at most 12: the same)
        rest //= every
    return (rest % every) // orders


@always_inline
def exact_minor_positions[o: MutOrigin, sp: AddressSpace, //](
    minor: MutPointer[Int32, o, address_space=sp], k_in: Int, n_pooled: Int, n_x: Int
) -> Int:
    """Partition `k_in` of SciPy's enumeration (`_all_partitions_concatenated`:
    the first sample's positions are `itertools.combinations(range(n_pooled),
    n_x)` in lexicographic order, so partition 0 is the observed split), the
    SMALLER sample's positions written ascending into `minor` (the first
    sample's when n_x <= n_y, else the second's); returns how many (min(n_x,
    n_y)). THE ONE BODY of the device kernel's thread 0 and the host column.

    Lexicographic unranking, one pass over the positions: at position p, with
    c of the first sample's positions still to place among the m = n_pooled
    - p left, B = C(m - 1, c - 1) partitions place p in the first sample next;
    k below B takes p (B becomes C(m - 2, c - 2) = B (c - 1) / (m - 1)),
    otherwise k loses B and p goes to the second sample (B becomes
    C(m - 2, c - 1) = B (m - c) / (m - 1)). Every division is exact; integer
    only, so the same partition on every vendor."""
    var x_minor = n_x <= n_pooled - n_x
    var k = k_in
    var c = n_x
    # B = C(n_pooled - 1, n_x - 1) = C(n_pooled, n_x) * n_x / n_pooled, built as the product of the smaller side
    var s = min(n_x - 1, n_pooled - n_x)
    var b = 1
    for j in range(s):  # small-loop(the smaller side, at most 33 steps: exact_partition_count's bound)
        b = b * (n_pooled - 1 - j) // (j + 1)
    var count = 0
    for p in range(n_pooled):  # driver-loop: over the pooled positions of ONE partition (thread 0 of its block)
        var m = n_pooled - p
        var take = c > 0 and k < b
        if not take:
            k -= b
        if take == x_minor and count < EXACT_MINOR_MAX:
            minor[unsafe_offset=count] = Int32(p)
            count += 1
        if m > 1:
            if take:
                b = b * (c - 1) // (m - 1)
                c -= 1
            else:
                b = b * (m - c) // (m - 1)
    return count


@always_inline
def exact_in_first[o: MutOrigin, sp: AddressSpace, //](
    minor: MutPointer[Int32, o, address_space=sp], s: Int, x_minor: Bool, i: Int
) -> Bool:
    """Position `i` is in the first sample of the partition whose smaller
    sample `exact_minor_positions` wrote: among the `s` positions when the
    first sample is the smaller, else not among them."""
    var found = False
    for t in range(s):  # small-loop(the smaller sample's positions, at most 17)
        if Int(minor[unsafe_offset=t]) == i:
            found = True
    return found == x_minor


def perm_unpaired_refusal(stat: Int) -> String:
    """The two-sample split's words for a statistic of pairs, on both columns (the function entry runs its
    'independent' null by the 'samples' operation's `split` form)."""
    return String("permutation_test: statistic '") + stat_name(stat) + (
        "' is of pairs; its 'independent' null is permutation_samples_stat_host_into's (split)"
    )


def perm_order_validate(stat: Int, n_x: Int, q_or_prop: Float32) raises:
    """The order statistics' parameter (the bootstrap's words), on both columns."""
    if stat == STAT_QUANTILE:
        if not (q_or_prop >= Float32(0.0) and q_or_prop <= Float32(1.0)):
            raise Error("permutation_test: quantile's q must be in [0, 1]; got " + String(q_or_prop))
    elif not (q_or_prop >= Float32(0.0) and q_or_prop < Float32(0.5)) or n_x - 2 * trim_count(n_x, q_or_prop) < 1:
        raise Error("permutation_test: trimmed_mean's proportiontocut must be in [0, 0.5); got " + String(q_or_prop))


def perm_pairs_validate(n: Int, n_y: Int, n_resamples: Int, r_first: Int) raises:
    """The refusals of permutation_type='pairings', on both columns."""
    if n < 2 or n_y != n:
        raise Error(
            "permutation_test(permutation_type='pairings'): the two samples must be PAIRED, the same length of at"
            " least 2; got n_x=" + String(n) + ", n_y=" + String(n_y)
        )
    validate_positions(n_resamples, n)
    if r_first < 0:
        raise Error("permutation_test: r_first must be non-negative; got " + String(r_first))
    validate_positions(r_first + n_resamples, n)


# DATA THAT ARE NOT FINITE (lane w793; SciPy hands them to its statistic, and so do these). The sums carry a NaN and an
# infinity by the float rules, so 'mean', 'std', 'diff_means' and 'pearson' need nothing more. An order statistic is NaN
# when its sample holds a NaN (numpy's quantile, trim_mean's nan_policy 'propagate'), which no place of a sorted order
# says: where the pool holds one (`perm_not_finite`, asked for an order statistic alone), its null is made over the pool with
# 0 for each NaN and a second null, the same rearrangements' mean of the pool of NaN and 0, is added to it: NaN where the
# first sample took a NaN, and +0.0 elsewhere. A quantile between two places needs `perm_quantile_value` where one may
# be infinite: a comptime arm (`infinite`), chosen once before the launch where the pool holds an infinity, so finite
# data run the kernel of finite data.

#: `perm_not_finite`'s bits
comptime PERM_HOLDS_NAN = 1
comptime PERM_HOLDS_INFINITY = 2


def perm_not_finite(values: MutPointer[Float32, MutUntrackedOrigin], n: Int) -> Int:
    """What a sample holds that is not finite, PERM_HOLDS_NAN and PERM_HOLDS_INFINITY. One pass at admission, for an order
    statistic only."""
    var held = 0
    for i in range(n):
        var v = values[unsafe_offset=i]
        if v - v != Float32(0.0):
            held |= PERM_HOLDS_NAN if v != v else PERM_HOLDS_INFINITY
    return held


@always_inline
def perm_nan_mark(v: Float32) -> Float32:
    """The value of the second pool: NaN for a NaN, else 0."""
    return v if v != v else Float32(0.0)


@always_inline
def perm_nan_join(value: Float32, mark: Float32) -> Float32:
    """The order statistic, NaN when its sample's mark is."""
    return canonicalize_nan(value + mark)


@always_inline
def perm_quantile_value(low: Float32, high: Float32, frac: Float32) -> Float32:
    """`quantile_interpolate` between two values that may be infinite, where the difference is not a number: at the lower
    place, or between two equal values, the lower value; on the way from minus infinity to a number, minus infinity. Of a
    pool that holds an infinity only; finite values have the same words by either."""
    comptime least = bitcast[DType.float32](UInt32(0xFF800000))
    if frac == Float32(0.0) or low == high or (low == least and high < -least):
        return low
    return quantile_interpolate(low, high, frac)


def perm_samples_validate(
    n: Int, n_y: Int, two: Bool, n_resamples: Int, r_first: Int, several: Bool = False,
) raises:
    """The refusals of permutation_type='samples', on both columns (lane w782: they were written out in
    estimator.mojo and again in host/resample_host.mojo). `several`: n_y may be the length of more samples of n than one,
    side by side."""
    if n <= 0:
        raise Error("permutation_test(permutation_type='samples'): the sample is empty")
    if two and n_y != n and not (several and n_y > n and n_y % n == 0):
        raise Error(
            "permutation_test(permutation_type='samples'): the two samples"
            " must be PAIRED, the same length; got n_x=" + String(n)
            + ", n_y=" + String(n_y)
        )
    validate_positions(n_resamples, n)
    if r_first < 0:
        raise Error("permutation_test: r_first must be non-negative; got " + String(r_first))
    validate_positions(r_first + n_resamples, n)


def perm_samples_stat_validate(stat: Int, n: Int, two: Bool, q_or_prop: Float32) raises:
    """The statistic's own refusals under permutation_type='samples' (lane w782), on both columns."""
    if not two and (stat == STAT_PEARSON or stat == STAT_DIFF_MEANS):
        raise Error("permutation_test(permutation_type='samples'): statistic '" + stat_name(stat)
                    + "' is of two samples, and data holds one")
    if stat == STAT_STD and n < 2:
        raise Error("permutation_test: statistic 'std' is ddof=1 and needs at least 2 observations; got n=" + String(n))
    if stat_needs_sort(stat):
        perm_order_validate(stat, n, q_or_prop)


def perm_split_validate(stat: Int, n: Int, n_resamples: Int, r_first: Int) raises:
    """The refusals of the pool's reassignment to two paired samples (lane w782), on both columns."""
    if stat != STAT_PEARSON:
        raise Error("permutation_test(permutation_type='independent'): statistic '" + stat_name(stat)
                    + "' runs by permutation_test_host_into, not by the pairs' split")
    validate_positions(r_first + n_resamples, 2 * n)


def redrawn_pairs_validate(n_x: Int, n_y: Int, last: Int, bca: Bool) raises:
    """The refusals of bootstrap(paired=False) of `pearson`, on both columns, in the words of scipy.stats.pearsonr: samples
    of two lengths, and the BCa interval, whose jackknife leaves one observation out of one sample at a time. `last`: the
    replicates end before it (0: none is drawn)."""
    if n_x != n_y:
        raise Error("ValueError: mojolearn bootstrap: `x` and `y` must have the same length along `axis`.")
    if bca:
        raise Error("ValueError: mojolearn bootstrap: `x` and `y` must have the same length along `axis`. (method='BCa' "
                    + "leaves one observation out of one sample at a time: with paired=False, statistic 'pearson' takes "
                    + "method='percentile' or 'basic'.)")
    if last > 0:
        validate_positions(last, 2 * n_x)


#: the longest samples whose pairings are enumerated: factorial(8)**2 is the last below 2**31 resamples
comptime EXACT_PAIR_MAX = 8


def exact_pairing_count(n: Int, cap: Int, samples: Int = 2) -> Int:
    """SciPy's `n_max` of permutation_type='pairings', `factorial(n)**samples`
    (each sample's every order), when it is at most `cap` (n_resamples); else
    0: the null is sampled. Two samples' orders are enumerated by a kernel
    (`exact_pairing_map`), so they end at EXACT_PAIR_MAX."""
    if n < 1 or (samples == 2 and n > EXACT_PAIR_MAX):
        return 0
    return _power_within(_factorial_within(n, cap), samples, cap)


@always_inline
def _order_at[o: MutOrigin, sp: AddressSpace, //](
    words: MutPointer[Int32, o, address_space=sp], base: Int, p_in: Int, n: Int, first: Int
):
    """`words[base .. base + n)` = order `p_in` of `itertools.permutations(range(n))`
    (lexicographic); `first` is factorial(n - 1)."""
    var rest = p_in
    var f = first
    var used = 0
    for i in range(n):  # small-loop(at most EXACT_PAIR_MAX positions)
        var skip = rest // f
        rest -= skip * f
        for v in range(n):
            if ((used >> v) & 1) == 0:
                if skip == 0:
                    words[unsafe_offset=base + i] = Int32(v)
                    used |= 1 << v
                    break
                skip -= 1
        if i < n - 1:
            f //= n - 1 - i


@always_inline
def exact_pairing_map[o: MutOrigin, sp: AddressSpace, //](
    words: MutPointer[Int32, o, address_space=sp], k: Int, n: Int
):
    """Pairing `k` of SciPy's enumeration (`_calculate_null_pairings`:
    `itertools.product` over the samples' `itertools.permutations`, the last
    sample varying fastest, so pairing 0 is the observed one): `words[i]` =
    the second sample's position beside the first's position i. The first
    sample's order permutes the pairs, which no paired statistic sees, so
    the pairs are named by the first sample's own positions. `words` holds 3 n
    slots, the two orders in the last 2 n. ONE BODY of the device kernel's
    thread 0 and the host column."""
    var first = 1
    for j in range(2, n):  # small-loop(at most EXACT_PAIR_MAX positions)
        first *= j
    var orders = first * n
    _order_at(words, n, k // orders, n, first)
    _order_at(words, 2 * n, k % orders, n, first)
    for i in range(n):  # small-loop(at most EXACT_PAIR_MAX positions)
        words[unsafe_offset=Int(words[unsafe_offset=n + i])] = words[unsafe_offset=2 * n + i]


@always_inline
def pair_partner(key: UInt64, r: Int, n: Int, half: Int, i: Int) -> Int:
    """The SAMPLED pairing r: the second sample's position beside position i,
    the library's permutation (`rs_permutation_walk`: a bijection of [0, n)
    evaluated at a position, no memory at any n) of stream r under `key`.
    SciPy draws an order for each sample; the pairs, and so the null's
    distribution, are the same with one order drawn."""
    return Int(rs_permutation_walk(rs_stream(key, UInt64(r)), UInt64(n), half, UInt64(i)))


# PEARSON'S r AT ANY SCALE (lane w782). SciPy's pearsonr divides each sample's deviations by the largest of them before
# it squares them, and so do these: the divisor here is the power of two of the sample's largest magnitude, which is
# exact and needs no pass of its own (the pass that sums the sample reads it). A deviation is then at most 8 and, in a
# sample whose values differ, the largest at least 2^-26, so neither a square, nor their sums, nor the product sxx syy
# leaves float32's range, whatever the sample's size; where none did before, no bit moves. The exponent is an integer
# and its maximum one number in any order of the threads.
#: `pair_scale_word`'s flag: some value differs from the sample's first
comptime PAIR_VARIES = Int32(256)


@always_inline
def pair_scale_word(v: Float32, first: Float32) -> Int32:
    """One value's word: its biased exponent, and PAIR_VARIES when it is not the sample's `first` value (SciPy's test of
    a constant sample is equality with it, not a spread of 0, which a rounded mean can miss)."""
    var word = Int32((bitcast[DType.uint32](v) >> 23) & 255)
    return word | PAIR_VARIES if v != first else word


@always_inline
def pair_scale_join(a: Int32, b: Int32) -> Int32:
    return ((a | b) & PAIR_VARIES) | max(a & 255, b & 255)


@always_inline
def pair_unit_scale(word: Int32) -> Float32:
    """The power of two that takes the sample's largest magnitude into [1, 2) (its ends held to normal numbers)."""
    var exponent = min(max(Int32(254) - (word & 255), Int32(1)), Int32(254))
    return bitcast[DType.float32](UInt32(exponent) << 23)


@always_inline
def pair_deviation(v: Float32, centre: Float32, scale: Float32) -> Float32:
    """The scaled value less the scaled mean."""
    return ftz(ftz(identical_mul(v, scale)) - centre)


@always_inline
def pair_spread(word: Int32, squares: Float32) -> Float32:
    """The sum of squares, 0 for a constant sample."""
    return squares if (word & PAIR_VARIES) != Int32(0) else Float32(0.0)


@always_inline
def pair_correlation(sxy: Float32, sxx: Float32, syy: Float32) -> Float32:
    """Pearson's r from the scaled sums: NaN for a constant sample and held to [-1, 1], as SciPy's."""
    if sxx == Float32(0.0) or syy == Float32(0.0):
        return Float32(0.0) / Float32(0.0)
    var r = ftz(identical_div(sxy, ftz(identical_sqrt(ftz(identical_mul(sxx, syy))))))
    if r > Float32(1.0):
        r = Float32(1.0)
    if r < Float32(-1.0):
        r = Float32(-1.0)
    return r


@always_inline
def _block_scale_word[tpb: Int](word: Int32) -> Int32:
    """The block's `pair_scale_word`s joined, to every thread."""
    var tid = Int(thread_idx.x)
    var slab = stack_allocation[tpb, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    slab[unsafe_offset=tid] = word
    barrier()
    var step = tpb // 2
    while step > 0:
        if tid < step:
            slab[unsafe_offset=tid] = pair_scale_join(slab[unsafe_offset=tid], slab[unsafe_offset=tid + step])
        barrier()
        step //= 2
    var got = slab[unsafe_offset=0]
    barrier()
    return got


def host_pair_deviations(v: List[Float32], n: Int, mean: Float32, left_out: Int, mut seen: Int32) -> List[Float32]:
    """A flushed column's scaled deviations on the host, `seen` its joined word (position `left_out`, -1 none, is not
    read for it; its own term is the caller's to drop)."""
    var first = v[1 if left_out == 0 else 0]
    seen = Int32(0)
    for i in range(n):
        if i != left_out:
            seen = pair_scale_join(seen, pair_scale_word(v[i], first))
    var scale = pair_unit_scale(seen)
    var centre = ftz(identical_mul(mean, scale))
    var terms = List[Float32](capacity=n)
    for i in range(n):
        terms.append(pair_deviation(v[i], centre, scale))
    return terms^


def host_products(a: List[Float32], b: List[Float32], n: Int) -> List[Float32]:
    """The flushed products of two columns."""
    var terms = List[Float32](capacity=n)
    for i in range(n):
        terms.append(ftz(identical_mul(a[i], b[i])))
    return terms^


@always_inline
def exact_flip(k: Int, n: Int, i: Int) -> Bool:
    """Arrangement `k` of permutation_type='samples', pair (or sign) `i`:
    SciPy's `itertools.product` over the n pairs' two orders, the last pair
    varying fastest and the identity order first, so arrangement 0 is the
    observed data and pair i is swapped when bit n - 1 - i of k is set."""
    return ((k >> (n - 1 - i)) & 1) == 1


# ===========================================================================
# The stable sort the order statistics need, on the host
# ===========================================================================


def host_sort_stable(values: List[Float32], base: Int, m: Int) -> List[Float32]:
    """`values[base : base + m]` ascending under the TOTAL ORDER
    `(float_to_sortable(bits), original position)`.

    `float_to_sortable` is `core/segmented_sort.mojo`'s implementation of
    `cub::NumericTraits<float>::TwiddleIn`, imported rather than repeated --
    it is the function that makes a radix pass order floats correctly, and
    the one place `-0.0` and `+0.0` become DISTINCT KEYS (`0x7FFFFFFF` and
    `0x80000000`) even though they compare equal as floats.

    INSERTION SORT, and the choice is deliberate. This is an oracle over `m`
    values on the host: an `O(m^2)` sort that is OBVIOUSLY stable and
    obviously ordered by the stated key is worth more here than a fast one
    that has to be trusted. `m` is bounded by the fixtures.

    NaN: `float_to_sortable` of a NaN is a key like any other, so NaNs sort
    to one end deterministically rather than making the comparison
    non-transitive. That is the same behaviour the device radix sort has, by
    construction, and it is why neither side needs a NaN special case.
    """
    var keys = List[UInt32]()
    var out = List[Float32]()
    for i in range(m):
        var v = values[base + i]
        keys.append(float_to_sortable(bitcast[DType.uint32](v)))
        out.append(v)
    for i in range(1, m):
        var kv = keys[i]
        var vv = out[i]
        var j = i - 1
        while j >= 0 and keys[j] > kv:
            keys[j + 1] = keys[j]
            out[j + 1] = out[j]
            j -= 1
        keys[j + 1] = kv
        out[j + 1] = vv
    return out^


# ===========================================================================
# The bootstrap statistic kernel: one block per replicate, no materialisation
# ===========================================================================


def bootstrap_stat_kernel[stat: Int, tpb: Int](
    theta: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_in: Int32,
    n_rows_in: Int32,
    n_features_in: Int32,
):
    """`theta[r] = statistic(resample(x, r))` for the fold statistics.

    ONE BLOCK PER REPLICATE. `block_idx.x` is the replicate offset from
    `r_first`, so the grid is `n_replicates` blocks of `tpb` threads;
    `r_first` is the batch-invariance handle (DEVIATION 1690(b)) and nothing
    in the arithmetic reads `n_replicates` at all.

    `tpb` is SCHEDULING and free: it divides `PINNED_SUM_W`, and
    `virtual_block_sum` folds the same 256-wide tree whichever value it
    takes (`metrics/checks/pinned_sum.mojo`'s header). `PINNED_SUM_W`
    itself is NUMERIC and pinned.

    `STAT_QUANTILE` and `STAT_TRIMMED_MEAN` are NOT arms here; they need the
    replicate sorted and go through `materialize_resample_kernel` +
    `core/segmented_sort.mojo` + `order_stat_kernel`.
    """
    comptime assert stat != STAT_QUANTILE and stat != STAT_TRIMMED_MEAN, (
        "resample: the order statistics have their own kernel"
    )
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var r = Int(r_first_in) + rr
    var key = key_join(lo_bits, hi_bits)
    var value = resample_fold_value[stat, tpb, False](
        x, key, r, Int(n_in), Int(n_features_in), n_rows_in
    )
    if Int(thread_idx.x) == 0:
        theta.unsafe_store(rr, canonicalize_nan(value))


@always_inline
def resample_fold_value[stat: Int, tpb: Int, leave_out: Bool](
    x: MutPointer[Float32, MutAnyOrigin],
    key: UInt64,
    r: Int,
    n: Int,
    d: Int,
    n_rows: Int32,
) -> Float32:
    """THE ONE BODY of the fold statistics (`mean`, `std` ddof=1,
    `diff_means`, `pearson`) over a VIEW of the sample, called by every thread
    of the block (only thread 0's value is meaningful). Lane w602a (T2):
    the bootstrap replicate (`leave_out` False: replicate `r`'s `n` drawn
    rows of `n_rows`, divisor `n`; `bootstrap_stat_kernel`) and the jackknife
    (`leave_out` True: the sample's `n` rows with row `r` left out, divisor
    `n - 1`; `jackknife_stat_kernel`, resample_intervals.mojo) were two
    copies of these lines; the jackknife's interleaved folds give the same
    words as these separate ones (each tree is independent of the others).

    Each sum is `_chunked_sum`'s pinned tree. The pearson arm's degenerate
    case is the canonical NaN (DEVIATION 1696: the three vendors would write
    three NaN payloads); its deviations are scaled (`pair_unit_scale`).
    `leave_out` with r = n leaves no row out (`pearson_point_kernel`)."""
    var m = n
    comptime if leave_out:
        m = n - 1 if r < n else n
    var value = Float32(0.0)

    comptime if stat == STAT_MEAN:
        var s = _chunked_sum[tpb, 0, leave_out](
            x, key, r, n, d, n_rows, 0, 0, Float32(0.0), Float32(0.0)
        )
        value = _mean_of_sum(s, m)

    comptime if stat == STAT_DIFF_MEANS:
        var s0 = _chunked_sum[tpb, 0, leave_out](
            x, key, r, n, d, n_rows, 0, 0, Float32(0.0), Float32(0.0)
        )
        var s1 = _chunked_sum[tpb, 0, leave_out](
            x, key, r, n, d, n_rows, 1, 1, Float32(0.0), Float32(0.0)
        )
        value = ftz(_mean_of_sum(s0, m) - _mean_of_sum(s1, m))

    comptime if stat == STAT_STD:
        var st = _chunked_sum[tpb, 0, leave_out](
            x, key, r, n, d, n_rows, 0, 0, Float32(0.0), Float32(0.0)
        )
        var mb = _block_broadcast[tpb](_mean_of_sum(st, m))
        var ssd = _chunked_sum[tpb, 1, leave_out](
            x, key, r, n, d, n_rows, 0, 0, mb, Float32(0.0)
        )
        # ddof = 1 (DEVIATION 1697). The host entries refuse the samples
        # too short for it (bca_validate: 3 for a jackknife of std).
        value = ftz(identical_sqrt(ftz(identical_div(ssd, Float32(m - 1)))))

    comptime if stat == STAT_PEARSON:
        var zero = Float32(0.0)
        var a = _chunked_fold[tpb, 0, leave_out, True](x, key, r, n, d, n_rows, 0, 0, zero, zero, zero, zero)
        var b = _chunked_fold[tpb, 0, leave_out, True](x, key, r, n, d, n_rows, 1, 1, zero, zero, zero, zero)
        var seen_a = _block_scale_word[tpb](a[1])
        var seen_b = _block_scale_word[tpb](b[1])
        var sx = pair_unit_scale(seen_a)
        var sy = pair_unit_scale(seen_b)
        var cx = ftz(identical_mul(_block_broadcast[tpb](_mean_of_sum(a[0], m)), sx))
        var cy = ftz(identical_mul(_block_broadcast[tpb](_mean_of_sum(b[0], m)), sy))
        var sxy = _chunked_fold[tpb, 2, leave_out, True](x, key, r, n, d, n_rows, 0, 1, cx, cy, sx, sy)[0]
        var sxx = _chunked_fold[tpb, 1, leave_out, True](x, key, r, n, d, n_rows, 0, 0, cx, zero, sx, zero)[0]
        var syy = _chunked_fold[tpb, 1, leave_out, True](x, key, r, n, d, n_rows, 1, 1, cy, zero, sy, zero)[0]
        if Int(thread_idx.x) == 0:
            value = canonicalize_nan(pair_correlation(sxy, pair_spread(seen_a, sxx), pair_spread(seen_b, syy)))
    return value


def materialize_resample_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_in: Int32,
    n_rows_in: Int32,
    n_features_in: Int32,
    col_in: Int32,
):
    """Write `n_replicates x n` drawn values, one segment per replicate, for
    the two arms that need a sort. One thread per POSITION -- no fold, no
    shared memory, `tpb` entirely free.

    DEVIATION 1694's exception. The segments this writes are exactly the
    segments `core/segmented_sort.mojo::segmented_sort_keys_f32` was written
    for (`n_segments` runs of `seg_size` float32 keys, the offsets arithmetic
    rather than a lookup), which is why this lane needs no sort of its own.
    """
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    var total = Int(n_replicates_in) * n
    if tid >= total:
        return
    var r = Int(r_first_in) + tid // n
    var i = tid % n
    var row = Int(draw_row_index(key_join(lo_bits, hi_bits), r, i, n_rows_in))
    dst.unsafe_store(
        tid, ftz(x.unsafe_load(row * Int(n_features_in) + Int(col_in)))
    )


def utils_draw_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    keys: MutPointer[UInt64, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    n_in: Int32,
    count_in: Int32,
    replace_in: Int32,
):
    """`sklearn.utils.resample`'s draws, one thread per position:
    replace: `rows[i] = draw_row_index(key, 0, i, n)` for i < count;
    otherwise `keys[j] = draw_permutation_key(key, 0, j)` for j < count (= n),
    the order the host ranks. Integer only, so the same on every vendor by
    construction."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count_in):
        return
    var key = key_join(lo_bits, hi_bits)
    if replace_in != Int32(0):
        rows.unsafe_store(i, draw_row_index(key, 0, i, n_in))
    else:
        keys.unsafe_store(i, draw_permutation_key(key, 0, i))


@always_inline
def _segment_at[leave_out: Bool](
    sorted_vals: MutPointer[Float32, MutAnyOrigin], rr: Int, m: Int, t: Int
) -> Float32:
    """Value `t` of segment `rr` (`m` values, ascending). `leave_out` False:
    replicate `rr`'s own sorted segment, `sorted_vals[rr m + t]`. True (lane
    w602a, T2, the jackknife's view): ONE sorted sample of `m + 1` values
    with its `rr`-th value left out, `sorted_vals[t if t < rr else t + 1]`,
    still ascending, nothing materialised."""
    comptime if leave_out:
        return sorted_vals.unsafe_load(t if t < rr else t + 1)
    else:
        return sorted_vals.unsafe_load(rr * m + t)


def order_stat_kernel[stat: Int, tpb: Int, leave_out: Bool = False](
    theta: MutPointer[Float32, MutAnyOrigin],
    sorted_vals: MutPointer[Float32, MutAnyOrigin],
    n_replicates_in: Int32,
    n_in: Int32,
    q_or_prop: Float32,
):
    """`theta[r]` from replicate `r`'s SORTED segment.

    `STAT_QUANTILE`: three lines of DEVIATION 1698, thread 0 only -- an
    index into a sorted array is not a fold and does not want a block.

    `STAT_TRIMMED_MEAN`: `scipy.stats.trim_mean`'s cut, then the SAME pinned
    tree over the surviving `m - 2k` values. The chunking starts at the cut,
    so the fold is a pure function of `(the kept values, m - 2k, 256)` and
    the cut count is a pure function of `(m, proportion)`.

    `leave_out` (lane w602a, T2): the jackknife of the order statistics
    through the same lines (`_segment_at`): block j reads the sorted sample
    (`n_in + 1` values) without its j-th value, in place. The quantile is
    O(1) a block (two cells: the leave-one-out quantile is one of two
    neighbours of the sorted sample), the trimmed mean one tree of the kept
    values; O(n) memory either way (was the lane's n x (n - 1) rows).
    """
    comptime assert stat == STAT_QUANTILE or stat == STAT_TRIMMED_MEAN, (
        "order_stat_kernel: only the sorting arms"
    )
    comptime lanes = PINNED_SUM_W // tpb
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var tid = Int(thread_idx.x)
    var m = Int(n_in)

    comptime if stat == STAT_QUANTILE:
        if tid == 0:
            var v: Float32
            if m == 1:
                v = _segment_at[leave_out](sorted_vals, rr, m, 0)
            else:
                var h = quantile_position(m, q_or_prop)
                var lo = quantile_lower_index(h, m)
                var frac = ftz(h - Float32(lo))
                var hi = lo + 1
                if hi > m - 1:
                    hi = m - 1
                v = quantile_interpolate(
                    _segment_at[leave_out](sorted_vals, rr, m, lo),
                    _segment_at[leave_out](sorted_vals, rr, m, hi),
                    frac,
                )
            theta.unsafe_store(rr, canonicalize_nan(v))

    comptime if stat == STAT_TRIMMED_MEAN:
        var k = trim_count(m, q_or_prop)
        var kept = m - 2 * k
        # `kept < 1` is refused at the host entry; the guard is here so a
        # future caller cannot reach a zero divisor through this kernel.
        if kept < 1:
            if tid == 0:
                theta.unsafe_store(rr, canonicalize_nan(Float32(0.0) / Float32(0.0)))
            return
        var chunks = chunk_count(kept)
        var acc = Float32(0.0)
        for c in range(chunks):
            var vals = SIMD[DType.float32, lanes](0.0)
            comptime for lane in range(lanes):
                var i = c * PINNED_SUM_W + tid + lane * tpb
                if i < kept:
                    vals[lane] = ftz(_segment_at[leave_out](sorted_vals, rr, m, k + i))
            var total = virtual_block_sum[tpb](vals)
            if tid == 0:
                acc = ftz(acc + total)
        if tid == 0:
            theta.unsafe_store(rr, canonicalize_nan(_mean_of_sum(acc, kept)))


# ===========================================================================
# The permutation statistic kernel: rank by a total order, then fold
# ===========================================================================


def perm_stat_kernel[stat: Int, tpb: Int](
    null_dist: MutPointer[Float32, MutAnyOrigin],
    pooled: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_pooled_in: Int32,
    n_x_in: Int32,
):
    """`null_dist[r] = statistic(x_r, y_r)` where `(x_r, y_r)` is the pooled
    sample split by replicate `r`'s permutation.

    ONE BLOCK PER REPLICATE, three phases and two barriers:

      1. every pooled position `j` gets its 64-bit key
         `draw_permutation_key(key, r, j)` -- a pure function of
         `(key, r, j)`, so no thread reads another's anything;
      2. every position's RANK is the count of positions below it in the
         total order `(key, j)` (`permutation_key_lt`). A rank is a pure
         function of the key vector, the count is over a strict order so no
         two positions claim one rank, and the result is a bijection;
      3. the statistic folds over the ORIGINAL pooled positions ascending,
         with `rank < n_x` as the membership mask and `+0.0` for the other
         group. Two folds, both `virtual_block_sum`'s tree.

    WHY A RANK AND NOT A SHUFFLE. `numpy.random.Generator.permutation` is
    Fisher-Yates: position `i`'s destination depends on every swap before
    it, so it cannot be evaluated at a position and it consumes a
    stream-position-dependent number of words. Ranking a keyed order is the
    positional spelling of the same object. DEVIATION 1690 covers it; the
    tie rule and the 64-bit key width are argued at
    `index_map.mojo::draw_permutation_key`.

    COST: `O(N^2)` compares per replicate, `8*N` bytes of threadgroup
    memory. `PERM_MAX_POOLED` bounds both; above it (and by default at
    every length) `perm_select_stat_kernel` computes the same null.

    NO ATOMIC, NO WARP PRIMITIVE, NO FLOAT COMPARE ANYWHERE IN THE RANK. The
    keys are UInt64 and the tie-break is an Int compare, so the permutation
    is the same permutation on every vendor by construction rather than by
    measurement.
    """
    comptime assert (
        stat == STAT_MEAN or stat == STAT_STD or stat == STAT_DIFF_MEANS
    ), "perm_stat_kernel: mean, std and diff_means are the implemented arms"
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var r = Int(r_first_in) + rr
    var tid = Int(thread_idx.x)
    var key = key_join(lo_bits, hi_bits)
    var n_pooled = Int(n_pooled_in)
    var n_x = Int(n_x_in)

    var keys = stack_allocation[
        PERM_MAX_POOLED,
        Scalar[DType.uint64],
        address_space = AddressSpace.SHARED,
    ]()
    var ranks = stack_allocation[
        PERM_MAX_POOLED,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()

    var j = tid
    while j < n_pooled:
        keys[unsafe_offset=j] = draw_permutation_key(key, r, j)
        j += tpb
    barrier()

    var jj = tid
    while jj < n_pooled:
        var kj = keys[unsafe_offset=jj]
        var below = Int32(0)
        for l in range(n_pooled):
            if permutation_key_lt(keys[unsafe_offset=l], l, kj, jj):
                below += 1
        ranks[unsafe_offset=jj] = below
        jj += tpb
    barrier()

    # Phase 3: the ONE statistic body of the permutation null (lane w602a),
    # the membership read from `ranks`.
    var value = _perm_split_value[stat, tpb, PERM_SRC_RANK, ~UInt64(0), False](
        pooled, ranks, n_pooled, n_x, key, r, UInt64(0), 0, 0, True
    )

    if tid == 0:
        null_dist.unsafe_store(rr, canonicalize_nan(value))


# lane/apple-fast-purity2 (2026-10-03): the permutation test's OBSERVED
# statistic (the pooled sample split where it is: positions j < n_x the
# first group) on the device. It was a host loop over the pooled sample
# through `host_tree_sum`; here a block per PINNED_SUM_W chunk folds its
# chunk by `virtual_block_sum` (the same halving tree), and one thread
# chains the chunk totals ascending (`host_fold_partials`'s chain), so the
# words are `host_tree_sum`'s on every vendor: no bit change.


def perm_observed_chunks_kernel[tpb: Int](
    parts: MutPointer[Float32, MutAnyOrigin],
    pooled: MutPointer[Float32, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
    n_pooled_in: Int32,
    n_x_in: Int32,
    squares: Int32,
):
    """Block c: chunk c's totals. `squares == 0`: the first group's values
    into parts[c], the second's into parts[chunks + c]. `squares != 0`: the
    first group's `ftz(identical_mul(d, d))`, `d = ftz(v - stats[1])` (the
    mean the fold wrote), into parts[2 * chunks + c]."""
    comptime lanes = PINNED_SUM_W // tpb
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var n_pooled = Int(n_pooled_in)
    var n_x = Int(n_x_in)
    var chunks = chunk_count(n_pooled)
    if squares != 0:
        var mx = stats.unsafe_load(1)
        var vs = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i2 = c * PINNED_SUM_W + tid + lane * tpb
            if i2 < n_pooled and i2 < n_x:
                var dv = ftz(ftz(pooled.unsafe_load(i2)) - mx)
                vs[lane] = ftz(identical_mul(dv, dv))
        var ts = virtual_block_sum[tpb](vs)
        if tid == 0:
            parts.unsafe_store(2 * chunks + c, ts)
        return
    var vx = SIMD[DType.float32, lanes](0.0)
    var vy = SIMD[DType.float32, lanes](0.0)
    comptime for lane in range(lanes):
        var i = c * PINNED_SUM_W + tid + lane * tpb
        if i < n_pooled:
            var v = ftz(pooled.unsafe_load(i))
            if i < n_x:
                vx[lane] = v
            else:
                vy[lane] = v
    var tx = virtual_block_sum[tpb](vx)
    var ty = virtual_block_sum[tpb](vy)
    if tid == 0:
        parts.unsafe_store(c, tx)
        parts.unsafe_store(chunks + c, ty)


def perm_observed_fold_kernel[stat: Int](
    stats: MutPointer[Float32, MutAnyOrigin],
    parts: MutPointer[Float32, MutAnyOrigin],
    chunks_in: Int32,
    n_x_in: Int32,
    n_y_in: Int32,
    squares: Int32,
):
    """One thread: the chunk totals chained ascending from +0.0. `squares
    == 0`: stats[0] the statistic (mean, diff of means) and stats[1] the
    first group's mean; `squares != 0` (std): stats[0] from the squares."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    var chunks = Int(chunks_in)
    var n_x = Int(n_x_in)
    if squares != 0:
        var ssd = Float32(0.0)
        for c in range(chunks):
            ssd = ftz(ssd + parts.unsafe_load(2 * chunks + c))
        stats.unsafe_store(
            0, ftz(identical_sqrt(ftz(identical_div(ssd, Float32(n_x - 1)))))
        )
        return
    var sx = Float32(0.0)
    var sy = Float32(0.0)
    for c in range(chunks):
        sx = ftz(sx + parts.unsafe_load(c))
        sy = ftz(sy + parts.unsafe_load(chunks + c))
    var mx = _mean_of_sum(sx, n_x)
    stats.unsafe_store(1, mx)
    comptime if stat == STAT_DIFF_MEANS:
        stats.unsafe_store(0, ftz(mx - _mean_of_sum(sy, Int(n_y_in))))
    else:
        stats.unsafe_store(0, mx)


comptime PERM_SELECT_BUCKETS = 256

# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_PERM_SELECT_EARLY (LOSS, A/B round 3 NVIDIA L40S, wheel 28a780604c, job nvc-ab-20261120T063324Z-c630ad, one run per arm, digests equal: permutation-test istella 285.3 -> 306.7 ms, 1.075; taxi 285.1 -> 313.9, 1.101) deleted 2026-11-20 by lane/fx-verdicts5; code recoverable at e25e35dab8.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_PERM_SELECT_EARLY.patch; record in docs/TOMBSTONES.md.


@always_inline
def _perm_select_digit[
    tpb: Int, ho: MutOrigin, so: MutOrigin
](
    hist: MutPointer[Int32, ho, address_space = AddressSpace.SHARED],
    sel: MutPointer[Int32, so, address_space = AddressSpace.SHARED],
    need: Int,
    tid: Int,
):
    """The bucket of `hist` (256 integer counts) holding the `need`-th
    element (1-based) in ascending bucket order: `sel[0]` the bucket,
    `sel[1]` the `need` left inside it, `sel[2]` its count. Each thread owns
    `256 / tpb` consecutive buckets; one block scan of their sums. Integer
    counts, so the answer is the same in any summation order."""
    comptime per = PERM_SELECT_BUCKETS // tpb
    var local = Int32(0)
    comptime for b in range(per):
        local += hist[unsafe_offset=tid * per + b]
    var incl = block_prefix_sum[block_size=tpb](local)
    var run = Int(incl - local)
    comptime for b in range(per):
        var c = Int(hist[unsafe_offset=tid * per + b])
        if run < need and run + c >= need:
            sel[unsafe_offset=0] = Int32(tid * per + b)
            sel[unsafe_offset=1] = Int32(need - run)
            sel[unsafe_offset=2] = Int32(c)
        run += c
    barrier()


@always_inline
def _perm_in_first[
    key_mask: UInt64
](key: UInt64, r: Int, j: Int, kstar: UInt64, jstar: Int) -> Bool:
    """Position `j` lands in the first group of replicate `r`: its
    `(key, j)` is at or below the threshold `(kstar, jstar)` in
    `permutation_key_lt`'s total order, i.e. its rank is below `n_x`."""
    var k = draw_permutation_key(key, r, j) & key_mask
    return k < kstar or (k == kstar and j <= jstar)


# Where a permutation null's group membership comes from (lane w602a, T2): the
# three permutation kernels differ ONLY here; `_perm_split_value` is their one
# statistic body.
#: `perm_stat_kernel`: the rank vector in threadgroup words, `rank < n_x`
comptime PERM_SRC_RANK = 0
#: `perm_select_stat_kernel`: the drawn order's selected threshold `(kstar, jstar)`
comptime PERM_SRC_DRAW = 1
#: `perm_select_stat_kernel[exact=True]`: partition r of SciPy's enumeration (`exact_minor_positions`'s words)
comptime PERM_SRC_EXACT = 2
# permutation_type='samples' of any statistic (lane w782, `perm_samples_split_kernel`): the pool is the pairs' first
# observations then their second ones (one sample x: x then -x, SciPy's convention), n_x = n of each, and pair i trades
#: its drawn coin (`draw_pair_flip`)
comptime PERM_SRC_FLIP = 3
#: arrangement r of SciPy's enumeration (`exact_flip`)
comptime PERM_SRC_FLIP_EXACT = 4
#: no pair trades: the observed samples
comptime PERM_SRC_STANDS = 5
#: permutation_type='independent' of `pearson` (`_arranged_place`; no `_perm_member`): the pool in a drawn order
comptime PERM_SRC_SHUFFLE = 6
#: and in the order of partition r of SciPy's enumeration
comptime PERM_SRC_PARTITION = 7
# permutation_type='samples' of more than two samples (lane w793; a statistic of the first one): the pool is the samples
# side by side, and the first one takes at each place the observation of
#: a drawn sample (`draw_row_index`)
comptime PERM_SRC_CHOICE = 8
#: the sample that arrangement r of SciPy's enumeration names (`exact_choice`)
comptime PERM_SRC_CHOICE_EXACT = 9
#: bootstrap(paired=False) of `pearson` (`_arranged_place`; no `_perm_member`): each sample's observations drawn from it
#: with replacement, the first sample's at the replicate's positions 0 .. n - 1 and the second's at n .. 2 n - 1
comptime PERM_SRC_REDRAWN = 10


@always_inline
def _pair_trades[src: Int](key: UInt64, r: Int, n: Int, i: Int) -> Bool:
    """Pair `i` of `n` trades its two observations in replicate `r`; `src` (PERM_SRC_FLIP, _FLIP_EXACT or _STANDS) is
    resolved at compile time."""
    var trades = False
    comptime if src == PERM_SRC_FLIP:
        trades = draw_pair_flip(key, r, i)
    elif src == PERM_SRC_FLIP_EXACT:
        trades = exact_flip(r, n, i)
    return trades


@always_inline
def _perm_member[
    src: Int, key_mask: UInt64, wo: MutOrigin
](
    words: MutPointer[Int32, wo, address_space = AddressSpace.SHARED],
    i: Int,
    key: UInt64,
    r: Int,
    kstar: UInt64,
    jstar: Int,
    n_x: Int,
    s: Int,
    x_minor: Bool,
) -> Bool:
    """Pooled position `i` is in the first group of this block's
    rearrangement. `src` is resolved at compile time: no branch on it runs.
    `s`: PERM_SRC_EXACT's words, or the samples of PERM_SRC_CHOICE."""
    var member = False
    comptime if src == PERM_SRC_RANK:
        member = Int(words[unsafe_offset=i]) < n_x
    elif src == PERM_SRC_EXACT:
        member = exact_in_first(words, s, x_minor, i)
    elif src == PERM_SRC_CHOICE:
        member = Int(draw_row_index(key, r, i % n_x, Int32(s))) == i // n_x
    elif src == PERM_SRC_CHOICE_EXACT:
        member = exact_choice(r, n_x, i % n_x, s) == i // n_x
    elif src >= PERM_SRC_FLIP:
        var second = i >= n_x
        member = _pair_trades[src](key, r, n_x, i - n_x if second else i) == second
    else:
        member = _perm_in_first[key_mask](key, r, i, kstar, jstar)
    return member


#: the floats a pool of n values takes for an order statistic (lane w777): the pool, its values ascending, their
#: pooled positions (int32 bits) and the statistic's parameter
@always_inline
def perm_order_words(n_pooled: Int) -> Int:
    return 3 * n_pooled + 1


@always_inline
def _perm_order_value[
    stat: Int, tpb: Int, src: Int, key_mask: UInt64, infinite: Bool, wo: MutOrigin
](
    pooled: MutPointer[Float32, MutAnyOrigin],
    words: MutPointer[Int32, wo, address_space = AddressSpace.SHARED],
    n_pooled: Int,
    n_x: Int,
    key: UInt64,
    r: Int,
    kstar: UInt64,
    jstar: Int,
    s: Int,
    x_minor: Bool,
) -> Float32:
    """An order statistic of the first group (lane w777). NO SORT PER
    REPLICATE: the pool is sorted once (`perm_order_words`' layout) and a
    group's values ascending are the members met walking that order, so the
    member at sorted place k has the rank `members before k`: one block scan
    a row of places. `quantile`: the values at the two ranks of DEVIATION
    1698's position, each the pinned sum of one value and zeros, which is
    the value; `trimmed_mean`: the pinned tree over the sorted places, +0.0
    at a place that is no member or is cut. Every thread calls it; only
    thread 0's value is meaningful."""
    comptime lanes = PINNED_SUM_W // tpb
    var tid = Int(thread_idx.x)
    var arg = pooled.unsafe_load(3 * n_pooled)
    var h = quantile_position(n_x, arg)
    var lo = quantile_lower_index(h, n_x)
    var hi = min(lo + 1, n_x - 1)
    var cut = trim_count(n_x, arg)
    var before = 0
    var low = Float32(0.0)
    var high = Float32(0.0)
    for c in range(chunk_count(n_pooled)):
        var va = SIMD[DType.float32, lanes](0.0)
        var vb = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var k = c * PINNED_SUM_W + tid + lane * tpb
            var inside = False
            if k < n_pooled:
                var at = Int(bitcast[DType.int32](pooled.unsafe_load(2 * n_pooled + k)))
                inside = _perm_member[src, key_mask](words, at, key, r, kstar, jstar, n_x, s, x_minor)
            var one = Int32(1) if inside else Int32(0)
            var rank = before + Int(block_prefix_sum[block_size=tpb](one)) - 1
            # the row's member count to every thread: at most tpb, exact in float32
            var row = SIMD[DType.float32, lanes](0.0)
            row[lane] = Float32(one)
            before += Int(_block_broadcast[tpb](virtual_block_sum[tpb](row)))
            if inside:
                var v = ftz(pooled.unsafe_load(n_pooled + k))
                comptime if stat == STAT_QUANTILE:
                    if rank == lo:
                        va[lane] = v
                    if rank == hi:
                        vb[lane] = v
                else:
                    if rank >= cut and rank < n_x - cut:
                        va[lane] = v
        var ta = virtual_block_sum[tpb](va)
        if tid == 0:
            low = ftz(low + ta)
        comptime if stat == STAT_QUANTILE:
            var tb = virtual_block_sum[tpb](vb)
            if tid == 0:
                high = ftz(high + tb)
    var value = Float32(0.0)
    if tid == 0:
        comptime if stat == STAT_QUANTILE:
            comptime if infinite:
                value = perm_quantile_value(low, high, ftz(h - Float32(lo)))
            else:
                value = quantile_interpolate(low, high, ftz(h - Float32(lo)))
        else:
            value = _mean_of_sum(low, n_x - 2 * cut)
    return value


def perm_order_keys_kernel(keys: MutPointer[UInt64, MutAnyOrigin], pooled: MutPointer[Float32, MutAnyOrigin], n: Int32):
    """The pool's binary64 words, `device_sort_ids64`'s keys."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        keys.unsafe_store(i, dfrom_f32(ftz(pooled.unsafe_load(i))))


def perm_samples_mirror_kernel(pooled: MutPointer[Float32, MutAnyOrigin], n_in: Int32):
    """The second half of a one-sample 'samples' pool: -x beside x (SciPy's `data[0]` and `-data[0]`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if i < n:
        pooled.unsafe_store(n + i, -pooled.unsafe_load(i))


def perm_nan_part_kernel(pooled: MutPointer[Float32, MutAnyOrigin], marks: MutPointer[Float32, MutAnyOrigin], n: Int32):
    """The pool's marks (`perm_nan_mark`), and 0 in the pool for each NaN."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var v = pooled.unsafe_load(i)
        marks.unsafe_store(i, perm_nan_mark(v))
        if v != v:
            pooled.unsafe_store(i, Float32(0.0))


def perm_nan_join_kernel(values: MutPointer[Float32, MutAnyOrigin], marks: MutPointer[Float32, MutAnyOrigin], n: Int32):
    """`perm_nan_join` of every value with its rearrangement's mark."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        values.unsafe_store(i, perm_nan_join(values.unsafe_load(i), marks.unsafe_load(i)))


def perm_order_fill_kernel(
    pooled: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], n_in: Int32, q_or_prop: Float32
):
    """`perm_order_words`' parts behind the pool: the sorted values, their positions (ties by position), the parameter."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if k == 0:
        pooled.unsafe_store(3 * n, q_or_prop)
    if k < n:
        var at = ids.unsafe_load(k)
        pooled.unsafe_store(n + k, pooled.unsafe_load(Int(at)))
        pooled.unsafe_store(2 * n + k, bitcast[DType.float32](Int32(at)))


def perm_pairs_setup_kernel[tpb: Int](
    stats: MutPointer[Float32, MutAnyOrigin], pooled: MutPointer[Float32, MutAnyOrigin], n_in: Int32
):
    """One block: the eight words `_arranged_pearson` answers for the samples as they stand, the OBSERVED correlation
    first."""
    if Int(block_idx.x) != 0:
        return
    var words = stack_allocation[1, Scalar[DType.int32], address_space = AddressSpace.SHARED]()  # unread
    var kept = _arranged_pearson[tpb, PERM_SRC_STANDS](pooled, words, Int(n_in), UInt64(0), 0)
    if Int(thread_idx.x) == 0:
        kept[0] = canonicalize_nan(kept[0])
        for k in range(8):  # small-loop(the kept words)
            stats.unsafe_store(k, kept[k])


def perm_pairings_kernel[tpb: Int, exact: Bool](
    null_dist: MutPointer[Float32, MutAnyOrigin],
    pooled: MutPointer[Float32, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_in: Int32,
):
    """`permutation_type='pairings'` with `pearson` (lane w777), ONE BLOCK PER
    REPLICATE: null[r] is the correlation of x with y in pairing r's order
    (`pair_partner`; `exact`: `exact_pairing_map`, thread 0's words). The
    means, the scales and the spreads are the observed sample's
    (`perm_pairs_setup_kernel`): an order changes none, so only the cross
    product is summed, the pinned tree over the first sample's positions."""
    comptime lanes = PINNED_SUM_W // tpb
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var r = Int(r_first_in) + rr
    var key = key_join(lo_bits, hi_bits)
    var half = rs_permutation_half(UInt64(n))
    var words = stack_allocation[3 * EXACT_PAIR_MAX, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    comptime if exact:
        if tid == 0:
            exact_pairing_map(words, r, n)
        barrier()
    var cx = stats.unsafe_load(1)
    var cy = stats.unsafe_load(2)
    var sx = stats.unsafe_load(5)
    var sy = stats.unsafe_load(6)
    var sxy = Float32(0.0)
    for c in range(chunk_count(n)):
        var v = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = c * PINNED_SUM_W + tid + lane * tpb
            if i < n:
                var at: Int
                comptime if exact:
                    at = Int(words[unsafe_offset=i])
                else:
                    at = pair_partner(key, r, n, half, i)
                v[lane] = ftz(identical_mul(
                    pair_deviation(ftz(pooled.unsafe_load(i)), cx, sx),
                    pair_deviation(ftz(pooled.unsafe_load(n + at)), cy, sy),
                ))
        var t = virtual_block_sum[tpb](v)
        if tid == 0:
            sxy = ftz(sxy + t)
    if tid == 0:
        null_dist.unsafe_store(
            rr, canonicalize_nan(pair_correlation(sxy, stats.unsafe_load(3), stats.unsafe_load(4)))
        )


@always_inline
def _perm_split_value[
    stat: Int, tpb: Int, src: Int, key_mask: UInt64, infinite: Bool, wo: MutOrigin
](
    pooled: MutPointer[Float32, MutAnyOrigin],
    words: MutPointer[Int32, wo, address_space = AddressSpace.SHARED],
    n_pooled: Int,
    n_x: Int,
    key: UInt64,
    r: Int,
    kstar: UInt64,
    jstar: Int,
    s: Int,
    x_minor: Bool,
) -> Float32:
    """THE ONE STATISTIC BODY of the two-sample permutation null (lane
    w602a, T2; it was written out three times, in `perm_stat_kernel`,
    `perm_select_stat_kernel` and the lane's `perm_exact_stat_kernel`): the
    membership-masked folds over the ORIGINAL pooled positions ascending,
    `+0.0` for the other group, both `virtual_block_sum`'s tree; `diff_means`
    the two means' flushed difference, `mean` the first group's mean, `std`
    the two-pass ddof=1 spread of the first group. Every thread of the block
    calls it (the trees are block-wide); only thread 0's value is meaningful.
    The words are the same as each kernel's old phase 3, so nothing moves.

    The order statistics (lane w777: `quantile` and `trimmed_mean` of the
    first group) read the pool in its ONE sorted order instead,
    `_perm_order_value`."""
    comptime if stat == STAT_QUANTILE or stat == STAT_TRIMMED_MEAN:
        return _perm_order_value[stat, tpb, src, key_mask, infinite](
            pooled, words, n_pooled, n_x, key, r, kstar, jstar, s, x_minor
        )
    comptime lanes = PINNED_SUM_W // tpb
    var tid = Int(thread_idx.x)
    var n_y = n_pooled - n_x
    var chunks = chunk_count(n_pooled)
    var sum_x = Float32(0.0)
    var sum_y = Float32(0.0)
    for c in range(chunks):
        var vx = SIMD[DType.float32, lanes](0.0)
        var vy = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = c * PINNED_SUM_W + tid + lane * tpb
            if i < n_pooled:
                var v = ftz(pooled.unsafe_load(i))
                if _perm_member[src, key_mask](words, i, key, r, kstar, jstar, n_x, s, x_minor):
                    vx[lane] = v
                else:
                    vy[lane] = v
        var tx = virtual_block_sum[tpb](vx)
        var ty = virtual_block_sum[tpb](vy)
        if tid == 0:
            sum_x = ftz(sum_x + tx)
            sum_y = ftz(sum_y + ty)

    var value = Float32(0.0)
    comptime if stat == STAT_DIFF_MEANS:
        if tid == 0:
            value = ftz(_mean_of_sum(sum_x, n_x) - _mean_of_sum(sum_y, n_y))
    comptime if stat == STAT_MEAN:
        if tid == 0:
            value = _mean_of_sum(sum_x, n_x)
    comptime if stat == STAT_STD:
        var mx = _block_broadcast[tpb](_mean_of_sum(sum_x, n_x))
        var ssd = Float32(0.0)
        for c2 in range(chunks):
            var vs = SIMD[DType.float32, lanes](0.0)
            comptime for lane in range(lanes):
                var i2 = c2 * PINNED_SUM_W + tid + lane * tpb
                if i2 < n_pooled:
                    if _perm_member[src, key_mask](words, i2, key, r, kstar, jstar, n_x, s, x_minor):
                        var dv = ftz(ftz(pooled.unsafe_load(i2)) - mx)
                        vs[lane] = ftz(identical_mul(dv, dv))
            var ts = virtual_block_sum[tpb](vs)
            if tid == 0:
                ssd = ftz(ssd + ts)
        if tid == 0:
            value = ftz(
                identical_sqrt(ftz(identical_div(ssd, Float32(n_x - 1))))
            )
    return value


def perm_select_stat_kernel[
    stat: Int, tpb: Int, key_mask: UInt64 = ~UInt64(0), exact: Bool = False, infinite: Bool = False
](
    null_dist: MutPointer[Float32, MutAnyOrigin],
    pooled: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_pooled_in: Int32,
    n_x_in: Int32,
):
    """`perm_stat_kernel`'s `null_dist[r]`, bit for bit, at any pooled
    length: the same membership mask (`rank < n_x` under the total order
    `(draw_permutation_key(key, r, j), j)`) and the same two pinned folds.

    The statistic needs only WHICH positions fall in the first group, not
    the full rank vector, so this kernel does not rank. It SELECTS the
    order's `n_x`-th smallest element `(kstar, jstar)` by radix select: 8
    byte passes over the 64-bit key (a 256-bucket integer histogram per
    pass, the keys regenerated from `(key, r, j)` each pass, nothing stored
    per position), then -- only when several positions share the key
    `kstar` and the threshold falls among them -- 4 byte passes over the
    position among those ties. A position is in the first group exactly
    when its `(key, j) <= (kstar, jstar)`, which is `rank < n_x`.

    ONE BLOCK PER REPLICATE, `O(N)` work per pass and 1 KB of threadgroup
    memory at every `N` (the counting rank was `O(N^2)` and `8 N` bytes,
    which bounded it at `PERM_MAX_POOLED`). The histogram adds are integer
    atomics: a count is the same in every arrival order, so the selected
    threshold is a pure function of the keys on every vendor.

    `key_mask` is the check's tie probe (`check_permutation_select`): a
    narrow mask makes most keys collide so the position passes run. The
    shipped kernel keeps every bit.

    `exact` (lane w602a, T2: SciPy's EXACT null of
    permutation_type='independent', chosen at compile time by the launch;
    was the separate `perm_exact_stat_kernel`, folded so the two nulls share
    ONE statistic body): block k is partition k of SciPy's lexicographic
    enumeration (`exact_minor_positions`, k = 0 .. C(n_x + n_y, n_x) - 1, so
    block 0 is the observed split); thread 0 unranks the partition's smaller
    sample into the first EXACT_MINOR_MAX words of `hist` and no key pass
    runs (no seed: the launch passes zero key words and r_first 0). The
    sampled and the exact null differ only in WHERE the membership comes
    from (`_perm_member`); the fold is `_perm_split_value` for both.
    """
    comptime assert (
        stat != STAT_PEARSON
    ), "perm_select_stat_kernel: pearson is of pairs, perm_pairings_kernel's"
    comptime assert PERM_SELECT_BUCKETS % tpb == 0, "tpb must divide 256"
    comptime assert EXACT_MINOR_MAX <= PERM_SELECT_BUCKETS, "the exact partition's words live in hist"
    comptime per = PERM_SELECT_BUCKETS // tpb
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var r = Int(r_first_in) + rr
    var tid = Int(thread_idx.x)
    var key = key_join(lo_bits, hi_bits)
    var n_pooled = Int(n_pooled_in)
    var n_x = Int(n_x_in)

    var hist = stack_allocation[
        PERM_SELECT_BUCKETS,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    var sel = stack_allocation[
        4,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()

    var kstar = UInt64(0)
    var jstar = n_pooled
    comptime if exact:
        # SciPy's exact null: partition r (= rr, r_first 0) of the
        # lexicographic enumeration, its smaller sample's positions in hist
        if tid == 0:
            _ = exact_minor_positions(hist, r, n_pooled, n_x)
        barrier()
    else:
        # The key passes: kstar is the n_x-th smallest key, `need` how many
        # of the positions holding exactly kstar the first group takes.
        var need = n_x
        var eq_count = 0
        for p in range(8):
            var shift = 56 - 8 * p
            comptime for b in range(per):
                hist[unsafe_offset=tid * per + b] = Int32(0)
            barrier()
            var j = tid
            while j < n_pooled:
                var k = draw_permutation_key(key, r, j) & key_mask
                var live = True
                if p > 0:
                    live = (k >> UInt64(shift + 8)) == (kstar >> UInt64(shift + 8))
                if live:
                    _ = Atomic.fetch_add(
                        hist.unsafe_offset(Int((k >> UInt64(shift)) & UInt64(255))),
                        Int32(1),
                    )
                j += tpb
            barrier()
            _perm_select_digit[tpb](hist, sel, need, tid)
            kstar = kstar | (UInt64(Int(sel[unsafe_offset=0])) << UInt64(shift))
            need = Int(sel[unsafe_offset=1])
            eq_count = Int(sel[unsafe_offset=2])
            barrier()

        # The tie passes, only when the threshold splits a run of equal keys
        # (probability ~ N^2 / 2^65 per replicate): select the need-th
        # smallest position among the positions holding kstar.
        if eq_count != need:
            var jpre = 0
            for p in range(4):
                var shift = 24 - 8 * p
                comptime for b in range(per):
                    hist[unsafe_offset=tid * per + b] = Int32(0)
                barrier()
                var j = tid
                while j < n_pooled:
                    if (draw_permutation_key(key, r, j) & key_mask) == kstar:
                        var live = True
                        if p > 0:
                            live = (j >> (shift + 8)) == (jpre >> (shift + 8))
                        if live:
                            _ = Atomic.fetch_add(
                                hist.unsafe_offset((j >> shift) & 255), Int32(1)
                            )
                    j += tpb
                barrier()
                _perm_select_digit[tpb](hist, sel, need, tid)
                jpre = jpre | (Int(sel[unsafe_offset=0]) << shift)
                need = Int(sel[unsafe_offset=1])
                barrier()
            jstar = jpre

    # Phase 3: the ONE statistic body of the permutation null (lane w602a),
    # the membership regenerated from the threshold or read from the
    # partition. `s` / `x_minor` are the exact partition's (unread when
    # sampled).
    comptime src = PERM_SRC_EXACT if exact else PERM_SRC_DRAW
    var value = _perm_split_value[stat, tpb, src, key_mask, infinite](
        pooled, hist, n_pooled, n_x, key, r, kstar, jstar,
        min(n_x, n_pooled - n_x), n_x <= n_pooled - n_x,
    )

    if tid == 0:
        null_dist.unsafe_store(rr, canonicalize_nan(value))


# (lane w602a: `perm_exact_stat_kernel` folded into `perm_select_stat_kernel[..., exact=True]`: one statistic body,
# `_perm_split_value`, for the sampled and the exact null; it never reached main.)


def perm_samples_kernel[two: Bool, tpb: Int, exact: Bool = False](
    null_dist: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_in: Int32,
):
    """`permutation_type='samples'` (2026-09-28): SciPy's paired-sample null.
    ONE BLOCK PER REPLICATE. Pair `i` trades its two observations when
    `draw_pair_flip(key, r, i)`; `two`: `null[r] = mean(x') - mean(y')`
    (`diff_means`), each mean the pinned tree over positions ascending, the
    difference one flushed subtraction (the independent arm's spelling);
    one sample: SciPy's convention that the second sample is `-x`, so
    `null[r] = mean(x')` with `x'_i = -x_i` where the coin flips (`mean`).
    No rank, no threadgroup memory: `n` is bounded only by the position map.

    `exact` (lane w602, T2: SciPy's exact test, chosen at compile time by the
    launch): replicate r is arrangement r of the enumeration (`exact_flip`:
    pair i swapped when bit n - 1 - i of r is set), r = 0 .. 2**n - 1, so
    the null holds every arrangement once and reads no seed."""
    comptime lanes = PINNED_SUM_W // tpb
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var r = Int(r_first_in) + rr
    var tid = Int(thread_idx.x)
    var key = key_join(lo_bits, hi_bits)
    var n = Int(n_in)
    var sum_x = Float32(0.0)
    var sum_y = Float32(0.0)
    for c in range(chunk_count(n)):
        var vx = SIMD[DType.float32, lanes](0.0)
        var vy = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = c * PINNED_SUM_W + tid + lane * tpb
            if i < n:
                var a = ftz(x.unsafe_load(i))
                var flip = False
                comptime if exact:
                    flip = exact_flip(r, n, i)
                else:
                    flip = draw_pair_flip(key, r, i)
                comptime if two:
                    var b = ftz(y.unsafe_load(i))
                    vx[lane] = b if flip else a
                    vy[lane] = a if flip else b
                else:
                    vx[lane] = -a if flip else a
        var tx = virtual_block_sum[tpb](vx)
        if tid == 0:
            sum_x = ftz(sum_x + tx)
        comptime if two:
            var ty = virtual_block_sum[tpb](vy)
            if tid == 0:
                sum_y = ftz(sum_y + ty)
    if tid == 0:
        var value: Float32
        comptime if two:
            value = ftz(_mean_of_sum(sum_x, n) - _mean_of_sum(sum_y, n))
        else:
            value = _mean_of_sum(sum_x, n)
        null_dist.unsafe_store(rr, canonicalize_nan(value))


def perm_samples_split_kernel[stat: Int, tpb: Int, src: Int, infinite: Bool = False](
    null_dist: MutPointer[Float32, MutAnyOrigin],
    pooled: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_in: Int32,
    samples_in: Int32,
):
    """`permutation_type='samples'` of `mean`, `std`, `quantile` or
    `trimmed_mean` of the first sample (lane w782), ONE BLOCK PER REPLICATE:
    the pool holds the n first observations and the n second ones (one
    sample: -x), and the arranged first sample is the half of it the coins
    name (`_perm_member`, src PERM_SRC_FLIP, _FLIP_EXACT or _STANDS); of more
    samples, the observation drawn at each place (PERM_SRC_CHOICE). The
    statistic is `_perm_split_value`'s, the order statistics' walk of the
    once-sorted pool included. `perm_samples_kernel` stays the body of
    'diff_means' and of one sample's mean."""
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var n = Int(n_in)
    # no word is stored: the membership is a function of the position
    var words = stack_allocation[1, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var value = _perm_split_value[stat, tpb, src, ~UInt64(0), infinite](
        pooled, words, Int(samples_in) * n, n, key_join(lo_bits, hi_bits), Int(r_first_in) + rr, UInt64(0), 0,
        Int(samples_in), False,
    )
    if Int(thread_idx.x) == 0:
        null_dist.unsafe_store(rr, canonicalize_nan(value))


@always_inline
def _arranged_place[src: Int, second: Bool, wo: MutOrigin](
    words: MutPointer[Int32, wo, address_space = AddressSpace.SHARED], key: UInt64, r: Int, n: Int, half: Int, i: Int
) -> Int:
    """The pool position of pair `i`'s first (`second` False) or second observation in rearrangement `r` of the 2 n
    pool. A trade (`_pair_trades`), or permutation_type='independent' of a statistic of pairs, whose rearranged samples
    are paired as they stand: PERM_SRC_SHUFFLE an order of the whole pool, PERM_SRC_PARTITION partition r of SciPy's
    enumeration, each sample's positions ascending (`words`: the first sample's, `exact_minor_positions`).
    PERM_SRC_REDRAWN: replicate `r` of a bootstrap that draws each sample by itself."""
    comptime if src == PERM_SRC_SHUFFLE:
        return pair_partner(key, r, 2 * n, half, n + i if second else i)
    elif src == PERM_SRC_REDRAWN:
        comptime if second:
            return n + Int(draw_row_index(key, r, n + i, Int32(n)))
        else:
            return Int(draw_row_index(key, r, i, Int32(n)))
    elif src == PERM_SRC_PARTITION:
        comptime if second:
            var at = i
            for t in range(n):  # small-loop(one sample's positions, at most 17)
                if Int(words[unsafe_offset=t]) <= at:
                    at += 1
            return at
        else:
            return Int(words[unsafe_offset=i])
    else:
        return n + i if _pair_trades[src](key, r, n, i) != second else i


@always_inline
def _arranged_sum[tpb: Int, mode: Int, src: Int, wo: MutOrigin](
    pooled: MutPointer[Float32, MutAnyOrigin], words: MutPointer[Int32, wo, address_space = AddressSpace.SHARED],
    n: Int, key: UInt64, r: Int, half: Int, cx: Float32, cy: Float32, sx: Float32, sy: Float32,
) -> Tuple[Float32, Int32]:
    """One pinned sum over the n pairs (a, b) of rearrangement r (`_arranged_place`): mode 0 a, 1 b, 2 a's squared
    scaled deviations, 3 b's, 4 the cross product (`pair_deviation`; cx, cy the scaled means). Only thread 0's sum is
    meaningful. Modes 0 and 1 also answer this thread's `pair_scale_word`."""
    comptime lanes = PINNED_SUM_W // tpb
    var tid = Int(thread_idx.x)
    var total = Float32(0.0)
    var seen = Int32(0)
    var first = Float32(0.0)
    comptime if mode < 2:
        first = ftz(pooled.unsafe_load(_arranged_place[src, mode == 1](words, key, r, n, half, 0)))
    for c in range(chunk_count(n)):
        var v = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = c * PINNED_SUM_W + tid + lane * tpb
            if i < n:
                comptime if mode < 2:
                    var a = ftz(pooled.unsafe_load(_arranged_place[src, mode == 1](words, key, r, n, half, i)))
                    v[lane] = a
                    seen = pair_scale_join(seen, pair_scale_word(a, first))
                elif mode == 4:
                    var da = pair_deviation(
                        ftz(pooled.unsafe_load(_arranged_place[src, False](words, key, r, n, half, i))), cx, sx)
                    var db = pair_deviation(
                        ftz(pooled.unsafe_load(_arranged_place[src, True](words, key, r, n, half, i))), cy, sy)
                    v[lane] = ftz(identical_mul(da, db))
                else:
                    var d = pair_deviation(
                        ftz(pooled.unsafe_load(_arranged_place[src, mode == 3](words, key, r, n, half, i))),
                        cy if mode == 3 else cx, sy if mode == 3 else sx)
                    v[lane] = ftz(identical_mul(d, d))
        var t = virtual_block_sum[tpb](v)
        if tid == 0:
            total = ftz(total + t)
    return (total, seen)


@always_inline
def _arranged_pearson[tpb: Int, src: Int, wo: MutOrigin](
    pooled: MutPointer[Float32, MutAnyOrigin], words: MutPointer[Int32, wo, address_space = AddressSpace.SHARED],
    n: Int, key: UInt64, r: Int,
) -> SIMD[DType.float32, 8]:
    """Pearson's r of rearrangement r of the 2 n pool and what a pairing keeps: [r, the two scaled means, sxx, syy, the
    two scales, 0]. Every thread calls it; r, sxx and syy are thread 0's."""
    var half = rs_permutation_half(UInt64(2 * n))
    var zero = Float32(0.0)
    var a = _arranged_sum[tpb, 0, src](pooled, words, n, key, r, half, zero, zero, zero, zero)
    var b = _arranged_sum[tpb, 1, src](pooled, words, n, key, r, half, zero, zero, zero, zero)
    var seen_a = _block_scale_word[tpb](a[1])
    var seen_b = _block_scale_word[tpb](b[1])
    var sx = pair_unit_scale(seen_a)
    var sy = pair_unit_scale(seen_b)
    var cx = ftz(identical_mul(_block_broadcast[tpb](_mean_of_sum(a[0], n)), sx))
    var cy = ftz(identical_mul(_block_broadcast[tpb](_mean_of_sum(b[0], n)), sy))
    var sxx = pair_spread(seen_a, _arranged_sum[tpb, 2, src](pooled, words, n, key, r, half, cx, cy, sx, sy)[0])
    var syy = pair_spread(seen_b, _arranged_sum[tpb, 3, src](pooled, words, n, key, r, half, cx, cy, sx, sy)[0])
    var sxy = _arranged_sum[tpb, 4, src](pooled, words, n, key, r, half, cx, cy, sx, sy)[0]
    var kept = SIMD[DType.float32, 8](0.0)
    kept[0] = pair_correlation(sxy, sxx, syy)
    kept[1] = cx
    kept[2] = cy
    kept[3] = sxx
    kept[4] = syy
    kept[5] = sx
    kept[6] = sy
    return kept


def perm_samples_pearson_kernel[tpb: Int, src: Int](
    null_dist: MutPointer[Float32, MutAnyOrigin],
    pooled: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    r_first_in: Int32,
    n_replicates_in: Int32,
    n_in: Int32,
):
    """`permutation_type='samples'` and 'independent' of `pearson` (lane w782),
    ONE BLOCK PER REPLICATE over the pool of the two samples: either
    rearrangement moves both samples' means and spreads, so every replicate
    sums its own (`_arranged_pearson`); `src` is `_arranged_place`'s."""
    var rr = Int(block_idx.x)
    if rr >= Int(n_replicates_in):
        return
    var n = Int(n_in)
    var r = Int(r_first_in) + rr
    var words = stack_allocation[EXACT_MINOR_MAX, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    comptime if src == PERM_SRC_PARTITION:
        if Int(thread_idx.x) == 0:
            _ = exact_minor_positions(words, r, 2 * n, n)
        barrier()
    var kept = _arranged_pearson[tpb, src](pooled, words, n, key_join(lo_bits, hi_bits), r)
    if Int(thread_idx.x) == 0:
        null_dist.unsafe_store(rr, canonicalize_nan(kept[0]))


def pearson_point_kernel[tpb: Int](
    dst: MutPointer[Float32, MutAnyOrigin], x: MutPointer[Float32, MutAnyOrigin], n_in: Int32, n_features_in: Int32
):
    """The bootstrap's point estimate of `pearson`: the replicate's own body over the sample as it stands (the
    leave-one-out view with no row left out). One block."""
    if Int(block_idx.x) != 0:
        return
    var n = Int(n_in)
    var value = resample_fold_value[STAT_PEARSON, tpb, True](x, UInt64(0), n, n, Int(n_features_in), n_in)
    if Int(thread_idx.x) == 0:
        dst.unsafe_store(0, canonicalize_nan(value))


# ===========================================================================
# THE MONTE CARLO INTEGRAND, AND WHY IT IS IN THIS FILE
#
# `monte_carlo_integrate(f, lower, upper, n_samples, seed)` is
# `volume * mean(f(x_i))` over points drawn uniformly from a rectangle. The
# `mean` is a fold and the fold has to be pinned, so the integrand is a
# comptime arm of a kernel exactly as the statistics are, and it lives beside
# them rather than in a file of its own.
#
# NO SciPy COUNTERPART. `scipy.stats.monte_carlo_test` is a HYPOTHESIS TEST --
# it draws null samples from `rvs` and compares a statistic -- and is not an
# integrator; `scipy.integrate` has no Monte Carlo rule at all. So this entry
# point takes its name from what it does and NOT from a SciPy function, which
# is the README's rule: a parameter means what SciPy's parameter of that name
# means, or it is named differently.
#
# WHY IT IS THE LANE'S ARITHMETIC-INTENSITY ARGUMENT. Every other entry point
# reads a sample out of memory once per drawn index. This one reads nothing:
# the coordinate IS the draw, the draw is register-resident integer
# arithmetic (twenty Philox rounds per coordinate), and the only memory
# traffic in the whole run is `ceil(n_samples / 256)` partial floats written
# out. It is the case where the position map's price (DEVIATION 1690) buys
# the most and costs the least. THE INTEGRATOR HAS NEVER BEEN TIMED; the
# lane's one timing is the bootstrap's FAST NVIDIA row in
# `resample/README.md`.
#
# THE TWO-STAGE FOLD IS `metrics/checks/pinned_sum.mojo`'S, WHOLE. Chunk
# `c` is samples `[c*256, (c+1)*256)`, one `virtual_block_sum` tree per chunk,
# one partial float per chunk, and the host folds the partials ASCENDING with
# that file's own `host_fold_partials`. A physical block serves chunks
# `linear_block_id(), + physical_block_count(), ...`, so the GRID SHAPE and
# the BLOCK COUNT reach nothing: they decide which block computes a chunk and
# never which values share one.
# ===========================================================================

#: `f(x) = 1`. The control: the estimate is the box VOLUME exactly, for any
#: draws, because the fold of `n` ones is `n` exactly (integers below 2^24)
#: and `n/n` is 1 exactly. It DOES NOT DRAW -- deliberately, so that a
#: sabotage of the position map leaves it untouched and a sabotage of the
#: volume factor does not.
comptime MC_F_CONST = 0

#: `f(x) = x0 + x1`. Integral over the box is `V * (mid0 + mid1)`.
comptime MC_F_SUM = 1

#: `f(x) = x0 * x1`. Integral over the box is `V * mid0 * mid1`, the
#: coordinates being independent. The one integrand here whose closed form
#: needs that independence, so a correlated position map shows up in it and
#: in nothing else.
comptime MC_F_PRODUCT = 2

comptime MC_F_COUNT = 3

#: Every supplied integrand is two-dimensional. The map itself is not: it is
#: `(sample, dimension)` for any dimension count, and a third integrand over
#: three dimensions is one arm plus one closed form.
comptime MC_DIMS = 2


@always_inline
def mc_integrand[f_id: Int](
    key: UInt64,
    i: Int,
    lower: MutPointer[Float32, MutAnyOrigin],
    span: MutPointer[Float32, MutAnyOrigin],
) -> Float32:
    """`f` at the `i`-th point of the box.

    The point is not stored anywhere: dimension `d` is
    `draw_uniform_in(key, i, d, lower[d], span[d])`, position `(i, d)` of the
    ONE map (`index_map.mojo`). `monte_carlo_point_kernel` writes the same
    coordinates when the card wants them recorded, and
    `check_index_map_is_positional` holds the two to each other.
    """
    comptime if f_id == MC_F_CONST:
        return Float32(1.0)
    var x0 = draw_uniform_in(
        key, i, 0, lower.unsafe_load(0), span.unsafe_load(0)
    )
    var x1 = draw_uniform_in(
        key, i, 1, lower.unsafe_load(1), span.unsafe_load(1)
    )
    comptime if f_id == MC_F_SUM:
        return ftz(x0 + x1)
    return ftz(identical_mul(x0, x1))


def monte_carlo_chunk_kernel[f_id: Int, tpb: Int](
    partials: MutPointer[Float32, MutAnyOrigin],
    lower: MutPointer[Float32, MutAnyOrigin],
    span: MutPointer[Float32, MutAnyOrigin],
    lo_bits: Int32,
    hi_bits: Int32,
    i_first_in: Int32,
    n_samples_in: Int32,
    n_chunks_in: Int32,
):
    """One `PINNED_SUM_W` chunk of integrand values per iteration, its tree
    total into `partials[chunk]`.

    `i_first` is the batch-invariance handle again: sample 7 of a million is
    `i_first = 7, n_samples = 1`, and it must produce the same integrand
    value as sample 7 of the full run.

    EVERY THREAD REACHES `virtual_block_sum` on every iteration, and the loop
    bound is uniform across the block (`linear_block_id` and
    `physical_block_count` are block-uniform), so no thread can leave the
    primitive early.
    """
    comptime lanes = PINNED_SUM_W // tpb
    comptime assert lanes * tpb == PINNED_SUM_W, (
        "monte_carlo_chunk_kernel: tpb must divide PINNED_SUM_W"
    )
    var key = key_join(lo_bits, hi_bits)
    var tid = Int(thread_idx.x)
    var n_samples = Int(n_samples_in)
    var n_chunks = Int(n_chunks_in)
    var stride = physical_block_count()
    var chunk = linear_block_id()
    while chunk < n_chunks:
        var vals = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = chunk * PINNED_SUM_W + tid + lane * tpb
            if i < n_samples:
                vals[lane] = mc_integrand[f_id](
                    key, Int(i_first_in) + i, lower, span
                )
        var total = virtual_block_sum[tpb](vals)
        if tid == 0:
            partials.unsafe_store(chunk, ftz(total))
        chunk += stride


def mc_finish_host(
    partials: List[Float32], n_chunks: Int, n_samples: Int, volume: Float32
) -> Float32:
    """`volume * (fold(partials) / n_samples)`, on the host, in that order.

    `host_fold_partials` is `metrics/checks/pinned_sum.mojo`'s ascending
    serial chain through `ftz` -- the same second stage every metric in this
    repository uses, not a second one.

    THE ORDER IS PINNED AND IT MATTERS: `V * (S / n)` and `(V * S) / n` are
    different floats. The mean-then-scale form is chosen because the mean is
    the quantity with a meaning (it is the integrand's average over the box,
    and it is what `resample.mc.mean` records), so a reader can check the
    scaling separately from the estimate.
    """
    var s = host_fold_partials(partials, n_chunks)
    var mean = _mean_of_sum(s, n_samples)
    return ftz(identical_mul(volume, mean))


def mc_box_volume(lower: List[Float32], upper: List[Float32]) -> Float32:
    """`prod(upper[d] - lower[d])`, ascending in `d`, through `ftz`. Two
    dimensions today; the loop is general so a third integrand needs no
    change here."""
    var v = Float32(1.0)
    for d in range(len(lower)):
        v = ftz(identical_mul(v, ftz(upper[d] - lower[d])))
    return v


def mc_closed_form[f_id: Int](
    lower: List[Float32], upper: List[Float32]
) -> Float32:
    """The exact integral, for the gate. Derived by hand, not by quadrature:

        const    V
        sum      V * (mid0 + mid1)
        product  V * mid0 * mid1          (the coordinates are independent)

    with `mid_d = (lower[d] + upper[d]) / 2`. On the unit square those are
    1, 1 and 0.25; on the `[-2, 2] x [0.5, 2.5]` box they are 8, 12 and 0.
    """
    var v = mc_box_volume(lower, upper)
    comptime if f_id == MC_F_CONST:
        return v
    var mid0 = ftz(ftz(lower[0] + upper[0]) * Float32(0.5))
    var mid1 = ftz(ftz(lower[1] + upper[1]) * Float32(0.5))
    comptime if f_id == MC_F_SUM:
        return ftz(identical_mul(v, ftz(mid0 + mid1)))
    return ftz(identical_mul(v, ftz(identical_mul(mid0, mid1))))
