# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What turns a distribution into an answer: percentile, basic, BCa,
the jackknife, the standard error and the permutation p-value.

NO UPSTREAM KERNEL. `scipy/stats/_resampling.py` defines the SEMANTICS of
every quantity below and is read as the ORACLE; its implementation is
`numpy` over a last axis and is never the design source. Each function names
the SciPy expression it reproduces so a reader can diff them line by line.

============ WHERE THE ARITHMETIC RUNS, AND WHY ============

EVERYTHING IN THIS FILE EXCEPT THE JACKKNIFE RUNS ON THE HOST, and that is a
decision rather than a leftover. The inputs are the bootstrap distribution
(already back on the host, because the caller is returned it) and four
scalars. CONTRIBUTING.md (Algorithms and references) is explicit that host work the GPU path needs is
not a "CPU path", and IDENTITY_PATHS row 18 is equally explicit about the one
thing that makes host arithmetic dangerous: a HOST LIBM call, whose last bits
differ between macOS and glibc. So the rule this file keeps is narrow and
checkable -- NOT ONE LIBM CALL. The folds are
`metrics/checks/pinned_sum.mojo::host_tree_sum`, which is the same tree the
device folds; the square roots are `identical_sqrt`; the divisions are
`identical_div`; the comparisons are comparisons. Float32 add, multiply,
divide and sqrt are correctly rounded on every host that runs this, so the
answer is a pure function of the bits.

The JACKKNIFE is on the device because it is `n` statistics over `n`
observations, which is the one quantity here that is not O(R) scalars.

============ THE STANDARD ERROR ============

`scipy.stats.bootstrap` returns
`standard_error = xp.std(theta_hat_b, correction=1, axis=-1)`. Ours is the
same quantity, two-pass, through `host_grid_sum` (DEVIATION 1697 for the
ddof, `statistics.mojo`'s header for why two-pass). The device path computes
it on the device in that order (`resample/device_post.mojo`, lane cgr5-owed
2026-10-03), as it does the BCa moments (also `host_grid_sum`) and the
p-value's and bias percentile's integer counts.

================= DEVIATION BLOCK =================

DEVIATION 1699. **BCa, CLOSED 2026-09-28 BY DEVIATION 5410.** Until then
`method='BCa'` was refused by name in both modes for want of one function,
`ndtri`; it now ships for every statistic (lane w602, T2, 2026-12-22: 'BCa'
is SciPy's default method, so pearson, quantile and trimmed_mean gained
their jackknife arms; `bca_validate`).

WHAT SciPy DOES (`_resampling.py::_bca_interval`):

    z0_hat  = ndtri(percentile_of_score(theta_hat_b, theta_hat))
    U_i     = (n - 1) * (theta_hat_dot - theta_hat_i)          jackknife
    a_hat   = (1/6) * sum(U^3)/n^3 / (sum(U^2)/n^2)^(3/2)
    z_alpha = ndtri(alpha)
    alpha_1 = ndtr(z0_hat + (z0_hat + z_alpha )/(1 - a_hat*(z0_hat + z_alpha )))
    alpha_2 = ndtr(z0_hat + (z0_hat + z_1alpha)/(1 - a_hat*(z0_hat + z_1alpha)))

WHAT IS IDENTICAL HERE AND IS SHIPPED AS A COMPUTED QUANTITY:

  * `percentile_of_score` is `(count(a < s) + count(a <= s)) / (2B)` --
    INTEGER COUNTING over the bootstrap distribution, then one division. No
    fold order, no rounding until the last op. `bca_bias_percentile`.
  * the jackknife `theta_hat_i` is `n` leave-one-out statistics, each the
    pinned tree of `statistics.mojo` (`jackknife_stat_kernel`), and the
    left-out slot is `+0.0` in the ORIGINAL n-slot chunk layout rather than
    compacted -- pinned and stated below.
  * `a_hat` is two pinned host folds and one `identical_sqrt`
    (`bca_acceleration`). `den^(3/2)` is spelled `den * sqrt(den)`, not
    `pow(den, 1.5)`: two correctly-rounded operations against `identical_pow`'s
    exp/log chain, so it is one fewer construction to certify and strictly
    fewer roundings.

THE LAST TWO LINES (`bca_interval`): `ndtri` and `ndtr` are
`checks/numerics.mojo`'s `identical_ndtri` (Wichura's AS 241 PPND7) and
`identical_ndtr` (`0.5 (1 + erf(x / sqrt 2))` through `portable_erff`),
DEVIATION 5410 / IDENTITY_PATHS row 220, certified the way `check-division`
certifies `portable_divf`: `pixi run check-ndtri` hashes 2^20 inputs per
function host and device bit for bit and bounds them against a float64
oracle (ndtri <= 8 ulps, ndtr <= 1.5e-7 absolute). SciPy's `ndtri` is
Cephes' float64 approximation, so an endpoint here agrees with SciPy's to
float32 accuracy, not bit for bit; across OUR columns it is bit for bit.
Where SciPy returns NaN endpoints with a DegenerateDataWarning (a bias
percentile of 0 or 1, a NaN adjusted level, a constant jackknife) this lane
refuses by name. It is shipped in both modes: the construction is the same
sequence of seams, so FAST is those seams' FAST arms.

DEVIATION 1700. THE JACKKNIFE'S FOLD KEEPS THE FULL n-SLOT LAYOUT. Leaving
observation `i` out is spelled as `+0.0` in slot `i` of the ordinary
`chunk_count(n)` chunking, NOT as a compaction to `n - 1` slots. Both are pure
functions and both are legitimate; this one is chosen because it makes the
jackknife's tree the SAME tree as the point estimate's for every `i`, so the
only thing that moves between `theta_hat` and `theta_hat_i` is one term. The
consequence, stated because row 39 requires it: a sample whose values are all
`-0.0` folds to `+0.0` here exactly as it does everywhere else in this lane,
and the left-out `+0.0` adds nothing to any other input. The divisor is
`n - 1`, matching SciPy's `_jackknife_resample`, which really does hand the
statistic an `n - 1` long sample.

DEVIATION 1701. `alternative` NARROWS THE INTERVAL EXACTLY AS SciPy DOES.
`scipy.stats.bootstrap` sets `alpha = (1 - confidence_level)/2` for
`'two-sided'` and `alpha = 1 - confidence_level` for the one-sided arms, then
replaces the unused endpoint with an infinity (`-inf` for `'less'`, `+inf` for
`'greater'`). Implemented the same way, infinities and all, including the ORDER: the
one-sided endpoint is computed from the same `alpha` machinery and only then
is its partner overwritten.

DEVIATION 1702. THE PERMUTATION p-VALUE CARRIES SciPy'S `gamma` TOLERANCE AND
ITS `+1`. Their expression (`_resampling.py::permutation_test`) is

    eps   = finfo(dtype).eps * 100
    gamma = abs(eps * observed)
    p_greater = (count(null >= observed - gamma) + 1) / (n_resamples + 1)

The `+1` in both places is the standard mid-p correction for a randomised
test ([2], [3] in their docstring) and is applied only when the test is NOT
exhaustive; since lane w602 (T2) the exact test enumerates every distinct
rearrangement when they number at most n_resamples, as SciPy's, and then
drops it (`adjustment` 0). `gamma`
exists because two theoretically equal statistics can be numerically distinct;
at float32 `eps*100` is 1.1920929e-05, larger than float64's, and it is
computed from OUR dtype rather than copied from theirs. The two-sided value is
`min(p_less, p_greater) * 2`, clipped to `[0, 1]`, which means THE TWO-SIDED
FLOOR IS `2/(n_resamples+1)` AND NOT `1/(n_resamples+1)`.
`check_permutation_separable` asserts both, separately, because conflating
them is the easy mistake here.
=================================================================
"""

from max.gpu import block_dim, block_idx, thread_idx

from metrics.checks.pinned_sum import (
    PINNED_SUM_W,
    canonicalize_nan,
    chunk_count,
    host_grid_sum,
    host_tree_sum,
    virtual_block_sum,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_mul,
    identical_ndtr,
    identical_ndtri,
    identical_sqrt,
)
from resample.resample_statistics import (
    RESAMPLE_MAX_SORT_CELLS,
    STAT_DIFF_MEANS,
    STAT_MEAN,
    STAT_PEARSON,
    STAT_STD,
    _block_broadcast,
    _mean_of_sum,
    quantile_of_sorted_host,
    stat_name,
    stat_needs_sort,
)


# ===========================================================================
# The methods and the alternatives
# ===========================================================================

comptime METHOD_PERCENTILE = 0
comptime METHOD_BASIC = 1
comptime METHOD_BCA = 2

comptime ALT_TWO_SIDED = 0
comptime ALT_LESS = 1
comptime ALT_GREATER = 2

#: `np.finfo(np.float32).eps * 100`, DEVIATION 1702. Written as a decimal AND
#: relied on only through comparisons, never round-tripped through a String
#: (`[[mojo-string-float-roundtrip]]`).
comptime PERM_EPS_SCALE = Float32(1.1920928955078125e-05)

comptime NEG_INF = Float32(-1.0) / Float32(0.0)
comptime POS_INF = Float32(1.0) / Float32(0.0)


def method_from_name(name: String) raises -> Int:
    """`scipy.stats.bootstrap`'s `method`. Their spellings, plus their
    case-insensitive `'BCa'`."""
    if name == "percentile":
        return METHOD_PERCENTILE
    if name == "basic":
        return METHOD_BASIC
    if name == "BCa" or name == "bca":
        return METHOD_BCA
    raise Error(
        "bootstrap: unknown method '"
        + name
        + "'; it is one of 'percentile', 'basic' and 'BCa', as in SciPy."
    )


def method_name(method: Int) -> String:
    if method == METHOD_PERCENTILE:
        return String("percentile")
    if method == METHOD_BASIC:
        return String("basic")
    if method == METHOD_BCA:
        return String("BCa")
    return String("?")


def alternative_from_name(name: String) raises -> Int:
    """SciPy's spellings, hyphen and all."""
    if name == "two-sided":
        return ALT_TWO_SIDED
    if name == "less":
        return ALT_LESS
    if name == "greater":
        return ALT_GREATER
    raise Error(
        "resample: unknown alternative '"
        + name
        + "'. SciPy's three are 'two-sided', 'less' and 'greater' (note the"
        " hyphen; 'twosided' and 'two_sided' are not their spellings and are"
        " not accepted here either)."
    )


def bca_validate(statistic: Int, n: Int) raises:
    """DEVIATION 1699 (closed 2026-09-28 by DEVIATION 5410): what BCa can be
    asked for, in one place so the wording is the same on the device path and
    the host. Lane w602 (T2, 2026-12-22: 'BCa' is SciPy's default `method`):
    every statistic has a jackknife arm -- `mean`, `std`, `diff_means` and
    `pearson` fold in `jackknife_stat_kernel`, `quantile` and `trimmed_mean`
    read the sorted sample with one observation left out
    (`jackknife_rows_kernel` + `order_stat_kernel`, whose n x (n - 1) cells
    RESAMPLE_MAX_SORT_CELLS bounds) -- so nothing is refused by name any
    more; what is left is the observations each leave-one-out sample needs."""
    if stat_needs_sort(statistic) and n * (n - 1) > RESAMPLE_MAX_SORT_CELLS:
        raise Error(
            "bootstrap: method='BCa' with statistic '"
            + stat_name(statistic)
            + "' needs the n leave-one-out samples sorted, and n * (n - 1) = "
            + String(n * (n - 1))
            + " exceeds RESAMPLE_MAX_SORT_CELLS = "
            + String(RESAMPLE_MAX_SORT_CELLS)
            + "; use method='percentile' or 'basic' for a sample this long."
        )
    var need = 3 if statistic == STAT_STD or statistic == STAT_PEARSON else 2
    if n < need:
        raise Error(
            "bootstrap: method='BCa' needs at least "
            + String(need)
            + " observations for statistic '"
            + stat_name(statistic)
            + "' (each leave-one-out sample must itself have a statistic);"
            " got n="
            + String(n)
        )


# ===========================================================================
# alpha, and the two shipped intervals
# ===========================================================================


def alpha_for(confidence_level: Float32, alternative: Int) -> Float32:
    """`alpha = (1 - confidence_level)/2` two-sided, `1 - confidence_level`
    one-sided (`scipy.stats.bootstrap`, DEVIATION 1701). One subtraction and
    at most one exact halving, so no order question arises."""
    var tail = ftz(Float32(1.0) - confidence_level)
    if alternative == ALT_TWO_SIDED:
        return ftz(tail * Float32(0.5))
    return tail


@fieldwise_init
struct Interval(ImplicitlyCopyable, Movable):
    """Two endpoints, low then high. SciPy's `ConfidenceInterval`."""

    var low: Float32
    var high: Float32


def percentile_interval(
    sorted_dist: List[Float32], n_resamples: Int, alpha: Float32
) -> Interval:
    """`quantile(theta_hat_b, [alpha, 1 - alpha])` over the SORTED bootstrap
    distribution, with `statistics.mojo`'s pinned Hyndman-Fan type 7 rule
    (DEVIATION 1698).

    `1 - alpha` is formed once, here, through `ftz` -- not recomputed at the
    call sites, so the two endpoints can never be taken at two spellings of
    the same number.
    """
    var lo = quantile_of_sorted_host(sorted_dist, 0, n_resamples, alpha)
    var hi = quantile_of_sorted_host(
        sorted_dist, 0, n_resamples, ftz(Float32(1.0) - alpha)
    )
    return Interval(lo, hi)


def basic_interval(
    sorted_dist: List[Float32],
    n_resamples: Int,
    alpha: Float32,
    theta_hat: Float32,
) -> Interval:
    """`ci_l, ci_u = 2*theta_hat - ci_u, 2*theta_hat - ci_l` applied to the
    percentile interval (`scipy.stats.bootstrap`, `method == 'basic'`).

    NOTE THE SWAP, which is theirs and is not a typo: the basic (Hall)
    interval reflects the percentile interval through the point estimate, so
    the UPPER percentile becomes the LOWER endpoint. An implementation that kept the
    order would return an interval whose ends are crossed whenever the
    distribution is skewed, and it would still look plausible.

    `2*theta_hat` is `theta_hat + theta_hat`, exact for every finite
    `theta_hat` below half of FLOAT_MAX, so it is spelled as an addition and
    not as a multiply: one fewer thing that a contraction could reach.
    """
    var p = percentile_interval(sorted_dist, n_resamples, alpha)
    var two_theta = ftz(theta_hat + theta_hat)
    return Interval(ftz(two_theta - p.high), ftz(two_theta - p.low))


def narrow_for_alternative(interval: Interval, alternative: Int) -> Interval:
    """DEVIATION 1701's second half: `'less'` sets the low endpoint to
    `-inf`, `'greater'` sets the high endpoint to `+inf`, `'two-sided'`
    changes nothing. Applied AFTER the interval is computed, exactly as
    SciPy applies it."""
    if alternative == ALT_LESS:
        return Interval(NEG_INF, interval.high)
    if alternative == ALT_GREATER:
        return Interval(interval.low, POS_INF)
    return interval


# ===========================================================================
# The standard error (host, the same tree the device folds)
# ===========================================================================


def distribution_mean(dist: List[Float32], n_resamples: Int) -> Float32:
    """`host_grid_sum / n`, the grid-wide tree of
    `metrics/checks/pinned_sum.mojo` (the device path's
    `resample/device_post.mojo::device_standard_error`; lane cgr5-owed)."""
    return _mean_of_sum(host_grid_sum(dist, n_resamples), n_resamples)


def distribution_standard_error(
    dist: List[Float32], n_resamples: Int
) raises -> Float32:
    """`xp.std(theta_hat_b, correction=1)`: two-pass, ddof = 1, the pinned
    tree both times (DEVIATION 1697).

    Raises at `n_resamples == 1` rather than dividing by zero, because a
    one-replicate bootstrap has no standard error and returning a NaN would
    put a vendor payload on a certified stage (row 39 FACT 2).
    """
    if n_resamples < 2:
        raise Error(
            "bootstrap: the standard error needs at least 2 resamples (it is"
            " the ddof=1 standard deviation of the bootstrap distribution,"
            " scipy.stats.bootstrap's correction=1); got n_resamples="
            + String(n_resamples)
        )
    var m = distribution_mean(dist, n_resamples)
    var sq = List[Float32]()
    for i in range(n_resamples):
        var d = ftz(dist[i] - m)
        sq.append(ftz(identical_mul(d, d)))
    var ssd = host_grid_sum(sq, n_resamples)
    return ftz(
        identical_sqrt(ftz(identical_div(ssd, Float32(n_resamples - 1))))
    )


# ===========================================================================
# The permutation p-value (DEVIATION 1702)
# ===========================================================================


@fieldwise_init
struct PValue(ImplicitlyCopyable, Movable):
    """The p-value plus the two counts it was computed from.

    The counts are carried out of the function ON PURPOSE.
    `check_permutation_separable` has to distinguish "the floor, because
    nothing in the null reached the observed statistic" from "the floor plus
    one, because one drawn permutation happened to reproduce the observed
    split" -- which is a legal accident of the fixture and not a defect --
    and it cannot do that from a rounded float.
    """

    var p: Float32
    var count_less: Int
    var count_greater: Int


def permutation_pvalue(
    null_dist: List[Float32],
    n_resamples: Int,
    observed: Float32,
    alternative: Int,
    adjustment: Int = 1,
) -> PValue:
    """SciPy's `permutation_test` p-value.

        gamma     = abs(eps * observed)                eps = float32 eps * 100
        p_less    = (count(null <= observed + gamma) + 1) / (n + 1)
        p_greater = (count(null >= observed - gamma) + 1) / (n + 1)
        two_sided = min(p_less, p_greater) * 2, clipped to [0, 1]

    `adjustment` is SciPy's: 1 for a sampled null, 0 for the exact test
    (lane w602, T2: every distinct rearrangement enumerated,
    `exact_minor_positions` / `exact_flip`), whose p-value is then the
    exact share count / n_max.

    THE COMPARISONS ARE COMPARISONS, so nothing here can move between
    vendors. The two divisions are `identical_div` because a vendor may
    substitute a fast reciprocal (IDENTITY_PATHS row 49) and `n + 1` is not
    a power of two. The `min` is over two values that are `+0.0` only if
    both counts are `-1`, which cannot happen, so row 39's `max(+0,-0)`
    hazard has no site here -- and it is written as a strict compare anyway,
    never as `min()`.
    """
    var b = permutation_bounds(observed)
    var n_less = 0
    var n_greater = 0
    for i in range(n_resamples):
        var v = null_dist[i]
        if v <= b[0]:
            n_less += 1
        if v >= b[1]:
            n_greater += 1
    return permutation_pvalue_of_counts(n_less, n_greater, n_resamples, alternative, adjustment)


def permutation_bounds(observed: Float32) -> Tuple[Float32, Float32]:
    """`(observed + gamma, observed - gamma)`, `gamma = abs(eps * observed)`:
    the two bounds the null is counted against."""
    var gamma = abs(ftz(identical_mul(PERM_EPS_SCALE, observed)))
    return (ftz(observed + gamma), ftz(observed - gamma))


def permutation_pvalue_of_counts(
    n_less: Int, n_greater: Int, n_resamples: Int, alternative: Int, adjustment: Int = 1
) -> PValue:
    """`permutation_pvalue` from its two counts (the device path counts on
    the device, `resample/device_post.mojo::device_counts`). `adjustment`:
    SciPy's, 1 sampled, 0 exact (`n_resamples` is then the n_max
    enumerated)."""
    var denom = Float32(n_resamples + adjustment)
    var p_less = ftz(identical_div(Float32(n_less + adjustment), denom))
    var p_greater = ftz(identical_div(Float32(n_greater + adjustment), denom))
    var p: Float32
    if alternative == ALT_LESS:
        p = p_less
    elif alternative == ALT_GREATER:
        p = p_greater
    else:
        var smaller = p_greater
        if p_less < p_greater:
            smaller = p_less
        p = ftz(smaller + smaller)
        if p > Float32(1.0):
            p = Float32(1.0)
    return PValue(p, n_less, n_greater)


# ===========================================================================
# BCa: the bias percentile, the jackknife, the acceleration, the endpoints
# (DEVIATION 1699, closed by DEVIATION 5410)
# ===========================================================================


def bca_bias_percentile(
    sorted_dist: List[Float32], n_resamples: Int, theta_hat: Float32
) -> Float32:
    """`_percentile_of_score(theta_hat_b, theta_hat)`, their `'mean'` kind:

        (count(a < s) + count(a <= s)) / (2 * B)

    INTEGER COUNTING, then one division. The counts do not care that the
    input is sorted -- it is passed sorted only because the caller has it
    that way -- so no order question, no fold, and the two `+-0.0` spellings
    of a zero statistic compare equal to each other in BOTH counts, which is
    the correct behaviour and is why this returns the same number for either
    zero sign.
    """
    var below = 0
    var at_or_below = 0
    for i in range(n_resamples):
        var v = sorted_dist[i]
        if v < theta_hat:
            below += 1
        if v <= theta_hat:
            at_or_below += 1
    return bca_bias_of_counts(below, at_or_below, n_resamples)


def bca_bias_of_counts(below: Int, at_or_below: Int, n_resamples: Int) -> Float32:
    """`bca_bias_percentile` from its two counts."""
    return ftz(
        identical_div(
            Float32(below + at_or_below), Float32(2 * n_resamples)
        )
    )


def jackknife_stat_kernel[stat: Int, tpb: Int](
    theta_i: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    n_features_in: Int32,
):
    """`theta_hat_i` for every leave-one-out sample: one block per left-out
    observation, DEVIATION 1700.

    `scipy.stats._resampling::_jackknife_resample` builds an `(n, n-1)`
    boolean mask and hands the statistic each row. Ours never materialises
    the row: slot `i` of the ordinary `chunk_count(n)` chunking holds `+0.0`
    for block `i`, and the divisor is `n - 1`. Same multiset, same divisor,
    one tree for every `i`.

    Four arms: `mean`, `std` (ddof=1), the paired `diff_means` and (lane
    w602, T2) the paired `pearson`, two-pass as `bootstrap_stat_kernel`'s
    arm: the two means over the kept rows, then the three centred products'
    trees, a constant column the canonical NaN (DEVIATION 1696). The order
    statistics' jackknife reads the sorted sample (`jackknife_rows_kernel`).
    """
    comptime assert (
        stat == STAT_MEAN or stat == STAT_STD or stat == STAT_DIFF_MEANS or stat == STAT_PEARSON
    ), "jackknife_stat_kernel: mean, std, diff_means and pearson are the arms"
    comptime lanes = PINNED_SUM_W // tpb
    var left_out = Int(block_idx.x)
    var n = Int(n_in)
    if left_out >= n:
        return
    var tid = Int(thread_idx.x)
    var d = Int(n_features_in)
    var chunks = chunk_count(n)

    var s0 = Float32(0.0)
    var s1 = Float32(0.0)
    for c in range(chunks):
        var v0 = SIMD[DType.float32, lanes](0.0)
        var v1 = SIMD[DType.float32, lanes](0.0)
        comptime for lane in range(lanes):
            var i = c * PINNED_SUM_W + tid + lane * tpb
            if i < n and i != left_out:
                v0[lane] = ftz(x.unsafe_load(i * d))
                comptime if stat == STAT_DIFF_MEANS or stat == STAT_PEARSON:
                    v1[lane] = ftz(x.unsafe_load(i * d + 1))
        var t0 = virtual_block_sum[tpb](v0)
        var t1 = virtual_block_sum[tpb](v1)
        if tid == 0:
            s0 = ftz(s0 + t0)
            s1 = ftz(s1 + t1)

    var m = n - 1
    var value = Float32(0.0)
    comptime if stat == STAT_MEAN:
        if tid == 0:
            value = _mean_of_sum(s0, m)
    comptime if stat == STAT_DIFF_MEANS:
        if tid == 0:
            value = ftz(_mean_of_sum(s0, m) - _mean_of_sum(s1, m))
    comptime if stat == STAT_STD:
        var mb = _block_broadcast[tpb](_mean_of_sum(s0, m))
        var ssd = Float32(0.0)
        for c2 in range(chunks):
            var vs = SIMD[DType.float32, lanes](0.0)
            comptime for lane in range(lanes):
                var i2 = c2 * PINNED_SUM_W + tid + lane * tpb
                if i2 < n and i2 != left_out:
                    var dv = ftz(ftz(x.unsafe_load(i2 * d)) - mb)
                    vs[lane] = ftz(identical_mul(dv, dv))
            var ts = virtual_block_sum[tpb](vs)
            if tid == 0:
                ssd = ftz(ssd + ts)
        if tid == 0:
            value = ftz(identical_sqrt(ftz(identical_div(ssd, Float32(m - 1)))))
    comptime if stat == STAT_PEARSON:
        var mxb = _block_broadcast[tpb](_mean_of_sum(s0, m))
        var myb = _block_broadcast[tpb](_mean_of_sum(s1, m))
        var sxy = Float32(0.0)
        var sxx = Float32(0.0)
        var syy = Float32(0.0)
        for c3 in range(chunks):
            var vxy = SIMD[DType.float32, lanes](0.0)
            var vxx = SIMD[DType.float32, lanes](0.0)
            var vyy = SIMD[DType.float32, lanes](0.0)
            comptime for lane in range(lanes):
                var i3 = c3 * PINNED_SUM_W + tid + lane * tpb
                if i3 < n and i3 != left_out:
                    var dx = ftz(ftz(x.unsafe_load(i3 * d)) - mxb)
                    var dy = ftz(ftz(x.unsafe_load(i3 * d + 1)) - myb)
                    vxy[lane] = ftz(identical_mul(dx, dy))
                    vxx[lane] = ftz(identical_mul(dx, dx))
                    vyy[lane] = ftz(identical_mul(dy, dy))
            var txy = virtual_block_sum[tpb](vxy)
            var txx = virtual_block_sum[tpb](vxx)
            var tyy = virtual_block_sum[tpb](vyy)
            if tid == 0:
                sxy = ftz(sxy + txy)
                sxx = ftz(sxx + txx)
                syy = ftz(syy + tyy)
        if tid == 0:
            if sxx == Float32(0.0) or syy == Float32(0.0):
                value = canonicalize_nan(Float32(0.0) / Float32(0.0))
            else:
                # DEVIATION 1695: ONE sqrt of the product, as bootstrap_stat_kernel's arm
                value = ftz(identical_div(sxy, ftz(identical_sqrt(ftz(identical_mul(sxx, syy))))))

    if tid == 0:
        theta_i.unsafe_store(left_out, canonicalize_nan(value))


def jackknife_rows_kernel(
    rows: MutPointer[Float32, MutAnyOrigin],
    sorted_x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """The order statistics' jackknife samples (lane w602, T2): row j of the
    n x (n - 1) output is the SORTED sample with its j-th value left out,
    `rows[j (n - 1) + t] = sorted_x[t if t < j else t + 1]`, so every row is
    already ascending and `order_stat_kernel` reads it as a replicate's
    sorted segment (one body: the bootstrap's own quantile and trimmed-mean
    lines). The leave-one-out statistics come out in the sorted sample's
    order; `bca_acceleration`'s sums read them in that order on every column.
    One thread per cell; no fold."""
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    var m = n - 1
    if m < 1 or tid >= n * m:
        return
    var j = tid // m
    var t = tid % m
    var src = t if t < j else t + 1
    rows.unsafe_store(tid, sorted_x.unsafe_load(src))


def bca_acceleration(theta_jack: List[Float32], n: Int) raises -> Float32:
    """`a_hat = (1/6) * (sum U^3 / n^3) / (sum U^2 / n^2)^(3/2)` with
    `U_i = (n - 1) * (theta_dot - theta_i)` (`_bca_interval`).

    The two sums are `host_grid_sum`, the device's grid-wide tree.
    `den^(3/2)` is `den * sqrt(den)` and not `identical_pow(den, 1.5)`: the
    two-operation spelling is exact for the sqrt and correctly rounded for
    the multiply, where `pow` is an exp of a log and carries that whole
    construction's error. `1/6` is spelled as a division by 6, not a
    multiplication by an inexact 0.1666..., so the constant contributes no
    rounding of its own.

    Raises when `den == 0`, i.e. every jackknife statistic is identical (a
    constant sample). SciPy returns NaN and warns; we refuse, for row 39
    FACT 2's reason -- `resample.bca.ahat` is a recorded stage and a
    computed NaN there would carry the vendor's payload.
    """
    var m = _bca_moments(theta_jack, n)
    return bca_accel_of(m.num, m.den)


@fieldwise_init
struct _BcaMoments(ImplicitlyCopyable, Movable):
    var num: Float32
    var den: Float32


def _bca_moments(theta_jack: List[Float32], n: Int) raises -> _BcaMoments:
    """One sample's `sum U^3 / n^3` and `sum U^2 / n^2` (`_bca_interval`)."""
    if n < 2:
        raise Error(
            "bootstrap: the BCa acceleration needs at least 2 observations;"
            " got n=" + String(n)
        )
    var dot = _mean_of_sum(host_grid_sum(theta_jack, n), n)
    var u2 = List[Float32]()
    var u3 = List[Float32]()
    var scale = Float32(n - 1)
    for i in range(n):
        var u = ftz(identical_mul(scale, ftz(dot - theta_jack[i])))
        var sq = ftz(identical_mul(u, u))
        u2.append(sq)
        u3.append(ftz(identical_mul(sq, u)))
    var nf = Float32(n)
    var n2 = ftz(identical_mul(nf, nf))
    var n3 = ftz(identical_mul(n2, nf))
    var num = ftz(identical_div(host_grid_sum(u3, n), n3))
    var den = ftz(identical_div(host_grid_sum(u2, n), n2))
    return _BcaMoments(num, den)


def bca_accel_of(num: Float32, den: Float32) raises -> Float32:
    if den == Float32(0.0):
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
            # fast-kernels2 (2026-12-07): SciPy's `_bca_interval` computes
            # num / den**1.5 = 0/0 = NaN (DegenerateDataWarning) and goes on;
            # `bca_interval`'s fast arm turns the NaN level into NaN ends
            return canonicalize_nan(Float32(0.0) / Float32(0.0))
        raise Error(
            "bootstrap: the BCa acceleration is 0/0 -- every leave-one-out"
            " statistic is identical, so the sample is constant under this"
            " statistic. In identical mode this is refused (in fast mode the"
            " interval is NaN, as SciPy returns): a computed NaN is not the"
            " same bits on every device. Use method='percentile'."
        )
    var den32 = ftz(identical_mul(den, ftz(identical_sqrt(den))))
    return ftz(identical_div(ftz(identical_div(num, den32)), Float32(6.0)))


def bca_acceleration_two(
    jack_0: List[Float32], n_0: Int, jack_1: List[Float32], n_1: Int
) raises -> Float32:
    """SciPy's multi-sample acceleration (`_bca_interval`, paired=False):
    `a_hat = (1/6) (num_0 + num_1) / (den_0 + den_1)^(3/2)`, each sample's
    moments over ITS OWN leave-one-out statistics (the other sample whole),
    the two sums added in sample order."""
    var m0 = _bca_moments(jack_0, n_0)
    var m1 = _bca_moments(jack_1, n_1)
    return bca_accel_of(ftz(m0.num + m1.num), ftz(m0.den + m1.den))


@fieldwise_init
struct BcaEnds(ImplicitlyCopyable, Movable):
    """BCa's two adjusted levels, the interval read at them, and z0."""

    var alpha_1: Float32
    var alpha_2: Float32
    var z0: Float32
    var interval: Interval


def bca_interval(
    sorted_dist: List[Float32],
    n_resamples: Int,
    alpha: Float32,
    z0p: Float32,
    a_hat: Float32,
) raises -> BcaEnds:
    """SciPy's `_bca_interval` endpoints, then `bootstrap`'s percentile read
    at them (DEVIATION 1699 closed by DEVIATION 5410):

        z0      = ndtri(z0p)                      z0p = bca_bias_percentile
        z_alpha = ndtri(alpha)                    z_1alpha = -z_alpha
        alpha_1 = ndtr(z0 + (z0 + z_alpha ) / (1 - a_hat (z0 + z_alpha )))
        alpha_2 = ndtr(z0 + (z0 + z_1alpha) / (1 - a_hat (z0 + z_1alpha)))
        ci      = quantile(theta_hat_b, alpha_1), quantile(theta_hat_b, alpha_2)

    `ndtri` / `ndtr` are checks/numerics.mojo's `identical_ndtri` /
    `identical_ndtr` (one construction, certified by check-ndtri); every other
    operation is one flushed add or an `identical_mul` / `identical_div`, each
    rounded on its own, in SciPy's order. The quantile is the same pinned
    type-7 rule the percentile interval reads (DEVIATION 1698).

    REFUSED where SciPy returns NaN and warns ("The BCa confidence interval
    cannot be calculated"): z0p of 0 or 1 (every replicate on one side of the
    point estimate, so z0 is infinite) and an adjusted level that is NaN.
    A NaN endpoint would carry the vendor's payload onto a recorded stage
    (IDENTITY_PATHS row 39 FACT 2).

    fast-kernels2 (2026-12-07): a `fast` library returns SciPy's answer in
    both cases instead: NaN endpoints and NaN levels (SciPy's
    `_percentile_along_axis` gives NaN for a NaN level; an infinite z0 makes
    every adjusted level NaN: -inf / +-inf or 0 * inf). A NaN point estimate
    (pearson 0/0) reaches here as z0p = 0 (no replicate compares below or
    equal to a NaN), so it is carried the same way."""
    if not (z0p > Float32(0.0) and z0p < Float32(1.0)):
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
            var nan = canonicalize_nan(Float32(0.0) / Float32(0.0))
            return BcaEnds(nan, nan, nan, Interval(nan, nan))
        raise Error(
            "bootstrap: the BCa interval cannot be calculated: the bias"
            " percentile is " + String(z0p) + " (every bootstrap replicate"
            " lies on one side of the point estimate), so z0 = ndtri(z0p) is"
            " infinite. In identical mode this is refused (in fast mode the"
            " endpoints are NaN, as SciPy returns). Use"
            " method='percentile' or more resamples."
        )
    var z0 = identical_ndtri(z0p)
    var z_alpha = identical_ndtri(alpha)
    var num1 = ftz(z0 + z_alpha)
    var num2 = ftz(z0 - z_alpha)
    var den1 = ftz(Float32(1.0) - ftz(identical_mul(a_hat, num1)))
    var den2 = ftz(Float32(1.0) - ftz(identical_mul(a_hat, num2)))
    var alpha_1 = identical_ndtr(ftz(z0 + ftz(identical_div(num1, den1))))
    var alpha_2 = identical_ndtr(ftz(z0 + ftz(identical_div(num2, den2))))
    if alpha_1 != alpha_1 or alpha_2 != alpha_2:
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
            var nan_end = canonicalize_nan(Float32(0.0) / Float32(0.0))
            return BcaEnds(
                canonicalize_nan(alpha_1), canonicalize_nan(alpha_2), z0,
                Interval(nan_end, nan_end),
            )
        raise Error(
            "bootstrap: the BCa interval cannot be calculated: an adjusted"
            " level is NaN (z0 = " + String(z0) + ", a_hat = " + String(a_hat)
            + "). In identical mode this is refused (in fast mode the"
            " endpoints are NaN, as SciPy returns). Use method='percentile'."
        )
    var lo = quantile_of_sorted_host(sorted_dist, 0, n_resamples, alpha_1)
    var hi = quantile_of_sorted_host(sorted_dist, 0, n_resamples, alpha_2)
    return BcaEnds(alpha_1, alpha_2, z0, Interval(lo, hi))

