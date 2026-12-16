# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fixed-point accumulation, because a float atomic is order-dependent
on every vendor.

NO CATBOOST COUNTERPART. This is in `checks/` because CatBoost never has
to solve it: it flushes histograms with `atomicAdd` on `float` and accepts a
non-deterministic answer. `identical` mode refuses that
answer, so the implementation needs an accumulator CatBoost's source does not contain,
and inventing one is the largest piece of non-implementation work this tree requires.

CORRECTED 2026-09-10. THIS HEADER USED TO SAY "because Metal has no float
atomic add", AND THAT IS FALSE. The recorded probe found that 1024
threads each adding 1.0 through `Atomic.fetch_add` returns exactly 1024.0 on
this machine, and `checks/kernel_matrix.mojo::column_has_float_atomics`
reports true for `COLUMN_APPLE`. `cluster/checks/reduce_by_key.mojo:129`
already said so in as many words and pointed AT THIS DOCSTRING for the
reason, which is the shape of the defect: the correct sentence was written
once, downstream, while the wrong one stayed at the entry point everybody
reads first. What Metal actually lacks is a THREADGROUP float atomic
(`autograd/kernels/mamba1_scan.mojo:1171`,
`gbdt/methods/doc_parallel_boosting.mojo:1797`), so IDENTITY_PATHS row 2's
shared accumulation has no float spelling on Apple at any width. Row 1's
global flush does have one, and IDENTICAL declines it anyway, for the reason
in the title. Declining an available instruction COSTS something, and that
cost is still UNRECORDED: no interleaved measurement of the two flushes
exists in that record.

WHY INTEGERS
------------
Integer addition is associative and exact, so a fixed-point accumulation is
order-independent: however the partial sums combine, across lanes, across
blocks, across vendors, the total is the same. That is what makes the
bit-identical column achievable at all, and it is why the `IDENTICAL` mode
REPLACES the accumulator rather than configuring it (`checks/numerics.mojo`).

THE SCALE, WHICH IS THE WHOLE PROBLEM
-------------------------------------
A gradient is a float and a slot is an `Int32`, so we multiply by a scale and
truncate. Choose the scale too small and every small gradient rounds to zero;
too large and a partial sum overflows and the answer is garbage rather than
merely imprecise. Overflow is the unacceptable failure, so the scale must be
chosen to make it IMPOSSIBLE, not unlikely.

The bound that makes it possible: **any leaf's rows are a subset of all
rows**, so the sum of magnitudes over any leaf is at most the sum of
magnitudes over the whole dataset. Compute that global sum once on the host,
and a scale that keeps IT inside `Int32` keeps every partial sum inside
`Int32`, at every node, at every depth, for the whole fit.

That is a genuinely stronger guarantee than a float accumulator gives, and it
costs one pass over the gradients per round.
"""


#: `Int32` holds up to 2^31 - 1. Reserve three bits of headroom so that the
#: sum, the sibling subtraction that follows it, and a rounding term cannot
#: reach the boundary even in the worst case.
comptime SCALE_HEADROOM_BITS = 3

#: The largest magnitude an accumulated plane may reach.
comptime SCALE_LIMIT = Float64((1 << (31 - SCALE_HEADROOM_BITS)) - 1)


def choose_scale(
    sum_of_magnitudes: Float64, row_count: Int = 0
) raises -> Float64:
    """The multiplier that makes overflow impossible for this round.

    `sum_of_magnitudes` is `sum over all rows of abs(value)` for the plane
    being accumulated, computed on the host before the round. Every partial
    sum the device forms is over a SUBSET of those rows, so its magnitude is
    at most this, and scaling it to the limit bounds every slot.

    `row_count` sharpens the bound. The blanket three headroom bits exist
    to absorb, among other things, the dithered quantizer's worst case of
    +1 unit per row (`histogram_utils.hist2_quantize`) at ANY row count.
    When the caller states its row count the allowance becomes exact:

        cell  <  sum_of_magnitudes * scale  +  row_count
              <=  (2^30 - 1 - row_count)    +  row_count   =  2^30 - 1

    which keeps one full bit of safety under Int32 and buys a scale 4x
    finer than the blanket limit. RESOLUTION IS NOT A LUXURY HERE: at 254
    borders on 800k x 100 (bench/interleaved, 2026-08-20) the blanket
    scale's dither noise flipped near-tied splits and cost 1.6% train mse
    against CatBoost (0.14375 vs 0.14145), while the row-count-aware scale
    reproduces CatBoost's mse to 7 decimals at the same speed. Callers
    that cannot state a row count get the old blanket limit, never a
    weaker scale than before.

    Returns a scale of 1.0 for an all-zero plane rather than dividing by
    zero: the accumulation is then exactly zero at any scale.
    """
    if sum_of_magnitudes < 0.0:
        raise Error(
            "sum_of_magnitudes is a sum of absolute values and cannot be"
            " negative; got "
            + String(sum_of_magnitudes)
        )
    if sum_of_magnitudes == 0.0:
        return 1.0
    var limit: Float64
    if row_count > 0:
        limit = Float64((1 << 30) - 1 - row_count)
        if limit < SCALE_LIMIT:
            limit = SCALE_LIMIT
    else:
        limit = SCALE_LIMIT

    # SNAPPED DOWN TO A POWER OF TWO (2026-08-21). A continuous scale is a
    # LEVER ARM for the last bits of `sum_of_magnitudes`: the dithered
    # quantizer's whole realization -- every cell's +-1 -- is a function of
    # the scale, so a 1e-6 wobble in the magnitude reduce re-rolled every
    # dither draw and could flip a knife-edge split. Measured the day this
    # landed: replacing the float-atomic magnitude reduce with an exact
    # fixed-order fold moved the magnitude by 1.3e-6 relative (the NEW
    # value was the correct one to seven digits against a float64 host
    # sum) and the 800k x 100 @ 128 model moved 2.7% train mse off its
    # CatBoost-matching realization. Snapping makes the scale a STEP
    # function of the magnitude -- identical bits for any magnitude within
    # a 2x band -- so the realization is pinned across runs, reduce
    # implementations, and platforms. Costs at most one bit of resolution;
    # the bound only gets safer (the snap is downward).
    # EXACT FORM (2026-08-21): the snap used to compare `snapped` against
    # the ROUNDED quotient `limit / mag`, whose last ulp could flip the
    # chosen power at an exact-ratio boundary depending on the platform's
    # division. The comparison is now `mag * snapped <= limit`, in which
    # every operation is exact (a power-of-two multiply reshuffles the
    # exponent, and `limit < 2^30` is exactly representable), so the
    # chosen power is a pure function of the magnitude's BITS -- which is
    # what lets `choose_scale_kernel` reproduce this host function
    # bit-for-bit on a device with no Float64. Identical result except
    # within one f64 ulp of an exact power-of-two ratio, where THIS form
    # is the correct one.
    var snapped = 1.0
    if sum_of_magnitudes <= limit:
        while sum_of_magnitudes * (snapped * 2.0) <= limit:
            snapped *= 2.0
    else:
        while sum_of_magnitudes * snapped > limit:
            snapped /= 2.0
    return snapped


# ---- THE SCALE OF A PLANE A BOOTSTRAP SUMS
#
# "Any leaf's rows are a subset of all rows" (module docstring) is false for a tree grown on a BOOTSTRAP: its rows
# are drawn with replacement and a row's units enter a sum as often as it was drawn. With one row holding most of the
# total, three or four draws of it pass Int32, and the wrapped sum may well look like a good one, so no later look at
# the word can tell. The functions below halve `choose_scale`'s answer until the DRAWN total fits. ONE RULE for the
# random forests and the ExtraTrees (extratrees/checks/fixed_point.mojo `choose_scale_drawn` calls
# `scale_for_drawn_total` with its own limit), on the host column and on every device: the inputs are the same words
# and every step is a correctly rounded product or quotient alone (no product feeds a sum, so nothing can be
# contracted) or an integer operation.

#: The largest drawn total: below 2^30, as the non-bootstrap fits keep theirs.
comptime DRAWN_LIMIT = (1 << 30) - 1


def _drawn_total_fits(mean_units: Int, max_units: Int, draws: Int, limit: Int) -> Bool:
    """Whether the units of a tree's `draws` rows sum to at most `limit` (`mean_units` at least the mean of that
    total, `max_units` the largest row's).

    THE BOUND. Either `draws * max` fits, which holds for any draw; or Bernstein's inequality for `draws`
    independent draws of values in [0, max] whose total has mean M (so a variance of at most M max):

        P(total >= M + t) <= exp(-L)   at   t = (2/3) L max + sqrt(2 L M max),   L = 48

    that is `t = 32 max + sqrt(96 M max)` and a chance below 1.5e-21 a tree and plane. (Bounding by `draws * max`
    alone would cost a plane with one dominant row log2(rows) bits.) It holds whatever the draw's probabilities, as
    long as M is the mean under them. Integers below 2^63 throughout: `draws` is an Int32 count, `max_units` at most
    2^30, and the last line runs only when `mean + 32 * max <= limit < 2^30` (its products are then below 2^61)."""
    if draws * max_units <= limit:
        return True
    var room = limit - mean_units - 32 * max_units
    if room < 0:
        return False
    return room * room >= 96 * mean_units * max_units


#: The largest finite Float64 (a NaN or an infinity compares above it or not at all).
comptime _FLOAT64_MAX = Float64(1.7976931348623157e308)


def scale_for_drawn_total(
    scale: Float64, mean_total: Float64, max_magnitude: Float64, draws: Int, limit: Int
) raises -> Float64:
    """`scale` (a power of two at which `max_magnitude` is at most 2^30 units) halved until a tree's drawn total fits
    `limit`. `mean_total`: the mean magnitude of the `draws` rows' total, at least its true value. Not halved when
    `draws * max` or the bound below fits already; when no row dominates it is kept or halved once
    (ensemble/label_scale.mojo says when), at most six bits go when one row holds everything and each row is drawn
    once on average.

    A non-finite magnitude is refused: `Int` of a NaN or an infinity is not the same word on every host processor,
    and such values have no fixed point (`choose_scale` returns 0 for an infinite sum)."""
    if not (mean_total <= _FLOAT64_MAX and max_magnitude <= _FLOAT64_MAX and scale > 0.0):
        raise Error("a fixed-point scale needs finite values; a target or weight is infinite or NaN")
    var fitted = scale
    while not _drawn_total_fits(Int(mean_total * fitted) + 2, Int(max_magnitude * fitted), draws, limit):
        fitted /= 2.0
    return fitted


def choose_scale_drawn(
    sum_of_magnitudes: Float64, row_count: Int, draws: Int, max_magnitude: Float64
) raises -> Float64:
    """`choose_scale(sum_of_magnitudes, row_count)` for a tree grown on `draws` rows drawn UNIFORMLY with replacement
    from the `row_count` rows; `max_magnitude` the largest |value|. `draws` 0 (no bootstrap): `choose_scale`'s word,
    `max_magnitude` unread."""
    var scale = choose_scale(sum_of_magnitudes, row_count)
    if draws <= 0 or sum_of_magnitudes == 0.0:
        return scale
    var drawn = sum_of_magnitudes * Float64(draws)
    return scale_for_drawn_total(scale, drawn / Float64(row_count), max_magnitude, draws, DRAWN_LIMIT)


#: 2^-95: what 2^31 products flushed to zero below 2^-126 can hide from their sum.
comptime _FLUSHED_PRODUCTS = Float64(2.524354896707238e-29)


#: 2^-29: twice the weight one quantum of the draw stands for, as a fraction of the largest weight (below).
comptime _QUANTUM_OF_LARGEST = Float64(1.862645149230957e-09)
#: 2^-155: twice 1/s when the largest weight is subnormal (its quantum is its significand times 2^7, s = 2^156).
comptime _QUANTUM_SUBNORMAL = Float64(2.189528850507527e-47)


def choose_scale_weight_drawn(
    weighted_sum: Float64, weight_total: Float64, weight_max: Float64, row_count: Int, draws: Int,
    max_magnitude: Float64,
) raises -> Float64:
    """The scale for a tree grown on `draws` rows drawn WITH REPLACEMENT IN PROPORTION TO THEIR WEIGHTS (a random
    forest's bootstrap with sample_weight: the weights steer the draw and a drawn row counts once). The sum over the
    rows says nothing about such a tree: a heavy row with a large |value| is drawn almost every time. `weighted_sum`
    is the sum of `ftz(w |v|)` in Float32 products, `weight_total` the weights' sum and `weight_max` the largest
    weight over the `row_count` rows, `max_magnitude` the largest |v|.

    THE DRAW'S MEAN. The draw takes row i with probability q_i / Q, q_i its weight's QUANTUM
    (ensemble/weighted_bootstrap_device.mojo `weight_quantum`): w_i times the power of two s that puts the largest
    weight in [2^30, 2^31), truncated, and 1 for a nonzero weight that truncates to 0. So q_i <= w_i s + 1 and
    Q >= W s - n, and with 1/s <= weight_max 2^-30 = u (2^-156 when the largest weight is subnormal) a draw's mean
    magnitude is at most

        (sum w |v| + n u max) / (W - n u)

    (a light row with a large |v| is drawn far more often than its weight says when its quantum is the floor 1).
    Taken high: the flushed products, a factor 1 + 2^-20 for the products' and the sums' rounding, u doubled; never
    above `max_magnitude`, which is also the mean when the denominator is not positive."""
    if max_magnitude == 0.0:
        return 1.0
    var unit = weight_max * _QUANTUM_OF_LARGEST
    if not (unit >= _QUANTUM_SUBNORMAL):
        unit = _QUANTUM_SUBNORMAL  # a subnormal largest weight: s is then 2^156
    var slack = Float64(row_count) * unit
    var low = weight_total - slack
    var mean = max_magnitude
    if low > 0.0:
        var lifted = (weighted_sum + _FLUSHED_PRODUCTS) * 1.00000095367431640625 + slack * max_magnitude
        mean = lifted / low
    if not (mean < max_magnitude):
        mean = max_magnitude
    var mean_total = mean * Float64(draws)
    # the starting scale: the mean total or one row, whichever is larger
    var start = choose_scale(mean_total if mean_total > max_magnitude else max_magnitude, draws)
    return scale_for_drawn_total(start, mean_total, max_magnitude, draws, DRAWN_LIMIT)


def quantize(value: Float64, scale: Float64) -> Int32:
    """One value into its fixed-point slot.

    Truncation toward zero, not rounding: it is what makes the quantization
    a deterministic function of the input with no tie-breaking rule to get
    wrong on a different vendor.
    """
    return Int32(value * scale)


def dequantize(total: Int64, scale: Float64) -> Float64:
    """A finished accumulation back to a float.

    Takes `Int64` because a caller may widen before summing planes; the
    device slots are `Int32` and the scale guarantees they stay so.
    """
    return Float64(total) / scale


def max_representable(scale: Float64) raises -> Float64:
    """The largest magnitude this scale can hold. For a caller that wants to
    assert its own bound rather than trust the derivation above."""
    if scale <= 0.0:
        raise Error("scale must be positive; got " + String(scale))
    return SCALE_LIMIT / scale
