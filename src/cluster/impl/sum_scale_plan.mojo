# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The k-means fixed-point scale, ONE DEFINITION for the device and the host
column (lane cgfin-c-cluster, 2026-10-02).

`choose_scale` needs an upper bound on `sum over rows of abs(x[r, f])` for
the worst feature `f`. The bound is now formed by a FIXED-ORDER float32 fold
that the GPU runs and the host column restates add for add:

  1. chunk sums: rows split into chunks of `SUM_SCALE_CHUNK`; one thread per
     (chunk b, feature f) folds `ftz(abs(x[r, f]))` serially over its rows;
  2. per feature, one block of `SUM_SCALE_TPB` threads: thread t folds the
     chunk sums b = t, t + TPB, ... serially, then the halving tree
     `red[t] += red[t + step]`, step = TPB/2 .. 1 (`halving_block_sum`).

Every term is a non-negative float32 that is zero or normal (the input is
flushed), so every partial is zero or normal and every addition is the
correctly rounded IEEE one on every vendor: the column sums are the same
words on NVIDIA, AMD, Apple and the host. A non-finite input (bit test, not a
float compare, so no fast-math folding can hide it) or a float32 overflow
turns the column's sum into +inf, and `sum_scale_from_columns` refuses it by
name.

The float32 fold under-reads the exact sum by at most a factor `(1 - u)^h`
(`u = 2^-24`, `h` the fold height), so the bound handed to `choose_scale` is
`W * (1 + 4 h u) + 4 n 2^-126` (the second term covers the flushed
subnormals), formed with explicit fmas so no contraction choice can move it.
Old bits (the float64 host chain, the NVIDIA-only certificate, DEVIATION
3081) are gone: the scale can move one binade near a power-of-two boundary.
"""

from std.math import fma
from std.memory import bitcast

from checks.fixed_point import choose_scale
from checks.numerics import ftz, identical_mul, identical_mul64

comptime SUM_SCALE_CHUNK = 2048
"""Rows one thread folds serially in stage 1."""
comptime SUM_SCALE_TPB = 256
"""Threads of the stage-2 block (one block per feature)."""
comptime SUM_SCALE_INF_BITS = UInt32(0x7F800000)


@always_inline
def sum_scale_n_chunks(n_samples: Int) -> Int:
    return (n_samples + SUM_SCALE_CHUNK - 1) // SUM_SCALE_CHUNK


@always_inline
def sum_scale_is_finite(v: Float32) -> Bool:
    """Finite by the exponent bits (no float compare)."""
    return (bitcast[DType.uint32](v) & SUM_SCALE_INF_BITS) != SUM_SCALE_INF_BITS


@always_inline
def sum_scale_term(v: Float32) -> Float32:
    """One stage-1 term: `abs`, subnormals flushed. A non-finite word stays
    non-finite (the caller tests its bits)."""
    return ftz(abs(v))


@always_inline
def weighted_sum_scale_term(v: Float32, w: Float32) -> Float32:
    """One stage-1 term of THE WEIGHTED BOUND (DEVIATION 5112's cap, lane
    vdf-scope-cluster2a, 2026-11-24): `ftz(|x| * |w|)` with the pinned
    float32 product (`identical_mul`, never fused into the fold's add). The
    Lloyd accumulator quantizes `x * w * sum_scale` per cell, so a weighted
    fit's scale is also bounded by the worst column of `sum_r |x_rf| |w_r|`;
    that column sum is now this fold (the same chunks, the same stage 2, the
    same widening in `sum_scale_from_columns`; the product's one rounding,
    a factor of at most `1 - u`, sits inside the `+ 8` of the fold height).
    It replaces the serial float64 host chain over host X
    (`weighted_sum_scale_cap`, deleted), so a weighted fit's bound runs on
    the device over the uploaded (or fold-gathered) words: bits change on
    every column together. A product past float32 range makes the column
    +inf and is refused by name, as an unweighted column past range is."""
    return ftz(identical_mul(abs(v), abs(w)))


@always_inline
def sum_scale_inf() -> Float32:
    return bitcast[DType.float32](SUM_SCALE_INF_BITS)


def sum_scale_from_columns(cols: List[Float32], n_samples: Int) raises -> Float64:
    """The scale from the per-feature column sums of the fold above: the
    largest (a max, order-free), widened by the fold's error bound, then
    `choose_scale(bound, n_samples)`. A non-finite column is refused."""
    var worst = Float32(0.0)
    for f in range(len(cols)):
        var v = cols[f]
        if not sum_scale_is_finite(v):
            raise Error(
                "kmeans: feature " + String(f) + " has a non-finite value or a"
                " column magnitude past float32 range; refused by name"
            )
        if v > worst:
            worst = v
    if worst == Float32(0.0):
        return choose_scale(0.0, n_samples)
    var n_chunks = sum_scale_n_chunks(n_samples)
    var height = SUM_SCALE_CHUNK + (n_chunks + SUM_SCALE_TPB - 1) // SUM_SCALE_TPB + 8
    # 1 + 4 h 2^-24, and W * that + 4 n 2^-126, each one explicit fma.
    var grow = fma(Float64(4 * height), 5.9604644775390625e-08, 1.0)
    var flush = Float64(4 * n_samples) * 1.1754943508222875e-38
    var bound = fma(Float64(worst), grow, flush)
    return choose_scale(bound, n_samples)


# ---- THE RELATIVE TOLERANCE (lane w849): scikit-learn's KMeans and MiniBatchKMeans compare the summed squared change of
# the centres with tol times the mean of the features' variances (`_kmeans.py _tolerance`), so a rescaled X stops where
# X stops. The variances are two fixed-order float32 folds over the same row chunks as the scale's: each feature's sum,
# then its summed squares about the mean those sums give (`spread_sum_step`, `spread_square_step`: every partial
# flushed, no fused product), each chunk's partials folded in chunk order. A mean off by a rounding adds its square to
# the variance and nothing else.

#: The smallest normal Float32: a shift is a Float32 sum of squares, zero or at least this, so a test `shift < this`
#: is `shift == 0`
comptime SPREAD_ZERO_SHIFT = Float64(1.1754943508222875e-38)


@always_inline
def spread_sum_step(acc: Float32, v: Float32) -> Float32:
    """One term (a value, or a chunk's partial) added to a feature's running sum."""
    return ftz(acc + ftz(v))


@always_inline
def spread_square_step(acc: Float32, v: Float32, mean: Float32) -> Float32:
    """One value's squared distance to the feature's mean added to the running sum."""
    var t = ftz(ftz(v) - mean)
    return ftz(acc + ftz(identical_mul(t, t)))


@always_inline
def spread_asked(tol: Float64) -> Bool:
    """Whether a relative tolerance needs the variances: 0 is itself on any scale, and a negative or NaN one goes to
    the fit's own refusal."""
    return tol > 0.0


def spread_scaled(squares: List[Float32], n_samples: Int, tol: Float64) -> Float64:
    """`tol` times the mean over the features of their variance `squares[f] / n_samples`; 0 where a variance is past
    float32 range (only centres that did not move are then below it)."""
    var total = Float64(0.0)
    for f in range(len(squares)):  # small-loop(the features' sums, once per fit)
        if not sum_scale_is_finite(squares[f]):
            return 0.0
        total = total + Float64(squares[f])
    if total == 0.0:
        return 0.0
    return identical_mul64(tol, total / Float64(n_samples * len(squares)))


def spread_tolerance(squares: List[Float32], n_samples: Int, tol: Float64) -> Float64:
    """The threshold KMeans' centre shift must be below (`spread_scaled`), at least SPREAD_ZERO_SHIFT, so a fit whose
    centres did not move stops, with tol 0 and with constant columns too (scikit-learn's test is `shift <= tol`).
    `squares` is not read where `spread_asked` is False."""
    if spread_asked(tol):
        return max(spread_scaled(squares, n_samples, tol), SPREAD_ZERO_SHIFT)
    if tol == 0.0:
        return SPREAD_ZERO_SHIFT
    return tol
