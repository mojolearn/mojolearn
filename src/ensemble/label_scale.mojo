# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A random forest regressor's fixed-point label scale (`BinScales.label_scale`), one rule for the single-output and
the multi-output fit (per output), the host column and every device. `RegressionBin.label_sum` and
`WeightedRegressionBin.label_sum` are Int32 (ensemble/decisiontree/batched_levelalgo/bins.mojo); every sum a fit forms
in them (a histogram cell, its scan over the bins, a sibling by subtraction, a leaf) is over rows of ONE tree, so it
is bounded by what one tree's rows sum to:

- no bootstrap: each row once, `choose_scale` of the sum over all rows;
- no bootstrap, row weights (the weighted objective sums `y * w`): `choose_scale` of `sum |y| * max w`;
- a bootstrap drawn uniformly: `choose_scale_drawn`;
- a bootstrap drawn by the row weights (a drawn row then counts once): `choose_scale_weight_drawn`.

WHEN A BOOTSTRAP FIT KEEPS `choose_scale`'s WORD. With S = sum |y|, s = choose_scale(S, n), Y = max |y| and d draws
(d = n by default), the units are U = S s d / n + 2 and B = floor(Y s). s is kept when d B <= 2^30 - 1 (every row
alike, or few rows drawn), or when U + 32 B + sqrt(96 U B) <= 2^30 - 1; otherwise it is halved until that holds. As
s puts S s in (L/2, L], L = 2^30 - 1 - n, a fit whose largest |y| is a small share of S (B ~ U / r with r large) keeps s
when S s sits low enough in that band to leave 32 B + sqrt(96 U B) below it, and loses one bit otherwise; a share
above about 1/32 always costs bits. No bootstrap: unchanged.

The device's is ensemble/mojolearn_rf_run.mojo `rf_device_label_scale`. Once per fit and output."""
from checks.fixed_point import choose_scale, choose_scale_drawn, choose_scale_weight_drawn
from xtrees.common.label_bounds_host import MagnitudeBounds, host_label_bounds, host_weight_drawn_bounds

#: The scale becomes a Float32 (`BinScales`) that every device multiplies by: it must be a normal Float32, or a
#: device that flushes subnormals and the host column would quantize different words (and 2^128 is infinite).
comptime _SCALE_MIN = Float64(1.1754943508222875e-38)
comptime _SCALE_MAX = Float64(1.7014118346046923e38)


@fieldwise_init
struct TreeRows(Copyable, Movable):
    """How a tree's rows come from the fit's rows."""

    var draws: Int
    """The rows a tree's bootstrap draws; 0 without one."""
    var by_weight: Bool
    """The bootstrap draws rows in proportion to their weights."""
    var weight_total: Float64
    """The weights' sum (read when `by_weight`)."""
    var weighted_objective: Bool
    """No bootstrap, and the row weights enter the bins."""
    var weight_max: Float64
    """The largest weight (read when `weighted_objective` or `by_weight`; with `by_weight` the fit's own scan of the
    weights, the word the draw's quanta are scaled from)."""


def rf_label_scale(bounds: MagnitudeBounds, rows: Int, how: TreeRows) raises -> Float64:
    """The scale from a target's magnitudes over the fit's `rows` rows: `bounds.total` the sum of |y| (of |w y| when
    the bootstrap draws by weight), `bounds.largest` the largest |y| (read with a bootstrap only). Refuses a scale
    that is not a normal Float32 (magnitudes summing below 2^-97, about 6e-30, or above about 2^156)."""
    var scale: Float64
    if how.weighted_objective:
        scale = choose_scale(bounds.total * max(how.weight_max, Float64(0)), rows)
    elif how.by_weight:
        scale = choose_scale_weight_drawn(
            bounds.total, how.weight_total, how.weight_max, rows, how.draws, bounds.largest
        )
    else:
        scale = choose_scale_drawn(bounds.total, rows, how.draws, bounds.largest)
    if not (scale >= _SCALE_MIN and scale <= _SCALE_MAX):
        raise Error("the targets exceed the Float32 fixed-point scale range")
    return scale


def rf_host_label_scale(y: Int, weights: Int, rows: Int, how: TreeRows) raises -> Float64:
    """`rf_label_scale` for the `rows` Float32 targets at `y` and weights at `weights` (read when `how.by_weight`)."""
    if how.by_weight:
        return rf_label_scale(host_weight_drawn_bounds(y, weights, rows), rows, how)
    return rf_label_scale(host_label_bounds(y, rows, how.draws > 0), rows, how)
