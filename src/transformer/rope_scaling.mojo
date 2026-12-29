# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROTARY SCALINGS `dynamic`, `yarn` AND `longrope` (lane w1088, 2026-12-28): the inverse frequencies one table holds and
what its cosines and sines are multiplied by. The formulas are the papers' (transformer/PROVENANCE.md); the names, the
defaults and the lengths at which a scaling changes are Hugging Face's `rope_scaling`.

With d the rotated width, i = 0 .. d/2 - 1, w_i = theta^(-2i/d), f the factor, n the trained length
(original_max_position_embeddings) and L the length of the sequence up to a call's last token:

  dynamic    w_i of the base theta (f L/n - (f - 1))^(d/(d - 2)), with L no less than n: NTK-aware scaling that grows with L.
             Cosines and sines are not scaled.
  yarn       w_i (1 - r_i) + w_i/f r_i, r_i = clamp((i - low)/(high - low), 0, 1): the fast columns keep their frequency, the
             slow ones are interpolated. low and high are the columns that turn beta_fast and beta_slow times over n
             positions, d ln(n/(2 pi beta))/(2 ln theta), rounded down and up (not with `truncate` False) and kept in
             [0, d - 1]. Cosines and sines are multiplied by 0.1 ln f + 1.
  longrope   w_i / s_i, s the model's short factors for L up to n and its long ones past it. Cosines and sines are multiplied
             by sqrt(1 + ln f / ln n).

ONE BODY FOR EVERY COLUMN: the host oracle and the device file build their tables from this function, on the host, once a
table. The columns' own numbers are float32 through the seam functions; the four that every column shares (the grown base, the
ramp's ends and the attention factors) are float64 through the portable log and power.

A TABLE FOLLOWS THE LENGTH for dynamic past the trained length and for longrope: `rope_length_key` says which table a call
that ends at position L takes, and the owner of a table rebuilds it when the word changes (LlamaRopeTable.fit; on the host
autograd/block_step_host.mojo). It is a function of L alone, so an answer does not depend on the calls made before (Hugging Face keeps a longer sequence's
dynamic table for a shorter one until a sequence is back within n). Keys already in a cache keep the rotation they were cached
with, as Hugging Face's do.

SERIAL BY NATURE: at most half a head's width of numbers, once a table. State: none. Unsafe memory operations: none."""
from std.math import ceil, floor
from checks.numerics import (
    ftz, identical_div, identical_log64, identical_mul, identical_mul64, identical_pow64, identical_sqrt, portable_powf,
)
from transformer.block_options import (
    BlockOptions, ROPE_SCALING_DYNAMIC, ROPE_SCALING_LONGROPE, ROPE_SCALING_YARN, ROPE_SCALING_YARN_EXACT,
)

comptime _TWO_PI = Float64(6.283185307179586)


def rope_follows_length(opts: BlockOptions) -> Bool:
    """Whether the rotary table of this record depends on how long the sequence is."""
    return opts.rope_scaling == ROPE_SCALING_DYNAMIC or opts.rope_scaling == ROPE_SCALING_LONGROPE


def rope_length_key(opts: BlockOptions, end: Int) -> Int:
    """Which table a call whose tokens end at position `end` (exclusive) takes: the length dynamic scales for, longrope's
    0 (short factors) or 1 (long ones), 0 for a table no length changes."""
    if opts.rope_scaling == ROPE_SCALING_DYNAMIC:
        return max(end, opts.rope_original_max_positions)
    if opts.rope_scaling == ROPE_SCALING_LONGROPE:
        return 1 if end > opts.rope_original_max_positions else 0
    return 0


def rope_yarn_attention(factor: Float64, mscale: Float64 = 1.0) -> Float64:
    """yarn's scale of the cosines and sines, 0.1 mscale ln(factor) + 1 (1 for no stretch)."""
    if factor <= 1.0:
        return 1.0
    return identical_mul64(0.1 * mscale, identical_log64(factor)) + 1.0


def rope_long_attention(factor: Float64, original: Int) -> Float64:
    """longrope's scale of the cosines and sines, sqrt(1 + ln(factor) / ln(original)) (1 for no stretch)."""
    if factor <= 1.0 or original <= 1:
        return 1.0
    return Float64(identical_sqrt(Float32(1.0 + identical_log64(factor) / identical_log64(Float64(original)))))


def _yarn_column(turns: Float64, opts: BlockOptions, rope_dim: Int) -> Float64:
    """The column (a fraction of one too) that turns `turns` times over the trained length."""
    var n = Float64(opts.rope_original_max_positions)
    return (Float64(rope_dim) * identical_log64(n / (turns * _TWO_PI))
            / (2.0 * identical_log64(Float64(opts.rope_theta))))


def rope_scaled_inv_freq(opts: BlockOptions, rope_dim: Int, key: Int) raises -> List[Float32]:
    """The rope_dim / 2 inverse frequencies of a dynamic, yarn or longrope record at `rope_length_key`'s `key`."""
    var half = rope_dim // 2
    var base = opts.rope_theta
    var factor = ftz(opts.rope_factor)
    if opts.rope_scaling == ROPE_SCALING_DYNAMIC:
        var f = Float64(opts.rope_factor)
        var grown = f * Float64(key) / Float64(opts.rope_original_max_positions) - (f - 1.0)
        base = Float32(Float64(base) * identical_pow64(grown, Float64(rope_dim) / Float64(rope_dim - 2)))
    var yarn = opts.rope_scaling == ROPE_SCALING_YARN or opts.rope_scaling == ROPE_SCALING_YARN_EXACT
    var low = Float32(0.0)
    var span = Float32(1.0)
    if yarn:
        var first = _yarn_column(Float64(opts.rope_high_freq_factor), opts, rope_dim)
        var last = _yarn_column(Float64(opts.rope_low_freq_factor), opts, rope_dim)
        if opts.rope_scaling == ROPE_SCALING_YARN:
            first = floor(first)
            last = ceil(last)
        first = max(first, 0.0)
        last = min(last, Float64(rope_dim - 1))
        if first == last:
            last += 0.001  # (the reference's: a ramp of no width)
        low = Float32(first)
        span = Float32(last - first)
    var out = List[Float32](capacity=half)
    for i in range(half):  # small-loop(rope_dim / 2 rotary columns): the table's constants, once a table
        var power = portable_powf(base, ftz(identical_div(Float32(2 * i), Float32(rope_dim))))
        if yarn:
            var r = ftz(identical_div(ftz(Float32(i) - low), span))
            r = min(max(r, Float32(0.0)), Float32(1.0))
            var kept = ftz(identical_mul(ftz(identical_div(Float32(1.0), power)), ftz(Float32(1.0) - r)))
            var slowed = ftz(identical_mul(ftz(identical_div(Float32(1.0), ftz(identical_mul(factor, power)))), r))
            out.append(ftz(slowed + kept))
        elif opts.rope_scaling == ROPE_SCALING_LONGROPE:
            var s = ftz(opts.rope_factors[i + (half if key != 0 else 0)])
            out.append(ftz(identical_div(Float32(1.0), ftz(identical_mul(s, power)))))
        else:
            out.append(ftz(identical_div(Float32(1.0), power)))
    return out^
