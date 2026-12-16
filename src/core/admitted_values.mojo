# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A function entry's check of an outside caller's values (lane typed-core-L8,
wave 4d; the values' counterpart of `admitted_codes_in_range`).

A Python door admits its float inputs before the entry runs (the finiteness
scan of `mx_scores` / `_relevance`, the weights rule of `_sample_weight_f32`)
and sets the entry's `*_FLAG_VALUES_ADMITTED` request flag: the entry scans
nothing again. An outside caller leaves the flag clear, passes host buffers,
and the entry runs these once, before the program is built. Each is one pass
split into contiguous tasks over the host's cores (core/host_finite_scan.mojo
and core/family_cast_impl.mojo, grain floor applied: a small vector touches
no pool). No value is written.

    admitted_values_finite(address, count)   every float32 word finite
    admitted_weights_word(address, n)        0 valid, ADMITTED_WEIGHTS_BAD
                                             (a non-finite or negative
                                             entry), ADMITTED_WEIGHTS_ZERO
                                             (no positive total)
"""
from core.host_finite_scan import host_all_finite_f32
from core.family_cast_impl import family_min_f32, family_max_f32

comptime _AV_F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime ADMITTED_WEIGHTS_BAD = 1
comptime ADMITTED_WEIGHTS_ZERO = 2


def admitted_values_finite(address: Int, count: Int) -> Bool:
    """True when none of the `count` float32 words at `address` is a NaN or
    an infinity (`count <= 0`: True)."""
    # parallel: the finiteness scan's contiguous tasks across host cores (host_all_finite_f32)
    if count <= 0:
        return True
    return host_all_finite_f32(_AV_F32P(unsafe_from_address=address), count)


def admitted_weights_word(address: Int, n: Int) -> Int:
    """`_metrics_impl._sample_weight_f32`'s values rule on `n` float32
    weights: 0 when finite, nonnegative and of positive total, else
    ADMITTED_WEIGHTS_BAD or ADMITTED_WEIGHTS_ZERO (the door's two refusals,
    in its order)."""
    # parallel: finiteness, minimum and maximum scans, each in row tasks across host cores
    var words = _AV_F32P(unsafe_from_address=address)
    if not host_all_finite_f32(words, n) or (n > 0 and family_min_f32(words, n) < 0):
        return ADMITTED_WEIGHTS_BAD
    if n == 0 or not family_max_f32(words, n) > 0:
        return ADMITTED_WEIGHTS_ZERO
    return 0


def admitted_weights_refuse(word: Int, entry: String) raises:
    """Raise the door's weights refusal for a nonzero `admitted_weights_word`."""
    if word == ADMITTED_WEIGHTS_BAD:
        raise Error("ValueError: " + entry + ": sample_weight must have finite nonnegative entries")
    if word == ADMITTED_WEIGHTS_ZERO:
        raise Error("ValueError: " + entry + ": sample_weight must have positive total weight")
