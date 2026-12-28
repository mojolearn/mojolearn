# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the rows' fixed linear-predictor part (offset + log exposure) and of the result reads conf_int and
predict (GPU-gap round, lane cov-nf-b, 2026-12-01), over float64 words (core/d64_words.mojo). The host column
(mixedmodels/reads.mojo) and the device column (mixedmodels/reads_device.mojo) both call them; each is the
statement-for-statement transcription of the float64 code it replaced (mixedmodels/common.mojo `mm_offset`,
`mm_means`; bindings/mixedmodels_results_door.mojo `mm_conf_int`), so the host words do not change.

THE REFUSAL OF A NON-POSITIVE EXPOSURE. A row whose exposure is not > 0 gets the NaN word (as before) and a flag word
1; the flags of MMW_ROW_CHUNK rows are summed per leaf (ascending) and the leaves by the fixed tree, so the caller
reads ONE count and refuses when it is not zero (the host finite scan it replaces refused on the same rows).
"""
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_NAN, dadd, dsub, dmul, dlog, dgt
from mixedmodels.gee_words import WP, mmw_dot, mmw_mean

#: rows per leaf of a row count (mixedmodels/common.mojo MM_ROW_CHUNK)
comptime MMW_ROWS_PER_LEAF = 4096
comptime _EXP_MASK = UInt64(0x7FF0000000000000)


@always_inline
def mm_offset_row_w(i: Int, offset: WP, has_offset: Bool, exposure: WP, has_exposure: Bool, dst: WP, flags: WP):
    """Row i's offset + log(exposure) (each term only when given; a non-positive exposure gives the NaN word) into
    dst[i], and flags[i] = 1 when the word is not finite (the refusal's row), else 0."""
    var v = D64_ZERO
    if has_offset:
        v = offset[unsafe_offset=i]
    if has_exposure:
        var e = exposure[unsafe_offset=i]
        v = dadd(v, dlog(e) if dgt(e, D64_ZERO) else D64_NAN)
    dst[unsafe_offset=i] = v
    flags[unsafe_offset=i] = D64_ONE if (v & _EXP_MASK) == _EXP_MASK else D64_ZERO


@always_inline
def mm_count_leaf_w(leaf: Int, n: Int, flags: WP, parts: WP):
    """Leaf `leaf`'s word: the sum of its rows' flag words, ascending."""
    var s = D64_ZERO
    for k in range(leaf * MMW_ROWS_PER_LEAF, min((leaf + 1) * MMW_ROWS_PER_LEAF, n)):  # the leaf's rows, ascending
        s = dadd(s, flags[unsafe_offset=k])
    parts[unsafe_offset=leaf] = s


@always_inline
def mm_count_leaves(n: Int) -> Int:
    return max(1, (n + MMW_ROWS_PER_LEAF - 1) // MMW_ROWS_PER_LEAF)


@always_inline
def mm_predict_row_w(i: Int, family: Int, x: WP, off: WP, p: Int, beta: WP, mu: WP):
    """Row i's mean g^-1(x_i . beta + off_i) (mm_means)."""
    mu[unsafe_offset=i] = mmw_mean(family, dadd(mmw_dot(x, i * p, beta, 0, p), off[unsafe_offset=i]))


@always_inline
def mm_conf_int_w(k: Int, z: D64, params: WP, bse: WP, dst: WP):
    """Coefficient k's interval params -/+ z bse into dst[2 k], dst[2 k + 1]."""
    var half = dmul(z, bse[unsafe_offset=k])
    dst[unsafe_offset=2 * k] = dsub(params[unsafe_offset=k], half)
    dst[unsafe_offset=2 * k + 1] = dadd(params[unsafe_offset=k], half)
