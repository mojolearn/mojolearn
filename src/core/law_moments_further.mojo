# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MOMENTS OF core/contin_d64.mojo's 36 LAWS AS A TABLE, `FurtherMoments` (lane w1434, 2027-01-01; core/law_moments.mojo): every
read is core/contin_moments.mojo's, inlined. No other group's law. No state."""
from core.contin_moments import cont_entropy, cont_raw_moment, cont_stat
from core.d64_words import D64, D64_INF, D64_ZERO
from core.law_moments import LawMoments


struct FurtherMoments(LawMoments):
    """Rows 0 .. CONT_COUNT - 1. Where a moment of them does not exist their own closed forms say so, and none has a corner here
    (core/stats_dist_eval.mojo `_expect_side` names triang's itself), so the first three reads are asked by no caller."""

    @staticmethod
    @always_inline
    def reach[ROW: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        return D64_INF

    @staticmethod
    @always_inline
    def power[ROW: Int](k: Int, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime assert ROW < 0, "core/law_moments_further.mojo: these rows' closed moments are core/contin_moments.mojo's"
        return D64_ZERO

    @staticmethod
    @always_inline
    def corner[ROW: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
        return D64_ZERO

    @staticmethod
    @always_inline
    def stat[ROW: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_stat[ROW, WHICH](s1, s2, s3)

    @staticmethod
    @always_inline
    def raw[ROW: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
        return cont_raw_moment[ROW](order, s1, s2, s3, loc, scale)

    @staticmethod
    @always_inline
    def entropy[ROW: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_entropy[ROW](s1, s2, s3)
