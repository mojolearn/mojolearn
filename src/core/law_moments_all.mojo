# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""EVERY FURTHER CONTINUOUS LAW'S MOMENTS BY ITS ROW, `AllMoments` (lane w1434, 2027-01-01; the twin of core/law_all.mojo): each read is
the read of the group that holds the row, chosen at compile time. THIS FILE COMPILES EVERY GROUP's moments: it is for the units that
hold every law (the fits, x_prep/stats_fit_entry.mojo; the distribution objects, core/dist_law_cells.mojo). Each is an inlined
call and folds away. No state."""
from core.d64_words import D64
from core.law_codes import LAW_FURTHER_COUNT, LAW_INTEGRAL_FIRST
from core.law_moments import LawMoments
from core.law_moments_further import FurtherMoments
from core.law_moments_last import LastMoments
from core.law_moments_maps import MapMoments


struct AllMoments(LawMoments):
    """Rows 0 .. LAW_COUNT - 1."""

    @staticmethod
    @always_inline
    def reach[ROW: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if ROW < LAW_FURTHER_COUNT:
            return FurtherMoments.reach[ROW, UPPER](s1, s2, s3)
        elif ROW < LAW_INTEGRAL_FIRST:
            return MapMoments.reach[ROW, UPPER](s1, s2, s3)
        else:
            return LastMoments.reach[ROW, UPPER](s1, s2, s3)

    @staticmethod
    @always_inline
    def power[ROW: Int](k: Int, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if ROW < LAW_FURTHER_COUNT:
            return FurtherMoments.power[ROW](k, s1, s2, s3, s4)
        elif ROW < LAW_INTEGRAL_FIRST:
            return MapMoments.power[ROW](k, s1, s2, s3, s4)
        else:
            return LastMoments.power[ROW](k, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def corner[ROW: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
        comptime if ROW >= LAW_FURTHER_COUNT and ROW < LAW_INTEGRAL_FIRST:
            return MapMoments.corner[ROW, UPPER](k, s1, s2)
        else:
            return FurtherMoments.corner[ROW, UPPER](k, s1, s2)

    @staticmethod
    @always_inline
    def stat[ROW: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if ROW < LAW_FURTHER_COUNT:
            return FurtherMoments.stat[ROW, WHICH](s1, s2, s3, s4)
        elif ROW < LAW_INTEGRAL_FIRST:
            return MapMoments.stat[ROW, WHICH](s1, s2, s3, s4)
        else:
            return LastMoments.stat[ROW, WHICH](s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def raw[ROW: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
        comptime if ROW < LAW_FURTHER_COUNT:
            return FurtherMoments.raw[ROW](order, s1, s2, s3, loc, scale, s4)
        elif ROW < LAW_INTEGRAL_FIRST:
            return MapMoments.raw[ROW](order, s1, s2, s3, loc, scale, s4)
        else:
            return LastMoments.raw[ROW](order, s1, s2, s3, loc, scale, s4)

    @staticmethod
    @always_inline
    def entropy[ROW: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if ROW < LAW_FURTHER_COUNT:
            return FurtherMoments.entropy[ROW](s1, s2, s3, s4)
        elif ROW < LAW_INTEGRAL_FIRST:
            return MapMoments.entropy[ROW](s1, s2, s3, s4)
        else:
            return LastMoments.entropy[ROW](s1, s2, s3, s4)
