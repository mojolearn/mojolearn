# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""EVERY LAW, BY ITS CODE (lane w969, 2026-12-27): `AllLaws`, the table (core/law_table.mojo) whose each read is the read of the group
that holds the law (core/law_codes.mojo THE GROUPS), chosen at compile time. It is what core/contin_laws.mojo and
core/special_tails_eval.mojo answer by, what the library that is one file launches the laws' rows with, and what the host's stages
of the rows take, which two units hold for every law. A unit that takes this table compiles every group's file: a unit of one group's
rows names that group's own table instead.

Each method is an inlined call and folds away. No law's body, no state."""
from core.d64_words import D64
from core.law_codes import ST_DISC_MORE, ST_DIST_COUNT, ST_MAPS, ST_MAPS_MORE, ST_MORE
from core.law_further import FurtherLaws
from core.law_last import LastLaws
from core.law_maps import MapsOf
from core.law_maps_first import FirstMaps
from core.law_maps_more import MoreMaps
from core.law_six import SixLaws
from core.law_table import LawTable


struct AllLaws(LawTable):
    """Codes 0 .. ST_DIST_COUNT - 1."""
    comptime FIRST = 0
    comptime END = ST_DIST_COUNT

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
        comptime if DIST < ST_MORE:
            return SixLaws.ok[DIST](s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.ok[DIST](s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].ok[DIST](s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].ok[DIST](s1, s2, s3, s4)
        else:
            return LastLaws.ok[DIST](s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.lower[DIST](s1, s2, s3)
        elif DIST < ST_MAPS:
            return FurtherLaws.lower[DIST](s1, s2, s3)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].lower[DIST](s1, s2, s3)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].lower[DIST](s1, s2, s3)
        else:
            return LastLaws.lower[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.upper[DIST](s1, s2, s3)
        elif DIST < ST_MAPS:
            return FurtherLaws.upper[DIST](s1, s2, s3)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].upper[DIST](s1, s2, s3)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].upper[DIST](s1, s2, s3)
        else:
            return LastLaws.upper[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.cdf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.cdf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].cdf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].cdf[DIST](z, s1, s2, s3, s4)
        else:
            return LastLaws.cdf[DIST](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.sf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.sf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].sf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].sf[DIST](z, s1, s2, s3, s4)
        else:
            return LastLaws.sf[DIST](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.ppf[DIST](q, s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.ppf[DIST](q, s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].ppf[DIST](q, s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].ppf[DIST](q, s1, s2, s3, s4)
        else:
            return LastLaws.ppf[DIST](q, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.isf[DIST](q, s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.isf[DIST](q, s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].isf[DIST](q, s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].isf[DIST](q, s1, s2, s3, s4)
        else:
            return LastLaws.isf[DIST](q, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.logpdf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.logpdf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].logpdf[DIST](z, s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].logpdf[DIST](z, s1, s2, s3, s4)
        else:
            return LastLaws.logpdf[DIST](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.log_tail[DIST, LOWER](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS:
            return FurtherLaws.log_tail[DIST, LOWER](z, s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].log_tail[DIST, LOWER](z, s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].log_tail[DIST, LOWER](z, s1, s2, s3, s4)
        else:
            return LastLaws.log_tail[DIST, LOWER](z, s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
        return SixLaws.tail_ask[DIST](z, s1, s2, upper, ask)

    @staticmethod
    @always_inline
    def tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.tail_side[DIST](x, s1, s2, s3, s4, upper)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].tail_side[DIST](x, s1, s2, s3, s4, upper)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].tail_side[DIST](x, s1, s2, s3, s4, upper)
        else:
            return LastLaws.tail_side[DIST](x, s1, s2, s3, s4, upper)

    @staticmethod
    @always_inline
    def log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.log_tail_side[DIST](x, s1, s2, s3, s4, upper)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].log_tail_side[DIST](x, s1, s2, s3, s4, upper)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].log_tail_side[DIST](x, s1, s2, s3, s4, upper)
        else:
            return LastLaws.log_tail_side[DIST](x, s1, s2, s3, s4, upper)

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.log_shape[DIST](s1, s2, s3, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].log_shape[DIST](s1, s2, s3, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].log_shape[DIST](s1, s2, s3, s4)
        else:
            return LastLaws.log_shape[DIST](s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.logpdf_at[DIST](x, s1, s2, s3, shape, s4)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].logpdf_at[DIST](x, s1, s2, s3, shape, s4)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].logpdf_at[DIST](x, s1, s2, s3, shape, s4)
        else:
            return LastLaws.logpdf_at[DIST](x, s1, s2, s3, shape, s4)

    @staticmethod
    @always_inline
    def log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.log_of_tail[DIST](v, other, x, s1, s2, s3, side)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].log_of_tail[DIST](v, other, x, s1, s2, s3, side)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].log_of_tail[DIST](v, other, x, s1, s2, s3, side)
        else:
            return LastLaws.log_of_tail[DIST](v, other, x, s1, s2, s3, side)

    @staticmethod
    @always_inline
    def tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
        return LastLaws.tail_or_log[DIST](x, s1, s2, s3, s4, upper, log)

    @staticmethod
    @always_inline
    def tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
        comptime if DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].tail_far[DIST](x, s1, s2, s3, upper, far)
        else:
            return LastLaws.tail_far[DIST](x, s1, s2, s3, upper, far)

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.beta_ask[DIST](x, s1, s2, s3, norm, side, asked, log, ask, done)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].beta_ask[DIST](x, s1, s2, s3, norm, side, asked, log, ask, done)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].beta_ask[DIST](x, s1, s2, s3, norm, side, asked, log, ask, done)
        else:
            return LastLaws.beta_ask[DIST](x, s1, s2, s3, norm, side, asked, log, ask, done)

    @staticmethod
    @always_inline
    def beta_other[DIST: Int](x: D64, asked: Bool) -> Bool:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.beta_other[DIST](x, asked)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].beta_other[DIST](x, asked)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].beta_other[DIST](x, asked)
        else:
            return LastLaws.beta_other[DIST](x, asked)

    @staticmethod
    @always_inline
    def beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.beta_is_far[DIST](v, other)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].beta_is_far[DIST](v, other)
        elif DIST < ST_DISC_MORE:
            return MapsOf[MoreMaps].beta_is_far[DIST](v, other)
        else:
            return LastLaws.beta_is_far[DIST](v, other)

    @staticmethod
    @always_inline
    def word[DIST: Int](s1: D64, s2: D64) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.word[DIST](s1, s2)
        else:
            return MapsOf[MoreMaps].word[DIST](s1, s2)

    @staticmethod
    @always_inline
    def shape_of_word[DIST: Int](word: D64) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.shape_of_word[DIST](word)
        else:
            return MapsOf[MoreMaps].shape_of_word[DIST](word)

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.site_ask[DIST](x, s1, s2, s3, word, side, asked, log, far, done)
        elif DIST < ST_MAPS_MORE:
            return MapsOf[FirstMaps].site_ask[DIST](x, s1, s2, s3, word, side, asked, log, far, done)
        else:
            return MapsOf[MoreMaps].site_ask[DIST](x, s1, s2, s3, word, side, asked, log, far, done)

    @staticmethod
    @always_inline
    def site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
        comptime if DIST < ST_MAPS:
            return FurtherLaws.site_is_far[DIST](v, other, x)
        else:
            return MapsOf[MoreMaps].site_is_far[DIST](v, other, x)  # (one rule for both halves)

    @staticmethod
    @always_inline
    def count_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        comptime if DIST < ST_MORE:
            return SixLaws.count_ok[DIST](s1, s2, s3)
        else:
            return LastLaws.count_ok[DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def count_end[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.count_end[DIST, UPPER](s1, s2, s3)
        else:
            return LastLaws.count_end[DIST, UPPER](s1, s2, s3)

    @staticmethod
    @always_inline
    def count_eval[DIST: Int, METHOD: Int, INLINED: Bool](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
        comptime if DIST < ST_MORE:
            return SixLaws.count_eval[DIST, METHOD, INLINED](x, s1, s2, s3, loc)
        else:
            return LastLaws.count_eval[DIST, METHOD, INLINED](x, s1, s2, s3, loc)
