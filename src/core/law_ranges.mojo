# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAWS IN THREE RANGES OF THEIR CODES (lane w822, 2026-12-24), a library unit each for the tail table and for the
summaries. The bounds are those the codes of core/special_tails_eval.mojo have already:

  0  norm .. gamma, the seven first discrete laws, core/contin_d64.mojo's 36 (and scipy.special's 18 tail functions)
  1  further: core/contin_laws.mojo's 56 laws that are maps of another (alpha .. wrapcauchy)
  2  last: the discrete laws after the first seven, and the laws whose tails are an integral

A function's entry table names its range (core/schema/function_templates/stats_continuous.json "tables", stats_discrete.json),
so the unit is known where a function's route is made and no call compares ranges; `law_range_of` is for the distribution
objects, whose law comes with the call. No state."""
from core.contin_d64 import CONT_COUNT
from core.special_tails_eval import ST_DISC_MORE, ST_DIST_COUNT, ST_MORE

comptime LAW_RANGES = 3
comptime LAW_RANGE_FIRST = 0
comptime LAW_RANGE_FURTHER = 1
comptime LAW_RANGE_LAST = 2


def law_range_begin(which: Int) -> Int:
    """(compile time, or once per step) The first law code of a range; of LAW_RANGES, one past the last law."""
    if which == LAW_RANGE_FIRST:
        return 0
    if which == LAW_RANGE_FURTHER:
        return ST_MORE + CONT_COUNT
    return ST_DISC_MORE if which == LAW_RANGE_LAST else ST_DIST_COUNT


def law_range_of(dist: Int) -> Int:
    """The range of a law's code."""
    if dist < law_range_begin(LAW_RANGE_FURTHER):
        return LAW_RANGE_FIRST
    return LAW_RANGE_FURTHER if dist < law_range_begin(LAW_RANGE_LAST) else LAW_RANGE_LAST
