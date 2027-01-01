# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THAT TWO TABLES OF LAWS ARE A RANGE'S (out of core/special_tails_host.mojo unchanged, lane w1434, 2027-01-01): what the tail table's
and the summaries' loops assert of the tables their callers name. Imports no law, no state."""
from core.law_ranges import LAW_RANGE_LAST, LAW_RANGES, law_range_begin
from core.law_table import LawTable


@always_inline
def check_range_tables[RANGE: Int, A: LawTable, B: LawTable]():
    """The tables A and B (core/law_table.mojo) hold the laws of a range (core/law_ranges.mojo), B after A, or are one table that
    holds them all; the last range's ends inside the codes' room (no code at run time)."""
    # (audit w1444) a law past the room would stand on the next family's stage words: said by itself, before the ranges
    comptime assert B.END <= law_range_begin(LAW_RANGES), (
        "the laws' codes are past their room: raise ST_DIST_ROOM of core/law_codes.mojo and LAW_CODES of"
        " core/prep_stage_words.mojo together")
    comptime assert (A.FIRST == law_range_begin(RANGE)
                     and (B.END == law_range_begin(RANGE + 1) or (RANGE == LAW_RANGE_LAST and B.END <= law_range_begin(RANGE + 1)))
                     and (B.FIRST == A.END or (B.FIRST == A.FIRST and B.END == A.END))), (
        "core/law_range_tables.mojo: these tables are not the range's (core/law_ranges.mojo)")
