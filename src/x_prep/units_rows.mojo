# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAWS' ONE-SAMPLE ROWS, BY OP WORD (lane w962, 2026-12-27; over a table of a group of laws since lane w969): the words
[SK_ROWS, SF_BASE) of core/prep_stage_words.mojo, a word a law code. Which of them have a stage, and the assertions that hold the
words equal to the laws' own numbers, are here once for the host's stages (x_prep/host/stages_rows.mojo) and the device's kernels
(x_prep/launch_laws.mojo). The k-sample tests before them are x_prep/stats_ktests.mojo `run_sk_unit`'s.

No state, no launch. Imports no law: the caller names the table (core/law_table.mojo)."""
from core.law_codes import ST_DISC_LAST, ST_DISC_MORE, ST_DIST_ROOM, ST_MAPS, ST_MAPS_MORE, ST_MORE
from core.law_kinds import dist_discrete
from core.law_table import LawTable
from core.prep_stage_words import (
    LAW_CODE_LAST, LAW_CODE_MAPS, LAW_CODE_MAPS_MORE, LAW_CODE_MORE, LAW_CODES, SK_ROWS,
)
from x_prep.common import FP, IP
from x_prep.stats_rows import sk_dist_unit


@always_inline
def check_row_words():
    """core/prep_stage_words.mojo's numbers are the laws' own (no code at run time)."""
    comptime assert ST_DIST_ROOM == LAW_CODES, (
        "x_prep: set LAW_CODES of core/prep_stage_words.mojo to ST_DIST_ROOM of core/law_codes.mojo")
    comptime assert (ST_MORE == LAW_CODE_MORE and ST_MAPS == LAW_CODE_MAPS and ST_MAPS_MORE == LAW_CODE_MAPS_MORE
                     and ST_DISC_MORE == LAW_CODE_LAST), (
        "x_prep: set LAW_CODE_MORE, LAW_CODE_MAPS, LAW_CODE_MAPS_MORE and LAW_CODE_LAST of core/prep_stage_words.mojo to ST_MORE,"
        " ST_MAPS, ST_MAPS_MORE and ST_DISC_MORE of core/law_codes.mojo")


# (lane w1434) the two below speak of the words of the codes' room; that the word has a law is its table's to say: a caller that
# walks words stops at the table's END (core/law_table.mojo)
def row_is_continuous(op: Int) -> Bool:
    """(compile time) Op word `op` is a continuous law's one-sample row, whose stage names its formula in its word 6."""
    return op >= SK_ROWS and op < SK_ROWS + LAW_CODES and not dist_discrete(op - SK_ROWS)


def row_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a stage of these rows: every continuous law's, and those of the laws on whole numbers that
    stats.fit stages (lane w810)."""
    if op >= SK_ROWS and op < SK_ROWS + LAW_CODES:
        return not dist_discrete(op - SK_ROWS) or op - SK_ROWS < ST_DISC_LAST
    return False


@always_inline
def run_rows_unit[T: LawTable, OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP, a law's row, the law read through the table T."""
    check_row_words()
    comptime assert OP - SK_ROWS >= T.FIRST and OP - SK_ROWS < T.END, "x_prep: a law's row over the table of another group"
    sk_dist_unit[T, OP - SK_ROWS](t, f, q)
