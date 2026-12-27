# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE K-SAMPLE TESTS' STAGES AND THE LAWS' ONE-SAMPLE ROWS, BY OP WORD (lane w962, 2026-12-27; one of the three files
x_prep/stats_units_laws.mojo's one dispatch became, beside x_prep/units_functions.mojo and x_prep/units_censored.mojo; the same
bodies by the same words): the words [SK_FIRST, SF_BASE) of core/prep_stage_words.mojo. Which of them have a stage, and the
assertions that hold the words equal to the families' own, are here once for the host's stages (x_prep/host/stages_rows.mojo) and
the device's kernels (x_prep/launch_laws.mojo).

No state, no launch."""
from core.contin_d64 import CONT_COUNT
from core.prep_stage_words import (
    LAW_CODE_LAST, LAW_CODE_MAPS, LAW_CODE_MORE, LAW_CODES, SK_FIRST, SK_ROWS,
)
from core.special_tails_eval import dist_discrete, ST_DISC_LAST, ST_DISC_MORE, ST_DIST_COUNT, ST_MORE
from x_prep.common import FP, IP
from x_prep.stats_ktests import SK_BASE, SK_DIST, run_sk_unit


@always_inline
def check_row_words():
    """core/prep_stage_words.mojo's numbers are these families' own (no code at run time)."""
    comptime assert SK_BASE == SK_FIRST and SK_DIST == SK_ROWS, (
        "x_prep: set SM_WORDS and SK_TESTS_WORDS of core/prep_stage_words.mojo to x_prep/stats_ktests.mojo's SK_BASE and SK_DIST")
    comptime assert ST_DIST_COUNT == LAW_CODES, (
        "x_prep: set LAW_CODES of core/prep_stage_words.mojo to ST_DIST_COUNT of core/special_tails_eval.mojo")
    comptime assert ST_MORE == LAW_CODE_MORE and ST_MORE + CONT_COUNT == LAW_CODE_MAPS and ST_DISC_MORE == LAW_CODE_LAST, (
        "x_prep: set LAW_CODE_MORE, LAW_CODE_MAPS and LAW_CODE_LAST of core/prep_stage_words.mojo to ST_MORE, ST_MORE + CONT_COUNT"
        " and ST_DISC_MORE")


def row_is_continuous(op: Int) -> Bool:
    """(compile time) Op word `op` is a continuous law's one-sample row, whose stage names its formula in its word 6."""
    return op >= SK_ROWS and op < SK_ROWS + LAW_CODES and not dist_discrete(op - SK_ROWS)


def row_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a stage of these families: every test, every continuous law's row, and those of the laws on
    whole numbers that stats.fit stages (lane w810)."""
    if op >= SK_ROWS and op < SK_ROWS + LAW_CODES:
        return not dist_discrete(op - SK_ROWS) or op - SK_ROWS < ST_DISC_LAST
    return op >= SK_FIRST and op < SK_ROWS


@always_inline
def run_rows_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP."""
    check_row_words()
    run_sk_unit[OP](t, f, q)
