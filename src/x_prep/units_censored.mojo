# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CENSORED FITS' STAGES, BY OP WORD (lane w805; a file of its own by lane w962, 2026-12-27: x_prep/units_rows.mojo's note): the
words from SX_PLACE of core/prep_stage_words.mojo, the start's sample, then a block of the likelihood a continuous law, then
(lane w961a) a block of the logarithms of both tails a continuous law, by the same reads of it. For the host's stages
(x_prep/host/stages_censored.mojo) and the device's kernels (x_prep/launch_censored.mojo). The law is read through the table T of
its group (lane w969; core/law_table.mojo), which the caller names; the start's sample reads none.

No state, no launch."""
from core.law_codes import ST_DIST_ROOM
from core.law_kinds import dist_discrete
from core.law_table import LawTable
from core.prep_stage_words import LAW_CODES, SX_CENSORED, SX_LOGS, SX_PLACE
from x_prep.common import FP, IP
from x_prep.stats_censored import censored_block, place_block, tail_logs_block


@always_inline
def check_censored_words():
    """core/prep_stage_words.mojo's room of the laws' codes is core/law_codes.mojo's (no code at run time)."""
    comptime assert ST_DIST_ROOM == LAW_CODES, (
        "x_prep: set LAW_CODES of core/prep_stage_words.mojo to ST_DIST_ROOM of core/law_codes.mojo")


def censored_law_of(op: Int) -> Int:
    """(compile time) The law code of op word `op`, -1 for the start's sample."""
    if op >= SX_LOGS:
        return op - SX_LOGS
    return op - SX_CENSORED


def censored_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a stage of this family: a law on whole numbers has none. (That a code of the room has a law is
    its table's to say: a caller that walks words stops at the table's END; lane w1434.)"""
    if op >= SX_LOGS and op < SX_LOGS + LAW_CODES:
        return not dist_discrete(op - SX_LOGS)
    if op >= SX_CENSORED and op < SX_CENSORED + LAW_CODES:
        return not dist_discrete(op - SX_CENSORED)
    return op == SX_PLACE


@always_inline
def run_censored_unit[T: LawTable, OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP (another family's word: nothing), the law read through the table T."""
    check_censored_words()
    comptime assert censored_law_of(OP) < 0 or (censored_law_of(OP) >= T.FIRST and censored_law_of(OP) < T.END), (
        "x_prep: a law's censored block over the table of another group")
    comptime if OP == SX_PLACE:
        place_block(t, f, q)
    comptime if OP >= SX_CENSORED and OP < SX_CENSORED + LAW_CODES:
        censored_block[T, OP - SX_CENSORED](t, f, q)
    comptime if OP >= SX_LOGS and OP < SX_LOGS + LAW_CODES:
        tail_logs_block[T, OP - SX_LOGS](t, f, q)
