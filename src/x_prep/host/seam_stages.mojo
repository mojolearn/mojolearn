# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST RUNNER'S STAGE DISPATCH (out of x_prep/host/program.mojo unchanged, lane w860, 2026-12-25): which compiled stage
(x_prep/host/stages.mojo `host_stage`) runs an op word.

THE STAGE DISPATCH (lanes stats-kit-2 and perf-leftovers-1, 2026-11-29), the host twin of x_prep/device.mojo's:
before, a stage paid up to five range tests and its family's unrolled `if op == k` chain (no early exit: one
compare per kind of the family); stats-kit-2 then built a table of HOST_STAGE_KINDS stage functions and kind
flags on every run (2 allocations, 834 stores). Now a stage is a compile-time binary dispatch over the op word
(`_host_split`: 9 compares, then one call; the split halves the kinds, x_prep/stage_split.mojo) and nothing is built
per run. A span (lane w821: the base family's empty ids, the numerical utilities' kinds) takes one leaf and halves its own
words below it (`_host_span`). The validity test is the families' range tests.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/x_prep/host/seam_stages.mojo over this file: the same names over
a table of the stages' addresses, kept once for the process and filled a range at a time by the stack units that compile the
stages (core/host_stage_ranges.mojo). This file instantiates every stage, which no one unit of a split library may."""
from core.law_all import AllLaws
from core.law_codes import ST_DISC_LAST
from core.law_kinds import dist_discrete
from x_prep.common import FP, IP
from x_prep.fam2 import F2_BASE, F2_N, is_f2_op
from x_prep.func_special import se_served
from x_prep.host.stages import host_stage
from x_prep.markers import SC_BASE, SC_N, is_sc_op
from x_prep.py2mojo import P2M_BASE, P2M_N, is_p2m_op
from x_prep.sc_prep import SP_BASE, SP_N, is_sp_op
from x_prep.stage_split import (
    STAGE_CENSORED, STAGE_FUNCTION_COUNT, STAGE_FUNCTIONS, STAGE_LOGS, STAGE_ROWS, STAGE_SUMMARIES,
    STAGE_SUMMARY_COUNT, STAGE_WORDS, STAGE_EMPTY, STAGE_EMPTY_COUNT, STAGE_UTILITIES, STAGE_UTILITY_COUNT, check_stage_kinds, stage_first_kind,
    stage_kinds_in, stage_middle,
)
from x_prep.stats_tests import ST_BASE, ST_N, is_st_op
from x_prep.units import N_OPS


@always_inline
def seam_host_stages() raises -> Int:
    """What a program holds while its stages run: nothing in the single library."""
    return 0


@always_inline
def seam_host_stage_admit(table: Int, op: Int) raises:
    """Raises for a word that is no stage (the families' range tests)."""
    if op < 0 or not _host_kind_valid(op):
        raise Error(String("x_prep: unknown op ", op))


@always_inline
def seam_host_stage_run(table: Int, op: Int, total: Int, f: FP, q: IP) raises:
    """The stage of op, a word admitted above."""
    check_stage_kinds()
    _host_split[0, STAGE_WORDS](op, total, f, q)


@always_inline
def _host_kind_valid(k: Int) -> Bool:
    return k < N_OPS or is_p2m_op(k) or is_f2_op(k) or is_sc_op(k) or is_sp_op(k) or is_st_op(k)


def _host_kind[K: Int](total: Int, f: FP, q: IP) raises:
    """Kind K's stage (`host_stage[K]`); a hole between the families refuses."""
    # final-tab: the families' ranges spelled on the parameter (the device twin's form, x_prep/device.mojo
    # `_launch_kind`), not a `def` call evaluated in a `comptime if` (no compiled precedent in the tree)
    comptime if (K < N_OPS or (K >= P2M_BASE and K < P2M_BASE + P2M_N) or (K >= F2_BASE and K < F2_BASE + F2_N)
                 or (K >= SC_BASE and K < SC_BASE + SC_N) or (K >= SP_BASE and K < SP_BASE + SP_N)
                 or (K >= ST_BASE and K < ST_BASE + ST_N)):
        host_stage[K](total, Int(f), Int(q))
        return
    raise Error(String("x_prep: unknown op ", K))


def _host_distribution[ROWS: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """A kind of many words (x_prep/stage_split.mojo): the stage of op's distribution (x_prep/device.mojo
    `_launch_distribution`'s twin)."""
    comptime for d in range(AllLaws.END):
        comptime if not dist_discrete(d):
            if op == ROWS + d:
                host_stage[ROWS + d](total, Int(f), Int(q))
                return
    # (lane w815) the laws on whole numbers that stats.fit stages (lane w810), after every continuous law's compare
    comptime if ROWS == STAGE_ROWS:
        comptime for d in range(AllLaws.END):
            comptime if dist_discrete(d) and d < ST_DISC_LAST:
                if op == ROWS + d:
                    host_stage[ROWS + d](total, Int(f), Int(q))
                    return
    raise Error(String("x_prep: unknown op ", op))


def _host_function(op: Int, total: Int, f: FP, q: IP) raises:
    """The other kind of many words (x_prep/stage_split.mojo): the stage of op's elementwise special function
    (x_prep/device.mojo `_launch_function`'s twin)."""
    comptime for c in range(STAGE_FUNCTION_COUNT):
        comptime if se_served(c):
            if op == STAGE_FUNCTIONS + c:
                host_stage[STAGE_FUNCTIONS + c](total, Int(f), Int(q))
                return
    raise Error(String("x_prep: unknown op ", op))


def _host_summary[LO: Int, HI: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """The third kind of many words (x_prep/stage_split.mojo): the stage of op's row of the summary statistics' table
    (x_prep/device.mojo `_launch_summary`'s twin)."""
    comptime if HI - LO <= 1:
        host_stage[LO](total, Int(f), Int(q))
    else:
        comptime MID = (LO + HI) // 2
        if op < MID:
            _host_summary[LO, MID](op, total, f, q)
        else:
            _host_summary[MID, HI](op, total, f, q)


@always_inline
def _host_span[LO: Int, HI: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """A span (lane w821, x_prep/stage_split.mojo): a run of adjacent words [LO, HI) that takes one leaf of the split;
    the leaf halves the run, one compare a level, and then makes the call an ordinary leaf makes, the word's own stage
    (`_host_kind`). x_prep/device.mojo `_launch_span`'s twin: paid by the span's stages alone, once a stage."""
    comptime if HI - LO <= 1:
        _host_kind[LO](total, f, q)
    else:
        comptime MID = (LO + HI) // 2
        if op < MID:
            _host_span[LO, MID](op, total, f, q)
        else:
            _host_span[MID, HI](op, total, f, q)


@always_inline
def _host_split[LO: Int, HI: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """Binary dispatch of op, a valid kind, over the kinds with op words in [LO, HI): one compare a level, then kind
    op's stage (not inlined)."""
    comptime KINDS = stage_kinds_in[LO, HI]()
    comptime if KINDS <= 1:
        comptime K = stage_first_kind[LO, HI]()
        comptime if K == STAGE_ROWS or K == STAGE_CENSORED or K == STAGE_LOGS:
            _host_distribution[K](op, total, f, q)
        elif K == STAGE_FUNCTIONS:
            _host_function(op, total, f, q)
        elif K == STAGE_SUMMARIES:
            _host_summary[STAGE_SUMMARIES, STAGE_SUMMARIES + STAGE_SUMMARY_COUNT](op, total, f, q)
        elif K == STAGE_UTILITIES:
            _host_span[STAGE_UTILITIES, STAGE_UTILITIES + STAGE_UTILITY_COUNT](op, total, f, q)
        elif K == STAGE_EMPTY and STAGE_EMPTY_COUNT > 1:
            _host_span[STAGE_EMPTY, STAGE_EMPTY + STAGE_EMPTY_COUNT](op, total, f, q)
        else:
            _host_kind[K](total, f, q)
    else:
        comptime MID = stage_middle[LO, HI]()
        if op < MID:
            _host_split[LO, MID](op, total, f, q)
        else:
            _host_split[MID, HI](op, total, f, q)
