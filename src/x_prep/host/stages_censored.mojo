# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE CENSORED FITS (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same units in the same ranges):
the op words of x_prep/units_censored.mojo. Unit stagelast of a split library compiles this file."""
from core.law_all import AllLaws
from core.prep_stage_words import LAW_CODE_LAST, LAW_CODES, SX_CENSORED, SX_LOGS, SX_PLACE
from x_prep.common import FP, IP, p
from x_prep.host.stage_run import HostStageUnits, W_ELEM, W_LAW, host_stage_put, host_stage_run, host_stage_table_at
from x_prep.stats_censored import CENSORED_BLOCK
from x_prep.units_censored import censored_law_of, censored_stage_served, run_censored_unit


struct _CensoredUnits[OP: Int](HostStageUnits):
    """Op word OP's units: a block of the n rows. A row is the density at a known value, the tail beyond an open end, or two or
    three tails between two; the start's sample places one value; a value's two logarithms are two tails."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        run_censored_unit[AllLaws, Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        var rows = min(p(q, 1), CENSORED_BLOCK)
        comptime if Self.OP == SX_PLACE:
            return 2 * W_ELEM * rows
        elif Self.OP - (SX_LOGS if Self.OP >= SX_LOGS else SX_CENSORED) >= LAW_CODE_LAST:
            return 32 * 2 * W_LAW * rows  # (a tail that is an integral of some thirty-two nodes)
        else:
            return 2 * W_LAW * rows


def censored_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_CensoredUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def censored_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of this family into its place of the `words` Int64 words at `table` (unit stagelast, once
    per process: core/split_host_stages.mojo)."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(SX_PLACE, SX_LOGS + LAW_CODES):
        comptime if censored_stage_served(op) and censored_law_of(op) < AllLaws.END:
            host_stage_put(at, op, censored_host_stage[op])
