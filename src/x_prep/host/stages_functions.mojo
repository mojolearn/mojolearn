# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF FunctionTransformer's SPECIAL FUNCTIONS (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same units
in the same ranges): the op words of x_prep/units_functions.mojo. Unit stagefunctions of a split library compiles this file."""
from core.prep_stage_words import SE_BASE, SU_BASE
from x_prep.common import FP, IP
from x_prep.host.stage_run import HostStageUnits, W_FN64, host_stage_put, host_stage_run, host_stage_table_at
from x_prep.units_functions import function_stage_served, run_functions_unit


struct _FunctionUnits[OP: Int](HostStageUnits):
    """Op word OP's units: one special function of one value each (core/special_elem_entry.mojo's own weight)."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        run_functions_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        return W_FN64


def functions_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_FunctionUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def functions_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of this family into its place of the `words` Int64 words at `table` (unit stagefunctions,
    once per process: core/split_host_stages.mojo)."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(SE_BASE, SU_BASE):
        comptime if function_stage_served(op):
            host_stage_put(at, op, functions_host_stage[op])
