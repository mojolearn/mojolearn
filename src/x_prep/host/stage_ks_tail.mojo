# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGE OF THE KS TESTS' TAIL (lane w962, 2026-12-27; x_prep/ks_tail.mojo `ks_tail_unit`, one unit a test): the host twin
of x_prep/launch_ks_tail.mojo. The single library runs it where it is asked (x_prep/host/seam_ks_tail.mojo); unit stagetests of a
split library compiles it, beside the rows of the law it reads. It is a file of its own so that a check program that runs the
scorecard's host runner compiles this stage and none of the others."""
from core.host_stage_ranges import HOST_STAGE_KS_TAIL
from x_prep.common import FP, IP
from x_prep.host.stage_run import HostStageUnits, W_QUANTILE, host_stage_put, host_stage_run, host_stage_table_at
from x_prep.ks_tail import ks_tail_unit


struct _KsTailUnits(HostStageUnits):
    """One test's tail: Durbin's matrix raised to the sample's size, or the zeros of the scale function: some 10^5 to 10^7
    operations."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        ks_tail_unit(t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        return 4 * W_QUANTILE


def ks_tail_host_stage(total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """The stage over `total` tests, whose result words are at `arena` and record words at `words` (x_prep/host/stages_base.mojo
    `base_host_stage`'s form)."""
    host_stage_run[_KsTailUnits](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def ks_tail_stage_put(table: Int, words: Int) raises:
    """The stage's code address into its place of the `words` Int64 words at `table` (unit stagetests, once per process:
    core/split_host_stages.mojo)."""
    host_stage_put(host_stage_table_at(table, words), HOST_STAGE_KS_TAIL, ks_tail_host_stage)
