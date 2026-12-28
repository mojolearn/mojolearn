# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGE OF THE SCORECARD'S P-VALUES (lane w969, 2026-12-27; x_prep/score_tail.mojo `gamma_tail_unit`, one unit a
statistic; x_prep/host/stage_ks_tail.mojo's form). The single library runs it where it is asked (x_prep/host/seam_score_tail.mojo);
unit stagebase of a split library compiles it, beside the base family's F and chi-squared scores. The `fast` selectors' two stages
have no host twin: their tiles are a GPU column's, and the host runs those scores by their units."""
from core.prep_stage_words import GAMMA_TAIL_WORD
from x_prep.common import FP, IP
from x_prep.host.stage_run import HostStageUnits, W_LAW, host_stage_put, host_stage_run, host_stage_table_at
from x_prep.score_tail import gamma_tail_unit


struct _GammaTailUnits(HostStageUnits):
    """One statistic's tail: the incomplete gamma function once."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        gamma_tail_unit(t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        return W_LAW


def gamma_tail_host_stage(total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """The stage over `total` statistics at `arena`, its own words at `words` (x_prep/host/stages_base.mojo `base_host_stage`'s
    form)."""
    host_stage_run[_GammaTailUnits](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def score_tail_stage_put(table: Int, words: Int) raises:
    """The stage's code address into its place of the `words` Int64 words at `table` (unit stagebase, once per process:
    core/split_host_stages.mojo)."""
    host_stage_put(host_stage_table_at(table, words), GAMMA_TAIL_WORD, gamma_tail_host_stage)
