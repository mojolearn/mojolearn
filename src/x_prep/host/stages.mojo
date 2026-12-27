# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE OP WORD'S STAGE ON THE HOST, OF ANY FAMILY (lane w860, 2026-12-25; the host twin of x_prep/launch.mojo): `host_stage[K]` runs
the units of kind K, for the single library's dispatch (x_prep/host/seam_stages.mojo). The stages stand in nine files, one a group
of families (lane w962, 2026-12-27): x_prep/host/stages_base.mojo, stages_prep.mojo, stages_cells.mojo, stages_tests.mojo,
stages_rows.mojo, stages_functions.mojo, stages_censored.mojo, stages_fits.mojo and stages_sums.mojo; the loop they share and the
rule that decides its threads are x_prep/host/stage_run.mojo's; the KS tests' tail, no program's stage, is
x_prep/host/stage_ks_tail.mojo's.

WHAT IT COSTS TO COMPILE. An instance unrolls its group's dispatch (hundreds of `comptime if` in the largest). 1,212 instances in one
module peaked at 56 GiB of compiler memory, so a split library compiles them by ranges of op words in its own stack units
(core/host_stage_ranges.mojo), each of which imports the files of its families and never this one: an edit of a law or of a
statistic rebuilds the units that run it. Before lane w962 the units shared this file, and any such edit rebuilt all seven."""
from core.prep_stage_words import SE_BASE, SF_BASE, SH_FIRST, SK_FIRST, ST_BASE, SU_BASE, SX_PLACE
from x_prep.fam2 import F2_BASE, F2_N
from x_prep.host.stages_base import base_host_stage
from x_prep.host.stages_cells import cells_host_stage
from x_prep.host.stages_censored import censored_host_stage
from x_prep.host.stages_fits import fits_host_stage
from x_prep.host.stages_functions import functions_host_stage
from x_prep.host.stages_prep import prep_host_stage
from x_prep.host.stages_rows import rows_host_stage
from x_prep.host.stages_sums import sums_host_stage
from x_prep.host.stages_tests import tests_host_stage
from x_prep.py2mojo import P2M_BASE


@always_inline
def host_stage[K: Int](total: Int, arena: Int, words: Int):
    """Units [0, total) of kind K's stage: its group's, chosen at compile time (one call, as when the stages were one file).
    `arena`, `words`: the addresses of the program's arena and of the stage's own words."""
    comptime if K < P2M_BASE:
        base_host_stage[K](total, arena, words)
    elif K < F2_BASE + F2_N:
        prep_host_stage[K](total, arena, words)
    elif K < ST_BASE:
        cells_host_stage[K](total, arena, words)
    elif K < SK_FIRST:
        tests_host_stage[K](total, arena, words)
    elif K < SF_BASE:
        rows_host_stage[K](total, arena, words)
    elif K >= SX_PLACE:
        censored_host_stage[K](total, arena, words)
    elif K >= SE_BASE and K < SU_BASE:
        functions_host_stage[K](total, arena, words)
    elif K < SH_FIRST:
        fits_host_stage[K](total, arena, words)
    else:
        sums_host_stage[K](total, arena, words)
