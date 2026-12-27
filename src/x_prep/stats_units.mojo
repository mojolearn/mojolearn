# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STATISTICS' STAGE UNIT OF ANY OP WORD of [ST_BASE, ST_BASE + ST_N) (core/prep_stage_words.mojo), by the four files that
dispatch the families (audit w956a, 2026-12-27; it was one chain in x_prep/stats_tests.mojo, which so imported every family). For
the host's stages (x_prep/host/stages.mojo); a kernel's file imports the one of the four it launches (x_prep/launch.mojo).

No state, no launch."""
from core.prep_stage_words import SE_BASE, SF_BASE, SH_FIRST, SK_FIRST, SU_BASE, SX_PLACE
from x_prep.common import FP, IP
from x_prep.stats_tests import run_tests_unit
from x_prep.stats_units_fits import run_fits_unit
from x_prep.stats_units_laws import run_laws_unit
from x_prep.stats_units_sums import run_sums_unit


@always_inline
def run_st_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP: a compile-time choice, one body a word."""
    comptime if OP < SK_FIRST:
        run_tests_unit[OP](t, f, q)
    elif OP < SF_BASE or (OP >= SE_BASE and OP < SU_BASE) or OP >= SX_PLACE:
        run_laws_unit[OP](t, f, q)
    elif OP < SH_FIRST:
        run_fits_unit[OP](t, f, q)
    else:
        run_sums_unit[OP](t, f, q)
