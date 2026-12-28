# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH UNIT OF A SPLIT LIBRARY HOLDS A PREP PROGRAM'S HOST STAGE (lane w860, 2026-12-25). The host stage of an op word is one
compiled function (x_prep/host/stages.mojo names the files that hold them); a stack unit holds those of one range of words. A
leaf: words only.

WHY RANGES. The compiler holds every instance of a unit in one module: the 1,212 stages of round r40 took 56 GiB in the prep
unit. In seven units they took 4.2 to 8.8 GiB and 60 to 130 s each (round r49, 109 to 236 stages a unit).

WHERE THE CUTS STAND (lane w962, 2026-12-27; core/device_launch_ranges.mojo's rule). On the families' own first words
(core/prep_stage_words.mojo), so that a unit compiles whole families and imports their files alone: an edit of a law no longer
rebuilds the units that hold none. Before, a cut was any op word and every unit compiled one file that imported every family.
Only HOST_STAGE_CUT_MAP stands inside a family (the base kinds, one file on both sides of it). The units' roots and
capi/split/front/x_prep/host/seam_stages.mojo read the cuts from here."""
from core.prep_stage_words import GAMMA_TAIL_WORD, KS_TAIL_WORD, SE_BASE, SF_BASE, SH_FIRST, SK_FIRST, SU_BASE, SX_PLACE

#: one code address an op word, 0 .. HOST_STAGE_WORDS - 1 (room: the last word is TAIL_WORD_LAST, 1571 on 2026-12-27;
#: x_prep/host/stage_run.mojo holds the table to it)
comptime HOST_STAGE_WORDS = 2048

#: the first op word of each range after the first, and its value on 2026-12-27.
#: Below 115 the first half of the base family (unit stagebase, x_prep/host/stages_base.mojo), and behind the table, from
#: HOST_STAGE_SCORE_TAILS on, the scorecard's p-values (x_prep/host/stage_score_tail.mojo), the tail that half's scores call
#: too; from 115 its other half and the preprocessing and second-family kinds (stagemap, that file and
#: x_prep/host/stages_prep.mojo);
comptime HOST_STAGE_SCORE_TAILS = GAMMA_TAIL_WORD
comptime HOST_STAGE_CUT_MAP = 115
#: 280: the marker and count-data kinds and the numerical utilities, then the statistics' tests and measures from 500
#: (stagecells, x_prep/host/stages_cells.mojo and x_prep/host/stages_tests.mojo). The marker kinds' first word
#: (x_prep/markers.mojo SC_BASE), held equal in x_prep/host/stages_cells.mojo;
comptime HOST_STAGE_CUT_CELLS = 280
#: 568: the k-sample tests and the one-sample rows of the laws (stagetests, x_prep/host/stages_rows.mojo), and the KS tests' tail
#: at HOST_STAGE_KS_TAIL, which reads the same laws (x_prep/host/stage_ks_tail.mojo);
comptime HOST_STAGE_CUT_ROWS = SK_FIRST
comptime HOST_STAGE_KS_TAIL = KS_TAIL_WORD
#: 739: the fits, and behind the special functions' words the summary statistics up to the binned ones (stagefits,
#: x_prep/host/stages_fits.mojo);
comptime HOST_STAGE_CUT_FITS = SF_BASE
#: 763 .. 825: FunctionTransformer's special functions, inside that range (stagefunctions, x_prep/host/stages_functions.mojo);
comptime HOST_STAGE_CUT_FUNCTIONS = SE_BASE
comptime HOST_STAGE_CUT_FUNCTIONS_END = SU_BASE
#: 1051: the later summary statistics (stagesums, x_prep/host/stages_sums.mojo);
comptime HOST_STAGE_CUT_SUMS = SH_FIRST
#: 1307: the censored fits' and the laws' logarithms of both tails (stagelast, x_prep/host/stages_censored.mojo)
comptime HOST_STAGE_CUT_LAST = SX_PLACE

#: a stage: (its units, the arena's address, the address of its words q); it returns when every unit ran
comptime HostStageCall = def(Int, Int, Int) thin abi("C") -> NoneType
