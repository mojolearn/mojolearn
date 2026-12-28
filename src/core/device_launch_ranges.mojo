# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH UNIT OF A SPLIT LIBRARY HOLDS A PREP PROGRAM'S STAGE KERNEL ON A GPU COLUMN (lane w956, 2026-12-27), the device twin
of core/host_stage_ranges.mojo. The generic launch of an op word is one compiled function (x_prep/launch_base.mojo
`base_device_launch` and its siblings') that enqueues the word's kernel; a stack unit holds those of one range of words. A
leaf: words only.

WHY RANGES. The compiler builds every kernel of a unit before it hands the first to the device's tools, and each kernel is a
module of its own that holds a copy of every function it reaches (the soft double routines, the laws' tails and quantiles).
On the 16 GiB laptop that builds the Apple library, unit prep with every stage kernel held about 10 GiB when a continuous law
was one kernel and passed 16 GiB when it became six (lane w952: 654 kernels of that kind;
~/mojolearn-evidence/w956/MEASURED.txt). The kernels are cut out of unit prep into units (eleven since lane w961a), each expected under 6 GiB there
(~/mojolearn-evidence/w956/MODEL.txt: the count and the predicted footprint of each). A cut decides which unit compiles a launch
and nothing else.

WHERE THE CUTS STAND (audit w956a). On the families' own first words (core/prep_stage_words.mojo), so that a unit compiles whole
families and imports their files alone, and among the laws' rows on the laws' own runs, each halved: a family whose words move
takes its cut with it. The units' roots and capi/split/front/x_prep/seam_launch.mojo read the cuts from here. A row unit that
outgrows the others is halved again by a cut of the same kind."""
from core.prep_stage_words import (
    GAMMA_TAIL_WORD, KS_TAIL_WORD, LAW_CODE_LAST, LAW_CODE_MAPS, LAW_CODE_MORE, SE_BASE, SF_BASE, SH_FIRST, SK_FIRST, SK_ROWS,
    SU_BASE, SX_LOGS, SX_PLACE,
)

#: one code address an op word, 0 .. DEVICE_LAUNCH_WORDS - 1 (core/host_stage_ranges.mojo HOST_STAGE_WORDS's room;
#: x_prep/launch_table.mojo holds the table to it)
comptime DEVICE_LAUNCH_WORDS = 2048

#: threads a block of the generic launch (x_prep/launch_base.mojo and its siblings; x_prep/device.mojo's own routes use the
#: same)
comptime DEVICE_LAUNCH_BLOCK = 128

#: the first op word of each range after the first, and its value on 2026-12-27.
#: Below 568 the base family, the preprocessing, second-family, marker and count-data kinds, the statistics' tests and measures
#: (unit launchbase, x_prep/launch_base.mojo), and behind the table, from DEVICE_LAUNCH_SCORE_TAILS on, the p-values of the
#: scorecard and of the `fast` selectors (x_prep/launch_score_tail.mojo), the tails the base family's scores call too.
comptime DEVICE_LAUNCH_SCORE_TAILS = GAMMA_TAIL_WORD
#: 568: the k-sample tests, then the one-sample rows of the laws, six kernels a continuous law, in five ranges of the law codes
#: of core/special_tails_eval.mojo (x_prep/launch_laws.mojo): 0 .. 30 norm .. gamma, the seven first laws on whole numbers and
#: core/contin_d64.mojo's first eighteen (launchrows);
comptime DEVICE_LAUNCH_CUT_ROWS = SK_FIRST
#: 640: 31 .. 48 its other eighteen (launchrowsmore);
comptime DEVICE_LAUNCH_CUT_ROWS_MORE = SK_ROWS + (LAW_CODE_MORE + LAW_CODE_MAPS) // 2
#: 658 and 686: 49 .. 76 and 77 .. 104 core/contin_laws.mojo's 56 maps (launchlaws, launchlawsmore);
comptime DEVICE_LAUNCH_CUT_LAWS = SK_ROWS + LAW_CODE_MAPS
comptime DEVICE_LAUNCH_CUT_LAWS_MORE = SK_ROWS + (LAW_CODE_MAPS + LAW_CODE_LAST) // 2
#: 714: 105 .. 129 the further laws on whole numbers and the laws whose tails are an integral (launchlawslast), and the KS tests'
#: tail at DEVICE_LAUNCH_KS_TAIL, which reads one of them (x_prep/launch_ks_tail.mojo).
comptime DEVICE_LAUNCH_CUT_LAWS_LAST = SK_ROWS + LAW_CODE_LAST
comptime DEVICE_LAUNCH_KS_TAIL = KS_TAIL_WORD
#: 739: the fits, and behind the special functions' words the summary statistics up to the binned ones (launchfits,
#: x_prep/launch_fits.mojo);
comptime DEVICE_LAUNCH_CUT_FITS = SF_BASE
#: 763 .. 825: FunctionTransformer's special functions, inside that range (launchfunctions, x_prep/launch_functions.mojo);
comptime DEVICE_LAUNCH_CUT_FUNCTIONS = SE_BASE
comptime DEVICE_LAUNCH_CUT_FUNCTIONS_END = SU_BASE
#: 1051: the later summary statistics (launchsums, x_prep/launch_sums.mojo);
comptime DEVICE_LAUNCH_CUT_SUMS = SH_FIRST
#: 1307: the censored fits', one kernel a continuous law (launchcensored, x_prep/launch_censored.mojo);
comptime DEVICE_LAUNCH_CUT_CENSORED = SX_PLACE
#: 1438: the logarithms of both tails of goodness_of_fit's samples, one kernel a continuous law again, by the same file's body (lane
#: w961a: launchlogs, that file too, a unit of its own because the two runs together are twice launchcensored's compile)
comptime DEVICE_LAUNCH_CUT_LOGS = SX_LOGS
