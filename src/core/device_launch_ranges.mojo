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
~/mojolearn-evidence/w956/MEASURED.txt). The kernels are cut out of unit prep into units (twelve since lane w969), each expected under 6 GiB there
(~/mojolearn-evidence/w956/MODEL.txt: the count and the predicted footprint of each). A cut decides which unit compiles a launch
and nothing else.

WHERE THE CUTS STAND (audit w956a). On the families' own first words (core/prep_stage_words.mojo), so that a unit compiles whole
families and imports their files alone, and among the laws' rows on the laws' own groups (lane w969: a group is a file of laws and
its table, core/law_table.mojo, and a unit imports the tables of its range alone): a family whose words move
takes its cut with it. The units' roots and capi/split/front/x_prep/seam_launch.mojo read the cuts from here. A row unit that
outgrows the others is halved again by a cut of the same kind."""
from core.prep_stage_words import (
    GAMMA_TAIL_WORD, KS_TAIL_WORD, LAW_CODE_LAST, LAW_CODE_MAPS, LAW_CODE_MAPS_MORE, LAW_CODE_MORE, LAW_CODES, SE_BASE, SF_BASE,
    SH_FIRST, SK_FIRST, SK_ROWS, SU_BASE, SX_CENSORED, SX_LOGS, SX_PLACE,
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
#: 568: the k-sample tests (launchrows, x_prep/launch_ktests.mojo);
comptime DEVICE_LAUNCH_CUT_ROWS = SK_FIRST
#: 609: the one-sample rows of the laws, six kernels a continuous law, in five ranges of the law codes of core/law_codes.mojo, each
#: over the tables of its own laws (x_prep/launch_laws.mojo): 0 .. 30 norm .. gamma and the seven first laws on whole numbers
#: (core/law_six.mojo) and core/law_further.mojo's first eighteen (launchrows, behind the tests);
comptime DEVICE_LAUNCH_CUT_ROWS_LAWS = SK_ROWS
comptime DEVICE_LAUNCH_CUT_ROWS_FURTHER = SK_ROWS + LAW_CODE_MORE
#: 640: 31 .. 48 its other eighteen (launchrowsmore);
comptime DEVICE_LAUNCH_CUT_ROWS_MORE = SK_ROWS + (LAW_CODE_MORE + LAW_CODE_MAPS) // 2
#: 658 and 686: 49 .. 76 and 77 .. 104 the two halves of the 56 maps, core/law_maps_first.mojo and core/law_maps_more.mojo
#: (launchlaws, launchlawsmore);
comptime DEVICE_LAUNCH_CUT_LAWS = SK_ROWS + LAW_CODE_MAPS
comptime DEVICE_LAUNCH_CUT_LAWS_MORE = SK_ROWS + LAW_CODE_MAPS_MORE
#: 714: 105 .. 159 the further laws on whole numbers and the laws whose tails are an integral, with the room behind them for the
#: laws to come (launchlawslast), and the KS tests'
#: tail at DEVICE_LAUNCH_KS_TAIL, which reads one of them (x_prep/launch_ks_tail.mojo).
comptime DEVICE_LAUNCH_CUT_LAWS_LAST = SK_ROWS + LAW_CODE_LAST
comptime DEVICE_LAUNCH_KS_TAIL = KS_TAIL_WORD
#: 769: the fits, and behind the special functions' words the summary statistics up to the binned ones (launchfits,
#: x_prep/launch_fits.mojo);
comptime DEVICE_LAUNCH_CUT_FITS = SF_BASE
#: 793 .. 855: FunctionTransformer's special functions, inside that range (launchfunctions, x_prep/launch_functions.mojo);
comptime DEVICE_LAUNCH_CUT_FUNCTIONS = SE_BASE
comptime DEVICE_LAUNCH_CUT_FUNCTIONS_END = SU_BASE
#: 1081: the later summary statistics (launchsums, x_prep/launch_sums.mojo);
comptime DEVICE_LAUNCH_CUT_SUMS = SH_FIRST
#: 1416: the censored fits' (x_prep/launch_censored.mojo): the start's sample, then from 1417 on one kernel a continuous law, and
#: from 1577 on one more for the logarithms of both its tails (goodness_of_fit's samples, lane w961a).
comptime DEVICE_LAUNCH_CUT_CENSORED = SX_PLACE
comptime DEVICE_LAUNCH_CUT_LOGS = SX_LOGS
#: Among these the unit is the LAW'S, not the word's place (lane w969, 2026-12-27; `device_launch_censored_law`): both kernels of a law
#: read one table and stand in one unit, so an edit of a group of laws rebuilds one of the three. Codes below 49 (launchcensored,
#: the start's sample too), 49 .. 104 the maps (launchcensoredmaps), 105 on the last ones (launchcensoredlast). Before, the two runs
#: of words were a unit each, and every law was in both.
comptime DEVICE_LAUNCH_LAW_MAPS = LAW_CODE_MAPS
comptime DEVICE_LAUNCH_LAW_LAST = LAW_CODE_LAST


@always_inline
def device_launch_censored_law(op: Int) -> Int:
    """The law code of op word op, one from DEVICE_LAUNCH_CUT_CENSORED on (-1: the start's sample, which reads none)."""
    return op - SX_LOGS if op >= SX_LOGS else op - SX_CENSORED


@always_inline
def check_device_launch_ranges():
    """EVERY WORD HAS ONE UNIT: the cuts ascend, so the ranges that the units store and the choice of
    capi/split/front/x_prep/seam_launch.mojo `_ask` cover the words once; and the censored words are the start's sample and two runs
    of LAW_CODES words, by which a law's code is read from either (no code at run time)."""
    comptime assert (
        0 < DEVICE_LAUNCH_CUT_ROWS and DEVICE_LAUNCH_CUT_ROWS < DEVICE_LAUNCH_CUT_ROWS_LAWS
        and DEVICE_LAUNCH_CUT_ROWS_LAWS < DEVICE_LAUNCH_CUT_ROWS_FURTHER
        and DEVICE_LAUNCH_CUT_ROWS_FURTHER < DEVICE_LAUNCH_CUT_ROWS_MORE and DEVICE_LAUNCH_CUT_ROWS_MORE < DEVICE_LAUNCH_CUT_LAWS
        and DEVICE_LAUNCH_CUT_LAWS < DEVICE_LAUNCH_CUT_LAWS_MORE and DEVICE_LAUNCH_CUT_LAWS_MORE < DEVICE_LAUNCH_CUT_LAWS_LAST
        and DEVICE_LAUNCH_CUT_LAWS_LAST < DEVICE_LAUNCH_CUT_FITS and DEVICE_LAUNCH_CUT_FITS == SK_ROWS + LAW_CODES
        and DEVICE_LAUNCH_CUT_FITS < DEVICE_LAUNCH_CUT_FUNCTIONS and DEVICE_LAUNCH_CUT_FUNCTIONS < DEVICE_LAUNCH_CUT_FUNCTIONS_END
        and DEVICE_LAUNCH_CUT_FUNCTIONS_END < DEVICE_LAUNCH_CUT_SUMS and DEVICE_LAUNCH_CUT_SUMS < DEVICE_LAUNCH_CUT_CENSORED
        and DEVICE_LAUNCH_CUT_CENSORED < DEVICE_LAUNCH_CUT_LOGS and DEVICE_LAUNCH_CUT_LOGS < DEVICE_LAUNCH_KS_TAIL
        and DEVICE_LAUNCH_KS_TAIL < DEVICE_LAUNCH_SCORE_TAILS and DEVICE_LAUNCH_SCORE_TAILS < DEVICE_LAUNCH_WORDS), (
        "core/device_launch_ranges.mojo: the cuts do not ascend, so an op word would have no unit or two")
    comptime assert (SX_CENSORED == SX_PLACE + 1 and SX_LOGS == SX_CENSORED + LAW_CODES and KS_TAIL_WORD == SX_LOGS + LAW_CODES), (
        "core/device_launch_ranges.mojo: the censored words are no longer the start's sample and two runs of the laws")
