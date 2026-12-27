# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH UNIT OF A SPLIT LIBRARY HOLDS A PREP PROGRAM'S STAGE KERNEL ON A GPU COLUMN (lane w956, 2026-12-27), the device twin
of core/host_stage_ranges.mojo. The generic launch of an op word is one compiled function (x_prep/launch.mojo `device_launch`)
that enqueues the word's kernel; a stack unit holds those of one range of words. A leaf: words only.

WHY RANGES. The compiler builds every kernel of a unit before it hands the first to the device's tools, and each kernel is a
module of its own that holds a copy of every function it reaches (the soft double routines, the laws' tails and quantiles).
On the 16 GiB laptop that builds the Apple library, unit prep with every stage kernel held about 10 GiB when a continuous law
was one kernel and passed 16 GiB when it became six (lane w952: 654 kernels of that kind;
~/mojolearn-evidence/w956/MEASURED.txt). The kernels are cut out of unit prep into nine units, each expected under 6 GiB there
(~/mojolearn-evidence/w956/MODEL.txt: the count and the predicted footprint of each). A cut is any op word: it decides which
unit compiles a launch and nothing else, so a family whose words move needs no cut moved; when a range outgrows the others,
move its cut and rebuild (the units' roots and capi/split/front/x_prep/seam_launch.mojo read the cuts from here)."""

#: one code address an op word, 0 .. DEVICE_LAUNCH_WORDS - 1 (core/host_stage_ranges.mojo HOST_STAGE_WORDS's room;
#: x_prep/launch.mojo holds the table to it)
comptime DEVICE_LAUNCH_WORDS = 2048

#: threads a block of the generic launch (x_prep/launch.mojo; x_prep/device.mojo's own routes use the same)
comptime DEVICE_LAUNCH_BLOCK = 128

#: the first op word of each range after the first. As the words stood on 2026-12-27:
#: below 609 the base family, the preprocessing, second-family, marker and count-data kinds, the statistics' tests,
#: measures and k-sample tests (unit launchbase);
#: 609 = SK_DIST, the one-sample rows of the laws, six kernels a continuous law, in five ranges of the law codes of
#: core/special_tails_eval.mojo: 0 .. 30 norm .. gamma, the seven first laws on whole numbers and core/contin_d64.mojo's first
#: eighteen (launchrows); 31 .. 48 its other eighteen (launchrowsmore); 49 .. 76 and 77 .. 104 core/contin_laws.mojo's 56 maps
#: (launchlaws, launchlawsmore); 105 .. 129 the further laws on whole numbers and the laws whose tails are an integral
#: (launchlawslast);
#: 739 = SF_BASE, the fits, FunctionTransformer's special functions and the first part of the summary rows (launchfits);
#: 984 the rest of the summary rows (launchsums);
#: 1290 the last summary rows, SX_PLACE and the censored likelihood's rows, one kernel a continuous law (launchcensored: the
#: cut stands a few words below SX_PLACE, which is the table's end less ST_DIST_COUNT + 1)
comptime DEVICE_LAUNCH_CUT_ROWS = 609
comptime DEVICE_LAUNCH_CUT_ROWS_MORE = 640
comptime DEVICE_LAUNCH_CUT_LAWS = 658
comptime DEVICE_LAUNCH_CUT_LAWS_MORE = 686
comptime DEVICE_LAUNCH_CUT_LAWS_LAST = 714
comptime DEVICE_LAUNCH_CUT_FITS = 739
comptime DEVICE_LAUNCH_CUT_SUMS = 984
comptime DEVICE_LAUNCH_CUT_CENSORED = 1290
