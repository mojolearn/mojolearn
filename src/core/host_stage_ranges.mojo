# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH UNIT OF A SPLIT LIBRARY HOLDS A PREP PROGRAM'S HOST STAGE (lane w860, 2026-12-25). The host stage of an op word is one
compiled function (x_prep/host/stages.mojo `host_stage`); a stack unit holds those of one range of words. A leaf: words only.

WHY RANGES. The compiler holds every instance of a unit in one module, and an instance unrolls its family's whole dispatch: the
1,212 stages of round r40 took 56 GiB in the prep unit, about 64 MiB each below op word 500 and 37 above. Seven ranges of 109 to
236 stages are expected near 7 to 9 GiB each. A cut is any op word: it decides which unit compiles a stage and nothing else, so
a family whose words move needs no cut moved; when a range outgrows the others, move its cut and rebuild."""

#: one code address an op word, 0 .. HOST_STAGE_WORDS - 1 (room: the table's last word was 1,427 at round r40;
#: x_prep/host/stages.mojo holds the table to it)
comptime HOST_STAGE_WORDS = 2048

#: the first op word of each range after the first
comptime HOST_STAGE_CUT_MAP = 115
comptime HOST_STAGE_CUT_CELLS = 280
comptime HOST_STAGE_CUT_TESTS = 500
comptime HOST_STAGE_CUT_FITS = 739
comptime HOST_STAGE_CUT_SUMS = 984
comptime HOST_STAGE_CUT_LAST = 1194

#: a stage: (its units, the arena's address, the address of its words q); it returns when every unit ran
comptime HostStageCall = def(Int, Int, Int) thin abi("C") -> NoneType
