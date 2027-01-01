# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SUMMARIES' COMPUTE CODES (out of core/stats_dist_eval.mojo unchanged, lane w1434, 2027-01-01; that file's module note says what
they are): a leaf, for a file that names a summary and runs none (core/dist_law_run.mojo writes a step of one). core/stats_dist_eval.mojo
compiles every law's moments."""

#: the compute codes are DK_STRIDE d + k
comptime DK_STRIDE = 16
comptime DK_MEAN = 0
comptime DK_VAR = 1
comptime DK_STD = 2
comptime DK_SKEW = 3
comptime DK_KURT = 4
comptime DK_MOMENT = 5
comptime DK_ENTROPY = 6
comptime DK_EXPECT = 7
comptime DK_QUANTILE = 8
comptime DK_RVS = 9
#: expect of x^2 and of log x (DK_EXPECT is x's), in the order of the schema's words 'square' and 'log'
comptime DK_EXPECT_SQUARE = 10
comptime DK_EXPECT_LOG = 11
comptime DK_COUNT = 12
