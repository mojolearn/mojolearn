# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS' NUMBERS AND THE CORNERED LAWS' COUNTS (out of core/dist_law_cells.mojo unchanged, lane w1434, 2027-01-01). A file that
writes a list of steps (core/dist_law_run.mojo, core/dist_law_make.mojo, and with them pce/ and sampling/, whose lists the laws' own
unit runs) names a cell by its number here; core/dist_law_cells.mojo holds the cells' bodies and compiles every law's moments. A
leaf: no law's body, no cell's. No state."""
from core.contin_d64 import CONT_LAPLACE, CONT_LOGLAPLACE, CONT_TRIANG
from core.quantile_nodes import QUANTILE_HIGH, QUANTILE_LOW
from core.law_codes import (
    LAW_CRYSTALBALL, LAW_DGAMMA, LAW_DWEIBULL, LAW_GENNORM, LAW_INTEGRAL_FIRST, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO,
    LAW_LAPLACE_ASYMMETRIC, LAW_TRAPEZOID, ST_LAWS_LAST, ST_MORE,
)

#: the nodes of a piece of a mean's integral (core/quantile_nodes.mojo `quantile_node`)
comptime LAW_NODES = QUANTILE_LOW + QUANTILE_HIGH + 1
#: the sum of a block of a long sum
comptime LAW_SUM_BLOCK = 4096

# ---- the cells
comptime DLC_PUT = 0
comptime DLC_WORDS = 1
comptime DLC_ACROSS = 2
#: + a transformation's code (dist_law_words DLO_*)
comptime DLC_POINT = 10
comptime DLC_TAILS = 20
comptime DLC_LOGS = 30
comptime DLC_DENSITY = 40
comptime DLC_BACK = 50
comptime DLC_FORTH = 60
comptime DLC_BETWEEN = 70
comptime DLC_LOG_BETWEEN = 71
comptime DLC_TO_LOGS = 72
comptime DLC_EXP = 73
comptime DLC_MIX = 74
comptime DLC_LOG_MIX = 75
comptime DLC_ENDS = 76
comptime DLC_PAIR = 77
comptime DLC_LOG_PAIR = 78
comptime DLC_PICK = 79
comptime DLC_SEARCH = 80
comptime DLC_MIDDLE = 81
comptime DLC_HALVE = 82
comptime DLC_AT_ENDS = 83
comptime DLC_SORT = 84
comptime DLC_NODE = 85
comptime DLC_POWERS = 86
comptime DLC_SURPRISE = 87
comptime DLC_REDUCE = 88
comptime DLC_ABOUT = 89
comptime DLC_UPRIGHT = 90
comptime DLC_SIGNED = 91
comptime DLC_STANDARD = 92
comptime DLC_ROOT = 93
comptime DLC_PLUS = 94
comptime DLC_LOG = 95
comptime DLC_MERGE = 96
comptime DLC_RISING = 97
comptime DLC_UNIFORM = 98
comptime DLC_CHOOSE = 99
comptime DLC_HIST_TAILS = 100
comptime DLC_POINTS_TAILS = 101
comptime DLC_HIST_DENSITY = 102
comptime DLC_POINTS_MASS = 103
comptime DLC_HIST_QUANTILE = 104
comptime DLC_POINTS_QUANTILE = 105
comptime DLC_HIST_BUILD = 106
comptime DLC_POINTS_PLACE = 107
comptime DLC_POINTS_SUM = 108
comptime DLC_MASS = 109
comptime DLC_GRID = 110
comptime DLC_PEAK = 111
comptime DLC_HIST_MOMENT = 112
comptime DLC_POINTS_MOMENT = 113
comptime DLC_HIST_ENTROPY = 114
comptime DLC_POINTS_ENTROPY = 115
comptime DLC_HIST_EXPECT = 116
comptime DLC_POINTS_EXPECT = 117
comptime DLC_COUNT_UP = 118
comptime DLC_BLOCKS = 119
comptime DLC_FOLD = 120
comptime DLC_ATOM = 121
comptime DLC_NEXT_END = 122
comptime DLC_BINOM_MODE = 123
comptime DLC_AT_SCALE = 124
comptime DLC_INSIDE = 125
comptime DLC_NO_MASS = 126
#: a censored value as a row (low, high), and the numbers or rows of a block that a refusal is told by (lane w1280: a call whose
#: arrays lie on the device; core/censored_rows.mojo does the same over host memory)
comptime DLC_ROW = 127
comptime DLC_BREAKS = 128
#: each probability for the quantile of its smaller tail alone (`DLC_PICK` reads the one that was asked)
comptime DLC_SIDES = 129
#: how a value becomes a row: known; known to lie below it; above it; above, or below, it where its flag is set, else known; the
#: value and the other array's are the two ends; a row already. The last: a count as the int64 it is
comptime ROW_KNOWN = 0
comptime ROW_BELOW = 1
comptime ROW_ABOVE = 2
comptime ROW_FLAG_ABOVE = 3
comptime ROW_FLAG_BELOW = 4
comptime ROW_ENDS = 5
comptime ROW_ITSELF = 6
comptime ROW_COUNT = 7
#: what is counted: of numbers, a NaN, one that is not finite, one outside [0, 1]; of rows, a NaN, both ends infinite, the first above
#: the second, two ends that differ; of numbers again, one below 0, one above 0, and the logarithm of a mass whose exponential is
#: about to leave the float64 range (below -600)
comptime BREAKS_NAN = 0
comptime BREAKS_INFINITE = 1
comptime BREAKS_OUTSIDE = 2
comptime BREAKS_ROW_NAN = 3
comptime BREAKS_ROW_INFINITE = 4
comptime BREAKS_ROW_TURNED = 5
comptime BREAKS_ROW_CENSORED = 6
comptime BREAKS_NEGATIVE = 7
comptime BREAKS_POSITIVE = 8
comptime BREAKS_FAR = 9
#: + a row of `corner_law`
comptime DLC_CORNER = 130
comptime CORNER_LAWS = 12
comptime DLC_COUNT = DLC_CORNER + CORNER_LAWS


def corner_law(k: Int) -> Int:
    """(compile time, or once per call) The k-th continuous law whose density has a cusp or a jump inside its support."""
    if k == 0:
        return ST_MORE + LAW_CRYSTALBALL
    if k == 1:
        return ST_MORE + LAW_LAPLACE_ASYMMETRIC
    if k == 2:
        return ST_MORE + LAW_TRAPEZOID
    if k == 3:
        return ST_MORE + CONT_TRIANG
    if k == 4:
        return ST_MORE + CONT_LAPLACE
    if k == 5:
        return ST_MORE + CONT_LOGLAPLACE
    if k == 6:
        return ST_MORE + LAW_DGAMMA
    if k == 7:
        return ST_MORE + LAW_DWEIBULL
    if k == 8:
        return ST_MORE + LAW_GENNORM
    if k == 9:
        return IRWINHALL_CODE
    if k == 10:
        return KSONE_CODE
    return KSTWO_CODE


# THE LAWS OF PIECES (lane w816). irwinhall, ksone and kstwo are polynomials between the multiples of a step that depends on their n,
# so their corners stand at numbers and not at probabilities. At a corner of the ORDER p the distribution function's p-th derivative
# is the first that jumps: irwinhall's order is n at every whole number, ksone's is j at j / n, kstwo's (the interval of j values
# whose bounds meet, or a bound that passes 0) j at j / (2 n) for an odd j and j / 2 for an even one. The corners up to the order
# PIECES_ORDER are taken; the rule of the nodes does not see one of a higher order. A law has the same number of words whatever its
# n: a corner that is not there stands at the upper end, where a piece has no width.
comptime PIECES_ORDER = 10
comptime IRWINHALL_CODE = ST_LAWS_LAST + LAW_IRWINHALL - LAW_INTEGRAL_FIRST
comptime KSONE_CODE = ST_LAWS_LAST + LAW_KSONE - LAW_INTEGRAL_FIRST
comptime KSTWO_CODE = ST_LAWS_LAST + LAW_KSTWO - LAW_INTEGRAL_FIRST


def corner_placed(dist: Int) -> Bool:
    """The law's corners are numbers (core/dist_law_cells.mojo `piece_corner`), not probabilities (compile time, or once per call)."""
    return dist == IRWINHALL_CODE or dist == KSONE_CODE or dist == KSTWO_CODE


def corner_count(dist: Int) -> Int:
    """The places inside the support of the law `dist` where its density has a cusp or a jump (once per call)."""
    if dist == IRWINHALL_CODE:
        return PIECES_ORDER - 1
    if dist == KSONE_CODE:
        return PIECES_ORDER
    if dist == KSTWO_CODE:
        return PIECES_ORDER - 1 + PIECES_ORDER // 2
    return 2 if dist == ST_MORE + LAW_TRAPEZOID else (1 if corner_row(dist) >= 0 else 0)


def corner_row(dist: Int) -> Int:
    """The law's row of `corner_law`, -1 for none (once per call)."""
    for k in range(CORNER_LAWS):  # small-loop(the table's rows)
        if corner_law(k) == dist:
            return k
    return -1
