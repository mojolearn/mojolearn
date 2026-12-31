# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF scipy.optimize.elementwise's FUNCTIONS (lane w1235): what an element holds between two launches. No import,
no state.

AN ELEMENT'S INPUTS are its own words of the arrays that broadcast, one behind another: the solver's own arrays
(`ew_own`), then one word for each input of the program after x.

    EW_ROOT             xl, xr
    EW_MINIMUM          xl, xm, xr
    EW_BRACKET_ROOT     xl0, xr0, xmin, xmax, factor
    EW_BRACKET_MINIMUM  xm0, xl0, xr0, xmin, xmax, factor

An array of a bracket search that the caller did not give has its bit clear in the call's `given` word, and its word is
not read.

ITS STATE is EW_WORDS float words and IE_LEN ints. Word SE_ASK is the abscissa the element asks the function at next."""

comptime EW_ROOT = 0
comptime EW_MINIMUM = 1
comptime EW_BRACKET_ROOT = 2
comptime EW_BRACKET_MINIMUM = 3

# ---- the inputs of a bracket search
comptime BI_XL0 = 0      # EW_BRACKET_ROOT
comptime BI_XR0 = 1
comptime BI_XMIN = 2
comptime BI_XMAX = 3
comptime BI_FACTOR = 4
comptime MI_XM0 = 0      # EW_BRACKET_MINIMUM
comptime MI_XL0 = 1
comptime MI_XR0 = 2
comptime MI_XMIN = 3
comptime MI_XMAX = 4
comptime MI_FACTOR = 5

# ---- the call's tolerances
comptime ET_XATOL = 0
comptime ET_XRTOL = 1
comptime ET_FATOL = 2
comptime ET_FRTOL = 3
comptime ET_LEN = 4

# ---- the float words
comptime SE_ASK = 0
comptime SE_X1 = 1       # the three points of Chandrupatla's methods and the values there; a bracket search's xl, xm, xr
comptime SE_F1 = 2
comptime SE_X2 = 3
comptime SE_F2 = 4
comptime SE_X3 = 5
comptime SE_F3 = 6
comptime SE_BEST = 7     # EW_ROOT: the end of the bracket with the smaller |f|, and f there
comptime SE_BEST_F = 8
comptime SE_FLOOR = 9    # EW_ROOT: fatol + frtol min(|f(xl)|, |f(xr)|)
comptime SE_Q0 = 7       # EW_MINIMUM: the parabola's minimum of the step before
comptime SE_FIXED = 7    # EW_BRACKET_MINIMUM: the end the steps are counted from
comptime SE_STEP = 8
comptime SE_LIMIT = 9
comptime SE_GROWTH = 10
comptime SE_SIDE = 1     # EW_BRACKET_ROOT: the leftward search, then the rightward one, SS_LEN words each, then the factor
comptime SS_X = 0        # its moving end and the value there, then those of the step before
comptime SS_F = 1
comptime SS_LAST = 2
comptime SS_LAST_F = 3
comptime SS_FIXED = 4
comptime SS_LIMIT = 5
comptime SS_STEP = 6
comptime SS_LEN = 7
comptime SE_FACTOR = SE_SIDE + 2 * SS_LEN
comptime EW_WORDS = SE_FACTOR + 1

# ---- the ints
comptime IE_STATE = 0    # EW_GOES, or how the element ended: scipy's status
comptime IE_NIT = 1
comptime IE_NFEV = 2
comptime IE_PHASE = 3    # the first abscissas already asked
comptime IE_LIMITED = 4  # EW_BRACKET_MINIMUM: there is a limit in the direction of the search
comptime IE_TURN = 4     # EW_BRACKET_ROOT: the side that asked
comptime IE_SIDE = 5     # EW_BRACKET_ROOT: each side's state, then each side's iterations
comptime IE_SIDE_NIT = 7
comptime IE_LEN = 9

comptime EW_DONE = 0
comptime EW_GOES = 1
comptime EW_OTHER = 2          # EW_BRACKET_ROOT: the other side found the bracket
comptime EW_NO_FACTOR = 3      # a factor that is not above 1: the call is refused
comptime EW_NO_SIGN = -1       # the bracket is not one, or a search came to its limit
comptime EW_NO_END = -2        # maxiter
comptime EW_NOT_FINITE = -3
comptime EW_NOT_ORDERED = -5   # a bracket search's first points

#: The evaluations of one element in one launch. An element that ended is held; how many launches the others take changes
#: no word of any.
comptime EW_TURNS = 16

# ---- the geometry of the arrays that broadcast: the answer's rank and its 8 extents, then 8 strides an array, 0 where it repeats
comptime EG_AXES = 8
comptime EG_HEAD = 1 + EG_AXES


@always_inline
def ew_own(kind: Int) -> Int:
    """The solver's own arrays."""
    if kind == EW_ROOT:
        return 2
    if kind == EW_MINIMUM:
        return 3
    return 5 if kind == EW_BRACKET_ROOT else 6


@always_inline
def ew_points(kind: Int) -> Int:
    """The abscissas of a bracket."""
    return 2 if kind == EW_ROOT or kind == EW_BRACKET_ROOT else 3


@always_inline
def ew_finds(kind: Int) -> Bool:
    """Whether the function answers x and f(x) beside the bracket."""
    return kind == EW_ROOT or kind == EW_MINIMUM
