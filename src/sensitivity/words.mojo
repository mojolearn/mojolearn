# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE SENSITIVITY FAMILY, a leaf: a problem's table, the steps' numbers and the kinds of its distributions.

A PROBLEM is a table of float64 numbers, SP_WIDTH a variable: the four numbers of its bounds, its distribution's number and its
group's. The groups are numbered from 0 in the order they first appear; without groups each variable is its own.

  unif       low, high                     logunif    low, high, both above 0
  triang     low, high, the peak as a share of the way from low to high
  norm       mean, standard deviation      lognorm    the same of the logarithm
  truncnorm  low, high, mean, standard deviation
In the words the steps read, logunif's other two are the logarithm of low and that of high less it: taken once, not by every number."""
from std.sys import is_defined

comptime SP_WIDTH = 6
comptime SP_DIST = 4
comptime SP_GROUP = 5

comptime SD_UNIF = 0
comptime SD_LOGUNIF = 1
comptime SD_TRIANG = 2
comptime SD_NORM = 3
comptime SD_TRUNCNORM = 4
comptime SD_LOGNORM = 5
comptime SD_KINDS = 6

#: the numbers of a sum that one unit adds, in order; the sums of the blocks are then added in order by one unit a sum
comptime SENS_BLOCK = 1024
#: the points at which analyze.delta compares two densities
comptime SENS_GRID = 100
#: OWED A/B (lane w1441; w1357 20): -D MOJOLEARN_SENSITIVITY_FAST_SUMS_KEPT, default off. A set grown from one trajectory keeps each
#: trajectory's sum of distances, so one taken adds n numbers where the default adds again the n times k of all taken before.
#: It holds n words a set, as much again as the distances, up to SENS_SUMS_MOST words; above that, none. The same words;
#: nothing was run
comptime SENS_SUMS_KEPT = is_defined["MOJOLEARN_SENSITIVITY_FAST_SUMS_KEPT"]()
comptime SENS_SUMS_MOST = 134217728

# ---- the steps (sensitivity/cells.mojo and the cells_*.mojo beside it), and the numbers `p` of each: whole numbers as they are, others as
# float64 words
comptime SC_SCALE = 0  # KIND the distribution; the variables
comptime SC_ARRANGE = 1  # the variables, the groups, the rows of a point, 1 with the second order's
comptime SC_ORDER = 2  # the groups, the stream's key
comptime SC_WALK = 3  # the variables, the groups, the levels, the keys of the starts and of the directions
comptime SC_DISTANCE = 4  # the trajectories, a trajectory's points, the variables
comptime SC_SPREAD = 5  # the trajectories, those taken, and (SENS_SUMS_KEPT) the sums a set keeps behind the members: the trajectories, or 0
comptime SC_COMBINE = 6  # the same, the choices, a unit's choices
comptime SC_BEST = 7  # the sets, those taken, from a set to the next
comptime SC_ASCEND = 8  # those taken
comptime SC_ROWS = 9  # a trajectory's numbers
comptime SC_CURVE = 10  # a curve's points, the variables, omega, the most of the other frequencies, the stream's key
comptime SC_STEPPED = 11  # the variables, delta
comptime SC_CORNER = 12  # the runs before their mirror, the variables
comptime SC_DRAWN = 13  # KIND 0 numbers, 1 their sizes, 2 squares about b; the lines, a line's numbers, its blocks, the draws, the key
comptime SC_FOLD = 14  # the blocks
comptime SC_OVER = 15  # the divisor
comptime SC_TAKE = 16  # the first place, from a place to the next; KIND 1: from a run to the next, the numbers of a run
comptime SC_TURN = 17  # the rows, the columns
comptime SC_CONF = 18  # the draws, the first place, from an index to the next, from a draw to the next, the normal quantile
comptime SC_LESS = 19  # a line's numbers
comptime SC_BESIDE = 20  # the numbers
comptime SC_SOBOL_TERM = 21  # the points, the rows of a point, the groups
comptime SC_SOBOL_INDEX = 22  # the points, the groups, the lines, the indices
comptime SC_PAIRS = 23  # the groups
comptime SC_EFFECT = 24  # KIND 0 over the step given, 1 over the step the variable makes; the variables, the groups, the trajectories, the step
comptime SC_LONE = 25  # the variables
comptime SC_ROOT = 26  # the divisor
comptime SC_SLOPE = 27  # the points, the variables, 1 where a holds the slopes
comptime SC_DGSM = 28  # the points, the variables, the lines
comptime SC_DGSM_STD = 29  # the points, the variables
comptime SC_CONTRAST = 30  # the rows, the variables, the blocks, the columns
comptime SC_TWIDDLE = 31  # a curve's points
comptime SC_WAVE = 32  # the points, the curves, omega, the low frequencies, the harmonics, the blocks, the draws, the key
comptime SC_WAVE_INDEX = 33  # KIND 0 S1, 1 ST, 2 rbd_fast's S1; the points, the low frequencies, the harmonics
comptime SC_KEYS = 34  # the points, the variables, the first draw, the draws, the key
comptime SC_PLACES = 35  # the points
comptime SC_MERGE = 36  # the points, the width of the runs
comptime SC_ALONG = 37  # KIND 0 ascending, 1 up by the even places and down by the odd ones; as SC_KEYS
comptime SC_WAVE_PULL = 38  # the points, the harmonics; d1 is read: SC_TWIDDLE's numbers
comptime SC_BACK = 39  # KIND 0 from the order ascending, 1 from up and down; the points
comptime SC_ACROSS = 40  # the points, the lines
comptime SC_EXTREME = 41  # KIND 0 the least, 1 the largest; the numbers
comptime SC_PUT = 42  # the first place
comptime SC_DENSITY = 43  # the points, the blocks, the first draw, the draws, the key
comptime SC_DENSITY_OF = 44  # the points, the first draw
comptime SC_CLASS = 45  # the points, the classes
comptime SC_CLASS_GAP = 46  # KIND 0 its size, 1 with its sign; the points, the classes, the variables, where the grid's ends stand
comptime SC_DELTA = 47  # the classes, the variables, the first draw, where the grid's ends stand in b
comptime SC_FIRST = 48  # the points, the classes, the variables, the first draw
comptime SC_UNBIAS = 49  # the draws, the variables
comptime SC_EDGE = 50  # the points, the variables, the classes
comptime SC_RANKED = 51  # the points
comptime SC_WITHIN = 52  # the points, the variables, the classes
comptime SC_COUNT = 53  # the points, the classes, the blocks
comptime SC_GAP = 54  # the same
comptime SC_LARGEST = 55  # the blocks
comptime SC_SUMMARY = 56  # KIND 0 minimum, 1 mean, 2 median, 3 maximum, 4 CV, 5 the deviation; the classes
comptime SC_SCALED = 57  # the trajectories, where Y's deviation stands in b

# ---- the steps of the gradient of analyze.delta (sensitivity/cells_pull.mojo). THE POINTS' WORDS are SC_KEYS': the points, the
# variables, the first draw, the draws, the key
comptime SC_PULL_FIRST = 60
comptime SC_PULL_SIGN = 60  # the points, the classes, the variables, the first draw, the draws, where the grid's ends stand in b
comptime SC_PULL_SHARED = 61  # the classes, the variables
comptime SC_PULL_BUMP = 62  # KIND 0 a class's points: the points, the classes, where the ends stand in a; 1 all of a draw's: the points' words, where they stand in c; then, of both, each grid point's share of the way
comptime SC_PULL_CLASS = 63  # the points, the classes
comptime SC_PULL_WHOLE = 64  # the points, the first draw
comptime SC_PULL_STEP = 65  # the points, the classes, where the ends stand in c
comptime SC_PULL_VALUE = 66  # KIND 0 a class's points: the points, the classes; 1 all of a draw's: the points' words
comptime SC_PULL_MEANS = 67  # the points, the classes, the draws, the variables, the first line of the sample itself
comptime SC_PULL_MEANS_AT = 68  # the points, the classes, the first line of the sample itself
comptime SC_PULL_ACROSS = 69  # the points, the variables, 1 where b holds a second part
comptime SC_PULL_POINTS = 70  # the points' words
comptime SC_PULL_GATHER = 71  # the points, the draws of a part, 1 for the first part
comptime SC_PULL_SIDES = 72  # the classes' words, the draws, the lines
comptime SC_PULL_ADD = 73  # 1 for the first part
comptime SC_PULL_TIED = 74  # the points
comptime SC_PULL_END = 75  # none

# ---- the steps of analyze.hdmr (sensitivity/cells_hdmr.mojo). THE FIT'S WORDS, HW_*
comptime SC_HDMR_FIRST = 80
comptime SC_HD_RANGE = 80  # the points, the variables, the blocks
comptime SC_HD_RANGE_JOIN = 81  # the blocks
comptime SC_HD_BASIS = 82  # the variables, the intervals
comptime SC_HD_KEYS = 83  # the points, the first draw, the key
comptime SC_HD_VALUES = 84  # the points, the rows of a draw
comptime SC_HD_GRAM = 85  # KIND the order; the fit's words
comptime SC_HD_FACTOR = 86  # the size of a system, the penalty
comptime SC_HD_SIDE = 87  # KIND the order; the fit's words, HW_OWN 1 where every term has a line of its own in c
comptime SC_HD_SOLVE = 88  # the size of a system
comptime SC_HD_TERM = 89  # KIND the order; the fit's words
comptime SC_HD_REST = 90  # KIND 0 b less the terms' sum, 1 b and their sum, 2 their sum alone; the rows, the terms, the first, the terms in all
comptime SC_HD_LINES = 91  # the rows, the terms
comptime SC_HD_INDEX = 92  # the rows, the terms, the variables, the ends of the first and the second order
comptime SC_HD_TEST = 93  # the rows, the terms, the ends of the first and the second order, for each order a system's size and the least F
comptime SC_HD_MEAN = 94  # KIND 0 the mean, 1 the sum, 2 the sum of counts as an int64 word; the draws, the numbers of one
comptime SC_HD_WEIGHT = 95  # as SC_HD_INDEX, then the draws
comptime SC_HD_PULL = 96  # the rows, the terms
comptime SC_HD_PULL_SHARED = 97  # KIND 0 what every term takes, 1 what Y itself does; the rows, the terms
comptime SC_HD_MOVE = 98  # KIND 0 b is added to every term, 1 taken from it; the rows, the terms of the order, the first, the terms in all
comptime SC_HD_PUT = 99  # the points, the rows of a draw

# ---- the steps of its gradient in X and of its emulator (sensitivity/cells_hdmr_points.mojo)
comptime SC_HD_POINTS_FIRST = 100
comptime SC_HD_BASIS_SLOPE = 100  # as SC_HD_BASIS, then where the slopes begin
comptime SC_HD_LEFT = 101  # KIND the order; the rows, its terms, the terms in all, the first, the half (0 a term's own line of a, 1 the draw's)
comptime SC_HD_SLOPE = 102  # KIND the order; the fit's words, then HW_FRESH and HW_SECOND
comptime SC_HD_ENDS = 103  # the points, the variables, the blocks
comptime SC_HD_ENDS_GIVE = 104  # the variables
comptime SC_HD_EMULATE = 105  # the variables, a variable's basis functions, the orders
comptime SC_HD_EMULATE_SLOPE = 106  # the same, then the points
comptime SC_HD_EM_POINTS = 107  # the variables
comptime SC_HD_EM_PULL = 108  # as SC_HD_EMULATE_SLOPE, then the blocks
comptime SC_HD_EM_JOIN = 109  # the variables

# ---- the steps of the identifiability of a model's parameters (sensitivity/cells_identify.mojo, cells_profile.mojo)
comptime SC_ID_FIRST = 120
comptime SC_ID_WHITEN = 120  # the parameters, the places after them, the numbers of sigma (0, 1 or one a row), 1 with a scale
comptime SC_ID_GRAM = 121  # KIND 0 the matrix alone, 1 with J'r and r'r; the rows, the parameters, the blocks
comptime SC_ID_MIRROR = 122  # the parameters
comptime SC_ID_LEAF = 123  # the rows, the parameters, the rows of a leaf, where the triangles begin
comptime SC_ID_JOIN = 124  # the parameters, the triangles, where they stand, where the joined ones go
comptime SC_ID_SINGULAR = 125  # the parameters, rtol, where the triangle stands
comptime SC_ID_COVARIANCE = 126  # KIND 0 of sums, their lower triangle, 1 of a matrix given; the parameters, rtol squared
comptime SC_ID_AXES = 127  # the parameters, rtol squared, the quantile of the region
comptime SC_ID_BESIDE = 128  # KIND 0 a - p b, 1 a + p b; the factor
#: -1 as an int64 word: no rank, no partner, no finite number to start a search from
comptime ID_NO_WHOLE = UInt64(0xFFFFFFFFFFFFFFFF)

# ---- the re-optimizations of a profile, PW_*'s words
comptime SC_PL_FIRST = 140
comptime SC_PL_GRID = 140
comptime SC_PL_PROPOSE = 141  # KIND PL_*
comptime SC_PL_JUDGE = 142
comptime SC_PL_LEFT = 143  # a block of the problems a unit
comptime SC_PL_RISE = 144
comptime SC_PL_SLOPE = 145
comptime SC_PL_POINT = 146
comptime SC_PL_STATUS = 147
comptime SC_PL_END = 148  # KIND 0 the lower, 1 the upper end
comptime SC_PL_REPORT = 149

#: the words of a profile's steps: the variables, the profiled ones, the points of each, the values of the program, the tolerance, the rise
#: that ends an interval, 1 where the residuals' variance is known, the share of x a grid reaches (0: as far as the curvature says), then the
#: numbers of the profiled variables
comptime PW_D = 0
comptime PW_K = 1
comptime PW_G = 2
comptime PW_M = 3
comptime PW_TOL = 4
comptime PW_RISE = 5
comptime PW_KNOWN = 6
comptime PW_REACH = 7
comptime PW_WHICH = 8

#: what a problem's next point is: by the slope of the optimum in the held number; x itself; a damped step; its neighbour's numbers
comptime PL_ALONG = 0
comptime PL_PLAIN = 1
comptime PL_STEP = 2
comptime PL_BESIDE = 3

#: why a problem stopped: it has not; the gradient, the step or the fall is within the tolerance; no start of it has finite numbers
comptime PS_RUNS = 0
comptime PS_GRADIENT = 1
comptime PS_STEP = 2
comptime PS_FALL = 3
comptime PS_NONE = 4


@always_inline
def id_lines(d: Int) -> Int:
    """The numbers of a problem's normal equations: J'J, J'r and r'r."""
    return d * d + d + 1


@always_inline
def pl_state(d: Int) -> Int:
    """A problem's words: its sums, its point, a matrix and a step of its own, then PL_DAMP .. PL_WHY."""
    return id_lines(d) + d + d * d + d + 4


@always_inline
def id_answers(d: Int) -> Int:
    """What SC_ID_COVARIANCE answers: the covariance, the correlation, the standard errors, the shares and the rank, an int64 word."""
    return 2 * d * d + 2 * d + 1


#: the fit's words: the points, the variables, a variable's basis functions, the rows of a draw, a system's size, the systems of a draw,
#: the blocks of a sum; 1 where every term has a line of its own; where the order's first term stands, and the terms in all
comptime HW_N = 0
comptime HW_D = 1
comptime HW_BASIS = 2
comptime HW_ROWS = 3
comptime HW_SIZE = 4
comptime HW_SYSTEMS = 5
comptime HW_BLOCKS = 6
comptime HW_OWN = 7
comptime HW_FIRST = 8
comptime HW_TERMS = 9
#: of SC_HD_SLOPE: 1 for the first order that writes, and where the second half of the coefficients begins
comptime HW_FRESH = 10
comptime HW_SECOND = 11
#: the lines of a draw that are summed for its indices: HL_OF_TERM a term (the term, its square, and it times Y and times the sum of all),
#: then that sum, the square of Y and Y
comptime HL_OF_TERM = 4
comptime HL_OF_DRAW = 3


@always_inline
def sens_pair(groups: Int, q: Int, mut first: Int, mut second: Int):
    """Pair q of the groups: (0, 1), (0, 2), .., (1, 2), .."""
    var left = q
    first = 0
    while left >= groups - 1 - first:  # the pairs of the groups before
        left -= groups - 1 - first
        first += 1
    second = first + 1 + left


@always_inline
def sens_blocks(n: Int) -> Int:
    """The blocks of a sum of n numbers."""
    return max((n + SENS_BLOCK - 1) // SENS_BLOCK, 1)


@always_inline
def wave_lines(low: Int, harmonics: Int) -> Int:
    """The sums of a curve: two a frequency, then of the numbers, of their squares and of the numbers with alternating signs."""
    return 2 * (low + harmonics) + 3
