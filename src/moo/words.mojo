# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.moo, a leaf: the launches' codes with the integers each reads (QuadArgs i0 ..), the scores of a member, the settings
of a population step. No state.

Every array of a call is a part of one run of 64-bit words (optimize/word_column.mojo); an integer named "the rows" below is the place where a
part begins. Numbers are float64 words, places and ranks whole ones.

THE SCORES of a member are three words: how far it breaks the constraints (0: not at all), its rank, and the number that parts members of one
rank, the larger the better: the crowding distance; for the reference directions minus the turn in which a member is taken; of SPEA2 the rank is
the raw fitness, a whole number, and the other minus the density, which is below 1; of R-NSGA-II minus the preference distance."""

comptime MOO_UNSET = UInt64(0xFFFFFFFFFFFFFFFF)
#: the numbers one unit adds up, in order; the sums of the runs are then added in order by one unit a column
comptime MOO_RUN = 256

comptime MS_BROKEN = 0
comptime MS_RANK = 1
comptime MS_WORTH = 2
comptime MS_LEN = 3

# ---- sorting (moo/sort_cells.mojo)
comptime MC_FILL = 0       # i0 to, i1 the word
comptime MC_RANK = 1       # i0 members, i1 objectives, i2 a row's numbers, i3 rows, i4 scores (-1: none), i5 ranks so far, i6 new ones, i7 the round
comptime MC_TALLY = 2      # i0 ranks, i1 members, i2 to: two words a run
comptime MC_TALLIED = 3    # i0 the runs' words, i1 runs, i2 to: the members without a rank, the ranks
comptime MC_CROWD = 4      # i0 .. i3 as MC_RANK, i4 ranks (-1: one front), i5 to, i6 from a member to the next, i7 twins count once; KIND 1: the rank behind it too
comptime MC_PLACE = 5      # i0 members, i1 scores, i2 order, i3 how many are kept
comptime MC_GATHER = 6     # i0 from, i1 to, i2 order, i3 a row's numbers
comptime MC_BROKEN = 7     # i0 rows, i1 a row's numbers, i2 objectives, i3 scores, i4 the first member
comptime MC_TAKE = 8       # i0 from, i1 a row's numbers, i2 the first taken, i3 those taken, i4 to
comptime MC_MASK = 9       # i0 .. i3 as MC_RANK, i4 to, i5 twins are left out, i6 1 where the largest is sought
comptime MC_CROWD_ENDS = 10  # i0 .. i3 as MC_RANK, i4 ranks (-1), i5 to: four places an objective of a member, i6 twins count once
comptime MC_CROWD_PULL = 11  # i0 members, i1 objectives, i2 rows, i3 MC_CROWD_ENDS' places, i4 the gradient given, i5 to
# ---- sums
comptime MC_FOLD = 12      # i0 from, i1 from a row to the next, i2 rows, i3 to: a run a column
comptime MC_FOLDED = 13    # i0 the runs' words, i1 runs, i2 to, i3 a number the sum is taken times (-1: 1), i4 the divisor (0: none)
# ---- the volume (moo/volume_cells.mojo)
comptime MC_ARRANGE = 14   # i0 rows as given, i1 n, i2 M, i3 the bounds as given, i4 1 where the largest is sought, i5 to, i6 the first objective, i7 origins
comptime MC_BOUNDS = 15    # i0 M, i1 the bounds, i2 as above, i3 to, i4 the first objective
comptime MC_FACE = 16      # i0 the arranged rows, i1 n, i2 M, i3 their bounds, i4 to
comptime MC_SLAB = 17      # i0 arranged rows, i1 n, i2 M, i3 bounds, i4 faces, i5 to
comptime MC_FACE_PULL = 18 # i0 n, i1 M, i2 origins, i3 faces, i4 the gradient given, i5 1 where the largest is sought, i6 to, i7 arranged rows, i8 bounds
comptime MC_EDGE_PULL = 19 # i0 n, i1 M, i2 faces, i3 to, i4 arranged rows, i5 bounds, i6 1 where the largest is sought
# ---- the indicators (moo/indicator_cells.mojo)
comptime MC_NEAREST = 20   # KIND 1: PLUS; i0 rows from, i1 rows to, i2 their count, i3 M, i4 distances, i5 places, i6 1 where `from` is the front
comptime MC_NEAR_PULL = 21 # i0 rows, i1 the others, i2 M, i3 distances, i4 places, i5 factor, i6 to, i7 rows that look (0: this row looks), i8 as above
comptime MC_GAP = 22       # i0 rows, i1 n, i2 to: three words a row: the next one's place, the distance to it, the place of the one before
comptime MC_ENDS = 23      # i0 rows, i1 n, i2 the front, i3 its count (0: none), i4 gaps, i5 to: ME_*
comptime MC_ASTRAY = 24    # i0 gaps, i1 n, i2 the sums, i3 to: two words a row
comptime MC_SPREAD = 25    # i0 ends, i1 the sums
comptime MC_SPREAD_PULL = 26  # i0 rows, i1 n, i2 gaps, i3 ends, i4 the front, i5 the sums, i6 the gradient given, i7 to
comptime ME_FIRST = 0      # the places of the first and the last row, and of the front's two ends
comptime ME_LAST = 1
comptime ME_LOW = 2
comptime ME_HIGH = 3
comptime ME_TO_LOW = 4     # the distances between them
comptime ME_TO_HIGH = 5
comptime ME_LEN = 6
comptime MU_GAPS = 0       # the sums: of the distances, of how far each is from their mean, of the signs of that; then the spread itself
comptime MU_ASTRAY = 1
comptime MU_SIGNS = 2
comptime MU_SPREAD = 3
comptime MU_LEN = 4
# ---- the scalarizations (moo/scalar_body.mojo), + KIND
comptime MC_SCALAR = 27    # i0 rows, i1 M, i2 weights, i3 point (-1: none), i4 settings, i5 to
comptime MC_SCALAR_PULL = 28  # the same, i6 the gradient given: to: M of the row, M of the weights, M of the point
# ---- a population (moo/evolve_cells.mojo)
comptime MC_SEED = 30      # i0 to, i1 D, i2 the table (D least, D largest), i3 rows given, i4 their count, i5 the seed
# (31: the caller's program at the members, composed/points.mojo's launch since lane w1474)
comptime MC_VARY = 32      # KIND the algorithm; i0 parents, i1 to, i2 scores, i3 table, i4 settings, i5 members, i6 D, i7 generation, i8 neighbours;
                           # of MOEA/D i2 is the directions whose turn it is
# ---- the reference directions (moo/direction_cells.mojo)
comptime MC_DIRECTION = 33 # i0 to, i1 M, i2 partitions, i3 the scaling (-1: none)
comptime MC_CLASS = 34     # i0 members, i1 scores, i2 how many are kept, i3 to
comptime MC_LEAST = 35     # i0 members, i1 rows, i2 a row's numbers, i3 classes (-1: all), i4 to, i5 the first member, i6 1 where `to` holds the least so far
comptime MC_MOST = 36      # i0 members, i1 rows, i2 a row's numbers, i3 classes, i4 scores, i5 M, i6 to: of the first front, then of all that are kept
comptime MC_EXTREME = 37   # i0 members, i1 rows, i2 a row's numbers, i3 classes, i4 ideal, i5 M, i6 to
comptime MC_PLANE = 38     # i0 M, i1 rows, i2 a row's numbers, i3 extremes, i4 ideal, i5 worst, i6 to: the widths
comptime MC_ASSOCIATE = 39 # i0 rows, i1 a row's numbers, i2 M, i3 classes, i4 ideal, i5 widths, i6 directions, i7 their count, i8 to: MN_*, i9 the seed, i10 generation
comptime MC_COUNT = 40     # i0 members, i1 classes, i2 what MC_ASSOCIATE made, i3 to
comptime MC_TURN = 41      # i0 members, i1 classes, i2 as above, i3 counts, i4 scores, i5 the seed, i6 generation
comptime MC_NEIGHBOURS = 42  # i0 directions, i1 their count, i2 M, i3 T, i4 to
comptime MC_REPLACE = 43   # KIND the scalarization; i0 directions, i1 their count, i2 M, i3 members, i4 their objectives, i5 scores, i6 neighbours, i7 T, i8 MC_LEAST_SO_FAR's, i9 settings, i10 whose turn it is
# ---- the boxes (moo/box_body.mojo)
comptime MC_ASCEND = 44    # i0 rows, i1 n, i2 M, i3 the reference point, i4 to
comptime MC_BOX = 45       # i0 rows, i1 n, i2 M, i3 the reference point, i4 the ascending numbers, i5 to, i6 the boxes

comptime MC_KEPT = 46      # i0 ranks, i1 scores: the rank of a member into its scores
comptime MC_DRAW = 47      # i0 to, i1 the seed, i2 generation, i3 the stream's low word
comptime MC_SIDE = 48      # i0 the first row, i1 the rows, i2 D, i3 the units, i4 MooProblem's layout, i5 to: an input of a program behind another
# ---- the turns of MOEA/D (moo/direction_cells.mojo)
comptime MC_MARK = 49      # i0 neighbours, i1 T, i2 a row's words, i3 to: a bit a direction
comptime MC_TURNS = 50     # i0 directions, i1 MC_MARK's, i2 a row's words, i3 draws, i5 turns so far, i6 new ones
comptime MC_ORDER = 51     # i0 directions, i1 turns, i2 to
comptime MC_TURN_SIZE = 52 # i0 directions, i1 turns, i2 to
comptime MC_LEAST_SO_FAR = 53  # i0 the new ones' objectives, i1 a row's numbers, i2 M, i3 ideal, i4 to
# ---- SPEA2 (moo/strength_cells.mojo)
comptime MC_STRENGTH = 54  # i0 members, i1 objectives, i2 a row's numbers, i3 rows, i4 scores (-1: none broken), i5 to
comptime MC_RAW = 55       # the same, i5 strengths, i6 scores
comptime MC_APART = 56     # i0 members, i1 objectives, i2 a row's numbers, i3 rows, i4 to: the square of a distance, a pair; KIND 1: i5 MC_WIDTH's widths
comptime MC_NEARER = 57    # i0 members, i1 MC_APART's, i2 to: each row's others, the nearest first, itself the last
comptime MC_DENSITY = 58   # i0 members, i1 MC_APART's, i2 MC_NEARER's, i3 k, i4 scores
comptime MC_FREE = 59      # i0 members, i1 scores, i2 to: how many no member dominates
comptime MC_THIN = 60      # i0 members, i1 MC_APART's, i2 MC_NEARER's, i3 scores, i4 rounds of leaving, i5 the round
comptime MC_THINNED = 61   # i0 rounds of leaving, i1 scores
# ---- R-NSGA-II (moo/prefer_cells.mojo)
comptime MC_WIDTH = 62     # i0 members, i1 ranks, i2 rows, i3 a row's numbers, i4 to, i5 the first front's least numbers to, i6 MZ_*, i7 the least and
                           # the largest so far, 2 M (MZ_EVER), i8 1 where they hold any, i9 M, i10 from a rank to the next
comptime MC_AIM = 63       # i0 rows, i1 a row's numbers, i2 M, i3 points, i4 their count, i5 widths, i6 to; KIND 1: i7 a weight an objective
comptime MC_PREFER = 64    # i0 members, i1 ranks, i2 points, i3 MC_AIM's, i4 to
comptime MC_CLEAR = 65     # i0 members, i1 ranks, i2 rows, i3 a row's numbers, i4 widths, then epsilon, i5 states so far, i6 new ones, i8 draws, i9 M
comptime MC_PREFERRED = 66 # i0 members, i1 ranks, i2 MC_PREFER's, i3 states, i4 scores
comptime MC_END_POINT = 67 # i0 members, i1 ranks, i2 rows, i3 a row's numbers, i4 MC_WIDTH's least numbers, i5 M, i6 to: a row an objective

# ---- what a distance between objectives is measured in: the range of the first front, nothing, or the range of every member there has been
comptime MZ_FRONT = 0
comptime MZ_NO = 1
comptime MZ_EVER = 2

# ---- the algorithms
comptime MA_NSGA2 = 0      # (MC_VARY's kind of every algorithm whose parents win a contest by rank and worth)
comptime MA_NSGA3 = 1
comptime MA_MOEAD = 2
comptime MA_SPEA2 = 3
comptime MA_RNSGA2 = 4

# ---- the scalarizations
comptime MK_WEIGHTED_SUM = 0
comptime MK_TCHEBYCHEFF = 1
comptime MK_PBI = 2
comptime MK_ASF = 3
comptime MK_EPSILON = 4

# ---- the settings of a population step, float64 words but for those said to be whole numbers
comptime MG_ETA_CROSS = 0
comptime MG_PROB_CROSS = 1
comptime MG_ETA_MUTATE = 2
comptime MG_PROB_MUTATE = 3
comptime MG_PROB_NEAR = 4
comptime MG_THETA = 5
comptime MG_RHO = 6
comptime MG_OBJECTIVE = 7  # a whole number
comptime MG_SEED = 8       # a whole number
comptime MG_NEAR = 9       # a whole number: the neighbours of a direction
comptime MG_D = 10         # a whole number: the variables
comptime MG_WIDE = 11      # a whole number: the objectives and constraints
comptime MG_LEN = 12

# ---- the streams: the high word of each, plus the generation; the low word is the member's (or the pair's) number
comptime MT_SEED = UInt32(0xE0000000)
comptime MT_CROSS = UInt32(0xE1000000)
comptime MT_MUTATE = UInt32(0xE2000000)
comptime MT_TURN = UInt32(0xE3000000)
comptime MT_DRAW = UInt32(0xE4000000)
#: the most generations of a call: the streams' high words hold 2^24
comptime MOO_GENERATIONS = 1 << 24


@always_inline
def moo_runs(n: Int) -> Int:
    """The runs of a sum of n numbers."""
    return max((n + MOO_RUN - 1) // MOO_RUN, 1)
