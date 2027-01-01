# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE OPTIMAL TRANSPORT STEPS (ot/body.mojo runs them, ot/run.mojo launches them): a step's number is OT_FIRST +
its kind times OT_BITS + its bits (the kinds below OK_KERNEL, lists and matrices, are the time series steps' too: ot/arena.mojo), and
under OT_FIRST the steps are the sparse constructors' (formats/sparse_make_body.mojo MK_*),
which the arena's sort and widening run over the same words. A leaf: words alone, no state."""

comptime OT_FIRST = 1000
comptime OT_BITS = 64

#: the terms one thread adds of a line of a matrix; the runs' sums are added in their order
comptime OT_RUN = 128
#: the numbers one thread adds of a list
comptime OT_FOLD = 256
#: an iteration that never comes: a problem that has not halted
comptime OT_NEVER = 2147483647

#: the arena's first int32 words, the flags of a call: a value that is not finite; one below 0
comptime OF_NUMBER = 0
comptime OF_NEGATIVE = 1
comptime OF_COUNT = 4

# ---------------------------------------------------------------- the kinds: lists and matrices (ot/matrix_cells.mojo)
comptime OK_FILL = 0        # word a0 + t becomes the word a1 itself (it goes with the launch: no upload, no wait)
comptime OK_FILL_INTS = 1   # int a0 + t becomes a1
comptime OK_FOLD = 2        # sequences of a1 numbers from a0 on, one after another: runs of OT_FOLD of each summed (bit 1: the
# greatest) to a2 + t
comptime OK_MAP = 3         # word a1 + t of word a0 + t: bits OM_*
comptime OK_WITH = 4        # word a2 + t of words a0 + t and a1 + t (or, OW_ONE set, the one word at a1): bits OW_*
comptime OK_TURN = 5        # the transpose at a1 of the a2 x a3 matrix at a0
comptime OK_PRODUCT = 6     # A B': cell t of the a3 x a4 matrix at a2; A at a0, B at a1, rows of a5 numbers
comptime OK_SQUARES = 7     # the squared distance of row i at a0 and row j at a1, (.., a4), to cell t = i a3 + j at a2
comptime OK_CHECK = 8       # word a0 + t is finite, and (bit 1) not below 0, or a flag is raised
comptime OK_OUTER = 9       # cell t = i a3 + j at a2 of the numbers i at a0 and j at a1: bit 0 their product, 1 their sum
comptime OK_BLOCK = 10      # cell t of the a2 x a3 matrix at a1: that of the a4 x a5 one at a0 where it has it; else the word at a6
# inside its rows or its columns, the one at a6 + 1 in the corner
comptime OK_LABELS = 11     # cell t = i a3 + j at a0: at least the word at a4 where int a1 + i and int a2 + j differ and that is not -1
comptime OK_NORMAL = 12     # word a0 + t the standard normal draw t of stream 0 of the seed a1
comptime OK_UNIT = 13       # number t of the a2 x a3 matrix at a0, over its column's length (its square at a1 + column), to a4 + t
comptime OK_LEAST = 14      # int a2 + t the place of the least of row t of the a3-column matrix at a0
comptime OK_MOVE = 15       # row i, number k of the answer at a4 (t = i a5 + k): x_i + y_p - x_p for p = int a2 + i; x at a0 (points
# asked), images of the known rows at a1, the known rows at a3

comptime OM_LOG = 0
comptime OM_EXP = 1
comptime OM_XLOGX = 3       # x log(x) - x, 0 at 0
comptime OM_SQUARE = 4
comptime OM_ABS = 5
comptime OM_LOG1P = 6       # log(1 + x)

comptime OW_ADD = 0
comptime OW_SUB = 1
comptime OW_MUL = 2
comptime OW_DIV = 3         # 0 where the divisor is 0
comptime OW_OFF = 4         # (x - y)^2
comptime OW_KL = 5          # x log(x / y) - x + y, y where x is 0
comptime OW_AXPY = 6        # x + (the word at a3) y
comptime OW_POWER = 7       # x^y, 0 at x = 0
comptime OW_GREATEST = 8
comptime OW_ONE = 32        # the second is one word for all

# ---------------------------------------------------------------- the scalings (ot/scaling_cells.mojo)
#: bits of a scaling step: the logarithms' domain; the side whose numbers it makes (rows, or SB_SIDE columns); the form; whether
#: large scalings are taken into the kernel
comptime SB_LOG = 1
comptime SB_SIDE = 2
comptime SB_UNBALANCED = 4
comptime SB_PARTIAL = 8
comptime SB_STABLE = 16
comptime SB_SHIFT = 32      # an unbalanced run whose two sides are moved against each other after each iteration (OK_SHIFT_*); no
# step's own bit: ot/scaling.mojo `_iterate` reads it and leaves it out of the steps' numbers
comptime OK_KERNEL = 32     # entry t of the kernel: exp(-M / reg), or -M / reg
comptime OK_PARTS = 33      # a run of a line of the kernel times the other side's numbers
comptime OK_UPDATE = 34     # a scaling from its line's runs
comptime OK_OFF_PART = 35   # a run of the squared distance of the plan's columns from b
comptime OK_OFF = 36        # its root, a problem; halts the converged
comptime OK_CHANGE_PART = 37  # a run of the greatest change, and size, of the scalings
comptime OK_CHANGE = 38     # the change, a problem; halts the converged
comptime OK_REVERT = 39     # the scalings before the iteration that made a number that is none
comptime OK_ABSORB_KERNEL = 40
comptime OK_ABSORB = 41
comptime OK_PLAN = 42       # entry t of the first problem's plan
comptime OK_COST_PART = 43  # a run of the entries of every problem's plan, times the cost
comptime OK_FACTOR = 44     # partial: the logarithm of the factor that brings the mass to m, from the rows' runs
comptime OK_LINES = 45      # a run of the rows' masses
comptime OK_GREEDY_START = 46  # how far every line of a side is from its weight
comptime OK_GREEDY_PICK = 47   # a run's farthest line
comptime OK_GREEDY_TURN = 48   # a problem's farthest line scaled to its weight
comptime OK_GREEDY_SPREAD = 49  # what that changes in every line of the other side
comptime OK_BAR_LOG = 50    # a barycenter: the logarithm of every problem's column mass
comptime OK_BAR_MEAN = 51   # their weighted mean, the barycenter's logarithm
comptime OK_BAR_UPDATE = 52
comptime OK_BAR_SPREAD = 53  # the deviation of a column's masses across the problems
comptime OK_SHIFT_PART = 54  # unbalanced: a run of a side's weights times its scalings to the power -reg / reg_m
comptime OK_SHIFT = 55       # the factor, a problem, by which the rows' scalings grow and the columns' fall
comptime OK_SHIFT_BY = 56    # both multiplied by it

#: the description of a scaling run: int32 words from its place in the arena on
comptime SQ_M = 0
comptime SQ_N = 1
comptime SQ_H = 2           # the problems
comptime SQ_K = 3           # the kernel's word at, and how far apart the problems' kernels are (0: one for all)
comptime SQ_KEACH = 4
comptime SQ_COST = 5
comptime SQ_REG = 6         # the regularization's word at
comptime SQ_C = 7           # 0 none; 1 the outer product of the two weights; 2 a matrix, at SQ_CAT
comptime SQ_CAT = 8
comptime SQ_HALT = 9        # a problem: the iteration after which nothing of it changes
comptime SQ_KIND = 10       # why: 1 a number that is none, 2 converged
comptime SQ_NITER = 11
comptime SQ_ERR = 12
comptime SQ_PARTS = 13
comptime SQ_STOP = 14
comptime SQ_TAU = 15
comptime SQ_ABSORB = 16     # a problem: the last iteration whose scalings were too large
comptime SQ_FACTOR = 17     # partial: the word of the logarithm of the mass' factor, then the mass' own; greedy: the ints of the picks
comptime SQ_OFFS = 18       # the runs of the check; greedy: how far every line is from its weight
comptime SQ_SIDE0 = 20      # the rows' words; the columns' SQ_SIDE words later
comptime SQ_SIDE = 8
comptime SS_WEIGHT = 0      # the weights (their logarithms, in that domain) at, and how far apart the problems' are
comptime SS_EACH = 1
comptime SS_NOW = 2         # the scalings
comptime SS_BEFORE = 3
comptime SS_POWER = 4       # reg_m / (reg_m + reg), one word
comptime SS_HELD = 5        # the potential taken into the kernel
comptime SS_INVERSE = 6     # 1 / (reg_m + reg), one word
comptime SQ_WORDS = 36

# ---------------------------------------------------------------- the network simplex (ot/simplex_cells.mojo)
comptime OK_NS_START = 64
comptime OK_NS_DUAL = 65
comptime OK_NS_PRICE = 66
comptime OK_NS_BEST = 67
comptime OK_NS_PIVOT = 68
comptime OK_NS_PLAN = 69
comptime NQ_M = 0
comptime NQ_N = 1
comptime NQ_COST = 2
comptime NQ_A = 3
comptime NQ_B = 4
comptime NQ_PARENT = 5      # ints: a node's parent, m + n the root
comptime NQ_UP = 6          # ints: 1 where the arc goes from the node to its parent
comptime NQ_FLOW = 7
comptime NQ_DUAL = 8        # words: the dual; ints: how many artificial costs are in it
comptime NQ_BIG = 9
comptime NQ_RATE = 10       # the runs' best: words the reduced cost, ints the column and the artificial costs
comptime NQ_WHERE = 11
comptime NQ_LEVEL = 12
comptime NQ_RATE2 = 13      # the groups' best: the run it is
comptime NQ_WHERE2 = 14
comptime NQ_MARK = 15
comptime NQ_STATE = 16      # ints: 0 running, 1 optimal; the pivots made
comptime NQ_TOL = 17
comptime NQ_WORDS = 18

# ---------------------------------------------------------------- one dimension (ot/line_cells.mojo)
comptime OK_LN_KEY = 80     # the second key of the sort of columns: the column of the item the first put here
comptime OK_LN_TAKE = 81    # the sorted values, and the rows they came from
comptime OK_LN_WEIGHT = 82  # the weights in that order
comptime OK_LN_RUN = 83     # a run of them summed as it goes
comptime OK_LN_CARRY = 84   # a column's runs' sums before each run
comptime OK_LN_ADD = 85
comptime OK_LN_SHARE = 86   # the running sums of equal weights
comptime OK_LN_LEVEL = 87   # the second side's sums brought to the first's total
comptime OK_LN_MERGE = 88   # a piece of the merged quantiles: the two items it joins, its mass and its cost
comptime OK_LN_PLAN = 89
comptime LQ_N = 0
comptime LQ_M = 1
comptime LQ_D = 2
comptime LQ_X = 3           # sorted values, column by column
comptime LQ_Y = 4
comptime LQ_A = 5           # their cumulative weights
comptime LQ_B = 6
comptime LQ_ROW = 7         # ints: the place an item had in its column
comptime LQ_COL = 8
comptime LQ_POWER = 9       # the word of the power
comptime LQ_SHAPE = 10      # 0 any power, 1 the distance, 2 its square
comptime LQ_COST = 11       # words: a merged segment's cost
comptime LQ_MASS = 12       # words: and its mass
comptime LQ_FROM = 13       # ints: and the two items it joins
comptime LQ_TO = 14
comptime LQ_WORDS = 15

# ---------------------------------------------------------------- the adjoint of a plan (ot/adjoint_cells.mojo)
comptime OK_AD_SUM = 96     # a line's sum
comptime OK_AD_OVER = 97    # over the rows' diagonal
comptime OK_AD_APPLY = 98   # the columns' diagonal times the direction, less the sums
comptime OK_AD_RIGHT = 99   # the right side
comptime OK_AD_LEFT = 100   # the rows' unknowns from the columns'
comptime OK_AD_DOT = 101    # a run of an inner product (bit 1: over the columns' diagonal)
comptime OK_AD_ALPHA = 102
comptime OK_AD_STEP = 103
comptime OK_AD_BETA = 104
comptime OK_AD_TURN = 105
comptime OK_AD_COST = 106
#: the scalars of the iteration, 64-bit words
comptime AS_RZ = 0
comptime AS_SIZE = 1        # what a residual is small beside
comptime AS_ALPHA = 2
comptime AS_BETA = 3
comptime AS_TOL = 4
comptime AS_COUNT = 5
