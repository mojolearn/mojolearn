# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS of the sparse identification of dynamics: the launches, the packed objects (a feature library, a differentiation
method, an optimizer: one uint32 array each, which the objects of every language hold and stand for) and the table a library
becomes on a column. A leaf: no import, no state.

A column (sindy/column.mojo) holds one run of 64-bit words: float64 bit patterns, or plain integers where a line says so."""

# ---- the launches (sindy/cells.mojo, sindy/regress.mojo)
comptime SC_FEATURES = 0      # one sample's row of the library's features
comptime SC_FEATURE_PULL = 1  # one sample's gradient in its inputs, from the gradient in its features
comptime SC_BAND = 2          # one sample's window along the axis and its weights
comptime SC_COUNT = 3         # how often a model of an ensemble drew each sample
comptime SC_APPLY = 4         # one number of a field through the windows
comptime SC_APPLY_BACK = 5    # one number of the transposed product
comptime SC_SHARE = 6         # an ensemble's gradient in one coefficient, handed to its models
comptime SC_COLUMN = 7       # one number moved from a column of one table to a column of another, or a one
comptime SC_NEXT = 8          # one sample's next state, and whether the sample counts
comptime SC_KEEP = 9          # whether a sample's window is whole (drop_endpoints)
comptime SC_GRAM = 10         # one row of one run's part of the normal matrix
comptime SC_GRAM_SUM = 11     # one entry of it, over the runs
comptime SC_PRODUCT = 12      # one sample's prediction
comptime SC_PULL_ROWS = 13    # one sample's gradients in the features and in the targets
comptime SC_SCORE = 14        # one run's sums of a score
comptime SC_SCORE_END = 15    # a score
comptime SC_CENTRE = 16       # one ensemble coefficient: the median or the mean of the models'
comptime SC_FINITE = 17       # how many words of a run are not finite numbers, or not 0
comptime SC_DRAW = 18         # the sample at one place of a model of an ensemble
comptime SC_PLACES = 19       # one place of an axis of equal steps
comptime SC_SCORE_PULL = 20   # one sample's gradients of a score in the answers and in the targets
comptime SC_MAP = 21          # every step of a discrete-time model
comptime SC_TURN = 22         # one number of the transpose of a table, or of each of several
comptime SC_STLSQ = 32      # from here on: one target's regression from the normal matrix
comptime SC_SR3 = 33
comptime SC_SSR = 34
comptime SC_FROLS = 35
comptime SC_CONSTRAINED = 36  # every target's together, under linear equalities
comptime SC_ADJOINT = 37      # one target's adjoint unknowns
comptime SC_CONDITION = 38    # the condition number of the features
comptime SC_PICK = 39         # one target's coefficients at the step of SSR that is best for all the targets of a model together
comptime SC_CONSTRAINED_ADJOINT = 40  # every target's adjoint unknowns together, under the equalities
comptime SC_MIOSR = 41        # a slice of one target's search for the best features of every count
comptime SC_ALLOT = 42        # how many features each target of a model gets, and its coefficients
#: the steps of the search a launch makes of each target
comptime MIOSR_SLICE = 64
#: what a target's search stands at, before the features' order (p integers) and which are in (p): 1 it goes on, 2 it is done; how deep,
#: how many are in, the regressions made, the features it has
comptime MS_STATE = 0
comptime MS_DEPTH = 1
comptime MS_KEPT = 2
comptime MS_MADE = 3
comptime MS_MANY = 4
comptime MS_LEN = 5

# ---- the launches of a trend filter (sindy/trend.mojo)
comptime SC_TREND_FIRST = 64
comptime SC_TREND_ROWS = 64          # a row of the differences
comptime SC_TREND_ROW_PRODUCTS = 65  # it times the rows before
comptime SC_TREND_OPEN = 66          # a curve begins
comptime SC_TREND_SIDE = 67          # a run of a curve: the differences of the samples
comptime SC_TREND_SIDE_JOIN = 68     # a curve's largest one, and its scale
comptime SC_TREND_START = 69         # a row's first point
comptime SC_TREND_GAP = 70           # a run's part of the gap
comptime SC_TREND_GAP_JOIN = 71      # whether a curve goes on
comptime SC_TREND_BLOCK = 72         # a block of a curve's system
comptime SC_TREND_ODD = 73           # a block taken out
comptime SC_TREND_EVEN = 74          # a block that stays
comptime SC_TREND_BACK = 75          # a block taken out, solved
comptime SC_TREND_STEP = 76          # a run's longest step
comptime SC_TREND_STEP_JOIN = 77     # a curve's
comptime SC_TREND_MOVE = 78          # a row moved
comptime SC_TREND_END = 79           # a sample of the answer
comptime SC_TREND_HELD = 80          # whether a row is held on the way back
#: the head of a trend filter's words, integers but alpha: the samples, the rows of a block, the numbers behind a sample, the part's first curve,
#: the blocks of a curve; then places: the times, the trajectories, the rows, their products, the curves' state, systems, numbers, whether each goes
#: on, the runs' parts, the held rows, the source and the answer
comptime TH_N = 0
comptime TH_B = 1
comptime TH_INNER = 2
comptime TH_FIRST = 3
comptime TH_BLOCKS = 4
comptime TH_COORDS = 5
comptime TH_SPANS = 6
comptime TH_ROWS = 7
comptime TH_GRAM = 8
comptime TH_STATE = 9
comptime TH_SYSTEM = 10
comptime TH_LINE = 11
comptime TH_OPEN = 12
comptime TH_PARTS = 13
comptime TH_HELD = 14
comptime TH_SRC = 15
comptime TH_DST = 16
comptime TH_ALPHA = 17
comptime TH_LEN = 18
# ---- the launches of a weak form (sindy/weak.mojo), and the head of its words: the axes, the boxes, the orders, the places of all axes, where
# the axes stand (count, first place, samples from one to the next), the places, half a box' lengths, the test function's polynomials and their
# coefficients, the seed, the boxes' ranges and their weights
comptime SC_WEAK_FIRST = 96
comptime SC_WEAK_BOX = 96            # a box along an axis
comptime SC_WEAK_GATHER = 97         # a number of a box
comptime SC_WEAK_BACK = 98           # a number of a sample, from the boxes'
comptime WH_AXES = 0
comptime WH_ROWS = 1
comptime WH_ORDERS = 2
comptime WH_TOTAL = 3
comptime WH_SIZES = 4
comptime WH_COORDS = 5
comptime WH_HALF = 6
comptime WH_POLY = 7
comptime WH_WIDE = 8
comptime WH_SEED = 9
comptime WH_RANGES = 10
comptime WH_WEIGHTS = 11
comptime WH_LEN = 12
#: a row's state: the two slacks, the two multipliers, z
comptime TR_D1 = 0
comptime TR_D2 = 1
comptime TR_M1 = 2
comptime TR_M2 = 3
comptime TR_Z = 4
comptime TR_LEN = 5
#: a curve's numbers: its largest difference, the gap it ends at, what its products aim at, its step, the share the next aim takes, its rows
comptime TL_SIDE = 0
comptime TL_TOL = 1
comptime TL_AIM = 2
comptime TL_STEP = 3
comptime TL_NEXT = 4
comptime TL_COUNT = 5
comptime TL_LEN = 6

#: a sum over the samples is at most this many runs, each ascending, met ascending; a run holds at least the second number:
#: a rule of the count of samples alone, so the words are the same on every column
comptime SINDY_RUNS = 1024
comptime SINDY_RUN = 64
#: the most words that the draws and the runs' matrices of an ensemble's models take side by side (32 MiB; one model may take more): the models
#: of one launch. No word of an answer depends on it
comptime SINDY_WAVE_WORDS = 4194304


@always_inline
def sindy_run_length(n: Int) -> Int:
    """The samples of one run of a sum over n."""
    return max(SINDY_RUN, (n + SINDY_RUNS - 1) // SINDY_RUNS)


@always_inline
def sindy_runs(n: Int) -> Int:
    var each = sindy_run_length(n)
    return (n + each - 1) // each


# ---- a packed object: [magic, words in all, operations, then the operations: code, words, its fields ..]
comptime PK_MAGIC = 0
comptime PK_WORDS = 1
comptime PK_OPS = 2
comptime PK_LEN = 3
comptime PK_LIBRARY = 0x534C4942    # "SLIB"
comptime PK_DERIVATIVE = 0x53444946  # "SDIF"
comptime PK_OPTIMIZER = 0x534F5054   # "SOPT"

# ---- a library's operations, in postfix order: each of the first five puts a list of features on a stack; each of the others takes
# lists off it and puts one back. After code and words comes, of the first five, the count of chosen inputs (0: all) and the inputs.
comptime LB_POLYNOMIAL = 1  # degree, include_interaction, interaction_only, include_bias
comptime LB_FOURIER = 2     # n_frequencies, include_sin, include_cos
comptime LB_IDENTITY = 3
comptime LB_FUNCTIONS = 4   # include_bias, functions, their codes (FA_*)
comptime LB_PROGRAM = 5     # include_bias, numbers it answers, ints, floats, parameters, given numbers of its record; then each
comptime LB_CONCAT = 10     # the lists joined
comptime LB_TENSOR = 11     # the lists multiplied
comptime LB_PDE = 12        # derivative_order, include_bias, include_interaction, has functions, axes, then an axis: count, float64s
comptime LB_WEAK = 13       # behind it: boxes, the test function's power, seed, times, axes in all, the times and half a box' lengths, float64s

# ---- a feature is a product of factors; a factor is one of
comptime FA_POWER = 0       # the input to a whole power, the factor's number
comptime FA_PROGRAM = 1     # a number a program answers, the factor's number its place
#: from here on f(number * input), f the operation (factor - FA_UNARY) of a saved program's language (usermodel/words.mojo UO_*)
comptime FA_UNARY = 64

# ---- the table of a library on a column, integers but for a factor's number, a float64
comptime FT_FEATURES = 0
comptime FT_INPUTS = 1      # the columns of the table of inputs
comptime FT_PROGRAMS = 2
comptime FT_OUTPUTS = 3     # the numbers all programs answer
comptime FT_SLOTS = 4       # the words the largest program's evaluation holds, values and adjoints
comptime FT_PROGRAM_AT = 5  # where the programs' rows begin (PR_*)
comptime FT_FACTOR_AT = 6   # where the factors begin
comptime FT_LEN = 7         # then features + 1 offsets among the factors
comptime FT_FACTOR = 3      # a factor: its code, its input, its number (a power and a place whole numbers, else a float64)
comptime PR_PLAN = 0        # the plan's place among the column's plans
comptime PR_FIRST = 1       # its first number among all programs'
comptime PR_COUNT = 2
comptime PR_INPUTS = 3      # how many inputs, and where their numbers stand
comptime PR_INPUTS_AT = 4
comptime PR_LEN = 5

# ---- a sample's window along an axis, integers: its trajectory begins at LOW and holds COUNT samples; the window begins FIRST
# samples behind LOW, going round at COUNT, and holds SIZE of them; BOUNDARY 1: it does not lie around its sample
comptime WN_FIRST = 0
comptime WN_LOW = 1
comptime WN_COUNT = 2
comptime WN_SIZE = 3
comptime WN_BOUNDARY = 4
comptime WN_LEN = 5

# ---- a differentiation method
comptime DF_FINITE = 1      # order, d, axis (two words, signed), drop_endpoints, periodic
comptime DF_SMOOTHED = 2    # the same, then window_length, polyorder
comptime DF_SPECTRAL = 3    # d, axis (two words, signed)
comptime DF_SPLINE = 4      # the spline's degree, axis (two words, signed), periodic, its smoothing (a float64, the low word first)
comptime DF_TREND = 5       # the trend filter's order, axis (two words, signed), 0, its alpha (a float64, the low word first)

# ---- an optimizer: OP_FIELDS numbers of two words each (float64, the low word first), counts too; then its constraints' numbers
comptime OP_STLSQ = 1
comptime OP_SR3 = 2
comptime OP_SSR = 3
comptime OP_FROLS = 4
comptime OP_CONSTRAINED = 5
comptime OP_MIOSR = 6       # its constraints' numbers: group_sparsity, a row a target without a column
comptime OF_FIRST = 0       # STLSQ's threshold, SR3's reg_weight_lam, SSR's and FROLS' kappa (below 0: none)
comptime OF_SECOND = 1      # alpha, or SR3's relax_coeff_nu
comptime OF_TOL = 2         # SR3's: of all targets together; MIOSR's max_nodes
comptime OF_MAX_ITER = 3    # MIOSR's: the most coefficients of all targets together that are not 0
comptime OF_NORMALIZE = 4
comptime OF_UNBIAS = 5
comptime OF_KIND = 6        # SR3's regularizer (RG_*), SSR's criteria (0 coefficient_value, 1 model_residual)
comptime OF_ROWS = 7        # the constraints' rows
comptime OF_COLS = 8
comptime OF_ORDER = 9       # 1: a constraint's columns go feature by feature, 0 target by target
comptime OF_MODELS = 10     # an ensemble's; 0: none
comptime OF_SUBSET = 11     # the samples of one model; 0: all of them
comptime OF_DROP = 12       # the features left out of one model
comptime OF_REPLACE = 13
comptime OF_BAGGING = 14
comptime OF_MEAN = 15       # 1: the mean of the models' coefficients, else the median
comptime OF_SEED = 16
comptime OP_FIELDS = 17
comptime RG_L0 = 0
comptime RG_L1 = 1
comptime RG_L2 = 2

# ---- the numbers of one regression on a column (float64 but where OF_* names a whole number: those are integers here)
comptime RH_P = 0           # the features
comptime RH_Q = 1           # the targets
comptime RH_FIRST = 2
comptime RH_SECOND = 3
comptime RH_TOL = 4
comptime RH_MAX_ITER = 5
comptime RH_NORMALIZE = 6
comptime RH_UNBIAS = 7
comptime RH_KIND = 8
comptime RH_ROWS = 9
comptime RH_RULE = 10       # constrained: where C (rows x p q, a target after another) stands, then d
comptime RH_START = 11      # where the first guess stands, q p words; 0: none
comptime RH_CONDITION = 12  # the features' condition number
comptime RH_ALLOWED = 13    # where the models' masks of features stand, p integers a model; 0: every feature
comptime RH_LEN = 14

#: a pivot below this part of its column's own diagonal belongs to a column the ones before it determine (2^-40)
comptime SINDY_DEPENDENT = UInt64(0x3D70000000000000)

# ---- the largest sizes
comptime SINDY_MOST_FEATURES = 4096
comptime SINDY_MOST_WINDOW = 64
