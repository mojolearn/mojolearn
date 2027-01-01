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

#: a sum over the samples is at most this many runs, each ascending, met ascending; a run holds at least the second number:
#: a rule of the count of samples alone, so the words are the same on every column
comptime SINDY_RUNS = 1024
comptime SINDY_RUN = 64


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
