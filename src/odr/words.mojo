# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS of the orthogonal distance regression: what a column holds, and where; the launches; the forms of a weight; the heads of
the two packed objects, Data and Model. A leaf: no import, no state.

THE COLUMN'S WORDS are one run of 64-bit words: float64 bit patterns, or plain integers where a line says so. An array of the
observations has one observation's numbers together (observation i's from i k on). The first OH_LEN words hold the sizes and the places of
the parts, integers. A part whose OH_*_STEP is 0 is one block that every observation reads."""

# ---- the sizes
comptime OH_N = 0         # observations
comptime OH_Q = 1         # numbers of one response
comptime OH_M = 2         # numbers of one observation of x
comptime OH_P = 3         # parameters
comptime OH_NARGS = 4
# ---- the places
comptime OH_X = 5         # n m
comptime OH_Y = 6         # n q (an implicit model has none)
comptime OH_ARGS = 7
comptime OH_LE = 8        # a factor L of each weight of the response, We = L L', q q words a row at a time
comptime OH_LE_STEP = 9
comptime OH_LD = 10       # the same of x's, m m words
comptime OH_LD_STEP = 11
comptime OH_FB = 12       # integers, p: 1 where the parameter is free, 0 where it is held
comptime OH_FD = 13       # integers, m words each: 1 where the correction of x is free
comptime OH_FD_STEP = 14
comptime OH_SB = 15       # the scales of the parameters, p
comptime OH_SD = 16       # and of the corrections, m words each
comptime OH_SD_STEP = 17
comptime OH_F = 18        # df/dbeta, n q p
comptime OH_V = 19        # df/dx, n q m
comptime OH_S = 20        # the step's parameters, p, and its corrections, n m
comptime OH_T = 21
comptime OH_S2 = 22       # H^-1 D^2 (the step): the same, for the derivative of the step's length
comptime OH_T2 = 23
comptime OH_TRI = 24      # a run's triangle: (p + 1)(p + 2) / 2 words, a row at a time
comptime OH_OUT = 25      # OU_*
comptime OH_SUMS = 26     # a run's sums; the place right behind OU_*'s words
comptime OH_NUM = 27      # NU_*
comptime OH_KEPT = 28     # an observation's elimination at the step's alpha (odr/cells.mojo `odr_kept`), which its correction, and both of them for
# the second right-hand side, read
comptime OH_LEN = 29

comptime NU_ALPHA = 0     # the Levenberg-Marquardt parameter
comptime NU_LEN = 1

comptime OU_DEFICIENT = 0  # an integer: the free parameters the triangle does not determine
comptime OU_STEP = 1       # |S s|^2
comptime OU_CROSS = 2      # s' S^2 s2
comptime OU_SIZE = 3       # |S beta|^2 of the point tried
comptime OU_LEN = 4

#: A run of observations one unit takes, ascending, and how many runs one unit joins: a longer sum is runs of runs, the same words
#: however the launches are cut.
comptime ODR_RUN = 32
comptime ODR_JOIN = 8

#: a diagonal of a triangle below this part of its column's length belongs to a column the ones before it determine
comptime ODR_DEPENDENT = UInt64(0x3D70000000000000)  # 2^-40

# ---- the launches (odr/cells.mojo, odr/adjoint_cells.mojo)
comptime OC_VALUES = 0     # a program at one observation
comptime OC_SLOPES = 1     # the exact Jacobians of the model at one
comptime OC_WEIGHT = 2     # a factor of one weight
comptime OC_CHECK = 3      # how many of a run are as a question asks (CK_*)
comptime OC_COSTS = 4      # a run's sums of squares
comptime OC_SUM = 5        # runs of sums, one
comptime OC_LEAF = 6       # a run's reduced rows as a triangle
comptime OC_JOIN = 7       # runs of triangles, one
comptime OC_CORE = 8       # the step's parameters
comptime OC_BACK = 9       # its correction at one observation
comptime OC_NORMS = 10     # a run's part of the step's lengths
comptime OC_TRIAL = 11     # the point tried
comptime OC_SPAN = 12      # a run's largest |x| and 1 / |x|, a column
comptime OC_SCALE = 13     # the scale of one observation's corrections
comptime OC_DIFFER = 14    # the entries of two Jacobians that differ in a run
comptime OC_COVARIANCE = 15
comptime OC_PLUS = 16      # x + delta and f = eps + y at one observation
comptime OC_FLAGS = 17     # numbers as 0 and 1, or zeros
comptime OC_MATRIX = 18    # a weight's matrix out of its factor
comptime OC_QUOTIENTS = 19 # the Jacobians of the model at one observation by differences
comptime OC_ADJOINT = 20   # from here on: the launches of the gradient
comptime OC_CURVE = 20     # one observation's block of the Hessian, its correction taken out
comptime OC_SOLVE = 21     # what is left, for the parameters
comptime OC_PULL = 22      # one observation's part of the gradient

# ---- OC_CHECK's questions
comptime CK_WEIGHTS = 0    # weights that are none (their factor starts with NaN), and those that are not 0
comptime CK_POSITIVE = 1   # numbers that are not positive and finite
comptime CK_BEARS = 2      # the observations a free unknown moves: those the degrees of freedom count

# ---- a weight's form (`WF_*`), and what its numbers are (`WK_*`)
comptime WF_NONE = 0       # 1
comptime WF_NUMBER = 1     # one number
comptime WF_DIAGONAL = 2   # (k,): the diagonal of every observation's
comptime WF_POINTS = 3     # (n,): one number an observation, k = 1
comptime WF_MATRIX = 4     # (k, k)
comptime WF_DIAGONALS = 5  # (k, n)
comptime WF_MATRICES = 6   # (k, k, n)
comptime WK_WEIGHT = 0
comptime WK_DEVIATION = 1  # standard deviations: 1 / s^2
comptime WK_COVARIANCE = 2

# ---- the packed Data: int32 words, then the arrays' float32 words in the order x, y, we, wd, fix
comptime DA_MAGIC_WORD = 0x4F445244  # "ODRD"
comptime DA_MAGIC = 0
comptime DA_N = 1
comptime DA_M = 2
comptime DA_X_RANK = 3
comptime DA_Q = 4
comptime DA_Y_RANK = 5
comptime DA_IMPLICIT = 6   # 1: y was a whole number, q, and holds no observation
comptime DA_WE = 7         # the forms and kinds of the weights
comptime DA_WE_KIND = 8
comptime DA_WD = 9
comptime DA_WD_KIND = 10
comptime DA_FIX = 11       # 0 none, 1 (m,), 2 of x's shape
comptime DA_LEN = 12

# ---- the packed Model: int32 words, then the programs' and args' words
comptime MO_MAGIC_WORD = 0x4F44524D  # "ODRM"
comptime MO_MAGIC = 0
comptime MO_READY = 1      # RM_*
comptime MO_IMPLICIT = 2
comptime MO_POWERS = 3     # polynomial's powers
comptime MO_NARGS = 4
comptime MO_PLANS = 5      # three pairs: a program's float32 words, and the numbers float32 rounded (three words each)
comptime MO_LEN = 11

comptime RM_PROGRAM = 0
comptime RM_UNILINEAR = 1
comptime RM_QUADRATIC = 2
comptime RM_EXPONENTIAL = 3
comptime RM_MULTILINEAR = 4
comptime RM_POLYNOMIAL = 5

# ---- `work`, what a restart goes on from, float64: the corrections in x's own order, m n numbers (ODRPACK's array begins with them too), the p
# parameters, then
comptime WR_RADIUS = 0     # the trust region's radius
comptime WR_ALPHA = 1      # the Levenberg-Marquardt parameter
comptime WR_PENALTY = 2    # an implicit model's penalty, else 0
comptime WR_ITERATIONS = 3 # the iterations made
comptime WR_LEN = 4

# ---- how a run ended
comptime ODR_SUM_CONVERGED = 1
comptime ODR_STEP_CONVERGED = 2
comptime ODR_BOTH = 3
comptime ODR_LIMIT = 4
comptime ODR_NOT_FULL_RANK = 10  # added: some of the free parameters are not determined
comptime ODR_NO_RANK = 20        # added: none of them is


@always_inline
def odr_runs(n: Int) -> Int:
    return (n + ODR_RUN - 1) // ODR_RUN


@always_inline
def tri_words(p: Int) -> Int:
    """The words of the upper triangle of p + 1 columns: the parameters', then the right-hand side's."""
    return (p + 1) * (p + 2) // 2


@always_inline
def tri_at(r: Int, c: Int, p: Int) -> Int:
    """The place of row r, column c >= r."""
    return r * (2 * (p + 1) - r - 1) // 2 + c


def weight_words(form: Int, k: Int, n: Int) -> Int:
    """The numbers a weight of `form` holds."""
    if form == WF_NUMBER:
        return 1
    if form == WF_DIAGONAL:
        return k
    if form == WF_POINTS:
        return n
    if form == WF_MATRIX:
        return k * k
    if form == WF_DIAGONALS:
        return k * n
    if form == WF_MATRICES:
        return k * k * n
    return 0


def weight_each(form: Int) -> Bool:
    """Whether each observation has its own."""
    return form == WF_POINTS or form >= WF_DIAGONALS
