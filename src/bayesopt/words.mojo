# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.bayesopt: the two arrays that stand for a model and for an acquisition function, the frame of a column's words, and the
launches' codes. No state, no import.

A MODEL is a float64 array (m, n + 3, d + n + 3): m outputs, n training points, d variables, so its sizes are read from its shape and an array
that lies on the device is not brought home for them. Of one output, row i < n:
    the d variables in the unit box | L^-1's row i, n numbers | alpha_i | the noise's variance at i | y_i
and three rows of numbers, y standardized and the variables in the unit box throughout:
    n      the box' lower corner (d) | MR_MAGIC | the kernel's scale | the noise's variance | the constant mean
    n + 1  its widths (d)            | y's mean | y's deviation     | the objective of the fit | 1 where the noise was fitted
    n + 2  the lengthscales (d)      | the kernel (KN_*) | how the search ended | 0 | 0
K = scale c(X, X) + diag(noise) = L L', alpha = K^-1 (y - mean).

AN ACQUISITION FUNCTION is a float64 array of one axis: AH_LEN numbers, two bounds an output, the model, and what is made once of its FRONT, the F
points that do not move (a baseline, pending points, a grid). Every number of the head is a whole number below 2^24 or a setting, so the array
survives float32. The places of the parts: `front_places`."""

comptime MODEL_MAGIC = 7717
comptime ACQ_MAGIC = 7723
comptime STATE_MAGIC = 7727

# ---- a model's three rows of numbers, places after the d first
comptime MODEL_ROWS = 3
comptime MODEL_COLS = 3
comptime MR_MAGIC = 0
comptime MR_SCALE = 1
comptime MR_NOISE = 2
comptime MR_MEAN = 3
comptime MR_YMEAN = 0    # row n + 1
comptime MR_YSD = 1
comptime MR_VALUE = 2
comptime MR_INFERRED = 3
comptime MR_KERNEL = 0   # row n + 2
comptime MR_STATUS = 1

comptime KN_MATERN52 = 0
comptime KN_RBF = 1

# ---- the kinds of acquisition functions
comptime AK_MEAN = 0
comptime AK_PI = 1
comptime AK_EI = 2
comptime AK_LOG_EI = 3
comptime AK_UCB = 4
comptime AK_CEI = 5
comptime AK_LOG_CEI = 6
comptime AK_KG = 7
comptime AK_Q_EI = 8        # from here on the q-batch ones, by Monte Carlo
comptime AK_Q_LOG_EI = 9
comptime AK_Q_UCB = 10
comptime AK_Q_NEI = 11
comptime AK_COUNT = 12

# ---- an acquisition function's head
comptime AH_MAGIC = 0
comptime AH_KIND = 1
comptime AH_M = 2
comptime AH_N = 3
comptime AH_D = 4
comptime AH_F = 5          # the points of the front
comptime AH_FB = 6         # its first ones, the baseline; the others are pending
comptime AH_S = 7          # the base samples
comptime AH_SEED_LOW = 8   # 16 bits each
comptime AH_SEED_HIGH = 9
comptime AH_BEST = 10
comptime AH_BETA = 11
comptime AH_TAU_MAX = 12
comptime AH_TAU_RELU = 13
comptime AH_ETA = 14
comptime AH_SIGN = 15      # -1 where the least is sought
comptime AH_FAT = 16
comptime AH_OBJECTIVE = 17
comptime AH_LIMITED = 18   # 1 where an output has a bound
comptime AH_TOP = 19       # KG: the largest mean of the grid
comptime AH_LEN = 24

# ---- the frame: whole numbers at the head of a column's words
comptime W_N = 0
comptime W_D = 1
comptime W_M = 2
comptime W_MODEL = 3
comptime W_B = 4       # the batches of points, and the points of one
comptime W_Q = 5
comptime W_X = 6       # the points as given: B q d
comptime W_XU = 7      # in the unit box
comptime W_KS = 8      # k(x, X), L^-1 of it and K^-1 of it: an output, a point, n
comptime W_V = 9
comptime W_W = 10
comptime W_MEAN = 11   # an output, a point
comptime W_COV = 12    # an output, a point, F + q
comptime W_GM = 13     # the gradients in those two, and in the points
comptime W_GC = 14
comptime W_GX = 15
comptime W_VAL = 16    # a batch
comptime W_HEAD = 17   # the acquisition function's head
comptime W_LIMITS = 18
comptime W_F = 19
comptime W_S = 20
comptime W_XF = 21     # the front: its points, means, L^-1 k, K^-1 k, factor
comptime W_MF = 22
comptime W_VF = 23
comptime W_WF = 24
comptime W_LF = 25
comptime W_REF = 26    # a sample: what an improvement is counted from; the best of the pending points
comptime W_TOP = 27
comptime W_ZF = 28     # the normal numbers: a sample, an output, a point of the front; of the q points
comptime W_ZQ = 29
comptime W_ACT = 30    # a batch: 0 where nothing is asked of it (-1: every one is asked)
comptime W_CF = 31     # the front's covariances, while it is made
# of a fit
comptime W_P = 32      # the problems: an output, a start
comptime W_STARTS = 33
comptime W_T = 34      # the free numbers of one
comptime W_Y = 35      # an output, a point: the outcomes and the noise's variances, standardized
comptime W_NV = 36
comptime W_TH = 37     # a problem: d lengthscales, the scale, the noise
comptime W_K = 38
comptime W_L = 39
comptime W_I = 40
comptime W_U = 41      # a problem: L^-1 y, L^-1 1, alpha
comptime W_G = 42      # a problem, a row: its part of the gradient, d + 2
comptime W_E = 43      # a problem: FE_LEN numbers
comptime W_KERNEL = 44
comptime W_PRIOR = 45
comptime W_FREE_SCALE = 46
comptime W_FIXED = 47  # 1 where the noise is given
comptime W_STAND = 48  # an output: y's mean and deviation
comptime W_YRAW = 49
comptime W_BOX = 50    # the lower corner, then the widths
comptime W_OUT = 51    # the model that is written
comptime W_SCALE_Y = 52  # 0 where the outcomes are left as they are
comptime W_NEGATED = 53  # 1 where output 0 is turned
comptime W_LEN = 64

comptime FE_MEAN = 0
comptime FE_VALUE = 1
comptime FE_STATUS = 2
comptime FE_LEN = 3

# ---- the launches
comptime BC_RANGE = 0      # a variable's least and width over the points
comptime BC_STAND = 1      # an output's mean and deviation
comptime BC_UNIT = 2       # one number of X in the unit box
comptime BC_OUTCOME = 3    # one outcome and its noise, standardized
comptime BC_THETA = 4      # one problem's numbers from the point its search asks
comptime BC_GRAM = 5
comptime BC_FACTOR = 6     # one row of column i0 of the factors
comptime BC_INVERSE = 7
comptime BC_WHITE = 8
comptime BC_FOLD = 9
comptime BC_ALPHA = 10
comptime BC_SLOPE = 11
comptime BC_ANSWER = 12
comptime BC_STORE = 13     # one row of a model
comptime BC_CROSS = 14
comptime BC_SOLVE = 15
comptime BC_BACK = 16
comptime BC_MOMENTS = 17
comptime BC_PULL = 18
comptime BC_NORMAL = 19    # one normal number, from the Sobol words
comptime BC_REFERENCE = 20 # one sample of the front
comptime BC_RAW = 21       # one number of the raw points
comptime BC_ASKED = 22     # one point a search asks, into X
comptime BC_TOLD = 23      # one search's answer
comptime BC_CHOSEN = 24    # one number of a start, from the raw points
comptime BC_TAKEN = 25     # single i0 + t as a float64, to i1 + t
comptime BC_INCUMBENT = 26
comptime BC_SPREAD = 27    # one variance out of the covariances; i2: 1 with the noise's
comptime BC_SEEDED = 28    # one number of a given gradient into the pull's
comptime BC_JITTER = 29    # one output's addition to the diagonal of a covariance that is factored, to i0 + t
comptime BC_TURN = 30      # one number of (outputs, points) at i0 in (points, outputs) at i1
comptime BC_BLOCKS = 31    # one covariance in the caller's order
comptime BC_WEIGHED = 50   # one number of a gradient at i0 times its batch's weight at i1
comptime BC_VALUE = 32     # + the kind
comptime BC_DESCEND = 64   # one run of a search


@always_inline
def model_rows(n: Int) -> Int:
    return n + MODEL_ROWS


@always_inline
def model_cols(n: Int, d: Int) -> Int:
    return d + n + MODEL_COLS


@always_inline
def model_words(m: Int, n: Int, d: Int) -> Int:
    return m * model_rows(n) * model_cols(n, d)


def front_places(m: Int, n: Int, d: Int, f: Int, s: Int) -> List[Int]:
    """Where an acquisition function's parts begin: the bounds, the model, the front's points, means, L^-1 k, K^-1 k, factor, the two numbers a
    sample, its normal numbers; last the words of all."""
    var sizes: List[Int] = [AH_LEN, 2 * m, model_words(m, n, d), f * d, m * f, m * f * n, m * f * n, m * f * f, s, s, s * m * f]
    var places = List[Int](capacity=len(sizes))
    var at = 0
    for k in range(len(sizes)):  # small-loop(the parts)
        at += sizes[k]
        places.append(at)
    return places^
