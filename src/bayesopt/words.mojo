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
points that do not move (a baseline, pending points, a grid), last of it which of the AH_GIVEN points given each of the F is. Every number of the head is a whole number below 2^24 or a setting, so the array
survives float32. The places of the parts: `front_places`."""

comptime MODEL_MAGIC = 7717
comptime ACQ_MAGIC = 7741  # (moves with the kinds' numbers and the parts below: an array laid out otherwise is refused, never read)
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
comptime AK_EHVI = 7        # the last of one point in closed form
comptime AK_KG = 8
comptime AK_Q_EI = 9        # from here on the q-batch ones, by Monte Carlo
comptime AK_Q_LOG_EI = 10
comptime AK_Q_UCB = 11
comptime AK_Q_NEI = 12
comptime AK_Q_NPAREGO = 13  # from here on those of several objectives
comptime AK_Q_EHVI = 14
comptime AK_Q_NEHVI = 15
comptime AK_COUNT = 16
#: the most points whose volume is asked together, the pending ones of AK_Q_EHVI among them: a term for each set of them
comptime VOLUME_MOST_Q = 10
#: the most boxes of one front
comptime VOLUME_MOST_BOXES = 1 << 20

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
comptime AH_GIVEN = 20     # the points it was given: F, and the baseline's that were left out
comptime AH_CELLS = 21     # of several objectives: the boxes of a front
comptime AH_GOALS = 22     # how many of the outputs, the first ones, are objectives; 0: one is (AH_OBJECTIVE)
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
comptime W_KS = 8      # k(x, X) and L^-1 of it: an output, a point, n
comptime W_V = 9
comptime W_VB = 10     # the gradients in those two
comptime W_KB = 24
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
comptime W_XF = 21     # the front: its points, means, L^-1 k, factor
comptime W_MF = 22
comptime W_VF = 23
comptime W_LF = 25
comptime W_REF = 26    # a sample: what an improvement is counted from; the best of the pending points
comptime W_TOP = 27
comptime W_ZF = 28     # the normal numbers: a sample, an output, a point of the front; of the q points
comptime W_ZQ = 29
comptime W_ACT = 30    # a batch: 0 where nothing is asked of it (-1: every one is asked)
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
# of the gradients in the model and in an acquisition function's array (bayesopt/model_pull_cells.mojo)
comptime W_GN = 54     # an output, a point: the gradient in the noise's variance in an observation there
comptime W_GP = 55     # an output, a point: its part of the gradients in the d lengthscales, the scale and y's deviation
comptime W_GB = 56     # a batch: the gradient in best_f (of the knowledge gradient: in the grid's largest mean)
comptime W_GR = 57     # a batch, a sample: the gradients in what an improvement is counted from and in the pending points' best
comptime W_GT = 58
comptime W_GMF = 59    # a batch, a point of the front: the gradient in its mean (the knowledge gradient's alone)
comptime W_LQ = 60     # an output, a point, F: its rows of the joint factor
comptime W_MB = 61     # the gradient that is made, laid out as the array it is in: of the model
comptime W_AB = 62     # and of the whole acquisition function, whose model's part is W_MB
comptime W_PICK = 63   # a sample: what the front's reference was made of (PK_*)
comptime W_BF = 64     # an output, F x F: the gradient in the front's factor, then in its covariances
comptime W_T2 = 65
# of the gradient in a fit's data (bayesopt/fit_pull_cells.mojo)
comptime W_KBAR = 66   # a problem, n x n: the gradient in K
comptime W_P2 = 67     # an output, n x n: two products on the way
comptime W_Q2 = 68
comptime W_B2 = 69     # an output, n: L^-1 of alpha's gradient, K^-1 of it, K^-1 1
comptime W_MU = 70     # an output: the gradient in the constant mean over 1' K^-1 1
comptime W_R1 = 71     # an output, a point: the gradients of the settled numbers in x (d), the logarithms of the lengthscales (d) and the scale, K_ii, y
comptime W_R2 = 72     # the same of the problems whose difference is taken
comptime W_F2 = 73     # a problem: the sums of those over the points
comptime W_COEF = 74   # an output: what the difference of its two problems is taken times
comptime W_BX = 75     # a variable: the gradients in the box' corner and width, the points that set them (-1: none)
comptime W_YS = 76     # an output: the gradients in the outcomes' mean and deviation
# of several objectives (bayesopt/volume_cells.mojo)
comptime W_GOALS = 77
comptime W_CELLS = 78
comptime W_BOXES = 79  # the reference point, then the boxes: of each set the lower corners, then the upper ones; of AK_Q_EHVI then the pending
                       # points' drawn objectives; of AK_Q_NPAREGO the scalarization (`volume_words`)
comptime W_LEN = 96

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
comptime BC_KBAR = 16      # one number of the gradient in k(x, X), after BC_VBAR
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
comptime BC_VBAR = 65      # one number of the gradient in L^-1 k(x, X)
# the gradients in a model and in an acquisition function (bayesopt/model_pull_cells.mojo)
comptime BC_NOISED = 66
comptime BC_SEEDS = 67
comptime BC_PARTS = 68
comptime BC_MODEL_ROW = 69
comptime BC_FRONT_ROWS = 70
comptime BC_FRONT_BAR = 71
comptime BC_FRONT_X = 72
comptime BC_FRONT_SAMPLE = 73
comptime BC_FRONT_HEAD = 74
comptime BC_PICK = 75      # + KIND, as BC_REFERENCE
comptime BC_FACTOR_BAR = 76
comptime BC_PHI = 77
comptime BC_LEFT = 78
comptime BC_RIGHT = 79
comptime BC_EVEN = 80
comptime BC_CLEAR = 81
# the gradient in a fit's data (bayesopt/fit_pull_cells.mojo)
comptime BC_FP_LOW = 82
comptime BC_FP_NEXT = 83
comptime BC_FP_JOIN = 84
comptime BC_FP_MEAN = 86
comptime BC_FP_KBAR = 87
comptime BC_FP_ROW = 88
comptime BC_FP_SUM = 89
comptime BC_FP_OUTCOMES = 90
comptime BC_FP_X = 91
comptime BC_FP_Y = 92
comptime BC_FP_NOISE = 93
comptime BC_FP_BOX = 94
# a list of points
comptime BC_KEPT = 95      # 1 where a point of the baseline is a sample's reference, to i0 + t
comptime BC_GATHER = 96    # one number of the rows of i1 whose places stand at i2, to i0 + u
comptime BC_SCATTER = 97   # one number of a gradient in the points given, from the front's
comptime BC_AVOIDED = 98   # 1 where a row of i1 is one of the rows of i2, to i0 + t
comptime BC_TALLY = 99     # the sum of a run of whole numbers
comptime BC_BEST = 100     # the place of the best value of a run that may be taken; kind 1: the best of the runs' best
# of several objectives (bayesopt/volume_cells.mojo)
comptime BC_CUT = 101      # a lower corner no lower than the reference point
comptime BC_DRAWN = 102    # one sample of the front's objectives, to i0
comptime BC_ASCEND = 103   # one of them into the ascending order of its objective: i0 the samples, i1 to
comptime BC_BOXES = 104    # one box of one sample: i0 and i1 as above
comptime BC_SCALED = 105   # one objective's two numbers of the scalarization: i0 its weight
comptime BC_WAITING = 106  # one sample's volume of the pending points of AK_Q_EHVI, to W_TOP
#: the numbers one unit of BC_TALLY and BC_BEST reads; a second launch of one unit reads what the runs found
comptime BO_RUN = 256

# ---- what a sample of the front was made of
comptime PK_REF = 0        # the point the reference is (-1: none, the number given)
comptime PK_ON_REF = 1
comptime PK_TOP = 2        # the pending point whose item is the best (-1: none)
comptime PK_ON_MEAN = 3
comptime PK_SLOPES = 4     # the derivatives in the outputs' samples of that point


@always_inline
def model_rows(n: Int) -> Int:
    return n + MODEL_ROWS


@always_inline
def model_cols(n: Int, d: Int) -> Int:
    return d + n + MODEL_COLS


@always_inline
def model_words(m: Int, n: Int, d: Int) -> Int:
    return m * model_rows(n) * model_cols(n, d)


@always_inline
def volume_words(kind: Int, goals: Int, cells: Int, s: Int, f: Int) -> Int:
    """What a function of several objectives keeps of its front: the reference point and the boxes, a set a sample where the front is drawn; where
    the boxes are given, behind them every sample of the objectives of the f pending points (a sample, an objective, a point); of the random
    scalarization a factor and a shift an objective and the weight of their sum."""
    if goals == 0:
        return 0
    if kind == AK_Q_NPAREGO:
        return 2 * goals + 1
    if kind == AK_Q_NEHVI:
        return goals + s * 2 * cells * goals
    return goals + 2 * cells * goals + s * goals * f


def front_places(m: Int, n: Int, d: Int, f: Int, s: Int, volume: Int) -> List[Int]:
    """Where an acquisition function's parts begin: the bounds, the model, the front's points, means, L^-1 k, factor, the two numbers a sample,
    its normal numbers, the boxes (`volume` words), which point given each of the front's is; last the words of all."""
    var sizes: List[Int] = [AH_LEN, 2 * m, model_words(m, n, d), f * d, m * f, m * f * n, m * f * f, s, s, s * m * f, volume, f]
    var places = List[Int](capacity=len(sizes))
    var at = 0
    for k in range(len(sizes)):  # small-loop(the parts)
        at += sizes[k]
        places.append(at)
    return places^
