# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF ONE CALL of variational inference, a leaf: the codes of supports, laws, guides, losses and optimizers, the
call's ints (VS_*, then the places VO_* of its parts in the one run of float32 words, then a row a site and a row an input
of the data), the launches (ST_*), and the two packed objects' heads (MM_*, GM_*, PM_*). Written by vi/solve.mojo and
vi/packed.mojo, read by the bodies on every column (vi/cells.mojo). No state."""

comptime IP = MutPointer[Int32, MutAnyOrigin]

# ---------------------------------------------------------------- the codes
#: a site's support, and with it the map from the unconstrained numbers u to the site's x (vi/sites.mojo)
comptime SUP_REAL = 0
comptime SUP_POSITIVE = 1
comptime SUP_UNIT = 2
comptime SUP_INTERVAL = 3
comptime SUP_ORDERED = 4
comptime SUP_SIMPLEX = 5
#: a site's declared prior: a normal law of x, or of log x
comptime LAW_NONE = 0
comptime LAW_NORMAL = 1
comptime LAW_LOGNORMAL = 2

comptime GK_NORMAL = 0        # AutoNormal
comptime GK_FULL = 1          # AutoMultivariateNormal; and what a Laplace approximation is once its scale is known
comptime GK_LOW_RANK = 2      # AutoLowRankMultivariateNormal
comptime GK_DELTA = 3         # AutoDelta
comptime GK_LAPLACE = 4       # AutoLaplaceApproximation
comptime GK_PROGRAM = 5       # Guide: the caller's programs

comptime LS_TRACE = 0
comptime LS_MEAN_FIELD = 1
comptime LS_RENYI = 2
comptime LS_GRAPH = 3         # the score-function form

comptime OP_ADAM = 0
comptime OP_CLIPPED_ADAM = 1
comptime OP_SGD = 2
comptime OP_MOMENTUM = 3

#: the counter's fourth word of this family's draws (randstreams/stream.mojo): 1 to 4 are mcrisk's, 5 sde's, 6 sampling's
comptime VI_PURPOSE_DRAW = UInt32(8)     # a particle's noise
comptime VI_PURPOSE_ROWS = UInt32(9)     # the rows of a minibatch
comptime VI_PURPOSE_PREDICT = UInt32(10)  # a predictive program's noise

# ---------------------------------------------------------------- the call's ints
comptime VS_K = 0             # the latent sites
comptime VS_D = 1             # their unconstrained numbers together
comptime VS_X = 2             # their numbers
comptime VS_P = 3             # the guide's parameters
comptime VS_S = 4             # the particles of a step, or the samples of a call
comptime VS_NE = 5            # the noise numbers of a particle
comptime VS_NA = 6            # the numbers of the data an evaluation reads
comptime VS_NF = 7            # those the caller gave (more, where the rows are subsampled)
comptime VS_NI = 8            # the inputs of the data (rows subsampled; else 0)
comptime VS_N = 9             # the rows of the data
comptime VS_B = 10            # the rows of a minibatch
comptime VS_KIND = 11
comptime VS_RANK = 12
comptime VS_LOSS = 13
comptime VS_OPTIM = 14
comptime VS_SCORE = 15        # 1: the guide's draw is not differentiated, its log density is
comptime VS_UNIFORM = 16      # 1: the noise is uniform on [0, 1)
comptime VS_STABLE = 17       # 1: a step whose loss or gradient is not finite is not taken
comptime VS_NATURAL = 18      # 1: the call was given the parameters themselves (a scale), not the optimizer's numbers
comptime VS_HAS_PRIOR = 19    # 1: the prior is a program beside the likelihood's
comptime VS_ENTROPY = 20      # 1: the gradient of a loss; 0: the pull of a draw, which has no entropy's part
comptime VS_MARGINAL = 21     # 1: the noise is one standard quantile a sample, times each number's own deviation
comptime VS_PLAN = 22         # the programs' plans: the log density, the prior, the guide's draw, the guide's density; -1: none
comptime VS_PLAN_PRIOR = 23
comptime VS_PLAN_DRAW = 24
comptime VS_PLAN_DENSITY = 25
comptime VS_PLAN_PREDICT = 26
comptime VS_NOISE = 27        # the noise numbers of a predictive program's evaluation
comptime VS_M = 28            # its answers
comptime VS_PN = 29           # the parameters as the caller has them: P, but of AutoDelta the sites' numbers X

# ---- the places of the parts, in float32 words
comptime VO_STATE = 32        # the optimizer's numbers P, its two moments P each, the steps taken, the seed's two halves
comptime VO_C = 33            # the parameters themselves (P): a scale and not its logarithm
comptime VO_BOUNDS = 34       # a site's lower and upper end
comptime VO_PRIOR_LOC = 35    # the declared priors (D each; a scale of 0 where none)
comptime VO_PRIOR_SCALE = 36
comptime VO_NUM = 37          # the settings (VN_*)
comptime VO_ARGS = 38
comptime VO_BATCH = 39
comptime VO_EPS = 40
comptime VO_U = 41
comptime VO_XS = 42
comptime VO_R1V = 43          # the log density's program: its value and gradient a particle
comptime VO_R1G = 44
comptime VO_R2V = 45          # the prior's
comptime VO_R2G = 46
comptime VO_GX = 47           # the gradient of the log joint in x
comptime VO_GU = 48           # and in u
comptime VO_LS = 49           # a particle's and site's part of the log joint: the declared prior, the map's Jacobian
comptime VO_LP = 50
comptime VO_LQ = 51
comptime VO_LQG = 52          # the guide's density program: its gradient in the parameters and in x
comptime VO_OM = 53           # the particles' weights
comptime VO_FS = 54           # the score-function form's factor a particle
comptime VO_GA = 55           # the gradient in the data a particle
comptime VO_GP = 56           # the pull of the guide's draw program a particle
comptime VO_GRAD = 57         # the gradient of the loss in the parameters themselves
comptime VO_LOSS = 58
comptime VO_KL = 59           # a declared site's divergence
comptime VO_FLAG = 60         # 1 where a step's numbers are finite
comptime VO_M = 61            # the low-rank guide: I + W' D^-2 W and its Cholesky factor, then half of log det Sigma
comptime VO_BW = 62           # Sigma^-1 W
comptime VO_DG = 63           # the diagonal of Sigma^-1; a marginal deviation (quantiles)
comptime VO_PJ = 64           # W' D^-2 x a particle
comptime VO_AV = 65           # Sigma^-1 x a particle
comptime VO_QV = 66           # W' Sigma^-1 x a particle
comptime VO_H = 67            # the Laplace approximation: minus the Hessian, then its factor
comptime VO_TRIL = 68         # and the scale's triangle
comptime VO_ONE = 69          # the number 1
comptime VO_POINT = 70        # a whole point, or a whole gradient, side by side for one replay
comptime VO_OUT = 71          # a predictive program's answers
comptime VO_GIVEN = 72        # a gradient the caller gave
comptime VO_FULL = 73         # the gradient in the data as the caller gave them
comptime VO_CHUNKS = 74       # the parts of the finite test
comptime VO_WIDE = 75         # a replay of every particle at once: S ones, the inputs' numbers side by side, their gradients
# ---- the derivative of a run (vi/adjoint_cells.mojo)
comptime VO_HIST = 76         # the 3 P numbers of the state before each step, and after the last
comptime VO_LAM = 77          # the gradient in a state, and three zeros
comptime VO_TURN = 78         # the gradient that reaches a step's own gradient: the direction of the difference
comptime VO_UP = 79           # a gradient in the state's numbers
comptime VO_MOST = 80         # the largest numbers of the direction and of the state, by runs; then the difference's reach
comptime VO_GLOSS = 81        # the gradient given in each step's loss
comptime VO_YBAR = 82         # the gradient in the data, added up
comptime VO_YUP = 83          # and at the upper point of a difference
comptime VO_GSTATE = 84       # the gradient given in the last state
comptime VO_TAILS = 85        # with stable_update: the count and the seed's lower half before each step
comptime VO_DEALT = 86        # the rows of a step's minibatch, int32 words
comptime VO_TAPE = 87         # the Laplace approximation: the values and the adjoints of the density's program at the mode, then the prior's
comptime VO_KEPT = 88         # a run's derivative: a row a step, its gradient (P), its two numbers VN_RATE and VN_ROOT, its flag
comptime VO_LOGS = 89         # of several particles drawn by a normal guide: the logarithms of its D scales (written by ST_PLACE); 0: none
comptime VO_PARTS = 90        # of more than WEIGH_RUN particles: a number a run of them, twice
comptime VS_LEN = 91
#: the particles one thread adds up in order. A step of more adds their runs' sums in order: the same words on every column
comptime WEIGH_RUN = 256

# ---- a site's row, from VS_LEN on
comptime SI_SUPPORT = 0
comptime SI_X = 1             # its first number in x
comptime SI_NX = 2
comptime SI_U = 3             # and in u
comptime SI_NU = 4
comptime SI_LAW = 5
comptime SI_LEN = 6
# ---- an input of subsampled data, behind the sites: the numbers of a row, its first in the batch, its first in the data
comptime AI_ROW = 0
comptime AI_BATCH = 1
comptime AI_FULL = 2
comptime AI_LEN = 3

# ---- the settings
comptime VN_STEP = 0
comptime VN_B1 = 1
comptime VN_B2 = 2
comptime VN_EPS = 3
comptime VN_CLIP = 4
comptime VN_MOMENTUM = 5
comptime VN_ALPHA = 6
comptime VN_SCALE = 7         # the rows over the minibatch's
comptime VN_RATE = 8          # this step's own: Adam's step over 1 - b1^t, and sqrt(1 - b2^t) (written by ST_WEIGH)
comptime VN_ROOT = 9
comptime VN_LEN = 10

#: the state's words beside the 3 P numbers: the steps taken and the seed's halves, whole numbers below 2^24 held as values
comptime ST_WORDS = 3
comptime SEED_HALF = 16777216
#: the most steps a state counts
comptime MOST_STEPS = 16777216
#: the parameters one thread of the finite test reads
comptime FLAG_RUN = 1024

# ---------------------------------------------------------------- the launches
comptime ST_NATURAL = 0       # unit: a parameter. A scale out of its logarithm
comptime ST_NATURAL_SITE = 1  # a site of AutoDelta: its value out of u
comptime ST_ROWS = 2          # a number of the minibatch
comptime ST_NOISE = 3         # a noise number
comptime ST_PLACE = 4         # a particle's unconstrained number
comptime ST_SITE = 5          # a particle's site: x out of u
comptime ST_VALUE = 6         # a particle: the model's programs, values and gradients
comptime ST_BACK = 7          # a particle's site: the gradient in x and u, the site's part of the log joint
comptime ST_JOINT = 8         # a particle: its log joint and the guide's log density
comptime ST_KL = 9            # a site
comptime ST_WEIGH = 10        # one: the loss and the particles' weights
comptime ST_GRAD = 11         # a parameter
comptime ST_CHUNK = 12        # FLAG_RUN parameters: whether their gradients are finite
comptime ST_FLAG = 13         # one: whether every one is, and the loss
comptime ST_STEP = 14         # a parameter: the optimizer's step
comptime ST_COUNT = 15        # one: the steps taken
comptime ST_LR_GRAM = 16      # the low-rank guide: an entry of I + W' D^-2 W
comptime ST_LR_FACTOR = 17    # one: its Cholesky factor
comptime ST_LR_ROW = 18       # a row of Sigma^-1 W, and the diagonal
comptime ST_LR_PROJECT = 19   # a particle's number of W' D^-2 x
comptime ST_LR_SOLVE = 20     # a particle's number of Sigma^-1 x
comptime ST_LR_TURN = 21      # a particle's number of W' Sigma^-1 x
comptime ST_DRAW = 22         # a particle: the guide's own draw
comptime ST_DENSITY = 23      # a particle: the guide's own density, value and gradient
comptime ST_PULL = 24         # a particle: the pull of its draw
comptime ST_HESSIAN = 25      # a column of minus the Hessian
comptime ST_DIFFER = 26       # an entry of it from two gradients
comptime ST_PIVOT = 27        # one: a pivot of its factor
comptime ST_COLUMN = 28       # a row of a column of the factor
comptime ST_TRIANGLE = 29     # a column of the scale
comptime ST_NUDGE = 30        # a number of a point beside the mode
comptime ST_DATA = 31         # a number of the data an evaluation read: its gradient
comptime ST_FILL = 32         # a word: one whole number
comptime ST_COPY = 33         # a word
comptime ST_DEVIATION = 34    # a number's marginal deviation
comptime ST_PREDICT = 35      # a sample: the predictive program
comptime ST_PREDICT_PULL = 36
comptime ST_SUM = 37          # a number summed over the samples
comptime ST_STATE_PULL = 38   # a parameter: a gradient in it as one in the state
comptime ST_LAPLACE_OUT = 39  # a parameter of the Laplace approximation as AutoMultivariateNormal has it
comptime ST_BACK_PULL = 40    # a particle's site: the pull of x to u alone
comptime ST_COTANGENT = 41    # a particle's number of what the caller's draw is pulled with
comptime ST_ASIDE = 42        # a number of an input at a particle: rows to side by side, or back
comptime ST_MOVED = 43        # a parameter: its gradient as one in the state's number
comptime ST_OPT_PULL = 44     # a parameter: the optimizer's step backward
comptime ST_MOST = 45         # FLAG_RUN parameters: the largest of the direction and of the state
comptime ST_REACH = 46        # one: how far along the direction the two points of the difference are
comptime ST_SHIFT = 47        # a parameter: the state at one of them
comptime ST_CURVE = 48        # a number: the difference of two gradients over the points' distance, added
comptime ST_ADD = 49          # a number: another times a weight, added
comptime ST_DEAL = 50         # a row of the minibatch: which of the data's rows it is
comptime ST_TAPE = 51         # a program at the mode (0 the density's, 1 the prior's): its values and adjoints, which ST_HESSIAN reads
comptime ST_PARTS = 52        # a run of WEIGH_RUN particles: its part of what ST_WEIGH adds, or its weights

# ---------------------------------------------------------------- the packed objects, int32 words
#: the first word of each: no other packed object of the library begins with it
comptime MM_MAGIC_WORD = 1296910128
comptime GM_MAGIC_WORD = 1196247344
comptime MM_MAGIC = 0
comptime MM_K = 1
comptime MM_NARGIN = 2        # the inputs behind the sites
comptime MM_DATA_SIZE = 3     # 0: every row is read
comptime MM_SUBSAMPLE = 4
comptime MM_LEN = 5
comptime GM_MAGIC = 0
comptime GM_KIND = 1
comptime GM_K = 2
comptime GM_RANK = 3
comptime GM_NOISE = 4         # the noise numbers of a draw of the caller's guide
comptime GM_UNIFORM = 5
comptime GM_SCORE = 6
comptime GM_NINIT = 7         # the numbers of the start
comptime GM_SCALE = 8         # init_scale's bits
comptime GM_LEN = 9
#: a site in either: its support, its numbers, its law, the bits of its two ends
comptime PS_LEN = 5
#: a program's head: whether it is given, whether it is replayed, its answers, its inputs, the bytes of its path, the words of its plan, a 0
comptime PP_LEN = 7


@always_inline
def vs(spec: IP, k: Int) -> Int:
    """One of the call's ints."""
    return Int(spec[unsafe_offset=k])


@always_inline
def weigh_runs(samples: Int) -> Int:
    return (samples + WEIGH_RUN - 1) // WEIGH_RUN


@always_inline
def tri_place(i: Int, j: Int) -> Int:
    """Where entry (i, j), j <= i, of a lower triangle kept row by row stands."""
    return i * (i + 1) // 2 + j


def parameters_of(kind: Int, d: Int, rank: Int, own: Int) -> Int:
    """The numbers the optimizer moves for a guide of d unconstrained numbers (`own`: a caller's guide's)."""
    if kind == GK_NORMAL:
        return 2 * d
    if kind == GK_FULL:
        return d + d * (d + 1) // 2
    if kind == GK_LOW_RANK:
        return d + d * rank + d
    if kind == GK_PROGRAM:
        return own
    return d


def noise_of(kind: Int, d: Int, rank: Int, own: Int) -> Int:
    """The noise numbers of one of its draws."""
    if kind == GK_NORMAL or kind == GK_FULL:
        return d
    if kind == GK_LOW_RANK:
        return rank + d
    if kind == GK_PROGRAM:
        return own
    return 0
