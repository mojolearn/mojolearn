# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF ONE CALL of mojolearn.manifoldopt, a leaf: a manifold's table, the ints a call's bodies read (`MH_*`, int32), the numbers
(`NU_*`, a float64's bits a word), the instructions of a manifold's operations (`MI_*`) and a solver's scalars (`SC_*`).

A MANIFOLD IS A TABLE of MT_WORDS whole numbers a factor: [kind, first size, second size, third size, copies, retraction]. A product's table is
its factors' rows. A point is the factors' numbers one after another, a matrix row by row.

AN OPERATION OF A MANIFOLD IS A TAPE: a list of matrix instructions over a unit's registers, written once a call on the host
(manifoldopt/manifolds.mojo) and run by one interpreter (manifoldopt/tape_cells.mojo) in a unit's one thread. So a kernel holds each matrix
body once whatever the manifold is, a product is its factors' tapes one after another, and the derivative of every operation is the
interpreter's tangent sweep."""

from std.sys import is_defined

comptime PW = MutPointer[UInt64, MutAnyOrigin]
comptime PI = MutPointer[Int32, MutAnyOrigin]

# ---- a manifold's table
comptime MT_WORDS = 6
comptime MK_EUCLIDEAN = 0       # n x p numbers
comptime MK_POSITIVE = 1        # n x p positive numbers, a copy a matrix
comptime MK_OBLIQUE = 2         # n x p, unit columns; the sphere is one column
comptime MK_STIEFEL = 3         # n x p, orthonormal columns
comptime MK_GRASSMANN = 4       # the spans of them
comptime MK_ROTATIONS = 5       # n x n, orthogonal, determinant 1; a tangent is a skew matrix W, the direction X W
comptime MK_UNITARY = 6         # n x n x 2 (real and imaginary parts), unitary; a tangent is skew-Hermitian
comptime MK_SPD = 7             # n x n, symmetric positive definite, the affine-invariant metric
comptime MK_PSD_RANK = 8        # n x k, Y standing for Y Y'
comptime MK_ELLIPTOPE = 9       # n x k with unit rows, Y standing for the correlation matrix Y Y'
comptime MK_FIXED_RANK = 10     # u (m x k), s (k), vt (k x n), standing for u diag(s) vt
comptime MK_COUNT = 11
comptime RETR_QR = 0
comptime RETR_POLAR = 1

# ---- a problem as one array of int64 words (manifoldopt/problem.mojo): the head, the manifold's table, the extents of args, args' numbers (two
# words each), the words of the cost's plan, and the numbers that float32 rounded in it (a place and two words each)
comptime MP_MAGIC = 0
comptime MP_FACTORS = 1
comptime MP_PLAN = 2
comptime MP_LITERALS = 3
comptime MP_ARGS = 4         # numbers
comptime MP_RANK = 5         # the axes of args
comptime MP_HEAD = 6
comptime MP_MAGIC_WORD = -1312  # (no manifold's kind)

# ---- the instructions: op, dst, a, b, r, k, c, f
comptime MI_WORDS = 8
comptime MI_PROD = 1     # dst (r x c) = op(a) op(b) over k terms; f bit 0: a is transposed, bit 1: b is
comptime MI_LIN = 2      # dst[i] = a[i] + num[f] w[k] b[i], i < r; a < 0: no a; k < 0: no scalar
comptime MI_HAD = 3      # dst[i] = a[i] b[i]; f = 1: a[i] / b[i]
comptime MI_DOTS = 4     # dst[g] = the sum over k terms of a b in group g < r; f = 0: a group is a row, 1: a column
comptime MI_SPREAD = 5   # dst = a times the scalar b[g] of its group (MI_DOTS' groups)
comptime MI_MAP = 6      # dst[i] = the function f (MF_*) of a[i]
comptime MI_SYM = 7      # dst = (a + a') / 2, n = r; f = 1: (a - a') / 2
comptime MI_PUT = 8      # an r x c block: dst with rows of k words, a with rows of f
comptime MI_EYE = 9      # dst = a + num[f] I, n = r; a < 0: no a
comptime MI_QR = 10      # dst (r x c) = the Q of a, R's diagonal positive; b: 2 c c words, R first
comptime MI_SYMF = 11    # dst = the function f of the symmetric a, n = r; b: 4 n n + 2 n words; k = 1: a's eigenvalues and vectors stand there already
comptime MI_SOLVE = 12   # dst (r x c) = a^-1 b, a symmetric positive definite; k: r r words
comptime MI_LYAP = 13    # dst solves a X + X a = b, a symmetric, n = r; k: 4 n n + n words
comptime MI_EXPM = 14    # dst = exp(a), n = r; b: 3 n n words
comptime MI_SVD = 15     # a (r x c): dst (r x k) the left vectors; b: s (k), v (c x k), then the workspace (`svd_words`)
comptime MI_DET = 16     # dst = a (r x r) with its first two columns exchanged where its determinant is below 0; b: r r words
comptime MI_FILL = 17    # dst[i] = num[f], i < r
comptime MI_WIDER = 18   # dst (2 r x 2 r) = the real form of the complex a (r x r x 2)
comptime MI_NARROW = 19  # and back
comptime MI_GAPS = 20    # dst (r x r) = 1 / (a_j^2 - a_i^2), 0 on the diagonal
comptime MI_DIAG = 21    # dst (r x r) = diag(a)
comptime MI_TURN = 22    # dst (c x r) = a' of a (r x c)
comptime MI_PASS = 23    # (MO_SHOTS_END) where a[0] is under num[f] the next k instructions are not run
#: OWED A/B (lane w1442; w1357 13): -D MOJOLEARN_MANIFOLDOPT_FAST_SHOTS_END, default off. The Stiefel logarithm's shots end where the square of what
#: is left at the geodesic's end is under 2^-96, where the default takes all 41 (two exponentials each). BITS CHANGE, on every column alike: the
#: tangent is the last shot's that had something to mend; nothing was run
comptime MO_SHOTS_END = is_defined["MOJOLEARN_MANIFOLDOPT_FAST_SHOTS_END"]()
#: OWED A/B (lane w1442; w1357 14): -D MOJOLEARN_MANIFOLDOPT_FAST_LIVE_PACKED, default off. On the device, a round of a cost that calls the library
#: evaluates the problems that go on alone, packed side by side, where the default evaluates every problem of the range to the end. It copies a
#: unit's question and answer twice a round, and the session loads the program once more each time the count halves. The same words; nothing was run
comptime MO_LIVE_PACKED = is_defined["MOJOLEARN_MANIFOLDOPT_FAST_LIVE_PACKED"]()

# ---- the functions of a number (MI_MAP) and of a symmetric matrix (MI_SYMF)
comptime MF_SQRT = 0
comptime MF_RECIP = 1
comptime MF_EXP = 2
comptime MF_LOG = 3
comptime MF_ROOT_BELOW = 4   # 1 / sqrt(x)
comptime MF_COS_ROOT = 5     # cos(sqrt(x))
comptime MF_SINC_ROOT = 6    # sin(sqrt(x)) / sqrt(x)
comptime MF_ATANC_ROOT = 7   # atan(sqrt(x)) / sqrt(x)
comptime MF_KNOWN = 8        # x; 0 where it is not a number, or is infinite
comptime MF_CLOSE = 9        # 1 where x is under 2^-66, else not a number: the square of what an iteration left
# ---- the jobs
comptime JOB_TAPE = 0        # one operation of a manifold at each problem
comptime JOB_TAPE_PULL = 1   # the gradient through it: a unit a number of its arguments
comptime JOB_GRADIENT = 2    # the Riemannian gradient of a cost
comptime JOB_HESSIAN = 3     # its Riemannian Hessian along a tangent
comptime JOB_GRADIENT_PULL = 4
comptime JOB_HESSIAN_PULL = 5
comptime JOB_SOLVE = 6       # an optimizer
comptime JOB_OPTIMUM_PULL = 7  # the gradient through an optimum in the cost's parameters
comptime JOB_RANDOM = 8
comptime JOB_COST_PULL = 9   # the cost's own gradients, times the number given

# ---- the ints of a call
comptime MH_JOB = 0
comptime MH_WIDE = 1         # the registers' words; the tangents stand that far behind them
comptime MH_WORDS = 2        # a unit's words
comptime MH_SCRATCH = 3      # where the program's scratch begins in them
comptime MH_PLAN = 4         # where the program's plan lies in the numbers
comptime MH_SLOTS = 5        # the words of one evaluation's values
comptime MH_INPUTS = 6       # the program's inputs in numbers: the point's, then args'
comptime MH_POINT = 7        # a point's numbers
comptime MH_TANGENT = 8      # a tangent's
comptime MH_ARGS = 9
comptime MH_IN = 10          # five arrays: numbers, step from a problem's to the next's, register
comptime MO_INPUTS = 5
comptime MH_OUT = 25         # four answers: register, numbers
comptime MO_OUTPUTS = 4
comptime MH_SEG = 33         # the tapes: first instruction, count
comptime MO_SEGS = 24
comptime MH_METHOD = 81
comptime MH_BETA = 82
comptime MH_SEARCH = 83      # LINE_*
comptime MH_MAXITER = 84
comptime MH_MAXEVAL = 85
comptime MH_MAXTRY = 86
comptime MH_MININNER = 87
comptime MH_MAXINNER = 88
comptime MH_POPULATION = 89
comptime MH_DIFFERS = 90     # the Hessian's products are differences of gradients
comptime MH_EACH = 91        # the units of a problem: 1, or the numbers a pull is taken in
comptime MH_NORMALS = 92     # the register of the draws, and how many of each kind
comptime MH_DRAWS = 93
comptime MH_X = 94           # registers of a solver
comptime MH_XN = 95
comptime MH_EG = 96
comptime MH_EH = 97
comptime MH_VE = 98          # the direction of a Hessian's product, or its place's point
comptime MH_SC = 99          # the scalars
comptime MH_SWARM = 100      # the population's words
comptime MH_ONE = 101        # one particle's registers: its velocity, its own best place
comptime MH_TWO = 102
comptime MH_FIRST = 103      # the first phase (manifoldopt/solve_cells.mojo P_*)
comptime MH_BEST = 104
comptime MH_ARGS_AT = 105    # the register of args' numbers
comptime MH_GIVEN = 106      # the register of the gradient given, or of a Hessian's tangent
comptime MH_STARTS = 107     # the call has starting points
comptime MH_INS = 108        # then the instructions

# ---- the numbers of a call: a solver's settings, then the tapes' and the program's plan
comptime NU_GRAD = 0         # min_gradient_norm
comptime NU_STEP = 1         # min_step_size
comptime NU_SHRINK = 2       # contraction_factor
comptime NU_ENOUGH = 3       # sufficient_decrease
comptime NU_FIRST = 4        # initial_step_size
comptime NU_HOPE = 5         # optimism
comptime NU_ORTH = 6         # orth_value
comptime NU_KAPPA = 7
comptime NU_THETA = 8
comptime NU_RHO = 9          # rho_prime
comptime NU_REGULAR = 10     # rho_regularization times the unit of the values
comptime NU_RADIUS = 11      # Delta0
comptime NU_WIDEST = 12      # Delta_bar
comptime NU_REACH = 13       # the step of a difference of gradients
comptime NU_SELF = 14        # nostalgia, or reflection
comptime NU_ALL = 15         # social, or expansion
comptime NU_INWARD = 16      # contraction
comptime NU_SEED = 17        # the seed, a whole number
comptime NU_HEAD = 18

# ---- the methods
comptime SM_DESCENT = 0
comptime SM_CONJUGATE = 1
comptime SM_REGION = 2
comptime SM_SWARM = 3
comptime SM_SIMPLEX = 4
comptime LINE_BACK = 0
comptime LINE_ADAPTIVE = 1
comptime BETA_FR = 0
comptime BETA_HZ = 1
comptime BETA_HS = 2
comptime BETA_PR = 3
comptime BETA_LS = 4

# ---- how a run ended (`status`; manifoldopt_entry.mojo `_reason` in words)
comptime END_GRADIENT = 0
comptime END_ITERATIONS = 1
comptime END_EVALUATIONS = 2
comptime END_STEP = 3        # the step is under min_step_size
comptime END_BROKEN = 4      # a value or a gradient is not a number
comptime END_RUNS = -1

# ---- a solver's scalars: float64 words, and whole numbers from SC_PHASE on
comptime SC_COST = 0
comptime SC_COSTN = 1
comptime SC_GG = 2           # <grad, grad>, the current point's
comptime SC_DF0 = 3
comptime SC_ALPHA = 4
comptime SC_DD = 5           # <direction, direction>
comptime SC_STEP = 6
comptime SC_BETA = 7
comptime SC_BEFORE = 8       # the line search's memory: the last cost, or the last step
comptime SC_GGN = 9          # the products a tape leaves
comptime SC_P1 = 10
comptime SC_P2 = 11
comptime SC_P3 = 12
comptime SC_P4 = 13
comptime SC_P5 = 14
comptime SC_RADIUS = 15
comptime SC_ZR = 16
comptime SC_EE = 17
comptime SC_ED = 18
comptime SC_PP = 19
comptime SC_MODEL = 20
comptime SC_R0 = 21
comptime SC_TURN = 22        # the step of a difference
comptime SC_W1 = 23          # the swarm's weights; W1 of the trust regions: the residual's length at which an inner solve ends
comptime SC_W2 = 24
comptime SC_W3 = 25
comptime SC_PHASE = 26
comptime SC_ITER = 27
comptime SC_EVALS = 28
comptime SC_TRY = 29
comptime SC_INNER = 30
comptime SC_END = 31         # END_* + 1; 0 while it runs
comptime SC_KEPT = 32        # the line search has a memory
comptime SC_WHY = 33         # why the inner solve ended
comptime SC_WANT = 34        # the evaluation asked: EVAL_*
comptime SC_AT = 35          # the particle in hand
comptime SC_LEADER = 36
comptime SC_LEN = 37

comptime EVAL_NONE = 0
comptime EVAL_VALUE = 1      # the cost at XN
comptime EVAL_GRADIENT = 2   # and its gradient, into EG
comptime EVAL_PRODUCT = 3    # the Hessian's product along VE at the last gradient's point, into EH
comptime EVAL_BESIDE = 4     # the gradient at the point in VE, into EH
comptime EVAL_STANDS = 5     # the gradient at XN, whose cost the evaluation before this one made, into EG: the program is not run there again

comptime WHY_MAX = 0
comptime WHY_NEGATIVE = 1
comptime WHY_RADIUS = 2
comptime WHY_TARGET = 3
comptime WHY_MODEL = 4

# ---- the tapes of a solver
comptime SG_MAIN = 0         # the one tape of JOB_TAPE and the jobs without a loop
comptime SG_TAKE = 1         # the first point: X, G, GG, D = -G
comptime SG_LINE = 2         # DF0, DD
comptime SG_RESET = 3        # D = -G
comptime SG_TRY = 4          # XN = retr(X, ALPHA D)
comptime SG_TURN = 5         # the conjugate direction's products
comptime SG_NEXT = 6         # D = -GN + BETA D
comptime SG_OPEN = 7         # the inner solve begins
comptime SG_ALONG = 8        # VE from the inner direction
comptime SG_PRODUCT = 9      # HD, <D, HD>
comptime SG_EDGE = 10        # eta to the region's edge
comptime SG_AHEAD = 11       # the next eta, and its model
comptime SG_REST = 12        # it is taken; the residual
comptime SG_TURNED = 13      # the next inner direction
comptime SG_PROPOSE = 14     # XN = retr(X, eta)
comptime SG_OMEGA = 15       # the optimum's right side
comptime SG_ANSWER = 16
comptime SG_DRAW = 17        # XN from the draws
comptime SG_FLY = 18         # a particle's move
comptime SG_FLOWN = 19       # and its velocity
comptime SG_PULL = 20        # a centroid's sum: P1 weighs a point's logarithm
comptime SG_CENTRE = 21      # the centroid moved
comptime SG_AWAY = 22        # XN = retr(centroid, ALPHA V)
comptime SG_HALVE = 23       # XN = the middle of the leader and a point


@always_inline
def mo(spec: PI, w: Int) -> Int:
    return Int(spec[unsafe_offset=w])
