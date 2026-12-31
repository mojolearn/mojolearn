# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF A LEAST-SQUARES SOLVE THAT STAYS WHERE IT RUNS (lane w1328, 2026-12-31), a leaf: the places of one solve's
numbers in its STRIP, one block of float32 words that lies on the library's own column (a device buffer in a GPU library, a
list in a CPU one) from the start of least_squares, leastsq, curve_fit or root(method='lm') to its answer.

  the head     DH_LEN words: what the method decides by (the status, the radius, the damping, the costs, the counts, the
               bounds of More's walk), then the call's settings, written once. The first DH_READ of them are all that the
               host reads between two launches: the order of the launches is its own, the unknowns are not.
  the vectors  DV_COUNT of n words each behind the head (`dv_at`): the point, the trial point, the scale, the bounds, and
               what each method works in. The three steps of trf's `select_step` lie one behind another (DV_PH, DV_AH,
               DV_RH), and so do the plane's two directions (DV_Q0, DV_Q1): the products of their images are asked of the
               column at once (optimize/lsq_model.mojo `curves`).

Whole numbers (the counts, the status, the codes) are float32 VALUES here, exact below 2^24, which max_nfev and the unknowns'
count stay under (optimize/lsq_fn_entry.mojo `_MOST`, optimize/lsq_body.mojo LSQ_QR_MOST_COLUMNS). The free columns of
dogbox, which index a matrix, are int32 words of their own (optimize/lsq_model.mojo `LsqWords.free`).

No code but `dv_at`: the cells that read these words are optimize/lsq_drive_cells.mojo's, the one launch-free body of every
column; optimize/lsq_small.mojo's step reads the radius and writes its step here too."""

# ---- the head: what a stage leaves for the next one, and for the host's order of launches
comptime DH_STATUS = 0      # -1 the solve goes on; scipy's status; -2 the start's residuals are not finite
comptime DH_NEXT = 1        # what follows the trial just judged (DN_*)
comptime DH_GO = 2          # 1: More's walk asks for a damped solve, with the root DH_ROOT
comptime DH_ROOT = 3
comptime DH_NEED = 4        # dogbox: 1: the free columns have not full rank: their solve is made again, with DH_RIDGE
comptime DH_NFEV = 5
comptime DH_NJEV = 6
comptime DH_COST = 7        # at x
comptime DH_COST_TRY = 8    # at the trial point, with |r| there and whether its residuals are finite
comptime DH_NORM_TRY = 9
comptime DH_FINITE = 10
comptime DH_OPTIMALITY = 11
comptime DH_DELTA = 12      # the radius
comptime DH_ALPHA = 13      # the damping the last step ended with (MINPACK's par)
comptime DH_BENT = 14       # |J diag(d) p|^2 of the step, -1 where its solve does not say
comptime DH_PREDICTED = 15
comptime DH_LENGTH = 16
comptime DH_FALLEN = 17
comptime DH_X_SIZE = 18
comptime DH_THETA = 19
comptime DH_GN = 20         # |D g|, of the walk
comptime DH_FNORM = 21      # lm: |r| at x, |x / d|, the first iteration, whether the model is x's
comptime DH_XNORM = 22
comptime DH_FIRST = 23
comptime DH_FRESH = 24
comptime DH_S_FULL = 25     # optimize/lsq_region.mojo `RegionStart`
comptime DH_S_SIZE = 26
comptime DH_S_TURNED = 27
comptime DH_S_BENT = 28
comptime DH_W_ALPHA = 29    # optimize/lsq_region.mojo `RegionWalk` (its delta is DH_DELTA), and its trials so far
comptime DH_W_LOWER = 30
comptime DH_W_UPPER = 31
comptime DH_W_TRIALS = 32
comptime DH_INSIDE = 33     # trf with bounds: the step stays inside them; else the reflected step's interval
comptime DH_LOW = 34
comptime DH_HIGH = 35
comptime DH_KEPT = 36       # dogbox: the free columns, their widest norm, the ridge of a second solve
comptime DH_WIDEST = 37
comptime DH_RIDGE = 38
comptime DH_QA = 39         # dogbox: the Cauchy step's quadratic
comptime DH_QB = 40
comptime DH_REGION = 41     # dogbox: the trust region's own side stopped the step
comptime DH_OUTSIDE = 42    # the start lies outside the bounds
comptime DH_RANK = 43       # the last model's Jacobian has full rank
comptime DH_P_GG = 44       # tr_solver='lsmr': the plane of the gradient and LSMR's step
comptime DH_P_SIZE = 45
comptime DH_P_B00 = 46
comptime DH_P_B01 = 47
comptime DH_P_B11 = 48
comptime DH_P_G0 = 49
comptime DH_P_G1 = 50
comptime DH_P_TWO = 51
#: the words the host reads after a stage (all above this line)
comptime DH_READ = 52
# ---- the settings: written once, before the first launch
comptime DS_FTOL = 52
comptime DS_XTOL = 53
comptime DS_GTOL = 54
comptime DS_MAX_NFEV = 55
comptime DS_JAC = 56        # x_scale='jac'
comptime DS_BOUNDED = 57
comptime DS_LOSS = 58       # optimize/lsq_cells.mojo LOSS_*
comptime DS_F_SCALE = 59
comptime DS_FACTOR = 60     # lm: the first radius over |x / d|
comptime DS_LM = 61         # 1: D is the model's own diagonal (lm), else the strip's DV_D
comptime DS_DAMP = 62       # tr_options: LSMR's damp, and trf's regularize
comptime DS_REGULARIZE = 63
#: tr_solver='lsmr': the 2 x 2 matrix, the step and the rotation of one plane step (optimize/lsq_lsmr_body.mojo `plane_step`)
comptime DH_PLANE = 64
comptime DH_PLANE_WORDS = 14
comptime DH_LEN = 80

# ---- DH_NEXT
comptime DN_RADIUS = 0  # the trial did not lower the cost: another step, from the radius and the damping just set
comptime DN_MODEL = 1   # x moved: the model at the new x
comptime DN_END = 2
comptime DN_CURVE = 3   # the trial is not judged yet: the step's solve did not say its image's square (DH_BENT below 0)

# ---- the vectors, n words each
comptime DV_X = 0
comptime DV_XN = 1
comptime DV_SCALE = 2
comptime DV_LO = 3
comptime DV_HI = 4
comptime DV_D = 5
comptime DV_DIAG = 6
comptime DV_GH = 7       # D g; dogbox: g, 0 for a held variable
comptime DV_PH = 8
comptime DV_AH = 9
comptime DV_RH = 10
comptime DV_STEP = 11
comptime DV_TP = 12
comptime DV_V = 13
comptime DV_DV = 14
comptime DV_NEWTON = 15  # the Gauss-Newton solve's s (the damped solves write over the model's own); dogbox's Newton step
comptime DV_DIFF = 16
comptime DV_LOW = 17
comptime DV_HIGH = 18
comptime DV_HIT = 19     # dogbox: the bound that stopped a variable; at the end: the active mask's codes
comptime DV_ON = 20
comptime DV_HELD = 21
comptime DV_Q0 = 22
comptime DV_Q1 = 23
comptime DV_C = 24
comptime DV_COUNT = 25

# ---- the stages (optimize/lsq_drive_cells.mojo `drive_cell`)
comptime ST_START = 0
comptime ST_BEGIN = 1
comptime ST_JUDGE = 2
comptime ST_LM_MODEL = 3
comptime ST_LM_DECIDE = 4
comptime ST_LM_END = 5
comptime ST_TRF_FIRST = 6
comptime ST_TRF_MODEL = 7
comptime ST_REGION = 8
comptime ST_SELECT_A = 9
comptime ST_SELECT_B = 10
comptime ST_TRF_DECIDE = 11
comptime ST_DOG_FIRST = 12
comptime ST_DOG_MODEL = 13
comptime ST_DOG_RANK = 14
comptime ST_DOG_NEWTON = 15
comptime ST_DOG_DECIDE = 16
comptime ST_PLANE_A = 17
comptime ST_PLANE_B = 18
comptime ST_PLANE_C = 19
comptime ST_PLANE_D = 20
comptime ST_PLANE_STEP = 21
comptime ST_ACTIVE = 22
comptime ST_RANK = 23

# ---- a stage's options (a launch's one int of them)
comptime OPT_WALK = 1     # the step is More's walk in launches (many unknowns, or a CPU library): its start follows here
comptime OPT_CURVED = 2   # the products of the step's image, which its solve did not say, lie at the launch's `pairs_at`
comptime OPT_AGAIN = 4    # lm's end: the model was made once more, at the last x
comptime OPT_LSMR = 8     # the step is the plane's, or dogbox's Newton step LSMR's
comptime OPT_INSIDE = 16  # the start: a point on a bound is moved inside (trf)


@always_inline
def dv_at(n: Int, v: Int) -> Int:
    """Where vector v of a strip of n unknowns starts."""
    return DH_LEN + v * n


@always_inline
def drive_words(n: Int) -> Int:
    """The float32 words of one solve's strip."""
    return DH_LEN + DV_COUNT * n
