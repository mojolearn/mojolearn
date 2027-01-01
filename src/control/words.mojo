# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF ONE TRAJECTORY CALL (lane w1296), a leaf: the call's description (CI_*, int32 words from 0 on: its extents, then where each
array stands among the 64-bit words, CW_*), the per-problem int32 words behind it, and the steps (CT_*) that control/traj_cells.mojo runs over
them. Written by control/traj_run.mojo.

THE LAYOUT. B problems, a horizon of T stages, n states, m controls, z = n + m, k further numbers of the programs (args) in `rows` rows. A stage
array holds B (T + 1) stages, problem by problem; the last stage is the terminal one, whose control part is not read. A matrix is row-major."""

comptime CI_B = 0
comptime CI_T = 1
comptime CI_N = 2
comptime CI_M = 3
comptime CI_K = 4
comptime CI_ROWS = 5         # args' rows: 1, or one a stage (the last one is held past the end)
comptime CI_TRIES = 6        # the step lengths tried together
comptime CI_BOUNDED = 7
comptime CI_STEPS = 9        # the closed loop's steps

# ---- where a program's plan stands among the 64-bit words (-1: none)
comptime CW_F = 10           # the dynamics
comptime CW_L = 11           # the stage cost
comptime CW_E = 12           # the terminal cost
# ---- where an array stands among them
comptime CW_ARGS = 13        # rows x k
comptime CW_X0 = 14          # B x n
comptime CW_LO = 15          # T x m
comptime CW_HI = 16
comptime CW_X = 17           # B x (T + 1) x n: the trajectory
comptime CW_U = 18           # B x T x m
comptime CW_J = 19           # B: its cost
comptime CW_FZ = 20          # B x T x (n, z): the dynamics' derivative
comptime CW_G = 21           # B x (T + 1) x z: the cost's gradient
comptime CW_H = 22           # B x (T + 1) x (z, z): its second derivative, and the dynamics' weighed by a costate
comptime CW_GAIN = 23        # B x T x m x (1 + n): the step k, then the gain K
comptime CW_VALUE = 24       # B x (n n + n): the value function's second and first derivative where the sweep stands
comptime CW_XA = 25          # B x tries x (T + 1) x n: the trajectories tried
comptime CW_UA = 26
comptime CW_JA = 27
comptime CW_ALPHA = 28       # tries
comptime CW_MOOD = 29        # B x 4: mu, the step's predicted change, its largest number, the tolerance; then one word: what rounding hides
comptime CW_LAM = 30         # B x (T + 1) x n: the costates
comptime CW_ASK = 31         # B x (T + 1) x z: the gradient given, of the adjoint
comptime CW_DZ = 32          # B x (T + 1) x z
comptime CW_DL = 33          # B x (T + 1) x n
comptime CW_PART = 34        # B x (T + 1) x k: a stage's share of the gradient in args
comptime CW_SUB = 35         # B x rows x k
comptime CW_BAR = 36         # rows x k
comptime CW_CARRY = 37       # 2 x B x n: what a closed loop's later steps ask of the state a step leads to, and of the step's own
comptime CW_CX = 38          # B x (steps + 1) x n: the closed loop's states
comptime CW_CU = 39          # B x steps x m
comptime CW_PX = 40          # steps x B x (T + 1) x n: every step's plan, kept for the gradient
comptime CW_PU = 41
comptime CW_CXBAR = 42       # the gradients given in the closed loop's states and controls
comptime CW_CUBAR = 43
comptime CW_SCRATCH = 44
# ---- where the int32 words of a problem stand
comptime CI_STATE = 45       # B: CS_*
comptime CI_TURNS = 46       # B: the iterations made
comptime CI_FAILED = 47      # B: 1 where the last sweep met a control weight that is not positive definite; CF_STANDS behind a step not taken
comptime CI_HELD = 48        # B x T x m: CH_* where a control is held at a bound, else 0
comptime CW_W = 49           # the asking plan of the dynamics' slopes weighed by a costate (-1: none)
# ---- (64-bit words again) of a gradient alone, -1 where the call has none of it
comptime CW_PRICE = 50       # B: the gradient given in the plan's cost
comptime CW_PUSH = 51        # B x T x m: the adjoint's rest in a held control's row, the gradient in the bound that holds it
comptime CW_LOBAR = 52       # the gradients in the numbers of u_lower and of u_upper
comptime CW_HIBAR = 53
# ---- of a call by multiple shooting alone (-1 where the call has none of it)
comptime CW_GAP = 54         # B x T x n: what the plant makes of a stage less the state the plan has behind it
comptime CW_TOLL = 55        # B x 2: the sum of the gaps' sizes, and what one counts beside the cost
comptime CI_GIVEN = 56       # 1: the states to start from were given (x_init); 0: the first state stands at every stage
comptime CI_WORDS = 57

#: at CI_FAILED between CT_PICK and the next sweep: the plan did not move, and its derivatives stand
comptime CF_STANDS = 2

# ---- which bound holds a control
comptime CH_LOWER = 1
comptime CH_UPPER = 2

# ---- a problem's state
comptime CS_DONE = 0         # the step is below the tolerance
comptime CS_LIMIT = 1        # the iterations ran out
comptime CS_STUCK = 2        # no step lowers the cost
comptime CS_WILD = 3         # the cost of the first trajectory is not a finite number
comptime CS_RUNNING = 4
comptime CS_CROSSED = 5      # a lower bound above the upper one

# ---- a problem's `mood`
comptime CM_MU = 0
comptime CM_SLOPE = 1
comptime CM_LARGEST = 2
comptime CM_EPS = 3
comptime CM_WORDS = 4

# ---- the steps, and what they read of core/step_run.mojo StepInts: a0 the first unit of the launch, a1 the closed loop's step, a6 1: a
# problem that has ended is taken too, a7 the 64-bit words of a unit's own
comptime CT_WIDEN = 0        # item t: word a1 + t from the float32 bits at int a2 + t
comptime CT_NARROW = 1       # and back
comptime CT_COPY = 2         # word a2 + t from word a1 + t % a3
comptime CT_FILL = 3         # 0 in word a1 + t
comptime CT_ROLL = 4         # (problem, try): stages a2 .. a3; a4 1: the first trajectory
comptime CT_PICK = 5         # (problem); a4 as above; a1 1: the derivatives of a plan that does not move stand (CF_STANDS)
comptime CT_JACOBIAN = 6     # (problem, stage)
comptime CT_SECOND = 7       # a2 CK_*; a3 one stage of every problem, or -1: every stage
comptime CT_SWEEP = 8        # (problem): stages a2 down to a3
comptime CT_COSTATE = 9      # (problem)
comptime CT_ADJOINT = 10     # (problem): CT_SWEEP with the gradient given and the controls held
comptime CT_FORWARD = 11     # (problem): the adjoint's move and its multipliers
comptime CT_PARTS = 12       # (problem, stage of T + 1): the share of the gradient in args
comptime CT_SUBTOTAL = 13    # (problem, number of args)
comptime CT_TOTAL = 14       # (number of args)
comptime CT_KEEP = 15        # (problem): a closed loop's step taken; a2 1: its plan is kept
comptime CT_RECALL = 16      # (problem): a kept plan is the trajectory again
comptime CT_REACH = 17       # (problem): what the later steps ask of this one
comptime CT_CARRY = 18       # (problem): and this one of the one before
comptime CT_VALUES = 19      # (problem): the sweep's value gradient as the costate of stage a2 + 1
comptime CT_WEAVE = 20       # (problem, stage of T + 1): the gradients given in the states (at CW_DL) and the controls (at CW_DZ), side by side
comptime CT_PRICED = 21      # (problem, stage of T + 1): the gradient given in the cost, as one in the states and the controls, added at CW_ASK
comptime CT_BOUNDS = 22      # (number of a bound given as a2 numbers that repeat over T x m): what the controls it holds (a3 CH_*) ask of it, added at a1
# (of a call one of whose programs calls functions of the library: control/asked_cells.mojo; each evaluation is a launch that asks, a replay
# and a launch that takes. a5 is the program, CK_*)
comptime CT_AIM = 23        # (problem, try): stage a2's control; a4 as CT_ROLL's
comptime CT_POINT_ASK = 24   # (problem, try): a program's value at stage a2
comptime CT_POINT_TAKE = 25
comptime CT_SLOPE_ASK = 26   # (problem, stage): a program's first derivative
comptime CT_SLOPE_TAKE = 27
comptime CT_CURVE_ASK = 28   # (problem, stage, column): a column of a second derivative, by two slopes; a3 as CT_SECOND's
comptime CT_CURVE_TAKE = 29
comptime CT_SHARE_ASK = 30   # (problem, stage): the share of the gradient in args; a3 the product (0 to 2; 3: the cost's own slope in args)
comptime CT_SHARE_TAKE = 31
# (of a call by multiple shooting: the steps above over a plan whose stages need not join)
comptime CT_ROLL_GAPS = 32
comptime CT_PICK_GAPS = 33
comptime CT_SWEEP_GAPS = 34
comptime CT_TAKE_GAPS = 35   # CT_POINT_TAKE of the dynamics

# ---- what CT_SECOND differentiates
comptime CK_COST = 0
comptime CK_END = 1
comptime CK_DYNAMICS = 2     # weighed by the costate behind the stage, added to the cost's
