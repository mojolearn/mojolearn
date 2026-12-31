# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF ONE SOLVE of a controlled equation, a leaf: the call's ints (CP_*, then CS_LEN ints a stop), its float block
(CC_*, then the parts the ints place), a trajectory's workspace (W_*, CP_AT_*), its ints (CI_*) and a kept step (R_*).

A STOP is a time a step has to end on: a knot of the path inside the solve's interval, or a time of the answer. Between two stops the
path is one polynomial. Times are float32 times since the solve's start."""
from optimize.asked_step_cells import SR_LEN, step_scratch_words
from pkpd.bodies import FPtr, IPtr
from pkpd.ode_bodies import ode_rk_stages, ode_words

#: the methods with a fixed step, by a table in the float block: the compile-time method word beside pkpd/codes.mojo PK_METHOD_*
comptime CDE_FIXED = 100

# ---------------------------------------------------------------- the call's ints
comptime CP_N = 0          # the state's components
comptime CP_C = 1          # the path's channels
comptime CP_K = 2          # args' numbers
comptime CP_METHOD = 3     # PK_METHOD_* or CDE_FIXED
comptime CP_STAGES = 4     # the slopes the step's end is made of
comptime CP_ROWS = 5       # the slopes a step has: a pair's holds the slope at its end too
comptime CP_PB = 6         # rtol (n words), atol (n), the tableau
comptime CP_F = 7          # f's plan, and the words one evaluation holds
comptime CP_F_SLOTS = 8
comptime CP_STOPS = 9
comptime CP_STOP_T = 10    # the stops' times in the float block
comptime CP_NT = 11        # the times of the answer
comptime CP_KNOTS = 12     # the pieces' starts and lengths in the float block
comptime CP_WIDTHS = 13
comptime CP_LINEAR = 14    # 1: the path is rows of values; 0: rows of cubic pieces
comptime CP_X_WORDS = 15   # one trajectory's path
comptime CP_LAUNCH = 16    # the steps one launch takes of a trajectory
comptime CP_KEEP = 17      # the steps kept for the gradient (0: none)
comptime CP_Z_EACH = 18    # 1: a row a trajectory
comptime CP_X_EACH = 19
comptime CP_K_EACH = 20
comptime CP_PULL = 21      # 1: a gradient follows
comptime CP_X_BAR = 22     # 1: the path's gradient is asked for
# where a workspace holds what (`cd_layout`)
comptime CP_AT_SOLVER = 23  # the step's own words (pkpd/ode_bodies.mojo)
comptime CP_AT_F = 24       # f's scratch: its values, and with a gradient their adjoints
comptime CP_AT_DX = 25      # c: the path's derivative
comptime CP_AT_PIECE = 26   # 3 c: b, 2c and 3d of the piece
comptime CP_AT_LAM = 27     # n: the gradient in the state
comptime CP_AT_CARRY = 28   # n: and in the first slope of the step after, which is this one's last
comptime CP_AT_NEW = 29     # n
comptime CP_AT_BARS = 30    # CP_ROWS rows of n: the gradient in the slopes
comptime CP_AT_X = 31       # n: a state
comptime CP_AT_ZB = 32      # n: one evaluation's gradient in its state
comptime CP_AT_THETA = 33   # CP_K
comptime CP_AT_BEFORE = 34  # CP_K: args' part before the step (programs that call the library)
comptime CP_AT_XB = 35      # 3 c: the gradient in b, 2c and 3d
comptime CP_AT_ASK = 36     # the asking scratch and the kept workspace
comptime CP_WORDS = 37
comptime CP_ASKS = 38       # where the tapes begin in the float block (0: no program calls the library)
comptime CP_ASK_ROWS = 39
comptime CP_ASK_ROOM = 40
comptime CP_ASK_D = 41
comptime CP_M = 42          # what the solver steps: the state's components, or the adjoint equations' (cde/adjoint_body.mojo)
comptime CP_LEN = 43

# ---------------------------------------------------------------- a stop's ints, behind the call's
comptime CS_ANSWER = 0     # the time of the answer it is, -1: a knot alone
comptime CS_PIECE = 1      # the piece the steps before it lie in
comptime CS_STEPS = 2      # and their number, of a method with a fixed step
comptime CS_LEN = 3

# ---------------------------------------------------------------- the float block's head
comptime CC_T0 = 0
comptime CC_MAX_STEP = 1
comptime CC_FIRST_STEP = 2  # 0: the solver's choice
comptime CC_SPAN = 3        # the last stop: a time s of the adjoint equations is CC_SPAN - s of the solve
comptime CC_HEAD = 4

# ---------------------------------------------------------------- the head of a workspace
comptime W_T = 0
comptime W_H = 1
comptime W_PIECE_T = 2     # where the piece in CP_AT_PIECE starts
comptime W_PIECE = 3       # and which it is (an int's bits)
comptime W_LEN = 4

# ---------------------------------------------------------------- a kept step
comptime R_START = 0
comptime R_H = 1
comptime R_END = 2
comptime R_FRESH = 3       # an int's bits: 1, its first slope was evaluated at its start; 0, it is the last one of the step before
comptime R_PIECE = 4       # an int's bits
comptime R_ANSWER = 5      # an int's bits: one more than the time of the answer it ends on, 0: on none (no word holds a negative int,
                           # whose bits are a NaN's)
comptime R_LEN = 6         # then the state it began at (n) and its slopes (CP_ROWS rows of n)

# ---------------------------------------------------------------- a trajectory's ints
comptime CI_STATE = 0
comptime CI_NFEV = 1
comptime CI_STOP = 2       # the stop the next step goes toward
comptime CI_INSIDE = 3     # the steps taken since the last one
comptime CI_TAKEN = 4
comptime CI_FRESH = 5      # the next step's R_FRESH
comptime CI_ROW = 6        # the backward pass: the step that comes next
comptime CI_LEN = 7
comptime CI_REPORT = 2 * CI_LEN              # behind the ints and their kept copy: a run's report (optimize/asked_step_cells.mojo)
comptime CI_WIDE = CI_REPORT + SR_LEN        # the ints from one trajectory's to the next one's

comptime CD_RUNNING = 0
comptime CD_DONE = 1
comptime CD_FAILED = 2
comptime CD_PULLED = 3

#: the steps one launch takes of a trajectory: it bounds a launch's time and changes no word of the answer
comptime CD_LAUNCH = 256
comptime CD_MOST_WORDS = 2147483647


@always_inline
def cp(spec: IPtr, k: Int) -> Int:
    return Int(spec[unsafe_offset=k])


@always_inline
def cd_stop(spec: IPtr, stop: Int, k: Int) -> Int:
    """Int CS_* of a stop."""
    return Int(spec[unsafe_offset=CP_LEN + stop * CS_LEN + k])


@always_inline
def cd_row_words(n: Int, rows: Int) -> Int:
    return R_LEN + (1 + rows) * n


def cd_slopes(mut p: List[Int], stages: Int):
    """CP_STAGES and CP_ROWS of the method; `stages`: a fixed step's."""
    if p[CP_METHOD] == CDE_FIXED:
        p[CP_STAGES] = stages
        p[CP_ROWS] = stages
        return
    p[CP_STAGES] = ode_rk_stages(p[CP_METHOD])
    p[CP_ROWS] = p[CP_STAGES] + 1


def cd_layout(mut p: List[Int]):
    """Every CP_AT_* word and CP_WORDS from the sizes: once a call, and once more where the steps were counted first."""
    var n = p[CP_N]
    var c = p[CP_C]
    var pulls = 1 if p[CP_PULL] != 0 else 0
    var asks = 1 if p[CP_ASKS] != 0 else 0
    var sizes: List[Int] = [
        ode_words(p[CP_METHOD], p[CP_M]), (1 + pulls) * p[CP_F_SLOTS], c, 3 * c,  # SOLVER, F, DX, PIECE
        pulls * n, pulls * n, pulls * n, pulls * p[CP_ROWS] * n,            # LAM, CARRY, NEW, BARS
        n, pulls * n, pulls * p[CP_K], pulls * asks * p[CP_K], pulls * 3 * c,  # X, ZB, THETA, BEFORE, XB
    ]
    var at = W_LEN
    for k in range(len(sizes)):  # small-loop(the parts of a workspace)
        p[CP_AT_SOLVER + k] = at
        at += sizes[k]
    p[CP_AT_ASK] = at
    if asks != 0:
        at += step_scratch_words(p[CP_ASK_D], p[CP_ASK_ROOM], at)
    p[CP_WORDS] = at
