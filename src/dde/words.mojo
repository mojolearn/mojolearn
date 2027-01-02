# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF ONE CALL of the delay equations' solver, a leaf: the call's ints (DP_*), its float block (DC_*, then the parts the
ints place), a trajectory's ints (DI_*), and what its workspace holds and where (W_*, DP_AT_*, a row's R_*). Written by
dde/dde_entry.mojo, read by the bodies on every column.

THE WORD of the float block and of a workspace is the call's, float32 or a binary64 in 64 bits (lane S10b; dde/solve_body.mojo); the
counts below are of such words.

A TRAJECTORY'S WORKSPACE is one run of words: a part of fixed size, then the events seen (DP_HITS_ROOM rows of DP_HIT words), the
times remembered (DP_SEEN_ROOM of them, then the order of the derivative that jumps at each, an int's bits; 0: the state itself)
and last THE HISTORY BUFFER, DP_ROOM rows of DP_ROW words, one an accepted step: R_* (its two ends, its length, whether its first
slope was evaluated anew, the side of t0 each delay reads), the state it began at and the slopes of its stages, from which the
step's interpolant is evaluated (dde/extension.mojo). With a gradient a row holds as many words again behind them: the gradient in
that state and in those slopes. Only the three last parts grow, so a longer workspace is the shorter one's words moved
(`dd_move`).

A CALL WITH RESETS (DP_RESETS; dde/solve_body.mojo THE RESETS) remembers its times for constant delays too, and DP_BREAKS holds the scheduled
times."""
from optimize.asked_step_cells import step_scratch_words  # lane w1253
from optimize.root_body import RR_LEN
from pkpd.bodies import IPtr
from pkpd.ode_bodies import ode_rk_rows, ode_words
from pkpd.width_steps import WPtr
from usermodel.arith import word_int

# ---------------------------------------------------------------- the call's ints
comptime DP_N = 0             # the state's components
comptime DP_LAGS = 1          # the delays
comptime DP_NARGS = 2         # args' numbers, then history_args'
comptime DP_NHIST = 3
comptime DP_NT = 4            # the times of t_eval (0: none)
comptime DP_NE = 5            # the events
comptime DP_METHOD = 6        # pkpd/codes.mojo PK_METHOD_RK45, _RK23 or _DOP853
comptime DP_PB = 7            # rtol (n words), atol (n), the pair's tableau (pkpd/ode_bodies.mojo)
comptime DP_F = 8             # f's plan and the words one evaluation holds
comptime DP_F_SLOTS = 9
comptime DP_TAU = 10          # the delays: their plan, or (DP_BY_PROGRAM 0) their DP_LAGS numbers
comptime DP_TAU_SLOTS = 11
comptime DP_BY_PROGRAM = 12
comptime DP_HIST = 13         # the history's plan
comptime DP_HIST_SLOTS = 14
comptime DP_EVENTS = 15       # the events' plan
comptime DP_EVENT_SLOTS = 16
comptime DP_TIMES = 17        # t_eval, as times since t0
comptime DP_SIGNS = 18        # each event's direction
comptime DP_LIMITS = 19       # each event's count that ends the integration (an int's bits; 0: never)
comptime DP_BREAKS = 20       # of constant delays: the times the solution's derivatives jump at, ascending; with resets: the scheduled times
comptime DP_NBREAKS = 21
comptime DP_ORDER = 22        # the method's order: a jump in a derivative above it is not stepped to
comptime DP_JUMP = 23         # 1: y0 is given, so the state itself may jump at t0
comptime DP_LAUNCH = 24       # the steps one launch takes of a trajectory
comptime DP_KEEP = 25         # 1: every row is kept to the end
comptime DP_PULL = 26         # 1: a gradient follows
comptime DP_ROOM = 27         # the rows the history buffer holds
comptime DP_HITS_ROOM = 28    # the events the workspace holds
comptime DP_ROW = 29          # the words of one row
comptime DP_ARGS_EACH = 30    # 1: a row of args a trajectory
comptime DP_HIST_EACH = 31    # 1: a row of history_args a trajectory
comptime DP_COUNT = 32        # the call's trajectories
# where the fixed part of a workspace holds what (`dd_layout`)
comptime DP_AT_SIDE = 33      # DP_LAGS ints: for each delay how many of DP_AT_SEEN its delayed time has passed (0: the history)
comptime DP_AT_LAG = 34       # DP_LAGS: the delayed times of the last evaluation; then DP_LAGS ints: the history's rows they lie in (`dd_run`'s KEEPS)
comptime DP_AT_NOW = 35       # DP_LAGS: those at the step's start (delays by a program)
comptime DP_AT_AHEAD = 36     # DP_LAGS: and at its end
comptime DP_AT_RESET = 37     # with resets (no word else): RW_*, n: the state at a reset, DP_NE: the events' values there, the program's scratch
comptime DP_AT_SOLVER = 38    # the ordinary step's own words (pkpd/ode_bodies.mojo `ode_words`)
comptime DP_AT_F = 39         # the programs' scratch: their values, and with a gradient the values' adjoints
comptime DP_AT_TAU = 40
comptime DP_AT_HIST = 41
comptime DP_AT_EVENTS = 42
comptime DP_AT_X = 43         # n: a state
comptime DP_AT_WEIGHTS = 44   # DD_WEIGHTS: an interpolant's weights; with KEEPS those of each delay, DD_WEIGHTS apart
comptime DP_AT_SLOPES = 45    # DD_WEIGHTS: and their derivatives
comptime DP_AT_LAST = 46      # 1 + n: the time and the state the integration ended at
comptime DP_AT_G = 47         # DP_NE: the events' values at the step's start, at its end, their times
comptime DP_AT_G_NEW = 48
comptime DP_AT_ROOTS = 49
comptime DP_AT_BRENT = 50     # RR_LEN: the root finder's words
comptime DP_AT_LAM = 51       # n: the gradient in a step's end
comptime DP_AT_THETA = 52     # DP_NARGS
comptime DP_AT_PSI = 53       # DP_NHIST
comptime DP_AT_PULLED = 54    # n: one evaluation's gradient in its state
comptime DP_AT_PUSH = 55      # DP_LAGS: and in its delays
comptime DP_AT_ASK = 56       # lane w1253: the asking scratch and the kept step (no word where no program calls the library)
comptime DP_AT_HITS = 57      # the growing parts
comptime DP_AT_SEEN = 58      # the times the solution or a derivative of it jumps at, ascending (delays by a program, or resets), then their orders
comptime DP_AT_ROWS = 59
comptime DP_WORDS = 60        # the whole workspace
comptime DP_Y0_EACH = 61      # 1: a row of y0 a trajectory
comptime DP_GIVEN = 62        # the columns of the gradient given: DP_NT, or those one trajectory's solve reached
comptime DP_ASKS = 63         # lane w1253: the programs call the library (0: none does): where the tapes begin in the float block
comptime DP_ASK_ROWS = 64     # the rows a trajectory's tape has room for (optimize/asked_step_cells.mojo)
comptime DP_ASK_ROOM = 65     # the answer words of one of them
comptime DP_ASK_D = 66        # and the words of its point: the longest program's inputs, args among them
comptime DP_HIT = 67          # the words of one event's row: 2 + n (event, time, state), and with resets n more (the state after it)
comptime DP_SEEN_MOST = 68    # the times remembered for a derivative's jump; those after them are left to the error control
comptime DP_SEEN_ROOM = 69    # and with the resets', each of which is remembered
comptime DP_RESETS = 70       # lane S5a: 1: a call with reset or event_times
comptime DP_RESET = 71        # the reset program's plan (0: none, the state stays as it is), and its words
comptime DP_RESET_SLOTS = 72
comptime DP_GATES = 73        # the events of the events' program; the last of DP_NE is then the scheduled times'
comptime DP_TIMED_ROWS = 74   # 1: the reset program answers a row for each scheduled time
comptime DP_LEN = 75

# ---------------------------------------------------------------- the float block's head
comptime DC_T0 = 0
comptime DC_SPAN = 1
comptime DC_MAX_STEP = 2      # of constant delays: at most the smallest
comptime DC_FIRST_STEP = 3    # 0: the solver's choice
comptime DC_REACH = 4         # the largest constant delay
comptime DC_GAP = 5           # two times nearer than this are one
comptime DC_HEAD = 6

# ---------------------------------------------------------------- the head of a workspace
comptime W_T = 0              # the solver's numbers between launches
comptime W_T_OLD = 1
comptime W_H = 2
comptime W_H_PREV = 3
comptime W_ROWS = 4           # the rows of the history buffer (an int's bits)
comptime W_KNOWN = 5          # where the last of them ends
comptime W_SHORT = 6          # 1: an evaluation asked for a time the solution has not come to
comptime W_SEEN = 7           # the times in DP_AT_SEEN (an int's bits)
comptime W_LEN = 8

# ---------------------------------------------------------------- the head of the resets' part (DP_AT_RESET)
comptime RW_TIME = 0          # the time of the last reset, -1 before the first
comptime RW_LEN = 1

# ---------------------------------------------------------------- a row of the history buffer
comptime R_START = 0
comptime R_H = 1
comptime R_END = 2
comptime R_FRESH = 3          # an int's bits: 0, the first slope is the last one of the step before; k > 0, it was evaluated
                              # anew, for the state's jump at t0 reaches the equation here through delay k - 1
comptime R_SIDES = 4          # DP_LAGS ints: 1, the delay reads the solution; 0, the history
# then the state (n), the slopes (ode_rk_rows rows of n), and with a gradient theirs

# ---------------------------------------------------------------- a trajectory's ints
comptime DI_STATE = 0
comptime DI_FAIL = 1          # why it failed: pkpd/ode_bodies.mojo PK_ODE_*, or DD_VANISHED
comptime DI_NFEV = 2
comptime DI_TIMES = 3         # the times of t_eval answered; in the backward pass those whose gradient is still to come
comptime DI_BREAK = 4         # the next of DP_BREAKS
comptime DI_HITS = 5          # the events recorded
comptime DI_TAKEN = 6         # the steps taken
comptime DI_WAITS = 7         # with resets: DW_*, what the method waits for
comptime DI_FRESH = 8         # the next row's R_FRESH
comptime DI_ROW = 9           # the backward pass: the row that comes next, -1 when none is left
comptime DI_HAPPENED = 10     # with resets: the events that wait for theirs (DW_RESET)
comptime DI_LEN = 11          # then DP_NE words three times: each event's count; 1, it happened at RW_TIME; the events that happen together

comptime DW_RUNS = 0          # nothing
comptime DW_ANEW = 1          # its start, at t0 or after a reset
comptime DW_YOUNG = 2         # it has begun and made no step
comptime DW_RESET = 3         # the resets of the events that have just happened

comptime DD_RUNNING = 0
comptime DD_DONE = 1
comptime DD_ENDED = 2         # by a terminal event
comptime DD_FAILED = 3
comptime DD_FULL_ROWS = 4     # the history buffer is full: the caller makes it longer
comptime DD_FULL_HITS = 5     # the events' part is
comptime DD_PULLED = 6        # the backward pass is done

#: DI_FAIL beside the ordinary solver's: a delay is not above 0, or fell below the shortest step
comptime DD_VANISHED = 100
#: and: the steps a trajectory has to keep are more than a workspace can hold (written by the runs, never by a body)
comptime DD_TOO_LONG = 101
#: lane S5a: an event has happened again at the time of its own last reset, and the reset program's answer is not finite
comptime DD_CROWDED = 102
comptime DD_NOT_FINITE = 103
#: the most words of a workspace: its offsets are int32
comptime DD_MOST_WORDS = 2147483647

#: the least DP_SEEN_MOST: what a trajectory remembers where a program gives the delays (of constant ones the entry counts the times one jump
#: comes back at)
comptime DD_SEEN = 64
#: the most rows of slopes a method has (DOP853's 16)
comptime DD_WEIGHTS = 16
#: the steps one launch takes of a trajectory: it bounds a launch's time and changes no word of the answer
comptime DD_LAUNCH = 256


@always_inline
def dp(spec: IPtr, k: Int) -> Int:
    return Int(spec[unsafe_offset=k])


@always_inline
def dd_ints(ne: Int) -> Int:
    """The int32 words of one trajectory."""
    return DI_LEN + 3 * ne


@always_inline
def dd_row_state(spec: IPtr) -> Int:
    """Where a row holds its state; its slopes stand n words behind it."""
    return R_SIDES + dp(spec, DP_LAGS)


def dd_layout(mut p: List[Int]):
    """Every DP_AT_* word, DP_ROW and DP_WORDS from the sizes: once per call, and once each time the buffer grows."""
    var n = p[DP_N]
    var lags = p[DP_LAGS]
    var ne = p[DP_NE]
    var sides = 2 if p[DP_PULL] != 0 else 1  # a program's values, and their adjoints
    var row = R_SIDES + lags + sides * (1 + ode_rk_rows(p[DP_METHOD])) * n
    p[DP_ROW] = row
    var resets = p[DP_RESETS] != 0
    p[DP_HIT] = 2 + (2 * n if resets else n)
    p[DP_SEEN_MOST] = max(p[DP_SEEN_MOST], DD_SEEN)
    p[DP_SEEN_ROOM] = p[DP_SEEN_MOST] + (p[DP_HITS_ROOM] if resets else 0)  # (a reset is an event recorded)
    # the words of each part, in the order of DP_AT_SIDE .. DP_AT_ROWS
    var sizes: List[Int] = [
        lags, 2 * lags, lags, lags,                               # SIDE, LAG, NOW, AHEAD
        RW_LEN + n + ne + p[DP_RESET_SLOTS] if resets else 0,     # RESET
        ode_words(p[DP_METHOD], n),                               # SOLVER
        sides * p[DP_F_SLOTS], sides * p[DP_TAU_SLOTS], sides * p[DP_HIST_SLOTS], p[DP_EVENT_SLOTS],  # F, TAU, HIST, EVENTS
        n, max(lags, 1) * DD_WEIGHTS, DD_WEIGHTS, 1 + n,          # X, WEIGHTS, SLOPES, LAST
        ne, ne, ne, RR_LEN,                                       # G, G_NEW, ROOTS, BRENT
        n, p[DP_NARGS], p[DP_NHIST], n, lags,                     # LAM, THETA, PSI, PULLED, PUSH
        0,                                                        # ASK (below)
        p[DP_HITS_ROOM] * p[DP_HIT], 2 * p[DP_SEEN_ROOM],         # HITS, SEEN
        p[DP_ROOM] * row,                                         # ROWS
    ]
    var at = W_LEN
    for k in range(len(sizes)):  # small-loop(the parts of a workspace)
        p[DP_AT_SIDE + k] = at
        at += sizes[k]
        if DP_AT_SIDE + k == DP_AT_ASK and p[DP_ASKS] != 0:  # (every part before it is what a step changes: it is kept there)
            at += step_scratch_words(p[DP_ASK_D], p[DP_ASK_ROOM], p[DP_AT_ASK])
    p[DP_WORDS] = at


@always_inline
def dd_move[W: DType, //](old: IPtr, new: IPtr, src: WPtr[W], dst: WPtr[W], iw: IPtr, rows: Int):
    """One trajectory's words from the workspace laid out by `old` into the longer one laid out by `new`: the fixed part, the
    events it holds, the times it remembers and its `rows` rows."""
    for k in range(dp(old, DP_AT_HITS)):
        dst[unsafe_offset=k] = src[unsafe_offset=k]
    for k in range(rows * dp(old, DP_ROW)):
        dst[unsafe_offset=dp(new, DP_AT_ROWS) + k] = src[unsafe_offset=dp(old, DP_AT_ROWS) + k]
    for k in range(Int(iw[unsafe_offset=DI_HITS]) * dp(old, DP_HIT)):
        dst[unsafe_offset=dp(new, DP_AT_HITS) + k] = src[unsafe_offset=dp(old, DP_AT_HITS) + k]
    for k in range(word_int(src[unsafe_offset=W_SEEN])):
        dst[unsafe_offset=dp(new, DP_AT_SEEN) + k] = src[unsafe_offset=dp(old, DP_AT_SEEN) + k]
        dst[unsafe_offset=dp(new, DP_AT_SEEN) + dp(new, DP_SEEN_ROOM) + k] = src[unsafe_offset=dp(old, DP_AT_SEEN) + dp(old, DP_SEEN_ROOM) + k]
