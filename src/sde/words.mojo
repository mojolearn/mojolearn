# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF ONE CALL of the stochastic differential equations' solvers, a leaf: the call's ints (SP_*), its float block
(PC_*, then the parts the ints place), a path's ints (IS_*), and where a path's workspace holds what (`SdPlace`). Written by
sde/sde_entry.mojo, read by the bodies on every column."""
from std.memory import bitcast
from autograd.solver_node import solver_segments
from usermodel.arith import UF32P

comptime IPtr = MutPointer[Int32, MutAnyOrigin]

# ---------------------------------------------------------------- the call's ints
comptime SP_D = 0             # the state's components
comptime SP_M = 1             # the Brownian motion's channels
comptime SP_K = 2             # args' numbers
comptime SP_DIAGONAL = 3      # 1: g answers d values, channel i drives component i alone; 0: d x m values, a row a component
comptime SP_ITO = 4           # 1: Ito's integral; 0: Stratonovich's
comptime SP_STAGES = 5        # the method's evaluations of f and g a step
comptime SP_TAB = 6           # its tableau (sde/tableaus.mojo)
comptime SP_MILSTEIN = 7      # 1: the derivative of g along g is added
comptime SP_AREAS = 8         # what the tableau reads of the path beside its increment: 0 nothing, 1 U / h, 2 every part (SD_PARTS)
comptime SP_LEVY = 9          # the pieces a step is cut into for the iterated integrals of two channels; 0: none
comptime SP_F = 10            # f's plan, then g's
comptime SP_G = 11
comptime SP_F_SLOTS = 12      # the words one evaluation of f holds, then of g
comptime SP_G_SLOTS = 13
comptime SP_ARGS = 14
comptime SP_BRIDGE = 15       # the path's standard deviations a level (sde/brownian.mojo)
comptime SP_SEED_LO = 16      # the seed's two words, as int32 bits
comptime SP_SEED_HI = 17
comptime SP_ADAPT = 18
comptime SP_FIRST = 19        # the first step tried, in ticks (adaptive)
comptime SP_LEAST = 20        # the shortest step, in ticks (adaptive)
comptime SP_NT = 21           # the times of ts
comptime SP_LAUNCH = 22       # the steps one launch takes of a path
comptime SP_KEEP = 23         # the states kept for the gradient (0: none)
comptime SP_PATHS = 24        # the call's paths
comptime SP_STRIDE = 25       # the gradient: every SP_STRIDE-th state is kept, the others made again (0 or 1: every one)
comptime SP_ASKS = 26         # lane w1253: f and g call the library (0: neither does): where the paths' tapes begin in the float block
comptime SP_ASK_ROWS = 27     # the rows a path's tape has room for (optimize/asked_step_cells.mojo)
comptime SP_ASK_ROOM = 28     # the answer words of one of them
comptime SP_ASK_POINT = 29    # its point's words: t and y; of a gradient args behind them and a cotangent (lane w1265)
comptime SP_ASK_WIDE = 30     # the words of a row of a program's derivative: t and y; of a gradient args too
comptime SP_FIRST_HIGH = 31   # float64: the upper halves of SP_FIRST and SP_LEAST (THE TICKS, below)
comptime SP_LEAST_HIGH = 32
comptime SP_HEAD = 33
#: from SP_HEAD on: the ticks of ts (SP_NT of `tick_ints` ints each), then the steps between each two of them (SP_NT - 1; not adaptive)

# ---------------------------------------------------------------- the float block's head
comptime PC_T0 = 0
comptime PC_TICK = 1          # one tick's length
comptime PC_RTOL = 2
comptime PC_ATOL = 3
comptime PC_POWER = 4         # -1 / (p + 1/2), p the method's strong order (adaptive)
comptime PC_HEAD = 5

# ---------------------------------------------------------------- a path's ints
comptime IS_STATE = 0
comptime IS_TICK = 1          # where the path stands
comptime IS_SEGMENT = 2       # the next time of ts is this one + 1; in the backward pass, the time whose gradient comes next
comptime IS_INSIDE = 3        # the steps taken since the last time of ts
comptime IS_STEP = 4          # the step to try, in ticks (adaptive)
comptime IS_TAKEN = 5
comptime IS_REJECTED = 6
comptime IS_FLOOR = 7         # steps taken at the shortest length though their error was too large
comptime IS_ROWS = 8          # the states kept
comptime IS_ROW = 9           # the backward pass: the kept state it stands at
comptime IS_BRIDGE = 10       # the path's two ints (sde/brownian.mojo)
comptime IS_BASE = 12         # the backward pass with a stride: the kept state its window starts at (-1: none yet)
comptime IS_MADE = 13         # and the states of the window made so far, the kept one first
comptime IS_LEN = 14
comptime IS_TICK_HIGH = 14    # float64: the upper halves of IS_TICK, IS_STEP and IS_BRIDGE's first int
comptime IS_STEP_HIGH = 15
comptime IS_BRIDGE_HIGH = 16
comptime IS_LEN_WIDE = 17

# ---------------------------------------------------------------- the ticks
# THE TICKS of an interval (sde/brownian.mojo) are 2^24 in float32 and 2^48 in float64, whose word W is a binary64 in 64 bits (lane
# S10b): a number of them then takes two int32, its lower half first.


@always_inline
def tick_ints[W: DType]() -> Int:
    """The int32 of one tick in a row of them."""
    return 2 if W == DType.uint64 else 1


@always_inline
def path_ints[W: DType]() -> Int:
    """The ints of one path."""
    return IS_LEN_WIDE if W == DType.uint64 else IS_LEN


@always_inline
def two_ints(p: IPtr, low: Int, high: Int) -> Int:
    return (Int(p[unsafe_offset=high]) << 32) | Int(bitcast[DType.uint32](p[unsafe_offset=low]))


@always_inline
def two_ints_put(p: IPtr, low: Int, high: Int, v: Int):
    p[unsafe_offset=low] = bitcast[DType.int32](UInt32(v & 0xFFFFFFFF))
    p[unsafe_offset=high] = Int32(v >> 32)


@always_inline
def ticks_of[W: DType](p: IPtr, low: Int, high: Int) -> Int:
    """A count of ticks at p[low], its upper half, of a float64 call, at p[high]."""
    comptime if W == DType.uint64:
        return two_ints(p, low, high)
    else:
        return Int(p[unsafe_offset=low])


@always_inline
def ticks_to[W: DType](p: IPtr, low: Int, high: Int, v: Int):
    comptime if W == DType.uint64:
        two_ints_put(p, low, high, v)
    else:
        p[unsafe_offset=low] = Int32(v)


@always_inline
def tick_at[W: DType](p: IPtr, k: Int) -> Int:
    """Tick k of a row of them."""
    comptime if W == DType.uint64:
        return two_ints(p, 2 * k, 2 * k + 1)
    else:
        return Int(p[unsafe_offset=k])


# ---------------------------------------------------------------- a path's state
comptime SD_RUNNING = 0
comptime SD_DONE = 1
comptime SD_FAILED = 2        # an adaptive step whose error is not finite at the shortest length: the rest is NaN
comptime SD_FULL = 3          # (never reached: the kept states' count is known before they are kept)
comptime SD_PULLED = 4        # the backward pass is done

#: the parts of the path a stage may read (sde/tableaus.mojo): dW, U / h, sqrt(h), (dW^2 - h) / 2 / sqrt(h) and
#: (dW^3 - 3 h dW) / 6 / h, U the integral of W - W(start) over the step
comptime SD_PARTS = 5

#: the steps one launch takes of a path: it bounds a launch's time and changes no word of the answer
comptime SD_LAUNCH = 256


@always_inline
def sp(spec: IPtr, k: Int) -> Int:
    return Int(spec[unsafe_offset=k])


@fieldwise_init
struct SdPlace(Copyable, Movable):
    """Where one path's workspace holds what (offsets in words W): made once a launch by each thread from the call's
    ints, and once a call by the host for the count."""

    var d: Int
    var m: Int
    var k: Int
    var wide: Int      # g's values: d, or d m
    var stages: Int
    var tab: Int       # the tableau's first word in the float block
    var y: Int
    var whole: Int     # a step's end; adaptive: the undivided step's
    var half: Int      # adaptive: the end of the first half, and of the second
    var both: Int
    var parts: Int     # SD_PARTS rows of m
    var area: Int      # m: the integral of the path over the step
    var inner: Int     # Milstein's iterated integrals: m, or m x m
    var weight: Int    # m
    var spare: Int     # 3 m: a piece's increment and integral, and the increment so far
    var along: Int     # d: a direction
    var x: Int         # stages x d: each stage's state
    var ends: Int      # stages x wide: each stage's values
    var scr_f: Int
    var scr_g: Int
    var tree: Int
    var bars: Int      # the backward pass: stages x wide
    var lam: Int       # d
    var next: Int      # d
    var theta: Int     # k
    var kept: Int      # the kept states, d words each: SP_KEEP of them, or every `stride`-th
    var made: Int      # with a stride: `stride` states, the window a segment's states are made again in
    var stride: Int    # 1: every state is kept
    var words: Int


def sd_place(spec: IPtr, tree_words: Int) -> SdPlace:
    """`tree_words`: what the Brownian path holds (sde/brownian.mojo `bm_tree_words`)."""
    var d = sp(spec, SP_D)
    var m = sp(spec, SP_M)
    var k = sp(spec, SP_K)
    var diagonal = sp(spec, SP_DIAGONAL) != 0
    var wide = d if diagonal else d * m
    var stages = sp(spec, SP_STAGES)
    var milstein = sp(spec, SP_MILSTEIN) != 0
    var kept = sp(spec, SP_KEEP)
    var pulls = kept > 0
    var y = 0
    var whole = y + d
    var half = whole + d
    var both = half + d
    var parts = both + d
    var area = parts + SD_PARTS * m
    var inner = area + m
    var weight = inner + (0 if not milstein else (m if diagonal else m * m))
    var spare = weight + m
    var along = spare + 3 * m
    var x = along + d
    var ends = x + stages * d
    var scr_f = ends + stages * wide
    # values; the backward pass: their adjoints; Milstein: the values' tangents, and in its backward pass the adjoints' too
    var scr_g = scr_f + sp(spec, SP_F_SLOTS) * (2 if pulls else 1)
    var tree = scr_g + sp(spec, SP_G_SLOTS) * ((4 if milstein else 2) if pulls else (2 if milstein else 1))
    var bars = tree + tree_words
    var lam = bars + (stages * wide if pulls else 0)
    var next = lam + (d if pulls else 0)
    var theta = next + (d if pulls else 0)
    var rows = theta + (k if pulls else 0)
    # THE KEPT STATES (lane w1224; the one arithmetic of every solver's node, autograd/solver_node.mojo `solver_segments`:
    # plain whole numbers, since a device thread runs this).
    # Of the SP_KEEP states a path may pass through (SP_KEEP - 1 steps) the forward keeps rows 0, k, 2 k, ..: one a
    # segment and the one a last whole segment ends on; the backward makes a segment's k states again in the window.
    # k = 1 (every caller before the lane, and the default): SP_KEEP states and no window, the words there were.
    var stride = sp(spec, SP_STRIDE)
    if stride < 1:
        stride = 1
    var slots = (solver_segments(kept - 1, stride) + 1) if pulls else 0
    var window = stride if (pulls and stride > 1) else 0
    var made = rows + slots * d
    return SdPlace(d, m, k, wide, stages, sp(spec, SP_TAB), y, whole, half, both, parts, area, inner, weight, spare, along, x,
                   ends, scr_f, scr_g, tree, bars, lam, next, theta, rows, made, stride, made + window * d)
