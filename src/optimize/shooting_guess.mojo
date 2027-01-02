# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DESCRIPTION OF SEGMENTS, AND WHERE ONE STARTS BEFORE A FIT: the words integrate.multiple_shooting's cells read the cut of a time line from, and the
first guess of a segment's state from the observations (`shoot_guess`). Out of optimize/shooting_cells.mojo (bodies unchanged, lane w1468a), which imports
it: a leaf, so that the families that cut segments of their own and guess by the same body (sindy/segments.mojo, equations/observations.mojo) compile no
solver. W (lane S10e): float32, or a binary64 number in 64 bits. No launch, no allocation, no state."""
from core.width_words import ugt, uisnan
from pkpd.width_steps import WPtr, oa, oint, om, oq, os

comptime PF = MutPointer[Float32, MutAnyOrigin]
comptime PI = MutPointer[Int32, MutAnyOrigin]

# ---- the description, int32 words: SH_*, then of ONE trajectory the segment of each time of the data (m), its place among the segment's
# ---- times (m), the place of each segment's end (S), the first time of the data in each segment and m behind them (S + 1), and how many
# ---- times of the data lie at or before each segment's start (S)
comptime SH_N = 0
comptime SH_P = 1
comptime SH_K = 2         # the segments of all the trajectories, B S
comptime SH_M = 3         # the times of a trajectory
comptime SH_SKIP = 4
comptime SH_TIMES = 5     # the times a segment answers at most
comptime SH_WIDE = 6      # the words of a state at one time
comptime SH_X = 7         # the unknowns
comptime SH_ARGS = 8      # where q stands in a segment's float block
comptime SH_STRIDE = 9    # the words of a block
comptime SH_CLOCK = 10    # where LSODA's two words of the clock stand in it (optimize/words.mojo LO_SCALE, LO_FIRST_TIME); 0: another method
comptime SH_B = 11        # the trajectories
comptime SH_S = 12        # the segments of one
comptime SH_Q = 13        # the numbers observed at a time: n without a program of them
comptime SH_SEEN = 14     # the words of `seen` a time of a trajectory; 0: the states are what is observed
comptime SH_WORDS = 15


@always_inline
def sh(h: PI, k: Int) -> Int:
    return Int(h[unsafe_offset=k])


@always_inline
def shoot_cut(h: PI, k: Int) -> Int:
    """How many times of the data lie at or before the start of a trajectory's segment k."""
    return sh(h, SH_WORDS + 2 * sh(h, SH_M) + 2 * sh(h, SH_S) + 1 + k)


@always_inline
def shoot_trajectory(h: PI, mut g: Int) -> Int:
    """The trajectory of segment g, which becomes its place among that one's segments. (One trajectory: one comparison.)"""
    var each = sh(h, SH_S)
    if g < each:
        return 0
    var b = g // each
    g -= b * each
    return b


@always_inline
def shoot_guess[W: DType](h: PI, y0: WPtr[W], seen: WPtr[W], since: WPtr[W], g: Int, i: Int) -> Scalar[W]:
    """Where component i of segment g starts without states0: its trajectory's y0 for the first segment, and where a program says what is
    observed, for the observations are no states then; else the observations at its start, on the line between the nearest two that were made;
    y0's value for a component that was never observed. `since`: the m times of the data, then the S starts, since the first time."""
    var k = g
    var b = shoot_trajectory(h, k)
    var v = y0[unsafe_offset=b * sh(h, SH_N) + i]
    if k == 0 or sh(h, SH_SEEN) > 0:
        return v
    var m = sh(h, SH_M)
    var row = seen.unsafe_offset((b * sh(h, SH_Q) + i) * m)
    var before = shoot_cut(h, k) - 1  # the last observation at or before the start (-1: none)
    while before >= 0 and uisnan(row[unsafe_offset=before]):  # over the times not observed
        before -= 1
    var after = shoot_cut(h, k)       # the first one past it (m: none)
    while after < m and uisnan(row[unsafe_offset=after]):  # over the times not observed
        after += 1
    if before < 0:
        return row[unsafe_offset=after] if after < m else v
    v = row[unsafe_offset=before]
    if after == m:
        return v
    var room = os(since[unsafe_offset=after], since[unsafe_offset=before])
    if not ugt(room, oint[W](0)):  # (two times that are one number of the word)
        return v
    var share = oq(os(since[unsafe_offset=m + k], since[unsafe_offset=before]), room)
    return oa(v, om(share, os(row[unsafe_offset=after], v)))
