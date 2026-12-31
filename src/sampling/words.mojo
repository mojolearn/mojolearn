# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TABLE OF A SAMPLER, one float64 array that its setup answers and every draw reads: the words T_* first, then, by T_KIND

  TABLE_INVERSE   the inverse of a distribution function in N pieces (T_COUNT), each a polynomial of T_ORDER = g in Newton's form
                    N + 1  the pieces' lower probabilities, then 1
                    N      the pieces' numbers x0 at them
                    G      the guide (T_GUIDE): entry k the first piece whose upper probability is k / G or more
                    N (2 g - 1)  a piece's nodes n1 .. n(g-1), then its coefficients c1 .. cg:
                      x = x0 + v (c1 + (v - n1) (c2 + (v - n2) ( .. cg)))   for v = u - the piece's lower probability
  TABLE_HAT       a transformed density: N intervals, each with a tangent of T(f), T(f) = -1 / sqrt(f) (T_FORM 0) or log f (1)
                    N + 1  the hat's areas below each interval over the whole, then 1
                    N + 1  the intervals' ends
                    N      the points of contact p,  N  T(f) at them,  N  the slopes of the tangents,  N  the shares s: s h <= f
                    G      the guide, as above
  TABLE_RATIO     a ratio of uniforms: T_A .. T_D are umax, vmin, vmax and the centre
  TABLE_ALIAS     N buckets: N shares, then N aliases
  TABLE_GUIDE     N probabilities summed up to each number, then G guide entries: the first number whose sum is k S / G or more

One form for every language: a table is an ordinary array, so a sampler is made again from it with no setup. No state."""
from std.memory import bitcast
from core.d64_words import D64

comptime T_MAGIC = 0
comptime T_KIND = 1
comptime T_COUNT = 2
comptime T_ORDER = 3
comptime T_LOW = 4      # the ends of the domain
comptime T_HIGH = 5
comptime T_GUIDE = 6
comptime T_AREA = 7     # the integral of the density as given (a sum of the probabilities)
comptime T_FORM = 8
comptime T_A = 9        # inverse: the largest error found at a piece's middle; hat: its area; ratio: umax
comptime T_B = 10       # hat: the squeezes' area; ratio: vmin
comptime T_C = 11       # ratio: vmax
comptime T_D = 12       # ratio: the centre
comptime T_FIRST = 13   # the first number of a discrete domain
comptime T_LAST = 14    # inverse: the number at which the last piece ends
comptime T_HEAD = 16

comptime TABLE_MAGIC = 1237
comptime TABLE_INVERSE = 1
comptime TABLE_HAT = 2
comptime TABLE_RATIO = 3
comptime TABLE_ALIAS = 4
comptime TABLE_GUIDE = 5

#: the words of a block of a sum or of a list (a unit each)
comptime BLOCK = 512
#: the draws one launch range holds, so that a call of very many of them keeps its workspace
comptime RANGE = 1 << 22
#: the most rounds of a rejection. A draw still open after them has no number and the call is refused (sampling/draws.mojo): of 2^31 draws
#: that take one candidate in a hundred, 0.99^4096 2^31 = 3e-9 are
comptime ROUNDS = 4096
#: the counter's fourth word (randstreams/stream.mojo): 1 to 4 are mcrisk/streams.mojo's, 5 sde/brownian.mojo's
comptime DRAW_PURPOSE = UInt32(6)

comptime TWO_M53 = UInt64(0x3CA0000000000000)

# ---- the steps (sampling/body.mojo)
comptime S_PROGRAM = 0
comptime S_TANGENTS = 1
comptime S_UNIFORM = 2
comptime S_PPF = 3
comptime S_CDF = 4
comptime S_NUMBERS = 5
comptime S_CANDIDATE = 6
comptime S_JUDGE = 7
comptime S_IDENTITY = 8
comptime S_GATHER = 9
comptime S_FLAGGED = 10
comptime S_SUM = 11
comptime S_BELOW = 12
comptime S_LIST = 13
comptime S_RUNNING = 14
comptime S_WRONG = 15
comptime S_ALIAS = 16
comptime S_GUIDE = 17
comptime S_ALIAS_DRAW = 18
comptime S_GUIDED = 19
comptime S_GAP = 20
comptime S_WORST = 21
comptime S_WORST_OF = 22
comptime S_HAT_PPF = 23
comptime S_TIMES = 24
comptime S_NODES = 25
comptime S_PARTIAL = 26
comptime S_WHOLE = 27
comptime S_MOVED = 28
comptime S_SHIFTED = 29
comptime S_ZERO = 30
comptime S_EXCESS = 31
comptime S_LINE = 32

#: the rule of an integral over a part of a piece: Gauss and Legendre's of five points, exact to degree 9
comptime RULE_POINTS = 5
# its nodes sqrt(5 + 2 sqrt(10 / 7)) / 3 and sqrt(5 - 2 sqrt(10 / 7)) / 3, its weights (322 - 13 sqrt 70) / 900,
# (322 + 13 sqrt 70) / 900 and 128 / 225
comptime _NODE_FAR = bitcast[DType.uint64](Float64(0.9061798459386639928))
comptime _NODE_NEAR = bitcast[DType.uint64](Float64(0.5384693101056830910))
comptime _WEIGHT_FAR = bitcast[DType.uint64](Float64(0.2369268850561890875))
comptime _WEIGHT_NEAR = bitcast[DType.uint64](Float64(0.4786286704993664680))
comptime _WEIGHT_MIDDLE = bitcast[DType.uint64](Float64(0.5688888888888888889))


@always_inline
def rule_node(k: Int) -> D64:
    """Node k of the rule on (-1, 1)."""
    if k == 2:
        return UInt64(0)
    var far = _NODE_FAR if (k == 0 or k == 4) else _NODE_NEAR
    return (far | UInt64(0x8000000000000000)) if k < 2 else far


@always_inline
def rule_weight(k: Int) -> D64:
    if k == 2:
        return _WEIGHT_MIDDLE
    return _WEIGHT_FAR if (k == 0 or k == 4) else _WEIGHT_NEAR
