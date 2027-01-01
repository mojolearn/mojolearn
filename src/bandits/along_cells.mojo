# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW FAR AN ARGUMENT OF A POLICY IS MOVED, and what a movement made of an answer: the launches of bandits/along.mojo, whose note is the mathematics.

THE MEASURE of a number is how far it moves before what is made of it bends: of a sum of an arm's rewards, or of their squares, the arm's rounds (times tau
where the sum is judged over tau); of a weight's logarithm, and of a probability of an expert's, 1; of a propensity itself; of any other number the largest one
of its part of the record, or of its array (1 where all are 0). The settings and the counts of a record do not move.

A launch reads its array in runs of BD_RUN numbers. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dgt, dmax, dmul, dsub
from optimize.quad_words import QuadArgs
from bandits.words import BD_RUN, BW, F_A0, F_AB, F_AC, F_AG, F_AH, F_AN, F_AS, F_AT, F_AV, F_AW, F_K, F_P0, fw

# ---- what the argument is (a launch's KIND)
comptime AL_PLAIN = 0        # its largest number is the measure
comptime AL_STATE = 1        # a record
comptime AL_TAU = 2          # SoftmaxExplorer's
comptime AL_ONE = 3          # advice
comptime AL_OWN = 4          # propensities
#: the parts of a record whose largest number is their measure: G, h, V, C, theta, V0 and beta; a plain array is the first
comptime AL_PARTS = 7


@always_inline
def _part(w: BW, at: Int) -> Int:
    """The part that number `at` of the column, one of the record's behind its weights, lies in."""
    if at >= fw(w, F_AB):
        return 6
    if at >= fw(w, F_A0):
        return 5
    if at >= fw(w, F_AT):
        return 4
    if at >= fw(w, F_AC):
        return 3
    if at >= fw(w, F_AV):
        return 2
    return 1 if at >= fw(w, F_AH) else 0


@always_inline
def bd_along_most[KIND: Int](r: Int, a: QuadArgs, w: BW):
    """BC_ALONG_MOST. Of run r of the i2 numbers at i0, of i3 runs, the largest size in each part, to i1 + part i3 + r."""
    var to = w.unsafe_offset(a.i1 + r)
    for part in range(AL_PARTS):  # small-loop(the parts)
        to[unsafe_offset=part * a.i3] = D64_ZERO
    for e in range(r * BD_RUN, min((r + 1) * BD_RUN, a.i2)):  # the run
        var part = 0
        comptime if KIND == AL_STATE or KIND == AL_TAU:
            if a.i0 + e < fw(w, F_AG):
                continue
            part = _part(w, a.i0 + e)
        to[unsafe_offset=part * a.i3] = dmax(to[unsafe_offset=part * a.i3], dabs(w[unsafe_offset=a.i0 + e]))


@always_inline
def _largest(w: BW, at: Int, runs: Int) -> D64:
    var most = D64_ZERO
    for r in range(runs):  # the runs
        most = dmax(most, w[unsafe_offset=at + r])
    return most


@always_inline
def bd_along_step[KIND: Int](r: Int, a: QuadArgs, w: BW, measures: BW):
    """BC_ALONG_STEP. Of run r the largest |direction| over its number's measure, to i4 + r; the direction at i5; the rest as BC_ALONG_MOST has it.
    `measures`: AL_PARTS words of its own."""
    for part in range(AL_PARTS):  # small-loop(the parts)
        var most = _largest(w, a.i1 + part * a.i3, a.i3)
        measures[unsafe_offset=part] = most if dgt(most, D64_ZERO) else D64_ONE
    var k = fw(w, F_K)
    var found = D64_ZERO
    for e in range(r * BD_RUN, min((r + 1) * BD_RUN, a.i2)):  # the run
        var measure = measures[unsafe_offset=0]
        comptime if KIND == AL_ONE:
            measure = D64_ONE
        elif KIND == AL_OWN:
            measure = dabs(w[unsafe_offset=a.i0 + e])
        elif KIND != AL_PLAIN:
            var at = a.i0 + e
            if at < fw(w, F_AS):
                continue
            if at < fw(w, F_AW):  # (the sums, then the sums of squares)
                measure = dmax(w[unsafe_offset=fw(w, F_AN) + (at - fw(w, F_AS)) % k], D64_ONE)
                comptime if KIND == AL_TAU:
                    measure = dmul(measure, w[unsafe_offset=F_P0])
            elif at < fw(w, F_AG):
                measure = D64_ONE
            else:
                measure = measures[unsafe_offset=_part(w, at)]
        found = dmax(found, ddiv(dabs(w[unsafe_offset=a.i5 + e]), measure))
    w[unsafe_offset=a.i4 + r] = found


@always_inline
def bd_along_move[KIND: Int](u: Int, a: QuadArgs, w: BW):
    """BC_ALONG_MOVE. Number u of the i2 at i0 moved by the step at i4 times the direction at i5, to i6 + u, and by as much the other way, to i6 + i2 + u."""
    var v = w[unsafe_offset=a.i0 + u]
    var by = dmul(w[unsafe_offset=a.i4], w[unsafe_offset=a.i5 + u])
    comptime if KIND == AL_STATE or KIND == AL_TAU:
        if a.i0 + u < fw(w, F_AS):
            by = D64_ZERO
    w[unsafe_offset=a.i6 + u] = dadd(v, by)
    w[unsafe_offset=a.i6 + a.i2 + u] = dsub(v, by)


@always_inline
def bd_along_taken[SPREADS: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_ALONG_TAKEN. The arms taken at i0. SPREADS: of a number a round at i1 a table, 0 but in the arm taken, to i2 + u, K numbers a round. Else of a
    table at i1 the number of the arm taken in round u, to i2 + u."""
    var k = fw(w, F_K)
    comptime if SPREADS:
        var row = u // k
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i1 + row] if fw(w, a.i0 + row) == u - row * k else D64_ZERO
    else:
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i1 + u * k + fw(w, a.i0 + u)]


@always_inline
def bd_along_slope(u: Int, a: QuadArgs, w: BW):
    """BC_ALONG_SLOPE. The difference of answer u of the i2 at i0 and of the one i2 places behind, over twice the step at i3, to i1 + u."""
    var across = dmul(D64_TWO, w[unsafe_offset=a.i3])
    w[unsafe_offset=a.i1 + u] = ddiv(dsub(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i0 + a.i2 + u]), across)
