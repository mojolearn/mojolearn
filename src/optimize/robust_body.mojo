# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCENARIOS OF optimize.minimize_robust, SIDE BY SIDE (lane w1432; optimize/robust_sets.mojo runs these units, robust_program.mojo states the
problem): the functions f(x, u) and g(x, u) at one x and every scenario u. T units share the scenarios of a launch: unit t takes t, t + T, t + 2 T, ...
T follows from the count of scenarios alone, so what a unit folds, and its order, is the same on every column.

WHICH SCENARIOS A SOLUTION BREAKS
  `robust_scan_unit`    of f - t (t the epigraph's variable, or the tail's) the largest and its scenario, and of -(c + g) the same: four words. The first
                        of equal ones is kept, and a value that is no number counts as infinite
  `robust_member_unit`  the same number of one named scenario
SUMS OVER ALL OF THEM, for a mean and for a tail that a solve's rows do not hold. Of function 0 or 1 (the unit's number // T), its LOSS being f or -g:
  `robust_value_unit`   every scenario's loss, a word each
  `robust_bin_unit`, `robust_bin_sum_unit`   how many of the losses whose upper bits are the ones asked have each of the 256 values of the next eight: four
                        rounds find the k-th largest loss exactly, whatever the losses are
  `robust_weigh_unit`   every scenario's weight: one number above a level, one at it, 0 below
  `robust_near_unit`    the scenario whose loss is nearest to a level, how near, and whether it lies above
  `robust_cross_unit`   the largest distance by which a scenario lies on the other side of a level than its weight says; a weight below 0: not asked
  `robust_part_unit`    the sum of weight times f (or g), and of its gradient in x, each with what float32 lost of it (Knuth's two-sum)
  `robust_fold_unit`    one number of the answer: the T partial sums of it, and a line's term, L z

THE SCENARIOS MAY COME IN BLOCKS (the words RN_FIRST and RN_COUNT; a block begins at a multiple of T): a unit goes on with the numbers it had, over its
scenarios in their own order, so the answer does not depend on the blocks.

One thread a unit; the caller's words only; no allocation, no state."""
from std.memory import bitcast
from checks.numerics import _nd_add, _nd_inf, _nd_mul, _nd_sub
from optimize.linalg_body import PF, PI
from usermodel.arith import word_int
from usermodel.eval import um_forward, um_header, um_load_three, um_read_inputs, um_ref, um_swept_back
from usermodel.words import UH_OUT, UH_SLOTS

# ---- the ints of a run; a place below 0: there is none
comptime RQ_N = 0          # the variables
comptime RQ_P = 1          # the numbers of a scenario
comptime RQ_COUNT = 2      # the scenarios
comptime RQ_UNITS = 3      # T
comptime RQ_F = 4          # f's plan in `a`, a program of (x, u)
comptime RQ_G = 5          # g's
comptime RQ_SCENARIOS = 6  # the scenarios of a block in `s`, by rows
comptime RQ_POINT = 7      # in `s`: x, then t, then c
comptime RQ_MEMBERS = 8    # in `s`: the scenarios named, RQ_MOST of f's and RQ_MOST of g's (-1: none), then an answer for each
comptime RQ_MOST = 9
comptime RQ_NOW = 10       # in `s`: what a launch is asked, the RN_* words
comptime RQ_VALUES = 11    # in `s`: the losses of one function, a word a scenario
comptime RQ_WEIGHTS = 12   # in `s`: f's weights, then g's
comptime RQ_BINS = 13      # in `s`: 256 counts a unit, then their sums
comptime RQ_PARTS = 14     # in `s`: n + 1 sums a unit, then what was lost of each
comptime RQ_LINES = 15     # in `s`: L of f's answer, L of g's, z, then the answer: RQ_LINE words each
comptime RQ_LINE = 16
comptime RQ_LEN = 17

# ---- what a launch is asked
comptime RN_FIRST = 0   # the block's first scenario, and its scenarios
comptime RN_COUNT = 1
comptime RN_SHIFT = 2   # the bits behind the eight that are counted
comptime RN_PREFIX = 3  # the bits before them (a whole number's bit pattern)
comptime RN_LEVEL = 4
comptime RN_ABOVE = 5   # the weight above the level, and at it
comptime RN_AT = 6
comptime RN_LEN = 7

#: the words of a scanning unit's answer
comptime RS_WORDS = 4


@always_inline
def _evaluated(which: Int, i: Int, a: PF, q: PI, s: PF, ws: PF) -> Float32:
    """f (0) or g (1) at scenario i, whose evaluation then stands in `ws`."""
    var n = Int(q[unsafe_offset=RQ_N])
    var p = Int(q[unsafe_offset=RQ_P])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=RQ_F + which]))
    var x = s.unsafe_offset(Int(q[unsafe_offset=RQ_POINT]))
    var first = Int(s[unsafe_offset=Int(q[unsafe_offset=RQ_NOW]) + RN_FIRST])
    var u = s.unsafe_offset(Int(q[unsafe_offset=RQ_SCENARIOS]) + (i - first) * p)
    um_load_three(plan, ws, x, n, u, p, u)
    um_forward(plan, ws)
    return um_ref(plan, ws, um_header(plan, UH_OUT))[unsafe_offset=0]


@always_inline
def _shortfall(which: Int, i: Int, a: PF, q: PI, s: PF, ws: PF) -> Float32:
    """f - t, or -(c + g), at scenario i."""
    var held = s.unsafe_offset(Int(q[unsafe_offset=RQ_POINT]) + Int(q[unsafe_offset=RQ_N]))
    var v = _evaluated(which, i, a, q, s, ws)
    var found = -_nd_add(held[unsafe_offset=1], v) if which == 1 else _nd_sub(v, held[unsafe_offset=0])
    return found if found == found else _nd_inf()


@always_inline
def _shares(t: Int, units: Int, count: Int) -> Int:
    """How many of `count` scenarios, counted from the block's first, are unit t's."""
    return (count - t + units - 1) // units if count > t else 0


@always_inline
def robust_scan_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var now = s.unsafe_offset(Int(q[unsafe_offset=RQ_NOW]))
    var first = Int(now[unsafe_offset=RN_FIRST])
    var own = _shares(t, units, Int(now[unsafe_offset=RN_COUNT]))
    for which in range(2):  # small-loop(the two functions)
        var told = s.unsafe_offset(t * RS_WORDS + 2 * which)
        var worst = -_nd_inf()
        var place = -1
        if first > 0:  # (a later block: on from where the last one left)
            worst = told[unsafe_offset=0]
            place = Int(told[unsafe_offset=1])
        if Int(q[unsafe_offset=RQ_F + which]) >= 0:
            for k in range(own):  # this unit's scenarios
                var i = first + t + k * units
                var v = _shortfall(which, i, a, q, s, ws)
                if v > worst or place < 0:
                    worst = v
                    place = i
        told[unsafe_offset=0] = worst
        told[unsafe_offset=1] = Float32(place)


@always_inline
def robust_member_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var most = Int(q[unsafe_offset=RQ_MOST])
    var members = s.unsafe_offset(Int(q[unsafe_offset=RQ_MEMBERS]))
    var now = s.unsafe_offset(Int(q[unsafe_offset=RQ_NOW]))
    var first = Int(now[unsafe_offset=RN_FIRST])
    var i = Int(members[unsafe_offset=t])
    if i < 0:
        members[unsafe_offset=2 * most + t] = -_nd_inf()
    elif i >= first and i < first + Int(now[unsafe_offset=RN_COUNT]):
        members[unsafe_offset=2 * most + t] = _shortfall(1 if t >= most else 0, i, a, q, s, ws)


# ---------------------------------------------------------------- sums over every scenario


@always_inline
def robust_value_unit(job: Int, a: PF, q: PI, s: PF, ws: PF):
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var which = job // units
    var t = job - which * units
    var now = s.unsafe_offset(Int(q[unsafe_offset=RQ_NOW]))
    var first = Int(now[unsafe_offset=RN_FIRST])
    var values = s.unsafe_offset(Int(q[unsafe_offset=RQ_VALUES]))
    for k in range(_shares(t, units, Int(now[unsafe_offset=RN_COUNT]))):  # this unit's scenarios
        var i = first + t + k * units
        var v = _evaluated(which, i, a, q, s, ws)
        if which == 1:
            v = -v
        if v == Float32(0):
            v = Float32(0)  # (one zero: a count of bits tells two apart, a comparison does not)
        values[unsafe_offset=i] = v if v == v else _nd_inf()


@always_inline
def _ordered(v: Float32) -> UInt32:
    """The bits of v as a whole number that is larger where v is."""
    var bits = bitcast[DType.uint32](v)
    return ~bits if (bits >> 31) != 0 else bits | UInt32(0x80000000)


@always_inline
def robust_bin_unit(t: Int, q: PI, s: PF):
    var count = Int(q[unsafe_offset=RQ_COUNT])
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var now = s.unsafe_offset(Int(q[unsafe_offset=RQ_NOW]))
    var shift = UInt64(Int(now[unsafe_offset=RN_SHIFT]))
    var prefix = UInt64(bitcast[DType.uint32](now[unsafe_offset=RN_PREFIX]))
    var values = s.unsafe_offset(Int(q[unsafe_offset=RQ_VALUES]))
    var bins = s.unsafe_offset(Int(q[unsafe_offset=RQ_BINS]) + t * 256)
    for b in range(256):  # small-loop(the counts)
        bins[unsafe_offset=b] = Float32(0)
    for k in range(_shares(t, units, count)):  # this unit's scenarios
        var key = UInt64(_ordered(values[unsafe_offset=t + k * units]))
        if (key >> (shift + 8)) == prefix:
            var b = Int((key >> shift) & 255)
            bins[unsafe_offset=b] = bins[unsafe_offset=b] + Float32(1)


@always_inline
def robust_bin_sum_unit(b: Int, q: PI, s: PF):
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var bins = s.unsafe_offset(Int(q[unsafe_offset=RQ_BINS]))
    var total = Float32(0)
    for t in range(units):  # small-loop(the units: whole numbers below 2^24, which float32 adds exactly)
        total = total + bins[unsafe_offset=t * 256 + b]
    bins[unsafe_offset=units * 256 + b] = total


@always_inline
def robust_weigh_unit(job: Int, q: PI, s: PF):
    var count = Int(q[unsafe_offset=RQ_COUNT])
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var which = job // units
    var t = job - which * units
    var now = s.unsafe_offset(Int(q[unsafe_offset=RQ_NOW]))
    var level = now[unsafe_offset=RN_LEVEL]
    var above = now[unsafe_offset=RN_ABOVE]
    var same = now[unsafe_offset=RN_AT]
    var values = s.unsafe_offset(Int(q[unsafe_offset=RQ_VALUES]))
    var weights = s.unsafe_offset(Int(q[unsafe_offset=RQ_WEIGHTS]) + which * count)
    for k in range(_shares(t, units, count)):  # this unit's scenarios
        var i = t + k * units
        var v = values[unsafe_offset=i]
        var w = Float32(0)
        if v > level:
            w = above
        elif v == level:
            w = same
        weights[unsafe_offset=i] = w


@always_inline
def robust_near_unit(t: Int, q: PI, s: PF):
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var level = s[unsafe_offset=Int(q[unsafe_offset=RQ_NOW]) + RN_LEVEL]
    var values = s.unsafe_offset(Int(q[unsafe_offset=RQ_VALUES]))
    var nearest = -_nd_inf()  # (less the distance: the largest is the nearest, as the scan's words are read)
    var place = -1
    var over = Float32(0)
    for k in range(_shares(t, units, Int(q[unsafe_offset=RQ_COUNT]))):  # this unit's scenarios
        var i = t + k * units
        var v = values[unsafe_offset=i]
        var less = _nd_sub(level, v) if v > level else _nd_sub(v, level)
        if less > nearest or place < 0:
            nearest = less
            place = i
            over = Float32(1) if v > level else Float32(0)
    s[unsafe_offset=t * RS_WORDS] = nearest
    s[unsafe_offset=t * RS_WORDS + 1] = Float32(place)
    s[unsafe_offset=t * RS_WORDS + 2] = over


@always_inline
def robust_cross_unit(job: Int, q: PI, s: PF):
    var count = Int(q[unsafe_offset=RQ_COUNT])
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var which = job // units
    var t = job - which * units
    var level = s[unsafe_offset=Int(q[unsafe_offset=RQ_NOW]) + RN_LEVEL]
    var values = s.unsafe_offset(Int(q[unsafe_offset=RQ_VALUES]))
    var weights = s.unsafe_offset(Int(q[unsafe_offset=RQ_WEIGHTS]) + which * count)
    var most = -_nd_inf()
    for k in range(_shares(t, units, count)):  # this unit's scenarios
        var i = t + k * units
        var w = weights[unsafe_offset=i]
        if w < Float32(0):
            continue
        var v = values[unsafe_offset=i]
        var by = _nd_sub(level, v) if w > Float32(0) else _nd_sub(v, level)
        if by > most:
            most = by
    s[unsafe_offset=t * RS_WORDS] = most


@always_inline
def _added(total: PF, lost: PF, j: Int, v: Float32):
    """Sum j with v added, and what float32 loses of it kept beside it."""
    var before = total[unsafe_offset=j]
    var after = _nd_add(before, v)
    var part = _nd_sub(after, before)
    var gone = _nd_add(_nd_sub(before, _nd_sub(after, part)), _nd_sub(v, part))
    total[unsafe_offset=j] = after
    lost[unsafe_offset=j] = _nd_add(lost[unsafe_offset=j], gone)


@always_inline
def robust_part_unit(job: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[unsafe_offset=RQ_N])
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var which = job // units
    var t = job - which * units
    var now = s.unsafe_offset(Int(q[unsafe_offset=RQ_NOW]))
    var first = Int(now[unsafe_offset=RN_FIRST])
    var weights = s.unsafe_offset(Int(q[unsafe_offset=RQ_WEIGHTS]) + which * Int(q[unsafe_offset=RQ_COUNT]))
    var total = s.unsafe_offset(Int(q[unsafe_offset=RQ_PARTS]) + 2 * t * (n + 1))
    var lost = total.unsafe_offset(n + 1)
    if first == 0:
        for j in range(2 * (n + 1)):  # small-loop(the sums)
            total[unsafe_offset=j] = Float32(0)
    var plan = a.unsafe_offset(Int(q[unsafe_offset=RQ_F + which]))
    var slopes = ws.unsafe_offset(2 * um_header(plan, UH_SLOTS))
    for k in range(_shares(t, units, Int(now[unsafe_offset=RN_COUNT]))):  # this unit's scenarios
        var i = first + t + k * units
        var w = weights[unsafe_offset=i]
        if not (w > Float32(0)):
            continue
        var v = _evaluated(which, i, a, q, s, ws)
        um_read_inputs(plan, um_swept_back(plan, ws, 0), slopes)
        _added(total, lost, 0, _nd_mul(w, v))
        for j in range(n):  # small-loop(the variables)
            _added(total, lost, 1 + j, _nd_mul(w, slopes[unsafe_offset=j]))


@always_inline
def robust_fold_unit(job: Int, q: PI, s: PF):
    """Number j of the answer of z: 0 its value, 1 + k its slope in z_k."""
    var n = Int(q[unsafe_offset=RQ_N])
    var units = Int(q[unsafe_offset=RQ_UNITS])
    var wide = Int(q[unsafe_offset=RQ_LINE])
    var which = job // wide
    var j = job - which * wide
    var lines = s.unsafe_offset(Int(q[unsafe_offset=RQ_LINES]))
    var line = lines.unsafe_offset(which * wide)
    var found = Float32(0)
    if j <= n:
        var total = Float32(0)
        var lost = Float32(0)
        for t in range(units):  # small-loop(the units: one number's partial sums)
            var parts = s.unsafe_offset(Int(q[unsafe_offset=RQ_PARTS]) + 2 * t * (n + 1))
            var v = parts[unsafe_offset=j]
            var after = _nd_add(total, v)
            var part = _nd_sub(after, total)
            var gone = _nd_add(_nd_sub(total, _nd_sub(after, part)), _nd_sub(v, part))
            total = after
            lost = _nd_add(lost, _nd_add(gone, parts[unsafe_offset=n + 1 + j]))
        found = _nd_add(total, lost) if lost == lost else total  # (an infinite sum has lost no number)
    if j > 0:
        found = _nd_add(found, line[unsafe_offset=j - 1])
    else:
        var z = lines.unsafe_offset(2 * wide)
        for k in range(wide - 1):  # small-loop(z: the problem's variables)
            found = _nd_add(found, _nd_mul(line[unsafe_offset=k], z[unsafe_offset=k]))
    lines[unsafe_offset=3 * wide + j] = found
