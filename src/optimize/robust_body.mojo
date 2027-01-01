# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH SCENARIOS A SOLUTION OF optimize.minimize_robust BREAKS (lane w1432; optimize/robust_sets.mojo runs these units, robust_program.mojo states the
problem): the functions f(x, u) and g(x, u) at one x and every scenario u.

  `robust_scan_unit`    unit t of T takes the scenarios t, t + T, t + 2 T, ..: of f - t (t the epigraph's variable, or the tail's) the largest and its
                        scenario, and of -(c + g) the same: four words. The first of equal ones is kept, and a value that is no number counts as infinite
  `robust_member_unit`  the same number of one named scenario

One thread a unit; the caller's words only; no allocation, no state."""
from checks.numerics import _nd_add, _nd_inf, _nd_sub
from optimize.linalg_body import PF, PI
from usermodel.eval import um_forward, um_header, um_load_three, um_ref
from usermodel.words import UH_OUT

# ---- the ints of a run; a place below 0: there is none
comptime RQ_N = 0          # the variables
comptime RQ_P = 1          # the numbers of a scenario
comptime RQ_COUNT = 2      # the scenarios
comptime RQ_UNITS = 3      # T
comptime RQ_F = 4          # f's plan in `a`, a program of (x, u)
comptime RQ_G = 5          # g's
comptime RQ_SCENARIOS = 6  # the scenarios in `a`, by rows
comptime RQ_POINT = 7      # in `s`: x, then t, then c
comptime RQ_MEMBERS = 8    # in `s`: the scenarios named, RQ_MOST of f's and RQ_MOST of g's (-1: none), then an answer for each
comptime RQ_MOST = 9
comptime RQ_LEN = 10

#: the words of a scanning unit's answer
comptime RS_WORDS = 4


@always_inline
def _shortfall(of_g: Bool, i: Int, a: PF, q: PI, s: PF, ws: PF) -> Float32:
    """f - t, or -(c + g), at scenario i."""
    var n = Int(q[unsafe_offset=RQ_N])
    var p = Int(q[unsafe_offset=RQ_P])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=RQ_G if of_g else RQ_F]))
    var x = s.unsafe_offset(Int(q[unsafe_offset=RQ_POINT]))
    var u = a.unsafe_offset(Int(q[unsafe_offset=RQ_SCENARIOS]) + i * p)
    um_load_three(plan, ws, x, n, u, p, u, p)
    um_forward(plan, ws)
    var v = um_ref(plan, ws, um_header(plan, UH_OUT))[unsafe_offset=0]
    var found = -_nd_add(x[unsafe_offset=n + 1], v) if of_g else _nd_sub(v, x[unsafe_offset=n])
    return found if found == found else _nd_inf()


@always_inline
def robust_scan_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var count = Int(q[unsafe_offset=RQ_COUNT])
    var units = Int(q[unsafe_offset=RQ_UNITS])
    for which in range(2):  # small-loop(the two functions)
        var worst = -_nd_inf()
        var place = -1
        if Int(q[unsafe_offset=RQ_F + which]) >= 0:
            for k in range((count - t + units - 1) // units):  # this unit's scenarios
                var i = t + k * units
                var v = _shortfall(which == 1, i, a, q, s, ws)
                if v > worst or place < 0:
                    worst = v
                    place = i
        s[unsafe_offset=t * RS_WORDS + 2 * which] = worst
        s[unsafe_offset=t * RS_WORDS + 2 * which + 1] = Float32(place)


@always_inline
def robust_member_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var most = Int(q[unsafe_offset=RQ_MOST])
    var members = s.unsafe_offset(Int(q[unsafe_offset=RQ_MEMBERS]))
    var i = Int(members[unsafe_offset=t])
    members[unsafe_offset=2 * most + t] = _shortfall(t >= most, i, a, q, s, ws) if i >= 0 else -_nd_inf()
