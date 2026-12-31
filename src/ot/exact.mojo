# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EXACT TRANSPORT: the least cost of moving the masses a to the masses b, by the network simplex method (ot/simplex_cells.mojo states
the method and its rules), and partial transport as such a problem with idle sources and sinks beside the given ones.

WHY THE NETWORK SIMPLEX and not the library's linear programs (optimize/transport_lp.mojo, which stats.wasserstein_distance_nd asks):
a program of m n variables and m + n - 1 rows holds (m + n - 1) m n numbers and pivots over all of them; the tree holds m + n, and a
pivot prices the m n arcs, a thread a run, and walks one path. The optimum is the same; its plan, its duals and the choice among equal
plans are the method's, one rule on every column.

THE HOST queues pivots in batches of _QUEUE and reads one word between them; a batch past the optimum changes nothing.

CARE: four launches a pivot, no wait inside a batch. No state."""
from ot.run import OtRun, ot_sized
from ot.scaling_cells import runs_of
from ot.words import (
    NQ_A, NQ_B, NQ_BIG, NQ_COST, NQ_DUAL, NQ_FLOW, NQ_LEVEL, NQ_M, NQ_MARK, NQ_N, NQ_PARENT, NQ_RATE, NQ_RATE2, NQ_STATE, NQ_TOL,
    NQ_UP, NQ_WHERE, NQ_WHERE2, NQ_WORDS, OK_BLOCK, OK_FILL, OK_NS_BEST, OK_NS_DUAL, OK_NS_PIVOT, OK_NS_PLAN, OK_NS_PRICE,
    OK_NS_START, OT_FOLD, OT_RUN, OW_DIV, OW_MUL, OW_ONE,
)

comptime _QUEUE = 32
#: a reduced cost below this share of the greatest cost enters: a path's sum of costs is good to a few units in the sixteenth digit
comptime _SLACK = 1e-12


struct Moved(ImplicitlyCopyable, Movable):
    """An optimal plan in the arena: its m x n masses, the duals of the two sides, and how the method ended (1 at an optimum, 0 or 2
    at its limit of pivots), after how many."""
    var plan: Int
    var u: Int
    var v: Int
    var state: Int
    var pivots: Int

    def __init__(out self, plan: Int, u: Int, v: Int, state: Int, pivots: Int):
        self.plan = plan
        self.u = u
        self.v = v
        self.state = state
        self.pivots = pivots


def levelled(mut r: OtRun, a: Int, b: Int, m: Int, n: Int, who: String, check: Bool) raises -> Int:
    """b brought to the sum of a, the word it stands at: the two sums agree to 1e-5 of their size (float32 weights that sum to one
    are off by a few units in the seventh digit), or are refused where `check`. Waits."""
    var total_a = r.folded(a, m)
    var total_b = r.folded(b, n)
    var sum_a = r.read(total_a, 1)[0]
    var sum_b = r.read(total_b, 1)[0]
    if not (sum_a > 0.0) or not (sum_b > 0.0):
        raise Error("ValueError: mojolearn." + who + ": the weights of each side need a positive sum")
    if check and abs(sum_a - sum_b) > 1e-5 * max(sum_a, sum_b):
        raise Error("ValueError: mojolearn." + who + ": a and b vector must have the same sum")
    var by = r.joined[OW_DIV](total_a, total_b, 1)
    return r.joined[OW_MUL + OW_ONE](b, by, n)


def transport_plan(mut r: OtRun, a: Int, b: Int, cost: Int, m: Int, n: Int, most: Int) raises -> Moved:
    """The optimal plan of masses a and b of one sum (module note), at most `most` pivots. The plan's room is taken first and stays;
    the method's own is given back."""
    ot_sized("ot", m * n)
    var plan = r.m.take_words(m * n)
    var dual = r.m.take_words(m + n)
    var room = r.mark()
    var runs = m * runs_of(n, OT_RUN)
    var groups = runs_of(runs, OT_FOLD)
    var q = List[Int](length=NQ_WORDS, fill=0)
    q[NQ_M] = m
    q[NQ_N] = n
    q[NQ_COST] = cost
    q[NQ_A] = a
    q[NQ_B] = b
    q[NQ_PARENT] = r.m.take_ints(m + n)
    q[NQ_UP] = r.m.take_ints(m + n)
    q[NQ_FLOW] = r.m.take_words(m + n)
    q[NQ_DUAL] = dual
    q[NQ_BIG] = r.m.take_ints(m + n)
    q[NQ_RATE] = r.m.take_words(runs)
    q[NQ_WHERE] = r.m.take_ints(runs)
    q[NQ_LEVEL] = r.m.take_ints(runs)
    q[NQ_RATE2] = r.m.take_words(groups)
    q[NQ_WHERE2] = r.m.take_ints(2 * groups)
    q[NQ_MARK] = r.m.take_ints(m + n)
    q[NQ_STATE] = r.filled_ints(2, 0)
    var size = r.greatest(cost, m * n)
    var slack = r.number(_SLACK)
    q[NQ_TOL] = r.joined[OW_MUL](size, slack, 1)
    var s = r.table(q)
    r.step[OK_NS_START](m + n, m + n, s)
    var made = 0
    var state = 0
    while made <= most and state == 0:  # driver-loop: over the batches of pivots
        for _ in range(_QUEUE):  # driver-loop: over a batch's pivots
            made += 1
            r.step[OK_NS_DUAL](m + n, 16 * (m + n), s)
            r.step[OK_NS_PRICE](runs, 4 * m * n, s)
            r.step[OK_NS_BEST](groups, 2 * runs, s)
            r.step[OK_NS_PIVOT](1, 64, s, made, most)
        state = r.read_ints(q[NQ_STATE], 1)[0]
    var pivots = r.read_ints(q[NQ_STATE] + 1, 1)[0]
    var zero = r.number(0.0)
    r.step[OK_FILL](m * n, m * n, plan, zero)
    r.step[OK_NS_PLAN](m + n, m + n, s, 0, plan)
    r.back(room)
    return Moved(plan, dual, dual + m, state, pivots)


struct Partly(ImplicitlyCopyable, Movable):
    """A partial plan: its m x n masses, the duals of the given sides and of the first idle source and sink, how the method ended."""
    var plan: Int
    var u: Int
    var v: Int
    var idle_u: Int
    var idle_v: Int
    var state: Int

    def __init__(out self, plan: Int, u: Int, v: Int, idle_u: Int, idle_v: Int, state: Int):
        self.plan = plan
        self.u = u
        self.v = v
        self.idle_u = idle_u
        self.idle_v = idle_v
        self.state = state


def partial_transport(mut r: OtRun, a: Int, b: Int, cost: Int, m: Int, n: Int, sum_a: Float64, sum_b: Float64, mass: Float64,
                      idle: Int, most: Int) raises -> Partly:
    """The cheapest plan that moves `mass` from a to b (Chapel, Alaya, Gasso 2020): `idle` sources share what b does not get, `idle`
    sinks what a keeps, at no cost, and between idle ones at more than any plan pays."""
    var plan = r.m.take_words(m * n)
    var rows = m + idle
    var columns = n + idle
    var most_cost = r.greatest(cost, m * n)
    var size = r.read(most_cost, 1)[0]
    var fill = r.numbers([0.0, 2.0 * size + 1.0])
    var wide = r.m.take_words(rows * columns)
    r.step[OK_BLOCK](rows * columns, rows * columns, cost, wide, rows, columns, m, n, fill)
    var more_a = r.m.take_words(rows)
    var more_b = r.m.take_words(columns)
    var shares = r.numbers([(sum_b - mass) / Float64(idle), (sum_a - mass) / Float64(idle)])
    r.copied(a, more_a, m)
    r.step[OK_FILL](idle, idle, more_a + m, shares)
    r.copied(b, more_b, n)
    r.step[OK_FILL](idle, idle, more_b + n, shares + 1)
    var even = levelled(r, more_a, more_b, rows, columns, String("ot.partial"), False)
    var moved = transport_plan(r, more_a, even, wide, rows, columns, most)
    # the given sources' and sinks' part of the wide plan
    r.step[OK_BLOCK](m * n, m * n, moved.plan, plan, m, n, rows, columns, fill)
    return Partly(plan, moved.u, moved.v, moved.u + m, moved.v + n, moved.state)
