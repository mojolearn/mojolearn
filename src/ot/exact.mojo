# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EXACT TRANSPORT: the least cost of moving the masses a to the masses b, by the network simplex method (ot/simplex_cells.mojo states
the method and its rules), and partial transport as such a problem with idle sources and sinks beside the given ones.

WHY THE NETWORK SIMPLEX and not the library's linear programs (optimize/transport_lp.mojo, which stats.wasserstein_distance_nd asks):
a program of m n variables and m + n - 1 rows holds (m + n - 1) m n numbers and pivots over all of them; the tree holds m + n, and a
pivot prices the m n arcs, a thread a run, and walks one path. The optimum is the same; its plan, its duals and the choice among equal
plans are the method's, one rule on every column.

THE HOST queues pivots in batches of _QUEUE and reads one word between them; a batch past the optimum changes nothing.

CARE: four launches a pivot, three where the arcs are at most OT_FOLD runs, no wait inside a batch. No state."""
from ot.run import OtRun, ot_sized
from ot.scaling_cells import runs_of
from ot.words import (
    NQ_A, NQ_B, NQ_BIG, NQ_COST, NQ_DUAL, NQ_FLOW, NQ_LEVEL, NQ_M, NQ_MARK, NQ_N, NQ_PARENT, NQ_RATE, NQ_RATE2, NQ_STATE, NQ_TOL,
    NQ_UP, NQ_WHERE, NQ_WHERE2, NQ_WORDS, OK_BLOCK, OK_NS_BEST, OK_NS_DUAL, OK_NS_PIVOT, OK_NS_PLAN, OK_NS_PRICE,
    OK_NS_START, OT_BLOCK_PRICED, OT_FOLD, OT_RUN, OW_DIV, OW_MUL, OW_ONE,
)
from ot.simplex_cells import runs_priced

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


struct Transport(ImplicitlyCopyable, Movable):
    """A transport problem in the arena: masses a (m) and b (n) of one sum, and the m x n costs."""
    var a: Int
    var b: Int
    var cost: Int
    var m: Int
    var n: Int

    def __init__(out self, a: Int, b: Int, cost: Int, m: Int, n: Int):
        self.a = a
        self.b = b
        self.cost = cost
        self.m = m
        self.n = n


def transport_plan(mut r: OtRun, a: Int, b: Int, cost: Int, m: Int, n: Int, most: Int) raises -> Moved:
    """`transport_plans` of one problem."""
    var one: List[Transport] = [Transport(a, b, cost, m, n)]
    return transport_plans(r, one, most)[0]


def transport_plans(mut r: OtRun, asked: List[Transport], most: Int) raises -> List[Moved]:
    """The optimal plan of each problem (module note), at most `most` pivots each. The plans' room is taken first and stays; the method's own
    is given back. The problems share their waits: a batch of pivots of each that still goes on, then one."""
    comptime STATE = 4 if OT_BLOCK_PRICED else 2
    var count = len(asked)
    var made = List[Moved](capacity=count)
    for c in range(count):  # driver-loop: over the problems (the room of their answers)
        ot_sized("ot", asked[c].m * asked[c].n)
        var plan = r.m.take_words(asked[c].m * asked[c].n)
        var dual = r.m.take_words(asked[c].m + asked[c].n)
        made.append(Moved(plan, dual, dual + asked[c].m, 0, 0))
    var room = r.mark()
    var states = r.filled_ints(STATE * count, 0)
    var slack = r.number(_SLACK)
    var words = List[Int](length=NQ_WORDS * count, fill=0)
    for c in range(count):  # driver-loop: over the problems (the method's room)
        var p = asked[c]
        var nodes = p.m + p.n
        var runs = runs_priced(p.m * runs_of(p.n, OT_RUN))
        var groups = runs_of(runs, OT_FOLD)
        var q = NQ_WORDS * c
        words[q + NQ_M] = p.m
        words[q + NQ_N] = p.n
        words[q + NQ_COST] = p.cost
        words[q + NQ_A] = p.a
        words[q + NQ_B] = p.b
        words[q + NQ_PARENT] = r.m.take_ints(nodes)
        words[q + NQ_UP] = r.m.take_ints(nodes)
        words[q + NQ_FLOW] = r.m.take_words(nodes)
        words[q + NQ_DUAL] = made[c].u
        words[q + NQ_BIG] = r.m.take_ints(nodes)
        words[q + NQ_RATE] = r.m.take_words(runs)
        words[q + NQ_WHERE] = r.m.take_ints(runs)
        words[q + NQ_LEVEL] = r.m.take_ints(runs)
        words[q + NQ_RATE2] = r.m.take_words(groups)
        words[q + NQ_WHERE2] = r.m.take_ints(2 * groups)
        words[q + NQ_MARK] = r.m.take_ints(nodes)
        words[q + NQ_STATE] = states + STATE * c
        var size = r.greatest(p.cost, p.m * p.n)
        words[q + NQ_TOL] = r.joined[OW_MUL](size, slack, 1)
    var tables = r.table(words)
    for c in range(count):  # driver-loop: over the problems
        r.step[OK_NS_START](asked[c].m + asked[c].n, asked[c].m + asked[c].n, tables + NQ_WORDS * c)
    var turns = 0
    var open = count
    # (with OT_BLOCK_PRICED a turn whose window is empty makes no pivot: the steps themselves say where the method ends)
    while open > 0 and (OT_BLOCK_PRICED or turns <= most):  # driver-loop: over the batches of pivots
        for c in range(count):  # driver-loop: over the problems that go on
            if made[c].state != 0:
                continue
            var s = tables + NQ_WORDS * c
            var m = asked[c].m
            var n = asked[c].n
            var runs = runs_priced(m * runs_of(n, OT_RUN))
            var groups = runs_of(runs, OT_FOLD)
            for turn in range(turns + 1, turns + _QUEUE + 1):  # driver-loop: over a batch's pivots
                r.step[OK_NS_DUAL](m + n, 16 * (m + n), s)
                r.step[OK_NS_PRICE](runs, 4 * min(m * n, runs * OT_RUN), s)
                if groups > 1:
                    r.step[OK_NS_BEST](groups, 2 * runs, s)
                r.step[OK_NS_PIVOT](1, 64 + (2 * runs if groups == 1 else 0), s, turn, most)
        turns += _QUEUE
        var ends = r.read_ints(states, STATE * count)  # (and the pivots made, in the one wait)
        open = 0
        for c in range(count):  # small-loop(the problems)
            made[c].state = ends[STATE * c]
            made[c].pivots = ends[STATE * c + 1]
            if made[c].state == 0:
                open += 1
    for c in range(count):  # driver-loop: over the problems
        var nodes = asked[c].m + asked[c].n
        r.fill(made[c].plan, asked[c].m * asked[c].n, 0.0)
        r.step[OK_NS_PLAN](nodes, nodes, tables + NQ_WORDS * c, 0, made[c].plan)
    r.back(room)
    return made^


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
    var shares: List[Float64] = [(sum_b - mass) / Float64(idle), (sum_a - mass) / Float64(idle)]
    r.copied(a, more_a, m)
    r.fill(more_a + m, idle, shares[0])
    r.copied(b, more_b, n)
    r.fill(more_b + n, idle, shares[1])
    var even = levelled(r, more_a, more_b, rows, columns, String("ot.partial"), False)
    var moved = transport_plan(r, more_a, even, wide, rows, columns, most)
    # the given sources' and sinks' part of the wide plan
    r.step[OK_BLOCK](m * n, m * n, moved.plan, plan, m, n, rows, columns, fill)
    return Partly(plan, moved.u, moved.v, moved.u + m, moved.v + n, moved.state)
