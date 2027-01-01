# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF THE NETWORK SIMPLEX METHOD ON A TRANSPORT PROBLEM: m sources of mass a, n sinks of mass b, an arc of cost M_ij from
every source to every sink. ot/exact.mojo `transport_plan` queues them, a pivot after another.

THE BASIS is a spanning tree of the m + n nodes and one root. A source hangs from the root by an arc to it that carries a, a sink by
one from the root that carries b; those m + n artificial arcs cost more than any plan does, so an optimum uses none. A node keeps its
parent, whether its arc goes up to the parent, and what the arc carries.

THE GREAT COST IS COUNTED, NOT ADDED. A dual is k L + x with L the artificial cost, k a whole number and x a sum of costs along the
node's path to the root: k is 1 or -1, since a path ends in one artificial arc. A reduced cost M_ij - u_i - v_j is compared by the
count first and by x where the counts agree, so no digit of a cost is lost to a great number.

A PIVOT
  dual    every node's dual, a thread a node, by the walk to the root (made anew each time: no error gathers from pivot to pivot);
  price   the least reduced cost of a run of OT_RUN arcs of one source, a thread a run: all m n arcs are looked at;
  best    the least of a group of OT_FOLD runs, a thread a group (not queued where there is one group: the pivot's thread folds it);
  pivot   one thread: the least of the groups enters, the cycle it closes is walked, the arc that empties first leaves, and the path
          between the two is turned over. This is a walk along parents, each found by the one before: the one serial step.
The entering arc is the least by (count, x, source, sink). The leaving one is the last that empties met from the cycle's top in the
direction of the entering arc: with it the tree stays strongly feasible (Cunningham 1976: an arc that carries nothing points to the
root), so a pivot that moves no mass is never repeated and the method ends. Every choice is by these rules alone, so the plan, where
several are optimal, is the same on every column.

No launch, no allocation, no state."""
from core.d64_words import D64, D64_INF, D64_ZERO, dadd, deq, dgt, dlt, dneg, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from ot.scaling_cells import runs_of
from ot.words import (
    NQ_A, NQ_B, NQ_BIG, NQ_COST, NQ_DUAL, NQ_FLOW, NQ_LEVEL, NQ_M, NQ_MARK, NQ_N, NQ_PARENT, NQ_RATE, NQ_RATE2, NQ_STATE, NQ_TOL,
    NQ_UP, NQ_WHERE, NQ_WHERE2, OK_NS_BEST, OK_NS_DUAL, OK_NS_PIVOT, OK_NS_PLAN, OK_NS_PRICE, OK_NS_START, OT_BLOCK_PRICED, OT_FOLD,
    OT_RUN, OT_WINDOW,
)


@always_inline
def _w(i: StepInt32s, s: Int, k: Int) -> Int:
    return Int(i.load(s + k))


@always_inline
def runs_priced(runs: Int) -> Int:
    """Of a problem's `runs` runs the ones a turn looks at: all, or with OT_BLOCK_PRICED one window."""
    comptime if OT_BLOCK_PRICED:
        return min(runs, OT_WINDOW)
    else:
        return runs


@always_inline
def _better(level: Int, rate: D64, best_level: Int, best_rate: D64) -> Bool:
    """Whether an arc of `level` artificial costs to be saved and the rest `rate` enters before the best so far."""
    if level != best_level:
        return level > best_level
    return dlt(rate, best_rate)


@always_inline
def _least_of(i: StepInt32s, u: StepUInt64s, s: Int, first: Int, end: Int, mut level: Int, mut rate: D64, mut which: Int):
    """The best of runs first .. end - 1, the first of equal ones."""
    var levels = _w(i, s, NQ_LEVEL)
    var rates = _w(i, s, NQ_RATE)
    for r in range(first, end):  # the runs
        var here = Int(i.load(levels + r))
        var x = u.load(rates + r)
        if _better(here, x, level, rate):
            level = here
            rate = x
            which = r


@always_inline
def simplex_step[KIND: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step: a0 the description, a1 the turn's number (from 1: a pivot's stamp), a2 the most pivots; of the plan, a2 its word."""
    var s = q.a0
    var m = _w(i, s, NQ_M)
    var n = _w(i, s, NQ_N)
    var root = m + n
    var parent = _w(i, s, NQ_PARENT)
    var up = _w(i, s, NQ_UP)
    var flow = _w(i, s, NQ_FLOW)
    var state = _w(i, s, NQ_STATE)
    var cost = _w(i, s, NQ_COST)
    comptime if KIND == OK_NS_START:
        var mass = u.load(_w(i, s, NQ_A) + t) if t < m else u.load(_w(i, s, NQ_B) + t - m)
        i.store(parent + t, Int32(root))
        # (an arc that carries nothing points to the root)
        i.store(up + t, Int32(1) if t < m or deq(mass, D64_ZERO) else Int32(0))
        u.store(flow + t, mass)
        i.store(_w(i, s, NQ_MARK) + t, Int32(0))
    elif KIND == OK_NS_DUAL:
        if i.load(state) != Int32(0):
            return
        # u_i + v_j = M_ij on the tree: x(node) = M(node, parent) - x(parent)
        var node = t
        var sum = D64_ZERO
        var minus = False
        var above = Int(i.load(parent + node))
        while above != root:  # the path to the root
            var c = u.load(cost + (node * n + above - m if node < m else above * n + node - m))
            sum = dsub(sum, c) if minus else dadd(sum, c)
            minus = not minus
            node = above
            above = Int(i.load(parent + node))
        var big = 1 if node < m or i.load(up + node) == Int32(0) else -1
        u.store(_w(i, s, NQ_DUAL) + t, sum)
        i.store(_w(i, s, NQ_BIG) + t, Int32(-big if minus else big))
    elif KIND == OK_NS_PRICE:
        if i.load(state) != Int32(0):
            return
        var runs = runs_of(n, OT_RUN)
        var place = t
        comptime if OT_BLOCK_PRICED:
            place += Int(i.load(state + 2)) * OT_WINDOW
            if place >= m * runs:  # (behind the last window's runs)
                i.store(_w(i, s, NQ_LEVEL) + t, Int32(-3))
                u.store(_w(i, s, NQ_RATE) + t, D64_INF)
                return
        var row = place // runs
        var first = (place - row * runs) * OT_RUN
        var dual = _w(i, s, NQ_DUAL)
        var big = _w(i, s, NQ_BIG)
        var x = u.load(dual + row)
        var k = Int(i.load(big + row))
        var level = -3
        var rate = D64_INF
        var which = first
        for j in range(first, min(first + OT_RUN, n)):  # the run's arcs
            var here = k + Int(i.load(big + m + j))
            var r = dsub(dsub(u.load(cost + row * n + j), x), u.load(dual + m + j))
            if _better(here, r, level, rate):
                level = here
                rate = r
                which = j
        u.store(_w(i, s, NQ_RATE) + t, rate)
        i.store(_w(i, s, NQ_LEVEL) + t, Int32(level))
        i.store(_w(i, s, NQ_WHERE) + t, Int32(which))
    elif KIND == OK_NS_BEST:
        if i.load(state) != Int32(0):
            return
        var level = -3
        var rate = D64_INF
        var which = t * OT_FOLD
        _least_of(i, u, s, t * OT_FOLD, min((t + 1) * OT_FOLD, runs_priced(m * runs_of(n, OT_RUN))), level, rate, which)
        u.store(_w(i, s, NQ_RATE2) + t, rate)
        i.store(_w(i, s, NQ_WHERE2) + 2 * t, Int32(level))
        i.store(_w(i, s, NQ_WHERE2) + 2 * t + 1, Int32(which))
    elif KIND == OK_NS_PIVOT:
        if i.load(state) != Int32(0):
            return
        var each = runs_of(n, OT_RUN)
        var runs = runs_priced(m * each)
        var groups = runs_of(runs, OT_FOLD)
        var level = -3
        var rate = D64_INF
        var run = 0
        if groups == 1:  # (what the step before would fold is folded here: it is not queued)
            _least_of(i, u, s, 0, runs, level, rate, run)
        else:
            var where = _w(i, s, NQ_WHERE2)
            var rates = _w(i, s, NQ_RATE2)
            for g in range(groups):  # the groups
                var here = Int(i.load(where + 2 * g))
                var x = u.load(rates + g)
                if _better(here, x, level, rate):
                    level = here
                    rate = x
                    run = Int(i.load(where + 2 * g + 1))
        var none = level < 0 or (level == 0 and not dlt(rate, dneg(u.load(_w(i, s, NQ_TOL)))))
        var before = 0  # the runs of the windows before this turn's
        comptime if OT_BLOCK_PRICED:
            var windows = runs_of(m * each, OT_WINDOW)
            var window = Int(i.load(state + 2))
            before = window * OT_WINDOW
            i.store(state + 2, Int32(window + 1 if window + 1 < windows else 0))
            var empty = Int(i.load(state + 3)) + 1 if none else 0
            i.store(state + 3, Int32(empty))
            if none and empty < windows:  # (the next turn looks at the next window; the optimum is where no window has an arc)
                return
        if none:
            i.store(state, Int32(1))
            return
        var made = Int(i.load(state + 1))
        if made >= q.a2:  # (an arc would still enter: the limit of pivots ends the method)
            i.store(state, Int32(2))
            return
        i.store(state + 1, Int32(made + 1))
        var source = (before + run) // each
        var sink = m + Int(i.load(_w(i, s, NQ_WHERE) + run))
        # the cycle's top: the first node on the sink's path that is on the source's
        var mark = _w(i, s, NQ_MARK)
        var stamp = Int32(q.a1)
        var node = source
        while node != root:  # the source's path
            i.store(mark + node, stamp)
            node = Int(i.load(parent + node))
        var top = sink
        while top != root and i.load(mark + top) != stamp:  # the sink's path
            top = Int(i.load(parent + top))
        # what the cycle can carry, and the arc that empties first
        var most = D64_INF
        var leaves = source
        var at_source = True
        node = source
        while node != top:
            if i.load(up + node) != Int32(0) and dlt(u.load(flow + node), most):
                most = u.load(flow + node)
                leaves = node
            node = Int(i.load(parent + node))
        node = sink
        while node != top:
            if i.load(up + node) == Int32(0) and not dgt(u.load(flow + node), most):
                most = u.load(flow + node)
                leaves = node
                at_source = False
            node = Int(i.load(parent + node))
        node = source
        while node != top:
            var here = u.load(flow + node)
            u.store(flow + node, dsub(here, most) if i.load(up + node) != Int32(0) else dadd(here, most))
            node = Int(i.load(parent + node))
        node = sink
        while node != top:
            var here = u.load(flow + node)
            u.store(flow + node, dsub(here, most) if i.load(up + node) == Int32(0) else dadd(here, most))
            node = Int(i.load(parent + node))
        # the path from the entering arc's end to the leaving arc turned over
        node = source if at_source else sink
        var above = sink if at_source else source
        var upward = Int32(1) if at_source else Int32(0)
        var carried = most
        while True:  # the path
            var old_above = Int(i.load(parent + node))
            var old_up = i.load(up + node)
            var old_flow = u.load(flow + node)
            i.store(parent + node, Int32(above))
            i.store(up + node, upward)
            u.store(flow + node, carried)
            if node == leaves:
                break
            above = node
            upward = Int32(1) - old_up
            carried = old_flow
            node = old_above
    else:
        comptime assert KIND == OK_NS_PLAN
        var above = Int(i.load(parent + t))
        if above != root:
            var mass = u.load(flow + t)
            u.store(q.a2 + (t * n + above - m if t < m else above * n + t - m), mass if dgt(mass, D64_ZERO) else D64_ZERO)
