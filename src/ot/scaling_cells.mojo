# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF SINKHORN'S SCALINGS: item t of each, over H problems that share a cost, in binary64 words. With K the kernel
exp(-M / reg) (times a reference plan c where the regularization is relative to one), a plan is u_i K_ij v_j, and

  balanced      u = a / (K v)                    f = log a - logsumexp(log K + g)
  unbalanced    u = (a / (K v)) ^ (reg_m / (reg_m + reg))
  partial       f = min(log a - logsumexp(log K + g) - s, 0), s the logarithm of the factor that brings the mass to m
  stabilized    the potentials alpha, beta stand in the kernel, exp((alpha + beta - M) / reg); scalings above tau are taken into them
  translation   of an unbalanced run: after an iteration u grows and v falls by exp(t / reg), t the best shift of the two potentials
                against each other: the t at which <a, exp(-(f + t) / reg_m1)> = <b, exp(-(g - t) / reg_m2)>. The plan u K v stands
                still, the next iteration begins nearer to the end (Sejourne, Vialard, Peyre 2022)

THE ORDER of a sum over a line is fixed: runs of OT_RUN terms ascending, a thread a run; the runs' sums ascending. In the
logarithms' domain a run holds its greatest term and the sum of the others relative to it, and the runs meet the same way.
A PROBLEM THAT HAS HALTED CHANGES NOTHING: `halt` holds the iteration it halted in, and a step of a later one leaves it. A step
raises it with its own iteration's number, which no item of the same step reads as halted, so the answer of one problem depends
neither on the others nor on the order of the threads.

No launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dgt, disnan, dlog, dlt, dmax, dmin, dmul,
    dneg, dpow, dsqrt, dsub,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from ot.words import (
    OK_ABSORB, OK_ABSORB_KERNEL, OK_BAR_LOG, OK_BAR_MEAN, OK_BAR_SPREAD, OK_BAR_UPDATE, OK_CHANGE, OK_CHANGE_PART, OK_COST_PART,
    OK_FACTOR, OK_GREEDY_PICK, OK_GREEDY_SPREAD, OK_GREEDY_START, OK_GREEDY_TURN, OK_KERNEL, OK_LINES, OK_OFF, OK_OFF_PART, OK_PARTS,
    OK_PLAN, OK_REVERT, OK_SHIFT, OK_SHIFT_BY, OK_SHIFT_PART, OK_UPDATE, OT_FOLD, OT_RUN, SB_LOG, SB_PARTIAL, SB_SIDE, SB_STABLE, SB_UNBALANCED, SQ_ABSORB, SQ_C, SQ_CAT,
    SQ_COST, SQ_ERR, SQ_FACTOR, SQ_H, SQ_HALT, SQ_K, SQ_KEACH, SQ_KIND, SQ_M, SQ_N, SQ_NITER, SQ_OFFS, SQ_PARTS, SQ_REG, SQ_SIDE,
    SQ_SIDE0, SQ_STOP, SQ_TAU, SS_BEFORE, SS_EACH, SS_HELD, SS_INVERSE, SS_NOW, SS_POWER, SS_WEIGHT,
)


@always_inline
def runs_of(terms: Int, run: Int) -> Int:
    return (terms + run - 1) // run


@always_inline
def _w(i: StepInt32s, s: Int, k: Int) -> Int:
    """Word k of the description at s."""
    return Int(i.load(s + k))


@always_inline
def _side[SIDE: Int](i: StepInt32s, s: Int, k: Int) -> Int:
    return Int(i.load(s + SQ_SIDE0 + SIDE * SQ_SIDE + k))


@always_inline
def _halted(i: StepInt32s, s: Int, h: Int, it: Int) -> Bool:
    return Int(i.load(_w(i, s, SQ_HALT) + h)) < it


@always_inline
def _finite(x: D64) -> Bool:
    return (x & D64_INF) != D64_INF


@always_inline
def joined_runs[LOG: Bool](u: StepUInt64s, at: Int, runs: Int) -> D64:
    """The sum of a line from its runs' pairs of words."""
    comptime if LOG:
        var top = D64_NEG_INF
        for p in range(runs):  # the line's runs
            top = dmax(top, u.load(at + 2 * p))
        if deq(top, D64_NEG_INF):
            return D64_NEG_INF
        var acc = D64_ZERO
        for p in range(runs):  # the line's runs
            var here = u.load(at + 2 * p)
            if not deq(here, D64_NEG_INF):
                acc = dadd(acc, dmul(u.load(at + 2 * p + 1), dexp(dsub(here, top))))
        return dadd(top, dlog(acc))
    else:
        var acc = D64_ZERO
        for p in range(runs):  # the line's runs
            acc = dadd(acc, u.load(at + 2 * p))
        return acc


@always_inline
def _reference[LOG: Bool](i: StepInt32s, u: StepUInt64s, s: Int, h: Int, row: Int, column: Int, x: D64) -> D64:
    """A kernel's entry x times the reference plan c."""
    var form = _w(i, s, SQ_C)
    if form == 0:
        return x
    comptime if LOG:
        if form == 1:
            return dadd(x, dadd(u.load(_side[0](i, s, SS_WEIGHT) + h * _side[0](i, s, SS_EACH) + row),
                                u.load(_side[1](i, s, SS_WEIGHT) + h * _side[1](i, s, SS_EACH) + column)))
        var c = u.load(_w(i, s, SQ_CAT) + row * _w(i, s, SQ_N) + column)
        return D64_NEG_INF if deq(c, D64_ZERO) else dadd(x, dlog(c))
    else:
        if form == 1:
            return dmul(x, dmul(u.load(_side[0](i, s, SS_WEIGHT) + h * _side[0](i, s, SS_EACH) + row),
                                u.load(_side[1](i, s, SS_WEIGHT) + h * _side[1](i, s, SS_EACH) + column)))
        return dmul(x, u.load(_w(i, s, SQ_CAT) + row * _w(i, s, SQ_N) + column))


@always_inline
def _entry[LOG: Bool](i: StepInt32s, u: StepUInt64s, s: Int, h: Int, e: Int) -> D64:
    """Entry e of problem h's plan."""
    var m = _w(i, s, SQ_M)
    var n = _w(i, s, SQ_N)
    var row = e // n
    var k = u.load(_w(i, s, SQ_K) + h * _w(i, s, SQ_KEACH) + e)
    var x = u.load(_side[0](i, s, SS_NOW) + h * m + row)
    var y = u.load(_side[1](i, s, SS_NOW) + h * n + e - row * n)
    comptime if LOG:
        var all = dadd(dadd(k, x), y)
        return D64_ZERO if deq(all, D64_NEG_INF) else dexp(all)
    else:
        return dmul(dmul(x, k), y)


@always_inline
def _log_of(x: D64) -> D64:
    return D64_NEG_INF if deq(x, D64_ZERO) else dlog(x)


@always_inline
def _relaxed_share[SIDE: Int](i: StepInt32s, u: StepUInt64s, s: Int) -> D64:
    """reg / reg_m of a side, 0 where its marginal is held (reg_m infinite): reg times 1 / (reg_m + reg), over reg_m / (reg_m + reg)."""
    return ddiv(dmul(u.load(_w(i, s, SQ_REG)), u.load(_side[SIDE](i, s, SS_INVERSE))), u.load(_side[SIDE](i, s, SS_POWER)))


@always_inline
def _greedy_runs(m: Int, n: Int) -> Int:
    return runs_of(m + n, OT_FOLD)


@always_inline
def scaling_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (ot/words.mojo): a0 the description, a1 the iteration, a2 the other side's numbers or the answer."""
    comptime LOG = (BITS & SB_LOG) != 0
    comptime SIDE = 1 if (BITS & SB_SIDE) != 0 else 0
    comptime OTHER = 1 - SIDE
    comptime STABLE = (BITS & SB_STABLE) != 0
    var s = q.a0
    var it = q.a1
    var m = _w(i, s, SQ_M)
    var n = _w(i, s, SQ_N)
    comptime if KIND == OK_KERNEL:
        var h = t // (m * n)
        var e = t - h * m * n
        var row = e // n
        var x = ddiv(dneg(u.load(_w(i, s, SQ_COST) + e)), u.load(_w(i, s, SQ_REG)))
        comptime if not LOG:
            x = dexp(x)
        u.store(_w(i, s, SQ_K) + t, _reference[LOG](i, u, s, h, row, e - row * n, x))
    elif KIND == OK_PARTS:
        var lines = m if SIDE == 0 else n
        var across = n if SIDE == 0 else m
        var runs = runs_of(across, OT_RUN)
        var h = t // (lines * runs)
        if _halted(i, s, h, it):
            return
        var r = t - h * lines * runs
        var line = r // runs
        var first = (r - line * runs) * OT_RUN
        var last = min(first + OT_RUN, across)
        var at = _w(i, s, SQ_K) + h * _w(i, s, SQ_KEACH) + (line * n if SIDE == 0 else line)
        var apart = 1 if SIDE == 0 else n
        var other = q.a2 + h * across
        var to = _w(i, s, SQ_PARTS) + 2 * t
        var acc = D64_ZERO
        comptime if LOG:
            var top = D64_NEG_INF
            for k in range(first, last):  # the run's terms
                top = dmax(top, dadd(u.load(at + k * apart), u.load(other + k)))
            if not deq(top, D64_NEG_INF):
                for k in range(first, last):  # the run's terms
                    var x = dadd(u.load(at + k * apart), u.load(other + k))
                    if not deq(x, D64_NEG_INF):
                        acc = dadd(acc, dexp(dsub(x, top)))
            u.store(to, top)
            u.store(to + 1, acc)
        else:
            for k in range(first, last):  # the run's terms
                acc = dadd(acc, dmul(u.load(at + k * apart), u.load(other + k)))
            u.store(to, acc)
    elif KIND == OK_UPDATE:
        var lines = m if SIDE == 0 else n
        var runs = runs_of(n if SIDE == 0 else m, OT_RUN)
        var h = t // lines
        if _halted(i, s, h, it):
            return
        var line = t - h * lines
        var total = joined_runs[LOG](u, _w(i, s, SQ_PARTS) + 2 * t * runs, runs)
        var weight = u.load(_side[SIDE](i, s, SS_WEIGHT) + h * _side[SIDE](i, s, SS_EACH) + line)
        var made: D64
        comptime if LOG:
            made = D64_NEG_INF if deq(weight, D64_NEG_INF) else dsub(weight, total)
            comptime if (BITS & SB_PARTIAL) != 0:
                made = dmin(dsub(made, u.load(_w(i, s, SQ_FACTOR))), D64_ZERO)
        else:
            made = D64_ZERO if deq(weight, D64_ZERO) else ddiv(weight, total)
            comptime if (BITS & SB_UNBALANCED) != 0:
                made = D64_ZERO if deq(made, D64_ZERO) else dpow(made, u.load(_side[SIDE](i, s, SS_POWER)))
                comptime if STABLE:
                    var held = u.load(_side[SIDE](i, s, SS_HELD) + t)
                    if not deq(made, D64_ZERO):
                        made = dmul(made, dexp(dneg(dmul(held, u.load(_side[SIDE](i, s, SS_INVERSE))))))
        var now = _side[SIDE](i, s, SS_NOW) + t
        u.store(_side[SIDE](i, s, SS_BEFORE) + t, u.load(now))
        u.store(now, made)
        if disnan(made) or deq(made, D64_INF):
            i.lower_to(_w(i, s, SQ_HALT) + h, Int32(it))
            i.raise_to(_w(i, s, SQ_KIND) + h, Int32(1))
        comptime if STABLE:
            if dgt(made, u.load(_w(i, s, SQ_TAU))):
                i.raise_to(_w(i, s, SQ_ABSORB) + h, Int32(it))
    elif KIND == OK_OFF_PART:
        var every = runs_of(n, OT_RUN)
        var h = t // every
        if _halted(i, s, h, it):
            return
        var runs = runs_of(m, OT_RUN)
        var acc = D64_ZERO
        var parts = _w(i, s, SQ_PARTS)
        var now = _side[1](i, s, SS_NOW) + h * n
        var weights = _side[1](i, s, SS_WEIGHT) + h * _side[1](i, s, SS_EACH)
        for j in range((t - h * every) * OT_RUN, min((t - h * every + 1) * OT_RUN, n)):  # the run's columns
            var total = joined_runs[LOG](u, parts + 2 * (h * n + j) * runs, runs)
            var v = u.load(now + j)
            var b = u.load(weights + j)
            var off: D64
            comptime if LOG:
                var mass = dadd(v, total)
                off = dsub(D64_ZERO if deq(mass, D64_NEG_INF) else dexp(mass), D64_ZERO if deq(b, D64_NEG_INF) else dexp(b))
            else:
                off = dsub(dmul(v, total), b)
            acc = dadd(acc, dmul(off, off))
        u.store(_w(i, s, SQ_OFFS) + t, acc)
    elif KIND == OK_OFF:
        if _halted(i, s, t, it):
            return
        var runs = runs_of(n, OT_RUN)
        var acc = D64_ZERO
        for r in range(runs):  # the problem's runs
            acc = dadd(acc, u.load(_w(i, s, SQ_OFFS) + t * runs + r))
        _settle(t, it, s, dsqrt(acc), i, u)
    elif KIND == OK_CHANGE_PART:
        var runs = runs_of(max(m, n), OT_FOLD)
        var h = t // (2 * runs)
        if _halted(i, s, h, it):
            return
        var r = t - 2 * h * runs
        var rows = r < runs
        var lines = m if rows else n
        var first = (r if rows else r - runs) * OT_FOLD
        var now = (_side[0](i, s, SS_NOW) if rows else _side[1](i, s, SS_NOW)) + h * lines
        var before = (_side[0](i, s, SS_BEFORE) if rows else _side[1](i, s, SS_BEFORE)) + h * lines
        var gap = D64_ZERO
        var size = D64_ONE
        for k in range(first, min(first + OT_FOLD, lines)):  # the run's scalings
            var x = u.load(now + k)
            var y = u.load(before + k)
            if x != y:
                gap = dmax(gap, dabs(dsub(x, y)))
            comptime if not LOG:
                size = dmax(size, dmax(dabs(x), dabs(y)))
        u.store(_w(i, s, SQ_OFFS) + 2 * t, gap)
        u.store(_w(i, s, SQ_OFFS) + 2 * t + 1, size)
    elif KIND == OK_CHANGE:
        if _halted(i, s, t, it):
            return
        var runs = runs_of(max(m, n), OT_FOLD)
        var at = _w(i, s, SQ_OFFS) + 4 * t * runs
        var both = D64_ZERO
        for side in range(2):  # small-loop(the two sides)
            var gap = D64_ZERO
            var size = D64_ONE
            for r in range(runs):  # the side's runs
                gap = dmax(gap, u.load(at + 2 * (side * runs + r)))
                size = dmax(size, u.load(at + 2 * (side * runs + r) + 1))
            comptime if LOG:
                both = dmax(both, gap)
            else:
                both = dadd(both, ddiv(gap, dadd(size, size)))
        _settle(t, it, s, both, i, u)
    elif KIND == OK_REVERT:
        var h = t // (m + n)
        if Int(i.load(_w(i, s, SQ_KIND) + h)) != 1:
            return
        var k = t - h * (m + n)
        if k < m:
            u.store(_side[0](i, s, SS_NOW) + h * m + k, u.load(_side[0](i, s, SS_BEFORE) + h * m + k))
        else:
            u.store(_side[1](i, s, SS_NOW) + h * n + k - m, u.load(_side[1](i, s, SS_BEFORE) + h * n + k - m))
    elif KIND == OK_ABSORB_KERNEL:
        var h = t // (m * n)
        if Int(i.load(_w(i, s, SQ_ABSORB) + h)) != it or i.load(_w(i, s, SQ_KIND) + h) == Int32(1):
            return
        var e = t - h * m * n
        var row = e // n
        var column = e - row * n
        var reg = u.load(_w(i, s, SQ_REG))
        var f = dadd(u.load(_side[0](i, s, SS_HELD) + h * m + row), dmul(reg, _log_of(u.load(_side[0](i, s, SS_NOW) + h * m + row))))
        var g = dadd(u.load(_side[1](i, s, SS_HELD) + h * n + column),
                     dmul(reg, _log_of(u.load(_side[1](i, s, SS_NOW) + h * n + column))))
        var x = ddiv(dsub(dadd(f, g), u.load(_w(i, s, SQ_COST) + e)), reg)
        x = D64_ZERO if deq(x, D64_NEG_INF) else dexp(x)
        u.store(_w(i, s, SQ_K) + t, _reference[False](i, u, s, h, row, column, x))
    elif KIND == OK_ABSORB:
        var lines = m if SIDE == 0 else n
        var h = t // lines
        if Int(i.load(_w(i, s, SQ_ABSORB) + h)) != it or i.load(_w(i, s, SQ_KIND) + h) == Int32(1):
            return
        var now = _side[SIDE](i, s, SS_NOW) + t
        var held = _side[SIDE](i, s, SS_HELD) + t
        var before = _side[SIDE](i, s, SS_BEFORE) + t
        var x = u.load(now)
        u.store(held, dadd(u.load(held), dmul(u.load(_w(i, s, SQ_REG)), _log_of(x))))
        # (what stood before, relative to what is taken in: the change of the iteration is still there to be looked at)
        u.store(before, D64_ONE if deq(x, D64_ZERO) else ddiv(u.load(before), x))
        u.store(now, D64_ONE)
    elif KIND == OK_PLAN:
        u.store(q.a2 + t, _entry[LOG](i, u, s, 0, t))
    elif KIND == OK_COST_PART:
        var cells = m * n
        var runs = runs_of(cells, OT_FOLD)
        var h = t // runs
        var acc = D64_ZERO
        for e in range((t - h * runs) * OT_FOLD, min((t - h * runs + 1) * OT_FOLD, cells)):  # the run's entries
            acc = dadd(acc, dmul(_entry[LOG](i, u, s, h, e), u.load(_w(i, s, SQ_COST) + e)))
        u.store(q.a2 + t, acc)
    elif KIND == OK_LINES:
        var runs = runs_of(n, OT_RUN)
        var now = _side[0](i, s, SS_NOW)
        var parts = _w(i, s, SQ_PARTS)
        var first = t * OT_RUN
        var last = min(first + OT_RUN, m)
        var top = D64_NEG_INF
        # (a row's mass is joined once, an exp a run of it, and kept for the second pass: among the call's words, behind the runs'
        # sums, since a kilobyte of every device thread's frame would be reserved for it otherwise)
        var masses = q.a2 + 2 * runs_of(m, OT_RUN)
        for row in range(first, last):  # the run's rows
            var x = dadd(u.load(now + row), joined_runs[True](u, parts + 2 * row * runs, runs))
            u.store(masses + row, x)
            top = dmax(top, x)
        var acc = D64_ZERO
        if not deq(top, D64_NEG_INF):
            for row in range(first, last):  # the run's rows
                var x = u.load(masses + row)
                if not deq(x, D64_NEG_INF):
                    acc = dadd(acc, dexp(dsub(x, top)))
        u.store(q.a2 + 2 * t, top)
        u.store(q.a2 + 2 * t + 1, acc)
    elif KIND == OK_FACTOR:
        var at = _w(i, s, SQ_FACTOR)
        u.store(at, dsub(u.load(at + 1), joined_runs[True](u, q.a2, runs_of(m, OT_RUN))))
    elif KIND == OK_GREEDY_START:
        var lines = m if SIDE == 0 else n
        var runs = runs_of(n if SIDE == 0 else m, OT_RUN)
        var h = t // lines
        var line = t - h * lines
        var mass = dmul(u.load(_side[SIDE](i, s, SS_NOW) + t), joined_runs[False](u, _w(i, s, SQ_PARTS) + 2 * t * runs, runs))
        u.store(_w(i, s, SQ_OFFS) + h * (m + n) + (0 if SIDE == 0 else m) + line,
                dsub(mass, u.load(_side[SIDE](i, s, SS_WEIGHT) + h * _side[SIDE](i, s, SS_EACH) + line)))
    elif KIND == OK_GREEDY_PICK:
        var runs = _greedy_runs(m, n)
        var h = t // runs
        if _halted(i, s, h, it):
            return
        var first = (t - h * runs) * OT_FOLD
        var at = _w(i, s, SQ_OFFS) + h * (m + n)
        var most = dabs(u.load(at + first))
        var which = first
        for k in range(first + 1, min(first + OT_FOLD, m + n)):  # the run's lines
            if dlt(most, dabs(u.load(at + k))):
                most = dabs(u.load(at + k))
                which = k
        u.store(_w(i, s, SQ_PARTS) + t, most)
        i.store(_w(i, s, SQ_FACTOR) + t, Int32(which))
    elif KIND == OK_GREEDY_TURN:
        if _halted(i, s, t, it):
            return
        var h = _w(i, s, SQ_H)
        var runs = _greedy_runs(m, n)
        var most = u.load(_w(i, s, SQ_PARTS) + t * runs)
        var line = Int(i.load(_w(i, s, SQ_FACTOR) + t * runs))
        for r in range(1, runs):  # the problem's runs
            if dlt(most, u.load(_w(i, s, SQ_PARTS) + t * runs + r)):
                most = u.load(_w(i, s, SQ_PARTS) + t * runs + r)
                line = Int(i.load(_w(i, s, SQ_FACTOR) + t * runs + r))
        var rows = line < m
        var place = line if rows else line - m
        var now = _side[0](i, s, SS_NOW) + t * m + place if rows else _side[1](i, s, SS_NOW) + t * n + place
        var weight = u.load(_side[0](i, s, SS_WEIGHT) + t * _side[0](i, s, SS_EACH) + place if rows else (
            _side[1](i, s, SS_WEIGHT) + t * _side[1](i, s, SS_EACH) + place))
        var old = u.load(now)
        var off = _w(i, s, SQ_OFFS) + t * (m + n) + line
        # (the line's mass is its weight and what it is off by; over its scaling, the kernel's sum)
        var total = ddiv(dadd(u.load(off), weight), old)
        var made = D64_ZERO if deq(weight, D64_ZERO) else ddiv(weight, total)
        _settle(t, it, s, most, i, u)
        if not _finite(made):
            i.lower_to(_w(i, s, SQ_HALT) + t, Int32(it - 1))
            i.store(_w(i, s, SQ_KIND) + t, Int32(1))
            return
        if Int(i.load(_w(i, s, SQ_HALT) + t)) <= it:  # (within the tolerance already: nothing is scaled)
            i.lower_to(_w(i, s, SQ_HALT) + t, Int32(it - 1))
            return
        u.store(now, made)
        u.store(off, dsub(dmul(made, total), weight))
        u.store(_w(i, s, SQ_PARTS) + h * runs + t, dsub(made, old))
        i.store(_w(i, s, SQ_FACTOR) + h * runs + t, Int32(line))
    elif KIND == OK_GREEDY_SPREAD:
        var most = max(m, n)
        var h = t // most
        if _halted(i, s, h, it):
            return
        var k = t - h * most
        var turned = _w(i, s, SQ_H) * _greedy_runs(m, n) + h
        var line = Int(i.load(_w(i, s, SQ_FACTOR) + turned))
        var by = u.load(_w(i, s, SQ_PARTS) + turned)
        var rows = line < m
        if k >= (n if rows else m):
            return
        var place = line * n + k if rows else k * n + line - m
        var other = u.load(_side[1](i, s, SS_NOW) + h * n + k if rows else _side[0](i, s, SS_NOW) + h * m + k)
        var off = _w(i, s, SQ_OFFS) + h * (m + n) + (m + k if rows else k)
        u.store(off, dadd(u.load(off), dmul(dmul(u.load(_w(i, s, SQ_K) + place), by), other)))
    elif KIND == OK_BAR_LOG:
        var runs = runs_of(m, OT_RUN)
        var total = joined_runs[LOG](u, _w(i, s, SQ_PARTS) + 2 * t * runs, runs)
        var x = u.load(_side[1](i, s, SS_NOW) + t)
        comptime if LOG:
            u.store(q.a2 + t, dadd(x, total))
        else:
            u.store(q.a2 + t, _log_of(dmul(x, total)))
    elif KIND == OK_BAR_MEAN:
        var acc = D64_ZERO
        for h in range(_w(i, s, SQ_H)):  # the problems
            var w = u.load(q.a3 + h)
            if not deq(w, D64_ZERO):
                acc = dadd(acc, dmul(w, u.load(q.a2 + h * n + t)))
        u.store(q.a4 + t, acc)
    elif KIND == OK_BAR_UPDATE:
        var mass = u.load(q.a2 + t)
        var now = _side[1](i, s, SS_NOW) + t
        if deq(mass, D64_NEG_INF):
            return
        var by = dsub(u.load(q.a4 + t % n), mass)
        comptime if LOG:
            u.store(now, dadd(u.load(now), by))
        else:
            u.store(now, D64_ZERO if deq(by, D64_NEG_INF) else dmul(u.load(now), dexp(by)))
            comptime if STABLE:
                if dgt(u.load(now), u.load(_w(i, s, SQ_TAU))):
                    i.raise_to(_w(i, s, SQ_ABSORB) + t // n, Int32(it))
    elif KIND == OK_SHIFT_PART:
        var runs = runs_of(max(m, n), OT_FOLD)
        var h = t // (2 * runs)
        if _halted(i, s, h, it):
            return
        var r = t - 2 * h * runs
        var rows = r < runs
        var lines = m if rows else n
        var first = (r if rows else r - runs) * OT_FOLD
        var now = (_side[0](i, s, SS_NOW) if rows else _side[1](i, s, SS_NOW)) + h * lines
        var weights = (_side[0](i, s, SS_WEIGHT) + h * _side[0](i, s, SS_EACH) if rows else (
            _side[1](i, s, SS_WEIGHT) + h * _side[1](i, s, SS_EACH)))
        var share = _relaxed_share[0](i, u, s) if rows else _relaxed_share[1](i, u, s)
        var acc = D64_ZERO
        for k in range(first, min(first + OT_FOLD, lines)):  # the run's scalings
            var w = u.load(weights + k)
            var x = u.load(now + k)
            if deq(w, D64_ZERO) or deq(x, D64_ZERO):
                continue
            acc = dadd(acc, w if deq(share, D64_ZERO) else dmul(w, dpow(x, dneg(share))))
        u.store(_w(i, s, SQ_OFFS) + t, acc)
    elif KIND == OK_SHIFT:
        if _halted(i, s, t, it):
            return
        var runs = runs_of(max(m, n), OT_FOLD)
        var at = _w(i, s, SQ_OFFS) + 2 * t * runs
        var first = D64_ZERO
        var second = D64_ZERO
        for r in range(runs):  # a side's runs
            first = dadd(first, u.load(at + r))
            second = dadd(second, u.load(at + runs + r))
        var both = dadd(_relaxed_share[0](i, u, s), _relaxed_share[1](i, u, s))
        var by = D64_ONE
        if dgt(both, D64_ZERO) and dgt(first, D64_ZERO) and dgt(second, D64_ZERO):
            by = dexp(ddiv(dlog(ddiv(first, second)), both))
        u.store(_w(i, s, SQ_OFFS) + 2 * _w(i, s, SQ_H) * runs + t, by if _finite(by) and dgt(by, D64_ZERO) else D64_ONE)
    elif KIND == OK_SHIFT_BY:
        var h = t // (m + n)
        if _halted(i, s, h, it):
            return
        var k = t - h * (m + n)
        var by = u.load(_w(i, s, SQ_OFFS) + 2 * _w(i, s, SQ_H) * runs_of(max(m, n), OT_FOLD) + h)
        if k < m:
            var now = _side[0](i, s, SS_NOW) + h * m + k
            u.store(now, dmul(u.load(now), by))
        else:
            var now = _side[1](i, s, SS_NOW) + h * n + k - m
            u.store(now, ddiv(u.load(now), by))
    else:
        comptime assert KIND == OK_BAR_SPREAD
        var problems = _w(i, s, SQ_H)
        var mean = D64_ZERO
        for h in range(problems):  # the problems
            var x = u.load(q.a2 + h * n + t)
            mean = dadd(mean, D64_ZERO if deq(x, D64_NEG_INF) else dexp(x))
        mean = ddiv(mean, dfrom_int(problems))
        var acc = D64_ZERO
        for h in range(problems):  # the problems
            var x = u.load(q.a2 + h * n + t)
            var off = dsub(D64_ZERO if deq(x, D64_NEG_INF) else dexp(x), mean)
            acc = dadd(acc, dmul(off, off))
        u.store(q.a3 + t, dsqrt(ddiv(acc, dfrom_int(problems))))


@always_inline
def _settle(h: Int, it: Int, s: Int, err: D64, i: StepInt32s, u: StepUInt64s):
    """Problem h's error after iteration `it`: kept, and the problem halts where it is below the tolerance or none."""
    u.store(_w(i, s, SQ_ERR) + h, err)
    i.store(_w(i, s, SQ_NITER) + h, Int32(it))
    if disnan(err):
        i.lower_to(_w(i, s, SQ_HALT) + h, Int32(it))
        i.raise_to(_w(i, s, SQ_KIND) + h, Int32(1))
    elif dlt(err, u.load(_w(i, s, SQ_STOP))):
        i.lower_to(_w(i, s, SQ_HALT) + h, Int32(it))
        i.raise_to(_w(i, s, SQ_KIND) + h, Int32(2))
