# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SINKHORN'S ITERATIONS, the plans over the steps of ot/scaling_cells.mojo: `scaled` solves H problems that share a cost and the
first weights (POT's b of one column a problem), by the method its caller names:

  sinkhorn                   the scalings u = a / (K v), v = b / (K' u) of the kernel exp(-M / reg) themselves
  sinkhorn_log               the same iteration on log u and log v: for a reg so small that the kernel underflows
  sinkhorn_stabilized        the scalings, those above tau taken into the kernel's potentials (Schmitzer 2019, algorithm 2)
  sinkhorn_epsilon_scaling   the stabilized iteration at regularizations falling from epsilon0 to reg, each begun from the last one's
                             potentials (algorithm 3)
  greenkhorn                 one row or column a step, the one farthest from its weight (Altschuler, Weed, Rigollet 2017)
  sinkhorn_translation_invariant   unbalanced: the scalings, their two sides moved against each other by the best shift after each
                             iteration (Sejourne, Vialard, Peyre 2022): few iterations where reg_m is large beside reg

WHEN IT STOPS. A balanced problem is looked at in the first iteration and in every tenth after it: the distance of the plan's column
sums from b, the root of the sum of squares, against stopThr (the row sums are a's exactly then). The sums that check needs are the
next iteration's own, which takes them over. An unbalanced or a partial one is looked at the same way by how much its scalings
changed. greenkhorn stops where the farthest row or column is within stopThr. Each problem stops by itself.

A number that is none (an underflowed kernel) stops a problem at the scalings before it, as POT's does, and the caller is told.

CARE: a launch a step; the host waits once in ten iterations. No state."""
from ot.run import OtRun, host_plus, ot_sized
from ot.scaling_cells import runs_of
from ot.words import (
    OK_ABSORB, OK_ABSORB_KERNEL, OK_CHANGE, OK_CHANGE_PART, OK_COST_PART, OK_FACTOR, OK_FILL_INTS, OK_GREEDY_PICK,
    OK_GREEDY_SPREAD, OK_GREEDY_START, OK_GREEDY_TURN, OK_KERNEL, OK_LINES, OK_MAP, OK_OFF, OK_OFF_PART, OK_PARTS, OK_PLAN, OK_REVERT,
    OK_SHIFT, OK_SHIFT_BY, OK_SHIFT_PART, OK_UPDATE, OM_EXP, OM_LOG, OT_FOLD, OT_NEVER, OT_RUN, OW_ADD, OW_DIV, OW_MUL, OW_ONE,
    SB_LOG, SB_PARTIAL, SB_SHIFT, SB_SIDE, SB_STABLE, SB_UNBALANCED, SQ_ABSORB, SQ_C, SQ_CAT, SQ_COST, SQ_ERR, SQ_FACTOR, SQ_H, SQ_HALT, SQ_K, SQ_KEACH, SQ_KIND,
    SQ_M, SQ_N, SQ_NITER, SQ_OFFS, SQ_PARTS, SQ_REG, SQ_SIDE, SQ_SIDE0, SQ_STOP, SQ_TAU, SQ_WORDS, SS_BEFORE, SS_EACH, SS_HELD,
    SS_INVERSE, SS_NOW, SS_POWER, SS_WEIGHT,
)
from checks.numerics import identical_log64
from std.math import isinf

#: the methods (the schema's codes)
comptime SM_SINKHORN = 0
comptime SM_LOG = 1
comptime SM_STABILIZED = 2
comptime SM_EPSILON = 3
comptime SM_GREEDY = 4
comptime SM_SHIFTED = 5

#: a problem is looked at once in so many iterations
comptime _LOOK = 10
#: greedy steps queued between two looks at what has halted
comptime _GREEDY_QUEUE = 64


struct ScalingAsk(Copyable, Movable):
    """What a scaling run is asked for: the arrays by the words they stand at in the arena."""
    var m: Int
    var n: Int
    var problems: Int
    var a: Int
    var b: Int            # a problem after another
    var cost: Int
    var reg: Float64
    var method: Int
    var most: Int         # iterations
    var stop: Float64
    var tau: Float64
    var epsilon0: Float64
    var inner: Int        # epsilon scaling: iterations a regularization
    var reference: Int    # 0 none, 1 the product of the weights, 2 the matrix at `reference_at`
    var reference_at: Int
    var relaxed: Bool     # the marginals are, by reg_m
    var reg_m: List[Float64]
    var mass: Float64     # partial transport of so much; below 0: all of it
    var start_f: Int      # logarithms of the scalings to begin from, or -1
    var start_g: Int
    var log_a: Int        # the weights' own logarithms, where the caller has them already, or -1 (each): a caller's loop makes them once
    var log_b: Int

    def __init__(out self, m: Int, n: Int, a: Int, b: Int, cost: Int, reg: Float64, method: Int, most: Int, stop: Float64):
        self.m = m
        self.n = n
        self.problems = 1
        self.a = a
        self.b = b
        self.cost = cost
        self.reg = reg
        self.method = method
        self.most = most
        self.stop = stop
        self.tau = 1000.0
        self.epsilon0 = 10000.0
        self.inner = 100
        self.reference = 0
        self.reference_at = 0
        self.relaxed = False
        self.reg_m = [0.0, 0.0]
        self.mass = -1.0
        self.start_f = -1
        self.start_g = -1
        self.log_a = -1
        self.log_b = -1


struct Scaled(Movable):
    """What a scaling run left in the arena."""
    var s: Int            # the description
    var logs: Bool        # the scalings are logarithms
    var m: Int
    var n: Int
    var problems: Int
    var err: List[Float64]
    var niter: List[Int]
    var kind: List[Int]
    var log_u: Int        # the logarithms of the scalings of every problem, whatever the method: a problem after another
    var log_v: Int

    def __init__(out self, s: Int, logs: Bool, m: Int, n: Int, problems: Int):
        self.s = s
        self.logs = logs
        self.m = m
        self.n = n
        self.problems = problems
        self.err = List[Float64]()
        self.niter = List[Int]()
        self.kind = List[Int]()
        self.log_u = 0
        self.log_v = 0

    def none(self) -> Bool:
        """A problem met a number that is none."""
        return 1 in self.kind

    def unfinished(self) -> Bool:
        """A problem ran out of iterations."""
        return 0 in self.kind


struct _Frame(Copyable, Movable):
    """The description while it is made, and where its parts stand."""
    var words: List[Int]
    var at: Int

    def __init__(out self):
        self.words = List[Int](length=SQ_WORDS, fill=0)
        self.at = 0

    def side(self, which: Int, k: Int) -> Int:
        return self.words[SQ_SIDE0 + which * SQ_SIDE + k]

    def put(mut self, which: Int, k: Int, v: Int):
        self.words[SQ_SIDE0 + which * SQ_SIDE + k] = v


def _frame(mut r: OtRun, ask: ScalingAsk, logs: Bool, each: Bool, firsts: Int = 1) raises -> _Frame:
    """The room of a run and its description. `each`: a kernel a problem; `firsts`: how many first weights there are, one for all the
    problems or one a problem."""
    var f = _Frame()
    var m = ask.m
    var n = ask.n
    var h = ask.problems
    var cells = m * n
    ot_sized("ot", (h if each else 1) * cells)
    f.words[SQ_M] = m
    f.words[SQ_N] = n
    f.words[SQ_H] = h
    f.words[SQ_K] = r.m.take_words((h if each else 1) * cells)
    f.words[SQ_KEACH] = cells if each else 0
    f.words[SQ_COST] = ask.cost
    f.words[SQ_REG] = r.number(ask.reg)
    f.words[SQ_C] = ask.reference
    f.words[SQ_CAT] = ask.reference_at
    f.words[SQ_HALT] = r.filled_ints(h, OT_NEVER)
    f.words[SQ_KIND] = r.filled_ints(h, 0)
    f.words[SQ_NITER] = r.filled_ints(h, 0)
    f.words[SQ_ERR] = r.filled(h, 0.0)
    var greedy = runs_of(m + n, OT_FOLD)
    var parts = max(2 * h * max(m * runs_of(n, OT_RUN), n * runs_of(m, OT_RUN)), h * (greedy + 1))
    ot_sized("ot", parts)
    f.words[SQ_PARTS] = r.m.take_words(parts)
    f.words[SQ_STOP] = r.number(ask.stop)
    f.words[SQ_TAU] = r.number(ask.tau)
    f.words[SQ_ABSORB] = r.filled_ints(h, 0)
    # (the last: OK_LINES' sums, two a run, and behind them the rows' masses)
    f.words[SQ_OFFS] = r.m.take_words(max(h * (m + n), 4 * h * runs_of(max(m, n), OT_FOLD), 2 * runs_of(m, OT_RUN) + m))
    var weights: List[Int] = [ask.a, ask.b]
    var sizes: List[Int] = [firsts * m, h * n]
    var known: List[Int] = [ask.log_a, ask.log_b]
    for side in range(2):  # small-loop(the two sides)
        var count = h * (m if side == 0 else n)
        if logs:
            weights[side] = known[side] if known[side] >= 0 else r.mapped[OM_LOG](weights[side], sizes[side])
        f.put(side, SS_WEIGHT, weights[side])
        f.put(side, SS_EACH, (m if firsts > 1 else 0) if side == 0 else n)
        f.put(side, SS_NOW, r.m.take_words(count))
        f.put(side, SS_BEFORE, r.m.take_words(count))
        var relaxed = ask.reg_m[side]
        # (an infinite reg_m holds the marginal: the power 1, the inverse 0)
        var held = isinf(relaxed)
        f.put(side, SS_POWER, r.number(1.0 if held or not ask.relaxed else relaxed / (relaxed + ask.reg)))
        f.put(side, SS_INVERSE, r.number(0.0 if held or not ask.relaxed else 1.0 / (relaxed + ask.reg)))
    if ask.mass >= 0.0:
        f.words[SQ_FACTOR] = r.numbers([0.0, identical_log64(ask.mass)])  # (the owned logarithm: it enters the answer's bits)
    elif ask.method == SM_GREEDY:
        f.words[SQ_FACTOR] = r.m.take_ints(h * (greedy + 1))
    return f^


def _begin(mut r: OtRun, f: _Frame, ask: ScalingAsk, logs: Bool) raises:
    """The scalings a run begins from: one share of a mass of 1 each (their logarithms), POT's, or the caller's."""
    var h = ask.problems
    var given: List[Int] = [ask.start_f, ask.start_g]
    for side in range(2):  # small-loop(the two sides)
        var each = ask.m if side == 0 else ask.n
        var now = f.side(side, SS_NOW)
        if given[side] >= 0:
            if logs:
                r.copied(given[side], now, each)
            else:
                r.step[OK_MAP, OM_EXP](each, 16 * each, given[side], now)
            var done = 1
            while done < h:  # driver-loop: over the doublings: all the problems from the one start
                var more = min(done, h - done)
                r.copied(now, now + done * each, more * each)
                done += more
        else:
            r.fill(now, h * each, 0.0 if logs else 1.0 / Float64(each))
        r.copied(now, f.side(side, SS_BEFORE), h * each)


def _described(mut r: OtRun, mut f: _Frame) raises:
    f.at = r.table(f.words)


def _all_halted(mut r: OtRun, f: _Frame) raises -> Bool:
    """Whether every problem has halted. Waits."""
    var halts = r.read_ints(f.words[SQ_HALT], f.words[SQ_H])
    for k in range(len(halts)):  # small-loop(the problems)
        if halts[k] == OT_NEVER:
            return False
    return True


def parts[BITS: Int](mut r: OtRun, s: Int, it: Int, other: Int, m: Int, n: Int, problems: Int) raises:
    """The runs of the kernel's lines times the other side's numbers at `other` (BITS: SB_LOG, SB_SIDE for the columns')."""
    comptime COLUMNS = (BITS & SB_SIDE) != 0
    var count = problems * (n * runs_of(m, OT_RUN) if COLUMNS else m * runs_of(n, OT_RUN))
    r.step[OK_PARTS, BITS](count, (40 if (BITS & SB_LOG) != 0 else 2) * problems * m * n, s, it, other)


def _half[BITS: Int](mut r: OtRun, f: _Frame, it: Int, made: Bool) raises:
    """One side's scalings from the other's; `made`: their runs stand already."""
    comptime SIDE = 1 if (BITS & SB_SIDE) != 0 else 0
    var m = f.words[SQ_M]
    var n = f.words[SQ_N]
    var h = f.words[SQ_H]
    if not made:
        parts[BITS & (SB_LOG | SB_SIDE)](r, f.at, it, f.side(1 - SIDE, SS_NOW), m, n, h)
    var lines = h * (n if SIDE == 1 else m)
    r.step[OK_UPDATE, BITS](lines, 32 * lines, f.at, it)


def _look[BITS: Int](mut r: OtRun, f: _Frame, it: Int) raises:
    """What iteration `it` left to do, by the plan's columns (balanced; the runs it makes are the next iteration's) or by the change of
    the scalings."""
    var m = f.words[SQ_M]
    var n = f.words[SQ_N]
    var h = f.words[SQ_H]
    comptime if (BITS & (SB_UNBALANCED | SB_PARTIAL)) != 0:
        var runs = 2 * h * runs_of(max(m, n), OT_FOLD)
        r.step[OK_CHANGE_PART, BITS & SB_LOG](runs, 4 * h * (m + n), f.at, it)
        r.step[OK_CHANGE, BITS & SB_LOG](h, 2 * runs, f.at, it)
    else:
        parts[(BITS & SB_LOG) | SB_SIDE](r, f.at, it, f.side(0, SS_NOW), m, n, h)
        var runs = h * runs_of(n, OT_RUN)
        r.step[OK_OFF_PART, BITS & SB_LOG](runs, 32 * h * n, f.at, it)
        r.step[OK_OFF](h, runs, f.at, it)


def _factor(mut r: OtRun, f: _Frame, it: Int) raises:
    """A partial problem's factor from its scalings; the runs of its rows are made, for the next iteration."""
    var m = f.words[SQ_M]
    parts[SB_LOG](r, f.at, it, f.side(1, SS_NOW), m, f.words[SQ_N], 1)
    var runs = runs_of(m, OT_RUN)
    r.step[OK_LINES, SB_LOG](runs, 64 * m, f.at, it, f.words[SQ_OFFS])
    r.step[OK_FACTOR, SB_LOG](1, runs, f.at, it, f.words[SQ_OFFS])


def _shift(mut r: OtRun, f: _Frame, it: Int) raises:
    """The two sides of every unbalanced problem moved against each other (OK_SHIFT_*)."""
    var m = f.words[SQ_M]
    var n = f.words[SQ_N]
    var h = f.words[SQ_H]
    var runs = 2 * h * runs_of(max(m, n), OT_FOLD)
    r.step[OK_SHIFT_PART](runs, 100 * h * (m + n), f.at, it)
    r.step[OK_SHIFT](h, 2 * runs + 100 * h, f.at, it)
    r.step[OK_SHIFT_BY](h * (m + n), 4 * h * (m + n), f.at, it)


def absorb(mut r: OtRun, f: _Frame, it: Int) raises:
    """The scalings of a stabilized run that grew above tau in iteration `it` taken into the kernel."""
    var m = f.words[SQ_M]
    var n = f.words[SQ_N]
    var h = f.words[SQ_H]
    r.step[OK_ABSORB_KERNEL](h * m * n, h * m * n, f.at, it)
    r.step[OK_ABSORB](h * m, h * m, f.at, it)
    r.step[OK_ABSORB, SB_SIDE](h * n, h * n, f.at, it)


def _iterate[WAY: Int](mut r: OtRun, f: _Frame, most: Int, first: Int = 1) raises -> Int:
    """Iterations `first` .. `first` + `most` - 1, or until every problem has halted; the number after the last. `WAY`: the steps'
    bits, and SB_SHIFT."""
    comptime SHIFTED = (WAY & SB_SHIFT) != 0
    comptime BITS = WAY - (SB_SHIFT if SHIFTED else 0)
    comptime STABLE = (BITS & SB_STABLE) != 0
    comptime BALANCED = (BITS & (SB_UNBALANCED | SB_PARTIAL)) == 0
    var made = False  # the columns' runs of the scalings as they are
    var it = first
    while it < first + most:  # driver-loop: over the iterations
        comptime if (BITS & SB_PARTIAL) != 0:
            # the factor that brings the mass to m, from the rows' sums, whose runs the rows' scalings then read
            _half[BITS](r, f, it, True)
            _half[BITS | SB_SIDE](r, f, it, False)
            _factor(r, f, it)
        else:
            _half[BITS | SB_SIDE](r, f, it, made)
            _half[BITS](r, f, it, False)
        made = False
        comptime if SHIFTED:
            _shift(r, f, it)
        comptime if STABLE:
            absorb(r, f, it)
        if (it - first) % _LOOK == 0:
            _look[BITS](r, f, it)
            made = BALANCED
            if _all_halted(r, f):
                return it + 1
        it += 1
    return it


def _greedy(mut r: OtRun, f: _Frame, most: Int) raises:
    """greenkhorn: `most` steps, or until every problem has halted."""
    var m = f.words[SQ_M]
    var n = f.words[SQ_N]
    var h = f.words[SQ_H]
    parts[0](r, f.at, 0, f.side(1, SS_NOW), m, n, h)
    r.step[OK_GREEDY_START](h * m, 4 * h * m, f.at, 0)
    parts[SB_SIDE](r, f.at, 0, f.side(0, SS_NOW), m, n, h)
    r.step[OK_GREEDY_START, SB_SIDE](h * n, 4 * h * n, f.at, 0)
    var runs = h * runs_of(m + n, OT_FOLD)
    for it in range(1, most + 1):  # driver-loop: over the steps
        r.step[OK_GREEDY_PICK](runs, 2 * h * (m + n), f.at, it)
        r.step[OK_GREEDY_TURN](h, 2 * runs, f.at, it)
        r.step[OK_GREEDY_SPREAD](h * max(m, n), 8 * h * max(m, n), f.at, it)
        if it % _GREEDY_QUEUE == 0 and _all_halted(r, f):
            return


def _finish(mut r: OtRun, f: _Frame, ask: ScalingAsk, logs: Bool, stable: Bool) raises -> Scaled:
    """The scalings a halted problem goes back to, and what the caller reads."""
    var h = ask.problems
    r.step[OK_REVERT](h * (ask.m + ask.n), h * (ask.m + ask.n), f.at)
    var made = Scaled(f.at, logs, ask.m, ask.n, h)
    made.err = r.read(f.words[SQ_ERR], h)
    made.niter = r.read_ints(f.words[SQ_NITER], h)
    made.kind = r.read_ints(f.words[SQ_KIND], h)
    var at: List[Int] = [0, 0]
    for side in range(2):  # small-loop(the two sides)
        var count = h * (ask.m if side == 0 else ask.n)
        at[side] = f.side(side, SS_NOW) if logs else r.mapped[OM_LOG](f.side(side, SS_NOW), count)
        if stable:
            var held = r.joined[OW_DIV + OW_ONE](f.side(side, SS_HELD), f.words[SQ_REG], count)
            at[side] = r.joined[OW_ADD](at[side], held, count)
    made.log_u = at[0]
    made.log_v = at[1]
    return made^


def _kernel[BITS: Int](mut r: OtRun, f: _Frame) raises:
    var cells = f.words[SQ_M] * f.words[SQ_N] * (f.words[SQ_H] if f.words[SQ_KEACH] > 0 else 1)
    r.step[OK_KERNEL, BITS](cells, 32 * cells, f.at)


def _stable_frame(mut r: OtRun, mut f: _Frame, ask: ScalingAsk) raises:
    """The potentials that stand in the kernel: 0."""
    for side in range(2):  # small-loop(the two sides)
        var held = r.filled(ask.problems * (ask.m if side == 0 else ask.n), 0.0)
        f.put(side, SS_HELD, held)


def _epsilon(mut r: OtRun, mut f: _Frame, ask: ScalingAsk) raises:
    """The regularizations (epsilon0 - reg) e^-k + reg, k = 0, 1, ..: `inner` iterations of each, whose potentials stand in the kernel
    of the next; then reg itself, to the tolerance. The powers of e^-1 are products, the same on every host."""
    var h = ask.problems
    var cells = h * ask.m * ask.n
    var table = List[Float64]()
    var one = 0.36787944117144233  # e^-1
    var by = 1.0
    while len(table) + 1 < ask.most:  # small-loop(the regularizations: about 40)
        var next = host_plus(ask.reg, ask.epsilon0 - ask.reg, by)
        if abs(next - ask.reg) <= 1e-12 * ask.reg:
            break
        table.append(next)
        by = by * one
    var it = 1
    for k in range(len(table) + 1):  # driver-loop: over the regularizations
        var last = k == len(table)
        r.fill(f.words[SQ_REG], 1, ask.reg if last else table[k])
        # the scalings of the regularization before stand in the potentials (OK_ABSORB, of an iteration all problems made)
        var stamp = it
        r.step[OK_FILL_INTS](h, h, f.words[SQ_ABSORB], stamp)
        r.step[OK_FILL_INTS](h, h, f.words[SQ_HALT], OT_NEVER)
        r.step[OK_FILL_INTS](h, h, f.words[SQ_KIND], 0)
        if k == 0:
            _begin(r, f, ask, False)
        r.step[OK_ABSORB_KERNEL](cells, 32 * cells, f.at, stamp)
        r.step[OK_ABSORB](h * ask.m, 32 * h * ask.m, f.at, stamp)
        r.step[OK_ABSORB, SB_SIDE](h * ask.n, 32 * h * ask.n, f.at, stamp)
        var most = ask.inner
        if last:
            most = max(ask.inner, (ask.most - len(table)) * ask.inner)
        it = _iterate[SB_STABLE](r, f, most, stamp + 1) + 1
        if not last:
            # (the next regularization's kernel is made from alpha + reg log u with this one's reg: taken in now)
            r.step[OK_FILL_INTS](h, h, f.words[SQ_ABSORB], it)
            r.step[OK_ABSORB](h * ask.m, 32 * h * ask.m, f.at, it)
            r.step[OK_ABSORB, SB_SIDE](h * ask.n, 32 * h * ask.n, f.at, it)
            it += 1


def scaled(mut r: OtRun, ask: ScalingAsk) raises -> Scaled:
    """The run of `ask.method` (module note)."""
    var logs = ask.method == SM_LOG
    var stable = ask.method == SM_STABILIZED or ask.method == SM_EPSILON
    var h = ask.problems
    var f = _frame(r, ask, logs, h > 1 and (stable or ask.reference == 1))
    if stable:
        _stable_frame(r, f, ask)
    _described(r, f)
    if ask.method == SM_EPSILON:
        _epsilon(r, f, ask)
        return _finish(r, f, ask, False, True)
    _begin(r, f, ask, logs)
    if logs:
        _kernel[SB_LOG](r, f)
        if ask.mass >= 0.0:
            _factor(r, f, 0)
            _ = _iterate[SB_LOG | SB_PARTIAL](r, f, ask.most)
        else:
            _ = _iterate[SB_LOG](r, f, ask.most)
    else:
        _kernel[0](r, f)
        if ask.method == SM_GREEDY:
            _greedy(r, f, ask.most)
        elif stable and ask.relaxed:
            _ = _iterate[SB_STABLE | SB_UNBALANCED](r, f, ask.most)
        elif stable:
            _ = _iterate[SB_STABLE](r, f, ask.most)
        elif ask.method == SM_SHIFTED:  # (the unbalanced functions' alone)
            _ = _iterate[SB_UNBALANCED | SB_SHIFT](r, f, ask.most)
        elif ask.relaxed:
            _ = _iterate[SB_UNBALANCED](r, f, ask.most)
        else:
            _ = _iterate[0](r, f, ask.most)
    return _finish(r, f, ask, logs, stable)


def softened_plan(mut r: OtRun, cost: Int, m: Int, n: Int, reg: Float64, log_v: Int) raises -> Int:
    """The m x n shares exp(log_v_j - M_ij / reg), each row brought to a sum of 1: the entropic map's weights, half an iteration from
    the columns' scalings. Its word."""
    var ones_m = r.filled(m, 1.0)
    var ones_n = r.filled(n, 1.0)
    var ask = ScalingAsk(m, n, ones_m, ones_n, cost, reg, SM_LOG, 1, 0.0)
    ask.start_g = log_v
    var f = _frame(r, ask, True, False)
    _described(r, f)
    _begin(r, f, ask, True)
    _kernel[SB_LOG](r, f)
    _half[SB_LOG](r, f, 1, False)
    return plan_of(r, Scaled(f.at, True, m, n, 1))


def plan_of(mut r: OtRun, made: Scaled) raises -> Int:
    """The first problem's plan: its word. (Of a partial one, without the mass' factor: `partial_plan`.)"""
    var cells = made.m * made.n
    var to = r.m.take_words(cells)
    if made.logs:
        r.step[OK_PLAN, SB_LOG](cells, 32 * cells, made.s, 0, to)
    else:
        r.step[OK_PLAN](cells, 4 * cells, made.s, 0, to)
    return to


def costs_of(mut r: OtRun, made: Scaled) raises -> Int:
    """<P, M> of every problem: the word they stand at."""
    var cells = made.m * made.n
    var runs = runs_of(cells, OT_FOLD)
    var to = r.m.take_words(made.problems * runs)
    if made.logs:
        r.step[OK_COST_PART, SB_LOG](made.problems * runs, 32 * made.problems * cells, made.s, 0, to)
    else:
        r.step[OK_COST_PART](made.problems * runs, 8 * made.problems * cells, made.s, 0, to)
    return r.folded(to, runs, made.problems)


def partial_plan(mut r: OtRun, made: Scaled, factor: Int) raises -> Int:
    """A partial problem's plan: its scalings' times exp(the logarithm at word `factor`)."""
    var plan = plan_of(r, made)
    var by = r.mapped[OM_EXP](factor, 1)
    return r.joined[OW_MUL + OW_ONE](plan, by, made.m * made.n)


def factor_of(mut r: OtRun, made: Scaled) raises -> Int:
    """The word of a partial run's factor."""
    return r.read_ints(made.s + SQ_FACTOR, 1)[0]
