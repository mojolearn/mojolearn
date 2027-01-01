# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMPORTANCE OF THE PREDICTORS, FOUND (the outer problem of Abadie, Diamond and Hainmueller 2010; lane w1397): the V, a number a
predictor, whose weights w(V) of causalx/weights.mojo leave the least mean square between a unit's outcomes before the treatment and the
weighted mean of the donors'.

THE SEARCH is by steps in log2 V, of several units at once, the treated one or every placebo, each with a V of its own. IT STARTS at the
same V for every data set: the predictors, which the caller has divided by their spread, all alike, each of them alone, and all but each. A
round then tries every predictor twice as important and half as important by the step, 2 p programs a unit, goes to the best of them where it
is better, and halves the step where none is; it ends when every unit's step is below 1/256 (a V within a part in 370 along each predictor)
or after _ROUNDS rounds. No draw and no clock enters it. The mean square can have several low places: the search goes down from the best of
its starts.

ALL PROGRAMS OF A ROUND ARE ONE BATCH of the weights' solver. THE HOST holds the steps, a number a unit and predictor, and reads one mean
square a program. A round has a kit of its own, whose matrices go with it. CARE: what a round reads alike (the units' predictors, laid out a
program after another) is made once. State: none. Unsafe memory operations: none."""
from causalx.weights import cx_put_back, cx_simplex_ends
from checks.numerics import identical_exp
from core.entry_table import entry_ref_call
from cvxlayers.words import ST_SOLVED
from decomposition.planar_kit import KitPair, mx_keep, mx_lend
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_matrix, dm_words
from x_decomp.cells import OP_SQDIFF
from x_decomp.linalg_ops_kit_run import LinKit, OP_MUL, OP_SCALE
from x_decomp.descriptor_schema import XD_CAPABILITIES

comptime _ROUNDS = 80
comptime _FIRST_STEP = 2.0
comptime _LAST_STEP = 1.0 / 256.0
#: 2 to this stands for no importance
comptime _NONE = -30.0
#: a mean square is better when it is below the best one by this share of it: less is the solver's own rounding
comptime _BETTER = 1.0 - 1e-5
#: log(2) / 2: the root of 2^e is exp(e log(2) / 2)
comptime _HALF_LOG2 = Float32(0.34657359027997264)


def _root_of(e: Float64) -> Float32:
    return identical_exp(Float32(e) * _HALF_LOG2)


struct _Laid(Movable):
    """What every round reads: the programs' matrices (k p, m) and sides (k, p) before they are weighed, the targets (k, T0) and the donors'
    outcomes (T0, n)."""
    var stack: Planar
    var sides: Planar
    var targets: Planar
    var outcomes: Planar

    def __init__(out self, var stack: Planar, var sides: Planar, var targets: Planar, var outcomes: Planar):
        self.stack = stack^
        self.sides = sides^
        self.targets = targets^
        self.outcomes = outcomes^


def _squares[DEVICE: Bool](mut kit: LinKit, laid: _Laid, roots: List[Float32], alone: Bool, who: String) raises -> List[Float32]:
    """The mean square before the treatment of each program, its predictors times `roots` (k p); below 0 where a program was not solved."""
    var held = List[Planar]()
    var k = laid.sides.rows
    var p = laid.sides.cols
    var r = dm_matrix(kit, roots, k * p, 1)
    var c = kit.ew(OP_MUL, mx_lend(kit, laid.stack).re, r)
    var d = kit.ew(OP_MUL, mx_lend(kit, laid.sides).re, kit.reshape(r, k, p))
    var ends = List[Int32]()
    var w = cx_simplex_ends[DEVICE](kit, c, d, k, who, ends, held)
    if not alone:
        w = cx_put_back[DEVICE](kit, w, held)
    var y = mx_lend(kit, laid.outcomes).re
    var squares = kit.ew(OP_SQDIFF, mx_lend(kit, laid.targets).re, kit.mm(w, y, tb=True))
    var made = dm_words(kit, kit.ew(OP_SCALE, kit._sum(squares, False), scalar=1.0 / Float64(laid.targets.cols)))
    for i in range(k):  # small-loop(one word a program)
        if Int(ends[i]) != ST_SOLVED:
            made[i] = Float32(-1.0)
    _ = len(held)  # its words were read in place by the kit
    return made^


def cx_searched[DEVICE: Bool](mut kit: LinKit, stack: Int, sides: Int, targets: Int, outcomes: Int, alone: Bool, who: String) raises -> List[Float32]:
    """The root of each predictor's importance, the largest of a unit's 1, unit after unit: (units, p) words. stack (units p, m) the donors'
    predictors of each unit, sides (units, p) its own, targets (units, T0) its outcomes before the treatment, outcomes (T0, n) the
    donors'. alone: one unit whose donors are all n; else unit j of n is donor j, and its m = n - 1 donors are the others."""
    var units = kit.r(sides)
    var p = kit.c(sides)
    var per = 2 * p
    var k = per * units
    # a round's programs: try after try, and in each of them unit after unit
    var lines = List[Float32](capacity=k * p)
    var which = List[Float32](capacity=k)
    for _ in range(per):  # small-loop(a round's tries)
        for u in range(units):  # small-loop(the units)
            which.append(Float32(u))
            for r in range(p):  # small-loop(the predictors)
                lines.append(Float32(u * p + r))
    var unit = dm_matrix(kit, which, 1, k)
    var laid = _Laid(mx_keep(kit, KitPair(kit.take_rows(stack, dm_matrix(kit, lines, 1, k * p)), -1)),
                     mx_keep(kit, KitPair(kit.take_rows(sides, unit), -1)), mx_keep(kit, KitPair(kit.take_rows(targets, unit), -1)),
                     mx_keep(kit, KitPair(outcomes, -1)))
    var at = List[Float64](length=units * p, fill=0.0)
    var best = List[Float64](length=units, fill=-1.0)  # (below 0: none yet)
    var step = List[Float64](length=units, fill=_FIRST_STEP)
    var capabilities = entry_ref_call(kit.entry, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    for turn in range(_ROUNDS):  # driver-loop: over the rounds, one batch of programs each
        var tries = List[Float64](capacity=k * p)
        for c in range(per):  # small-loop(a round's tries)
            for u in range(units):  # small-loop(the units)
                for r in range(p):  # small-loop(the predictors)
                    var e = at[u * p + r]
                    if turn == 0:
                        # all alike; predictor c - 1 alone; all but predictor c - 1 - p
                        if (c >= 1 and c <= p and r != c - 1) or (c > p and r == c - 1 - p):
                            e = _NONE
                    elif r == c // 2:
                        e += step[u] if c % 2 == 0 else -step[u]
                    tries.append(max(e, _NONE))
        var roots = List[Float32](capacity=k * p)
        for i in range(k):  # small-loop(a round's programs)
            var most = tries[i * p]
            for r in range(1, p):  # small-loop(the predictors)
                most = max(most, tries[i * p + r])
            for r in range(p):  # small-loop(the predictors)
                tries[i * p + r] = max(tries[i * p + r] - most, _NONE)
                roots.append(_root_of(tries[i * p + r]))
        var own = LinKit(kit.entry, capabilities)
        var squares: List[Float32]
        try:
            squares = _squares[DEVICE](own, laid, roots, alone, who)
        finally:
            own.close()
        var going = False
        for u in range(units):  # small-loop(the units)
            var place = -1
            for c in range(per):  # small-loop(a round's tries)
                var f = Float64(squares[c * units + u])
                if f >= 0.0 and (best[u] < 0.0 or f < _BETTER * best[u]):
                    best[u] = f
                    place = c * units + u
            if place >= 0:
                for r in range(p):  # small-loop(the predictors)
                    at[u * p + r] = tries[place * p + r]
            elif turn > 0:
                step[u] *= 0.5
            going = going or (step[u] >= _LAST_STEP and best[u] != 0.0)
        if not going:
            break
    var made = List[Float32](capacity=units * p)
    for i in range(units * p):  # small-loop(a number a unit and predictor)
        made.append(_root_of(at[i]))
    return made^
