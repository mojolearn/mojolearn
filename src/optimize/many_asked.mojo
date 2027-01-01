# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SEARCH OVER MANY POINTS OF A FUNCTION THAT CALLS THE LIBRARY, the host side (lane w1264, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): what differential_evolution, brute, direct, shgo, approx_fprime and check_grad share of
the replays between a launch that asks and the one that takes (optimize/many_asked_cells.mojo).

  many_plan      a function's plan as the search's admission reads it: the lowered one, or, of a program that calls the library, the
                 asking plan (optimize/points_asked_plan.mojo) with args' numbers behind it. Decided here, once a program and call
  ManyAsked      one such program of a call: its session, and its blocks among the run's words. `on` False: the kernels run it
  many_lay       where a call's blocks stand, and the ints that say so
  many_round     the asking launch, the replay and the taking launch, a range of units at a time
  many_descent   the polishing or local searches of a constrained search: SLSQP by the plans, or in rounds where a program calls the
                 library

THE REPLAY is optimize/points_asked_run.mojo's: one of all the points of a launch where the program is elementwise in its points, else
one a point, decided at its first launch. Points and answers stay where the run's words lie.

CARE: once per public call but for the rounds. State: none of the module; a call's sessions are its own and end with it. UNSAFE MEMORY
OPERATIONS: the address of a CPU library's run words handed to the replay, as every column's is."""
from max.gpu.host import DeviceBuffer
from optimize.asked_run import AskedObjective, asked_objective_of
from optimize.device import _opt_ctx
from optimize.fn_shared import opt_one_value
from optimize.lent_parts import LentParts
from optimize.points_asked_cells import pa_unit_words
from optimize.points_asked_plan import points_is_asked, points_place, points_plan_of
from optimize.points_asked_run import PointsDevice, PointsHost, points_span
from optimize.rules_fn_run import RuledAnswer, RuledProblem, ruled_asked, ruled_solve
from optimize.search_request import S_FUN, SearchCall
from optimize.search_run import SearchRun
from optimize.value_objects import limit_programs
from optimize.words import opt_range


def many_plan(call: SearchCall, slot: Int, name: String, n: Int, mut bound: LentParts, one: Bool = True) raises -> List[Float32]:
    """The plan of the program in int `slot`, of n variables and then args' numbers (module note); `one`: it must answer one value.
    `bound`: args given as a tensor that lies on the device, zeros in the plan, their places from its first word (the run copies them
    there: `LentParts.onto`)."""
    var handle = call.q[unsafe_offset=slot]
    if handle != 0:
        var asked = asked_objective_of(handle)  # (one length word read of a program that has a plan)
        if asked.on:
            var args = call.args_behind(bound)
            if bound.any():
                args = bound.whole(args)
            var plan = many_asked_plan(asked, args, n, call.where, name)
            for k in range(len(bound.at)):  # small-loop(args on the device: one array)
                bound.at[k] += len(plan) - len(args)
            if one:
                opt_one_value(plan, call.where, name)
            return plan^
    var plan = call.program_laid(slot, name, bound)
    call.variables(plan, name, n)
    if one:
        opt_one_value(plan, call.where, name)
    return plan^


def many_asked_plan(asked: AskedObjective, args: List[Float32], n: Int, where: String, name: String) raises -> List[Float32]:
    """The asking plan of a program of n variables, args' numbers behind it. The variables are its first inputs, whole."""
    var total = 0
    var whole = False
    for k in range(len(asked.inputs)):  # small-loop(the program's inputs)
        total += asked.inputs[k]
        whole = whole or total == n
    if total != n + len(args):
        raise Error("ValueError: " + where + ": the call has " + String(n) + " variables and args " + String(len(args))
                    + " numbers; the program of " + name + " takes " + String(total) + " (the words of its inputs)")
    if not whole:
        raise Error("TypeError: " + where + ": args holds " + String(len(args)) + " numbers; they fill the last inputs of the program of "
                    + name + ", whole, and leave the first ones to the variables")
    if asked.outputs < 1:
        raise Error("ValueError: " + where + ": the program of " + name + " must answer one array of numbers")
    var plan = points_plan_of(asked.path, asked.inputs, asked.outputs, 1, asked.outputs, 1)
    plan.extend(args.copy())
    return plan^


struct ManyAsked[DEVICE: Bool](Movable):
    """One program of a search that calls the library (module note)."""

    var on: Bool
    var stride: Int  # a unit's words (0: not asked)
    var at: Int      # where the units' words begin in the run's `s`, and how many there are
    var words: Int
    var home: List[PointsHost]
    var there: List[PointsDevice]
    var view: List[DeviceBuffer[DType.float32]]  # those words on a GPU library, from the first replay on

    def __init__(out self):
        """No program, or one the kernels run."""
        self.on = False
        self.stride = 0
        self.at = -1
        self.words = 0
        self.home = List[PointsHost]()
        self.there = List[PointsDevice]()
        self.view = List[DeviceBuffer[DType.float32]]()

    def __init__(out self, plan: List[Float32], where: String) raises:
        """The program of `many_plan`'s plan (an empty list: none)."""
        self.on = points_is_asked(plan)
        self.stride = 0
        self.at = -1
        self.words = 0
        self.home = List[PointsHost]()
        self.there = List[PointsDevice]()
        self.view = List[DeviceBuffer[DType.float32]]()
        if self.on:
            var place = points_place(plan)
            self.stride = pa_unit_words(place.inputs, place.outputs, 1)
            comptime if Self.DEVICE:
                self.there.append(PointsDevice(place^, where, _opt_ctx()))
            else:
                self.home.append(PointsHost(place^, where))

    def lay(mut self, at: Int, units: Int):
        """Its units' words are the run's from `at` on."""
        if self.on:
            self.at = at
            self.words = units * self.stride

    def answer(mut self, run: SearchRun[Self.DEVICE], units: Int, graded: Bool = False) raises:
        """What the first `units` units asked, answered in their words; `graded`: with its gradient. Nothing of a program that is not
        asked."""
        if not self.on or units < 1:
            return
        comptime if Self.DEVICE:
            if len(self.view) == 0:
                self.view.append(run.s.held[0].create_sub_buffer[DType.float32](self.at, self.words))
            self.there[0].answer[DType.float32](self.view[0], units, self.stride, graded)
        else:
            self.home[0].answer[DType.float32](Int(run.s.at().unsafe_offset(self.at)), units, self.stride, graded)


def many_lay[DEVICE: Bool](mut fun: ManyAsked[DEVICE], mut rules: ManyAsked[DEVICE], units: Int, hold: Int, mut state: Int, mut q: List[Int32],
                           where: String) raises -> Int:
    """The blocks of a launch range of `units` units at most behind the `state` words of the run, then `hold` more words; the call's MA_*
    ints at the end of q. The units of a range."""
    var span = points_span(units, 1, opt_range(fun.stride + rules.stride, units))
    fun.lay(state, span)
    state += span * fun.stride
    rules.lay(state, span)
    state += span * rules.stride
    var held = state
    state += hold
    if state > 2147483647:
        raise Error("ValueError: " + where + ": the search is too large for a function that calls the library: its points and values hold "
                    + "more than 2147483647 numbers")
    q.append(Int32(fun.at))
    q.append(Int32(rules.at))
    q.append(Int32(span))
    q.append(Int32(held))
    return span


def many_round[ASK: Int, TAKE: Int, DEVICE: Bool](run: SearchRun[DEVICE], mut asked: ManyAsked[DEVICE], units: Int, span: Int, work: Int = 0,
                                                  graded: Bool = False) raises:
    """Units 0 .. units - 1 of a body that evaluates `asked` once a unit: ASK, the replay, TAKE."""
    var first = 0
    while first < units:  # driver-loop: over the launch ranges (one unless the units are very many)
        var count = min(span, units - first)
        run.run[ASK](count, work, first)
        asked.answer(run, count, graded)
        run.run[TAKE](count, work, first)
        first += count


def many_descent[DEVICE: Bool](call: SearchCall, mut p: RuledProblem, x0: List[Float32], count: Int, plan: List[Float32],
                               bound: LentParts, rules: List[Float32], rule_asked: AskedObjective, limits: List[Float32],
                               scheme: Int) raises -> RuledAnswer:
    """The descents by SLSQP from `count` starts of a constrained search: the function `plan` and its `bound` (`many_plan`'s), the
    constraint `rules`, or `rule_asked` where it calls the library, between `limits` (lb, ub), its Jacobian by `scheme`
    (difference_body.mojo DIFF_*)."""
    if not points_is_asked(plan) and not rule_asked.on:
        p.slots_of(plan, List[Float32](), rules)
        p.limits = limits.copy()
        p.iq_scheme = scheme
        return ruled_solve[DEVICE](p, x0, count, plan, bound, List[Float32](), rules)
    var objective = AskedObjective()
    if points_is_asked(plan):
        objective = asked_objective_of(call.q[unsafe_offset=S_FUN])
        var there = LentParts()
        var args = call.args_behind(there)
        _ = objective.begin(p.n, args^, there, True, call.where)
    var programs = limit_programs(rules, rule_asked, limits, scheme)
    return ruled_asked[DEVICE](p, x0, count, plan, bound, objective^, programs, call.where)
