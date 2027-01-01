# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM UNDER UNCERTAINTY AS A PROBLEM OF SEQUENTIAL QUADRATIC PROGRAMMING (optimize.minimize_robust). For f(x, u) of one value, S scenarios u_s and a
constraint g(x, u) >= 0, over the variables z = [x | t | e | c | w]:

  'expectation'  minimize (1/S) sum_s f(x, u_s)
  'worst'        minimize t with t - f(x, u_s) >= 0 for every s (the epigraph of a maximum)
  'cvar'         minimize t + sum_s e_s / ((1 - level) S) with e_s + t - f(x, u_s) >= 0, e >= 0: the mean of the worst 1 - level of the scenarios
                 (Rockafellar and Uryasev, Optimization of conditional value-at-risk, 2000, theorem 1)
  g everywhere   g(x, u_s) >= 0 for every s (chance = 0)
  g with chance  w_s + c + g(x, u_s) >= 0, w >= 0 and -c - sum_s w_s / (chance S) >= 0: the conditional value at risk of -g at 1 - chance is at most 0,
                 which holds only where g < 0 in no more than the share `chance` of the scenarios (Nemirovski and Shapiro, Convex approximations of
                 chance constrained programs, 2006, section 2)

All are smooth in z where f and g are smooth in x, so the maximum is no corner to the solver. Two programs of the same language are written from f's and g's
records: the objective of z and the values that must not be negative. What of f does not read u is written once, the rest once a scenario, with u_s and args
as constants.

CARE: host code over a small program's words and the scenarios, once a solve. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from optimize.record_slopes import ProgramRecord
from optimize.sensitivity_program import _Joined, _placed, _shape_ints, _size
from usermodel.lower import UmRecord, um_record_asked

comptime ROBUST_WORST = 0
comptime ROBUST_EXPECTATION = 1
comptime ROBUST_CVAR = 2
#: the most scenarios of one problem's rows, of f and of g each: each is a copy of the program's nodes that read u, a row of the quadratic programs and,
#: with a tail, a variable. Of more scenarios the rows are written for a set (optimize/robust_sets.mojo)
comptime ROBUST_MOST = 256
#: the most scenarios of a mean, which has no row and no variable a scenario, and a copy of the program for each
comptime ROBUST_MEAN_MOST = 4096
#: the most scenarios of any call: a scenario's number is a whole number that float32 holds
comptime ROBUST_ALL_MOST = 16777215
comptime _RESHAPE_N = 33


struct RobustLayout(Copyable, Movable):
    """Where each part of z stands (-1: the problem has none)."""
    var n: Int
    var scenarios: Int  # all of them: what a share of the scenarios is a share of
    var of_f: Int       # the ones f is written for: all, or the set of its rows
    var of_g: Int       # and g
    var t: Int
    var excess: Int
    var centre: Int
    var over: Int
    var count: Int

    def __init__(out self, n: Int, scenarios: Int, of_f: Int, of_g: Int, measure: Int, has_rule: Bool, chance: Float64):
        self.n = n
        self.scenarios = scenarios
        self.of_f = of_f
        self.of_g = of_g
        self.t = -1
        self.excess = -1
        self.centre = -1
        self.over = -1
        self.count = n
        if measure != ROBUST_EXPECTATION:
            self.t = self.count
            self.count += 1
        if measure == ROBUST_CVAR:
            self.excess = self.count
            self.count += of_f
        if has_rule and chance > 0.0:
            self.centre = self.count
            self.over = self.count + 1
            self.count += 1 + of_g

    def rows(self, has_rule: Bool) -> Int:
        """The values that must not be negative."""
        var rows = self.of_f if self.t >= 0 else 0
        if has_rule:
            rows += self.of_g + (1 if self.centre >= 0 else 0)
        return rows


def robust_checked(record: UmRecord, name: String, n: Int, numbers: Int, args: Int, where: String) raises:
    """Refuses a program that is not one value of x, one scenario and args."""
    if um_record_asked(record.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of " + name + " calls functions of the library, which this solver does not replay")
    var r = ProgramRecord(record.ints)
    var rest = 0
    for k in range(2, len(r.inputs)):  # small-loop(the program's inputs)
        rest += _size(r.inputs[k])
    if len(r.inputs) < 2 or _size(r.inputs[0]) != n or _size(r.inputs[1]) != numbers or rest != args or _size(r.answer_dims) != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " takes x (the " + String(n) + " values of x0), one scenario (the "
                    + String(numbers) + " numbers of a row of scenarios) and the " + String(args) + " numbers of args, and answers one value")


def _begun(record: UmRecord, count: Int) raises -> _Joined:
    """A record of the one input z that holds the parameters of `record`."""
    var made = _Joined(record)
    made.r.version = 1  # (no kind words: every input is a float one)
    made.r.kinds = List[Int]()
    made.r.param_kinds = List[Int]()
    made.r.inputs = List[List[Int]]()
    made.r.inputs.append([count])
    return made^


def _over(mut made: _Joined, record: UmRecord, first: Int, line: Int, at: RobustLayout, scenarios: List[Float32], args: List[Float32]) raises -> List[Int]:
    """The program's value at each row of `scenarios`, (1, 1) each; its parameters stand from `first` on."""
    var source = ProgramRecord(record.ints)
    var ones = List[Int]()
    for j in range(at.n):  # small-loop(the variables)
        ones.append(j * at.n + j)
    var given = List[Int]()
    given.append(made.node(_RESHAPE_N, [made.times(line, made.constant(at.count, at.n, ones))], _shape_ints(source.inputs[0])))
    given.append(0)
    var taken = 0
    for k in range(2, len(source.inputs)):  # small-loop(the program's inputs)
        var values = List[Float32]()
        for _ in range(_size(source.inputs[k])):  # small-loop(one input's numbers)
            values.append(args[taken])
            taken += 1
        given.append(made.numbers(source.inputs[k], values))
    var count = len(source.nodes)
    var turning = List[Bool](length=count, fill=False)
    var still = List[Bool](length=count, fill=True)
    for k in range(count):  # driver-loop: over a small program's nodes
        for j in range(len(source.nodes[k].refs)):  # small-loop(a node's operands)
            var rf = source.nodes[k].refs[j]
            if rf == 1 or (rf >= len(given) and turning[rf - len(given)]):
                turning[k] = True
        still[k] = not turning[k]
    var place = List[Int](length=count, fill=0)
    made.write(source, record.floats, first, given, still, place)
    var numbers = _size(source.inputs[1])
    var found = List[Int]()
    for s in range(len(scenarios) // numbers):  # driver-loop: over the scenarios (program building, once a solve)
        var values = List[Float32]()
        for j in range(numbers):  # small-loop(one scenario's numbers)
            values.append(scenarios[s * numbers + j])
        given[1] = made.numbers(source.inputs[1], values)
        made.write(source, record.floats, first, given, turning, place)
        found.append(made.shaped(_placed(source.answer, first, given, place), 1, 1))
    return found^


def _ended(mut made: _Joined, answer: Int, count: Int, what: String) raises -> UmRecord:
    made.r.answer = made.node(_RESHAPE_N, [answer], [0, count])
    made.r.answer_dims = [count]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), what.copy())


def robust_objective(f: UmRecord, at: RobustLayout, scenarios: List[Float32], args: List[Float32], level: Float64) raises -> UmRecord:
    """The objective of z (module note)."""
    var made = _begun(f, at.count)
    var line = made.shaped(0, 1, at.count)
    if at.t >= 0:
        var weights = List[Float32](length=at.count, fill=Float32(0))
        weights[at.t] = Float32(1)
        if at.excess >= 0:
            for s in range(at.of_f):  # small-loop(f's scenarios)
                weights[at.excess + s] = Float32(1.0 / ((1.0 - level) * Float64(at.scenarios)))
        var priced = made.times(line, made.numbers([at.count, 1], weights))
        return _ended(made, priced, 1, f.what.copy())
    var found = _over(made, f, 0, line, at, scenarios, args)
    var total = -1
    for s in range(at.scenarios):  # small-loop(the scenarios)
        total = made.plus(total, found[s])
    var share: List[Float32] = [Float32(1.0 / Float64(at.scenarios))]
    var mean = made.times(total, made.numbers([1, 1], share))
    return _ended(made, mean, 1, f.what.copy())


def robust_rules(f: UmRecord, g: UmRecord, has_rule: Bool, at: RobustLayout, scenarios_f: List[Float32], scenarios_g: List[Float32],
                 args: List[Float32], chance: Float64) raises -> UmRecord:
    """The values that must not be negative (module note), f's rows before g's, each at its own scenarios. Asked only where there are some."""
    var made = _begun(f, at.count)
    var line = made.shaped(0, 1, at.count)
    var rows = at.rows(has_rule)
    var linear = List[Float32](length=at.count * rows, fill=Float32(0))
    var row = 0
    if at.t >= 0:
        for s in range(at.of_f):  # small-loop(f's scenarios)
            linear[at.t * rows + s] = Float32(1)
            if at.excess >= 0:
                linear[(at.excess + s) * rows + s] = Float32(1)
        row = at.of_f
    if at.centre >= 0:
        for s in range(at.of_g):  # small-loop(g's)
            linear[at.centre * rows + row + s] = Float32(1)
            linear[(at.over + s) * rows + row + s] = Float32(1)
            linear[(at.over + s) * rows + rows - 1] = Float32(-1.0 / (chance * Float64(at.scenarios)))
        linear[at.centre * rows + rows - 1] = Float32(-1)
    var total = made.times(line, made.numbers([at.count, rows], linear))
    if at.t >= 0:
        var found = _over(made, f, 0, line, at, scenarios_f, args)
        for s in range(at.of_f):  # small-loop(as above)
            total = _placed_value(made, total, found[s], s, rows, Float32(-1))
    if has_rule:
        var first = made.parameters(ProgramRecord(g.ints), g.params)
        var held = _over(made, g, first, line, at, scenarios_g, args)
        for s in range(at.of_g):  # small-loop(as above)
            total = _placed_value(made, total, held[s], row + s, rows, Float32(1))
    return _ended(made, total, rows, f.what.copy())


def _placed_value(mut made: _Joined, total: Int, value: Int, row: Int, rows: Int, sign: Float32) -> Int:
    """`total` (1, rows) with sign times `value` (1, 1) added in column `row`."""
    var lay = List[Float32](length=rows, fill=Float32(0))
    lay[row] = sign
    var spread = made.times(value, made.numbers([1, rows], lay))
    return made.plus(total, spread)
