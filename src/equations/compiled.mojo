# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SYSTEM OF EQUATIONS COMPILED: solved for what can be said, and written as the saved program a solver takes. Host, once a call over a model's
equations; no state; nothing of it is left for a solver's step but the program.

THE SIMPLIFICATION (`Compiled`). The equations are taken block after block (equations/structure.mojo): what earlier blocks said is put in, and where an
equation is linear in an unknown of its block with a coefficient that is not 0 (equations/expr.mojo THE LINEAR RULE, THE PIVOTS below) the unknown is that
expression from then on and the equation is gone. So an alias x == y, a constant, an explicit formula and a linear loop (the elimination of Gauss) all
go the same way. What is left is an equation that the solver meets: an unknown stays in the state for it. A state whose derivative stands in an equation
is no unknown itself, so it is never dropped. `simplify` False keeps every state and variable in the state, and solves for derivatives alone.

THE PIVOTS (`_block_solved`). args may move after the system is compiled: a fit, a design. So an equation is divided by a coefficient only
  (1) where it is not 0 whatever args are: numbers, signs, and parameters whose BOUNDS keep them from 0; or
  (2) where it is not 0 at the parameters' declared values, and the equation holds no other unknown of the block, or no other equation of the block holds
      this unknown. If such a coefficient were 0, a row or a column of the block's linear part would be, and the system would determine nothing in any form.
In R i + w == x, w == 2 i nothing is divided by R, which may be 0: w goes first, and i is x / (R + 2). Where neither holds the equation stays as it is,
which is right for every R; a bound (lower=1e-3) lets it go. The equation's own unknown of the matching is tried first, then the others in their order.

THE FORMS. 0, an ordinary equation dy/dt = f(t, y, args): every unknown went. 1, M dy/dt = f(t, y, args) with M diagonal, 1 for a derivative and 0
for an algebraic equation that is left. 2, F(t, y, dy/dt, args) = 0: a derivative stands where it could not be solved for. y holds the states in
their order, then the algebraic unknowns that are left; args the parameters and the inputs that nothing gives, in theirs.

THE PROGRAM (`program_written`). The inputs are t (1,), y (n,), of form 2 dy/dt (n,), and args (P,) where there are any. Each number of them is a slice, its
own word (usermodel/lower.mojo), the expressions are numbers of shape (1, 1), and the answer joins them: a program without a constant matrix, whose words
grow as the equations do. A whole power is its products, so a negative base has one. Then every value that stands twice is computed once, by the
library's pass over such programs (autograd/rule_duplicates.mojo `rule_values_once`), and the record is the library's own (autograd/program.mojo
`program_words`), each number's float64 beside its float32 word.

QUANTITIES are in the SI's units: what a caller gave in another is converted here, and `y_scale`, `args_scale` are how many of the SI's one of the
declared unit is.

WHAT THE OBJECT HOLDS (`Model`) is the expressions of every program, over the numbers of y, of args and the observed ones by their places, and no program:
a program is written when it is asked for (`Model.written`), the system's own or one in which some numbers are held and the others free
(equations/named.mojo). Every number of the expressions is judged for float32 once, at the compile (`model_of`)."""
from std.memory import bitcast
from autograd.function_rules_build import rule_input, rule_node, rule_output, rule_prune
from autograd.program import OpsProgram, program_words
from autograd.program_literals import ProgramLiterals
from autograd.rankn import rn_shape
from autograd.rule_duplicates import rule_values_once
from core.int_sort import sort_ints
from equations.expr import EX_NUMBER, EX_RATE, EX_SYMBOL, EX_TIME, Pool, no_number, number_text
from equations.orders import Orders
from equations.structure import Structure
from equations.system import System, WordCut, nodes_put, nodes_read
from equations.units import Measure, measured, unit_read
from usermodel.lower import (
    UmRecord, _OPS_CONCAT, _OPS_DIV, _OPS_FULL, _OPS_MUL, _OPS_NARROW, _OPS_POW, _OPS_RECIPROCAL, _OPS_RESHAPE, _OPS_RESHAPE_N, _OPS_SCALE, _OPS_SUB,
)
from usermodel.packing import number_put, pack_text

comptime FORM_ODE = 0
comptime FORM_MASS = 1
comptime FORM_IMPLICIT = 2

comptime MODEL_MAGIC = 0x34444D45  # "EMD4"
comptime MD_MAGIC = 0
comptime MD_WORDS = 1
comptime MD_FORM = 2
comptime MD_STATES = 3
comptime MD_ARGS = 4
comptime MD_OBSERVED = 5
comptime MD_PLACES = 6  # the filled places of the Jacobian in y
comptime MD_PARTS = 7  # the programs there are: the sum of 2 ** PART_*
comptime MD_MOVING = 8  # how many of the states, the first ones, have a derivative
comptime MD_NODES = 9  # the nodes of the expressions
comptime MD_CONSERVED = 10  # the conserved quantities
comptime MD_LEN = 11

#: the programs of a compiled system (system_program's `part`)
comptime PART_EQUATIONS = 0
comptime PART_OBSERVED = 1
comptime PART_PROJECTION = 2
comptime PART_SELECTION = 3
comptime PART_CONSERVED = 4
comptime PARTS = 5

#: a whole power up to this is written as its products
comptime _MOST_POWER = 64


struct Compiled(Movable):
    """The system solved (module note): the places of y and args as symbols, and each number of the program's answer as an expression."""

    var form: Int
    var states: List[Int]      # the symbols of y
    var args: List[Int]        # the symbols of args
    var observed: List[Int]    # the symbols that are expressions now
    var rows: List[Int]        # the answer, an expression for each of `states`
    var watched: List[Int]     # an expression for each of `observed`
    var solved: List[Bool]     # of each of `states` whether its row is its derivative's expression
    var moving: Int            # how many of `states`, the first ones, have a derivative
    var given: List[Int]       # of each unknown (`unknown_code`) its expression in the numbers of y and args, -1 for one that stays

    def __init__(out self, mut s: System, t: Structure, scales: List[Float64], simplify: Bool, where: String) raises:
        """`scales`: how many of the SI's unit each symbol's is (`units_checked`)."""
        self.form = FORM_ODE
        self.states = List[Int]()
        self.args = t.numbers.copy()
        self.observed = List[Int]()
        self.rows = List[Int]()
        self.watched = List[Int]()
        self.solved = List[Bool]()
        self.moving = 0
        self.given = List[Int]()
        var count = len(t.rows)
        var names = s.names()
        var known = _Known(s, self.args, scales)
        # the equations in the order of their blocks
        var members = List[List[Int]]()
        for _ in range(count):  # small-loop(the equations)
            members.append(List[Int]())
        for e in range(count):  # small-loop(the equations)
            members[t.block[e]].append(e)
        var given = List[Int](length=2 * len(s.symbols), fill=-1)  # of each unknown its expression
        var left = List[Int](length=2 * len(s.symbols), fill=-1)   # of each unknown that stays the equation that is left for it
        var said = List[Int]()                                     # the unknowns with an expression, as they got it
        var free = List[Bool](length=2 * len(s.symbols), fill=False)  # of each unknown whether its block still has to say it
        for b in range(count):  # driver-loop: over the blocks
            _block_solved(s, t, members[b], known, simplify, names, where, free, given, left, said)
        for k in range(len(said)):  # driver-loop: over what was solved for, the last first (an expression holds later ones alone)
            var u = said[len(said) - 1 - k]
            given[u] = s.pool.replaced(given[u], given)
        for k in range(len(t.variables)):  # driver-loop: over the states with a derivative
            var x = t.variables[k]
            if t.column[2 * x + 1] >= 0:
                self.states.append(x)
                self.solved.append(given[2 * x + 1] >= 0)
                if given[2 * x + 1] < 0:
                    self.form = FORM_IMPLICIT
        self.moving = len(self.states)
        for k in range(len(t.variables)):  # driver-loop: over the other unknowns
            var x = t.variables[k]
            if t.column[2 * x] < 0:
                continue
            if given[2 * x] >= 0:
                self.observed.append(x)
                self.watched.append(given[2 * x])
            else:
                self.states.append(x)
                self.solved.append(False)
                self.form = max(self.form, FORM_MASS)
        if len(self.states) == 0:
            raise Error("ValueError: " + where + ": the system has no derivative: a solver of roots takes algebraic equations, mojolearn.optimize.root")
        for k in range(len(self.states)):  # driver-loop: over the numbers of y
            var x = self.states[k]
            if self.solved[k]:
                var row = given[2 * x + 1]
                if self.form == FORM_IMPLICIT:
                    var along = s.pool.rate(x)
                    row = s.pool.made(_OPS_SUB, along, row)
                self.rows.append(row)
            else:
                var which = 2 * x + 1 if t.column[2 * x + 1] >= 0 else 2 * x
                self.rows.append(s.pool.replaced(left[which], given))
        self.given = given^

    def mass(self) -> List[Float32]:
        """M of form 1, a row an equation; the other forms take none."""
        var n = len(self.states)
        if self.form != FORM_MASS:
            return List[Float32]()
        var made = List[Float32](length=n * n, fill=Float32(0))
        for k in range(n):  # small-loop(the diagonal)
            if self.solved[k]:
                made[k * n + k] = Float32(1)
        return made^

    def places(self, mut pool: Pool, symbols: Int, mut first: List[Int32], mut to: List[Int32]):
        """Which numbers of y each number of the answer may depend on, read from the expressions: of number i those from to[first[i]] on, rising."""
        var place = List[Int](length=symbols, fill=-1)
        for k in range(len(self.states)):  # small-loop(the numbers of y)
            place[self.states[k]] = k
        first.append(Int32(0))
        for i in range(len(self.rows)):  # driver-loop: over the answer
            var codes = pool.unknowns(self.rows[i])
            var own = List[Int]()
            for k in range(len(codes)):  # small-loop(an expression's symbols)
                if codes[k] % 2 == 0 and place[codes[k] // 2] >= 0:
                    own.append(place[codes[k] // 2])
            sort_ints(own)
            for k in range(len(own)):  # small-loop(as above)
                to.append(Int32(own[k]))
            first.append(Int32(len(to)))


# ---------------------------------------------------------------- a block solved


struct _Known(Movable):
    """What is known of the numbers of args, in the SI's units, by symbol (module note THE PIVOTS): at their declared values, and whatever they are
    within their bounds. A number: NaN for none; a sign as equations/expr.mojo `_sign_of` says one."""

    var numbers: List[Float64]
    var signs: List[Int]
    var sure_numbers: List[Float64]
    var sure_signs: List[Int]

    def __init__(out self, s: System, args: List[Int], scales: List[Float64]):
        var count = len(s.symbols)
        self.numbers = List[Float64](length=count, fill=no_number())
        self.signs = List[Int](length=count, fill=0)
        self.sure_numbers = List[Float64](length=count, fill=no_number())
        self.sure_signs = List[Int](length=count, fill=0)
        for k in range(len(args)):  # small-loop(the numbers of args)
            var which = args[k]
            ref one = s.symbols[which]
            self.numbers[which] = one.value * scales[which]
            self.signs[which] = 0 if one.value == 0.0 else (2 if one.value > 0.0 else -2)
            if one.lower == one.upper:
                self.sure_numbers[which] = self.numbers[which]
            if one.lower >= 0.0:
                self.sure_signs[which] = 2 if one.lower > 0.0 else 1
            elif one.upper <= 0.0:
                self.sure_signs[which] = -2 if one.upper < 0.0 else -1


def _among(codes: List[Int], u: Int) -> Bool:
    for k in range(len(codes)):  # small-loop(an equation's unknowns)
        if codes[k] == u:
            return True
    return False


def _cleared(mut pool: Pool, root: Int, free: List[Bool], mut holds: List[Int]) -> Int:
    """An equation's expression without the unknowns of its block that cancel in it; in `holds` those it has."""
    var r = root
    var codes = pool.unknowns(r)
    for k in range(len(codes)):  # small-loop(an equation's symbols)
        var slope = -1
        var rest = -1
        if free[codes[k]] and pool.linear(r, codes[k], slope, rest) and slope < 0:
            r = rest
    codes = pool.unknowns(r)
    for k in range(len(codes)):  # small-loop(as above)
        if free[codes[k]]:
            holds.append(codes[k])
    return r


def _says_nothing(mut s: System, e: Int, names: List[String], where: String) -> Error:
    return Error("ValueError: " + where + ": equation " + String(e) + ", '" + s.equation_text(e, names) + "', determines nothing once the others are "
                 + "put in: it repeats them, or contradicts them")


def _block_solved(mut s: System, t: Structure, block: List[Int], known: _Known, simplify: Bool, names: List[String], where: String,
                  mut free: List[Bool], mut given: List[Int], mut left: List[Int], mut said: List[Int]) raises:
    """One block's equations solved as far as THE PIVOTS go (module note): into `given` each unknown's expression, into `left` of each unknown that stays
    its equation, into `said` the solved ones behind the others."""
    var unused = block.copy()     # the equations no unknown has been taken from yet
    var rests = List[Int]()       # of each what is 0, earlier unknowns put in
    var holds = List[List[Int]]()  # of each the unknowns of the block in it
    for m in range(len(block)):  # driver-loop: over a block's equations
        free[t.unknowns[t.matching[block[m]]]] = True
    for m in range(len(block)):  # driver-loop: over a block's equations
        var apart = s.pool.made(_OPS_SUB, s.left[block[m]], s.right[block[m]])
        var whole = s.pool.replaced(apart, given)
        var own = List[Int]()
        rests.append(_cleared(s.pool, whole, free, own))
        if len(own) == 0:
            raise _says_nothing(s, block[m], names, where)
        holds.append(own^)
    while len(unused) > 0:  # driver-loop: over a block's equations, one solved a turn
        var at = -1
        var solved = -1
        var slope = -1
        var rest = -1
        for m in range(len(unused)):  # driver-loop: over those left
            var matched = t.unknowns[t.matching[unused[m]]]
            for k in range(-1, len(holds[m])):  # small-loop(an equation's unknowns, that of the matching before the others)
                var u = matched if k < 0 else holds[m][k]
                if (k < 0 and not _among(holds[m], u)) or not (simplify or u % 2 == 1):
                    continue
                if not s.pool.linear(rests[m], u, slope, rest) or slope < 0:
                    continue
                if not s.pool.never_zero(slope, known.sure_numbers, known.sure_signs):
                    var alone = len(holds[m]) == 1
                    if not alone:
                        var many = 0
                        for e in range(len(holds)):  # small-loop(the equations left)
                            many += 1 if _among(holds[e], u) else 0
                        alone = many == 1
                    if not alone or not s.pool.never_zero(slope, known.numbers, known.signs):
                        continue
                at = m
                solved = u
                break
            if at >= 0:
                break
        if at < 0:
            break
        var turned = s.pool.minus(rest)
        given[solved] = s.pool.made(_OPS_DIV, turned, slope)
        said.append(solved)
        free[solved] = False
        _ = unused.pop(at)
        _ = rests.pop(at)
        _ = holds.pop(at)
        for m in range(len(unused)):  # driver-loop: over those left
            if not _among(holds[m], solved):
                continue
            var whole = s.pool.replaced(rests[m], given)
            var own = List[Int]()
            rests[m] = _cleared(s.pool, whole, free, own)
            if len(own) == 0:
                raise _says_nothing(s, unused[m], names, where)
            holds[m] = own^
    # what is left: an equation beside its unknown of the matching where both are, the others in their order
    var waiting = List[Int]()
    for m in range(len(unused)):  # small-loop(the equations left)
        var u = t.unknowns[t.matching[unused[m]]]
        if free[u]:
            left[u] = rests[m]
            free[u] = False
        else:
            waiting.append(rests[m])
    var next = 0
    for m in range(len(block)):  # small-loop(the block's unknowns)
        var u = t.unknowns[t.matching[block[m]]]
        if free[u]:
            left[u] = waiting[next]
            free[u] = False
            next += 1


# ---------------------------------------------------------------- the units


def units_checked(mut s: System, where: String) raises -> List[Float64]:
    """Of each symbol how many of the SI's unit its own is; the dimensions of every equation judged, where a system says any."""
    var measures = List[Measure]()
    var some = False
    var scales = List[Float64](capacity=len(s.symbols))
    for k in range(len(s.symbols)):  # driver-loop: over the symbols
        var one = unit_read(s.symbols[k].unit, where + ": " + s.symbols[k].name)
        some = some or one.known
        scales.append(one.scale)
        measures.append(one^)
    if not some:
        return scales^
    var names = s.names()
    for e in range(len(s.left)):  # driver-loop: over the equations
        var what = where + ": equation " + String(e) + ", '" + s.equation_text(e, names) + "'"
        var a = measured(s.pool, s.left[e], measures, names, s.time, what)
        var b = measured(s.pool, s.right[e], measures, names, s.time, what)
        if a.known and b.known and not a.same(b):
            raise Error("ValueError: " + what + ": its left side is in " + a.text() + " and its right side in " + b.text())
    return scales^


# ---------------------------------------------------------------- the program


def single_of(value: Float64, name: String, where: String) raises -> Float32:
    """A number as the float32 a program computes in; one that float32 cannot hold is refused, and never made 0 or infinite."""
    if value != 0.0 and not (abs(value) >= 1.1754943508222875e-38 and abs(value) <= 3.4028234663852886e38):
        raise Error("ValueError: " + where + ": " + name + ", " + number_text(value) + ", is beyond what float32 holds, which the program computes in: "
                    + "write the equations in quantities nearer to 1")
    return Float32(value)


struct _Writer(Movable):
    """The program being written."""

    var p: OpsProgram
    var wide: Dict[Int, Float64]  # of a float32 word the float64 it was rounded from, the first of those that round to it

    def __init__(out self):
        self.p = OpsProgram()
        self.wide = Dict[Int, Float64]()

    def put(mut self, code: Int, args: List[Int], ints: List[Int]) -> Int:
        return rule_node(self.p, code, args, ints, List[Float32]())

    def numbered(mut self, code: Int, args: List[Int], ints: List[Int], value: Float64, what: String) raises -> Int:
        """A node with one float argument."""
        var word = single_of(value, "a number of the equations", what)
        var bits = Int(bitcast[DType.uint32](word))
        if bits not in self.wide:
            self.wide[bits] = value
        var fs: List[Float32] = [word]
        return rule_node(self.p, code, args, ints, fs)

    def power(mut self, base: Int, whole: Int) -> Int:
        """The `whole`-th power, 1 or above, by squares."""
        var none = List[Int]()
        var made = -1
        var square = base
        var left = whole
        while left > 0:  # small-loop(a power's bits)
            if left % 2 == 1:
                made = square if made < 0 else self.put(_OPS_MUL, [made, square], none)
            left //= 2
            if left > 0:
                square = self.put(_OPS_MUL, [square, square], none)
        return made


def program_written(mut pool: Pool, symbols: Int, states: List[Int], args: List[Int], timed: Bool, rated: Bool, rows: List[Int],
                    what: String) raises -> UmRecord:
    """The program that answers `rows` from the time (`timed`), the numbers of `states`, their derivatives (`rated`) and the numbers of `args`."""
    var n = len(states)
    var given = len(args)
    var count = len(rows)
    var none = List[Int]()
    # which numbers of y, of dy/dt and of args the answer reads
    var place = List[Int](length=symbols, fill=-1)
    for k in range(n):  # small-loop(the numbers of y)
        place[states[k]] = k
    var number = List[Int](length=symbols, fill=-1)
    for k in range(given):  # small-loop(the numbers of args)
        number[args[k]] = k
    var inputs = List[Int]()
    if timed:
        inputs.append(1)
    var y_at = len(inputs)
    inputs.append(n)
    if rated:
        inputs.append(n)
    if given > 0:
        inputs.append(given)
    var args_at = len(inputs) - 1
    var order = List[Int]()      # every node of every row, once, behind what it is made of
    var met = Dict[Int, Int]()   # a node of the pool: its value in the program
    for i in range(count):  # driver-loop: over the answer
        var own = pool.order(rows[i])
        for k in range(len(own)):  # driver-loop: over an expression's nodes
            if own[k] not in met:
                met[own[k]] = -1
                order.append(own[k])
    var w = _Writer()
    for k in range(len(inputs)):  # small-loop(the inputs)
        rule_input(w.p, rn_shape([inputs[k]], what), False)
    var columns = List[Int]()  # the inputs as columns, made where first asked
    for _ in range(len(inputs)):  # small-loop(the inputs)
        columns.append(-1)
    var cuts = Dict[Int, Int]()     # len(inputs) j + its input: number j of an input, cut out once
    var numbers = Dict[Int, Int]()  # a float32 word: the number it is
    for k in range(len(order)):  # driver-loop: over the nodes
        var node = pool.nodes[order[k]]
        var made: Int
        if node.op == EX_NUMBER:
            var bits = Int(bitcast[DType.uint32](single_of(node.value, "a number of the equations", what)))
            if bits not in numbers:
                numbers[bits] = w.numbered(_OPS_FULL, none, [1, 1], node.value, what)
            made = numbers[bits]
        elif node.op == EX_TIME or node.op == EX_SYMBOL or node.op == EX_RATE:
            var j = 0
            var source = 0
            if node.op != EX_TIME:
                var of_args = node.op == EX_SYMBOL and place[node.a] < 0
                j = number[node.a] if of_args else place[node.a]
                source = args_at if of_args else (y_at + 1 if node.op == EX_RATE else y_at)
                if j < 0 or (node.op == EX_RATE and not rated):
                    raise Error("RuntimeError: " + what + ": an unknown was not eliminated")
            var which = len(inputs) * j + source
            if which not in cuts:
                if columns[source] < 0:
                    columns[source] = w.put(_OPS_RESHAPE, [source], [inputs[source], 1])
                cuts[which] = columns[source] if inputs[source] == 1 else w.put(_OPS_NARROW, [columns[source]], [0, 0, 2, j, 1, 1])
            made = cuts[which]
        else:
            var a = met[node.a]
            var b = met[node.b] if node.b >= 0 else -1
            var right = pool.nodes[node.b] if node.b >= 0 else node
            if node.op == _OPS_MUL and pool.nodes[node.a].op == EX_NUMBER:
                made = w.numbered(_OPS_SCALE, [b], none, pool.nodes[node.a].value, what)
            elif node.op == _OPS_POW and right.op == EX_NUMBER:
                var whole = Int(right.value) if abs(right.value) <= Float64(_MOST_POWER) else 0
                if whole != 0 and Float64(whole) == right.value:
                    made = w.power(a, abs(whole))
                    if whole < 0:
                        made = w.put(_OPS_RECIPROCAL, [made], none)
                else:
                    made = w.numbered(_OPS_POW, [a], none, right.value, what)
            elif b >= 0:
                made = w.put(node.op, [a, b], none)
            else:
                made = w.put(node.op, [a], none)
        met[order[k]] = made
    var parts = List[Int](capacity=count)
    for i in range(count):  # driver-loop: over the answer
        parts.append(met[rows[i]])
    var joined = parts[0] if count == 1 else w.put(_OPS_CONCAT, parts, [0])
    var answer = w.put(_OPS_RESHAPE_N, [joined], [0, count])
    rule_output(w.p, answer, rn_shape([count], what))
    rule_prune(w.p)  # (the numbers that became an argument of their reader)
    _ = rule_values_once(w.p)
    for e in range(len(w.p.fs)):  # small-loop(the program's numbers; after the passes, which keep no float64 beside a word)
        var word = w.p.fs[e]
        var value = w.wide[Int(bitcast[DType.uint32](word))]
        w.p.literals.keep(e, word, value)
    var words = program_words(w.p)
    return UmRecord(words[0].copy(), words[1].copy(), List[Float32](), ProgramLiterals(), what.copy())


# ---------------------------------------------------------------- the array of a compiled system


struct Model(Movable):
    """What the array holds: the form, the names of y, of args and of what was eliminated, each with its declared unit and its value and bounds in that
    unit, the Jacobian's filled places (`Compiled.places`), and the expressions of the programs there are, with the part each is (PART_*), rising. A
    symbol of the expressions is a place: the numbers of y first, then those of args, then the observed ones. A conserved quantity is a name, a unit and
    an expression, and no symbol."""

    var form: Int
    var moving: Int                # how many of the states, the first ones, have a derivative
    var time: String               # the name of the time
    var states: List[String]
    var args: List[String]
    var observed: List[String]
    var conserved: List[String]    # the quantities of the program PART_CONSERVED
    var units: List[String]        # of each symbol, then of each conserved quantity
    var numbers: List[Float64]     # of each symbol its value, its lower and its upper bound
    var solved: List[Bool]         # of each of `states` whether its row is its derivative's expression (`Compiled.solved`)
    var first: List[Int32]
    var to: List[Int32]
    var pool: Pool
    var rows: List[List[Int]]      # of each program its answer, an expression a number
    var parts: List[Int]

    def __init__(out self, form: Int, moving: Int, var time: String):
        self.form = form
        self.moving = moving
        self.time = time^
        self.states = List[String]()
        self.args = List[String]()
        self.observed = List[String]()
        self.conserved = List[String]()
        self.units = List[String]()
        self.numbers = List[Float64]()
        self.solved = List[Bool]()
        self.first = List[Int32]()
        self.to = List[Int32]()
        self.pool = Pool()
        self.rows = List[List[Int]]()
        self.parts = List[Int]()

    def symbols(self) -> Int:
        return len(self.states) + len(self.args) + len(self.observed)

    def names(self) -> List[String]:
        """The name of each symbol."""
        var found = self.states.copy()
        for k in range(len(self.args)):  # small-loop(the numbers of args)
            found.append(self.args[k].copy())
        for k in range(len(self.observed)):  # small-loop(what was eliminated)
            found.append(self.observed[k].copy())
        return found^

    def which(self, part: Int) -> Int:
        """The place of a program in `rows`; -1 where the system has none of that part."""
        for k in range(len(self.parts)):  # small-loop(at most PARTS programs)
            if self.parts[k] == part:
                return k
        return -1

    def written(mut self, which: Int, where: String) raises -> UmRecord:
        """The program `which` of `rows`, over y and all of args."""
        var n = len(self.states)
        var states = List[Int](capacity=n)
        for k in range(n):  # small-loop(the numbers of y)
            states.append(k)
        var args = List[Int](capacity=len(self.args))
        for k in range(len(self.args)):  # small-loop(the numbers of args)
            args.append(n + k)
        var rated = self.form == FORM_IMPLICIT and self.parts[which] <= PART_OBSERVED
        var rows = self.rows[which].copy()
        var symbols = self.symbols()
        return program_written(self.pool, symbols, states, args, True, rated, rows, where)


def _expressions_taken(mut m: Model, mut pool: Pool, place: List[Int], mut met: Dict[Int, Int], roots: List[Int], part: Int, what: String) raises:
    """One more program of `m`: the expressions `roots` of `pool`, whose symbol x is the place place[x]. `met`: a node of `pool` that `m` has already."""
    var own = List[Int](capacity=len(roots))
    for i in range(len(roots)):  # driver-loop: over the answer
        var order = pool.order(roots[i])
        for k in range(len(order)):  # driver-loop: over an expression's nodes
            var at = order[k]
            if at in met:
                continue
            var one = pool.nodes[at]
            var a = one.a
            var b = one.b
            if one.op == EX_SYMBOL or one.op == EX_RATE:
                a = place[one.a]
                if a < 0:
                    raise Error("RuntimeError: " + what + ": an unknown was not eliminated")
            elif one.op == EX_NUMBER:
                _ = single_of(one.value, "a number of the equations", what)
            elif not one.is_leaf():
                a = met[one.a]
                b = met[one.b] if one.b >= 0 else -1
            met[at] = m.pool.put(one.op, a, b, one.value)
        own.append(met[roots[i]])
    m.rows.append(own^)
    m.parts.append(part)


def model_of(mut s: System, c: Compiled, projected: List[Int], least: Int, kept: List[Int], kept_names: List[String], kept_units: List[String],
             what: String) raises -> Model:
    """The object of a compiled system; `projected` the numbers of its program `projection` and `least` that of `selection`, none and -1 where there is none;
    `kept` the expressions of its conserved quantities, over the numbers of y and of args."""
    var m = Model(c.form, c.moving, s.time.copy())
    var place = List[Int](length=len(s.symbols), fill=-1)
    var symbols = c.states.copy()
    for k in range(len(c.args)):  # small-loop(the numbers of args)
        symbols.append(c.args[k])
    for k in range(len(c.observed)):  # small-loop(what was eliminated)
        symbols.append(c.observed[k])
    for k in range(len(symbols)):  # small-loop(the symbols)
        ref one = s.symbols[symbols[k]]
        place[symbols[k]] = k
        if k < len(c.states):
            m.states.append(one.name.copy())
        elif k < len(c.states) + len(c.args):
            m.args.append(one.name.copy())
        else:
            m.observed.append(one.name.copy())
        m.units.append(one.unit.copy())
        m.numbers.append(one.value)
        m.numbers.append(one.lower)
        m.numbers.append(one.upper)
    m.solved = c.solved.copy()
    var first = List[Int32]()
    var to = List[Int32]()
    c.places(s.pool, len(s.symbols), first, to)
    m.first = first^
    m.to = to^
    var met = Dict[Int, Int]()
    _expressions_taken(m, s.pool, place, met, c.rows, PART_EQUATIONS, what)
    if len(c.watched) > 0:
        _expressions_taken(m, s.pool, place, met, c.watched, PART_OBSERVED, what)
    if len(projected) > 0:
        _expressions_taken(m, s.pool, place, met, projected, PART_PROJECTION, what)
    if least >= 0:
        var row: List[Int] = [least]
        _expressions_taken(m, s.pool, place, met, row, PART_SELECTION, what)
    if len(kept) > 0:
        _expressions_taken(m, s.pool, place, met, kept, PART_CONSERVED, what)
        m.conserved = kept_names.copy()
        for k in range(len(kept_units)):  # small-loop(the conserved quantities)
            m.units.append(kept_units[k].copy())
    return m^


def model_words(m: Model) -> List[UInt32]:
    var held = 0
    for k in range(len(m.parts)):  # small-loop(the programs)
        held += 1 << m.parts[k]
    var words: List[UInt32] = [UInt32(MODEL_MAGIC), UInt32(0), UInt32(m.form), UInt32(len(m.states)), UInt32(len(m.args)), UInt32(len(m.observed)),
                               UInt32(len(m.to)), UInt32(held), UInt32(m.moving), UInt32(len(m.pool.nodes)), UInt32(len(m.conserved))]
    pack_text(words, m.time)
    var names = m.names()
    for k in range(len(names)):  # small-loop(the symbols)
        pack_text(words, names[k])
        pack_text(words, m.units[k])
        for e in range(3):  # small-loop(its value, its bounds)
            number_put[DType.uint32](words, m.numbers[3 * k + e])
    for k in range(len(m.conserved)):  # small-loop(the conserved quantities)
        pack_text(words, m.conserved[k])
        pack_text(words, m.units[len(names) + k])
    for k in range(len(m.solved)):  # small-loop(the numbers of y)
        words.append(UInt32(1) if m.solved[k] else UInt32(0))
    for k in range(len(m.first)):  # driver-loop: over the numbers of y
        words.append(UInt32(Int(m.first[k])))
    for k in range(len(m.to)):  # driver-loop: over the filled places
        words.append(UInt32(Int(m.to[k])))
    nodes_put(words, m.pool)
    for k in range(len(m.rows)):  # small-loop(at most PARTS programs)
        words.append(UInt32(len(m.rows[k])))
        for e in range(len(m.rows[k])):  # driver-loop: over a program's answer
            words.append(UInt32(m.rows[k][e]))
    words[MD_WORDS] = UInt32(len(words))
    return words^


def model_read(var words: List[UInt32], where: String) raises -> Model:
    """The compiled system an array holds; any other array is refused."""
    var wrong = where + ": model must be a mojolearn.integrate.EquationModel, or the uint32 array system_compile answers"
    if (len(words) < MD_LEN or Int(words[MD_MAGIC]) != MODEL_MAGIC or Int(words[MD_WORDS]) != len(words) or Int(words[MD_FORM]) > FORM_IMPLICIT
            or Int(words[MD_PARTS]) >= 1 << PARTS or Int(words[MD_PARTS]) % 2 == 0 or Int(words[MD_MOVING]) > Int(words[MD_STATES])):
        raise Error("TypeError: " + wrong)
    var form = Int(words[MD_FORM])
    var moving = Int(words[MD_MOVING])
    var states = Int(words[MD_STATES])
    var args = Int(words[MD_ARGS])
    var observed = Int(words[MD_OBSERVED])
    var places = Int(words[MD_PLACES])
    var held = Int(words[MD_PARTS])
    var nodes = Int(words[MD_NODES])
    var conserved = Int(words[MD_CONSERVED])
    var c = WordCut(words^, MD_LEN, wrong^)
    var m = Model(form, moving, c.text())
    for k in range(states + args + observed):  # small-loop(the symbols)
        var name = c.text()
        if k < states:
            m.states.append(name^)
        elif k < states + args:
            m.args.append(name^)
        else:
            m.observed.append(name^)
        m.units.append(c.text())
        for _ in range(3):  # small-loop(its value, its bounds)
            m.numbers.append(c.number())
    for _ in range(conserved):  # small-loop(the conserved quantities)
        m.conserved.append(c.text())
        m.units.append(c.text())
    for _ in range(states):  # small-loop(the numbers of y)
        m.solved.append(c.whole(2) == 1)
    for _ in range(states + 1):  # driver-loop: over the numbers of y
        m.first.append(Int32(c.whole(places + 1)))
    for _ in range(places):  # driver-loop: over the filled places
        m.to.append(Int32(c.whole(states)))
    nodes_read(c, m.pool, nodes, states + args + observed)
    for part in range(PARTS):  # small-loop(the programs)
        if (held >> part) % 2 == 0:
            continue
        var count = c.whole(states + observed + conserved + 2)
        if ((part == PART_EQUATIONS and count != states) or (part == PART_OBSERVED and count != observed) or (part == PART_CONSERVED and count != conserved)
                or count == 0):
            raise Error("TypeError: " + c.wrong)
        var rows = List[Int](capacity=count)
        for _ in range(count):  # driver-loop: over a program's answer
            rows.append(c.whole(nodes))
        m.rows.append(rows^)
        m.parts.append(part)
    if c.at != len(c.words):
        raise Error("TypeError: " + c.wrong)
    return m^


# ---------------------------------------------------------------- a system in words


def described(mut s: System, where: String) raises -> String:
    """What a system says and what its structure says of it, a line each (module integrate's system_describe)."""
    var names = s.names()
    var t = Structure(s)
    var said = String("")
    var kinds: List[String] = ["state", "variable", "parameter"]
    var ports: List[String] = ["", " (across port)", " (flow port)", " (input)", " (output)"]
    for k in range(len(s.symbols)):  # driver-loop: over the symbols
        ref one = s.symbols[k]
        said += kinds[one.kind] + " " + one.name + ports[one.port] + " = " + number_text(one.value)
        if one.unit.byte_length() > 0:
            said += " " + one.unit
        said += "\n"
    for e in range(len(s.left)):  # driver-loop: over the equations
        said += "equation " + String(e) + (": " if e < t.own else " (a connection): ") + s.equation_text(e, names)
        if t.matching[e] >= 0:
            said += "   determines " + t.unknown_text(t.matching[e], names)
        said += "\n"
    var parts = 0
    for e in range(len(t.subsystem)):  # small-loop(the equations: their parts are numbered by their lowest one)
        parts = max(parts, t.subsystem[e] + 1)
    said += String(len(s.left)) + " equations, " + String(len(t.unknowns)) + " unknowns, " + String(len(t.numbers)) + " numbers of args, " + String(parts) + (
        " subsystem" if parts == 1 else " subsystems") + "\n"
    if t.index == 0:
        said += "structural index 0: an ordinary differential equation"
    elif t.index == 1:
        said += "structural index 1: differential and algebraic equations, each unknown with one that determines it"
    else:
        said += t.words(s)
    if t.index == 2:
        var orders = Orders(len(s.symbols), t)
        said += "\nstructural index " + String(orders.index) + ", " + String(orders.quantities()) + " degrees of freedom"
        for e in range(len(s.left)):  # driver-loop: over the equations
            if orders.times[e] > 0:
                said += "\nequation " + String(e) + " is differentiated " + ("once" if orders.times[e] == 1 else String(orders.times[e]) + " times")
    var wrong = String("")
    try:
        _ = units_checked(s, where)
    except problem:
        wrong = "\nunits: " + String(problem)
    return said + wrong
