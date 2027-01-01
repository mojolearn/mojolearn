# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SYSTEM OF EQUATIONS COMPILED: solved for what can be said, and written as the saved program a solver takes. Host, once a call over a model's
equations; no state; nothing of it is left for a solver's step but the program.

THE SIMPLIFICATION (`Compiled`). The equations are taken block after block (equations/structure.mojo), each for the unknown the matching gives it:
what earlier ones said is put in, and where the equation is linear in its unknown with a coefficient that is never 0 (equations/expr.mojo THE LINEAR
RULE) the unknown is that expression from then on and the equation is gone. So an alias x == y, a constant, an explicit formula and a linear loop
(the elimination of Gauss, along the matching) all go the same way. What is left is an equation that the solver meets: its unknown stays in the
state. `simplify` False keeps every state and variable in the state, and solves for derivatives alone.

THE FORMS. 0, an ordinary equation dy/dt = f(t, y, args): every unknown went. 1, M dy/dt = f(t, y, args) with M diagonal, 1 for a derivative and 0
for an algebraic equation that is left. 2, F(t, y, dy/dt, args) = 0: a derivative stands where it could not be solved for. y holds the states in
their order, then the algebraic unknowns that are left; args the parameters and the inputs that nothing gives, in theirs.

THE PROGRAM (`_written`). The inputs are t (1,), y (n,), of form 2 dy/dt (n,), and args (P,) where there are any. Each number of them is cut out
once by a product with a column of 0 and 1 (the language has no indexing), the expressions are numbers of shape (1, 1), and the answer is the
sum of each times its own row of 0 and 1. A whole power is its products, so a negative base has one. Then every value that stands twice is computed
once, by the library's pass over such programs (autograd/rule_duplicates.mojo `rule_values_once`): it takes programs without constant matrices, so
these stand as inputs while it runs. The record is written by the one writer there is (sindy/program.mojo `_Record`).

QUANTITIES are in the SI's units: what a caller gave in another is converted here, and `y_scale`, `args_scale` are how many of the SI's one of the
declared unit is."""
from std.memory import bitcast
from autograd.function_rules_build import rule_input, rule_node, rule_output, rule_prune
from autograd.program import OpsProgram
from autograd.program_literals import ProgramLiterals
from autograd.rankn import rn_shape
from autograd.rule_duplicates import rule_values_once
from equations.expr import EX_NUMBER, EX_RATE, EX_SYMBOL, EX_TIME, Pool, number_text
from equations.structure import Structure
from equations.system import System, WordCut
from equations.units import Measure, measured, unit_read
from sindy.library import pack_text, pack_whole, unpack_whole
from sindy.program import _Record
from usermodel.lower import (
    UmRecord, _OPS_ADD, _OPS_DIV, _OPS_FULL, _OPS_MATMUL, _OPS_MUL, _OPS_POW, _OPS_RECIPROCAL, _OPS_RESHAPE, _OPS_RESHAPE_N, _OPS_SCALE, _OPS_SUB,
)
from usermodel.packing import plan_put, plan_taken

comptime FORM_ODE = 0
comptime FORM_MASS = 1
comptime FORM_IMPLICIT = 2

comptime MODEL_MAGIC = 0x4C444D45  # "EMDL"
comptime MD_MAGIC = 0
comptime MD_WORDS = 1
comptime MD_FORM = 2
comptime MD_STATES = 3
comptime MD_ARGS = 4
comptime MD_OBSERVED = 5
comptime MD_LEN = 6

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

    def __init__(out self, mut s: System, t: Structure, scales: List[Float64], simplify: Bool, where: String) raises:
        """`scales`: how many of the SI's unit each symbol's is (`units_checked`)."""
        self.form = FORM_ODE
        self.states = List[Int]()
        self.args = t.numbers.copy()
        self.observed = List[Int]()
        self.rows = List[Int]()
        self.watched = List[Int]()
        self.solved = List[Bool]()
        var count = len(t.rows)
        var names = s.names()
        var numbers = List[Float64](length=len(s.symbols), fill=bitcast[DType.float64](UInt64(0x7FF8000000000000)))
        for k in range(len(self.args)):  # small-loop(the numbers of args)
            numbers[self.args[k]] = s.symbols[self.args[k]].value * scales[self.args[k]]
        # the equations in the order of their blocks
        var members = List[List[Int]]()
        for _ in range(count):  # small-loop(the equations)
            members.append(List[Int]())
        for e in range(count):  # small-loop(the equations)
            members[t.block[e]].append(e)
        var given = List[Int](length=2 * len(s.symbols), fill=-1)  # of each unknown its expression
        var left = List[Int](length=2 * len(s.symbols), fill=-1)   # of each unknown that stays the equation that is left for it
        var said = List[Int]()                                     # the unknowns with an expression, as they got it
        for b in range(count):  # driver-loop: over the blocks
            for m in range(len(members[b])):  # driver-loop: over a block's equations
                var e = members[b][m]
                var u = t.unknowns[t.matching[e]]
                var apart = s.pool.made(_OPS_SUB, s.left[e], s.right[e])
                var rest_of = s.pool.replaced(apart, given)
                var slope = -1
                var rest = -1
                var plain = s.pool.linear(rest_of, u, slope, rest)
                if plain and slope < 0:  # (its unknown cancels)
                    rest_of = rest
                if not _holds(s.pool, rest_of, t.column):
                    raise Error("ValueError: " + where + ": equation " + String(e) + ", '" + s.equation_text(e, names) + "', holds no unknown once the "
                                + "others are put in: it repeats them, or contradicts them")
                if (simplify or u % 2 == 1) and plain and slope >= 0 and s.pool.never_zero(slope, numbers):
                    var turned = s.pool.minus(rest)
                    given[u] = s.pool.made(_OPS_DIV, turned, slope)
                    said.append(u)
                else:
                    left[u] = rest_of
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

    def mass(self) -> List[Float32]:
        """M of the forms 0 and 1, a row an equation; form 2 has none."""
        var n = len(self.states)
        if self.form == FORM_IMPLICIT:
            return List[Float32]()
        var made = List[Float32](length=n * n, fill=Float32(0))
        for k in range(n):  # small-loop(the diagonal)
            if self.solved[k]:
                made[k * n + k] = Float32(1)
        return made^

    def pattern(self, mut pool: Pool, symbols: Int) -> List[Float32]:
        """1 where a number of the answer may depend on one of y, a row a number of the answer: read from the expressions."""
        var n = len(self.states)
        var place = List[Int](length=symbols, fill=-1)
        for k in range(n):  # small-loop(the numbers of y)
            place[self.states[k]] = k
        var made = List[Float32](length=n * n, fill=Float32(0))
        for i in range(n):  # driver-loop: over the answer
            var codes = pool.unknowns(self.rows[i])
            for k in range(len(codes)):  # small-loop(an expression's symbols)
                if codes[k] % 2 == 0 and place[codes[k] // 2] >= 0:
                    made[i * n + place[codes[k] // 2]] = Float32(1)
        return made^

    def program(self, mut pool: Pool, symbols: Int, rows: List[Int], what: String) raises -> UmRecord:
        """The program that answers `rows` (module note)."""
        return _written(pool, symbols, self.states, self.args, self.form == FORM_IMPLICIT, rows, what)


def _holds(mut pool: Pool, root: Int, column: List[Int]) -> Bool:
    """Whether an expression holds an unknown."""
    var codes = pool.unknowns(root)
    for k in range(len(codes)):  # small-loop(an expression's symbols)
        if column[codes[k]] >= 0:
            return True
    return False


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


struct _Writer(Movable):
    """The program being written. `constants`: the matrices of 0 and 1 that stand as its last inputs, rows, columns and the place of the one 1."""

    var p: OpsProgram
    var wide: Dict[Int, Float64]  # of a float32 word the float64 it was rounded from

    def __init__(out self):
        self.p = OpsProgram()
        self.wide = Dict[Int, Float64]()

    def put(mut self, code: Int, args: List[Int], ints: List[Int]) -> Int:
        return rule_node(self.p, code, args, ints, List[Float32]())

    def numbered(mut self, code: Int, args: List[Int], ints: List[Int], value: Float64) -> Int:
        """A node with one float argument."""
        var word = Float32(value)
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


def _written(mut pool: Pool, symbols: Int, states: List[Int], args: List[Int], rated: Bool, rows: List[Int], what: String) raises -> UmRecord:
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
    var inputs: List[Int] = [1, n]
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
    # the matrices of 0 and 1: a column to cut number j out of an input, a row to place a number of the answer
    var cuts = Dict[Int, Int]()     # 3 j + (0: y, 1: dy/dt, 2: args): its matrix
    var widths = List[Int]()        # a matrix' numbers, above 0 a column, below a row
    var ones = List[Int]()          # where its 1 stands
    for k in range(len(order)):  # driver-loop: over the nodes
        var node = pool.nodes[order[k]]
        if node.op != EX_SYMBOL and node.op != EX_RATE:
            continue
        var kind = 1 if node.op == EX_RATE else (0 if place[node.a] >= 0 else 2)
        var j = number[node.a] if kind == 2 else place[node.a]
        if j < 0 or (kind == 1 and not rated):
            raise Error("RuntimeError: " + what + ": an unknown was not eliminated")
        var wide = given if kind == 2 else n
        if wide > 1 and 3 * j + kind not in cuts:
            cuts[3 * j + kind] = len(widths)
            widths.append(wide)
            ones.append(j)
    var placed = len(widths)
    if count > 1:
        for i in range(count):  # small-loop(the answer)
            widths.append(-count)
            ones.append(i)
    var w = _Writer()
    for k in range(len(inputs)):  # small-loop(the inputs)
        rule_input(w.p, rn_shape([inputs[k]], what), False)
    for k in range(len(widths)):  # driver-loop: over the matrices
        var dims: List[Int] = [max(widths[k], 1), max(-widths[k], 1)]
        rule_input(w.p, rn_shape(dims, what), False)
    var lines = List[Int]()  # the inputs as rows, made where first asked
    for _ in range(len(inputs)):  # small-loop(the inputs)
        lines.append(-1)
    for k in range(len(order)):  # driver-loop: over the nodes
        var node = pool.nodes[order[k]]
        var made: Int
        if node.op == EX_NUMBER:
            made = w.numbered(_OPS_FULL, none, [1, 1], node.value)
        elif node.op == EX_TIME or node.op == EX_SYMBOL or node.op == EX_RATE:
            var kind = 1 if node.op == EX_RATE else 0
            var j = 0
            var source = 0
            if node.op != EX_TIME:
                if kind == 0 and place[node.a] < 0:
                    kind = 2
                j = number[node.a] if kind == 2 else place[node.a]
                source = args_at if kind == 2 else 1 + kind
            if lines[source] < 0:
                lines[source] = w.put(_OPS_RESHAPE, [source], [1, inputs[source]])
            made = lines[source]
            if inputs[source] > 1:
                made = w.put(_OPS_MATMUL, [lines[source], len(inputs) + cuts[3 * j + kind]], none)
        else:
            var a = met[node.a]
            var b = met[node.b] if node.b >= 0 else -1
            var right = pool.nodes[node.b] if node.b >= 0 else node
            if node.op == _OPS_MUL and pool.nodes[node.a].op == EX_NUMBER:
                made = w.numbered(_OPS_SCALE, [b], none, pool.nodes[node.a].value)
            elif node.op == _OPS_POW and right.op == EX_NUMBER:
                var whole = Int(right.value) if abs(right.value) <= Float64(_MOST_POWER) else 0
                if whole != 0 and Float64(whole) == right.value:
                    made = w.power(a, abs(whole))
                    if whole < 0:
                        made = w.put(_OPS_RECIPROCAL, [made], none)
                else:
                    made = w.numbered(_OPS_POW, [a], none, right.value)
            elif b >= 0:
                made = w.put(node.op, [a, b], none)
            else:
                made = w.put(node.op, [a], none)
        met[order[k]] = made
    var total = -1
    for i in range(count):  # driver-loop: over the answer
        if pool.is_number(rows[i], 0.0) and (i < count - 1 or total >= 0):
            continue
        var one = met[rows[i]]
        if count > 1:
            one = w.put(_OPS_MATMUL, [one, len(inputs) + placed + i], none)
        total = one if total < 0 else w.put(_OPS_ADD, [total, one], none)
    var answer = w.put(_OPS_RESHAPE_N, [total], [0, count])
    rule_output(w.p, answer, rn_shape([count], what))
    rule_prune(w.p)  # (the numbers that became an argument of their reader; every matrix stays an input)
    _ = rule_values_once(w.p)
    return _recorded(w, inputs, widths, ones, count, what)


def _recorded(w: _Writer, inputs: List[Int], widths: List[Int], ones: List[Int], count: Int, what: String) raises -> UmRecord:
    """The program's record, its last inputs the constant matrices they stood for."""
    var r = _Record()
    r.inputs = inputs.copy()
    for k in range(len(widths)):  # driver-loop: over the matrices
        var wide = abs(widths[k])
        var values = List[Float32](length=wide, fill=Float32(0))
        values[ones[k]] = Float32(1)
        _ = r.constant(max(widths[k], 1), max(-widths[k], 1), values^)
    ref p = w.p
    var own = len(inputs)
    var wides = ProgramLiterals()
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes
        r.nodes.append(Int64(p.code[k]))
        r.nodes.append(Int64(p.a_at[k + 1] - p.a_at[k]))
        for e in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            r.nodes.append(Int64(_place(p.args[e], own, p.n_in)))
        r.nodes.append(Int64(p.i_at[k + 1] - p.i_at[k]))
        for e in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(its whole numbers)
            r.nodes.append(Int64(p.ints[e]))
        r.nodes.append(Int64(p.f_at[k + 1] - p.f_at[k]))
        for e in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(its float argument)
            wides.keep(len(r.floats), p.fs[e], w.wide[Int(bitcast[DType.uint32](p.fs[e]))])
            r.floats.append(p.fs[e])
        r.count += 1
    var made = r.finished(_place(p.outs[0], own, p.n_in), count, what.copy())
    wides.put(made.ints)
    return made^


def _place(value: Int, own: Int, all_inputs: Int) -> Int:
    """A value's reference in the record: an input, a constant matrix, or a node."""
    if value < own:
        return value
    return own - value - 1 if value < all_inputs else value - all_inputs + own


# ---------------------------------------------------------------- the array of a compiled system


struct Model(Movable):
    """What the array holds: the form, the names of y, of args and of what was eliminated, their units, and the programs."""

    var form: Int
    var states: List[String]
    var args: List[String]
    var observed: List[String]
    var units: List[String]        # of the states, then args, then the observed
    var programs: List[UmRecord]   # the equations', then the observed variables' where there are any

    def __init__(out self, form: Int):
        self.form = form
        self.states = List[String]()
        self.args = List[String]()
        self.observed = List[String]()
        self.units = List[String]()
        self.programs = List[UmRecord]()


def model_of(mut s: System, c: Compiled, what: String) raises -> Model:
    var m = Model(c.form)
    for k in range(len(c.states)):  # small-loop(the numbers of y)
        m.states.append(s.symbols[c.states[k]].name.copy())
        m.units.append(s.symbols[c.states[k]].unit.copy())
    for k in range(len(c.args)):  # small-loop(the numbers of args)
        m.args.append(s.symbols[c.args[k]].name.copy())
        m.units.append(s.symbols[c.args[k]].unit.copy())
    for k in range(len(c.observed)):  # small-loop(what was eliminated)
        m.observed.append(s.symbols[c.observed[k]].name.copy())
        m.units.append(s.symbols[c.observed[k]].unit.copy())
    m.programs.append(c.program(s.pool, len(s.symbols), c.rows, what))
    if len(c.watched) > 0:
        m.programs.append(c.program(s.pool, len(s.symbols), c.watched, what))
    return m^


def model_words(m: Model) -> List[UInt32]:
    var words: List[UInt32] = [UInt32(MODEL_MAGIC), UInt32(0), UInt32(m.form), UInt32(len(m.states)), UInt32(len(m.args)), UInt32(len(m.observed))]
    for k in range(len(m.states)):  # small-loop(the names)
        pack_text(words, m.states[k])
    for k in range(len(m.args)):  # small-loop(the names)
        pack_text(words, m.args[k])
    for k in range(len(m.observed)):  # small-loop(the names)
        pack_text(words, m.observed[k])
    for k in range(len(m.units)):  # small-loop(the units)
        pack_text(words, m.units[k])
    for k in range(len(m.programs)):  # small-loop(one or two programs)
        ref one = m.programs[k]
        words.append(UInt32(len(one.ints)))
        words.append(UInt32(len(one.floats)))
        words.append(UInt32(len(one.params)))
        for e in range(len(one.ints)):  # driver-loop: over a program's words
            pack_whole(words, Int(one.ints[e]))
        plan_put[DType.uint32](words, one.floats)
        plan_put[DType.uint32](words, one.params)
    words[MD_WORDS] = UInt32(len(words))
    return words^


def model_read(var words: List[UInt32], where: String) raises -> Model:
    """The compiled system an array holds; any other array is refused."""
    var wrong = where + ": model must be a mojolearn.integrate.EquationModel, or the uint32 array system_compile answers"
    if len(words) < MD_LEN or Int(words[MD_MAGIC]) != MODEL_MAGIC or Int(words[MD_WORDS]) != len(words) or Int(words[MD_FORM]) > FORM_IMPLICIT:
        raise Error("TypeError: " + wrong)
    var m = Model(Int(words[MD_FORM]))
    var states = Int(words[MD_STATES])
    var args = Int(words[MD_ARGS])
    var observed = Int(words[MD_OBSERVED])
    var c = WordCut(words^, MD_LEN, wrong^)
    for _ in range(states):  # small-loop(the names)
        m.states.append(c.text())
    for _ in range(args):  # small-loop(the names)
        m.args.append(c.text())
    for _ in range(observed):  # small-loop(the names)
        m.observed.append(c.text())
    for _ in range(states + args + observed):  # small-loop(the units)
        m.units.append(c.text())
    for _ in range(2 if observed > 0 else 1):  # small-loop(the programs)
        var ints = c.whole(1 << 30)
        var floats = c.whole(1 << 30)
        var params = c.whole(1 << 30)
        c.need(2 * ints + floats + params)
        var own = List[Int64](capacity=ints)
        for e in range(ints):  # driver-loop: over a program's words
            own.append(Int64(unpack_whole(c.words, c.at + 2 * e)))
        c.at += 2 * ints
        var numbers = plan_taken[DType.uint32](c.words, c.at, floats)
        c.at += floats
        var held = plan_taken[DType.uint32](c.words, c.at, params)
        c.at += params
        m.programs.append(UmRecord(own^, numbers^, held^, ProgramLiterals(), where.copy()))
    c.need(0)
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
    var wrong = String("")
    try:
        _ = units_checked(s, where)
    except problem:
        wrong = "\nunits: " + String(problem)
    return said + wrong
