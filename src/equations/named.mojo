# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COMPILED SYSTEM'S NUMBERS BY THEIR NAMES: which of them are free, which are held and at what, in which units, and what of the system is observed;
and the programs of the free numbers alone. What an estimator, an analysis of its answer and a design take by position is written here from names, once a
call, before any of them begins: no name is looked up behind that.

AN ENTRY names a number of args, or a state for its value at the start: 'k', or 'k [kN/m]', whose numbers are then given in that unit. A unit of the same
dimension is converted to the declared one; one of another dimension is refused, and so is any where none was declared.

THE FREE NUMBERS u stand in their declared units, so that what an estimator moves is of the size the user wrote, and every answer about them (a standard
error, a bound, a direction) is in those units without another step. With s_j how many of the SI's one of the unit of u_j is, the program of the free
numbers (`free_rows`) has, in the place of a number of args, s_j u_j or the number it is held at, and in that of a state with a free start
  y_i = z_i + s_j u_j,     z_i = 0 at the start:
z moves as y does, so the start of z is known, and the start of y is a number of args like every other. A state whose start is held is z itself.
Numbers that are held are folded into the expressions (equations/expr.mojo), so a program holds no operation of them.

WHAT IS OBSERVED: a state or an observed variable by its name, in its declared unit or the one behind it, or an expression of the names, in the SI's unit
or the one behind it: 'k * x [N]'. A row of the observations is an entry; the program of them answers a row's number in the row's own unit, so the
observations are compared as they were given.

Host, once a call over the names of a model; no state; no unsafe memory operation."""
from core.float_text import schema_infinity
from equations.compiled import FORM_IMPLICIT, Model, PART_OBSERVED, program_written, single_of
from equations.expr import number_text
from equations.units import Measure, measured, unit_read
from equations.parse import side_read
from usermodel.lower import UmRecord, _OPS_ADD, _OPS_MUL, _OPS_SUB


def entry_cut(text: String, mut unit: String, what: String) raises -> String:
    """The name or expression of an entry (module note), and into `unit` the unit behind it, "" for none."""
    var whole = String(text.strip())
    unit = String("")
    var at = whole.find("[")
    if at < 0:
        return whole^
    var last = whole.byte_length() - 1
    if not whole.endswith("]") or last <= at + 1:
        raise Error("ValueError: " + what + ": '" + whole + "' is not written as 'k [N/m]' is, the unit in brackets behind the name")
    unit = String(whole[byte=at + 1:last])
    var name = String(whole[byte=0:at])
    return String(name.strip())


struct Places(Movable):
    """The place of each name of a model, and its declared unit."""

    var of: Dict[String, Int]
    var names: List[String]
    var measures: List[Measure]

    def __init__(out self, m: Model, where: String) raises:
        self.of = Dict[String, Int]()
        self.names = m.names()
        self.measures = List[Measure]()
        for k in range(len(self.names)):  # small-loop(the names)
            self.of[self.names[k].copy()] = k
            self.measures.append(unit_read(m.units[k], where + ": " + self.names[k]))

    def scale_of(self, k: Int, unit: String, what: String) raises -> Float64:
        """How many of the SI's unit one of `unit` is, a unit of the dimension of name k; of its declared one where `unit` is empty."""
        ref own = self.measures[k]
        if unit.byte_length() == 0:
            return own.scale
        var other = unit_read(unit, what)
        if not own.known:
            raise Error("ValueError: " + what + ": '" + self.names[k] + "' was declared without a unit, so '" + unit + "' cannot be converted to it")
        if not own.same(other):
            raise Error("ValueError: " + what + ": '" + self.names[k] + "' is in " + own.text() + " and '" + unit + "' in " + other.text()
                        + ": they are of two dimensions")
        return other.scale


struct Chosen(Movable):
    """The free numbers of a call, in their declared units, and what the others are held at, in the SI's."""

    var free: List[Int]        # their places
    var names: List[String]
    var scale: List[Float64]   # how many of the SI's unit one of each's declared one is
    var given: List[Float64]   # how many of its declared unit the one of its entry is
    var start: List[Float64]
    var lower: List[Float64]
    var upper: List[Float64]
    var held: List[Float64]    # of each state its start and of each number of args its value: what was declared, or fixed
    var starts_held: Bool      # whether fixed names a state

    def __init__(out self, m: Model, p: Places, free: List[String], fixed: List[String], fixed_values: List[Float64], where: String) raises:
        """`free` empty: every number of args that `fixed` does not name."""
        self.free = List[Int]()
        self.names = List[String]()
        self.scale = List[Float64]()
        self.given = List[Float64]()
        self.start = List[Float64]()
        self.lower = List[Float64]()
        self.upper = List[Float64]()
        self.held = List[Float64]()
        self.starts_held = False
        var n = len(m.states)
        var count = n + len(m.args)
        for k in range(count):  # small-loop(the names)
            self.held.append(m.numbers[3 * k] * p.measures[k].scale)
        if len(fixed) != len(fixed_values):
            raise Error("ValueError: " + where + ": fixed names " + String(len(fixed)) + " numbers and fixed_values holds " + String(len(fixed_values)))
        var taken = List[Int](length=count, fill=0)
        for j in range(len(fixed)):  # small-loop(the numbers that are held)
            var unit = String("")
            var k = _place(m, p, entry_cut(fixed[j], unit, where), where)
            if taken[k] != 0:
                raise Error("ValueError: " + where + ": fixed names '" + p.names[k] + "' twice")
            if not (abs(fixed_values[j]) < schema_infinity()):
                raise Error("ValueError: " + where + ": the value of '" + p.names[k] + "' in fixed_values must be a finite number")
            taken[k] = 1
            self.starts_held = self.starts_held or k < n
            self.held[k] = fixed_values[j] * p.scale_of(k, unit, where)
        if len(free) == 0:
            for k in range(n, count):  # small-loop(the numbers of args)
                if taken[k] == 0:
                    self._take(p, k, 1.0)
        for j in range(len(free)):  # small-loop(the numbers that are free)
            var unit = String("")
            var k = _place(m, p, entry_cut(free[j], unit, where), where)
            if taken[k] != 0:
                raise Error("ValueError: " + where + ": '" + p.names[k] + "' is named twice: a number is free or fixed, and once")
            if k >= m.moving and k < n:
                raise Error("ValueError: " + where + ": '" + p.names[k] + "' is an algebraic unknown, whose value at the start the equations determine: "
                            + "it cannot be free")
            taken[k] = 2
            self._take(p, k, p.scale_of(k, unit, where) / p.measures[k].scale)

    def some(self, where: String) raises:
        """Refuses a call that leaves nothing to estimate."""
        if len(self.free) == 0:
            raise Error("ValueError: " + where + ": no number is free: the system has no parameter, or fixed names every one")

    def _take(mut self, p: Places, k: Int, given: Float64):
        self.free.append(k)
        self.names.append(p.names[k].copy())
        self.scale.append(p.measures[k].scale)
        self.given.append(given)

    def sides_read(mut self, m: Model, start: List[Float64], fitted: Bool, lower: List[Float64], upper: List[Float64], where: String) raises:
        """Where the free numbers begin and their bounds, each in its entry's unit, a NaN or an empty list for what was declared. `fitted`: `start` is what a
        fit answered, in the declared units."""
        var count = len(self.free)
        _counted(start, count, "start", where)
        _counted(lower, count, "lower", where)
        _counted(upper, count, "upper", where)
        for j in range(count):  # small-loop(the free numbers)
            var k = self.free[j]
            var first = self.held[k] / self.scale[j]
            var low = m.numbers[3 * k + 1]
            var high = m.numbers[3 * k + 2]
            if len(start) > 0 and start[j] == start[j]:
                first = start[j] if fitted else start[j] * self.given[j]
            if len(lower) > 0 and lower[j] == lower[j]:
                low = lower[j] * self.given[j]
            if len(upper) > 0 and upper[j] == upper[j]:
                high = upper[j] * self.given[j]
            if not (abs(first) < schema_infinity()):
                raise Error("ValueError: " + where + ": the start of '" + self.names[j] + "' must be a finite number")
            if not (low < high):
                raise Error("ValueError: " + where + ": the lower bound of '" + self.names[j] + "' must be below its upper one: a number that is known goes "
                            + "into fixed")
            # (a number that an estimator answers on its bound comes back as the float32 number nearest to it)
            if first < low and Float32(first) == Float32(low):
                first = low
            if first > high and Float32(first) == Float32(high):
                first = high
            if not (low <= first and first <= high):
                raise Error("ValueError: " + where + ": '" + self.names[j] + "' begins at " + number_text(first) + ", outside its bounds "
                            + number_text(low) + " and " + number_text(high))
            _ = single_of(first, "the start of '" + self.names[j] + "'", where)
            self.start.append(first)
            self.lower.append(low)
            self.upper.append(high)

    def bounded(self) -> Bool:
        """Whether a free number has a bound."""
        for j in range(len(self.free)):  # small-loop(the free numbers)
            if self.lower[j] > -schema_infinity() or self.upper[j] < schema_infinity():
                return True
        return False

    def whole(self, values: List[Float64]) -> List[Float64]:
        """`held` with the free numbers at `values`."""
        var made = self.held.copy()
        for j in range(len(self.free)):  # small-loop(the free numbers)
            made[self.free[j]] = values[j] * self.scale[j]
        return made^

    def began(self, n: Int) -> List[Float64]:
        """The start of z (module note), of the n states."""
        var made = List[Float64](capacity=n)
        for i in range(n):  # small-loop(the states)
            made.append(self.held[i])
        for j in range(len(self.free)):  # small-loop(the free numbers)
            if self.free[j] < n:
                made[self.free[j]] = 0.0
        return made^


def _counted(values: List[Float64], count: Int, name: String, where: String) raises:
    if len(values) != 0 and len(values) != count:
        raise Error("ValueError: " + where + ": " + name + " holds " + String(len(values)) + " numbers, and " + String(count) + " are free: one each, in "
                    + "their order, NaN for one that keeps what was declared")


def _place(m: Model, p: Places, name: String, where: String) raises -> Int:
    """The place of a state or a number of args."""
    var k = p.of.get(name, -1)
    if k < 0:
        raise Error("ValueError: " + where + ": nothing is called '" + name + "': the numbers of args are " + ", ".join(m.args)
                    + ", and the states, whose values at the start may be named, " + ", ".join(m.states))
    if k >= len(m.states) + len(m.args):
        raise Error("ValueError: " + where + ": '" + name + "' is an observed variable, which the equations give: it is neither free nor fixed")
    return k


# ---------------------------------------------------------------- the programs


def free_rows(mut m: Model, c: Chosen, roots: List[Int]) -> List[Int]:
    """Expressions of `m` over z and the free numbers (module note), which are the symbols behind the model's own."""
    var symbols = m.symbols()
    var n = len(m.states)
    var given = List[Int](length=2 * (symbols + len(c.free)), fill=-1)
    for k in range(n, n + len(m.args)):  # small-loop(the numbers of args)
        given[2 * k] = m.pool.number(c.held[k])
    for j in range(len(c.free)):  # small-loop(the free numbers)
        var k = c.free[j]
        var unit = m.pool.number(c.scale[j])
        var own = m.pool.symbol(symbols + j)
        var moved = m.pool.made(_OPS_MUL, unit, own)
        if k < n:
            var along = m.pool.symbol(k)
            moved = m.pool.made(_OPS_ADD, along, moved)
        given[2 * k] = moved
    var rows = List[Int](capacity=len(roots))
    for i in range(len(roots)):  # driver-loop: over the answer
        rows.append(m.pool.replaced(roots[i], given))
    return rows^


def _free_written(mut m: Model, c: Chosen, rows: List[Int], rated: Bool, where: String) raises -> UmRecord:
    """The program of `rows`, which `free_rows` made."""
    var symbols = m.symbols()
    var states = List[Int](capacity=len(m.states))
    for k in range(len(m.states)):  # small-loop(the numbers of y)
        states.append(k)
    var args = List[Int](capacity=len(c.free))
    for j in range(len(c.free)):  # small-loop(the free numbers)
        args.append(symbols + j)
    return program_written(m.pool, symbols + len(c.free), states, args, True, rated, rows, where)


def free_projection(mut m: Model, c: Chosen, roots: List[Int], where: String) raises -> UmRecord:
    """The program that takes z back to the constraints: that of y, `roots`, a number a state, less what the free starts add (module note)."""
    var rows = free_rows(m, c, roots)
    var symbols = m.symbols()
    var less = List[Int]()
    for k in range(len(rows)):  # small-loop(the states)
        var row = rows[k]
        for j in range(len(c.free)):  # small-loop(the free numbers)
            if c.free[j] == k:
                var unit = m.pool.number(c.scale[j])
                var own = m.pool.symbol(symbols + j)
                var moved = m.pool.made(_OPS_MUL, unit, own)
                row = m.pool.made(_OPS_SUB, row, moved)
        less.append(row)
    return _free_written(m, c, less, False, where)


def free_program(mut m: Model, c: Chosen, roots: List[Int], rated: Bool, where: String) raises -> UmRecord:
    """The program that answers `roots` from the time, z (with `rated` its derivatives) and the free numbers."""
    var rows = free_rows(m, c, roots)
    return _free_written(m, c, rows, rated, where)


struct Observed(Movable):
    """What a call observes, a row an entry."""

    var names: List[String]    # the entries without their units
    var roots: List[Int]       # of each its expression over y and args, in the row's unit
    var states: List[Int]      # of each the state it is, -1 for every other
    var scale: List[Float64]   # how many of the SI's unit one of the row's is

    def __init__(out self, mut m: Model, p: Places, entries: List[String], where: String) raises:
        """`entries` empty: every state."""
        self.names = List[String]()
        self.roots = List[Int]()
        self.states = List[Int]()
        self.scale = List[Float64]()
        var asked = entries.copy() if len(entries) > 0 else m.states.copy()
        var n = len(m.states)
        var known = n + len(m.args)
        var names = m.names()
        var time = m.time.copy()
        var given = List[Int](length=2 * len(names), fill=-1)  # of each observed variable its expression
        var watched = m.which(PART_OBSERVED)
        for k in range(len(m.observed)):  # small-loop(what was eliminated)
            given[2 * (known + k)] = m.rows[watched][k]
        var rated = List[Bool](length=len(names), fill=False)
        for i in range(len(asked)):  # small-loop(the rows)
            var unit = String("")
            var name = entry_cut(asked[i], unit, where)
            var k = p.of.get(name, -1)
            if k >= n and k < known:
                raise Error("ValueError: " + where + ": '" + name + "' is a number of args: what is observed is a state, a variable or an expression of them")
            var root: Int
            var scale = 1.0
            if k >= 0:
                root = m.pool.symbol(k)
                scale = p.scale_of(k, unit, where)
            else:
                var what = where + ": what is observed"
                root = side_read(m.pool, name, p.of, rated, time, what)
                var own = measured(m.pool, root, p.measures, names, time, what)
                if unit.byte_length() > 0:
                    var other = unit_read(unit, what)
                    if own.known and not own.same(other):
                        raise Error("ValueError: " + where + ": '" + name + "' is in " + own.text() + " and '" + unit + "' in " + other.text()
                                    + ": they are of two dimensions")
                    scale = other.scale
            root = m.pool.replaced(root, given)
            if m.form == FORM_IMPLICIT:
                var codes = m.pool.unknowns(root)
                for e in range(len(codes)):  # small-loop(an expression's symbols)
                    if codes[e] % 2 == 1:
                        raise Error("NotImplementedError: " + where + ": '" + name + "' depends on the derivative of a state that the equations give in no "
                                    + "closed form, and a solution is read without its derivatives: declare the derivative as a state, and observe that")
            var inverse = m.pool.number(1.0 / scale)
            self.roots.append(m.pool.made(_OPS_MUL, inverse, root))
            self.names.append(name^)
            self.states.append(k if k >= 0 and k < n else -1)
            self.scale.append(scale)
