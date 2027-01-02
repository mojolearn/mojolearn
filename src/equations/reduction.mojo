# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SYSTEM OF AN INDEX ABOVE 1 MADE INTO ONE OF INDEX 1, which the elimination (equations/compiled.mojo) and the solvers of mojolearn.dae take as any
other. Host, once a call over a model's equations; no state; nothing of it is left for a solver's step but the program.

THE QUANTITIES. equations/orders.mojo says how often each equation is differentiated, c[e], and the highest derivative of each variable, d[j]. Each
derivative of variable j up to d[j] is a quantity of its own, a symbol called "D(x)", "D(D(x))" (`symbols`), and equation e stands beside its derivatives
up to the c[e]-th (`left`, `right`; equations/expr.mojo THE DERIVATIVE). Of sum d + (the variables) quantities, sum c + (the equations) equations leave
sum d - sum c: the degrees of freedom, the numbers a solver's state has.

THE STATES: DUMMY DERIVATIVES (S. E. Mattsson and G. Soederlind, "Index reduction in differential-algebraic equations using dummy derivatives", SIAM J.
Sci. Comput. 14, 1993), `chosen`. Every equation is kept with all its derivatives, so the constraints hold at every step and nothing drifts; for each
derivative of an equation one derivative of a variable is taken for a plain unknown, a dummy, which the equations determine and no solver integrates.
Block after block (the block lower triangular form of the differentiated equations), stage after stage: at stage 1 the equations differentiated at least
once and the highest derivatives, of which as many are dummies as there are equations, so chosen that their columns of the Jacobian are independent; at
stage 2 the equations differentiated at least twice and, one derivative lower, the variables just chosen; and so on. The Jacobian of a differentiated
equation in the highest derivatives is that of the equation itself in its own (A. Griewank's lemma), so it is read there. The columns are taken by QR
with pivoting (linalg.qr) at the starting values, each row over its largest number; a column that is a second or a higher derivative counts twice, so
that where either would do a declared state stays one.

WHERE THE CHOICE STOPS BEING GOOD. Along the solution the chosen columns M of a stage's Jacobian G may become dependent, and no solver goes past that
point. rho = det(M)^2 / det(G G'), the chosen determinant's part of the sum of the squares of all (Cauchy and Binet), says how near it is: the program
`selection` answers the least rho over its starting value, less 1/4, of all stages: an event whose crossing of 0 tells that another choice is better.
THE RULE: end the integration there (terminal) and compile again from that state (`initial`), which chooses anew; a solve in parts, each by the chain
rule differentiable. A system without a choice has no such program. WHY NOT INSIDE ONE SOLVE: another choice is another program of y with other algebraic rows, and
its numbers of y are other quantities. Choices carried as numbers of y (the rows of a matrix P, integrated as P (D(z) - dz) == 0 beside the constraints, and written
anew by a reset) keep y's meaning, but a reset has to pick the best columns, which a program says by comparisons for a stage of one equation alone; for
more it needs a pivoted elimination, which no program of the solvers has. What needs one solve for every motion has `projection` below.

THE OTHER TWO METHODS keep no constraint. A CONSTRAINT here is an equation without a derivative that has to be differentiated. Of it the highest
derivative alone stays, and the other equations' derivatives get their dummies as before, so every state that is declared is integrated:
  stabilization  (J. Baumgarte, 1972) g'' + 2 alpha g' + beta^2 g = 0 for a constraint g = 0 differentiated twice; of one derivative g' + alpha g = 0;
                 of more, (d/dt + alpha) applied for each beyond the second. What the steps' errors add to g dies out as e^(-alpha t).
  projection     g'' = 0, and the program `projection` takes the state back to g = 0, g' = 0: y - J'(J J')^-1 g, twice, J the constraints' Jacobian in the
                 differential states: two steps of Gauss and Newton, each of which squares what is left, by elimination written out (J J' is positive
                 definite, so no pivot is searched for). It is the `reset` of solve_ivp or solve_dae with `reset_steps`, which applies it at the end of every
                 accepted step: what a step adds to g, O(h^(p + 1)), is gone before the next. No states are chosen here, so none ever have to be chosen
                 again: this is the method for a motion that leaves every choice, in one solve.

THE START. Every quantity at the start meets every equation and every derivative of one, the hidden constraints among them. `fixed` names as many
quantities as there are degrees of freedom; they keep their values, and the others are found from their first guesses (optimize.root over a program of
all those equations, `started`). Whether the equations can determine the others is read from the graph first, and what they do not is named. Without
`fixed` the chosen states' values are kept by the solver itself, which finds the others; the two methods that keep no constraint need a start that
meets them all, so there the states that dummy derivatives would choose are fixed."""
from core.float_text import schema_infinity
from core.int_sort import sort_ints
from equations.asked import pivot_columns, root_of
from equations.compiled import Compiled, program_written
from equations.expr import EX_SYMBOL, Pool, product_apart
from equations.orders import Orders
from equations.structure import Structure, _blocks, _matched, _reached, _some_of, _unmatched
from equations.system import Link, PORT_FLOW, PORT_INPUT, PORT_NONE, Symbol, System, VARIABLE
from usermodel.lower import _OPS_DIV, _OPS_MINIMUM, _OPS_MUL, _OPS_SUB

comptime REDUCE_DUMMY = 0
comptime REDUCE_STABILIZED = 1
comptime REDUCE_PROJECTED = 2

#: the part of its starting value at which a choice is given up
comptime _GIVEN_UP = 0.25
#: the steps of a projection
comptime _PROJECTIONS = 2
#: a column whose own part is below this of the first one's is one that the others make: float32's rounding of a few numbers
comptime _DEPENDENT = 1e-5


struct Start(Movable):
    """What a caller says of the start: the quantities that keep their values, other values than the declared ones, and the time."""

    var fixed: List[String]
    var names: List[String]
    var values: List[Float64]  # in the SI's units
    var time: Float64

    def __init__(out self, var fixed: List[String], var names: List[String], var values: List[Float64], time: Float64):
        self.fixed = fixed^
        self.names = names^
        self.values = values^
        self.time = time


def _quantity(s: System, given: List[Bool], name: String, what: String, where: String) raises -> Int:
    """The state, the variable or the derivative a name says; `given`: the numbers of args."""
    for k in range(len(s.symbols)):  # small-loop(the symbols)
        if s.symbols[k].name == name:
            if given[k]:
                raise Error("ValueError: " + where + ": " + what + " names '" + name + "', a number of args: it is given as it is")
            return k
    raise Error("ValueError: " + where + ": " + what + " names '" + name + "', which is no state or variable, nor a derivative 'D(x)' of one that the "
                + "equations hold")


def _args_of(t: Structure, symbols: Int) -> List[Bool]:
    var given = List[Bool](length=symbols, fill=False)
    for k in range(len(t.numbers)):  # small-loop(the numbers of args)
        given[t.numbers[k]] = True
    return given^


def start_values(mut s: System, t: Structure, scales: List[Float64], start: Start, where: String) raises:
    """The values of `start` in the place of the declared ones."""
    if len(start.names) != len(start.values):
        raise Error("ValueError: " + where + ": initial holds " + String(len(start.values)) + " values for the " + String(len(start.names))
                    + " names of initial_names")
    var given = _args_of(t, len(s.symbols))
    for k in range(len(start.names)):  # small-loop(the names given)
        var which = _quantity(s, given, start.names[k], String("initial_names"), where)
        if not (abs(start.values[k]) < schema_infinity()):
            raise Error("ValueError: " + where + ": the value of '" + start.names[k] + "' in initial must be a finite number")
        s.symbols[which].value = start.values[k] / scales[which]


def _eliminated(mut pool: Pool, mut a: List[Int], mut g: List[Int], count: Int) -> List[Int]:
    """Gauss' elimination of a symmetric positive definite matrix of expressions (-1: 0), without a search for pivots, on the right side `g` (none: no
    element) too; the pivots, whose product is the determinant. What is right of the diagonal stays for a substitution backward."""
    var pivots = List[Int]()
    for k in range(count):  # driver-loop: over the rows
        var pivot = a[k * count + k]
        pivots.append(pivot)
        for i in range(k + 1, count):  # driver-loop: over the rows below
            if a[i * count + k] < 0 or pivot < 0:
                continue
            var factor = pool.made(_OPS_DIV, a[i * count + k], pivot)
            for j in range(k + 1, count):  # small-loop(a row)
                var part = pool.times(factor, a[k * count + j])
                a[i * count + j] = pool.less(a[i * count + j], part)
            if len(g) > 0:
                var part = pool.times(factor, g[k])
                g[i] = pool.less(g[i], part)
    return pivots^


def _squares(mut pool: Pool, m: List[Int], rows: Int, cols: Int, taken: List[Bool]) -> List[Int]:
    """M M' of the columns taken, of a matrix of expressions (-1: 0)."""
    var made = List[Int](length=rows * rows, fill=-1)
    for a in range(rows):  # driver-loop: over the rows
        for b in range(a + 1):  # driver-loop: over the rows before
            var total = -1
            for j in range(cols):  # small-loop(the columns)
                if taken[j]:
                    var part = pool.times(m[a * cols + j], m[b * cols + j])
                    total = pool.plus(total, part)
            made[a * rows + b] = total
            made[b * rows + a] = total
    return made^


struct Reduction(Movable):
    var orders: Orders
    var variables: List[Int]
    var symbols: List[List[Int]]  # of each variable j the symbols of itself and of its derivatives, d[j] + 1
    var left: List[List[Int]]     # of each equation its left side and that side's derivatives, c[e] + 1, the quantities as symbols
    var right: List[List[Int]]
    var dropped: List[Bool]       # of each equation whether it is a constraint of which the highest derivative alone stays
    var declared: Int             # how many symbols the system had
    var constraints: List[Int]    # what the projection makes 0
    var quality: List[Int]        # of each choice rho over its starting value, less _GIVEN_UP

    def __init__(out self, mut s: System, t: Structure, var orders: Orders, mut scales: List[Float64], method: Int):
        """The quantities and the differentiated equations of a system, whose new symbols are added to it, and their scales to `scales`."""
        self.orders = orders^
        self.variables = t.variables.copy()
        self.symbols = List[List[Int]]()
        self.left = List[List[Int]]()
        self.right = List[List[Int]]()
        self.dropped = List[Bool]()
        self.declared = len(s.symbols)
        self.constraints = List[Int]()
        self.quality = List[Int]()
        for j in range(len(self.variables)):  # driver-loop: over the variables
            var base = self.variables[j]
            var own: List[Int] = [base]
            for k in range(1, self.orders.highest[j] + 1):  # small-loop(its derivatives)
                var name = "D(" + s.symbols[own[k - 1]].name + ")"
                var unit = s.symbols[base].unit.copy()
                if unit.byte_length() > 0:
                    unit = "(" + unit + ")/s" + ("^" + String(k) if k > 1 else String(""))
                own.append(len(s.symbols))
                s.symbols.append(Symbol(name^, VARIABLE, PORT_NONE, 0.0, -schema_infinity(), schema_infinity(), unit^))
                scales.append(scales[base])
            self.symbols.append(own^)
        var given = List[Int](length=2 * len(s.symbols), fill=-1)  # D(x) as its symbol
        var rates = List[Int](length=2 * len(s.symbols), fill=-1)  # the symbol of the next derivative
        for j in range(len(self.symbols)):  # driver-loop: over the variables
            for k in range(len(self.symbols[j]) - 1):  # small-loop(its derivatives)
                var next = s.pool.symbol(self.symbols[j][k + 1])
                rates[2 * self.symbols[j][k]] = next
                if k == 0:
                    given[2 * self.symbols[j][0] + 1] = next
        var one = s.pool.number(1.0)
        var zero = s.pool.number(0.0)
        for e in range(len(s.left)):  # driver-loop: over the equations
            var first = s.left[e]
            var second = s.right[e]
            var a: List[Int] = [s.pool.replaced(first, given)]
            var b: List[Int] = [s.pool.replaced(second, given)]
            for k in range(self.orders.times[e]):  # small-loop(its differentiations)
                var x = s.pool.moved(a[k], rates, one)
                var y = s.pool.moved(b[k], rates, one)
                a.append(x if x >= 0 else zero)
                b.append(y if y >= 0 else zero)
            self.left.append(a^)
            self.right.append(b^)
            self.dropped.append(method != REDUCE_DUMMY and self.orders.times[e] > 0 and t.algebraic(e))

    def drops(self) -> Bool:
        for e in range(len(self.dropped)):  # small-loop(the equations)
            if self.dropped[e]:
                return True
        return False

    def _said(self, mut s: System, e: Int, k: Int, names: List[String]) -> String:
        """The k-th derivative of equation e as a text."""
        return "'" + s.pool.text(self.left[e][k], names, s.time) + " == " + s.pool.text(self.right[e][k], names, s.time) + "'"

    # ---------------------------------------------------------------- the states

    def chosen(mut self, mut s: System, numbers: List[Float64], time: Float64, dropped: List[Bool], judged: Bool, where: String) raises -> List[List[Bool]]:
        """Of each variable, of each of its derivatives, whether it is a dummy (module note THE STATES), at the symbols' `numbers` in the SI's units.
        `judged`: each choice's quality is kept."""
        var dummy = List[List[Bool]]()
        for j in range(len(self.symbols)):  # small-loop(the variables)
            dummy.append(List[Bool](length=len(self.symbols[j]), fill=False))
        var count = len(self.left)
        var place = _blocks(self.orders.rows, self.orders.owner)
        var members = List[List[Int]]()
        for _ in range(count):  # small-loop(the equations)
            members.append(List[Int]())
        for e in range(count):  # small-loop(the equations)
            members[place[e]].append(e)
        for b in range(count):  # driver-loop: over the blocks
            var among = List[Int]()
            var most = 0
            for m in range(len(members[b])):  # small-loop(a block's equations)
                among.append(self.orders.matching[members[b][m]])
                most = max(most, self.orders.times[members[b][m]])
            sort_ints(among)
            for stage in range(1, most + 1):  # driver-loop: over the stages
                var rows = List[Int]()
                for m in range(len(members[b])):  # small-loop(a block's equations)
                    var e = members[b][m]
                    if self.orders.times[e] >= stage and not dropped[e]:
                        rows.append(e)
                if len(rows) == 0:
                    break
                var cols = List[Int]()
                for m in range(len(among)):  # small-loop(the variables that are left)
                    if self.orders.highest[among[m]] - stage >= 0:
                        cols.append(among[m])
                among = self._columns(s, rows, cols, stage, numbers, time, judged, where)
                for m in range(len(among)):  # small-loop(the variables chosen)
                    dummy[among[m]][self.orders.highest[among[m]] - stage + 1] = True
        return dummy^

    def _no_choice(self, mut s: System, rows: List[Int], where: String) -> Error:
        var names = s.names()
        var said = String("")
        for m in range(len(rows)):  # small-loop(a stage's equations)
            said += (", " if m > 0 else "") + self._said(s, rows[m], 0, names)
        return Error("ValueError: " + where + ": at the starting values the derivatives of " + said + " do not determine as many of the variables' own, so no "
                     + "states can be chosen there: declare other starting values, or name in fixed the quantities that hold, and the others are found first")

    def _columns(mut self, mut s: System, rows: List[Int], cols: List[Int], stage: Int, numbers: List[Float64], time: Float64, judged: Bool,
                 where: String) raises -> List[Int]:
        """As many of the variables `cols` as there are equations `rows`, rising, whose columns of the equations' Jacobian are independent."""
        var r = len(rows)
        var m = len(cols)
        if m < r:
            raise self._no_choice(s, rows, where)
        if m == r:  # (nothing is to be chosen)
            return cols.copy()
        var slopes = List[Int](length=r * m, fill=-1)
        var matrix = List[Float32](length=r * m, fill=Float32(0))
        var rates = List[Int](length=2 * len(s.symbols), fill=-1)
        var one = s.pool.number(1.0)
        for i in range(r):  # driver-loop: over the equations
            var e = rows[i]
            var apart = s.pool.made(_OPS_SUB, self.left[e][0], self.right[e][0])
            var found = List[Float64](length=m, fill=0.0)
            var largest = 0.0
            for c in range(m):  # driver-loop: over the variables
                var own_order = self.orders.highest[cols[c]] - self.orders.times[e]
                if own_order < 0:
                    continue
                var unknown = 2 * self.symbols[cols[c]][own_order]
                rates[unknown] = one
                slopes[i * m + c] = s.pool.moved(apart, rates, -1)
                rates[unknown] = -1
                if slopes[i * m + c] >= 0:
                    found[c] = s.pool.value(slopes[i * m + c], numbers, time)
                    if not (abs(found[c]) < schema_infinity()):
                        raise self._no_choice(s, rows, where)
                    largest = max(largest, abs(found[c]))
            if largest == 0.0:
                raise self._no_choice(s, rows, where)
            for c in range(m):  # small-loop(a row)
                var weight = 2.0 if self.orders.highest[cols[c]] - stage >= 1 else 1.0
                matrix[i * m + c] = Float32(weight * found[c] / largest)
        var sizes = List[Float64]()
        var order = pivot_columns(matrix, r, m, sizes)
        if not (sizes[r - 1] > _DEPENDENT * sizes[0]):
            raise self._no_choice(s, rows, where)
        var made = List[Int]()
        var taken = List[Bool](length=m, fill=False)
        for c in range(r):  # small-loop(the columns taken)
            made.append(cols[order[c]])
            taken[order[c]] = True
        sort_ints(made)
        if judged:
            var every = List[Bool](length=m, fill=True)
            var none = List[Int]()
            var own = _squares(s.pool, slopes, r, m, taken)
            var whole = _squares(s.pool, slopes, r, m, every)
            var above = _eliminated(s.pool, own, none, r)
            var below = _eliminated(s.pool, whole, none, r)
            var part = one
            for i in range(r):  # small-loop(the pivots)
                if above[i] < 0 or below[i] < 0:
                    return made^
                var ratio = s.pool.made(_OPS_DIV, above[i], below[i])
                part = s.pool.made(_OPS_MUL, part, ratio)
            var begins = s.pool.value(part, numbers, time)
            if begins > 0.0 and len(s.pool.unknowns(part)) > 0:  # (a choice among numbers never changes)
                var turned = s.pool.number(1.0 / begins)
                var given_up = s.pool.number(_GIVEN_UP)
                part = s.pool.made(_OPS_MUL, turned, part)
                self.quality.append(s.pool.made(_OPS_SUB, part, given_up))
        return made^

    def states(self, dummy: List[List[Bool]]) -> List[Int]:
        """The symbols whose derivative is no dummy."""
        var found = List[Int]()
        for j in range(len(self.symbols)):  # driver-loop: over the variables
            for k in range(1, len(self.symbols[j])):  # small-loop(its derivatives)
                if not dummy[j][k]:
                    found.append(self.symbols[j][k - 1])
        return found^

    # ---------------------------------------------------------------- the start

    def started(mut self, mut s: System, t: Structure, scales: List[Float64], fixed: List[Int], time: Float64, where: String) raises:
        """Every quantity's value at the start, the fixed ones' kept and the others' found (module note THE START), into the system's symbols."""
        var wide = len(s.symbols)
        var held = List[Bool](length=wide, fill=False)
        for k in range(len(fixed)):  # small-loop(the fixed quantities)
            held[fixed[k]] = True
        var place = List[Int](length=wide, fill=-1)
        var unknowns = List[Int]()
        for j in range(len(self.symbols)):  # driver-loop: over the variables
            for k in range(len(self.symbols[j])):  # small-loop(itself and its derivatives)
                if not held[self.symbols[j][k]]:
                    place[self.symbols[j][k]] = len(unknowns)
                    unknowns.append(self.symbols[j][k])
        var apart = List[Int]()  # what is 0
        var equation = List[Int]()
        var turn = List[Int]()
        var rows = List[List[Int]]()
        var holds = List[List[Int]]()
        for _ in range(len(unknowns)):  # small-loop(the unknowns)
            holds.append(List[Int]())
        for e in range(len(self.left)):  # driver-loop: over the equations
            for k in range(len(self.left[e])):  # driver-loop: over their derivatives
                var one = s.pool.made(_OPS_SUB, self.left[e][k], self.right[e][k])
                var codes = s.pool.unknowns(one)
                var own = List[Int]()
                for c in range(len(codes)):  # small-loop(an equation's symbols)
                    var at = place[codes[c] // 2]
                    if at >= 0:
                        own.append(at)
                        holds[at].append(len(rows))
                sort_ints(own)
                rows.append(own^)
                apart.append(one)
                equation.append(e)
                turn.append(k)
        var matching = _matched(rows, len(unknowns))
        var owner = List[Int](length=len(unknowns), fill=-1)
        for e in range(len(matching)):  # small-loop(the equations)
            if matching[e] >= 0:
                owner[matching[e]] = e
        var names = s.names()
        var excess = _reached(matching, rows, owner)
        var loose = _reached(owner, holds, matching)
        if len(excess) > 0 or len(loose) > 0:
            var said = "fixed holds " + String(len(fixed)) + " of the " + String(self.orders.quantities()) + " quantities that the equations leave open"
            if len(excess) > 0:
                said += "; no unknown is left for " + _some_of(_unmatched(matching), len(excess))
                for k in range(len(excess)):  # small-loop(the equations)
                    said += (", " if k > 0 else "") + self._said(s, equation[excess[k]], turn[excess[k]], names)
            if len(loose) > 0:
                said += "; nothing determines " + _some_of(_unmatched(owner), len(loose))
                for k in range(len(loose)):  # small-loop(the unknowns)
                    said += (", " if k > 0 else "") + names[unknowns[loose[k]]]
            raise Error("ValueError: " + where + ": " + said)
        var given = List[Int](length=2 * wide, fill=-1)
        for k in range(len(t.numbers)):  # small-loop(the numbers of args)
            var which = t.numbers[k]
            given[2 * which] = s.pool.number(s.symbols[which].value * scales[which])
        for k in range(len(fixed)):  # small-loop(the fixed quantities)
            given[2 * fixed[k]] = s.pool.number(s.symbols[fixed[k]].value * scales[fixed[k]])
        var now = s.pool.number(time)
        for i in range(len(apart)):  # driver-loop: over the equations and their derivatives
            apart[i] = s.pool.replaced(apart[i], given, now)
        var record = program_written(s.pool, wide, unknowns, List[Int](), False, False, apart, where)
        var guess = List[Float32](capacity=len(unknowns))
        for k in range(len(unknowns)):  # small-loop(the unknowns)
            guess.append(Float32(s.symbols[unknowns[k]].value * scales[unknowns[k]]))
        var found = List[Float32]()
        if not root_of(record, guess, found):
            raise Error("ValueError: " + where + ": no starting values were found that meet the equations and their derivatives with the fixed quantities as "
                        + "they are: declare nearer first guesses of the others, or values of the fixed ones that the equations allow")
        for k in range(len(unknowns)):  # small-loop(the unknowns)
            s.symbols[unknowns[k]].value = Float64(found[k]) / scales[unknowns[k]]

    # ---------------------------------------------------------------- the system of index 1

    def _followed(self, s: System) -> List[Int]:
        """Of each derivative that an equation D(x) == v says to be another quantity that quantity, so it stands for it in the other equations: v for
        D(x), D(v) for D(D(x)). By `unknown_code`; -1 for none."""
        var given = List[Int](length=2 * len(s.symbols), fill=-1)
        for e in range(len(self.left)):  # driver-loop: over the equations
            if self.dropped[e]:
                continue
            for side in range(2):  # small-loop(D(x) == v, v == D(x))
                var a = s.pool.nodes[self.left[e][0] if side == 0 else self.right[e][0]]
                var b = s.pool.nodes[self.right[e][0] if side == 0 else self.left[e][0]]
                if a.op != EX_SYMBOL or a.a < self.declared or b.op != EX_SYMBOL or b.a >= self.declared or given[2 * a.a] >= 0:
                    continue
                for k in range(len(self.left[e])):  # small-loop(its derivatives)
                    var of = s.pool.nodes[self.left[e][k] if side == 0 else self.right[e][k]].a
                    given[2 * of] = self.right[e][k] if side == 0 else self.left[e][k]
                break
        for u in range(len(given)):  # driver-loop: over the quantities (each step goes to one of fewer derivatives in all, so it ends)
            while given[u] >= 0:  # small-loop(D(D(x)) is D(v) is w)
                var n = s.pool.nodes[given[u]]
                if n.op != EX_SYMBOL or given[2 * n.a] < 0:
                    break
                given[u] = given[2 * n.a]
        return given^

    def written(mut self, mut s: System, dummy: List[List[Bool]], alpha: Float64, beta: Float64):
        """The system's equations made those of index 1: what is kept of the differentiated ones, and D(q) == (its derivative) for every state q."""
        var given = self._followed(s)
        var left = List[Int]()
        var right = List[Int]()
        for e in range(len(self.left)):  # driver-loop: over the equations
            var last = len(self.left[e]) - 1
            if not self.dropped[e]:
                for k in range(last + 1):  # driver-loop: over its derivatives
                    var a = self.left[e][k]
                    var b = self.right[e][k]
                    # (an equation that says what a derivative is keeps that side: no other equation holds it)
                    var x = s.pool.nodes[a]
                    var y = s.pool.nodes[b]
                    var says = x.op == EX_SYMBOL and given[2 * x.a] >= 0
                    var said = not says and y.op == EX_SYMBOL and given[2 * y.a] >= 0
                    left.append(a if says else s.pool.replaced(a, given))
                    right.append(b if said else s.pool.replaced(b, given))
                continue
            var weights = _stable(last, alpha, beta)
            var total = -1
            for k in range(last + 1):  # driver-loop: over its derivatives
                var apart = s.pool.made(_OPS_SUB, self.left[e][k], self.right[e][k])
                apart = s.pool.replaced(apart, given)
                if k < last:
                    self.constraints.append(apart)
                if weights[k] != 0.0:
                    var weight = s.pool.number(weights[k])
                    var part = s.pool.made(_OPS_MUL, weight, apart)
                    total = s.pool.plus(total, part)
            left.append(total)
            right.append(s.pool.number(0.0))
        for j in range(len(self.symbols)):  # driver-loop: over the variables
            for k in range(1, len(self.symbols[j])):  # small-loop(its derivatives)
                if dummy[j][k]:
                    continue
                left.append(s.pool.rate(self.symbols[j][k - 1]))
                var along = s.pool.symbol(self.symbols[j][k])
                right.append(s.pool.replaced(along, given))
        # the connections' equations are among them already
        var taken = s.taken()
        for k in range(len(s.symbols)):  # small-loop(the symbols)
            if s.symbols[k].port == PORT_FLOW or (s.symbols[k].port == PORT_INPUT and taken[k]):
                s.symbols[k].port = PORT_NONE
        s.links = List[Link]()
        s.left = left^
        s.right = right^


def _stable(last: Int, alpha: Float64, beta: Float64) -> List[Float64]:
    """The weights of a constraint and of its derivatives up to the `last`-th (module note stabilization); alpha = beta = 0: the last alone."""
    var weights: List[Float64] = [alpha, 1.0]
    if last >= 2:
        weights = [beta * beta, 2.0 * alpha, 1.0]
    while len(weights) <= last:  # small-loop(the derivatives beyond the second)
        weights.append(1.0)
        for k in range(len(weights) - 2, 0, -1):  # small-loop(times d/dt + alpha)
            weights[k] = weights[k - 1] + product_apart(alpha, weights[k])  # (the same word on every host: equations/expr.mojo)
        weights[0] = alpha * weights[0]
    return weights^


def index_reduced(mut s: System, t: Structure, mut scales: List[Float64], method: Int, alpha: Float64, beta: Float64, start: Start,
                  where: String) raises -> Reduction:
    """A system made one of index 1 or 0 (module note)."""
    var orders = Orders(len(s.symbols), t)
    var r = Reduction(s, t, orders^, scales, method)
    start_values(s, t, scales, start, where)
    var given = _args_of(t, len(s.symbols))
    var fixed = List[Int]()
    for k in range(len(start.fixed)):  # small-loop(the names given)
        var which = _quantity(s, given, start.fixed[k], String("fixed"), where)
        for e in range(len(fixed)):  # small-loop(those before)
            if fixed[e] == which:
                raise Error("ValueError: " + where + ": fixed names '" + start.fixed[k] + "' twice")
        fixed.append(which)
    if r.drops() and len(fixed) == 0:
        var none = List[Bool](length=len(r.dropped), fill=False)
        var declared = _numbers(s, scales)
        var kept = r.chosen(s, declared, start.time, none, False, where)
        fixed = r.states(kept)
    if r.drops() or len(start.fixed) > 0:
        r.started(s, t, scales, fixed, start.time, where)
    var dropped = r.dropped.copy()
    var numbers = _numbers(s, scales)
    var dummy = r.chosen(s, numbers, start.time, dropped, True, where)
    r.written(s, dummy, alpha, beta)
    return r^


def _numbers(s: System, scales: List[Float64]) -> List[Float64]:
    """Every symbol's value in the SI's units."""
    var found = List[Float64](capacity=len(scales))
    for k in range(len(scales)):  # small-loop(the symbols)
        found.append(s.symbols[k].value * scales[k])
    return found^


# ---------------------------------------------------------------- the programs beside the equations'


def _holds_rate(mut pool: Pool, root: Int) -> Bool:
    var codes = pool.unknowns(root)
    for k in range(len(codes)):  # small-loop(an expression's symbols)
        if codes[k] % 2 == 1:
            return True
    return False


def selection_row(mut pool: Pool, r: Reduction, c: Compiled) -> Int:
    """The one number of the program `selection` (module note WHERE THE CHOICE STOPS BEING GOOD); -1 where nothing was chosen, or where it cannot be said
    without the derivatives, which an event's program does not get."""
    var least = -1
    for k in range(len(r.quality)):  # small-loop(the choices)
        var one = pool.replaced(r.quality[k], c.given)
        if _holds_rate(pool, one):
            return -1
        least = one if least < 0 else pool.made(_OPS_MINIMUM, least, one)
    return least


def projection_rows(mut s: System, r: Reduction, c: Compiled, where: String) raises -> List[Int]:
    """The numbers of the program `projection` (module note): each differential state moved, the others as they are."""
    var wide = 2 * len(s.symbols)
    var count = len(r.constraints)
    var cols = c.moving
    var first = List[Int]()
    for i in range(count):  # driver-loop: over the constraints
        var one = s.pool.replaced(r.constraints[i], c.given)
        var codes = s.pool.unknowns(one)
        for k in range(len(codes)):  # small-loop(a constraint's symbols)
            var known = False
            for j in range(cols):  # small-loop(the differential states)
                known = known or codes[k] == 2 * c.states[j]
            for j in range(len(c.args)):  # small-loop(the numbers of args)
                known = known or codes[k] == 2 * c.args[j]
            if not known:
                var names = s.names()
                raise Error("ValueError: " + where + ": the constraint '" + s.pool.text(one, names, s.time) + " == 0' holds " + names[codes[k] // 2]
                            + ", which the equations give in no closed form, so a state cannot be projected onto it: take index_reduction='dummy_derivatives'")
        first.append(one)
    var slopes = List[Int](length=count * cols, fill=-1)
    var rates = List[Int](length=wide, fill=-1)
    var unit = s.pool.number(1.0)
    for j in range(cols):  # driver-loop: over the states
        rates[2 * c.states[j]] = unit
        for i in range(count):  # driver-loop: over the constraints
            slopes[i * cols + j] = s.pool.moved(first[i], rates, -1)
        rates[2 * c.states[j]] = -1
    var at = List[Int](length=wide, fill=-1)  # each state as it is now
    for j in range(len(c.states)):  # small-loop(the numbers of y)
        at[2 * c.states[j]] = s.pool.symbol(c.states[j])
    var every = List[Bool](length=cols, fill=True)
    for _ in range(_PROJECTIONS):  # driver-loop: over the steps
        var g = List[Int]()
        var m = List[Int]()
        for i in range(count):  # driver-loop: over the constraints
            g.append(s.pool.replaced(first[i], at))
            for j in range(cols):  # small-loop(the states)
                m.append(s.pool.replaced(slopes[i * cols + j], at) if slopes[i * cols + j] >= 0 else -1)
        var a = _squares(s.pool, m, count, cols, every)
        var pivots = _eliminated(s.pool, a, g, count)
        var by = List[Int](length=count, fill=-1)
        for back in range(count):  # driver-loop: over the constraints, the last first
            var i = count - 1 - back
            if pivots[i] < 0:
                raise Error("ValueError: " + where + ": the constraints do not each move with a state, so no state can be projected onto them")
            var rest = g[i]
            for j in range(i + 1, count):  # small-loop(those behind)
                var part = s.pool.times(a[i * count + j], by[j])
                rest = s.pool.less(rest, part)
            by[i] = s.pool.made(_OPS_DIV, rest, pivots[i]) if rest >= 0 else -1
        var moved = List[Int]()
        for j in range(cols):  # driver-loop: over the states
            var step = -1
            for i in range(count):  # small-loop(the constraints)
                var part = s.pool.times(m[i * cols + j], by[i])
                step = s.pool.plus(step, part)
            moved.append(s.pool.less(at[2 * c.states[j]], step))
        for j in range(cols):  # small-loop(the states)
            at[2 * c.states[j]] = moved[j]
    var rows = List[Int]()
    for j in range(len(c.states)):  # small-loop(the numbers of y)
        rows.append(at[2 * c.states[j]])
    return rows^
