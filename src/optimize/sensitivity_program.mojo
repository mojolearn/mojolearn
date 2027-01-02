# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EQUATION OF A SOLUTION AND ITS SENSITIVITIES, AS A PROGRAM (integrate.forward_sensitivity). For dy/dt = f(t, y, q) of n values, and S the
derivative of y in K numbers (those of y0, then those of q; or one of the two),
    dS/dt = (df/dy) S + [0 | df/dq],        S(t0) = [I | 0]
(the variational equation: Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, section I.14). `sensitivity_record` writes the
program of (t, z, q), z = [y | S by rows] of N = n (1 + K) values, that answers dz/dt: one more program of the language, which integrate.solve_ivp's body
steps, controls and differentiates as any other.

A COLUMN of dS/dt is the product of f's Jacobian with (0, S_k, e_k). The product is the program optimize/record_slopes.mojo derives by the reverse pass
twice: its value is linear in a cotangent u, which is held at 0, and its slope in u is the product. Its nodes that do not read the direction are written
once for all K columns; those that do, once a column.

z is cut by slices, which are z's own words, and the answer put together by concatenations: O(n + K) constants. The columns are laid by rows, (K, n), so
that one lies together, and turned once. The program's nodes that read the direction are written K times, which is why N has a limit (SENSITIVITY_MOST).

THE NUMBERS FLOAT32 ROUNDED (lane w1467): a node's number that float32 does not hold, and a constant's, is carried with its word into every copy written here
(`_Joined.write`, `parameters`), behind the joined record's words as behind any record's (autograd/program_literals.mojo), so that an integration in
float64 reads 0.1 for the 0.1 of f in the solution's equation and in its derivative's. The float32 words are what they were.

CARE: host code over a small program's words, once a call or once a binding of the rule. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from optimize.record_slopes import ProgramNode, ProgramRecord, RecordSlopes
from usermodel.lower import UmRecord, um_record_asked

#: the most values of z: K <= N copies of a program's nodes are written and lowered on the host
comptime SENSITIVITY_MOST = 16384

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _DIV = 5
comptime _TRANSPOSE = 13
comptime _RESHAPE = 14
comptime _RESHAPE_N = 33
comptime _CONCAT = 39
comptime _NARROW = 40


struct _Joined(Movable):
    """A record under construction: its words apart, its float words and its parameters' numbers."""
    var r: ProgramRecord
    var floats: List[Float32]
    var params: List[Float32]

    def __init__(out self, base: UmRecord) raises:
        """The inputs and the parameters of `base`, and no node."""
        self.r = record_apart(base)
        self.r.nodes = List[ProgramNode]()
        self.floats = List[Float32]()
        self.params = _numbers(self.r, base.params)
        # (of the numbers float32 rounded, those of the parameters, which stand first: a node's come with it in `write`)
        var held = _constants_held(self.r.tail)
        var exact = List[Int64](capacity=1 + 2 * held)
        if held > 0:
            exact.append(Int64(held))
            for k in range(2 * held):  # small-loop(the parameters' float64 numbers)
                exact.append(self.r.tail[1 + k])
        self.r.tail = exact^

    def _exact(mut self, at: Int, bits: Int64):
        """Float word `at`, behind every one before it, was rounded from the float64 of these bits."""
        if len(self.r.tail) == 0:
            self.r.tail.append(Int64(0))
        self.r.tail[0] += Int64(1)
        self.r.tail.append(Int64(at))
        self.r.tail.append(bits)

    def node(mut self, code: Int, refs: List[Int], ints: List[Int]) -> Int:
        self.r.nodes.append(ProgramNode(code, refs.copy(), ints.copy(), 0))
        return len(self.r.inputs) + len(self.r.nodes) - 1

    def constant(mut self, rows: Int, cols: Int, ones: List[Int]) -> Int:
        """A matrix of 0 with 1 at the places `ones`, counted by rows."""
        var made = self.r.give_param([rows, cols])
        var base = len(self.params)
        self.params.resize(base + rows * cols, Float32(0))
        for k in range(len(ones)):  # small-loop(a small program's constants)
            self.params[base + ones[k]] = Float32(1)
        return made

    def numbers(mut self, dims: List[Int], values: List[Float32]) -> Int:
        """A constant of `dims` holding `values` (optimize/robust_program.mojo)."""
        var made = self.r.give_param(dims.copy())
        self.params.extend(values.copy())
        return made

    def times(mut self, a: Int, b: Int) -> Int:
        return self.node(_MATMUL, [a, b], List[Int]())

    def plus(mut self, a: Int, b: Int) -> Int:
        return b if a < 0 else self.node(_ADD, [a, b], List[Int]())

    def shaped(mut self, a: Int, rows: Int, cols: Int) -> Int:
        return self.node(_RESHAPE, [a], [rows, cols])

    def turned(mut self, a: Int) -> Int:
        return self.node(_TRANSPOSE, [a], List[Int]())

    def rows_of(mut self, a: Int, first: Int, count: Int) -> Int:
        """Rows first .. first + count - 1 of a matrix: its own words."""
        return self.node(_NARROW, [a], [0, 0, 2, first, count, 1])

    def stacked(mut self, parts: List[Int]) -> Int:
        """Matrices of as many columns below one another."""
        return parts[0] if len(parts) == 1 else self.node(_CONCAT, parts, [0])

    def parameters(mut self, source: ProgramRecord, params: List[Float32]) -> Int:
        """The parameters of `source` behind these; how many stood before."""
        var first = len(self.r.params)
        var before = len(self.params)
        for k in range(len(source.params)):  # small-loop(the program's parameters)
            self.r.params.append(source.params[k].copy())
            if self.r.version == 3:
                self.r.param_kinds.append(source.param_kinds[k])
        self.params.extend(_numbers(source, params))
        var held = _constants_held(source.tail)
        if held > 0:  # (number j of a program's constants has the index -1 - j: the later ones stand first)
            var exact = List[Int64](capacity=len(self.r.tail) + 2 * held + 1)
            exact.append(Int64(held) + (self.r.tail[0] if len(self.r.tail) > 0 else Int64(0)))
            for k in range(held):  # small-loop(the constants' float64 numbers)
                exact.append(source.tail[1 + 2 * k] - Int64(before))
                exact.append(source.tail[2 + 2 * k])
            for k in range(1, len(self.r.tail)):  # small-loop(those that stood here)
                exact.append(self.r.tail[k])
            self.r.tail = exact^
        return first

    def write(mut self, source: ProgramRecord, floats: List[Float32], first: Int, given: List[Int], wanted: List[Bool], mut at: List[Int]):
        """The nodes of `source` that are `wanted`, its inputs being the values `given` and its parameters those from `first` on. `at`: by node, where it
        stands here."""
        var words = 0
        var exact = 1 + 2 * _constants_held(source.tail)  # the next of the numbers float32 rounded, by float word
        for k in range(len(source.nodes)):  # driver-loop: over a small program's nodes
            if wanted[k]:
                var refs = List[Int]()
                for j in range(len(source.nodes[k].refs)):  # small-loop(a node's operands)
                    refs.append(_placed(source.nodes[k].refs[j], first, given, at))
                self.r.nodes.append(ProgramNode(source.nodes[k].code, refs^, source.nodes[k].ints.copy(), source.nodes[k].floats))
                for e in range(source.nodes[k].floats):  # small-loop(a node's float words)
                    while exact < len(source.tail) and Int(source.tail[exact]) < words + e:  # small-loop(those of the nodes left out)
                        exact += 2
                    if exact < len(source.tail) and Int(source.tail[exact]) == words + e:
                        var here = len(self.floats)
                        self._exact(here, source.tail[exact + 1])
                    self.floats.append(floats[words + e])
                at[k] = len(self.r.inputs) + len(self.r.nodes) - 1
            words += source.nodes[k].floats


def record_apart(record: UmRecord) raises -> ProgramRecord:
    """A record's words apart, and behind them (`ProgramRecord.tail`) the numbers float32 rounded also where the record holds them beside its words."""
    var made = ProgramRecord(record.ints)
    if len(made.tail) == 0:
        record.given.put(made.tail)
    return made^


def _constants_held(tail: List[Int64]) -> Int:
    """How many of the numbers float32 rounded (autograd/program_literals.mojo's words) are the parameters': their indices are below 0 and stand first."""
    var held = 0
    while 1 + 2 * held < len(tail) and tail[1 + 2 * held] < 0:  # small-loop(the constants' float64 numbers)
        held += 1
    return held


def _numbers(r: ProgramRecord, params: List[Float32]) -> List[Float32]:
    """The parameters' numbers alone: a program without parameters may come with a word that none has."""
    var count = 0
    for k in range(len(r.params)):  # small-loop(the program's parameters)
        count += _size(r.params[k])
    var kept = List[Float32](capacity=count)
    for k in range(min(count, len(params))):  # small-loop(their numbers)
        kept.append(params[k])
    return kept^


def _placed(rf: Int, first: Int, given: List[Int], at: List[Int]) -> Int:
    if rf < 0:
        return rf - first
    return given[rf] if rf < len(given) else at[rf - len(given)]


def _shape_ints(dims: List[Int]) -> List[Int]:
    """The words of a reshape to `dims`; to one number of no axis, a vector of one."""
    var ints: List[Int] = [0]
    if len(dims) == 0:
        ints.append(1)
    for k in range(len(dims)):  # small-loop(a shape's axes)
        ints.append(dims[k])
    return ints^


def _size(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(a shape's axes)
        n *= dims[k]
    return n


def _apart(mut made: _Joined, dims: List[Int], n: Int, columns: Int, mut state: Int, mut slopes: Int):
    """z, input 1, apart: y in the shape `dims`, in which a program takes it, and S as (n, K)."""
    var line = made.shaped(1, n * (1 + columns), 1)
    state = made.node(_RESHAPE_N, [made.rows_of(line, 0, n)], _shape_ints(dims))
    slopes = made.shaped(made.rows_of(line, n, n * columns), n, columns)


def _directions(mut made: _Joined, slopes: Int, n: Int, numbers: Int, columns: Int, of_y0: Bool, of_args: Bool) -> List[Int]:
    """(0, S_k, e_k) for each of the K numbers, a column of a program's 1 + n + `numbers` numbers each: the time's 0, a column of S (n, K), and of
    args' numbers 0 but for the one it is the derivative in. That part is a piece of one line, [0 .. 0 1 0 .. 0], that has the 1 in its middle."""
    var by_column = made.turned(slopes)  # (K, n)
    var middle: List[Int] = [1 + numbers]
    var line = made.constant(2 * numbers + 2, 1, middle)
    var still_time = made.rows_of(line, 0, 1)
    var ways = List[Int]()
    for k in range(columns):  # driver-loop: over the numbers the solution is differentiated in (program building)
        var along: List[Int] = [still_time]
        along.append(made.shaped(made.rows_of(by_column, k, 1), n, 1))
        if numbers > 0:
            var of_number = k - (n if of_y0 else 0)
            var own = of_number >= 0 and of_args and of_number < numbers  # (a column of args; those of y0 and of t0 have no part of df/dq)
            along.append(made.rows_of(line, 1 + numbers - of_number if own else 0, numbers))
        ways.append(made.stacked(along))
    return ways^


def _value_moved(mut made: _Joined, slope: Int, slopes: Int, n: Int, numbers: Int, columns: Int, of_y0: Bool, of_args: Bool, of_t0: Bool) -> Int:
    """g_y S + [0 | g_q] as (1, K), `slope` the gradient [g_t | g_y | g_q] of one value g as a column. The columns of y0, and of t0, have no part of
    g_q: g reads those numbers through y alone."""
    var moved = made.times(made.shaped(made.rows_of(slope, 1, n), 1, n), slopes)
    if not of_args or numbers == 0:
        return moved
    var own = List[Int]()
    if of_y0:
        own.append(made.constant(n, 1, List[Int]()))
    own.append(made.rows_of(slope, 1 + n, numbers))
    if of_t0:
        own.append(made.constant(1, 1, List[Int]()))
    return made.plus(moved, made.shaped(made.stacked(own), 1, columns))


struct ProductNodes(Movable):
    """(d p / d its numbers) v OF A PROGRAM p, AS NODES OF A RECORD UNDER CONSTRUCTION, for one direction v after another (module note A COLUMN): the nodes
    that read no direction are written once (`lay`), the others once a direction (`along`). Out of `sensitivity_record` when the reset of the
    joined equation (optimize/hybrid_program.mojo) became its second user."""
    var d: ProgramRecord
    var floats: List[Float32]
    var params: List[Float32]
    var numbers: Int  # p takes so many, over all its inputs
    var values: Int   # and answers so many
    var inputs: Int
    var first: Int
    var given: List[Int]
    var turning: List[Bool]
    var place: List[Int]

    def __init__(out self, base: UmRecord) raises:
        var slopes = RecordSlopes(base)
        self.numbers = slopes.numbers
        self.values = slopes.values
        var pulled = slopes.weighed(0, self.numbers)  # (p's inputs, u)
        var product = RecordSlopes(pulled).weighed(self.numbers, self.values)  # (p's inputs, u, v): (dp / d numbers) v
        self.d = ProgramRecord(product.ints)
        self.floats = product.floats.copy()
        self.params = product.params.copy()
        self.inputs = len(self.d.inputs) - 2
        self.first = 0
        self.given = List[Int]()
        self.turning = List[Bool]()
        self.place = List[Int]()

    def lay(mut self, mut made: _Joined, given: List[Int]):
        """What no direction moves, p's inputs being the values `given`."""
        self.first = made.parameters(self.d, self.params)
        self.given = given.copy()
        self.turning = List[Bool](length=len(self.d.nodes), fill=False)
        var still = List[Bool](length=len(self.d.nodes), fill=True)
        for k in range(len(self.d.nodes)):  # driver-loop: over a small program's nodes
            for j in range(len(self.d.nodes[k].refs)):  # small-loop(a node's operands)
                var rf = self.d.nodes[k].refs[j]
                if rf == self.inputs + 1 or (rf >= self.inputs + 2 and self.turning[rf - self.inputs - 2]):
                    self.turning[k] = True
            still[k] = not self.turning[k]
        var zeros = made.constant(1, self.values, List[Int]())
        self.given.append(made.node(_RESHAPE_N, [zeros], _shape_ints(self.d.inputs[self.inputs])))
        self.given.append(0)
        self.place = List[Int](length=len(self.d.nodes), fill=0)
        made.write(self.d, self.floats, self.first, self.given, still, self.place)

    def along(mut self, mut made: _Joined, v: Int) -> Int:
        """The product with `v`, p's numbers in a row or a column: p's count of values, in the shape the derived program answers."""
        self.given[self.inputs + 1] = made.node(_RESHAPE_N, [v], _shape_ints(self.d.inputs[self.inputs + 1]))
        made.write(self.d, self.floats, self.first, self.given, self.turning, self.place)
        return _placed(self.d.answer, self.first, self.given, self.place)


def sensitivity_record(record: UmRecord, n: Int, numbers: Int, of_y0: Bool, of_args: Bool, where: String, of_t0: Bool = False,
                       answers: Int = 0) raises -> UmRecord:
    """The program of z (module note) of the program `record` of t, n states and `numbers` numbers of args; refused in words where it is another.
    of_t0 (lane w1419): one more column behind the others, the derivative in the time the solution starts at. It obeys dS/dt = (df/dy) S as a
    column of y0 does, with nothing of df/dq; what differs is its start, -f(t0, y0), which the caller lays (optimize/sensitivity_entry.mojo).
    answers: 0, or how many numbers h a program answers that is no right-hand side but what is observed of a state: the record then answers
    [h | dh by rows], dh = (dh/dy) S + [0 | dh/dq], by the same columns (optimize/shooting_cells.mojo WHAT IS OBSERVED)."""
    var of = String("fun") if answers == 0 else String("observe")
    var q = n if answers == 0 else answers
    if um_record_asked(record.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of " + of + " calls functions of the library, and its sensitivity equation is no "
                    + "program then; take the gradient of integrate.solve_ivp in a recording mojolearn.ops Session")
    var f = record_apart(record)
    var inputs = len(f.inputs)
    var rest = 0
    for k in range(2, inputs):  # small-loop(the program's inputs)
        rest += _size(f.inputs[k])
    if inputs < 2 or _size(f.inputs[0]) != 1 or _size(f.inputs[1]) != n or rest != numbers:
        raise Error("ValueError: " + where + ": the program of " + of + " takes t (one value), y (the " + String(n) + " values of y0) and then the "
                    + String(numbers) + " numbers of args; it takes other counts")
    if _size(f.answer_dims) != q:
        raise Error("ValueError: " + where + ": the program of fun answers " + String(_size(f.answer_dims)) + " values; dy/dt has the "
                    + String(n) + " of y0")
    var columns = (n if of_y0 else 0) + (numbers if of_args else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    if wide > SENSITIVITY_MOST:
        raise Error("ValueError: " + where + ": " + String(n) + " states and their derivatives in " + String(columns) + " numbers are " + String(wide)
                    + " values; the limit is " + String(SENSITIVITY_MOST) + ". For a loss of few values take the gradient of integrate.solve_ivp, "
                    + "which integrates one adjoint")
    var tall = q * (1 + columns)  # the values it answers
    if tall > SENSITIVITY_MOST:
        raise Error("ValueError: " + where + ": " + String(q) + " numbers observed and their derivatives in " + String(columns) + " numbers are "
                    + String(tall) + " values; the limit is " + String(SENSITIVITY_MOST))
    var product = ProductNodes(record)
    var made = _Joined(record)
    made.r.inputs[1] = [wide]
    var state = 0
    var slopes = 0
    _apart(made, f.inputs[1], n, columns, state, slopes)
    # f itself
    var given = List[Int]()
    for k in range(inputs):  # small-loop(the program's inputs)
        given.append(k)
    given[1] = state
    var at = List[Int](length=len(f.nodes), fill=0)
    made.write(f, record.floats, 0, given, List[Bool](length=len(f.nodes), fill=True), at)
    var rate = made.shaped(_placed(f.answer, 0, given, at), q, 1)
    # the product: what does not read the direction once, the rest a column
    product.lay(made, given)
    var ways = _directions(made, slopes, n, numbers, columns, of_y0, of_args)
    var parts = List[Int]()
    for k in range(columns):  # driver-loop: over the numbers the solution is differentiated in (program building)
        var moved = product.along(made, ways[k])
        parts.append(made.shaped(moved, 1, q))
    var behind = made.shaped(made.turned(made.stacked(parts)), q * columns, 1)
    var total: List[Int] = [rate, behind]
    made.r.answer = made.node(_RESHAPE_N, [made.stacked(total)], [0, tall])
    made.r.answer_dims = [tall]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())


# ================================================================================================ the events


def event_values(record: UmRecord, n: Int, numbers: Int, where: String) raises -> Int:
    """How many events the program `record` of t, n states and `numbers` numbers of args has; refused in words where it is another."""
    if um_record_asked(record.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of events calls functions of the library, and the derivative of an event's time is no program "
                    + "then; take the gradient of integrate.solve_ivp's t_events in a recording mojolearn.ops Session")
    var g = ProgramRecord(record.ints)
    var rest = 0
    for k in range(2, len(g.inputs)):  # small-loop(the program's inputs)
        rest += _size(g.inputs[k])
    if len(g.inputs) < 2 or _size(g.inputs[0]) != 1 or _size(g.inputs[1]) != n or rest != numbers:
        raise Error("ValueError: " + where + ": the program of events takes what fun's takes: t (one value), y (the " + String(n)
                    + " values of y0) and then the " + String(numbers) + " numbers of args; it takes other counts")
    return _size(g.answer_dims)


def event_record(record: UmRecord, n: Int, columns: Int) raises -> UmRecord:
    """The events' program of (t, z, q), the one `record` of (t, y, q) at z's first n values."""
    var g = record_apart(record)
    var made = _Joined(record)
    made.r.inputs[1] = [n * (1 + columns)]
    var state = 0
    var slopes = 0
    _apart(made, g.inputs[1], n, columns, state, slopes)
    var given = List[Int]()
    for k in range(len(g.inputs)):  # small-loop(the program's inputs)
        given.append(k)
    given[1] = state
    var at = List[Int](length=len(g.nodes), fill=0)
    made.write(g, record.floats, 0, given, List[Bool](length=len(g.nodes), fill=True), at)
    var ne = _size(g.answer_dims)
    made.r.answer = made.node(_RESHAPE_N, [_placed(g.answer, 0, given, at)], [0, ne])
    made.r.answer_dims = [ne]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())


def _numbers_given(mut made: _Joined, source: ProgramRecord, numbers: Int) -> List[Int]:
    """The inputs of `source`, a program of (t, y, q's parts), out of this one's (t, z, q): t, a place for y, then q's numbers in its shapes."""
    var given: List[Int] = [0, 0]
    given[0] = made.node(_RESHAPE_N, [0], _shape_ints(source.inputs[0]))
    var first = 0
    var line = -1
    for k in range(2, len(source.inputs)):  # small-loop(the program's inputs)
        if line < 0:
            line = made.shaped(2, numbers, 1)
        var size = _size(source.inputs[k])
        given.append(made.node(_RESHAPE_N, [made.rows_of(line, first, size)], _shape_ints(source.inputs[k])))
        first += size
    return given^


def event_slopes_record(record: UmRecord, events: UmRecord, n: Int, numbers: Int, of_y0: Bool, of_args: Bool, where: String,
                        of_t0: Bool = False) raises -> UmRecord:
    """THE DERIVATIVE OF AN EVENT'S TIME, as a program of (t, z, q) at the event, `record` f's program and `events` g's. g(t_e, y(t_e), q) = 0 holds as the K
    numbers p move, so by the implicit function theorem

        d t_e / dp = - (g_y S + [0 | g_q]) / (g_t + g_y f),        d y(t_e) / dp = S + f d t_e / dp

    It answers K numbers of the first and n K of the second, event by event. Where g only touches 0 the divisor is 0 and no derivative is a number.
    of_t0: the column of the time the solution starts at, the last; g does not read that time, so its g_q part is 0 as a column of y0's is."""
    var f = record_apart(record)
    var g = ProgramRecord(events.ints)
    var ne = _size(g.answer_dims)
    var columns = (n if of_y0 else 0) + (numbers if of_args else 0) + (1 if of_t0 else 0)
    var each = columns * (1 + n)
    var total = ne * each
    if total > SENSITIVITY_MOST:
        raise Error("ValueError: " + where + ": the derivatives of " + String(ne) + " events' times and states in " + String(columns) + " numbers are "
                    + String(total) + " values; the limit is " + String(SENSITIVITY_MOST))
    var made = _Joined(record)
    made.r.inputs = List[List[Int]]()
    made.r.inputs.append([1])
    made.r.inputs.append([n * (1 + columns)])
    if numbers > 0:
        made.r.inputs.append([numbers])
    if made.r.version != 1:
        made.r.kinds = List[Int](length=len(made.r.inputs), fill=0)
    # f, as a column
    var of_f = _numbers_given(made, f, numbers)
    var state = 0
    var slopes = 0
    _apart(made, f.inputs[1], n, columns, state, slopes)
    of_f[1] = state
    var at = List[Int](length=len(f.nodes), fill=0)
    made.write(f, record.floats, 0, of_f, List[Bool](length=len(f.nodes), fill=True), at)
    var rate = made.shaped(_placed(f.answer, 0, of_f, at), n, 1)
    var all = 1 + n + numbers
    var of_g = _numbers_given(made, g, numbers)
    of_g[1] = made.node(_RESHAPE_N, [state], _shape_ints(g.inputs[1]))
    var turned: List[Float32] = [Float32(-1)]
    var less = made.numbers([1, 1], turned)
    var derived = RecordSlopes(events)
    var parts = List[Int]()
    for e in range(ne):  # driver-loop: over the events (program building)
        var row = derived.derived(e, 0, all, False, False)
        var d = ProgramRecord(row.ints)
        var direction = made.parameters(d, row.params)
        var place = List[Int](length=len(d.nodes), fill=0)
        made.write(d, row.floats, direction, of_g, List[Bool](length=len(d.nodes), fill=True), place)
        var slope = made.shaped(_placed(d.answer, direction, of_g, place), all, 1)  # [g_t | g_y | g_q]
        var by_y = made.shaped(made.rows_of(slope, 1, n), 1, n)
        var moved = _value_moved(made, slope, slopes, n, numbers, columns, of_y0, of_args, of_t0)
        var speed = made.plus(made.rows_of(slope, 0, 1), made.times(by_y, rate))
        var time = made.times(less, made.node(_DIV, [moved, speed], List[Int]()))  # (1, K)
        var whole = made.plus(slopes, made.times(rate, time))  # (n, K)
        parts.append(made.shaped(time, columns, 1))
        parts.append(made.shaped(whole, n * columns, 1))
    made.r.answer = made.node(_RESHAPE_N, [made.stacked(parts)], [0, total])
    made.r.answer_dims = [total]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())
