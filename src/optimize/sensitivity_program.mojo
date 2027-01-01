# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EQUATION OF A SOLUTION AND ITS SENSITIVITIES, AS A PROGRAM (integrate.forward_sensitivity). For dy/dt = f(t, y, q) of n values, and S the
derivative of y in K numbers (those of y0, then those of q; or one of the two),
    dS/dt = (df/dy) S + [0 | df/dq],        S(t0) = [I | 0]
(the variational equation: Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, section I.14). `sensitivity_record` writes the
program of (t, z, q), z = [y | S by rows] of N = n (1 + K) values, that answers dz/dt: one more program of the language, which integrate.solve_ivp's body
steps, controls and differentiates as any other.

A COLUMN of dS/dt is the product of f's Jacobian with (0, S_k, e_k). The product is the program optimize/program_slopes.mojo derives by the reverse pass
twice: its value is linear in a cotangent u, which is held at 0, and its slope in u is the product. Its nodes that do not read the direction are written
once for all K columns; those that do, once a column.

z is cut, and the answer put together, by products with constant matrices of 0 and 1, N^2 and N n K words of them: the language has no indexing. That is
why N has a limit (SENSITIVITY_MOST).

CARE: host code over a small program's words, once a call or once a binding of the rule. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from optimize.program_slopes import ProgramNode, ProgramRecord, ProgramSlopes, program_loaded, program_words
from usermodel.lower import UmRecord, um_record_asked

#: the most values of z: 4 N^2 bytes of constants a program
comptime SENSITIVITY_MOST = 1024

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _RESHAPE = 14
comptime _RESHAPE_N = 33


struct _Joined(Movable):
    """A record under construction: its words apart, its float words and its parameters' numbers."""
    var r: ProgramRecord
    var floats: List[Float32]
    var params: List[Float32]

    def __init__(out self, base: UmRecord) raises:
        """The inputs and the parameters of `base`, and no node."""
        self.r = ProgramRecord(base.ints)
        self.r.nodes = List[ProgramNode]()
        self.r.tail = List[Int64]()
        self.floats = List[Float32]()
        self.params = _numbers(self.r, base.params)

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

    def parameters(mut self, source: ProgramRecord, params: List[Float32]) -> Int:
        """The parameters of `source` behind these; how many stood before."""
        var first = len(self.r.params)
        for k in range(len(source.params)):  # small-loop(the program's parameters)
            self.r.params.append(source.params[k].copy())
            if self.r.version == 3:
                self.r.param_kinds.append(source.param_kinds[k])
        self.params.extend(_numbers(source, params))
        return first

    def write(mut self, source: ProgramRecord, floats: List[Float32], first: Int, given: List[Int], wanted: List[Bool], mut at: List[Int]):
        """The nodes of `source` that are `wanted`, its inputs being the values `given` and its parameters those from `first` on. `at`: by node, where it
        stands here."""
        var words = 0
        for k in range(len(source.nodes)):  # driver-loop: over a small program's nodes
            if wanted[k]:
                var refs = List[Int]()
                for j in range(len(source.nodes[k].refs)):  # small-loop(a node's operands)
                    refs.append(_placed(source.nodes[k].refs[j], first, given, at))
                self.r.nodes.append(ProgramNode(source.nodes[k].code, refs^, source.nodes[k].ints.copy(), source.nodes[k].floats))
                for e in range(source.nodes[k].floats):  # small-loop(a node's float words)
                    self.floats.append(floats[words + e])
                at[k] = len(self.r.inputs) + len(self.r.nodes) - 1
            words += source.nodes[k].floats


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
    """The words of a reshape to `dims`."""
    var ints: List[Int] = [0]
    for k in range(len(dims)):  # small-loop(a shape's axes)
        ints.append(dims[k])
    return ints^


def _size(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(a shape's axes)
        n *= dims[k]
    return n


def sensitivity_record(record: UmRecord, n: Int, numbers: Int, of_y0: Bool, of_args: Bool, where: String) raises -> UmRecord:
    """The program of z (module note) of the program `record` of t, n states and `numbers` numbers of args; refused in words where it is another."""
    if um_record_asked(record.ints, where).asks:
        raise Error("ValueError: " + where + ": the program of fun calls functions of the library, and its sensitivity equation is no program "
                    + "then; take the gradient of integrate.solve_ivp in a recording mojolearn.ops Session")
    var f = ProgramRecord(record.ints)
    var inputs = len(f.inputs)
    var rest = 0
    for k in range(2, inputs):  # small-loop(the program's inputs)
        rest += _size(f.inputs[k])
    if inputs < 2 or _size(f.inputs[0]) != 1 or _size(f.inputs[1]) != n or rest != numbers:
        raise Error("ValueError: " + where + ": the program of fun takes t (one value), y (the " + String(n) + " values of y0) and then the "
                    + String(numbers) + " numbers of args; it takes other counts")
    if _size(f.answer_dims) != n:
        raise Error("ValueError: " + where + ": the program of fun answers " + String(_size(f.answer_dims)) + " values; dy/dt has the "
                    + String(n) + " of y0")
    var columns = (n if of_y0 else 0) + (numbers if of_args else 0)
    var wide = n * (1 + columns)
    if wide > SENSITIVITY_MOST:
        raise Error("ValueError: " + where + ": " + String(n) + " states and their derivatives in " + String(columns) + " numbers are " + String(wide)
                    + " values; the limit is " + String(SENSITIVITY_MOST) + ". For a loss of few values take the gradient of integrate.solve_ivp, "
                    + "which integrates one adjoint")
    var all = 1 + n + numbers  # the numbers the program takes
    var pulled = ProgramSlopes(program_words(record)).slopes_weighed(0, all)  # (its inputs, u)
    var product = program_loaded(ProgramSlopes(pulled).slopes_weighed(all, n))  # (its inputs, u, v): (df / d numbers) v
    var d = ProgramRecord(product.ints)
    var made = _Joined(record)
    var direction = made.parameters(d, product.params)
    made.r.inputs[1] = [wide]
    # z apart: y in the shape the program takes it, S as (n, K)
    var line = made.shaped(1, 1, wide)
    var first_ones = List[Int]()
    var rest_ones = List[Int]()
    var back_first = List[Int]()
    var back_rest = List[Int]()
    for i in range(n):  # small-loop(the states)
        first_ones.append(i * n + i)
        back_first.append(i * wide + i)
    for e in range(n * columns):  # small-loop(the sensitivities)
        rest_ones.append((n + e) * n * columns + e)
        back_rest.append(e * wide + n + e)
    var state = made.times(line, made.constant(wide, n, first_ones))
    state = made.node(_RESHAPE_N, [state], _shape_ints(f.inputs[1]))
    var slopes = made.shaped(made.times(line, made.constant(wide, n * columns, rest_ones)), n, columns)
    # f itself
    var given = List[Int]()
    for k in range(inputs):  # small-loop(the program's inputs)
        given.append(k)
    given[1] = state
    var at = List[Int](length=len(f.nodes), fill=0)
    made.write(f, record.floats, 0, given, List[Bool](length=len(f.nodes), fill=True), at)
    var whole = made.times(made.shaped(_placed(f.answer, 0, given, at), 1, n), made.constant(n, wide, back_first))
    # the product: what does not read the direction once, the rest a column
    var turning = List[Bool](length=len(d.nodes), fill=False)
    var still = List[Bool](length=len(d.nodes), fill=True)
    for k in range(len(d.nodes)):  # driver-loop: over a small program's nodes
        for j in range(len(d.nodes[k].refs)):  # small-loop(a node's operands)
            var rf = d.nodes[k].refs[j]
            if rf == inputs + 1 or (rf >= inputs + 2 and turning[rf - inputs - 2]):
                turning[k] = True
        still[k] = not turning[k]
    given.append(made.constant(1, n, List[Int]()))
    given[inputs] = made.node(_RESHAPE_N, [given[inputs]], _shape_ints(d.inputs[inputs]))
    given.append(0)
    var place = List[Int](length=len(d.nodes), fill=0)
    made.write(d, product.floats, direction, given, still, place)
    var state_ones = List[Int]()
    for i in range(n):  # small-loop(the states)
        state_ones.append(i * all + 1 + i)
    var lay = made.constant(n, all, state_ones)
    var gathered = -1
    for k in range(columns):  # driver-loop: over the numbers the solution is differentiated in (program building)
        var column: List[Int] = [k]
        var along = made.times(made.shaped(made.times(slopes, made.constant(columns, 1, column)), 1, n), lay)
        var of_number = k - (n if of_y0 else 0)
        if of_number >= 0:
            var number: List[Int] = [1 + n + of_number]
            along = made.plus(along, made.constant(1, all, number))
        given[inputs + 1] = made.node(_RESHAPE_N, [along], _shape_ints(d.inputs[inputs + 1]))
        made.write(d, product.floats, direction, given, turning, place)
        var part = made.times(made.shaped(_placed(d.answer, direction, given, place), n, 1), made.constant(1, columns, column))
        gathered = made.plus(gathered, part)
    var behind = made.times(made.shaped(gathered, 1, n * columns), made.constant(n * columns, wide, back_rest))
    var total = made.plus(whole, behind)
    made.r.answer = made.node(_RESHAPE_N, [total], [0, wide])
    made.r.answer_dims = [wide]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())
