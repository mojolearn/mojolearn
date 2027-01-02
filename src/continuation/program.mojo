# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROGRAMS OF A CALL, made once from fun's record, a program f(t, y, args) as integrate.solve_ivp takes it; t is 0 wherever it is read.

  f             itself, in float64 (usermodel/lower.mojo `um_widen_plan`)
  the product   P(t, y, args, w, v) = (df / d(t, y, args)) v, by the reverse pass twice (optimize/record_slopes.mojo, as
                optimize/sensitivity_program.mojo takes it): linear in w, which is 0. A tangent of it along a second vector is f'' of the two, and its
                own pullback along a third gives f''' of three: no derivative beyond the program's own transforms is written here
  the orbit     z = (u, T, args), dz/ds = (T f(0, u, args), 0, 0) over s from 0 to 1: each orbit of a batch has its own period and its own numbers
                in its start, and the derivative of z(1) in z(0) holds the monodromy matrix and the slopes in the period and in the parameters
  the state's   f(y, args), without t: what sparse.linalg.operator_jacobian takes

Host code over a small program's words, once a call. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from optimize.fn_shared import opt_objective_record
from optimize.program_work import program_work
from optimize.record_slopes import REC_MUL, REC_RESHAPE_N, ProgramRecord, RecordSlopes, record_arranged, record_count
from optimize.sensitivity_program import SENSITIVITY_MOST, _Joined, _placed, _shape_ints
from usermodel.lower import UmRecord, um_plan_header, um_record_asked, um_widen_plan
from usermodel.words import UH_SLOTS


struct ContinuedProgram(Movable):
    """fun's program, and its derived plans behind it in one list of words."""
    var record: UmRecord
    var n: Int
    var k: Int
    var words: List[UInt64]
    var slots: Int
    var work: Int
    #: where the product's plan begins in `words`, its slots and its work; 0: not made
    var product_at: Int
    var product_slots: Int
    var product_work: Int

    def __init__(out self, fun: Int, n: Int, k: Int, where: String) raises:
        """The program of the UserObjective `fun` of n states and k numbers of args; refused in words where it is another."""
        if fun == 0:
            raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t, y "
                        + "and args that answers dy/dt")
        self.record = opt_objective_record(fun, where, String("fun must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
        if um_record_asked(self.record.ints, where).asks:
            raise Error("ValueError: " + where + ": the program of fun calls functions of the library, and the derivatives a branch is followed by are no "
                        + "programs then; write the equation in operations of the session")
        var f = ProgramRecord(self.record.ints)
        var rest = 0
        for j in range(2, len(f.inputs)):  # small-loop(the program's inputs)
            rest += record_count(f.inputs[j])
        if len(f.inputs) < 2 or record_count(f.inputs[0]) != 1 or record_count(f.inputs[1]) != n or rest != k:
            raise Error("ValueError: " + where + ": the program of fun takes t (one value), y (the " + String(n) + " values of y0) and then the "
                        + String(k) + " numbers of args; it takes other counts")
        if record_count(f.answer_dims) != n:
            raise Error("ValueError: " + where + ": the program of fun answers " + String(record_count(f.answer_dims)) + " values; dy/dt has the "
                        + String(n) + " of y0")
        self.n = n
        self.k = k
        var wide = ProgramLiterals()
        var plan = self.record.lowered(List[Int](), wide)
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.work = program_work(plan)
        self.words = um_widen_plan(plan, wide)
        self.product_at = 0
        self.product_slots = 0
        self.product_work = 0

    def derive(mut self) raises:
        """The product's plan, where a call reads second derivatives."""
        if self.product_at != 0:
            return
        var all = 1 + self.n + self.k
        var pulled = RecordSlopes(self.record).weighed(0, all)
        var product = RecordSlopes(pulled).weighed(all, self.n)
        var wide = ProgramLiterals()
        var plan = product.lowered(List[Int](), wide)
        self.product_at = len(self.words)
        self.product_slots = um_plan_header(plan, UH_SLOTS)
        self.product_work = program_work(plan)
        self.words.extend(um_widen_plan(plan, wide))


def state_record(record: UmRecord) raises -> UmRecord:
    """f(y, args): t stands at 0."""
    var order = List[Int]()
    for j in range(1, len(ProgramRecord(record.ints).inputs)):  # small-loop(the program's inputs)
        order.append(j)
    return record_arranged(record, order, 0)


def orbit_record(record: UmRecord, n: Int, k: Int, where: String) raises -> UmRecord:
    """The orbit's program of (s, z) (module note)."""
    var m = n + 1 + k
    if m * (1 + m) > SENSITIVITY_MOST:
        raise Error("ValueError: " + where + ": kind 'periodic_orbit' integrates the derivatives of " + String(m) + " numbers (the states, the period and "
                    + "args) beside them, " + String(m * (1 + m)) + " values; the limit is " + String(SENSITIVITY_MOST))
    var f = ProgramRecord(record.ints)
    var made = _Joined(record)
    made.r.inputs = List[List[Int]]()
    made.r.inputs.append([1])
    made.r.inputs.append([m])
    if made.r.version != 1:
        made.r.kinds = List[Int](length=2, fill=0)
    var line = made.shaped(1, 1, m)
    var state_ones = List[Int]()
    for i in range(n):  # small-loop(the states)
        state_ones.append(i * n + i)
    var still = List[Float32](length=1, fill=Float32(0))
    var given = List[Int]()
    given.append(made.numbers(f.inputs[0].copy(), still))
    var state = made.times(line, made.constant(m, n, state_ones))
    given.append(made.node(REC_RESHAPE_N, [state], _shape_ints(f.inputs[1])))
    var first = n + 1
    for j in range(2, len(f.inputs)):  # small-loop(the program's inputs)
        var size = record_count(f.inputs[j])
        var ones = List[Int]()
        for e in range(size):  # small-loop(one input's numbers)
            ones.append((first + e) * size + e)
        var part = made.times(line, made.constant(m, size, ones))
        given.append(made.node(REC_RESHAPE_N, [part], _shape_ints(f.inputs[j])))
        first += size
    var at = List[Int](length=len(f.nodes), fill=0)
    made.write(f, record.floats, 0, given, List[Bool](length=len(f.nodes), fill=True), at)
    var rate = made.shaped(_placed(f.answer, 0, given, at), 1, n)
    var own: List[Int] = [n]
    var period = made.times(line, made.constant(m, 1, own))
    var scaled = made.node(REC_MUL, [rate, period], List[Int]())
    var back = List[Int]()
    for i in range(n):  # small-loop(the states)
        back.append(i * m + i)
    var whole = made.times(scaled, made.constant(n, m, back))
    made.r.answer = made.node(REC_RESHAPE_N, [whole], [0, m])
    made.r.answer_dims = [m]
    return UmRecord(made.r.words(), made.floats.copy(), made.params.copy(), ProgramLiterals(), record.what.copy())
