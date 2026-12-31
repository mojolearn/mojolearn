# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF AN INTEGRATION WHOSE PROGRAMS CALL THE LIBRARY (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): the host side of optimize/asked_step_cells.mojo.

  AskedSteps    what the admission keeps of such a call: its programs (optimize/asked_programs.mojo `AskedProgram`), the
                numbers of args, the order of t and y in their inputs
  StepTapes     the states' tapes, and the replay that answers a state's report: every stepper's
  asked_ivp     one call of the family table's operation 6 in rounds (solve_ivp, odeint, the solver classes and ode, which
                all run it): the operation run with the tapes behind the float block; each state that asked, its program
                replayed at its point; the answer one more row; again, until none asks. Then the operation's answers are
                the ones the single call gives, at the addresses it gives them. (sde/asked_run.mojo: sdeint's rounds)

WHAT A ROUND COSTS: one run of the operation (its float block and the tapes up, one launch, the states' ints down) and one
replay a state that asked. A run begins at the state's last accepted step, whose workspace is kept beside the running one, so
a round reads again at most the evaluations of ONE step that were answered before the pending one:
    RK23, RK45, DOP853   the stages of a trial, 3, 6 or 12, times the trials of the step so far (a rejected trial is
                         inside the step), and DOP853's 3 more for its interpolant
    BDF, LSODA, VODE     the Newton (or corrector) iterations of the step's trials, and its Jacobian
    Radau                3 an iteration, the same
    events               one a step's end, and where one crossed Brent's evaluations inside the step (at most 100 each)
A tape holds one step's rows and starts again with the next.

HOST WORDS: the pending point comes home with the ints the host reads after every launch, the answers go up with the call's
float block. No arithmetic of the integration or of a program runs here.

CARE: once a call of the operation: the sessions. Once a round: one copy of the call's float block. State: none (the sessions
are closed on every path). UNSAFE MEMORY OPERATIONS: the states' ints are read at the address the operation wrote them to."""
from checks.numerics import _nd_nan
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from optimize.asked_programs import AskedProgram, AskedRuns, asked_plan
from optimize.asked_step_cells import (
    SR_KIND, SR_POINT, SR_ROW, SR_STATE, STEP_ASK_JAC, STEP_ASK_KINDS, STEP_DIVERGED, STEP_PENDING, step_report_ints,
    step_row_words,
)
from optimize.words import (
    IV_ASKS, IV_ASK_ROOM, IV_ASK_STRIDE, IV_COUNT, IV_FLOATS, IV_N, IV_RESUME, IV_RESUME_ROUND, OPT_OP_IVP,
)
from usermodel.arith import int_word

#: the most rounds of one call of the operation: an integration ends by its own span and steps; one that passes this is
#: refused in words, never left running
comptime ASKED_STEP_ROUNDS = 1 << 24
comptime _Report = MutPointer[Int32, MutUntrackedOrigin]


struct AskedSteps(Movable):
    """The programs of an integration that calls the library (module note); `on` False: every other call, which reads
    nothing else of this."""

    var on: Bool
    var where: String
    var t_last: Bool
    #: by STEP_ASK_*: the program's path ("": the call has none), its output's words
    var paths: List[String]
    var outputs: List[Int]
    #: by STEP_ASK_*: the words of every input of the program, where a point holds them all in its order (a delay
    #: equation's, whose args are a trajectory's own: dde/field.mojo); 0: a point is (t, y), and args are the call's
    var whole: List[Int]
    var args: List[Float32]
    var jac_args: List[Float32]

    def __init__(out self):
        self.on = False
        self.where = String("")
        self.t_last = False
        self.paths = List[String](length=STEP_ASK_KINDS, fill=String(""))
        self.outputs = List[Int](length=STEP_ASK_KINDS, fill=0)
        self.whole = List[Int](length=STEP_ASK_KINDS, fill=0)
        self.args = List[Float32]()
        self.jac_args = List[Float32]()

    def admit(mut self, kind: Int, handle: Int, name: String, n: Int, nargs: Int, numbers: String) raises -> List[Float32]:
        """The program given as `name`, for the asks of `kind`: its inputs checked as optimize/stepper_call.mojo
        `stepper_program` checks a plan's; the header that stands in its plan's place (`asked_plan`)."""
        var program = AskedProgram(handle, name, self.where)
        var t_at = 1 if self.t_last else 0
        if len(program.inputs) < 2 or program.inputs[t_at] != 1:
            raise Error("ValueError: " + self.where + ": the program of " + name + " takes "
                        + ("y as its first input, t (one value)" if self.t_last else "t (one value) as its first input, y")
                        + " as its second and args as the others")
        if program.inputs[1 - t_at] != n:
            raise Error("ValueError: " + self.where + ": y0 holds " + String(n) + " values; the input y of the program of "
                        + name + " holds " + String(program.inputs[1 - t_at]))
        var rest = program.words() - 1 - n
        if rest != nargs:
            raise Error("ValueError: " + self.where + ": " + numbers + " holds " + String(nargs) + " numbers; the program of "
                        + name + " takes " + String(rest) + " after t and y")
        self.paths[kind] = program.path.copy()
        self.outputs[kind] = program.outputs
        return asked_plan(1 + n, program.outputs)

    def room(self) -> Int:
        """The answer words of a row: the longest program's."""
        var most = 1
        for k in range(len(self.outputs)):  # small-loop(the programs' kinds)
            most = max(most, self.outputs[k])
        return most

    def open(self, mut runs: AskedRuns) raises -> List[Int]:
        """A session a program; by STEP_ASK_*, its place among `runs` (-1: the call has none). The caller closes `runs`."""
        var place = List[Int](length=STEP_ASK_KINDS, fill=-1)
        for k in range(STEP_ASK_KINDS):  # small-loop(the programs' kinds)
            if self.paths[k].byte_length() > 0:
                place[k] = runs.open(self.paths[k], self.where)
        return place^

    def inputs(self, kind: Int, point: List[Float32]) -> List[Float32]:
        """The words of the program's inputs at `point`, t then y: in the program's order, then args."""
        var words = List[Float32](capacity=len(point) + len(self.args))
        if self.whole[kind] > 0:
            words.extend(Span(point)[0 : self.whole[kind]])
            return words^
        if not self.t_last:
            words.append(point[0])
        for i in range(1, len(point)):  # small-loop(the state's components)
            words.append(point[i])
        if self.t_last:
            words.append(point[0])
        if kind == STEP_ASK_JAC:
            words.extend(Span(self.jac_args))
        else:
            words.extend(Span(self.args))
        return words^


struct StepTapes(Movable):
    """The tapes of a call's states (optimize/asked_step_cells.mojo THE TAPE): the rows of each one's step so far."""

    var d: Int
    var room: Int
    var rows: List[List[Float32]]

    def __init__(out self, count: Int, d: Int, room: Int):
        self.d = d
        self.room = room
        self.rows = List[List[Float32]]()
        for _ in range(count):  # driver-loop: over the states (their tapes, empty)
            self.rows.append(List[Float32]())

    def stride(self) -> Int:
        """The words of a tape as the kernel finds them: as long as the longest."""
        var longest = 0
        for t in range(len(self.rows)):  # driver-loop: over the states' tapes
            longest = max(longest, len(self.rows[t]))
        return 1 + longest

    def behind(self, c: List[Float32], stride: Int) -> List[Float32]:
        """The call's float block with the tapes behind it, `stride` words each."""
        var block = c.copy()
        block.resize(len(c) + len(self.rows) * stride, Float32(0))
        for t in range(len(self.rows)):  # driver-loop: over the states' tapes
            var at = len(c) + t * stride
            block[at] = int_word(len(self.rows[t]) // step_row_words(self.d, self.room))
            for e in range(len(self.rows[t])):  # admission: one step's answered evaluations
                block[at + 1 + e] = self.rows[t][e]
        return block^

    def answer(mut self, t: Int, report: _Report, asked: AskedSteps, runs: AskedRuns, place: List[Int]) raises -> Bool:
        """State t's report read: False where it asked nothing; else its program is replayed at its point, and the answer
        is one more row of its tape."""
        var state = Int(report[unsafe_offset=SR_STATE])
        if state == STEP_DIVERGED:
            raise Error("RuntimeError: " + asked.where + ": state " + String(t) + " asked another point than the one its "
                        + "earlier run asked at the same evaluation; the answers kept for it are another point's, so the "
                        + "integration is not continued")
        if state != STEP_PENDING:
            self.rows[t].clear()  # (it stands at a step's end, or has ended: its rows are spent)
            return False
        var kind = Int(report[unsafe_offset=SR_KIND])
        var row = Int(report[unsafe_offset=SR_ROW])
        if row == 0:
            self.rows[t].clear()  # the first evaluation of a step: the rows held answered the step before
        if kind == STEP_ASK_JAC and place[kind] < 0:
            raise Error("ValueError: " + asked.where + ": the method reads the Jacobian of the right-hand side, whose "
                        + "program calls functions of the library (Session.function): give the Jacobian as a program of "
                        + "its own, d f_i / d y_j at [i, j] (jac; odeint's Dfun), or use a method that reads none "
                        + "('RK45', 'RK23', 'DOP853')")
        if kind < 1 or kind >= STEP_ASK_KINDS or place[kind] < 0 or row != len(self.rows[t]) // step_row_words(self.d, self.room):
            raise Error("RuntimeError: " + asked.where + ": state " + String(t) + " asked evaluation " + String(row)
                        + " of program " + String(kind) + ", which the rounds have no place for")
        var point = List[Float32](capacity=self.d)
        for e in range(self.d):  # small-loop(the point's words)
            point.append(int_word(Int(report[unsafe_offset=SR_POINT + e])))
        # a trial step whose values overflowed, or that reached past what a delay equation knows, asks at a point that is no
        # number: the answer is none either, which the step's own test then refuses; a function of the library may refuse it
        var number = True
        for e in range(self.d):  # small-loop(the point's words)
            number = number and point[e] == point[e]
        var answer: List[Float32]
        if number:
            answer = runs.value(place[kind], asked.inputs(kind, point))
        else:
            answer = List[Float32](length=asked.outputs[kind], fill=_nd_nan())
        if len(answer) != asked.outputs[kind]:
            raise Error("RuntimeError: " + asked.where + ": a program answered " + String(len(answer)) + " values where "
                        + String(asked.outputs[kind]) + " were expected")
        self.rows[t].append(int_word(kind))
        self.rows[t].extend(Span(point))
        for e in range(self.room):  # small-loop(the answer's words)
            self.rows[t].append(answer[e] if e < len(answer) else Float32(0))
        return True


def asked_rounds_checked(rounds: Int, where: String) raises:
    """The limit of a call's rounds: one compare a round."""
    if rounds > ASKED_STEP_ROUNDS:
        raise Error("RuntimeError: " + where + ": the integration asked more than " + String(ASKED_STEP_ROUNDS)
                    + " evaluations of its programs in one call")


def asked_ivp(table: NativeDescriptorCall, addresses: List[Int], mut p: List[Int], c: List[Float32], asked: AskedSteps,
              ints: Int) raises:
    """Operation 6 in rounds (module note): `addresses`, `p` and `c` are the single call's; `ints`: one state's ints."""
    var runs = AskedRuns()
    try:
        var place = asked.open(runs)
        _rounds(table, addresses, p, c, asked, ints, runs, place)
    except problem:
        runs.close()
        raise problem^
    runs.close()


def _rounds(table: NativeDescriptorCall, addresses: List[Int], mut p: List[Int], c: List[Float32], asked: AskedSteps,
            ints: Int, runs: AskedRuns, place: List[Int]) raises:
    var d = 1 + p[IV_N]
    var count = p[IV_COUNT]
    var began = p[IV_RESUME]
    var tapes = StepTapes(count, d, p[IV_ASK_ROOM])
    var rounds = 0
    while True:  # driver-loop: over the rounds (one an evaluation of the state that asks most)
        rounds += 1
        asked_rounds_checked(rounds, asked.where)
        p[IV_ASKS] = len(c)
        p[IV_ASK_STRIDE] = tapes.stride()
        var block = tapes.behind(c, p[IV_ASK_STRIDE])
        p[IV_FLOATS] = len(block)
        var there = addresses.copy()
        there[1] = Int(block.unsafe_ptr())
        _ = native_descriptor_call(table, OPT_OP_IVP, there, p, List[Float64]())
        _ = len(block)  # read through its address during the call
        var pending = False
        for t in range(count):  # driver-loop: over the states' reports (a replay where one asked)
            var report = _Report(unsafe_from_address=addresses[5]).unsafe_offset((t + 1) * ints - step_report_ints(d))
            if tapes.answer(t, report, asked, runs, place):
                pending = True
        if not pending:
            break
        p[IV_RESUME] = IV_RESUME_ROUND
    p[IV_RESUME] = began
    p[IV_FLOATS] = len(c)
