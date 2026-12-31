# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST SIDE OF A STEPPER WHOSE PROGRAMS CALL THE LIBRARY (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): what every stepper's rounds share (optimize/asked_step_cells.mojo A ROUND). A leaf of the steppers' units: no
kernel, no family's words. Its users: optimize/asked_ivp.mojo (solve_ivp, odeint, the solver classes, ode),
sde/asked_run.mojo (sdeint), dde/run_device.mojo and run_host.mojo (solve_dde).

  AskedSteps    what the admission keeps of such a call: its programs (optimize/asked_programs.mojo `AskedProgram`), args
  StepReplay    those programs in their sessions, and args where the sessions run
  StepTapes     the call's float block with the states' tapes behind it, where the kernel and the sessions both read and
                write it; `answered` reads the states' reports and replays a program for each that asked

WHAT CROSSES THE HOST: once a call, the float block and args (args a session lent are read where they lie); a round, the
states' few ints with their reports. No point, no answer, no row.

WHAT A ROUND COSTS: one run of the operation and one replay a state that asked. A run begins at the state's last accepted
step, whose workspace is kept beside the running one, so a round reads again at most the evaluations of ONE step that were
answered before the pending one:
    RK23, RK45, DOP853   the stages of a trial, 3, 6 or 12, times the trials of the step so far (a rejected trial is
                         inside the step), and DOP853's 3 more for its interpolant; a delay equation's delays and
                         history beside each
    BDF, LSODA, VODE     the Newton (or corrector) iterations of the step's trials, and its Jacobian: the caller's program's
                         one evaluation or, without jac, the pulls of f's own (one a component of the state)
    Radau                3 an iteration, the same
    sdeint               the stages of ONE trial, three times that where the steps are chosen along the path
    events               one a step's end, and where one crossed Brent's evaluations inside the step (at most 100 each)

CARE: once a call: the sessions, the block. A round allocates nothing here but when the tapes grow. State: none (the
sessions are closed on every path). UNSAFE MEMORY OPERATIONS: the states' ints are read at the address the run wrote them to;
the block's and args' addresses are words handed to the replay."""
from optimize.asked_programs import AskedProgram, AskedRuns, LentWords, asked_plan
from optimize.asked_step_cells import (
    SR_KIND, SR_ROW, SR_STATE, STEP_ASK_JAC, STEP_ASK_KINDS, STEP_ASK_SLOPES, STEP_DIVERGED, STEP_LONGER, STEP_PENDING,
    step_row_words,
)
from usermodel.jacobian import pull_window
from usermodel.replay import Lent

#: the most rounds of one call: an integration ends by its own span and steps; one that passes this is refused in words,
#: never left running
comptime ASKED_STEP_ROUNDS = 1 << 24
#: the rows a tape begins with: two trials of the longest explicit step (DOP853's 12 stages and 3 more); a step that asks
#: more has its tapes made twice as long. Reasoned, not measured: it changes how often they grow and no word of an answer
comptime _FIRST_ROWS = 32
comptime ReportPtr = MutPointer[Int32, MutUntrackedOrigin]


struct AskedSteps(Movable):
    """The programs of an integration that calls the library (module note); `on` False: every other call, which reads
    nothing else of this."""

    var on: Bool
    var where: String
    var t_last: Bool
    #: by STEP_ASK_*: the program's path ("": the call has none), its output's words, and the words of a point that are its
    #: first inputs (what is behind them, if anything, is args)
    var paths: List[String]
    var outputs: List[Int]
    var points: List[Int]
    #: args' words, or (`args_there`) the device address of args a session lent; and the Jacobian's own, where it has its own
    var args: List[Float32]
    var args_there: Int
    var jac_args: List[Float32]
    var own_jac_args: Bool
    #: the program whose derivative the method asks too (STEP_ASK_*; 0: none): Radau's, BDF's, LSODA's and VODE's f where
    #: no jac is given, Milstein's g
    var sloped: Int
    #: a second program whose derivative is asked, by cotangents that stand in the row's own point (0: none): the mass
    #: matrix's program of a differential-algebraic system, whose pull e, of `turns`, begins `turned_step` words behind pull
    #: e - 1's from point word `turned_at` on, and is a row of 1 + n words (dae/system.mojo)
    var turned: Int
    var turns: Int
    var turned_at: Int
    var turned_step: Int

    def __init__(out self):
        self.sloped = 0
        self.turned = 0
        self.turns = 0
        self.turned_at = 0
        self.turned_step = 0
        self.on = False
        self.where = String("")
        self.t_last = False
        self.paths = List[String](length=STEP_ASK_KINDS, fill=String(""))
        self.outputs = List[Int](length=STEP_ASK_KINDS, fill=0)
        self.points = List[Int](length=STEP_ASK_KINDS, fill=0)
        self.args = List[Float32]()
        self.args_there = 0
        self.jac_args = List[Float32]()
        self.own_jac_args = False

    def admit(mut self, kind: Int, handle: Int, name: String, n: Int, nargs: Int, numbers: String,
              slopes: Bool = False) raises -> List[Float32]:
        """The program given as `name`, for the asks of `kind`: its inputs checked as optimize/stepper_call.mojo
        `stepper_checked` checks a plan's; the header that stands in its plan's place (`asked_plan`). `slopes`: it takes yp, n
        words, between y and args."""
        var program = AskedProgram(handle, name, self.where)
        var t_at = 1 if self.t_last else 0
        if len(program.inputs) < 2 or program.inputs[t_at] != 1:
            raise Error("ValueError: " + self.where + ": the program of " + name + " takes "
                        + ("y as its first input, t (one value)" if self.t_last else "t (one value) as its first input, y")
                        + " as its second and args as the others")
        if program.inputs[1 - t_at] != n:
            raise Error("ValueError: " + self.where + ": y0 holds " + String(n) + " values; the input y of the program of "
                        + name + " holds " + String(program.inputs[1 - t_at]))
        var point = 1 + n
        if slopes:
            if len(program.inputs) < 3 or program.inputs[2] != n:
                raise Error("ValueError: " + self.where + ": without mass the program of " + name + " takes yp, " + String(n)
                            + " values, as its third input, after t and y and before args")
            point += n
        var rest = program.words() - point
        if rest != nargs:
            raise Error("ValueError: " + self.where + ": " + numbers + " holds " + String(nargs) + " numbers; the program of "
                        + name + " takes " + String(rest) + (" after t, y and yp" if slopes else " after t and y"))
        self.paths[kind] = program.path.copy()
        self.outputs[kind] = program.outputs
        self.points[kind] = point
        return asked_plan(point, program.outputs)

    def room(self) -> Int:
        """The answer words of a row: the longest program's, or the derivative's rows."""
        # (kind 0 is no program: zeros)
        var most = max(1, max(self.outputs[self.sloped] * self.points[self.sloped], self.turns * self.points[self.turned]))
        for k in range(len(self.outputs)):  # small-loop(the programs' kinds)
            most = max(most, self.outputs[k])
        return most


struct StepReplay(Movable):
    """The programs of a call in their sessions, and args where the sessions run (module note). `close` on every way out."""

    var runs: AskedRuns
    var place: List[Int]
    var words: LentWords  # args, the Jacobian's own, then the derivative's unit cotangents and a place for its values
    var args: Lent
    var jac_args: Lent
    var window: Lent
    var spare: Lent

    def __init__(out self, asked: AskedSteps) raises:
        var held = asked.args.copy()
        held.extend(asked.jac_args.copy())
        var behind = len(held)
        var m = asked.outputs[asked.sloped]
        if m > 0:
            held.extend(pull_window(m))
        self.words = LentWords(held^, max(m, asked.outputs[asked.turned]))
        self.args = Lent(asked.args_there, 0) if asked.args_there != 0 else self.words.at(0)
        self.jac_args = self.words.at(len(asked.args)) if asked.own_jac_args else self.args
        self.window = self.words.at(behind)
        self.spare = self.words.at(behind + 2 * m)
        self.runs = AskedRuns()
        self.place = List[Int](length=STEP_ASK_KINDS, fill=-1)
        try:
            for k in range(STEP_ASK_KINDS):  # small-loop(the programs' kinds)
                if asked.paths[k].byte_length() > 0:
                    self.place[k] = self.runs.open(asked.paths[k], asked.where, asked.points[k])
        except problem:
            self.runs.close()
            raise problem^

    def end(mut self) raises:
        """The rounds are over: what the programs' own functions moved is counted, and the sessions end."""
        self.runs.count_crossings()
        self.close()

    def close(mut self):
        self.runs.close()


struct StepTapes(Movable):
    """The call's float block, then the tapes of its `states` states (optimize/asked_step_cells.mojo THE TAPES)."""

    var block: LentWords
    var first: Int   # the block's own words: where the tapes begin
    var states: Int
    var d: Int
    var room: Int
    var rows: Int    # what a tape has room for
    var rounds: Int

    def __init__(out self, c: List[Float32], states: Int, d: Int, room: Int) raises:
        self.first = len(c)
        self.states = states
        self.d = d
        self.room = room
        self.rows = _FIRST_ROWS
        self.rounds = 0
        self.block = LentWords(c.copy(), _FIRST_ROWS * states * step_row_words(d, room))

    def round(mut self, where: String) raises:
        """One more round begins: the limit of a call's, one compare."""
        self.rounds += 1
        if self.rounds > ASKED_STEP_ROUNDS:
            raise Error("RuntimeError: " + where + ": the integration asked more than " + String(ASKED_STEP_ROUNDS)
                        + " evaluations of its programs in one call")

    def answered(mut self, iw: Int, each: Int, report_at: Int, asked: AskedSteps, replay: StepReplay) raises -> Bool:
        """The reports of a run, state t's at int t * each + report_at behind address `iw`: a program replayed for each
        state that asked, its point and its answer's place in the row its cell made; the tapes made longer where one was
        full. Whether another round is wanted."""
        var wanted = False
        var full = False
        var wide = step_row_words(self.d, self.room)
        for t in range(self.states):  # driver-loop: over the states' reports (a replay where one asked)
            var report = ReportPtr(unsafe_from_address=iw).unsafe_offset(t * each + report_at)
            var state = Int(report[unsafe_offset=SR_STATE])
            if state == STEP_DIVERGED:
                raise Error("RuntimeError: " + asked.where + ": state " + String(t) + " asked another point than the one its "
                            + "earlier run asked at the same evaluation; the answers kept for it are another point's, so the "
                            + "integration is not continued")
            if state == STEP_LONGER:
                wanted = True
                full = True
                continue
            if state != STEP_PENDING:
                continue
            wanted = True
            var kind = Int(report[unsafe_offset=SR_KIND])
            var row = self.first + (Int(report[unsafe_offset=SR_ROW]) * self.states + t) * wide
            if asked.sloped != 0 and kind == STEP_ASK_SLOPES + asked.sloped:
                var own = replay.place[asked.sloped]
                replay.runs.jacobian(own, self.block.at(row + 1), replay.args, replay.spare, replay.window,
                                     self.block.at(row + 1 + self.d), asked.points[asked.sloped])
                continue
            if asked.turned != 0 and kind == STEP_ASK_SLOPES + asked.turned:
                replay.runs.pulls(replay.place[asked.turned], self.block.at(row + 1), replay.args, replay.spare,
                                  self.block.at(row + 1 + asked.turned_at), asked.turned_step, self.block.at(row + 1 + self.d),
                                  asked.points[asked.turned], asked.turns)
                continue
            if kind < 1 or kind >= STEP_ASK_KINDS or replay.place[kind] < 0:
                raise Error("RuntimeError: " + asked.where + ": state " + String(t) + " asked program " + String(kind)
                            + ", which the call does not have")
            replay.runs.value(replay.place[kind], self.block.at(row + 1),
                              replay.jac_args if kind == STEP_ASK_JAC else replay.args, self.block.at(row + 1 + self.d))
        if full:
            self.rows *= 2
            self.block.longer(self.first + self.rows * self.states * wide)
        return wanted
