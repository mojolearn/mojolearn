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
    a backward pass      the values of the step made again and the pulls of its stages

THE BACKWARD PASS OF A GRADIENT (lane w1265; `pulls`). The discrete adjoints take one reverse sweep of a program a stage; of a
program that calls the library that sweep is ONE pull of its replay with the stage's cotangent (STEP_ASK_PULLS). Its answer is
the gradient in every number the program takes, args among them, so of such a call EVERY input is a variable of the replay and
a point holds args too, behind the state (`whole_points`); a kind's point may be shorter than the row's words: what is behind it
is zeros and nobody reads it.

THE DERIVATIVE OF THE ADJOINT EQUATIONS (lane w1265; `adjoint_rows_kernel`). An implicit method (Radau, BDF, LSODA) of the
backward integration of a continuous adjoint asks the Jacobian of its right-hand side [f | -(df/dy)^T a | -(df/dargs)^T a] in z =
[y | a | q] (usermodel/replay.mojo THE DERIVED FORMS). Its blocks are J = df/dy in (f, y), -J^T in (a', a), -(df/dargs)^T in (q', a), and
second derivatives of f in (a', y) and (q', y). THE METHOD NEEDS NO SECOND DERIVATIVE: the matrix is that of the Newton
iteration alone, which finds the step's own equations whatever it is, and here it is made of the first two blocks, the n pulls of
f at the point, the others left 0. What is left out is STRICTLY LOWER in the order (y, a, q): y's equations read neither a nor
q, a's not q. So the iteration's error matrix (I - c h J~)^-1 c h (J - J~) is strictly lower too, its cube is 0, and the iteration of a
linear right-hand side ends exactly after two corrections more than Newton's; the stiffness, which is J's and -J^T's, is in it whole.
Radau's error estimate reads the matrix as a filter, as it does with any approximate Jacobian; the accepted steps are held to the
tolerances by the right-hand side alone.

CARE: once a call: the sessions, the block. A round allocates nothing here but when the tapes grow. State: none (the
sessions are closed on every path). UNSAFE MEMORY OPERATIONS: the states' ints are read at the address the run wrote them to;
the block's and args' addresses are words handed to the replay."""
from std.math import ceildiv
from core.device_lent import device_view
from core.host_column import host_items
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from optimize.asked_programs import AskedProgram, AskedRuns, LentWords, asked_plan
from optimize.asked_step_cells import (
    SR_KIND, SR_ROW, SR_STATE, STEP_ASK_JAC, STEP_ASK_KINDS, STEP_ASK_PULLS, STEP_ASK_SLOPES, STEP_DIVERGED, STEP_LONGER,
    STEP_PENDING, step_row_words,
)
from usermodel.arith import UF32P
from usermodel.jacobian import pull_window
from usermodel.replay import FORM_ADJOINT, FORM_STATE_FIRST, Lent

#: the most rounds of one call: an integration ends by its own span and steps; one that passes this is refused in words,
#: never left running
comptime ASKED_STEP_ROUNDS = 1 << 24
#: the rows a tape begins with: two trials of the longest explicit step (DOP853's 12 stages and 3 more); a step that asks
#: more has its tapes made twice as long. Reasoned, not measured: it changes how often they grow and no word of an answer
comptime _FIRST_ROWS = 32
comptime ReportPtr = MutPointer[Int32, MutUntrackedOrigin]
comptime _TPB = 64


# ---------------------------------------------------------------- the derivative of the adjoint equations (module note)


@always_inline
def adjoint_rows_cell(rows: UF32P, slopes: UF32P, n: Int, big: Int, state_at: Int, t: Int):
    """Word t of the `big` rows of 1 + big words, the matrix of the adjoint equations' Newton iteration, from `slopes`, the n pulls of
    f: row i the derivative of f_i in the 1 + n words of its point, the state's from `state_at` on. The time's column, which no
    method reads, and the parts of args and of the second derivatives are 0."""
    var wide = 1 + big
    var e = t // wide
    var c = t - e * wide - 1  # the component of [y | a | q]; -1 the time
    var x = Float32(0)
    if e < n:
        if c >= 0 and c < n:
            x = slopes[unsafe_offset=e * (1 + n) + state_at + c]
    elif e < 2 * n and c >= n and c < 2 * n:
        x = -slopes[unsafe_offset=(c - n) * (1 + n) + state_at + e - n]
    rows[unsafe_offset=t] = x


def adjoint_rows_kernel(block: UF32P, at: Int64, words: UF32P, slopes_at: Int64, n: Int64, big: Int64, state_at: Int64,
                        count: Int64):
    var t = launch_tid()
    if t < Int(count):
        adjoint_rows_cell(block.unsafe_offset(Int(at)), words.unsafe_offset(Int(slopes_at)), Int(n), Int(big), Int(state_at), t)


@always_inline
def state_first_cell(point: UF32P, dst: UF32P, n: Int, t: Int):
    """Word t of [y | t] from [t | y]: the point of a program that takes the state first."""
    dst[unsafe_offset=t] = point[unsafe_offset=0 if t == n else 1 + t]


def state_first_kernel(block: UF32P, at: Int64, words: UF32P, dst_at: Int64, n: Int64):
    var t = launch_tid()
    if t <= Int(n):
        state_first_cell(block.unsafe_offset(Int(at)), words.unsafe_offset(Int(dst_at)), Int(n), t)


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
    #: lane w1265: the call has a backward pass, whose asks are pulls (module note THE BACKWARD PASS): a kind's point then holds
    #: every number its program takes (`whole_points`), its cotangent behind them
    var pulls: Bool
    #: lane w1442: a pull's row holds the program's values too, which the pull makes on its way, behind the gradient
    var valued: Bool
    #: lane w1332: args a session lent to such a call, whose steps put them into the points: where the call's float block keeps
    #: their place, their device address and their count (0: the block has them, or no step reads them)
    var laid_at: Int
    var laid: Int
    var laid_count: Int

    def __init__(out self):
        self.laid_at = 0
        self.laid = 0
        self.laid_count = 0
        self.pulls = False
        self.valued = False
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

    def whole_points(mut self, kind: Int, more: Int):
        """Lane w1265, once an admitted program of a call with a backward pass: the point of `kind` holds the `more` numbers the
        program takes behind the ones it was admitted with (module note THE BACKWARD PASS)."""
        self.pulls = True
        self.points[kind] += more

    def lay_args(mut self, mut c: List[Float32], address: Int, count: Int):
        """Lane w1332: the place of `count` args that lie at device `address`, next in the call's float block `c`: zeros, which
        `StepTapes.lay` writes over where the block lies."""
        self.laid_at = len(c)
        self.laid = address
        self.laid_count = count
        c.resize(len(c) + count, Float32(0))

    def room(self) -> Int:
        """The answer words of a row: the longest program's, or the derivative's rows; of a call with a backward pass, or a
        program's gradient."""
        # (kind 0 is no program: zeros)
        var most = max(1, max(self.outputs[self.sloped] * self.points[self.sloped], self.turns * self.points[self.turned]))
        for k in range(len(self.outputs)):  # small-loop(the programs' kinds)
            most = max(most, self.outputs[k])
            if self.pulls:
                most = max(most, self.points[k] + (self.outputs[k] if self.valued else 0))
        return most

    def point_words(self) -> Int:
        """The point words of a row of a call with a backward pass: the longest program's numbers and its cotangent."""
        var most = 1
        for k in range(len(self.outputs)):  # small-loop(the programs' kinds)
            most = max(most, self.points[k] + self.outputs[k])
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
    #: lane w1265 (module note THE DERIVATIVE OF THE ADJOINT EQUATIONS): the saved program itself where the sloped one is an
    #: adjoint form of it (-1: it is not), its state's words, where they begin in its point, and the words of `words` its n pulls and
    #: its turned point stand at
    var plain: Int
    var plain_n: Int
    var plain_state: Int
    var slopes_at: Int

    def __init__(out self, asked: AskedSteps) raises:
        var held = asked.args.copy()
        held.extend(asked.jac_args.copy())
        var behind = len(held)
        var m = asked.outputs[asked.sloped]
        if m > 0:
            held.extend(pull_window(m))
        var spares = max(m, asked.outputs[asked.turned])
        if asked.pulls:
            for k in range(STEP_ASK_KINDS):  # small-loop(the programs' kinds: a pull's values)
                spares = max(spares, asked.outputs[k])
        # (a form's place has a mark no path has: once a call)
        var mark = asked.paths[asked.sloped].find("\t") if m > 0 else -1
        var half = m // 2 if mark >= 0 else 0  # (of [f | a's | args'] the state is half at most)
        self.words = LentWords(held^, spares + (half + 1) * (half + 1))
        self.args = Lent(asked.args_there, 0) if asked.args_there != 0 else self.words.at(0)
        self.jac_args = self.words.at(len(asked.args)) if asked.own_jac_args else self.args
        self.window = self.words.at(behind)
        self.spare = self.words.at(behind + 2 * m)
        self.slopes_at = behind + 2 * m + spares
        self.plain = -1
        self.plain_n = 0
        self.plain_state = 1
        self.runs = AskedRuns()
        self.place = List[Int](length=STEP_ASK_KINDS, fill=-1)
        try:
            for k in range(STEP_ASK_KINDS):  # small-loop(the programs' kinds)
                if asked.paths[k].byte_length() > 0:
                    self.place[k] = self.runs.open(asked.paths[k], asked.where, asked.points[k])
            if mark >= 0:
                ref formed = self.runs.programs[self.place[asked.sloped]]
                var form = formed[].form
                var n = formed[].state_words
                if (form & FORM_ADJOINT) != 0:
                    var path = String(asked.paths[asked.sloped][byte=mark + 1:])
                    self.plain_n = n
                    self.plain_state = 0 if (form & FORM_STATE_FIRST) != 0 else 1
                    self.plain = self.runs.open(path, asked.where, 1 + n)
        except problem:
            self.runs.close()
            raise problem^

    def adjoint_rows(self, block: LentWords, point: Int, rows: Int, big: Int) raises:
        """The matrix of the adjoint equations' Newton iteration (module note) at the point that begins at word `point` of `block`,
        into the `big` rows from word `rows` on: one replay of the saved program with n pulls, and one launch. A program that takes the
        state first is given its point turned, by one launch more."""
        var n = self.plain_n
        var at = block.at(point)
        var slopes_at = self.slopes_at
        var turned_at = slopes_at + n * (1 + n)
        var state_at = self.plain_state
        var count = big * (1 + big)
        var units = self.window.at + big - n  # (the window's 1 stands `big` words in; the n pulls' unit cotangents end there)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var block_at = block.base()
            var words_at = self.words.base()
            if state_at == 0:
                for t in range(n + 1):  # small-loop(a state's components)
                    state_first_cell(UF32P(unsafe_from_address=block_at).unsafe_offset(point),
                                     UF32P(unsafe_from_address=words_at).unsafe_offset(turned_at), n, t)
                at = self.words.at(turned_at)
            self.runs.jacobian(self.plain, at, self.args, self.spare, Lent(self.window.base, units), self.words.at(slopes_at), 1 + n)

            def task(t: Int) {imm block_at, imm words_at, imm rows, imm slopes_at, imm n, imm big, imm state_at}:
                adjoint_rows_cell(UF32P(unsafe_from_address=block_at).unsafe_offset(rows),
                                  UF32P(unsafe_from_address=words_at).unsafe_offset(slopes_at), n, big, state_at, t)

            host_items(task, count, count)
        else:
            var ctx = sequence_ctx()
            var tape = device_view[DType.float32](ctx, block.base(), block.count)
            var words = device_view[DType.float32](ctx, self.words.base(), self.words.count)
            if state_at == 0:
                ctx.enqueue_function[state_first_kernel](
                    tape.unsafe_ptr(), Int64(point), words.unsafe_ptr(), Int64(turned_at), Int64(n),
                    grid_dim=(ceildiv(n + 1, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
                at = self.words.at(turned_at)
            self.runs.jacobian(self.plain, at, self.args, self.spare, Lent(self.window.base, units), self.words.at(slopes_at), 1 + n)
            ctx.enqueue_function[adjoint_rows_kernel](
                tape.unsafe_ptr(), Int64(rows), words.unsafe_ptr(), Int64(slopes_at), Int64(n), Int64(big),
                Int64(state_at), Int64(count), grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
            _ = tape^  # (views of words that outlive the call: the block's and this value's)
            _ = words^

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

    def lay(self, asked: AskedSteps) raises:
        """The args a session lent (`AskedSteps.lay_args`) into their place of the block, device to device, before the first
        round. One compare for a call without."""
        if asked.laid_count > 0:
            self.block.lay(asked.laid_at, asked.laid, asked.laid_count)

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
                if replay.plain >= 0:  # (lane w1265: the adjoint equations; one compare a derivative)
                    replay.adjoint_rows(self.block, row + 1, row + 1 + self.d, asked.outputs[asked.sloped])
                    continue
                var own = replay.place[asked.sloped]
                replay.runs.jacobian(own, self.block.at(row + 1), replay.args, replay.spare, replay.window,
                                     self.block.at(row + 1 + self.d), asked.points[asked.sloped])
                continue
            if asked.turned != 0 and kind == STEP_ASK_SLOPES + asked.turned:
                replay.runs.pulls(replay.place[asked.turned], self.block.at(row + 1), replay.args, replay.spare,
                                  self.block.at(row + 1 + asked.turned_at), asked.turned_step, self.block.at(row + 1 + self.d),
                                  asked.points[asked.turned], asked.turns)
                continue
            if asked.pulls and kind >= STEP_ASK_PULLS and kind < STEP_ASK_PULLS + STEP_ASK_KINDS:
                # lane w1265 (module note THE BACKWARD PASS): one pull, its cotangent behind the numbers of the point
                var pulled = kind - STEP_ASK_PULLS
                if replay.place[pulled] >= 0:
                    var values = self.block.at(row + 1 + self.d + asked.points[pulled]) if asked.valued else replay.spare
                    replay.runs.pulls(replay.place[pulled], self.block.at(row + 1), replay.args, values,
                                      self.block.at(row + 1 + asked.points[pulled]), 0, self.block.at(row + 1 + self.d), 0, 1)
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
