# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF A SOLVE WHOSE PROGRAMS CALL THE LIBRARY, over a run of units (lane w1254, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the host side of usermodel/asked.mojo for the methods of minimize whose
asking instance is a unit of optimize/search_cells.mojo (SU_ASKED_*), with one to three programs a problem: the objective,
the equalities, the inequalities. (L-BFGS-B and Nelder-Mead: optimize/asked_run.mojo, over the family table.)

  AskedProgram   a program of the problems: where it was saved, its args, and once the solve begins its replay
  AskedSolve     the run (optimize/search_run.mojo): the family's blocks, and behind its answers in `s` the heads, the
                 states and the tapes (optimize/asked_cells.mojo); `solve` the rounds

A ROUND. One launch of the units; one download, the heads (3 AS_POINT words a problem: the flags, and the pending ask's kind
and row); one replay a pending ask (usermodel/replay.mojo `evaluate_slots`), which reads the point in the tape's row and
writes the answer into it, where the units run. No point, answer, row or state comes to the host. The programs of a problem
that are pending at once are answered in one round.

THE TAPES GROW. A method's step may ask thousands of evaluations (20 n products of a Hessian) and asks a handful. A tape
begins with ASKED_ROWS rows; when a pending ask took the last one, every tape is made twice as long before the next
launch, its rows copied where they lie. A run makes at most one row a program, so none is ever asked past the room.

CARE: once per public call but for the rounds, which allocate the download's list alone. State: none (the sessions are the
call's own; `close` on every path). UNSAFE MEMORY OPERATIONS: the run's address handed to the replay, as
optimize/asked_run.mojo's is; the run outlives every replay."""
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer

from core.device_lent import lent_home_counted
from optimize.asked_cells import (
    AK_FIRST, AK_HEADS, AK_LEN, AK_N, AK_ON, AK_STATES, AK_STATE_WORDS, AK_TAPES, AK_TAPE_AT, AK_TAPE_WORDS,
)
from optimize.asked_rules import ASKED_PROGRAMS
from optimize.asked_run import ASKED_MOST_ROUNDS, AskedObjective
from optimize.device import _opt_ctx, _up_bound, _up_f32
from optimize.lent_parts import LentParts
from optimize.search_cells import SU_MATRIX_TIMES
from optimize.search_run import SearchRun, SearchWords, run_copied
from optimize.words import OW_BOUND
from usermodel.arith import int_word, word_int
from usermodel.asked import (
    ASK_DIVERGED, ASK_PENDING, ASK_VALUE, ASK_VALUE_GRAD, AS_KIND, AS_POINT, AS_ROW, AS_STATE, AT_ROOM, ask_row_at,
    ask_state_words, ask_tape_begin, ask_tape_words,
)
from usermodel.asked import AT_ANSWERED, AT_SECOND  # lane w1401: `AskedSolve._no_second`
from usermodel.asked_vector import ASK_SECOND
from usermodel.replay import Lent, ProgramReplay, replay_no_second
from usermodel.words import UH_WORDS

#: the rows a tape begins with
comptime ASKED_ROWS = 16


struct AskedProgram(Movable):
    """One program of the problems. `on` False: it is absent, or runs in the units by its plan."""

    var on: Bool
    var stated: AskedObjective
    var answer: Int  # the answer words of a row of its tape
    var replay: List[ProgramReplay]  # one, from the solve's beginning
    var words: List[DeviceBuffer[DType.float32]]  # a GPU library's args
    var given: List[ProgramReplay]  # minimize's hessp beside the objective (audit w1408): none, or its replay

    def __init__(out self):
        self.on = False
        self.given = List[ProgramReplay]()
        self.stated = AskedObjective()
        self.answer = 1
        self.replay = List[ProgramReplay]()
        self.words = List[DeviceBuffer[DType.float32]]()

    def __init__(out self, var stated: AskedObjective, n: Int, gradient: Bool):
        """The program `asked_objective_of` found, its args given (`begin`), n variables; `gradient`: its gradient is asked."""
        self.on = stated.on
        self.given = List[ProgramReplay]()
        self.answer = max(stated.outputs, 1 + n) if gradient else stated.outputs
        self.stated = stated^
        self.replay = List[ProgramReplay]()
        self.words = List[DeviceBuffer[DType.float32]]()

    def open[DEVICE: Bool](mut self, n: Int, where: String) raises:
        """Its session, and its args where the units run. Once a solve."""
        if not self.on or self.stated.own:
            return
        self.replay.append(ProgramReplay(self.stated.path, where))
        self.replay[0].variables_are(n)
        if self.stated.product.byte_length() > 0:
            # (its variables are x and then p, which stand behind one another in a row of the tape: `_answer_second`)
            self.given.append(ProgramReplay(self.stated.product, where + ": hessp"))
            self.given[0].variables_are(n if self.stated.matrix else 2 * n)  # (lane w1432: hess's program is one of x)
        comptime if DEVICE:
            # (as optimize/asked_run.mojo's: the host's args go up once, one that lies on the device is copied into its place)
            var places: List[Int] = [0, 0, 0, 0, 0, 0, 0]
            for k in range(min(len(self.stated.bound.at), 2)):  # small-loop(args_0 and args_1)
                places[OW_BOUND + 3 * k] = self.stated.bound.at[k]
                places[OW_BOUND + 3 * k + 1] = self.stated.bound.address[k]
                places[OW_BOUND + 3 * k + 2] = self.stated.bound.count[k]
            self.words.append(_up_bound(_opt_ctx(), Int(self.stated.args.unsafe_ptr()),
                                        len(self.stated.args) + self.stated.bound.room, False, places, 0))

    def args(self) -> Lent:
        if len(self.words) > 0:
            return Lent(Int(self.words[0].unsafe_ptr()), 0)
        return Lent(Int(self.stated.args.unsafe_ptr()), 0)

    def crossed(self) -> Int:
        """What the function nodes of its replays moved between the host and the device. Once a solve."""
        var moved = 0
        for k in range(len(self.replay)):  # small-loop(none or one)
            moved += self.replay[k].crossed()
        for k in range(len(self.given)):  # small-loop(none or one)
            moved += self.given[k].crossed()
        return moved

    def close(mut self):
        for k in range(len(self.replay)):  # small-loop(none or one)
            self.replay[k].close()
        for k in range(len(self.given)):  # small-loop(none or one)
            self.given[k].close()


struct AskedSolve[DEVICE: Bool](Movable):
    """One call's problems and their rounds (module note)."""

    var run: SearchRun[Self.DEVICE]
    var objective: AskedProgram
    var eq: AskedProgram
    var iq: AskedProgram
    var q: List[Int32]  # the units' ints, as the run holds them
    var n: Int
    var count: Int
    var answers: Int    # the words of the family's answers, the first of `s`
    var rows: Int       # the rows each tape has room for
    var where: String
    var ones: List[Float32]  # the seed of a gradient, and a GPU library's
    var seed: List[DeviceBuffer[DType.float32]]
    var rounds: Int
    #: lane w1264: a kind of ask of the first program that the caller answers itself between two rounds (0: none; optimize/asked_walk.mojo:
    #: a whole local search), and after a round the problems that wait on one, with the row each answer takes (`row_at`)
    var own_kind: Int
    var waiting: List[Int]
    var waiting_row: List[Int]
    #: lane w1432: the program each of them is of: 0 but for a caller that answers every evaluation of a constraint (AskedObjective.own)
    var waiting_program: List[Int]
    #: the heads as the last round brought them home, AS_POINT words a problem's program (`KeptIterates.look` reads them here)
    var heads: List[Float32]
    #: lane w1432, minimize's hess as a program beside such an objective: none, or the run that holds the matrix H(x), a vector and their
    #: product, and the x it was evaluated at (`_matrix_times`)
    var square: List[SearchRun[Self.DEVICE]]
    var square_at: List[Float32]

    def __init__(out self, var a: List[Float32], family: List[Int32], var objective: AskedProgram, var eq: AskedProgram,
                 var iq: AskedProgram, n: Int, count: Int, answers: Int, saved: Int, per: Int, work: Int, parts: LentParts,
                 where: String) raises:
        """`a`, `family`: the family's blocks (its own words of `q`); `answers`: the words it answers; `saved`: the words of
        the arrays its body saves of a step; `per`, `work`: a unit's scratch and its scalar operations; `parts`: what of `a`
        lies on the device."""
        var q = List[Int32](length=AK_LEN, fill=Int32(0))
        var first = ask_state_words(n, saved)
        var each = first + (ASKED_PROGRAMS - 1) * ask_state_words(n)
        q[AK_N] = Int32(n)
        q[AK_ON] = Int32((1 if objective.on else 0) + (2 if eq.on else 0) + (4 if iq.on else 0))
        q[AK_HEADS] = Int32(answers)
        var states = answers + count * ASKED_PROGRAMS * AS_POINT
        q[AK_STATES] = Int32(states)
        q[AK_STATE_WORDS] = Int32(each)
        q[AK_FIRST] = Int32(first)
        var tapes = states + count * each
        q[AK_TAPES] = Int32(tapes)
        q.extend(family.copy())
        self.rows = ASKED_ROWS
        var room = _lay_tapes(q, objective, eq, iq, n, self.rows)
        if tapes + count * room > 2147483647:
            raise Error("ValueError: " + where + ": the problems are too large for a solve whose program calls the library: "
                        + "its states and evaluations hold more than 2147483647 numbers")
        var run = SearchRun[Self.DEVICE](a^, q.copy(), tapes + count * room, per, count, work, parts.room)
        run.lend(parts)
        self.run = run^
        self.q = q^
        self.objective = objective^
        self.eq = eq^
        self.iq = iq^
        self.n = n
        self.count = count
        self.answers = answers
        self.where = where.copy()
        self.rounds = 0
        self.own_kind = 0
        self.waiting = List[Int]()
        self.waiting_row = List[Int]()
        self.waiting_program = List[Int]()
        self.heads = List[Float32]()
        self.square = List[SearchRun[Self.DEVICE]]()
        self.square_at = List[Float32]()
        if self.objective.on and self.objective.stated.matrix:
            var order: List[Int32] = [Int32(n)]
            self.square.append(SearchRun[Self.DEVICE](List[Float32](length=1, fill=Float32(0)), order^, n * n + 2 * n, 1, n, n))
        var one: List[Float32] = [1.0]
        self.ones = one^
        self.seed = List[DeviceBuffer[DType.float32]]()
        comptime if Self.DEVICE:
            self.seed.append(_up_f32(_opt_ctx(), self.ones))
        # every tape's first words, once: the units make the rows
        var made = List[Float32](capacity=count * room)
        for _ in range(count):  # small-loop(the problems: their tapes' first words, once a solve)
            for k in range(ASKED_PROGRAMS):  # small-loop(a problem's programs)
                if self._program(k):
                    # (lane w1401: the objective's products with its second derivative are answered here, `_answer_second`,
                    # where its rows have room for one: the n words and the program's one value)
                    made.extend(ask_tape_begin(n, self._outputs(k), self._answer(k), self.rows,
                                               k == 0 and self._outputs(0) == 1 and self._answer(0) >= n + 1))
        self.run.write(tapes, made)

    def _program(self, k: Int) -> Bool:
        return self.objective.on if k == 0 else (self.eq.on if k == 1 else self.iq.on)

    def _outputs(self, k: Int) -> Int:
        return self.objective.stated.outputs if k == 0 else (self.eq.stated.outputs if k == 1 else self.iq.stated.outputs)

    def _answer(self, k: Int) -> Int:
        return self.objective.answer if k == 0 else (self.eq.answer if k == 1 else self.iq.answer)

    def solve[OP: Int](mut self) raises:
        """The rounds of unit OP, to the last: the family's answers are then the first words of `run.s`."""
        try:
            self.begin()
            while self.round[OP]():  # driver-loop: over the rounds of one solve (one an evaluation the method asks)
                pass
            self.counted()
        except problem:
            self.close()
            raise problem^
        self.close()

    # `solve` in its parts, for a caller that does something of its own between two rounds (lane w1264: optimize/asked_walk.mojo,
    # asked_methods_run.mojo): begin; round, until it answers False; counted; and close, on every path

    def begin(mut self) raises:
        """The programs' sessions."""
        self.objective.open[Self.DEVICE](self.n, self.where)
        self.eq.open[Self.DEVICE](self.n, self.where)
        self.iq.open[Self.DEVICE](self.n, self.where)

    def round[OP: Int](mut self) raises -> Bool:
        """One round. False: nothing was pending, and the solve is done."""
        self.rounds += 1
        if self.rounds > ASKED_MOST_ROUNDS:
            raise Error("RuntimeError: " + self.where + ": the solve asked more than " + String(ASKED_MOST_ROUNDS)
                        + " evaluations of its programs")
        self.run.run[OP](self.count)
        return self._replayed()

    def counted(self) raises:
        """What the programs' own function nodes moved at a replay, once a solve (optimize/asked_run.mojo THE COUNT)."""
        comptime if Self.DEVICE:
            for _ in range(self.objective.crossed() + self.eq.crossed() + self.iq.crossed()):  # small-loop(the transfers of one replay's function nodes)
                lent_home_counted()

    def row_at(self, t: Int, row: Int, program: Int = 0) -> Int:
        """The word of the run's `s` at which row `row` of problem t's first program (or of the one named) begins: its kind; its point is the next
        word, its answer 1 + 2 n on (usermodel/asked.mojo)."""
        return (Int(self.q[AK_TAPES]) + t * Int(self.q[AK_TAPE_WORDS]) + Int(self.q[AK_TAPE_AT + program])
                + ask_row_at(self.n, self._answer(program), row))

    def _own(self, k: Int) -> Bool:
        """Whether the caller answers every evaluation of program k."""
        return self.objective.stated.own if k == 0 else (self.eq.stated.own if k == 1 else self.iq.stated.own)

    def close(mut self):
        self.objective.close()
        self.eq.close()
        self.iq.close()

    def _replayed(mut self) raises -> Bool:
        """The heads read; each pending ask answered in its row. False: nothing was pending, the solve is done."""
        var heads = self.run.words(self.answers, self.count * ASKED_PROGRAMS * AS_POINT)
        var base = Int(self.run.s.at())
        var seed = Lent(Int(self.ones.unsafe_ptr()), 0)
        comptime if Self.DEVICE:
            seed = Lent(Int(self.seed[0].unsafe_ptr()), 0)
        var pending = False
        var full = False
        var refused = False
        self.waiting.clear()
        self.waiting_row.clear()
        self.waiting_program.clear()
        for t in range(self.count):  # driver-loop: over the problems (their flags; a replay where one is pending)
            for k in range(ASKED_PROGRAMS):  # small-loop(a problem's programs)
                var head = (t * ASKED_PROGRAMS + k) * AS_POINT
                var state = word_int(heads[head + AS_STATE])
                if state == ASK_DIVERGED:
                    raise Error("RuntimeError: " + self.where + ": problem " + String(t) + " asked another point than the one "
                                + "its earlier run asked at the same evaluation; the answers kept for it are another "
                                + "point's, so the solve is not continued")
                if state != ASK_PENDING:
                    continue
                pending = True
                var kind = word_int(heads[head + AS_KIND])
                if (k == 0 and kind == self.own_kind) or self._own(k):
                    self.waiting.append(t)
                    self.waiting_program.append(k)
                    self.waiting_row.append(word_int(heads[head + AS_ROW]))
                    full = full or word_int(heads[head + AS_ROW]) + 1 >= self.rows
                    continue
                var second = k == 0 and kind == ASK_SECOND  # (lane w1401: H v of the objective, asked as one product)
                if kind != ASK_VALUE and kind != ASK_VALUE_GRAD and not second:
                    raise Error("RuntimeError: " + self.where + ": problem " + String(t) + " asked a kind of evaluation ("
                                + String(kind) + ") that the rounds do not answer")
                var row = word_int(heads[head + AS_ROW])
                full = full or row + 1 >= self.rows
                var at = (Int(self.q[AK_TAPES]) + t * Int(self.q[AK_TAPE_WORDS]) + Int(self.q[AK_TAPE_AT + k])
                          + ask_row_at(self.n, self._answer(k), row))
                if second and len(self.square) > 0:
                    self._matrix_times(base, at)
                elif second:
                    if not refused:
                        refused = not _answer_second(self.objective, base, at, self.n)
                elif k == 0:
                    _answer_row(self.objective, base, at, self.n, seed, kind == ASK_VALUE_GRAD)
                elif k == 1:
                    _answer_row(self.eq, base, at, self.n, seed, kind == ASK_VALUE_GRAD)
                else:
                    _answer_row(self.iq, base, at, self.n, seed, kind == ASK_VALUE_GRAD)
        self.heads = heads^
        if refused:
            self._no_second()
        if full:
            self._grow()
        return pending

    def _matrix_times(mut self, base: Int, at: Int) raises:
        """The row at word `at`, an ASK_SECOND, answered by the caller's program of the whole Hessian (lane w1432): H(x), replayed where x is
        another than the last one's, times the row's direction. The n numbers of x come home for that compare: a solve that forms the matrix asks
        its n products at one x, and the program is replayed once for them."""
        var n = self.n
        var x = self.run.words(at + 1, n)
        var same = len(self.square_at) == n
        for j in range(n if same else 0):  # small-loop(the point's words)
            same = same and word_int(x[j]) == word_int(self.square_at[j])
        if not same:
            var into = Lent(Int(self.square[0].s.at()), 0)
            var args = self.objective.args()
            self.objective.given[0].evaluate_slots(Lent(base, at + 1), args, into, into, into, False)
            self.square_at = x^
        run_copied(self.run, at + 1 + n, self.square[0], n * n, n)
        self.square[0].run[SU_MATRIX_TIMES](n)
        run_copied(self.square[0], n * n + n, self.run, at + 1 + 2 * n, n)
        _ = len(self.objective.words)

    def _no_second(mut self) raises:
        """THE REPLAY REFUSED A SECOND DERIVATIVE of the objective (lane w1401: a function the program calls has a rule
        that cannot be differentiated in its inputs; usermodel/replay.mojo `second_slots`): from here on the units take
        the objective's products as differences of two gradients, as every such solve did before. Every problem's
        objective tape has its word cleared (usermodel/asked.mojo AT_SECOND) and its rows spent (AT_ANSWERED 0): a row
        of this iteration may be a product's, which the next run would meet with another kind of ask and take for
        another run's. The next run asks this iteration's evaluations again, one iteration's at most. Once a solve at
        most: one write, one wait."""
        var places = List[Int](capacity=2 * self.count)
        for t in range(self.count):  # small-loop(the problems: two words of each objective's tape, once a solve at most)
            var tape = Int(self.q[AK_TAPES]) + t * Int(self.q[AK_TAPE_WORDS]) + Int(self.q[AK_TAPE_AT])
            places.append(tape + UH_WORDS + AT_SECOND)
            places.append(tape + UH_WORDS + AT_ANSWERED)
        self.run.write_each(places, List[Float32](length=len(places), fill=int_word(0)), 1)

    def _grow(mut self) raises:
        """Every tape with twice the rows, the ones it holds in their places (module note)."""
        var before = self.q.copy()
        var held_rows = self.rows
        self.rows = 2 * held_rows
        var tapes = Int(self.q[AK_TAPES])
        var room = _lay_tapes(self.q, self.objective, self.eq, self.iq, self.n, self.rows)
        if tapes + self.count * room > 2147483647:
            raise Error("ValueError: " + self.where + ": one step of the solve asked " + String(held_rows)
                        + " evaluations of its programs and more, whose answers hold more than 2147483647 numbers")
        var wider = SearchWords[DType.float32, Self.DEVICE](tapes + self.count * room, True)
        # what moves: the answers, the heads and the states, whole; then each tape as long as it was
        var sources: List[Int] = [0]
        var places: List[Int] = [0]
        var counts: List[Int] = [tapes]
        for t in range(self.count):  # small-loop(the problems: their tapes' places, once a doubling)
            for k in range(ASKED_PROGRAMS):  # small-loop(a problem's programs)
                if self._program(k):
                    sources.append(tapes + t * Int(before[AK_TAPE_WORDS]) + Int(before[AK_TAPE_AT + k]))
                    places.append(tapes + t * room + Int(self.q[AK_TAPE_AT + k]))
                    counts.append(ask_tape_words(self.n, self._answer(k), held_rows))
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            var views = List[DeviceBuffer[DType.float32]]()
            for e in range(len(sources)):  # driver-loop: over the blocks that move, device to device
                var source = self.run.s.held[0].create_sub_buffer[DType.float32](sources[e], counts[e])
                var place = wider.held[0].create_sub_buffer[DType.float32](places[e], counts[e])
                ctx.enqueue_copy(dst_buf=place, src_buf=source)
                views.append(source^)
                views.append(place^)
            ctx.synchronize()
            _ = len(views)
        else:
            for e in range(len(sources)):  # driver-loop: over the blocks that move
                unsafe_memcpy(dest=wider.at().unsafe_offset(places[e]), src=self.run.s.at().unsafe_offset(sources[e]),
                              count=counts[e])
        self.run.s = wider^
        self.run.q = SearchWords[DType.int32, Self.DEVICE](self.q.copy())
        var rooms = List[Int](capacity=len(places))
        for e in range(1, len(places)):  # small-loop(the tapes: where each says the room it now has)
            rooms.append(places[e] + UH_WORDS + AT_ROOM)
        self.run.write_each(rooms, List[Float32](length=len(rooms), fill=int_word(self.rows)), 1)  # (one wait, not one a tape)


def _answer_row(mut program: AskedProgram, base: Int, at: Int, n: Int, seed: Lent, gradient: Bool) raises:
    """The row at word `at` of the buffer at `base` answered where it lies: its point is the program's variables, its
    answer's words the value's and, behind it, the gradient's. One call of the library."""
    var args = program.args()
    program.replay[0].evaluate_slots(Lent(base, at + 1), args, Lent(base, at + 1 + 2 * n), Lent(base, at + 2 + 2 * n), seed,
                                     gradient)
    _ = len(program.words)


def _answer_second(mut program: AskedProgram, base: Int, at: Int, n: Int) raises -> Bool:
    """The row at word `at`, an ASK_SECOND, answered where it lies (lane w1401): its point and its direction are the
    row's own words, its answer's first n words take H v and the next one the program's value (usermodel/replay.mojo
    `second_slots`: one call of the library). False: the replay refused the second derivative, in words that name the
    function; nothing of the row's answer is to be read (`AskedSolve._no_second`). THAT REFUSAL ALONE, which carries its own
    word (usermodel/replay.mojo `replay_no_second`): every other error ends the solve as it is.
    WITH THE CALLER'S hessp (audit w1408) the product is that program's answer at (x, p): the row's point and direction are
    its variables where they lie, one behind the other. Its errors are its own: no fall back."""
    var args = program.args()
    var served = True
    if len(program.given) > 0:  # (one length test a product)
        var into = Lent(base, at + 1 + 2 * n)
        program.given[0].evaluate_slots(Lent(base, at + 1), args, into, into, into, False)
        _ = len(program.words)
        return served
    try:
        program.replay[0].second_slots(Lent(base, at + 1), args, Lent(base, at + 1 + 3 * n), Lent(base, at + 1 + n),
                                       Lent(base, at + 1 + 2 * n), 0, 0, 1)
    except refused:
        if not replay_no_second(String(refused)):
            raise refused^
        served = False
    _ = len(program.words)
    return served


def _lay_tapes(mut q: List[Int32], objective: AskedProgram, eq: AskedProgram, iq: AskedProgram, n: Int, rows: Int) -> Int:
    """The places of a problem's tapes of `rows` rows into the AK_* words; the words they hold together."""
    var at = 0
    q[AK_TAPE_AT] = Int32(at)
    if objective.on:
        at += ask_tape_words(n, objective.answer, rows)
    q[AK_TAPE_AT + 1] = Int32(at)
    if eq.on:
        at += ask_tape_words(n, eq.answer, rows)
    q[AK_TAPE_AT + 2] = Int32(at)
    if iq.on:
        at += ask_tape_words(n, iq.answer, rows)
    q[AK_TAPE_WORDS] = Int32(at)
    return at
