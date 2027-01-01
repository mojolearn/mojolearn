# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF A ROOT FINDING CALL WHOSE PROGRAM CALLS THE LIBRARY (lane w1255, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the host side of the asking instance of optimize/roots_body.mojo, for root,
fsolve, fixed_point and nonlin's functions of their own names.

  asked_program   the program of a call: its plan, or, of one with a function node, the header of its counts
                  (usermodel/jacobian.mojo `replayed_plan`) with where it is saved in `asked`. Decided once a call
  RootAsks        where the starts' words lie in the run's `s`, and the rounds: one launch of the unit over the starts, their
                  flag words read, each pending start's program replayed at the point in its tape's row and answered there

EVERYTHING LIES IN `s` (optimize/search_run.mojo), which lasts for the call: behind the answers the flags, then the inputs
that are no variable, the pulls' window, a tape's first words and a place for the outputs nobody reads, then each start's own
words, its tape and its scratch. On a GPU library they are device words and stay there; on the CPU library a host list, by
the same statements.

WHAT CROSSES THE HOST: a round, RA_LEN flag words a start; once a call, the args (but for ones that lie on the device, which are
copied there), the window and the tape's first words up.

WHAT A ROUND COSTS: one launch over the starts that are not done (a start that ended returns at its first word) and, a
pending start, one replay: a value, a pull, or a Jacobian (one pull a row). A run begins at the start's last boundary; the
evaluations read again are stated per method in optimize/roots_body.mojo.

CARE: reached only by a program with a function node. State: none (the session and its program are the call's own, closed
on every path). UNSAFE MEMORY OPERATIONS: the address of the run's `s` as `Lent`, whose run outlives the rounds."""
from core.device_lent import device_view  # lane w1318
from optimize.asked_programs import GivenProgram
from optimize.asked_run import AskedObjective, asked_objective_of
from optimize.fn_shared import opt_with_args_laid
from optimize.lent_parts import LentParts
from optimize.roots_body import (
    RA_ASKED, RA_DIVERGED, RA_KIND, RA_LEN, RA_ROW, RA_STATUS, RQ_ASK_FLAGS, RQ_ASK_HEAD, RQ_ASK_HEAD_WORDS, RQ_ASK_LEN,
    RQ_ASK_OWN, RQ_ASK_PUSHES, RQ_ASK_STRIDE, RQ_ASK_TAPE, asked_answer, asked_rows,
)
from optimize.search_request import SearchCall
from optimize.search_run import SearchRun
from usermodel.arith import word_int
from usermodel.asked import ASK_VALUE, AT_HEAD, ask_row_at, ask_tape_begin, ask_tape_words
from usermodel.asked_vector import ASK_JACOBIAN, ASK_PULL, ASK_PUSH
from usermodel.jacobian import ProgramDerivatives, pull_window, replayed_plan
from usermodel.replay import Lent, replay_no_second
from usermodel.words import UH_WORDS


#: lane w1261: what begins the error of a product J v the program's rules refuse (`RootAsks._answer`): the entry reads it
#: once a call and solves again with the Jacobian asked whole (optimize/root_fn_entry.mojo)
comptime PRODUCT_REFUSED = "the product J v is not served: "


def asked_program(call: SearchCall, slot: Int, name: String, mut asked: AskedObjective, mut bound: LentParts) raises -> List[Float32]:
    """The program in int `slot` of the call (module note). Once a call: one state lookup of a program that has a plan, as
    `SearchCall.program` makes it; whether it calls the library is asked of one that has none alone (audit w1253a).
    `bound` (lane w1318): args given as a tensor that lies on the device, their places in the plan, which holds zeros there;
    of a program that calls the library they are `asked`'s own, zeros in its `args` likewise (`RootAsks._rounds`)."""
    var given = GivenProgram(call.q[unsafe_offset=slot])
    if given.packed:
        var numbers = call.args_behind(bound)
        return opt_with_args_laid(given.take(call.where, name), numbers, call.where, bound)
    if given.handle != 0:
        asked = asked_objective_of(given.handle)
    if not asked.on:
        return call.program(slot, name)  # (its refusal in its words)
    var args = call.args_behind(asked.bound)
    asked.args = asked.bound.whole(args) if asked.bound.any() else args^
    var variables = -len(asked.args)
    for k in range(len(asked.inputs)):  # small-loop(the program's inputs)
        variables += asked.inputs[k]
    return replayed_plan(variables, asked.outputs)


struct RootAsks(Movable):
    """One call's words in `s` (module note)."""

    var n: Int
    var count: Int
    var answer: Int  # the words of a row's answer
    var rows: Int
    var tape: Int    # the words of a tape
    var flags: Int   # where each part begins
    var args: Int
    var window: Int
    var head: Int
    var spare: Int
    var own: Int
    var stride: Int
    var words: Int   # s, whole
    var pushes: Int  # lane w1261: above 0: krylov's products are asked one by one

    def __init__(out self, method: Int, search: Int, n: Int, count: Int, args: Int, answers: Int, scratch: Int,
                 pushes: Int = 0):
        """`answers`: the words of the starts' answers, which s begins with; `scratch`: one start's (`root_scratch`);
        `pushes` (lane w1261): optimize/roots_body.mojo `asked_pushes` of the call, the products krylov asks one by one."""
        self.n = n
        self.count = count
        self.pushes = pushes
        self.answer = asked_answer(method, n, pushes)
        self.rows = asked_rows(method, search, pushes)
        self.tape = ask_tape_words(n, self.answer, self.rows)
        self.flags = answers
        self.args = self.flags + count * RA_LEN
        self.window = self.args + args
        self.head = self.window + 2 * n
        self.spare = self.head + UH_WORDS + AT_HEAD
        self.own = self.spare + n
        self.stride = self.tape + scratch
        self.words = self.own + count * self.stride

    def say(self, mut q: List[Int32], where: String) raises:
        """The places as the ints behind the call's own."""
        if self.words > 2147483647:
            raise Error("MemoryError: " + where + ": " + String(self.count) + " starts of " + String(self.n)
                        + " variables whose program is replayed need " + String(self.words) + " words")
        q.resize(RQ_ASK_LEN, Int32(0))
        q[RQ_ASK_FLAGS] = Int32(self.flags)
        q[RQ_ASK_OWN] = Int32(self.own)
        q[RQ_ASK_STRIDE] = Int32(self.stride)
        q[RQ_ASK_TAPE] = Int32(self.tape)
        q[RQ_ASK_HEAD] = Int32(self.head)
        q[RQ_ASK_HEAD_WORDS] = Int32(UH_WORDS + AT_HEAD)
        q[RQ_ASK_PUSHES] = Int32(1 if self.pushes > 0 else 0)

    def run[OP: Int, DEVICE: Bool](self, r: SearchRun[DEVICE], asked: AskedObjective, where: String) raises:
        """The rounds, until every start has ended; its answers are then where a single launch leaves them."""
        var program = ProgramDerivatives(asked.path, where, self.n)
        try:
            self._rounds[OP, DEVICE](r, asked, where, program)
            program.count_crossed()
        except problem:
            program.close()
            raise problem^
        program.close()

    def _rounds[OP: Int, DEVICE: Bool](self, r: SearchRun[DEVICE], asked: AskedObjective, where: String,
                                       mut program: ProgramDerivatives) raises:
        if program.m != self.n:
            raise Error("RuntimeError: " + where + ": the program answers " + String(program.m) + " values; "
                        + String(self.n) + " were read from its file")
        var first = asked.args.copy()
        first.extend(pull_window(self.n))
        var tape = ask_tape_begin(self.n, self.n, self.answer, self.rows)
        for e in range(UH_WORDS + AT_HEAD):  # small-loop(a tape's first words, once a call)
            first.append(tape[e])
        r.write(self.args, first)
        comptime if DEVICE:
            for k in range(len(asked.bound.at)):  # small-loop(args that lie on the device: none or one array)
                # (lane w1318: copied into their place on the queue the rounds run on, before the first one)
                var source = device_view[DType.float32](r.ctx[0], asked.bound.address[k], asked.bound.count[k])
                var place = r.s.held[0].create_sub_buffer[DType.float32](self.args + asked.bound.at[k], asked.bound.count[k])
                r.ctx[0].enqueue_copy(dst_buf=place, src_buf=source)
                _ = place^  # views: the run's words and the lender's outlive the rounds
                _ = source^
        var base = Int(r.s.at())
        program.lent(Lent(base, self.args), Lent(base, self.window))
        while True:  # driver-loop: over the rounds of one call (one an evaluation the longest solve asks)
            r.run[OP](self.count)
            var said = r.words(self.flags, self.count * RA_LEN)
            var pending = 0
            for t in range(self.count):  # driver-loop: over the starts (their flags; a replay where one is pending)
                var status = word_int(said[t * RA_LEN + RA_STATUS])
                if status == RA_DIVERGED:
                    raise Error("RuntimeError: " + where + ": start " + String(t) + " asked another point than the one its "
                                + "earlier run asked at the same evaluation; the answers kept for it are another "
                                + "point's, so the solve is not continued")
                if status != RA_ASKED:
                    continue
                pending += 1
                self._answer(program, base, t, word_int(said[t * RA_LEN + RA_KIND]), word_int(said[t * RA_LEN + RA_ROW]), where)
            if pending == 0:
                return

    def _answer(self, mut program: ProgramDerivatives, base: Int, t: Int, kind: Int, row: Int, where: String) raises:
        """The program replayed for the pending ask of start t, its answer written into the ask's row."""
        var n = self.n
        var at = self.own + t * self.stride + ask_row_at(n, self.answer, row)
        var point = Lent(base, at + 1)
        var into = Lent(base, at + 1 + 2 * n)
        if kind == ASK_VALUE:
            program.value(point, into)
        elif kind == ASK_PULL:
            program.pull(point, Lent(base, at + 1 + n), Lent(base, self.spare), into)
        elif kind == ASK_JACOBIAN:
            program.jacobian(point, into, Lent(base, at + 1 + 3 * n), n)
        elif kind == ASK_PUSH:
            # lane w1261: J v, v the row's direction words; the values go where nobody reads them. A refusal (a rule of the
            # program that is first order alone) is marked, so that the entry solves again with the matrix; any other error
            # goes out as it is (audit w1408)
            try:
                program.push(point, Lent(base, at + 1 + n), Lent(base, self.spare), into)
            except refused:
                if not replay_no_second(String(refused)):
                    raise refused^
                raise Error(String(PRODUCT_REFUSED) + String(refused))
        else:
            raise Error("RuntimeError: " + where + ": start " + String(t) + " asked a kind of evaluation (" + String(kind)
                        + ") that the rounds do not answer")
