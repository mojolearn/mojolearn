# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROGRAMS OF A SOLVE THAT CALL THE LIBRARY, HELD AND RUN (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): what the finders over one number (optimize/asked_one.mojo) and the steppers (optimize/asked_stepper.mojo) share of
the replay route. A program with a function node (a `Session.function`) has no plan for the point evaluator; it is run by a
Session of its own through usermodel/replay.mojo `ProgramReplay` (its first note is the contract), called HERE ALONE for
these families.

  GivenProgram        a program of a call as its state holds it, by the ONE state lookup the call made for it before a program
                      could call the library: its plan, or that it has none, and only then whether it calls the library
  asked_calls         that question alone: whether a UserObjective's program calls the library
  AskedProgram        such a call's program, whether it calls the library or not: the path it was saved to, the words of
                      each input and of the output
  asked_plan          the plan that stands in its place in the entries' own checks: a header of no instruction, whose
                      counts are the program's (its output's words, one word of scratch); `asked_stands` knows one
  LentWords          words of the call's own kept where the session runs, which the points, the args and the answers of a
                      replay are lent out of
  AskedRuns           the programs of one call, each in its session, replayed on lent words; closed by `close`

WHERE ONE PROGRAM OF A CALL CALLS THE LIBRARY, ALL ITS PROGRAMS ARE REPLAYED: one route a call, no program in both.

CARE: once a call: the sessions and the programs. Once an evaluation: one call of the library. State: none beyond the
sessions and words these values own. UNSAFE MEMORY OPERATIONS: the addresses of this call's own words, handed to the replay
as its contract has them; a CPU library's words copied through their address (`LentWords`)."""
from std.memory import ArcPointer, unsafe_memcpy
from max.gpu.host import DeviceBuffer
from checks.numerics import _nd_nan
from core.cluster_member_words import member_words_f32_slots
from core.device_lent import device_view, lent_home_counted
from core.device_zero import enqueue_fill
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.session_context import sequence_ctx
from autograd.program_literals import ProgramLiterals
from bayes.bayes_schema import BAYES_USER_HEAD
from optimize.asked_run import AskedObjective, asked_form  # lane w1261: the derived forms
from optimize.fn_shared import opt_objective_packed, opt_objective_plan
from usermodel.arith import UF32P, int_word
from usermodel.lower import um_plan_header, um_record_asked, um_record_file
from usermodel.replay import Lent, ProgramReplay
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS,
    UH_VERSION, UH_WORDS, UM_MAGIC, UM_VERSION,
)


def asked_calls(handle: Int) raises -> Bool:
    """Whether the program of the UserObjective state `handle` holds a function node. 0, a state of another class, a
    program given as its record or as a derived form: False, and whatever refuses them refuses them in its own words."""
    if handle == 0:
        return False
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        return False
    ref w = record.words
    var count = Int(w[1]) if len(w) > 1 else 0
    if count >= 1 and len(w) >= BAYES_USER_HEAD + member_words_f32_slots(count):
        return False  # its plan is packed: the point evaluator's
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] != "program":
            continue
        if record.values[k].kind == SCHEMA_VALUE_TEXT and len(record.values[k].texts) == 2:
            # lane w1261: a derived form [form, path] of a program that calls the library is replayed too (the door
            # answers the form from the program's own replay and pulls: usermodel/replay.mojo THE DERIVED FORMS)
            var formed = AskedObjective()
            asked_form(record.values[k].texts[0], record.values[k].texts[1], formed)
            return formed.on
        if record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
            return False
        var saved = um_record_file(record.values[k].text)
        return um_record_asked(saved.ints, saved.what).asks
    return False


struct GivenProgram(Movable):
    """A program of a call, `handle` its UserObjective's (0: not given): `packed`, with its plan, where the construction
    lowered it (optimize/fn_shared.mojo `opt_objective_packed`). Once a program; the plan is taken once (`take`)."""

    var handle: Int
    var packed: Bool
    var plan: List[Float32]
    var wide: ProgramLiterals  # the plan's numbers that float32 rounded (usermodel/lower.mojo `um_widen_plan`): float64's calls read them

    def __init__(out self, handle: Int) raises:
        self.handle = handle
        self.plan = List[Float32]()
        self.wide = ProgramLiterals()
        self.packed = opt_objective_packed(handle, self.plan, self.wide)

    def __init__(out self, handle: Int, var plan: List[Float32]):
        """A plan the call wrote itself from the program of `handle` (optimize/sensitivity_entry.mojo)."""
        self.handle = handle
        self.packed = True
        self.plan = plan^
        self.wide = ProgramLiterals()

    def asks(self) raises -> Bool:
        """Whether it calls the library: read of a program without a plan alone."""
        return not self.packed and asked_calls(self.handle)

    def take(mut self, where: String, wrong: String) raises -> List[Float32]:
        """Its plan; of a program that has none, `opt_objective_plan`'s refusal in its words."""
        if not self.packed:
            return opt_objective_plan(self.handle, where, wrong)
        var plan = List[Float32]()
        swap(plan, self.plan)
        return plan^


struct AskedProgram(Movable):
    """A saved program of a call whose programs are replayed (module note)."""

    var path: String
    var inputs: List[Int]
    var outputs: Int

    def __init__(out self, handle: Int, name: String, where: String) raises:
        """The program of the UserObjective `handle`, which the caller gave as `name`: its record read once."""
        self.path = String("")
        self.inputs = List[Int]()
        self.outputs = 0
        var entry = member_state_find(handle)
        ref record = entry[].record
        if record.name != "UserObjective":
            raise Error("TypeError: " + where + ": " + name + " must be a mojolearn.optimize.UserObjective (got " + record.name + ")")
        for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
            if record.keys[k] != "program":
                continue
            if record.values[k].kind == SCHEMA_VALUE_TEXT and len(record.values[k].texts) == 2:
                # lane w1261: a derived form [form, path]: its place, and the form's own inputs and outputs
                var formed = AskedObjective()
                asked_form(record.values[k].texts[0], record.values[k].texts[1], formed)
                if formed.on:
                    self.path = formed.path.copy()
                    self.outputs = formed.outputs
                    swap(self.inputs, formed.inputs)
                    return
            if record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
                raise Error("ValueError: " + where + ": the program of " + name + " must be given as the path it was saved to: "
                            + "another program of this call calls functions of the library (Session.function), so every "
                            + "one is run from its file")
            self.path = record.values[k].text.copy()
        if self.path.byte_length() == 0:
            raise Error("TypeError: " + where + ": the UserObjective of " + name + " names no saved program (pass the path "
                        + "a program was saved to: mojolearn.ops Program.save)")
        var saved = um_record_file(self.path)
        var found = um_record_asked(saved.ints, saved.what)
        if found.outputs < 1 or len(found.inputs) < 1:
            raise Error("ValueError: " + where + ": the program of " + name + " must have one output and one input or more")
        self.outputs = found.outputs
        swap(self.inputs, found.inputs)

    def words(self) -> Int:
        """The words of every input together."""
        var total = 0
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            total += self.inputs[k]
        return total


def asked_plan(d: Int, outputs: Int) -> List[Float32]:
    """The header that stands where a replayed program's plan would (module note): d variables, `outputs` values, no
    instruction, no input's table, one word of scratch and one constant, a NaN, which is its answer: the point evaluator,
    handed it by a mistake, answers NaN and writes nothing."""
    var plan = List[Float32](length=UH_WORDS + 1, fill=Float32(0.0))
    plan[UH_MAGIC] = int_word(UM_MAGIC)
    plan[UH_VERSION] = int_word(UM_VERSION)
    plan[UH_NINST] = int_word(0)
    plan[UH_SLOTS] = int_word(1)
    plan[UH_D] = int_word(d)
    plan[UH_NIN] = int_word(0)
    plan[UH_INST] = int_word(UH_WORDS)
    plan[UH_CONST] = int_word(UH_WORDS)
    plan[UH_NCONST] = int_word(1)
    plan[UH_OUT] = int_word(-1)
    plan[UH_OUTN] = int_word(outputs)
    plan[UH_OUT_ROWS] = int_word(1)
    plan[UH_OUT_COLS] = int_word(outputs)
    plan[UH_WORDS] = _nd_nan()
    return plan^


def asked_stands(plan: List[Float32]) -> Bool:
    """Whether a plan of a finder over one number is `asked_plan`'s header: a program has an input, the header none. One
    word read."""
    return um_plan_header(plan, UH_NIN) == 0


struct LentWords(Movable):
    """float32 words of a call's own, kept where the session runs: device words on a GPU library, a host list on the CPU
    library. What a replay reads and writes is lent out of one of these (`at`), so no host address reaches a GPU library's."""

    var home: List[Float32]
    var there: List[DeviceBuffer[DType.float32]]
    var count: Int

    def __init__(out self, var words: List[Float32], room: Int = 0) raises:
        """`words`, then `room` words that are written before they are read. Waits for the upload."""
        self.count = max(len(words) + room, 1)
        self.there = List[DeviceBuffer[DType.float32]]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            words.resize(self.count, Float32(0))
        else:
            self.there.append(sequence_ctx().enqueue_create_buffer[DType.float32](self.count))
        self.home = words^
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.write(0, self.home)

    def base(self) -> Int:
        """The address of word 0, where the session runs."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Int(self.home.unsafe_ptr())
        else:
            return Int(self.there[0].unsafe_ptr())

    def at(self, word: Int) -> Lent:
        return Lent(self.base(), word)

    def write(self, at: Int, words: List[Float32]) raises:
        """The host's `words` into the ones from `at` on. Waits."""
        if len(words) < 1:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            unsafe_memcpy(dest=UF32P(unsafe_from_address=self.base()).unsafe_offset(at), src=words.unsafe_ptr(), count=len(words))
        else:
            var ctx = sequence_ctx()
            var part = self.there[0].create_sub_buffer[DType.float32](at, len(words))
            ctx.enqueue_copy(dst_buf=part, src_ptr=words.unsafe_ptr())
            ctx.synchronize()  # the caller's list is read until here
            _ = part^

    def put(self, at: Int, word: Float32) raises:
        """The one word `at`, before the replay that reads it. On a GPU library a queued fill, which takes the number by value:
        no list is read after the return, so nothing waits (`write` does)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            UF32P(unsafe_from_address=self.base())[unsafe_offset=at] = word
        else:
            var part = self.there[0].create_sub_buffer[DType.float32](at, 1)
            enqueue_fill(sequence_ctx(), part, word)  # (a launch, not a memset: core/device_zero.mojo's note)
            _ = part^  # a view: the words outlive the queue

    def lay(self, at: Int, address: Int, count: Int) raises:
        """The `count` words that lie at device `address` into the ones from `at` on, enqueued: their owner keeps them past the
        call."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var ctx = sequence_ctx()
            var part = self.there[0].create_sub_buffer[DType.float32](at, count)
            var theirs = device_view[DType.float32](ctx, address, count)
            ctx.enqueue_copy(dst_buf=part, src_buf=theirs)
            _ = part^  # (views)
            _ = theirs^

    def words(self, at: Int, count: Int) raises -> List[Float32]:
        """`count` words from `at` on, on the host. Waits."""
        var back = List[Float32](length=count, fill=Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            unsafe_memcpy(dest=back.unsafe_ptr(), src=UF32P(unsafe_from_address=self.base()).unsafe_offset(at), count=count)
        else:
            var ctx = sequence_ctx()
            var part = self.there[0].create_sub_buffer[DType.float32](at, count)
            ctx.enqueue_copy(dst_ptr=back.unsafe_ptr(), src_buf=part)
            ctx.synchronize()
            _ = part^
        return back^

    def longer(mut self, count: Int) raises:
        """The same words with room for `count` in all, copied where they lie."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.home.resize(count, Float32(0))
        else:
            var ctx = sequence_ctx()
            var more = ctx.enqueue_create_buffer[DType.float32](count)
            var head = more.create_sub_buffer[DType.float32](0, self.count)
            ctx.enqueue_copy(dst_buf=head, src_buf=self.there[0])
            ctx.synchronize()  # the shorter words are freed below
            _ = head^
            swap(self.there[0], more)
            _ = more^
        self.count = count


struct AskedRuns(Movable):
    """The replayed programs of one call (module note). `close` ends every session and never raises."""

    var programs: List[ArcPointer[ProgramReplay]]

    def __init__(out self):
        self.programs = List[ArcPointer[ProgramReplay]]()

    def open(mut self, path: String, where: String, variables: Int, points: Int = 0) raises -> Int:
        """One more program, in a session of its own, whose first inputs hold the `variables` words of a point; its place. `points`
        above 0: over that many points in one replay, `variables` then the words of them all (usermodel/replay.mojo MANY POINTS);
        refused, and nothing opened, where the program is not known to treat each point by itself."""
        self.programs.append(ArcPointer(ProgramReplay(path, where, points)))
        self.programs[len(self.programs) - 1][].variables_are(variables)
        return len(self.programs) - 1

    def open_units(mut self, path: String, where: String, variables: Int, units: Int, mapped: List[Bool]) raises -> Int:
        """One more program, MAPPED OVER `units` UNITS by the session's Program.vmap (lane w1301c; usermodel/replay.mojo MANY
        UNITS): `mapped` says which of its inputs carry the units' axis, `variables` the words of the mapped program's
        first inputs (every unit's). Its place. Refused, and nothing opened, where the session refuses to map the program
        (it draws, or writes an operand): the caller then opens it as it was saved (`open`) and replays a unit a call."""
        var replay = ProgramReplay(path, where)
        try:
            replay.over_units(units, mapped)
        except problem:
            replay.close()
            raise problem^
        self.programs.append(ArcPointer(replay^))
        self.programs[len(self.programs) - 1][].variables_are(variables)
        return len(self.programs) - 1

    def value(self, k: Int, point: Lent, args: Lent, value: Lent) raises:
        """Program k's output at `point` and `args`, written at `value`."""
        self.programs[k][].evaluate_slots(point, args, value, value, value, False)

    def value_grad(self, k: Int, point: Lent, args: Lent, value: Lent, gradient: Lent, seed: Lent) raises:
        """Program k's one value at `value` and its gradient in the point's words at `gradient`; `seed`: a word of 1."""
        self.programs[k][].evaluate_slots(point, args, value, gradient, seed, True)

    def jacobian(self, k: Int, point: Lent, args: Lent, value: Lent, window: Lent, rows: Lent, stride: Int) raises:
        """The derivative of program k's m values in the words of the point, value e's row `e stride` words into `rows`: m
        pulls of one replay, each by a unit cotangent of the 2 m words at `window` (usermodel/jacobian.mojo `pull_window`).
        The values at `value`. An input the program does not read has zeros."""
        var m = self.programs[k][].outputs
        self.programs[k][].pull_slots(point, args, value, Lent(window.base, window.at + m), rows, -1, stride, m)

    def pulls(self, k: Int, point: Lent, args: Lent, value: Lent, cotangent: Lent, step: Int, rows: Lent, stride: Int, count: Int) raises:
        """`count` pulls of program k at one replay: pull e's cotangent begins `e step` words from `cotangent`, its gradient in the
        words of the point `e stride` words into `rows`. The values at `value`."""
        self.programs[k][].pull_slots(point, args, value, cotangent, rows, step, stride, count)

    def count_crossings(self) raises:
        """What the programs' own function nodes moved between the host and the device at their last replays, noted on the
        process's hand-off counter, so a session that runs the solve as a node reports it (optimize/asked_run.mojo THE COUNT).
        Once a solve; nothing in a CPU library."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for k in range(len(self.programs)):  # small-loop(the call's programs)
                for _ in range(self.programs[k][].crossed()):  # small-loop(one replay's transfers)
                    lent_home_counted()

    def close(mut self):
        for k in range(len(self.programs)):  # small-loop(the call's programs)
            self.programs[k][].close()
        self.programs.clear()
