# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROGRAMS OF A SOLVE THAT CALL THE LIBRARY, HELD AND RUN (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): what the finders over one number and the steppers share of the replay route. A program with a function node (a
`Session.function`) has no plan for the point evaluator; it is run by a Session of its own (usermodel/replay.mojo
`ProgramReplay`, the one interface used here, and used HERE ALONE for these families).

  asked_calls         whether a UserObjective's program calls the library: decided ONCE when a solve is planned. A program
                      its construction lowered answers at one length word
  AskedProgram        such a call's program, whether it calls the library or not: the path it was saved to, the words of
                      each input and of the output
  asked_plan          the plan that stands in its place in the entries' own checks: a header of no instruction, whose
                      counts are the program's (its output's words, one word of scratch)
  AskedRuns           the programs of one call, each in its session, run at points on the host's word; closed by `close`
  AskedOne            the function of ONE variable of the scalar finders, with its slope and second derivative:
                      an `OptSlopeFn` (optimize/root_body.mojo), as optimize/one_device.mojo `OneFn` is

WHERE ONE PROGRAM OF A CALL CALLS THE LIBRARY, ALL ITS PROGRAMS ARE REPLAYED: one route a call, no program in both.

AskedOne NEEDS NO RUN-AGAIN. The chain of points of a search over one number runs on the host on every column
(optimize/scalar_fn_entry.mojo WHERE THEY RUN), so an evaluation is a call of the library where the point is chosen: N
evaluations are N replays and nothing is asked twice. The program's own work runs where its session runs.

A REPLAY THAT FAILS. `at` and `eval` cannot raise (the bodies run in kernels too): the first refusal's words are kept, every
later evaluation answers NaN without a call, which ends the search, and `finish` raises those words.

CARE: once a call: the sessions and the programs. Once an evaluation: one call of the library (two programs, two calls).
State: none beyond the sessions this value owns. UNSAFE MEMORY OPERATIONS: none of its own."""
from std.memory import ArcPointer
from checks.numerics import _nd_nan
from core.cluster_member_words import member_words_f32_slots
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from bayes.bayes_schema import BAYES_USER_HEAD
from optimize.linalg_body import PF
from optimize.root_body import OptSlopeFn
from usermodel.arith import int_word
from usermodel.lower import um_record_asked, um_record_file
from usermodel.replay import ProgramReplay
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
        if record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
            return False
        var saved = um_record_file(record.values[k].text)
        return um_record_asked(saved.ints, saved.what).asks
    return False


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


struct AskedRuns(Movable):
    """The replayed programs of one call (module note). `close` ends every session and never raises."""

    var programs: List[ArcPointer[ProgramReplay]]

    def __init__(out self):
        self.programs = List[ArcPointer[ProgramReplay]]()

    def open(mut self, path: String, where: String) raises -> Int:
        """One more program, in a session of its own; its place."""
        self.programs.append(ArcPointer(ProgramReplay(path, where)))
        return len(self.programs) - 1

    def value(self, k: Int, inputs: List[Float32]) raises -> List[Float32]:
        """Program k's output at the words of all its inputs."""
        var answer = List[Float32]()
        self.programs[k][].evaluate(inputs, 0, False, 0, answer)
        return answer^

    def value_grad(self, k: Int, inputs: List[Float32], variables: Int) raises -> List[Float32]:
        """Program k's one value, then its gradient in its first `variables` words."""
        var answer = List[Float32]()
        self.programs[k][].evaluate(inputs, 0, True, variables, answer)
        return answer^

    def close(mut self):
        for k in range(len(self.programs)):  # small-loop(the call's programs: at most three)
            self.programs[k][].close()
        self.programs.clear()


def _one_program(handle: Int, name: String, where: String, args: Int) raises -> String:
    """The path of a program of one variable, `args` numbers behind it, that answers one value; refused else."""
    var program = AskedProgram(handle, name, where)
    var d = program.words() - args
    if program.inputs[0] != 1 or d != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + String(program.words()) + " numbers, "
                    + String(program.inputs[0]) + " of them in its first input, and args holds " + String(args)
                    + "; a function of one variable takes one, then args")
    if program.outputs != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(program.outputs)
                    + " values; it must answer one")
    return program.path.copy()


struct AskedOne(Movable, OptSlopeFn):
    """The function of one variable, replayed (module note). `own`: its slope is the program's own gradient; `own2`: the
    second derivative is the gradient of the slope's program; `slope`, `second`: those programs' places (-1: none)."""

    var runs: AskedRuns
    var args: List[Float32]
    var own: Bool
    var own2: Bool
    var slope: Int
    var second: Int
    #: the first refusal's words, once there is one
    var refused: ArcPointer[List[String]]

    def __init__(out self, fun: Int, name: String, args: List[Float32], where: String, own: Bool = False, slope: Int = 0,
                 own2: Bool = False, second: Int = 0) raises:
        """`fun`, `slope`, `second`: the handles of the function, its slope's program and its second derivative's (0: none).
        Every program's inputs are checked before a session is opened. Once per call."""
        self.runs = AskedRuns()
        self.args = args.copy()
        self.own = own
        self.own2 = own2
        self.slope = -1
        self.second = -1
        self.refused = ArcPointer(List[String]())
        var paths = List[String]()
        paths.append(_one_program(fun, name, where, len(args)))
        if slope != 0:
            self.slope = len(paths)
            paths.append(_one_program(slope, String("fprime"), where, len(args)))
        if second != 0:
            self.second = len(paths)
            paths.append(_one_program(second, String("fprime2"), where, len(args)))
        try:
            for k in range(len(paths)):  # small-loop(the call's programs: at most three)
                _ = self.runs.open(paths[k], where)
        except problem:
            self.runs.close()
            raise problem^

    def _inputs(self, t: Float32) -> List[Float32]:
        var words = List[Float32](capacity=1 + len(self.args))
        words.append(t)
        for k in range(len(self.args)):  # small-loop(the caller's args)
            words.append(self.args[k])
        return words^

    def _eval(self, t: Float32, dst: PF) raises:
        """`eval`'s answers; optimize/one_device.mojo `OneFn._eval` has the same places."""
        var inputs = self._inputs(t)
        if self.own:
            var both = self.runs.value_grad(0, inputs, 1)
            dst[unsafe_offset=0] = both[0]
            dst[unsafe_offset=1] = both[1]
        else:
            dst[unsafe_offset=0] = self.runs.value(0, inputs)[0]
        if self.slope >= 0:
            if self.own2:
                var both = self.runs.value_grad(self.slope, inputs, 1)
                dst[unsafe_offset=1] = both[0]
                dst[unsafe_offset=2] = both[1]
            else:
                dst[unsafe_offset=1] = self.runs.value(self.slope, inputs)[0]
        if self.second >= 0:
            dst[unsafe_offset=2] = self.runs.value(self.second, inputs)[0]

    def at(self, t: Float32) -> Float32:
        """The function at t (`OptScalarFn`)."""
        if len(self.refused[]) == 0:
            try:
                return self.runs.value(0, self._inputs(t))[0]
            except problem:
                self.refused[].append(String(problem))
        return _nd_nan()

    def eval(self, t: Float32, dst: PF):
        """The function, its slope and (Halley's) its second derivative at t into dst (`OptSlopeFn`)."""
        if len(self.refused[]) == 0:
            try:
                self._eval(t, dst)
                return
            except problem:
                self.refused[].append(String(problem))
        dst[unsafe_offset=0] = _nd_nan()
        dst[unsafe_offset=1] = _nd_nan()
        dst[unsafe_offset=2] = _nd_nan()

    def finish(mut self) raises:
        """After the search: the sessions end, and the first refusal, if any, is raised in its own words."""
        self.runs.close()
        if len(self.refused[]) > 0:
            raise Error(self.refused[][0])
