# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM REPLAYED AT A POINT (lane w1245, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): what
answers an ask of usermodel/asked.mojo between two runs of a solver. The program is run by a Session of its own, as any
caller runs it, so every node of it is the library's own call: an operation of the session, or a function of the library
with its own kernels (autograd/function_node.mojo), on this library's column. The gradient is the program's own
backward, so a function it calls is differentiated by that function's rule, and one that has no rule is refused in the
session's words, which name it.

THROUGH THE C FUNCTIONS (core/verify_c.mojo, the entries a Session's function node and the verify use): a
`Session(record=False)`, its `load_program(path)`, the Program's `io_layout`, `run` and `vjp_if`. No module of the
session is imported: in a split library the calls reach the session's unit through the front, as a caller's do.
  value       Program.run(*inputs) -> "output0"
  gradient    Program.vjp_if(condition=the program, otherwise=the program, *inputs, seed 1.0) -> "output0",
              "input_gradient<k>": a scalar program is the one value its own condition needs, and either branch is
              the program, so the call is the program run and differentiated (it is run twice: the condition, the body)

THE INPUTS. A program takes its variables as its first inputs and the caller's args as the others, each at the shape it
was captured with. The words of all of them stand one behind another in one list, the order every solver keeps them in.

HOST WORDS. A run is given host arrays and answers host fields: a Program's run takes a device array only as a caller's
CUDA or ROCm tensor (core/dlpack_in.mojo), never one of the library's own, and `vjp_if` answers host fields. So a point
and its answer cross host memory here, a few words an evaluation; the program's arithmetic runs where the session runs.

CARE: once a solve: the session, the program, its layout. Once an evaluation: one call of the library (two for a
gradient) and its RESULT, freed before the next. State: none beyond the two states this value owns and frees.
UNSAFE MEMORY OPERATIONS: the addresses of the lists a call lends (the C functions take addresses), each list named again
after the call (AGENTS.md part 6)."""
from core.fn_f5_shared import f5_lent
from core.member_abi import MEMBER_F32, MEMBER_I64, MEMBER_OP_PREDICT
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TEXT
from core.result_store import result_at
from core.verify_c import verify_c_call, verify_c_free, verify_c_new, verify_c_result_free

#: the methods' queries (core/schema/nn_session.json; autograd/session_parts.mojo SESSION_Q_*, restated: no module of
#: the session is imported here)
comptime _Q_LOAD_PROGRAM = 28
comptime _Q_RUN = 2000
comptime _Q_VJP_IF = 2005
comptime _Q_IO_LAYOUT = 2022
#: the words of one row of `io_layout`: the rank, eight extents, the element type, an element's bytes, the byte count
comptime _LAYOUT_WORDS = 12


def _call(family: Int, state: Int, query: Int, keys: List[String], values: List[SchemaValue], datas: List[Int],
          ranks: List[Int64], shapes: List[Int], dtypes: List[Int64]) raises -> Int:
    """One method of a state by its query, its arrays by position; the RESULT's handle (the caller frees it)."""
    return verify_c_call(family, state, MEMBER_OP_PREDICT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, keys, values, List[String](),
                         datas, ranks, shapes, dtypes, 0, 0, 0, 0, query + 1)


def _field(handle: Int, name: String) raises -> Int:
    """The index of field `name` of a RESULT, -1 where it has none."""
    var kept = result_at(handle)
    for i in range(len(kept[].arrays)):  # small-loop(a RESULT's fields: a handful)
        if kept[].arrays[i].name == name:
            return i
    return -1


struct ProgramReplay(Movable):
    """A saved program in a session of its own, run at points (module note). `close` frees both."""

    var family: Int
    var session: Int
    var program_family: Int
    var program: Int
    #: each input's extents as the program was captured, one behind another, and where each input's begin
    var extents: List[Int64]
    var extents_at: List[Int]
    var ranks: List[Int64]
    #: each input's words, and those of the one output
    var sizes: List[Int]
    var outputs: Int
    var output_rank: Int
    var where: String

    def __init__(out self, path: String, where: String) raises:
        """The program saved at `path`, loaded once. `where` names the public function in a refusal."""
        self.family = 0
        self.session = 0
        self.program_family = 0
        self.program = 0
        self.extents = List[Int64]()
        self.extents_at = List[Int]()
        self.ranks = List[Int64]()
        self.sizes = List[Int]()
        self.outputs = 0
        self.output_rank = 0
        self.where = where.copy()
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var keys = List[String]()
        keys.append(String("record"))
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
        var family = 0
        self.session = verify_c_new(String("Session"), keys, values, family)
        self.family = family
        var path_keys = List[String]()
        path_keys.append(String("path"))
        var path_values = List[SchemaValue]()
        path_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
        var loaded = 0
        try:
            loaded = _call(self.family, self.session, _Q_LOAD_PROGRAM, path_keys, path_values, none, no_ranks, none,
                           no_ranks)
            var at = _field(loaded, String("program"))
            if at >= 0:
                var kept = result_at(loaded)
                ref field = kept[].arrays[at]
                if field.dtype == MEMBER_I64 and field.count() >= 2:
                    var words = f5_lent[DType.int64](Int(field.data.unsafe_ptr()), 2)
                    self.program_family = Int(words[0])
                    self.program = Int(words[1])
            verify_c_result_free(loaded)
            loaded = 0
            if self.program == 0:
                raise Error("RuntimeError: " + where + ": the session answered no program for '" + path + "'")
            self._layout()
        except problem:
            verify_c_result_free(loaded)
            self.close()
            raise problem^

    def _layout(mut self) raises:
        """The inputs' captured shapes and the output's words, asked once."""
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var handle = _call(self.program_family, self.program, _Q_IO_LAYOUT, List[String](), List[SchemaValue](), none,
                           no_ranks, none, no_ranks)
        try:
            var kept = result_at(handle)
            var ins = _field(handle, String("inputs"))
            var outs = _field(handle, String("outputs"))
            if ins < 0 or outs < 0:
                raise Error("RuntimeError: " + self.where + ": the program's layout holds no inputs or no outputs")
            ref rows = kept[].arrays[ins]
            var n_in = rows.count() // _LAYOUT_WORDS
            var words = f5_lent[DType.int64](Int(rows.data.unsafe_ptr()), n_in * _LAYOUT_WORDS)
            for k in range(n_in):  # small-loop(the program's inputs)
                var rank = Int(words[k * _LAYOUT_WORDS])
                if Int(words[k * _LAYOUT_WORDS + 9]) != 0:
                    raise Error("ValueError: " + self.where + ": input " + String(k) + " of the program holds integer "
                                + "ids; an objective's inputs are float32 values")
                self.ranks.append(Int64(rank))
                self.extents_at.append(len(self.extents))
                var count = 1
                for axis in range(rank):  # small-loop(one input's axes: at most 8)
                    self.extents.append(words[k * _LAYOUT_WORDS + 1 + axis])
                    count *= Int(words[k * _LAYOUT_WORDS + 1 + axis])
                if rank == 0:
                    self.extents.append(Int64(1))  # (a word to point at: a rank of 0 reads none)
                self.sizes.append(count)
            ref answer = kept[].arrays[outs]
            if answer.count() != _LAYOUT_WORDS:
                raise Error("ValueError: " + self.where + ": the program has " + String(answer.count() // _LAYOUT_WORDS)
                            + " outputs; a function a solver evaluates has one")
            var out_words = f5_lent[DType.int64](Int(answer.data.unsafe_ptr()), _LAYOUT_WORDS)
            self.outputs = 1
            self.output_rank = Int(out_words[0])
            for axis in range(Int(out_words[0])):  # small-loop(the output's axes: at most 8)
                self.outputs *= Int(out_words[1 + axis])
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)

    def words(self) -> Int:
        """The words of every input together."""
        var total = 0
        for k in range(len(self.sizes)):  # small-loop(the program's inputs)
            total += self.sizes[k]
        return total

    def _answer(self, handle: Int, name: String, count: Int, mut dst: List[Float32], must: Bool) raises -> Bool:
        """`count` float32 words of field `name` of a RESULT appended to `dst`; False where the RESULT has no such field
        (`must`: refused)."""
        var at = _field(handle, name)
        if at < 0:
            if must:
                raise Error("RuntimeError: " + self.where + ": the program's run answered no '" + name + "'")
            return False
        var kept = result_at(handle)
        ref field = kept[].arrays[at]
        if field.dtype != MEMBER_F32 or field.count() != count:
            raise Error("RuntimeError: " + self.where + ": the program's '" + name + "' holds " + String(field.count())
                        + " values; " + String(count) + " were expected")
        var given = f5_lent[DType.float32](Int(field.data.unsafe_ptr()), count)
        for e in range(count):  # small-loop(an answer's words: a program's output or its gradient at one point)
            dst.append(given[e])
        return True

    def evaluate(self, inputs: List[Float32], at: Int, want_grad: Bool, variables: Int,
                 mut answer: List[Float32]) raises:
        """The program at the inputs whose words are inputs[at ..] (`words()` of them): its output's words appended to
        `answer`; with `want_grad`, then its gradient in its first `variables` words (the inputs that hold them, whole).
        One call of the library."""
        var datas = List[Int]()
        var shapes = List[Int]()
        var dtypes = List[Int64]()
        var ranks = self.ranks.copy()
        var first = at
        for k in range(len(self.sizes)):  # small-loop(the program's inputs)
            datas.append(Int(inputs.unsafe_ptr()) + 4 * first)
            shapes.append(Int(self.extents.unsafe_ptr()) + 8 * self.extents_at[k])
            dtypes.append(Int64(MEMBER_F32))
            first += self.sizes[k]
        var handle = 0
        if not want_grad:
            handle = _call(self.program_family, self.program, _Q_RUN, List[String](), List[SchemaValue](), datas, ranks,
                           shapes, dtypes)
            _ = len(inputs)  # read through its address during the call
            try:
                _ = self._answer(handle, String("output0"), self.outputs, answer, True)
            except problem:
                verify_c_result_free(handle)
                raise problem^
            verify_c_result_free(handle)
            return
        if self.outputs != 1:
            raise Error("ValueError: " + self.where + ": the program answers " + String(self.outputs) + " values; a "
                        + "gradient is asked of a program that answers one")
        # the seed of the one output: 1.0, in the output's own shape (one element: its extents are ones)
        var seed: List[Float32] = [1.0]
        var ones = List[Int64](length=8, fill=Int64(1))
        datas.append(Int(seed.unsafe_ptr()))
        shapes.append(Int(ones.unsafe_ptr()))
        dtypes.append(Int64(MEMBER_F32))
        ranks.append(Int64(self.output_rank))
        var keys = List[String]()
        keys.append(String("condition"))
        keys.append(String("otherwise"))
        var values = List[SchemaValue]()
        for _ in range(2):  # small-loop(the two programs of the choice: this one, twice)
            var held = List[Int64](length=1, fill=Int64(self.program))
            values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, held^, List[String]()))
        handle = _call(self.program_family, self.program, _Q_VJP_IF, keys, values, datas, ranks, shapes, dtypes)
        _ = len(inputs)  # read through their addresses during the call
        _ = len(seed)
        _ = len(ones)
        try:
            _ = self._answer(handle, String("output0"), 1, answer, True)
            var left = variables
            for k in range(len(self.sizes)):  # small-loop(the inputs that hold the variables)
                if left <= 0:
                    break
                if self.sizes[k] > left:
                    raise Error("ValueError: " + self.where + ": the variables end inside input " + String(k) + " of the "
                                + "program; its variables are its first inputs, whole, and args the others")
                if not self._answer(handle, "input_gradient" + String(k), self.sizes[k], answer, False):
                    for _ in range(self.sizes[k]):  # small-loop(an input the output does not read: its gradient is 0)
                        answer.append(Float32(0.0))
                left -= self.sizes[k]
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)

    def close(mut self):
        """The program and its session freed; never raises (a release path)."""
        try:
            if self.program != 0:
                verify_c_free(self.program_family, self.program)
            self.program = 0
            if self.session != 0:
                verify_c_free(self.family, self.session)
            self.session = 0
        except:
            self.program = 0
            self.session = 0
