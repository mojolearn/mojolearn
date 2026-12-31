# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM REPLAYED AT A POINT, WHERE THE POINT LIES (lanes w1245 and w1252, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): what answers an ask of usermodel/asked.mojo between two runs of a solver.
The program is run by a Session of its own, as any caller runs it, so every node of it is the library's own call: an
operation of the session, or a function of the library with its own kernels (autograd/function_node.mojo), on this
library's column. The gradient is the program's own backward, so a function it calls is differentiated by that
function's rule, and one that has no rule is refused in the session's words, which name it.

THE CONTRACT (the one interface every solver family calls; lane w1252)

  WHAT A FAMILY PASSES
    ProgramReplay(path, where)     once a solve: the program's file and the public function's name for a refusal
    variables_are(n)               once a solve: its n variables are the program's first inputs, whole
    evaluate_slots(point, args, value, gradient, seed, want_grad)     once an evaluation; each a `Lent`: words `at` on of
                                   the buffer that begins at `base`, in 4-byte words
        point      the variables' words, one input behind another (`variables_are`'s n)
        args       the words of the other inputs, one behind another (not read where the program has none)
        value      where the program's output goes (`outputs` words)
        gradient   where the gradient in the variables goes (n words); read with `want_grad` alone
        seed       `outputs` words of 1.0, the gradient flowing into the output; read with `want_grad` alone
    crossed()                      once a solve, after its last evaluation: what the replays' own function nodes moved
                                   between the host and the device (0 where every one read its arrays where they lay)
    close()                        on every way out
  WHAT IT GETS: the output's words at `value`, and with `want_grad` the gradient's words at `gradient` (zeros for an
    input the output does not depend on), WRITTEN WHEN THE CALL RETURNS (the session waits once inside it). Nothing
    else: no RESULT, no host array. A program that answers more than one value has no gradient here (refused in words).
  WHERE THE WORDS ARE: on a GPU library, device memory of the session's context (core/session_context.mojo: the
    context every family's kernels run on), on NVIDIA, AMD and Apple alike; on the CPU library, host memory. The body
    is one (autograd/program_slots.mojo). A family never passes a host address to a GPU library's replay.
  WHAT A FAMILY KEEPS ALIVE: every buffer it named, from the call to its return; this value until `close`. The session
    names a lender's buffer for the call and forgets it before the call returns, so a buffer may be freed or made again
    between two evaluations.
  WHAT IT MUST NOT ASSUME: that the inputs are read in place. A program one of whose operations may write an operand
    in place is given a device copy of its inputs (autograd/program_slots.mojo `slots_lend`); the words a family lent
    are never written either way.

THROUGH THE C FUNCTIONS (core/verify_c.mojo, the entries a Session's function node and the verify use): a
`Session(record=False)`, its `load_program(path)`, the Program's `io_layout`, `run` and `vjp_if`, and the session's
`function_report`. No module of the session is imported: in a split library the calls reach the session's unit through
the front, as a caller's do. Every array of a call is THE LIBRARY'S OWN LEND (core/device_array_rule.mojo
DEVICE_ARRAY_OWN: the record `device_lend_record` makes, word 4 the words of the lender's buffer before the array), the
destinations marked as arrays the core writes.
  value       Program.run(inputs, [value])
  gradient    Program.vjp_if(condition=the program, otherwise=the program, inputs, [seed], [value], [gradients]): the
              choice is between the program and itself, so the session runs no decision: one recorded replay

CARE: once a solve: the session, the program, its layout, the records of every array of both calls. Once an evaluation:
two words written a record, one call of the library; nothing allocated here. State: none beyond the two states this
value owns and frees. UNSAFE MEMORY OPERATIONS: the addresses of the lists a call lends (the C functions take
addresses), each list named again after the call (AGENTS.md part 6); the addresses a family passes are words, never
made pointers here."""
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_route import DEVICE_ARRAY_WORDS
from core.fn_f5_shared import f5_lent
from core.member_abi import MEMBER_F32, MEMBER_I64, MEMBER_OP_PREDICT
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TEXT
from core.native_json_value import JsonDoc, json_count, json_item, json_member, json_number_int, json_parse
from core.result_store import result_at
from core.verify_c import verify_c_call, verify_c_free, verify_c_new, verify_c_result_free

#: the methods' queries (core/schema/nn_session.json; autograd/session_parts.mojo SESSION_Q_*, restated: no module of
#: the session is imported here)
comptime _Q_LOAD_PROGRAM = 28
comptime _Q_FUNCTION_REPORT = 1265
comptime _Q_RUN = 2000
comptime _Q_VJP_IF = 2005
comptime _Q_IO_LAYOUT = 2022
#: the words of one row of `io_layout`: the rank, eight extents, the element type, an element's bytes, the byte count
comptime _LAYOUT_WORDS = 12
#: capi MOJOLEARN_ARRAY_INOUT (capi/capi_abi.mojo CAPI_ARRAY_INOUT), restated: in an array's dtype word, "the core
#: writes this array"
comptime _ARRAY_INOUT = 512


struct Lent(ImplicitlyCopyable, Movable):
    """Words of a buffer a family keeps where the session runs: from word `at` (4-byte words) of the buffer that
    begins at address `base`."""

    var base: Int
    var at: Int

    def __init__(out self, base: Int, at: Int):
        self.base = base
        self.at = at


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


def _record(mut records: List[Int64], rank: Int, extents: List[Int64], first: Int):
    """One more record behind `records`: a float32 array of `rank` axes whose extents stand in `extents` from `first`
    on. Its address and the words before it are written at each evaluation. Once an array of a solve."""
    var dims = List[Int](capacity=rank)
    for axis in range(rank):  # small-loop(one array's axes: at most 8)
        dims.append(Int(extents[first + axis]))
    var made = device_lend_record(0, MEMBER_F32, dims)
    for w in range(DEVICE_ARRAY_WORDS):  # small-loop(a record's words)
        records.append(made[w])


struct ProgramReplay(Movable):
    """A saved program in a session of its own, replayed on lent slots (module note, THE CONTRACT). `close` frees
    both."""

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
    var output_extents: List[Int64]
    var where: String
    #: how many inputs hold the variables, and their words together (`variables_are`)
    var held: Int
    var variables: Int
    #: THE RECORDS of the arrays of both calls (DEVICE_ARRAY_WORDS words each): the inputs, the seed, the value, the
    #: gradients; and the two calls' blocks, made once (`variables_are`). An evaluation writes two words a record
    var records: List[Int64]
    var none_asked: List[Int64]
    var run_datas: List[Int]
    var run_ranks: List[Int64]
    var run_shapes: List[Int]
    var run_dtypes: List[Int64]
    var vjp_datas: List[Int]
    var vjp_ranks: List[Int64]
    var vjp_shapes: List[Int]
    var vjp_dtypes: List[Int64]
    var vjp_keys: List[String]
    var vjp_values: List[SchemaValue]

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
        self.output_extents = List[Int64](length=8, fill=Int64(1))
        self.where = where.copy()
        self.held = 0
        self.variables = -1
        self.records = List[Int64]()
        self.none_asked = List[Int64](length=1, fill=Int64(0))
        self.run_datas = List[Int]()
        self.run_ranks = List[Int64]()
        self.run_shapes = List[Int]()
        self.run_dtypes = List[Int64]()
        self.vjp_datas = List[Int]()
        self.vjp_ranks = List[Int64]()
        self.vjp_shapes = List[Int]()
        self.vjp_dtypes = List[Int64]()
        self.vjp_keys = List[String]()
        self.vjp_values = List[SchemaValue]()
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
            if Int(out_words[9]) != 0:
                raise Error("ValueError: " + self.where + ": the program's output holds integer words; a function a "
                            + "solver evaluates answers float32 values")
            self.outputs = 1
            self.output_rank = Int(out_words[0])
            for axis in range(Int(out_words[0])):  # small-loop(the output's axes: at most 8)
                self.output_extents[axis] = out_words[1 + axis]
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

    def variables_are(mut self, n: Int) raises:
        """The solve's `n` variables are the program's first inputs, whole (its args the others): which inputs' gradient
        a gradient ask answers. Makes the records and the blocks of both calls. Once a solve, before an evaluation."""
        var count = len(self.sizes)
        var left = n
        self.held = 0
        while left > 0 and self.held < count:  # small-loop(the inputs that hold the variables)
            if self.sizes[self.held] > left:
                raise Error("ValueError: " + self.where + ": the variables end inside input " + String(self.held)
                            + " of the program; its variables are its first inputs, whole, and args the others")
            left -= self.sizes[self.held]
            self.held += 1
        if left != 0:
            raise Error("ValueError: " + self.where + ": the solve has " + String(n) + " variables; the program's "
                        + "inputs hold " + String(self.words()) + " values")
        self.variables = n
        self.records.clear()
        self.records.reserve(DEVICE_ARRAY_WORDS * (2 * count + 2))  # (the records' words do not move after this)
        for k in range(count):  # small-loop(the program's inputs)
            _record(self.records, Int(self.ranks[k]), self.extents, self.extents_at[k])
        _record(self.records, self.output_rank, self.output_extents, 0)  # the seed
        _record(self.records, self.output_rank, self.output_extents, 0)  # the value
        for k in range(count):  # small-loop(the program's inputs: each one's gradient, of no element where not asked)
            if k < self.held:
                _record(self.records, Int(self.ranks[k]), self.extents, self.extents_at[k])
            else:
                _record(self.records, 1, self.none_asked, 0)
        var lent = Int64(device_lend_word(MEMBER_F32))
        var written = Int64(device_lend_word(MEMBER_F32) | _ARRAY_INOUT)
        var at = Int(self.records.unsafe_ptr())
        var shapes_at = Int(self.extents.unsafe_ptr())
        var out_shape = Int(self.output_extents.unsafe_ptr())
        self.run_datas.clear()
        self.run_ranks.clear()
        self.run_shapes.clear()
        self.run_dtypes.clear()
        self.vjp_datas.clear()
        self.vjp_ranks.clear()
        self.vjp_shapes.clear()
        self.vjp_dtypes.clear()
        for k in range(count):  # small-loop(the program's inputs)
            self.run_datas.append(at + 8 * DEVICE_ARRAY_WORDS * k)
            self.run_ranks.append(self.ranks[k])
            self.run_shapes.append(shapes_at + 8 * self.extents_at[k])
            self.run_dtypes.append(lent)
            self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * k)
            self.vjp_ranks.append(self.ranks[k])
            self.vjp_shapes.append(shapes_at + 8 * self.extents_at[k])
            self.vjp_dtypes.append(lent)
        # the run's one destination: the value
        self.run_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (count + 1))
        self.run_ranks.append(Int64(self.output_rank))
        self.run_shapes.append(out_shape)
        self.run_dtypes.append(written)
        # the VJP's seed, then its destinations: the value and each input's gradient
        self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * count)
        self.vjp_ranks.append(Int64(self.output_rank))
        self.vjp_shapes.append(out_shape)
        self.vjp_dtypes.append(lent)
        self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (count + 1))
        self.vjp_ranks.append(Int64(self.output_rank))
        self.vjp_shapes.append(out_shape)
        self.vjp_dtypes.append(written)
        for k in range(count):  # small-loop(the program's inputs: their gradients' destinations)
            self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (count + 2 + k))
            if k < self.held:
                self.vjp_ranks.append(self.ranks[k])
                self.vjp_shapes.append(shapes_at + 8 * self.extents_at[k])
            else:
                self.vjp_ranks.append(Int64(1))
                self.vjp_shapes.append(Int(self.none_asked.unsafe_ptr()))
            self.vjp_dtypes.append(written)
        if len(self.vjp_keys) == 0:
            self.vjp_keys.append(String("condition"))
            self.vjp_keys.append(String("otherwise"))
            for _ in range(2):  # small-loop(the two programs of the choice: this one, twice)
                var program = List[Int64](length=1, fill=Int64(self.program))
                self.vjp_values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, program^, List[String]()))

    def _place(mut self, record: Int, words: Lent, first: Int):
        """Record `record` is the array that begins `first` words into `words`: its address and the words of its
        lender's buffer before it. Two words written."""
        self.records[DEVICE_ARRAY_WORDS * record] = Int64(words.base + 4 * (words.at + first))
        self.records[DEVICE_ARRAY_WORDS * record + 4] = Int64(words.at + first)

    def evaluate_slots(mut self, point: Lent, args: Lent, value: Lent, gradient: Lent, seed: Lent,
                       want_grad: Bool) raises:
        """The program at the variables lent at `point` and the args lent at `args`: its output's words written at
        `value`; with `want_grad`, its gradient in the variables written at `gradient`, `seed` the output's seed (module
        note, THE CONTRACT). One call of the library; written when it returns."""
        if self.variables < 0:
            raise Error("RuntimeError: " + self.where + ": a program is replayed after `variables_are`")
        var count = len(self.sizes)
        var first = 0
        for k in range(count):  # small-loop(the program's inputs: two words each)
            if k < self.held:
                self._place(k, point, first)
            else:
                if k == self.held:
                    first = 0  # (the args begin their own buffer's words)
                self._place(k, args, first)
            first += self.sizes[k]
        self._place(count + 1, value, 0)
        var handle = 0
        if not want_grad:
            handle = _call(self.program_family, self.program, _Q_RUN, List[String](), List[SchemaValue](),
                           self.run_datas, self.run_ranks, self.run_shapes, self.run_dtypes)
            verify_c_result_free(handle)
            return
        if self.outputs != 1:
            raise Error("ValueError: " + self.where + ": the program answers " + String(self.outputs) + " values; a "
                        + "gradient is asked of a program that answers one")
        self._place(count, seed, 0)
        first = 0
        for k in range(count):  # small-loop(the program's inputs: their gradients' places, two words each)
            if k < self.held:
                self._place(count + 2 + k, gradient, first)
                first += self.sizes[k]
            else:
                self._place(count + 2 + k, value, 0)  # (not asked: no element, a place the session never writes)
        handle = _call(self.program_family, self.program, _Q_VJP_IF, self.vjp_keys, self.vjp_values, self.vjp_datas,
                       self.vjp_ranks, self.vjp_shapes, self.vjp_dtypes)
        verify_c_result_free(handle)

    def crossed(self) raises -> Int:
        """What the function nodes of the program's last replay moved between the host and the device: the uploads
        and the downloads its session counted where the bytes moved (Session.function_report), summed over the nodes.
        0: every function of the program read its arrays where they lay. Once a solve."""
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var handle = _call(self.family, self.session, _Q_FUNCTION_REPORT, List[String](), List[SchemaValue](), none,
                           no_ranks, none, no_ranks)
        var total = 0
        try:
            var at = _field(handle, String("report"))
            if at >= 0:
                var kept = result_at(handle)
                ref field = kept[].arrays[at]
                var raw = List[UInt8](capacity=len(field.data))
                for e in range(len(field.data)):  # small-loop(the report's bytes, once a solve)
                    if field.data[e] == 0:
                        break
                    raw.append(field.data[e])
                var doc = JsonDoc()
                var rows = json_parse(doc, raw)
                for i in range(json_count(doc, rows)):  # small-loop(the program's function nodes)
                    var row = json_item(doc, rows, i)
                    total += json_number_int(doc, json_member(doc, row, "uploads"))
                    total += json_number_int(doc, json_member(doc, row, "downloads"))
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
        return total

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
