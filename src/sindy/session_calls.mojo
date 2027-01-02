# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SESSION OF OPERATIONS ASKED BY ITS PUBLIC METHODS, through the C interface as a caller asks it (usermodel/replay.mojo does the same for a saved
program): what a fit of an equation is composed in. The session's own operations, the library's functions as its nodes, the derivative of a
graph of them and Program.fit's training loop are all its own; nothing of it is imported, so an edit of it rebuilds nothing here. The analyses of a
named model compose in it too (equations/estimate.mojo): this file is the interface, and imports nothing of sindy. A method is
asked by its NAME, whose number the library's own table answers (core/verify_c.mojo `verify_c_method`), so none is written down here.

CARE: a call each, once a fit; the training loop is inside one call (`train`), and the integration inside it is the solver's own launch.
State: a session and a program, which this value owns; `close` frees both, on every way out. Unsafe memory operations: the addresses of
lists a call lends, each named again after the call."""
from core.fn_f5_shared import f5_lent
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from core.native_json_value import json_float_text
from core.result_store import RESULT_DTYPE_TEXT, result_at
from core.verify_c import verify_c_free, verify_c_method, verify_c_new, verify_c_result_free
from usermodel.lower import UmRecord
from usermodel.replay import _call, _field

comptime _SESSION = "Session"
comptime _PROGRAM = "Program"
#: the place of a method's query among the words `verify_c_method` answers
comptime _QUERY_WORD = 6
#: the methods a loss is written in (`one`, `two`, `ask`), by their names
comptime ASK_ADD = "add"
comptime ASK_SUB = "sub"
comptime ASK_MUL = "mul"
comptime ASK_SIGMOID = "sigmoid"
comptime ASK_SOFTPLUS = "softplus"
comptime ASK_SUM = "sum"
comptime ASK_MEAN = "mean"
comptime ASK_MSE = "mse_loss"
comptime ASK_WHERE = "where"
comptime ASK_EQ = "eq"
comptime ASK_RECIPROCAL = "reciprocal"
comptime ASK_SQUARE = "square"
comptime ASK_OPTIMIZER = "optimizer"


def record_text(record: UmRecord) -> String:
    """The JSON of a program's three lists, as a node of a session holds a program by its words (optimize/rule_arguments.mojo)."""
    var text = String("[[")
    for k in range(len(record.ints)):  # driver-loop: over a small program's words
        text += (", " if k > 0 else "") + String(Int(record.ints[k]))
    text += "], ["
    for k in range(len(record.floats)):  # as above
        text += (", " if k > 0 else "") + json_float_text(Float64(record.floats[k]))
    text += "], ["
    for k in range(len(record.params)):  # as above
        text += (", " if k > 0 else "") + json_float_text(Float64(record.params[k]))
    return text + "]]"


def array_text(values: List[Float64]) -> String:
    """A list of numbers as the JSON of an array argument."""
    var text = String("{\"@array\": [")
    for k in range(len(values)):  # small-loop(a solver's times, a bound a number)
        text += (", " if k > 0 else "") + json_float_text(values[k])
    return text + "]}"


def _query(owner: String, method: String) raises -> Int:
    return verify_c_method(owner, method)[_QUERY_WORD]


def whole_value(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def real_value(value: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, value, String(""))


def text_value(var text: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)


def truth_value(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def list_value(values: List[Int]) -> SchemaValue:
    """Whole numbers, one behind another: a shape, or tensors."""
    var numbers = List[Float64](capacity=len(values))
    for k in range(len(values)):  # small-loop(a shape's axes, a call's tensors)
        numbers.append(Float64(values[k]))
    var made = SchemaValue(numbers^)
    for k in range(len(values)):  # small-loop(as above)
        made.exact.append(Int64(values[k]))
    return made^


struct Answered(Movable):
    """The tensors a function of the library answered in the session, and their names."""

    var tensors: List[Int]
    var names: List[String]

    def __init__(out self):
        self.tensors = List[Int]()
        self.names = List[String]()

    def at(self, name: String) raises -> Int:
        for k in range(len(self.names)):  # small-loop(a function's answers)
            if self.names[k] == name:
                return self.tensors[k]
        raise Error("RuntimeError: mojolearn sindy entry: the function answered no '" + name + "'")


struct SessionCalls(Movable):
    """A session, and the one program captured in it."""

    var family: Int
    var state: Int
    var program_family: Int
    var program: Int

    def __init__(out self, records: Bool) raises:
        """`records`: a session whose operations are differentiated; else one they are captured in."""
        self.program_family = 0
        self.program = 0
        var family = 0
        self.state = verify_c_new(String(_SESSION), [String("record")], [truth_value(records)], family)
        self.family = family

    def close(mut self):
        """The program, then its session, freed; never raises (a release path)."""
        var program = self.program
        var state = self.state
        self.program = 0
        self.state = 0
        try:
            if program != 0:
                verify_c_free(self.program_family, program)
            if state != 0:
                verify_c_free(self.family, state)
        except:
            pass

    def _asked(self, method: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
        """A method without arrays; its RESULT, which the caller frees."""
        return _call(self.family, self.state, _query(String(_SESSION), method), keys, values, List[Int](), List[Int64](), List[Int](), List[Int64]())

    def _whole_of(self, handle: Int, name: String) raises -> List[Int]:
        """The whole numbers of one field of a RESULT, which is freed."""
        var made = List[Int]()
        try:
            var at = _field(handle, name)
            if at < 0:
                raise Error("RuntimeError: mojolearn sindy entry: the session answered no '" + name + "'")
            var kept = result_at(handle)
            ref field = kept[].arrays[at]
            var words = f5_lent[DType.int64](Int(field.data.unsafe_ptr()), len(field.data) // 8)
            for k in range(len(words)):  # small-loop(a call's tensors)
                made.append(Int(words[k]))
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
        return made^

    def ask(self, method: String, keys: List[String], values: List[SchemaValue], name: String = "result") raises -> Int:
        """A method whose answer `name` is one tensor, or one handle."""
        return self._whole_of(self._asked(method, keys, values), name)[0]

    def one(self, method: String, a: Int) raises -> Int:
        return self.ask(method, [String("input")], [whole_value(a)])

    def two(self, method: String, a: Int, b: Int) raises -> Int:
        return self.ask(method, [String("input"), String("other")], [whole_value(a), whole_value(b)])

    def reshape(self, a: Int, dims: List[Int]) raises -> Int:
        return self.ask("reshape", [String("input"), String("shape")], [whole_value(a), list_value(dims)])

    def permute(self, a: Int, axes: List[Int]) raises -> Int:
        return self.ask("permute", [String("input"), String("dims")], [whole_value(a), list_value(axes)])

    def joined(self, parts: List[Int], axis: Int) raises -> Int:
        """The tensors one behind another along `axis`."""
        return self.ask("cat", [String("tensors"), String("dim")], [list_value(parts), whole_value(axis)])

    def picked(self, a: Int, axis: Int, places: List[Int]) raises -> Int:
        """The entries of `a` at `places` of `axis`, in their order."""
        var index = self._array("ids", List[String](), List[SchemaValue](), List[Float32](), places, [len(places)])
        return self.ask("index_select", [String("input"), String("dim"), String("index")], [whole_value(a), whole_value(axis), whole_value(index)])

    def _array(self, method: String, keys: List[String], values: List[SchemaValue], numbers: List[Float32], wholes: List[Int],
               dims: List[Int]) raises -> Int:
        """A method that takes one host array: `numbers`, or where there is none `wholes`. Its tensor."""
        var extents = List[Int64](capacity=len(dims) + 1)
        for k in range(len(dims)):  # small-loop(an array's axes)
            extents.append(Int64(dims[k]))
        extents.append(Int64(1))
        var whole = List[Int32](capacity=len(wholes))
        for k in range(len(wholes)):  # small-loop(places: the times of the observations)
            whole.append(Int32(wholes[k]))
        var real = len(numbers) > 0
        var datas: List[Int] = [Int(numbers.unsafe_ptr()) if real else Int(whole.unsafe_ptr())]
        var ranks: List[Int64] = [Int64(len(dims))]
        var shapes: List[Int] = [Int(extents.unsafe_ptr())]
        var dtypes: List[Int64] = [Int64(MEMBER_F32 if real else MEMBER_I32)]
        var handle = _call(self.family, self.state, _query(String(_SESSION), method), keys, values, datas, ranks, shapes, dtypes)
        _ = len(numbers)  # read through their addresses during the call
        _ = len(whole)
        _ = len(extents)
        return self._whole_of(handle, String("result"))[0]

    def tensor(self, values: List[Float32], dims: List[Int], gradient: Bool) raises -> Int:
        return self._array("tensor", [String("requires_grad")], [truth_value(gradient)], values, List[Int](), dims)

    def function(self, name: String, arguments: String, inputs: List[Int]) raises -> Answered:
        """A function of the library as a node: `arguments` the JSON of its arguments, whose {"@input": k} are `inputs`."""
        var handle = self._asked("function", [String("function"), String("arguments"), String("inputs")],
                                 [text_value(name.copy()), text_value(arguments.copy()), list_value(inputs)])
        var made = Answered()
        try:
            var at = _field(handle, String("names"))
            if at >= 0:
                var kept = result_at(handle)
                ref field = kept[].arrays[at]
                if field.dtype == RESULT_DTYPE_TEXT:
                    var text = List[UInt8]()
                    for b in range(len(field.data)):  # small-loop(the answers' names, each ended by a NUL)
                        if field.data[b] != UInt8(0):
                            text.append(field.data[b])
                            continue
                        made.names.append(String(from_utf8=Span(text)))
                        text.clear()
        except problem:
            verify_c_result_free(handle)
            raise problem^
        made.tensors = self._whole_of(handle, String("outputs"))
        return made^

    def numbers(self, a: Int) raises -> List[Float32]:
        """A tensor's numbers, on the host (a count's too)."""
        var handle = self._asked("numpy", [String("h")], [whole_value(a)])
        var made = List[Float32]()
        try:
            var at = _field(handle, String("array"))
            if at < 0:
                raise Error("RuntimeError: mojolearn sindy entry: the session answered no array of a tensor")
            var kept = result_at(handle)
            ref field = kept[].arrays[at]
            if field.dtype == MEMBER_F32:
                made = f5_lent[DType.float32](Int(field.data.unsafe_ptr()), field.count())
            else:
                var whole = f5_lent[DType.int32](Int(field.data.unsafe_ptr()), field.count())
                for k in range(len(whole)):  # small-loop(a call's counts)
                    made.append(Float32(whole[k]))
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
        return made^

    def backward(self, loss: Int) raises:
        verify_c_result_free(self._asked("backward", [String("loss")], [whole_value(loss)]))

    def gradient(self, a: Int) raises -> List[Float32]:
        return self.numbers(self.ask("grad_tensor", [String("h")], [whole_value(a)]))

    def capture(mut self, given: Int, answer: Int) raises:
        """The operations between the two as the program `train` trains."""
        var inputs: List[Int] = [given]
        var outputs: List[Int] = [answer]
        var words = self._whole_of(self._asked("capture", [String("inputs"), String("outputs")], [list_value(inputs), list_value(outputs)]),
                                   String("program"))
        if len(words) < 2:
            raise Error("RuntimeError: mojolearn sindy entry: the session captured no program")
        self.program_family = words[0]
        self.program = words[1]

    def save(self, path: String) raises:
        """The captured program as the file Program.save writes, without its report: a program that calls the library is run from its file."""
        verify_c_result_free(_call(self.program_family, self.program, _query(String(_PROGRAM), String("save")), [String("path"), String("verify")],
                                   [text_value(path.copy()), truth_value(False)], List[Int](), List[Int64](), List[Int](), List[Int64]()))

    def train(self, rows: List[Float32], dims: List[Int], parameters: List[Int], optimizer: Int, epochs: Int, tol: Float64,
              patience: Int) raises -> List[Float64]:
        """Program.fit of the captured program, whose one answer is the loss, on all `rows` at each step; the loss of every step made. `tol`
        not below 0: no further step once the loss has not fallen by it in `patience` steps."""
        var extents = List[Int64](capacity=len(dims))
        for k in range(len(dims)):  # small-loop(an array's axes)
            extents.append(Int64(dims[k]))
        var keys: List[String] = [String("optimizer"), String("parameters"), String("loss"), String("epochs"), String("batch_size"), String("shuffle")]
        var values = List[SchemaValue]()
        values.append(whole_value(optimizer))
        values.append(list_value(parameters))
        values.append(text_value(String("output")))
        values.append(whole_value(epochs))
        values.append(whole_value(dims[0]))
        values.append(truth_value(False))
        if tol >= 0.0:
            keys.append(String("tol"))
            values.append(real_value(tol))
            keys.append(String("n_iter_no_change"))
            values.append(whole_value(patience))
        var datas: List[Int] = [Int(rows.unsafe_ptr())]
        var ranks: List[Int64] = [Int64(len(dims))]
        var shapes: List[Int] = [Int(extents.unsafe_ptr())]
        var dtypes: List[Int64] = [Int64(MEMBER_F32)]
        var handle = _call(self.program_family, self.program, _query(String(_PROGRAM), String("fit")), keys, values, datas, ranks, shapes, dtypes)
        _ = len(rows)  # read through their addresses during the call
        _ = len(extents)
        var curve = List[Float64]()
        try:
            var at = _field(handle, String("loss_curve_"))
            if at >= 0:
                var kept = result_at(handle)
                ref field = kept[].arrays[at]
                curve = f5_lent[DType.float64](Int(field.data.unsafe_ptr()), len(field.data) // 8)
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
        return curve^
