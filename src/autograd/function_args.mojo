# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAY ARGUMENTS OF A FUNCTION NODE (lane w884, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T7). What a
node's arguments mapping, its SAVED form, holds where the function takes an array (autograd/function_node.mojo
`fn_plan_build` reads the mapping; every other value is core/json_schema_value.mojo's). Nobody writes these marks:
autograd/function_bind.mojo does, from a call written as the reference writes it (lane w885).

  {"@input": i}                         tensor i of the node's inputs
  {"@input": i, "@inplace": true}       tensor i WRITTEN IN PLACE by the function (lane w998: torch.nn.init's tensor,
                                        clip_grad_norm_'s gradients, an out=): the function writes the tensor's own words,
                                        every handle of the tensor reads the new values, and the tensors recorded from its
                                        old ones are refused a backward (autograd/ops_api.mojo `_function_lend_written`)
  {"@input": i, "@complex": true}       tensor i, float32 pairs whose last axis is 2, read as complex64 without that axis
                                        (lane w998, the marker of lanes w916a and w930): the same words, no copy. A tensor
                                        an earlier function answered as complex needs no mark: its field says it
  {"@input": [i, j, k]}                 an ARRAY LIST: tensors i, j and k, in that order (kruskal's samples, waverec's
                                        coefficients); a named list's items are arguments of their own, "graph.atom_ptr"
  {"@sparse": "csr", "data": {"@input": i}, "indices": {"@input": j}, "indptr": {"@input": k}, "shape": [r, c]}
                                        a SPARSE MATRIX by the names of SciPy's parts ("csc" the same three; "coo" data,
                                        row, col). "shape" may be {"@input": m}: the shape an earlier call answered
  {"@text": "word"} or {"@text": [..]}  a TEXT array: one text, or a list of them
  {"@input": i, "@text": "name"}        the TEXT output `name` of the call that made tensor i (a text is no tensor, so it
                                        is named beside one that the same call answered)
  {"@array": 0.5} or {"@array": [..]}   an array of numbers of the call itself (lane w885): read as numpy reads them,
                                        float64, int64 when every one is whole, bool when every one is
  {"@array": [..], "@dtype": 0, "@shape": [2, 3]}
                                        an array of the caller's own (lane w897): its elements in row-major order, its
                                        MOJOLEARN_DTYPE_* and extents, so the function reads it in its own width; a
                                        complex element is two numbers, a float16 or bfloat16 one its 16 bits. It stands
                                        for {"@input": i} as a part of a sparse matrix and a column of a table too
  [marker, marker, ...]                 an array list whose items are any of these
  {"@table": {"a": {"@input": i}, "b": {"@input": j}}}
                                        a TABLE (lane w887): columns by name, each a vector in its own width, as the single
                                        call takes a data frame
  {"@table": ["a", "b"], "@input": i}   a matrix whose columns have these names (an estimator's X)
and, where the function takes a VALUE and not an array (find_peaks' height, lane w885; SciPy's args of optimize.root
and least_squares, lane w883):
  {"@value": i}                         tensor i's words, read at each call, are that call's value: a number for a tensor
                                        of no axis, else an array of its shape (`fn_value_argument` reads the mark,
                                        `fn_view_value` the words; autograd/ops_api.mojo `_function_values` fills the
                                        value), so the argument can carry a gradient where a rule reads it as an input
                                        (optimize/rules_solvers.mojo)

Each part of a sparse matrix is lent as every input is (autograd/ops_api.mojo `_function_lend`): the field an earlier
function answered, in its own width (float64 values, int64 offsets: no copy, no cast), or the tensor's own words; in a
device session, where they lie on the device when the function's array is marked "device_read" (lane w880: the part's
dtype word then carries core/device_write.mojo DEVICE_ARRAY_BIT, as a dense array's does). The
descriptor (core/c_array_block.mojo) says how many elements each part holds, so the core refuses a short part before it
reads one, and the function's own admission checks the rest, as for a single call. Whether the function takes a list, a
sparse matrix or a text there is the call's to say: nothing here knows a function.

CARE: the mapping is read once per node per session; a call builds one descriptor per sparse argument and copies no
element. State: none (a plan keeps a `FnArgs`)."""
from std.memory import bitcast
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, JSON_FALSE, json_kind, json_count, json_item,
    json_member, json_number_int, json_string,
)
from core.json_schema_value import json_integer_token, json_number_value
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_ARRAY
from core.c_array_block import (
    CArrayBlock, C_LAYOUT_SPARSE, C_SPARSE_CSR, C_SPARSE_CSC, C_SPARSE_COO, c_sparse_words, c_sparse_counted,
)
from core.device_array_rule import device_lend_word
from core.cast_in import f16_to_f32_bits, bf16_to_f32_bits
from core.fn_entry_kit import fn_lent
from core.result_array import ResultArray, RESULT_DTYPE_TEXT, result_shaped
from core.member_dtypes import (
    MEMBER_I32, MEMBER_I64, MEMBER_F32, MEMBER_F64, MEMBER_BOOL, MEMBER_C64, MEMBER_C128, MEMBER_F16, MEMBER_BF16,
    MEMBER_U8, MEMBER_U32, MEMBER_I8, member_dtype_bytes,
)

comptime FN_INPUT_MARK = "@input"
comptime FN_SPARSE_MARK = "@sparse"
comptime FN_TEXT_MARK = "@text"
comptime FN_ARRAY_MARK = "@array"
#: beside "@array": the element type and the extents of an array of the caller's own
comptime FN_DTYPE_MARK = "@dtype"
comptime FN_SHAPE_MARK = "@shape"
comptime FN_VALUE_MARK = "@value"
#: an object of the library by its construction (autograd/member_node.mojo `member_value`, the one maker)
comptime FN_MAKE_MARK = "@make"
#: the arguments that make a node an estimator's (autograd/member_node.mojo): the construction's, and the state it runs on
comptime FN_NEW_MARK = "@new"
comptime FN_STATE_MARK = "@state"
#: lane w1009: beside "@make", in the place of the state a method is called on: THE OBJECT ITSELF, an estimator of the
#: caller's own by its handle, for a method that changes it (autograd/member_node.mojo THE CALLER'S OWN OBJECT)
comptime FN_OWN_MARK = "@own"
#: lane w1098 (autograd/program_states.mojo): {"@rebuilt": h} in the place of a saved state's words: a state the session
#: rebuilt ONCE from a program file and holds until it closes, shared by every node that names it; and {"@captured": k},
#: what a FILE holds there: entry k of its table of captured states. A live program never holds the second, a file never
#: the first (nor an "@own" handle)
comptime FN_REBUILT_MARK = "@rebuilt"
comptime FN_CAPTURED_MARK = "@captured"

#: what an array argument is (FnArgs.forms): a tensor; a sparse matrix (`parts`: its place in `sparse`); a text array
#: given in the mapping (its place in `held`); a TEXT output of the call that made a tensor (its name's in `fields`);
#: numbers of the call itself (their place in `held`)
comptime FN_ARG_INPUT = 0
comptime FN_ARG_SPARSE = 1
comptime FN_ARG_TEXT = 2
comptime FN_ARG_TEXT_FIELD = 3
comptime FN_ARG_CONST = 4
#: lane w887: the state an estimator node runs on, {"@state": {"@input": i}} (autograd/member_node.mojo)
comptime FN_ARG_STATE = 5
#: lane w887: a table, its columns by name (its place in `tables`)
comptime FN_ARG_TABLE = 6
comptime FN_TABLE_MARK = "@table"
#: lane w998: a tensor the function writes in place, and a tensor of float32 pairs read as complex64 (module note). Forms
#: of their own, so the lending of a plain tensor (FN_ARG_INPUT) tests nothing for them.
#: Lane w998a: THE MARKED FORMS are every form from FN_ARG_MARKED up. A node that has one says so in ONE word of its
#: plan (autograd/function_node.mojo `FnPlan.special`), read once a call, and its arguments are then lent by
#: `_function_lend_marked` (autograd/ops_api.mojo); a node without one takes the lending it took before these forms
#: existed, statement for statement, and tests none of them. A written tensor given ALONE (torch.nn.init.eye_'s tensor,
#: an out=) is the tensor the node answers, as the reference returns its argument; one that is an item of a LIST
#: (clip_grad_norm_'s gradients) is a form of its own, and the function's own answer stands. FN_ARG_STATE_HELD: the
#: state an estimator node runs on when the node's PLAN holds it (`fn_state_held`), which no input names.
comptime FN_ARG_MARKED = 7
comptime FN_ARG_WRITTEN = 7
comptime FN_ARG_WRITTEN_ITEM = 8
comptime FN_ARG_PAIRS = 9
comptime FN_ARG_STATE_HELD = 10
#: lane w1026: a WIDE VALUE of a rule's program (autograd/wide.mojo: a float64 a number in two float32 words, a last axis
#: of twice as many), read by the function as the float64 array it is: the same words, no copy, no rounding
#: ({"@input": i, "@wide": true}). A marked form: only a node inside a rule's program has one, and a caller's own node that
#: writes the mark is refused (autograd/ops_api.mojo `_function_node`)
comptime FN_ARG_WIDE = 11
comptime FN_INPLACE_MARK = "@inplace"
comptime FN_COMPLEX_MARK = "@complex"
comptime FN_WIDE_MARK = "@wide"
#: capi MOJOLEARN_X_TABLE, MOJOLEARN_COLUMN_NUMBERS and the words of a table, a column piece and a strided descriptor
#: (core/admission_table.mojo TABLE_X, TABLE_COLUMN_NUMBERS; core/admission_array.mojo ADMIT_STRIDED_WORDS), restated: the
#: table's admission is no part of a session
comptime FN_LAYOUT_TABLE = 8192
comptime _COLUMN_NUMBERS = 1
#: lane w907: MOJOLEARN_COLUMN_CELLS, the tags of its cells (MOJOLEARN_CELL_*), and what a column of cells the mapping
#: holds has for a dtype (`_cells_argument`; no array's)
comptime _COLUMN_CELLS = 2
comptime _CELL_NONE = 0
comptime _CELL_INTEGER = 1
comptime _CELL_REAL = 2
comptime _CELL_TEXT = 3
comptime _HELD_CELLS = -7
comptime _TABLE_WORDS = 6
comptime _COLUMN_WORDS = 12
comptime _STRIDED_WORDS = 22


struct FnTable(Copyable, Movable):
    """One table argument: its columns' names and the inputs that hold them (below 0: an array of the call's own,
    `fn_held_view`)."""
    var names: List[String]
    var inputs: List[Int]
    #: what a call's record calls each column, "X.age" (lane w906: written once, not at every call)
    var lent_as: List[String]

    def __init__(out self):
        self.lent_as = List[String]()
        self.names = List[String]()
        self.inputs = List[Int]()


struct FnSparse(Copyable, Movable):
    """One sparse argument: its layout, its three parts' inputs and names (values, minor indices, pointers; COO: values,
    columns, rows), a part below 0 an array of the call's own (`fn_held_view`), and its shape, or the input that holds
    the shape (-1: `rows` and `cols` say it)."""
    var layout: Int
    var inputs: List[Int]
    var names: List[String]
    var rows: Int
    var cols: Int
    var shape_input: Int
    #: what a call's record calls each part, "A.data" .. "A.shape" (lane w906: written once, not at every call)
    var lent_as: List[String]
    #: lane w1106e: by part, the tensor a derivative rule reads it from: the input, or, for an array of the call's own, its place
    #: after the node's inputs (autograd/function_node.mojo `_plan_inputs`; `FnArgs.rule_numbers`)
    var rule_inputs: List[Int]

    def __init__(out self):
        self.lent_as = List[String]()
        self.rule_inputs = List[Int]()
        self.layout = 0
        self.inputs = List[Int]()
        self.names = List[String]()
        self.rows = 0
        self.cols = 0
        self.shape_input = -1


struct FnArgs(Copyable, Movable):
    """What a node's array arguments are beside their keys and inputs (`FnPlan.array_keys`, `array_inputs`), one `forms`
    and one `parts` entry per array argument."""
    var forms: List[Int]
    var parts: List[Int]
    var sparse: List[FnSparse]
    #: the arrays the mapping itself holds, texts and numbers: each one's bytes as the C form holds them (texts NUL-ended,
    #: back to back; numbers little-endian), its dtype and extents, and whole numbers as float64 bytes too (what a
    #: derivative rule reads; empty for every other array). Read once per node per session, lent to every call in place
    var held: List[List[UInt8]]
    var held_dtypes: List[Int]
    var held_dims: List[List[Int]]
    var held_floats: List[List[UInt8]]
    var fields: List[String]
    #: lane w887: the tables, and the column names given with a matrix X
    var tables: List[FnTable]
    var column_names: List[String]
    #: every input some argument names
    var used: List[Int]
    #: the tensors given where the function takes a value ({"@value": i}; lanes w883, w885): the place in the plan's
    #: named values each fills, and the input it reads at every call
    var value_at: List[Int]
    var value_inputs: List[Int]

    def __init__(out self):
        self.forms = List[Int]()
        self.parts = List[Int]()
        self.sparse = List[FnSparse]()
        self.held = List[List[UInt8]]()
        self.held_dtypes = List[Int]()
        self.held_dims = List[List[Int]]()
        self.held_floats = List[List[UInt8]]()
        self.fields = List[String]()
        self.tables = List[FnTable]()
        self.column_names = List[String]()
        self.used = List[Int]()
        self.value_at = List[Int]()
        self.value_inputs = List[Int]()

    def hold(mut self, var bytes: List[UInt8], dtype: Int, var dims: List[Int], var floats: List[UInt8]) -> Int:
        """One array of the mapping kept; its place."""
        self.held.append(bytes^)
        self.held_dtypes.append(dtype)
        self.held_dims.append(dims^)
        self.held_floats.append(floats^)
        return len(self.held) - 1

    def rule_numbers(self, by_parts: Bool = False) -> List[ResultArray]:
        """The numbers of the call as the fields a derivative rule's tensors are made of, float64, in the arguments' order;
        none for a node whose arrays are all tensors. `by_parts` (lane w1106e): the node's rule reads sparse arguments by their
        parts, so a part the call itself holds is one more field, in its place, and whole numbers stay whole: a rule's program
        hands them on as the indices, offsets and shapes they are."""
        var fields = List[ResultArray]()
        for k in range(len(self.forms)):  # small-loop(the node's array arguments)
            if by_parts and self.forms[k] == FN_ARG_SPARSE:
                for p in range(3):  # small-loop(the matrix's three parts)
                    if self.sparse[self.parts[k]].inputs[p] < 0:
                        fields.append(self._whole_or_real(-1 - self.sparse[self.parts[k]].inputs[p]))
                continue
            if self.forms[k] != FN_ARG_CONST:
                continue
            var at = self.parts[k]
            if by_parts:
                fields.append(self._whole_or_real(at))
                continue
            var dtype = self.held_dtypes[at]
            var bytes = self.held[at].copy() if dtype == MEMBER_F64 or dtype == MEMBER_C128 else self.held_floats[at].copy()
            var dims = self.held_dims[at].copy()
            if dtype == MEMBER_C64 or dtype == MEMBER_C128:  # lane w917a: complex numbers as pairs, a last axis of 2
                dims.append(2)
            fields.append(result_shaped(String("numbers"), MEMBER_F64, dims^, bytes^))
        return fields^

    def _whole_or_real(self, at: Int) -> ResultArray:
        """Held array `at` as a rule's field: int32 and int64 as they are, every other number as float64 (lane w1106e)."""
        var dtype = self.held_dtypes[at]
        var dims = self.held_dims[at].copy()
        if dtype == MEMBER_I32 or dtype == MEMBER_I64:
            var words = self.held[at].copy()
            return result_shaped(String("numbers"), dtype, dims^, words^)
        var bytes = self.held[at].copy() if dtype == MEMBER_F64 else self.held_floats[at].copy()
        return result_shaped(String("numbers"), MEMBER_F64, dims^, bytes^)

    def parts_only(self) -> Bool:
        """Whether every array argument is a tensor, real numbers of the call or a SPARSE MATRIX (lane w1106e): what a rule that
        reads a sparse argument by its parts can read (autograd/function_rules.mojo `fn_rule_parts`)."""
        for k in range(len(self.forms)):  # small-loop(the node's array arguments)
            var form = self.forms[k]
            if form == FN_ARG_CONST:
                var dtype = self.held_dtypes[self.parts[k]]
                if dtype == MEMBER_C64 or dtype == MEMBER_C128:
                    return False
            elif form != FN_ARG_INPUT and form != FN_ARG_SPARSE:
                return False
        return True

    def tensors_only(self, complex: Bool = False, pairs: Bool = False) -> Bool:
        """Whether every array argument is a tensor, numbers of the call or an estimator's state (a derivative rule reads
        those only: numbers reach it as a tensor that takes no gradient). A tensor that stands for a VALUE (`value_at`)
        is the caller's to judge: only a rule that reads it as an input of its own holds then (autograd/ops_api.mojo
        `_function_node`). Complex numbers of the call are no tensor a rule reads, but for a rule that reads them in the
        node's arguments (`complex`: czt's w and a), to which they come as pairs. `pairs` (lane w1026): the node's rule
        serves complex arrays, so a tensor of float pairs marked "@complex" (FN_ARG_PAIRS) is a tensor it reads
        (autograd/function_rule_kit.mojo `RuleCall.in_complex`)."""
        for k in range(len(self.forms)):  # small-loop(the node's array arguments)
            var form = self.forms[k]
            if form == FN_ARG_PAIRS and pairs:
                continue
            if form != FN_ARG_INPUT and form != FN_ARG_CONST and form != FN_ARG_STATE:
                return False
            if form == FN_ARG_CONST and not complex:
                var dtype = self.held_dtypes[self.parts[k]]
                if dtype == MEMBER_C64 or dtype == MEMBER_C128:
                    return False
        return True


struct FnView(Copyable, Movable):
    """One input as the words a call reads: the address of its first element, its dtype and extents, and how it reached
    the call (autograd/function_node.mojo FN_IN_*). The words stay the session's."""
    var address: Int
    var dtype: Int
    var dims: List[Int]
    var kind: Int
    #: lane w880: the address is device memory (autograd/function_lend.mojo), read there by the function
    var on_device: Bool

    def __init__(out self, address: Int, dtype: Int, var dims: List[Int], kind: Int, on_device: Bool = False):
        self.address = address
        self.dtype = dtype
        self.dims = dims^
        self.kind = kind
        self.on_device = on_device

    def part_word(self) -> Int:
        """The dtype word of these words as a part of a descriptor: with the device bit when they lie on the device."""
        return device_lend_word(self.dtype) if self.on_device else self.dtype


struct FnLending(Movable):
    """What one call's inputs need while it runs: where each input's one download lies (0 none yet; an input two
    arguments name is read once), the words a device session downloaded, and whether the host executor was synchronized.
    `member_reads` (audit w1090b): what an estimator node's state reads on the device for this call, the library's one
    answer (autograd/member_node.mojo `member_reads_device`), -1 until the first array asks; X, y and a sparse keyword
    array all read it.
    `drain` (lane w1122): a device session lent an ESTIMATOR words where they lie, which the estimator's store copies on a
    queue of its own (core/member_device_io.mojo `MemberLent`): the session's queue is drained ONCE, after the last
    array is lent and before the call (autograd/ops_api.mojo `_function_run`). Before, it was drained at each lent array
    (X, then y, then the weights), and for a sparse keyword array BEFORE its parts were lent, so a part whose words a
    launch had still to make (a view, a cast) could be read unwritten."""
    var down: List[Int]
    var held: List[List[Float32]]
    var synced: Bool
    var member_reads: Int
    var drain: Bool

    def __init__(out self, n_inputs: Int):
        self.down = List[Int](length=max(n_inputs, 1), fill=0)
        self.held = List[List[Float32]]()
        self.synced = False
        self.member_reads = -1
        self.drain = False


def fn_array_marker(doc: JsonDoc, node: Int) -> Bool:
    """Whether a value of the arguments mapping is an array argument: a marker, or a list whose first item is one."""
    var at = node
    if json_kind(doc, node) == JSON_ARRAY and json_count(doc, node) > 0:
        at = json_item(doc, node, 0)
    return (json_member(doc, at, FN_INPUT_MARK) >= 0 or json_member(doc, at, FN_SPARSE_MARK) >= 0
            or json_member(doc, at, FN_TEXT_MARK) >= 0 or json_member(doc, at, FN_ARRAY_MARK) >= 0
            or json_member(doc, at, FN_TABLE_MARK) >= 0)


def fn_value_marker(doc: JsonDoc, node: Int) -> Bool:
    """Whether a value of the arguments mapping is {"@value": i} (lane w883)."""
    return json_kind(doc, node) == JSON_OBJECT and json_member(doc, node, FN_VALUE_MARK) >= 0


def fn_value_argument(who: String, key: String, doc: JsonDoc, node: Int, place: Int, mut args: FnArgs) raises:
    """{"@value": i} read into the node's lists: argument `key` is entry `place` of the plan's named values, filled at
    each call with the words of input i (`fn_view_value`). THE one reader of the mark (lane w888: the two lanes that
    each wrote one, w883 and w885, joined here)."""
    var mark = json_member(doc, node, FN_VALUE_MARK)
    if json_count(doc, node) != 1 or json_kind(doc, mark) != JSON_NUMBER or not json_integer_token(doc.text[mark]):
        raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': \"@value\" is the number of the "
            + "input whose numbers are the argument's value, and stands alone")
    var which = json_number_int(doc, mark)
    if which < 0:
        raise Error("ValueError: Session.function: " + who + ": argument '" + key + "' names input " + String(which)
            + "; inputs are numbered from 0")
    args.used.append(which)
    args.value_at.append(place)
    args.value_inputs.append(which)


def fn_array_argument(who: String, key: String, doc: JsonDoc, node: Int, mut keys: List[String],
                      mut inputs: List[Int], mut args: FnArgs) raises:
    """Array argument `key` of function `who` read into the node's lists: one entry per array, a list's items in their
    order under the one key, as a caller of the C function gives them."""
    if json_kind(doc, node) == JSON_ARRAY:
        for i in range(json_count(doc, node)):  # small-loop(the list's items)
            _one_array(who, key, doc, json_item(doc, node, i), keys, inputs, args)
            if args.forms[len(args.forms) - 1] == FN_ARG_WRITTEN:  # lane w998a: written as an item of a list
                args.forms[len(args.forms) - 1] = FN_ARG_WRITTEN_ITEM
        return
    _one_array(who, key, doc, node, keys, inputs, args)


def fn_state_argument(who: String, key: String, doc: JsonDoc, node: Int, mut keys: List[String],
                      mut inputs: List[Int], mut args: FnArgs) raises:
    """Lane w887: the state an estimator node names, {"@input": i}, as one more array argument of the node."""
    var mark = _lone_input(doc, node)
    if mark < 0:
        raise Error("TypeError: Session.function: " + who + ": \"@state\" is {\"@input\": i}, the state an estimator "
            + "node answered")
    var one = _input_number(who, key, doc, mark, args.used)
    _entry(key, one, FN_ARG_STATE, 0, keys, inputs, args)


def fn_state_held(key: String, mut keys: List[String], mut inputs: List[Int], mut args: FnArgs):
    """Lane w998: the state an estimator node runs on when the node's PLAN holds it (an object of the caller's own given as
    the estimator, autograd/member_node.mojo `member_plan_read`): the state's array argument, of no input (-1), under a
    form of its own (FN_ARG_STATE_HELD), so that what reads an input's state (FN_ARG_STATE) tests nothing for it."""
    _entry(key, -1, FN_ARG_STATE_HELD, 0, keys, inputs, args)


def _one_array(who: String, key: String, doc: JsonDoc, node: Int, mut keys: List[String], mut inputs: List[Int],
               mut args: FnArgs) raises:
    var text = json_member(doc, node, FN_TEXT_MARK)
    var mark = json_member(doc, node, FN_INPUT_MARK)
    if json_member(doc, node, FN_SPARSE_MARK) >= 0:
        var s = _sparse_argument(who, key, doc, node, args)
        args.sparse.append(s^)
        _entry(key, -1, FN_ARG_SPARSE, len(args.sparse) - 1, keys, inputs, args)
        return
    if mark >= 0 and json_count(doc, node) == 1 and json_kind(doc, mark) == JSON_ARRAY:
        for i in range(json_count(doc, mark)):  # small-loop(the list's tensors)
            var one = _input_number(who, key, doc, json_item(doc, mark, i), args.used)
            _entry(key, one, FN_ARG_INPUT, 0, keys, inputs, args)
        return
    if mark >= 0 and json_count(doc, node) == 1:
        var one = _input_number(who, key, doc, mark, args.used)
        _entry(key, one, FN_ARG_INPUT, 0, keys, inputs, args)
        return
    if mark >= 0 and text < 0 and json_count(doc, node) == 2:
        # lane w998: a tensor written in place, or float32 pairs read as complex64 (module note); the mark's value is true
        var written = json_member(doc, node, FN_INPLACE_MARK)
        var said = written if written >= 0 else json_member(doc, node, FN_COMPLEX_MARK)
        if said >= 0:
            if json_kind(doc, said) != JSON_TRUE:
                raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': \"@inplace\" and "
                    + "\"@complex\" stand beside \"@input\" with the value true, or are left out")
            var one = _input_number(who, key, doc, mark, args.used)
            _entry(key, one, FN_ARG_WRITTEN if written >= 0 else FN_ARG_PAIRS, 0, keys, inputs, args)
            return
        # lane w1026: a wide value of a rule's program, read as the float64 array it is (on the way that found neither
        # of the two marks above: a plain tensor and the marks before it pay nothing)
        var wide = json_member(doc, node, FN_WIDE_MARK)
        if wide >= 0 and json_kind(doc, wide) == JSON_TRUE:
            var one = _input_number(who, key, doc, mark, args.used)
            _entry(key, one, FN_ARG_WIDE, 0, keys, inputs, args)
            return
    if mark >= 0 and text >= 0 and json_count(doc, node) == 2 and json_kind(doc, text) == JSON_STRING:
        var one = _input_number(who, key, doc, mark, args.used)
        args.fields.append(json_string(doc, text))
        _entry(key, one, FN_ARG_TEXT_FIELD, len(args.fields) - 1, keys, inputs, args)
        return
    if text >= 0 and json_count(doc, node) == 1:
        var place = _text_argument(who, key, doc, text, args)
        _entry(key, -1, FN_ARG_TEXT, place, keys, inputs, args)
        return
    var numbers = json_member(doc, node, FN_ARRAY_MARK)
    if numbers >= 0 and json_count(doc, node) == 1:
        var place = _numbers_argument(who, key, doc, numbers, args)
        _entry(key, -1, FN_ARG_CONST, place, keys, inputs, args)
        return
    if numbers >= 0 and json_member(doc, node, FN_DTYPE_MARK) >= 0:
        var place = _typed_argument(who, key, doc, node, args)
        _entry(key, -1, FN_ARG_CONST, place, keys, inputs, args)
        return
    var table = json_member(doc, node, FN_TABLE_MARK)
    if table >= 0:
        _table_argument(who, key, doc, node, table, mark, keys, inputs, args)
        return
    raise Error(fn_marker_refusal(who, key))


def _table_argument(who: String, key: String, doc: JsonDoc, node: Int, table: Int, mark: Int, mut keys: List[String],
                    mut inputs: List[Int], mut args: FnArgs) raises:
    """{"@table": columns by name}, or {"@table": names, "@input": i}: a matrix with column names (an estimator's X)."""
    var words = ("TypeError: Session.function: " + who + ": argument '" + key + "': a table is {\"@table\": {\"name\": "
        + "{\"@input\": i}, ..}}, or {\"@table\": [\"name\", ..], \"@input\": i} for a matrix with named columns")
    if json_kind(doc, table) == JSON_OBJECT and json_count(doc, node) == 1 and json_count(doc, table) > 0:
        if key != "X" and json_count(doc, table) == 1 and json_member(doc, doc.kids[table][0], FN_TEXT_MARK) >= 0:
            # (lane w907: labels given as a data frame of one column: the column itself)
            var place = _text_argument(who, key, doc, json_member(doc, doc.kids[table][0], FN_TEXT_MARK), args)
            _entry(key, -1, FN_ARG_TEXT, place, keys, inputs, args)
            return
        var t = FnTable()
        for c in range(json_count(doc, table)):  # small-loop(the table's columns, once per node per session)
            var one = 0
            var cells = json_member(doc, doc.kids[table][c], FN_TEXT_MARK)
            if cells >= 0 and json_count(doc, doc.kids[table][c]) == 1 and json_kind(doc, cells) == JSON_ARRAY:
                one = -1 - _cells_argument(who, key, doc, cells, args)
            elif not _part(who, key, doc, doc.kids[table][c], one, args):
                raise Error(words)
            t.names.append(doc.names[table][c].copy())
            t.lent_as.append(key + "." + doc.names[table][c])
            t.inputs.append(one)
        args.tables.append(t^)
        _entry(key, -1, FN_ARG_TABLE, len(args.tables) - 1, keys, inputs, args)
        return
    if json_kind(doc, table) != JSON_ARRAY or json_count(doc, table) == 0 or mark < 0 or json_count(doc, node) != 2:
        raise Error(words)
    for c in range(json_count(doc, table)):  # small-loop(the matrix's column names)
        var item = json_item(doc, table, c)
        if json_kind(doc, item) != JSON_STRING:
            raise Error(words)
        args.column_names.append(json_string(doc, item))
    var one = _input_number(who, key, doc, mark, args.used)
    _entry(key, one, FN_ARG_INPUT, 0, keys, inputs, args)


def _cells_argument(who: String, key: String, doc: JsonDoc, node: Int, mut args: FnArgs) raises -> Int:
    """A table's column of cells, {"@text": ["a", null, 3]} (lane w907): texts, None and numbers as the CELLS piece of a table
    holds them (capi/mojolearn_core.h MOJOLEARN_COLUMN_CELLS), in one run of bytes: n + 1 offsets, n words, n tags, the
    texts. Its place in `held`. Packed once per node per session, lent to every call in place."""
    var n = json_count(doc, node)
    var offsets = List[UInt8](capacity=17 * n + 8)
    var words = List[UInt8](capacity=8 * n)
    var tags = List[UInt8](capacity=n)
    var text = List[UInt8]()
    _put_word(offsets, UInt64(0))
    for i in range(n):  # small-loop(the column's cells, once per node per session)
        var item = json_item(doc, node, i)
        var kind = json_kind(doc, item)
        var word = UInt64(0)
        if kind == JSON_STRING:
            tags.append(UInt8(_CELL_TEXT))
            text.extend(doc.text[item].as_bytes())
        elif kind == JSON_NULL:
            tags.append(UInt8(_CELL_NONE))
        elif kind == JSON_TRUE or kind == JSON_FALSE:
            tags.append(UInt8(_CELL_INTEGER))
            word = UInt64(1 if kind == JSON_TRUE else 0)
        elif kind == JSON_NUMBER and json_integer_token(doc.text[item]):
            tags.append(UInt8(_CELL_INTEGER))
            word = bitcast[DType.uint64](Int64(json_number_int(doc, item)))
        elif kind == JSON_NUMBER:
            tags.append(UInt8(_CELL_REAL))
            word = bitcast[DType.uint64](json_number_value(doc.text[item].copy()))
        else:
            raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': a cell of a table's column is a "
                + "text, a number or None")
        _put_word(words, word)
        _put_word(offsets, UInt64(len(text)))
    offsets.extend(words^)
    offsets.extend(tags^)
    offsets.extend(text^)
    var dims: List[Int] = [n]
    return args.hold(offsets^, _HELD_CELLS, dims^, List[UInt8]())


def fn_lend_table(who: String, key: String, t: FnTable, views: List[FnView], mut block: CArrayBlock) raises:
    """A table argument in the call's block: its words over the columns' own (`views`), each read in place: the table, a
    piece a column, and the piece's strided descriptor, in one list the block keeps."""
    var cols = len(views)
    var rows = views[0].dims[0] if len(views[0].dims) == 1 else -1
    for c in range(cols):  # small-loop(the table's columns)
        if len(views[c].dims) != 1 or views[c].dims[0] != rows:
            raise Error("ValueError: Session.function: " + who + ": argument '" + key + "': column '" + t.names[c]
                + "' must be a vector of the table's rows")
    var words = List[Int64](length=_TABLE_WORDS + cols * (_COLUMN_WORDS + _STRIDED_WORDS), fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    words[0] = Int64(rows)
    words[1] = Int64(cols)
    words[2] = Int64(cols)
    words[3] = Int64(base + 8 * _TABLE_WORDS)
    for c in range(cols):  # small-loop(the table's columns)
        var piece = _TABLE_WORDS + c * _COLUMN_WORDS
        var described = _TABLE_WORDS + cols * _COLUMN_WORDS + c * _STRIDED_WORDS
        if views[c].dtype == _HELD_CELLS:  # (`_cells_argument`: offsets, words, tags, texts)
            var held = views[c].address
            var tags = held + 8 * (2 * rows + 1)
            var piece_words: List[Int] = [_COLUMN_CELLS, c, rows, 0, tags, held + 8 * (rows + 1), tags + rows, held]
            for k in range(len(piece_words)):  # small-loop(one piece's words)
                words[piece + k] = Int64(piece_words[k])
            continue
        words[piece] = Int64(_COLUMN_NUMBERS)
        words[piece + 1] = Int64(c)
        words[piece + 2] = Int64(rows)
        words[piece + 4] = Int64(base + 8 * described)
        words[described] = Int64(views[c].address)
        words[described + 1] = Int64(views[c].dtype)
        words[described + 2] = Int64(1)
        words[described + 6] = Int64(rows)
        words[described + 14] = Int64(member_dtype_bytes(views[c].dtype))
    var dims: List[Int] = [rows, cols]
    block.add_described(key, words^, FN_LAYOUT_TABLE, dims)  # (the list's words do not move with it)


def fn_marker_refusal(who: String, key: String) -> String:
    """The refusal of an array argument that is a mapping of no known form (any other mapping is a value of the call:
    autograd/member_node.mojo `member_value`)."""
    return ("TypeError: " + who + ": argument '" + key + "' is a mapping where the function takes an array: give a tensor "
        + "of the session (Session.tensor), a list of them, numbers, texts, or a sparse matrix by its parts (data, "
        + "indices, indptr and shape)")


def _entry(key: String, which: Int, form: Int, part: Int, mut keys: List[String], mut inputs: List[Int],
           mut args: FnArgs):
    keys.append(key.copy())
    inputs.append(which)
    args.forms.append(form)
    args.parts.append(part)


def _input_number(who: String, key: String, doc: JsonDoc, node: Int, mut used: List[Int]) raises -> Int:
    """The number an "@input" mark holds: a whole number from 0."""
    if json_kind(doc, node) != JSON_NUMBER or not json_integer_token(doc.text[node]):
        raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': \"@input\" is the number of an "
            + "input, or a list of them")
    var which = json_number_int(doc, node)
    if which < 0:
        raise Error("ValueError: Session.function: " + who + ": argument '" + key + "' names input " + String(which)
            + "; inputs are numbered from 0")
    used.append(which)
    return which


def _text_argument(who: String, key: String, doc: JsonDoc, node: Int, mut args: FnArgs) raises -> Int:
    """{"@text": ..}: the values as the C form of a text array (each NUL-ended, back to back), packed once and lent to
    every call of the node."""
    var bytes = List[UInt8]()
    var single = json_kind(doc, node) == JSON_STRING
    if not single and json_kind(doc, node) != JSON_ARRAY:
        raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': \"@text\" is a string or a list "
            + "of strings")
    var count = 1 if single else json_count(doc, node)
    for i in range(count):  # small-loop(the argument's texts, once per node per session)
        var item = node if single else json_item(doc, node, i)
        if json_kind(doc, item) != JSON_STRING:
            raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': \"@text\" is a string or a "
                + "list of strings")
        for b in doc.text[item].as_bytes():  # small-loop(one text's bytes)
            if b == UInt8(0):
                raise Error("ValueError: Session.function: " + who + ": argument '" + key + "': text " + String(i)
                    + " holds a NUL character")
            bytes.append(b)
        bytes.append(UInt8(0))
    var dims: List[Int] = [count]
    return args.hold(bytes^, RESULT_DTYPE_TEXT, dims^, List[UInt8]())


def _sparse_argument(who: String, key: String, doc: JsonDoc, node: Int, mut args: FnArgs) raises -> FnSparse:
    """{"@sparse": layout, its three parts by name, "shape"}."""
    var s = FnSparse()
    var layout = json_string(doc, json_member(doc, node, FN_SPARSE_MARK))
    if layout == "csr" or layout == "csc":
        s.layout = C_SPARSE_CSR if layout == "csr" else C_SPARSE_CSC
        s.names = [String("data"), String("indices"), String("indptr")]
    elif layout == "coo":
        s.layout = C_SPARSE_COO
        s.names = [String("data"), String("col"), String("row")]
    else:
        raise Error("ValueError: Session.function: " + who + ": argument '" + key + "': \"@sparse\" is 'csr', 'csc' or "
            + "'coo'")
    var words = String("Session.function: ") + who + ": argument '" + key + "': a " + layout + " matrix is given as "
    for p in range(3):  # small-loop(the matrix's three parts)
        words += "\"" + s.names[p] + "\", "
    words += "each {\"@input\": i}, and \"shape\", [rows, columns] or {\"@input\": i}"
    if json_count(doc, node) != 5:
        raise Error("TypeError: " + words)
    for p in range(3):  # small-loop(the matrix's three parts)
        var one = 0
        if not _part(who, key, doc, json_member(doc, node, s.names[p]), one, args):
            raise Error("TypeError: " + words)
        s.inputs.append(one)
        s.lent_as.append(key + "." + s.names[p])
    s.lent_as.append(key + ".shape")
    var shape = json_member(doc, node, "shape")
    var mark = _lone_input(doc, shape)
    if mark >= 0:
        s.shape_input = _input_number(who, key, doc, mark, args.used)
        return s^
    if json_kind(doc, shape) != JSON_ARRAY or json_count(doc, shape) != 2:
        raise Error("TypeError: " + words)
    for d in range(2):  # small-loop(the shape's two extents)
        var item = json_item(doc, shape, d)
        if json_kind(doc, item) != JSON_NUMBER or not json_integer_token(doc.text[item]):
            raise Error("TypeError: " + words)
    s.rows = json_number_int(doc, json_item(doc, shape, 0))
    s.cols = json_number_int(doc, json_item(doc, shape, 1))
    return s^


def _lone_input(doc: JsonDoc, node: Int) -> Int:
    """The number node of {"@input": i}, -1 for any other value."""
    if json_kind(doc, node) != JSON_OBJECT or json_count(doc, node) != 1:
        return -1
    return json_member(doc, node, FN_INPUT_MARK)


def _part(who: String, key: String, doc: JsonDoc, node: Int, mut one: Int, mut args: FnArgs) raises -> Bool:
    """One part of an argument, a sparse matrix's or a table's column: an input ({"@input": i}: `one` its number), or an
    array of the call's own (`one` below 0: -1 - its place in `held`); False for any other value."""
    var mark = _lone_input(doc, node)
    if mark >= 0:
        one = _input_number(who, key, doc, mark, args.used)
        return True
    var numbers = json_member(doc, node, FN_ARRAY_MARK)
    if numbers < 0:
        return False
    if json_count(doc, node) == 1:
        one = -1 - _numbers_argument(who, key, doc, numbers, args)
    else:
        one = -1 - _typed_argument(who, key, doc, node, args)
    return True


def fn_held_view(args: FnArgs, part: Int) -> FnView:
    """The part `part` (below 0, `_part`) as the words a call reads: the plan's bytes, in place. `kind` is not read of a
    part: it is no input of the node."""
    var at = -1 - part
    return FnView(Int(args.held[at].unsafe_ptr()), args.held_dtypes[at], args.held_dims[at].copy(), 0)


def fn_lend_held(args: FnArgs, part: Int, key: String, mut block: CArrayBlock):
    """Array `part` of the mapping itself in the call's block: the plan's bytes, read in place."""
    block.add(key, Int(args.held[part].unsafe_ptr()), args.held_dtypes[part], args.held_dims[part])


def fn_lend_sparse(who: String, key: String, s: FnSparse, views: List[FnView], mut block: CArrayBlock) raises:
    """A sparse argument in the call's block: the descriptor over its parts' words (`views`: values, indices, pointers
    and, when an input holds it, the shape), each read in place."""
    var rows = s.rows
    var cols = s.cols
    if s.shape_input >= 0:
        var shape = _shape_words(who, key, views[3])
        rows = shape[0]
        cols = shape[1]
    for p in range(3):  # small-loop(the matrix's three parts)
        if len(views[p].dims) != 1:
            raise Error("ValueError: Session.function: " + who + ": argument '" + key + "': \"" + s.names[p]
                + "\" must have 1 dimension, got " + String(len(views[p].dims)))
    var stored = views[1].dims[0]
    var words = c_sparse_words(s.layout, rows, cols, stored, views[0].address, views[0].part_word(), views[1].address,
                               views[1].part_word(), views[2].address, views[2].part_word())
    c_sparse_counted(words, views[2].dims[0], stored, views[0].dims[0])
    var dims: List[Int] = [rows, cols]
    block.add_described(key, words^, C_LAYOUT_SPARSE, dims)


def _shape_words(who: String, key: String, v: FnView) raises -> List[Int]:
    """The two whole numbers of a shape given as a tensor or an earlier call's field."""
    var shape = List[Int]()
    if len(v.dims) == 1 and v.dims[0] == 2 and v.dtype == MEMBER_I64:
        var w = fn_lent[DType.int64](v.address, 2)
        shape = [Int(w[0]), Int(w[1])]
    elif len(v.dims) == 1 and v.dims[0] == 2 and v.dtype == MEMBER_I32:
        var w = fn_lent[DType.int32](v.address, 2)
        shape = [Int(w[0]), Int(w[1])]
    else:
        raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': \"shape\" is two whole numbers, "
            + "[rows, columns] (an ids tensor, or the shape an earlier function answered)")
    return shape^


def _numbers_argument(who: String, key: String, doc: JsonDoc, node: Int, mut args: FnArgs) raises -> Int:
    """{"@array": ..}: a number, or a list of them, or of such lists of one length, as numpy.asarray reads them."""
    var dims = List[Int]()
    var cells: List[Int] = [node]
    while len(cells) > 0 and json_kind(doc, cells[0]) == JSON_ARRAY:  # small-loop(the nesting: one step an axis)
        var n = json_count(doc, cells[0])
        var inner = List[Int](capacity=max(n * len(cells), 1))
        for i in range(len(cells)):  # small-loop(the call's own numbers, once per node per session)
            if json_kind(doc, cells[i]) != JSON_ARRAY or json_count(doc, cells[i]) != n:
                raise Error("ValueError: " + who + ": argument '" + key + "' is a list whose rows have different lengths")
            for j in range(n):  # small-loop(as above)
                inner.append(json_item(doc, cells[i], j))
        dims.append(n)
        cells = inner^
    var whole = True
    var flags = len(cells) > 0
    for i in range(len(cells)):  # small-loop(the call's own numbers, once per node per session)
        var kind = json_kind(doc, cells[i])
        var flag = kind == JSON_TRUE or kind == JSON_FALSE
        if not flag and kind != JSON_NUMBER:
            raise Error("TypeError: " + who + ": argument '" + key + "' takes an array: give a tensor of the session "
                + "(Session.tensor), numbers, or lists of numbers")
        flags = flags and flag
        whole = whole and (flag or json_integer_token(doc.text[cells[i]]))
    var dtype = MEMBER_BOOL if flags else (MEMBER_I64 if whole and len(cells) > 0 else MEMBER_F64)
    var bytes = List[UInt8](capacity=max(8 * len(cells), 8))
    var floats = List[UInt8]()
    for i in range(len(cells)):  # small-loop(as above)
        var kind = json_kind(doc, cells[i])
        var number = 1.0 if kind == JSON_TRUE else 0.0
        var word = Int64(1) if kind == JSON_TRUE else Int64(0)
        if kind == JSON_NUMBER and dtype == MEMBER_I64:
            word = Int64(json_number_int(doc, cells[i]))
            number = Float64(Int(word))
        elif kind == JSON_NUMBER:
            number = json_number_value(doc.text[cells[i]].copy())
        if flags:
            bytes.append(UInt8(Int(word)))
        elif dtype == MEMBER_I64:
            _put_word(bytes, bitcast[DType.uint64](word))
        if dtype == MEMBER_F64:
            _put_word(bytes, bitcast[DType.uint64](number))
        else:
            _put_word(floats, bitcast[DType.uint64](number))
    if len(bytes) == 0:
        bytes.append(UInt8(0))  # (an array of no element: an address no entry reads through)
    return args.hold(bytes^, dtype, dims^, floats^)


def _typed_argument(who: String, key: String, doc: JsonDoc, node: Int, mut args: FnArgs) raises -> Int:
    """{"@array": elements, "@dtype": d, "@shape": extents}: an array of the caller's own in its own element type
    (autograd/function_bind.mojo `_literal` writes it). Its place in `held`. One pass over its elements, once per node per
    session."""
    var words = ("TypeError: Session.function: " + who + ": argument '" + key + "': an array is {\"@array\": [its elements], "
        + "\"@dtype\": its element type, \"@shape\": [its extents]}")
    var numbers = json_member(doc, node, FN_ARRAY_MARK)
    var code = json_member(doc, node, FN_DTYPE_MARK)
    var shape = json_member(doc, node, FN_SHAPE_MARK)
    if (json_count(doc, node) != 3 or code < 0 or shape < 0 or json_kind(doc, numbers) != JSON_ARRAY
            or json_kind(doc, shape) != JSON_ARRAY or json_kind(doc, code) != JSON_NUMBER
            or not json_integer_token(doc.text[code])):
        raise Error(words)
    var dtype = json_number_int(doc, code)
    var pairs = dtype == MEMBER_C64 or dtype == MEMBER_C128
    var half = dtype == MEMBER_F16 or dtype == MEMBER_BF16
    var wide = dtype == MEMBER_F64 or dtype == MEMBER_C128
    var real = wide or dtype == MEMBER_F32 or dtype == MEMBER_C64
    if not (real or half or dtype == MEMBER_I64 or dtype == MEMBER_I32 or dtype == MEMBER_U32 or dtype == MEMBER_U8
            or dtype == MEMBER_I8 or dtype == MEMBER_BOOL):
        raise Error(words)
    var dims = List[Int]()
    var count = 1
    for a in range(json_count(doc, shape)):  # small-loop(the array's axes)
        var item = json_item(doc, shape, a)
        if json_kind(doc, item) != JSON_NUMBER or not json_integer_token(doc.text[item]):
            raise Error(words)
        dims.append(json_number_int(doc, item))
        if dims[a] < 0:
            raise Error(words)
        count *= dims[a]
    var n = json_count(doc, numbers)
    if n != (2 * count if pairs else count):
        raise Error(words)
    var width = member_dtype_bytes(dtype) // (2 if pairs else 1)
    var bytes = List[UInt8](capacity=max(width * n, 8))
    # what a derivative rule reads: the elements as float64 bytes too, for real numbers of another type
    var floats = List[UInt8]()
    for i in range(n):  # small-loop(the array's elements, once per node per session)
        var item = json_item(doc, numbers, i)
        if json_kind(doc, item) != JSON_NUMBER or not (real or json_integer_token(doc.text[item])):
            raise Error(words)
        var number = 0.0
        var word = UInt64(0)
        if real:
            number = json_number_value(doc.text[item].copy())
            word = bitcast[DType.uint64](number) if wide else UInt64(bitcast[DType.uint32](Float32(number)))
        else:
            var whole = Int64(json_number_int(doc, item))
            word = bitcast[DType.uint64](whole)
            number = Float64(whole)
            if half:
                var bits = f16_to_f32_bits(word) if dtype == MEMBER_F16 else bf16_to_f32_bits(word)
                number = Float64(bitcast[DType.float32](bits))
        for b in range(width):  # small-loop(one element's bytes)
            bytes.append(UInt8(Int((word >> UInt64(8 * b)) & UInt64(255))))
        if dtype != MEMBER_F64 and dtype != MEMBER_C128:  # (lane w917a: a complex64 pair's parts too, for a rule's tensor)
            _put_word(floats, bitcast[DType.uint64](number))
    if len(bytes) == 0:
        bytes.append(UInt8(0))  # (an array of no element: an address no entry reads through)
    return args.hold(bytes^, dtype, dims^, floats^)


def _put_word(mut bytes: List[UInt8], word: UInt64):
    """One word's 8 bytes, little-endian."""
    for b in range(8):  # small-loop(the 8 bytes of one word)
        bytes.append(UInt8(Int((word >> UInt64(8 * b)) & UInt64(255))))


def fn_view_value(who: String, key: String, v: FnView) raises -> SchemaValue:
    """A tensor's words (or the field beside it) as the VALUE a parameter takes ({"@value": i}): a number for a tensor of
    no axis, else an array of its shape and dtype; whole numbers stay exact, as the single call takes them (SciPy's
    args=(4, 6)). One read of the words a call (`_function_values`); the parameter's own admission judges the value."""
    var n = 1
    for k in range(len(v.dims)):  # small-loop(one tensor's axes)
        n *= v.dims[k]
    var numbers = List[Float64](capacity=max(n, 1))
    var exact = List[Int64]()
    if v.dtype == MEMBER_F32:
        var w = fn_lent[DType.float32](v.address, n)
        for i in range(n):  # small-loop(one setting's elements)
            numbers.append(Float64(w[i]))
    elif v.dtype == MEMBER_F64:
        var w = fn_lent[DType.float64](v.address, n)
        for i in range(n):  # small-loop(one setting's elements)
            numbers.append(w[i])
    elif v.dtype == MEMBER_I32:
        var w = fn_lent[DType.int32](v.address, n)
        for i in range(n):  # small-loop(one setting's elements)
            exact.append(Int64(w[i]))
            numbers.append(Float64(Int(w[i])))
    elif v.dtype == MEMBER_I64:
        var w = fn_lent[DType.int64](v.address, n)
        for i in range(n):  # small-loop(one setting's elements)
            exact.append(w[i])
            numbers.append(Float64(Int(w[i])))
    else:
        raise Error("TypeError: " + who + ": argument '" + key + "' takes numbers; the tensor given holds neither floats "
            + "nor integers")
    if len(v.dims) == 0 and len(exact) == 1:
        return SchemaValue(SCHEMA_VALUE_INT, numbers[0], exact[0], String(""))
    if len(v.dims) == 0:
        return SchemaValue(SCHEMA_VALUE_FLOAT, numbers[0], String(""))
    var cols = v.dims[len(v.dims) - 1] if len(v.dims) > 1 else 0
    var value = SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]())
    value.exact = exact^
    value.shape = v.dims.copy()
    value.elem_dtype = v.dtype
    return value^


def fn_view_setting(who: String, key: String, v: FnView) raises -> SchemaValue:
    """A tensor's words as a SETTING of an estimator, or a keyword of one of its methods ({"@value": i} there, lane w1097):
    what a caller writes for it, so one element is a number, whatever the tensor's axes (a parameter `psill` of shape (1,)),
    and a line of them a list of numbers (a kernel's theta). A matrix stays the array it is. The parameter's own admission
    judges the value. Once per such value per call."""
    var value = fn_view_value(who, key, v)
    if value.kind != SCHEMA_VALUE_ARRAY or value.cols > 0:
        return value^
    if len(value.numbers) == 1:
        if len(value.exact) == 1:
            return SchemaValue(SCHEMA_VALUE_INT, value.numbers[0], value.exact[0], String(""))
        return SchemaValue(SCHEMA_VALUE_FLOAT, value.numbers[0], String(""))
    return SchemaValue(value.numbers.copy())
