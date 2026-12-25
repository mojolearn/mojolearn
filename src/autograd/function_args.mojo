# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAY ARGUMENTS OF A FUNCTION NODE (lane w884, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T7). What
`Session.function`'s arguments mapping may hold where the function takes an array (autograd/function_node.mojo
`fn_plan_build` reads the mapping; every other value is core/json_schema_value.mojo's):

  {"@input": i}                         tensor i of the node's inputs
  {"@input": [i, j, k]}                 an ARRAY LIST: tensors i, j and k, in that order (kruskal's samples, waverec's
                                        coefficients); a named list's items are arguments of their own, "graph.atom_ptr"
  {"@sparse": "csr", "data": {"@input": i}, "indices": {"@input": j}, "indptr": {"@input": k}, "shape": [r, c]}
                                        a SPARSE MATRIX by the names of SciPy's parts ("csc" the same three; "coo" data,
                                        row, col). "shape" may be {"@input": m}: the shape an earlier call answered
  {"@text": "word"} or {"@text": [..]}  a TEXT array: one text, or a list of them
  {"@input": i, "@text": "name"}        the TEXT output `name` of the call that made tensor i (a text is no tensor, so it
                                        is named beside one that the same call answered)
  [marker, marker, ...]                 an array list whose items are any of these
and, where the function takes NUMBERS and not an array (lane w883: SciPy's args of optimize.root and least_squares):
  {"@value": i}                         tensor i's float32 words, read at each call, are that call's tuple of numbers
                                        (`fn_value_argument`; autograd/ops_api.mojo `_function_run` fills the value), so
                                        the argument can carry a gradient (autograd/function_rules_solvers.mojo)

Each part of a sparse matrix is lent as every input is (autograd/ops_api.mojo `_function_lend`): the field an earlier
function answered, in its own width (float64 values, int64 offsets: no copy, no cast), or the tensor's own words; in a
device session, where they lie on the device when the function's array is marked "device_read" (lane w880: the part's
dtype word then carries core/device_write.mojo DEVICE_ARRAY_BIT, as a dense array's does). The
descriptor (core/c_array_block.mojo) says how many elements each part holds, so the core refuses a short part before it
reads one, and the function's own admission checks the rest, as for a single call. Whether the function takes a list, a
sparse matrix or a text there is the call's to say: nothing here knows a function.

CARE: the mapping is read once per node per session; a call builds one descriptor per sparse argument and copies no
element. State: none (a plan keeps a `FnArgs`)."""
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JSON_STRING, json_kind, json_count, json_item, json_member,
    json_number_int, json_string,
)
from core.json_schema_value import json_integer_token
from core.c_array_block import (
    CArrayBlock, C_LAYOUT_SPARSE, C_SPARSE_CSR, C_SPARSE_CSC, C_SPARSE_COO, c_sparse_words, c_sparse_counted,
)
from autograd.function_lend import fn_lend_word
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_I32, MEMBER_I64, MEMBER_F32, MEMBER_F64
from core.result_array import RESULT_DTYPE_TEXT

comptime FN_INPUT_MARK = "@input"
comptime FN_SPARSE_MARK = "@sparse"
comptime FN_TEXT_MARK = "@text"
comptime FN_VALUE_MARK = "@value"

#: what an array argument is (FnArgs.forms): a tensor; a sparse matrix (`parts`: its place in `sparse`); a text array
#: given in the mapping (its place in `texts`); a TEXT output of the call that made a tensor (its name's in `fields`)
comptime FN_ARG_INPUT = 0
comptime FN_ARG_SPARSE = 1
comptime FN_ARG_TEXT = 2
comptime FN_ARG_TEXT_FIELD = 3


struct FnSparse(Copyable, Movable):
    """One sparse argument: its layout, its three parts' inputs and names (values, minor indices, pointers; COO: values,
    columns, rows) and its shape, or the input that holds the shape (-1: `rows` and `cols` say it)."""
    var layout: Int
    var inputs: List[Int]
    var names: List[String]
    var rows: Int
    var cols: Int
    var shape_input: Int

    def __init__(out self):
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
    #: each text array's values, each NUL-ended, back to back, and how many it holds
    var texts: List[List[UInt8]]
    var text_counts: List[Int]
    var fields: List[String]
    #: every input some argument names
    var used: List[Int]
    #: lane w883: the arguments lent as NUMBERS ({"@value": i}): the place in the plan's `values` each fills, and the
    #: input it reads at every call
    var value_at: List[Int]
    var value_inputs: List[Int]

    def __init__(out self):
        self.value_at = List[Int]()
        self.value_inputs = List[Int]()
        self.forms = List[Int]()
        self.parts = List[Int]()
        self.sparse = List[FnSparse]()
        self.texts = List[List[UInt8]]()
        self.text_counts = List[Int]()
        self.fields = List[String]()
        self.used = List[Int]()

    def tensors_only(self) -> Bool:
        """Whether every array argument is a tensor (a derivative rule reads those only)."""
        for k in range(len(self.forms)):  # small-loop(the node's array arguments)
            if self.forms[k] != FN_ARG_INPUT:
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
        return fn_lend_word(self.dtype) if self.on_device else self.dtype


struct FnLending(Movable):
    """What one call's inputs need while it runs: where each input's one download lies (0 none yet; an input two
    arguments name is read once), the words a device session downloaded, and whether the host executor was synchronized."""
    var down: List[Int]
    var held: List[List[Float32]]
    var synced: Bool

    def __init__(out self, n_inputs: Int):
        self.down = List[Int](length=max(n_inputs, 1), fill=0)
        self.held = List[List[Float32]]()
        self.synced = False


def fn_array_marker(doc: JsonDoc, node: Int) -> Bool:
    """Whether a value of the arguments mapping is an array argument: a marker, or a list whose first item is one."""
    var at = node
    if json_kind(doc, node) == JSON_ARRAY and json_count(doc, node) > 0:
        at = json_item(doc, node, 0)
    return (json_member(doc, at, FN_INPUT_MARK) >= 0 or json_member(doc, at, FN_SPARSE_MARK) >= 0
            or json_member(doc, at, FN_TEXT_MARK) >= 0)


def fn_value_marker(doc: JsonDoc, node: Int) -> Bool:
    """Whether a value of the arguments mapping is {"@value": i} (lane w883)."""
    return json_kind(doc, node) == JSON_OBJECT and json_member(doc, node, FN_VALUE_MARK) >= 0


def fn_value_argument(who: String, key: String, doc: JsonDoc, node: Int, place: Int, mut args: FnArgs) raises:
    """{"@value": i} read into the node's lists: argument `key` is entry `place` of the plan's named values, filled at
    each call with the numbers of input i."""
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


def fn_value_numbers(who: String, key: String, v: FnView) raises -> List[Float64]:
    """The numbers of an input lent as a VALUE ({"@value": i}), read from the words every input is lent by (`v`: a
    tensor's float32 words, or the float32 or float64 field an earlier function answered, exactly). One read of them a
    call; integers are refused in words (a value of numbers is real)."""
    var count = 1
    for k in range(len(v.dims)):  # small-loop(the input's axes: at most 8)
        count *= v.dims[k]
    var numbers = List[Float64](capacity=max(count, 1))
    if v.dtype == MEMBER_F32:
        var words = fn_lent[DType.float32](v.address, count)
        for e in range(count):  # admission: one argument's numbers, once per call
            numbers.append(Float64(words[e]))
    elif v.dtype == MEMBER_F64:
        var words = fn_lent[DType.float64](v.address, count)
        for e in range(count):  # admission: one argument's numbers, once per call
            numbers.append(words[e])
    else:
        raise Error("TypeError: Session.function: " + who + ": argument '" + key + "' takes numbers; the input "
            + "{\"@value\": ..} names holds integers or another type (dtype code " + String(v.dtype) + ")")
    return numbers^


def fn_array_argument(who: String, key: String, doc: JsonDoc, node: Int, mut keys: List[String],
                      mut inputs: List[Int], mut args: FnArgs) raises:
    """Array argument `key` of function `who` read into the node's lists: one entry per array, a list's items in their
    order under the one key, as a caller of the C function gives them."""
    if json_kind(doc, node) == JSON_ARRAY:
        for i in range(json_count(doc, node)):  # small-loop(the list's items)
            _one_array(who, key, doc, json_item(doc, node, i), keys, inputs, args)
        return
    _one_array(who, key, doc, node, keys, inputs, args)


def _one_array(who: String, key: String, doc: JsonDoc, node: Int, mut keys: List[String], mut inputs: List[Int],
               mut args: FnArgs) raises:
    var text = json_member(doc, node, FN_TEXT_MARK)
    var mark = json_member(doc, node, FN_INPUT_MARK)
    if json_member(doc, node, FN_SPARSE_MARK) >= 0:
        var s = _sparse_argument(who, key, doc, node, args.used)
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
    if mark >= 0 and text >= 0 and json_count(doc, node) == 2 and json_kind(doc, text) == JSON_STRING:
        var one = _input_number(who, key, doc, mark, args.used)
        args.fields.append(json_string(doc, text))
        _entry(key, one, FN_ARG_TEXT_FIELD, len(args.fields) - 1, keys, inputs, args)
        return
    if text >= 0 and json_count(doc, node) == 1:
        _text_argument(who, key, doc, text, args)
        _entry(key, -1, FN_ARG_TEXT, len(args.texts) - 1, keys, inputs, args)
        return
    raise Error(fn_marker_refusal(who, key))


def fn_marker_refusal(who: String, key: String) -> String:
    """The refusal of an argument that is a mapping of no known form."""
    return ("TypeError: Session.function: " + who + ": argument '" + key + "' is a mapping; an argument is None, a bool, "
        + "a number, a string, a list of numbers or of strings, {\"@input\": i} naming input i, {\"@input\": [i, j]} a "
        + "list of inputs, {\"@sparse\": \"csr\", \"data\": .., \"indices\": .., \"indptr\": .., \"shape\": ..} a sparse "
        + "matrix by its parts, {\"@text\": [..]} an array of texts, {\"@value\": i} the numbers of input i as a value, or "
        + "{\"@make\": \"<Class>\", ...} an object made from its arguments")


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


def _text_argument(who: String, key: String, doc: JsonDoc, node: Int, mut args: FnArgs) raises:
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
    args.texts.append(bytes^)
    args.text_counts.append(count)


def _sparse_argument(who: String, key: String, doc: JsonDoc, node: Int, mut used: List[Int]) raises -> FnSparse:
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
        var mark = _lone_input(doc, json_member(doc, node, s.names[p]))
        if mark < 0:
            raise Error("TypeError: " + words)
        s.inputs.append(_input_number(who, key, doc, mark, used))
    var shape = json_member(doc, node, "shape")
    var mark = _lone_input(doc, shape)
    if mark >= 0:
        s.shape_input = _input_number(who, key, doc, mark, used)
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


def fn_lend_text(args: FnArgs, part: Int, key: String, mut block: CArrayBlock):
    """Text array `part` in the call's block: the plan's bytes, read in place."""
    var dims: List[Int] = [args.text_counts[part]]
    block.add(key, Int(args.texts[part].unsafe_ptr()), RESULT_DTYPE_TEXT, dims)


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
