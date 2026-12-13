# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY'S LANE DECODER (lane w55-fn-verify-tables, 2026-12-13): a lane of a unit's PACKED table
(core/verify_table_<unit>.mojo, written by tools/ops/gen_verify_table.py as packed rows: core/packed_rows.mojo) decoded
into the `VerifyLane` the run reads (core/verify_types.mojo), field for field what the table's generated statements
built before (`var lane = VerifyLane(...)`, `lane.x = ...`, `call_0.keys.append(...)`: about 52,000 lines of them in 21
tables, compiled into 21 units). The tables are now constants and THIS is the one body that builds a lane; it is
compiled into the front only (core/core_verify.mojo `_built`), which is where every lane runs.

A LANE'S ROW (tools/ops/packed_statements.py writes it from the same statements the generator wrote before):

    name:text  kind:int  gpu_only:int  fixture:int  fit_form:int      the VerifyLane constructor's words (`expected` is
                                                                      the front's: its index holds the references)
    then FIELD OPS until the END word (-1):
      <field number>  <its value>
    The field numbers are the `if f == N:` chains below, one chain per record: `_lane_field`, `_call_field`,
    `_make_field`, `_grid_field`. A plain field is ASSIGNED its value; a list field is APPENDED one element per op (a
    pair helper of the old statements, `_ki(lane.keys, lane.values, ...)`, is two ops: the key, then the value). A
    field that holds records (calls, after, makes, peer, grid) appends ONE record per op: the record's constructor
    words, then its own field ops until its own END word.

THE GENERATOR READS THIS FILE (tools/ops/packed_statements.py `decoder_fields`): each `if f == N:` / `elif f == N:`
line and the ONE statement under it give the field's number, whether it is assigned or appended, and its value's form
(`r.text()`, `r.int()`, `r.int() != 0`, `r.float()`, `Int64(r.int())`, `Float32(r.float())`, `_value(r)`,
`_array(r)`, `_made_ref(r)`, `_call(r)`, `_make(r)`, `_grid(r)`). So a new field of core/verify_types.mojo is ONE new
case here (the next free number of its chain, one statement) and nothing in the generator; a statement of a lane whose
field has no case here is refused by the generator, naming this file. Keep each case to that one-statement form.

Cost: once per lane per verify run (the lane's lists are built once, as the generated statements built them); nothing
of this file is on a product call path. Serial by nature: one lane's row is one stream. No state.
"""
from core.packed_rows import PackedReader
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.schema_bytes_value import schema_bytes_value_hex
from core.verify_types import (
    VerifyLane, VerifyArray, VerifyRef, VerifyMake, VerifyGrid, VerifyCall, verify_hex_bytes,
)

comptime _WORDS = "mojolearn core verify: "

#: the END word of a record's field ops (a field number is never negative)
comptime VERIFY_PACK_END = -1

#: THE VALUE FORMS of `_value` (tools/ops/gen_verify_table.py VALUE_FORMS writes the same numbers; each is the
#: SchemaValue expression the generated statements held, named beside it)
comptime _VALUE_INT = 0        # SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(i), String(""))            (`_ki`)
comptime _VALUE_FLOAT = 1      # SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))                      (`_kf`)
comptime _VALUE_BOOL = 2       # SchemaValue(SCHEMA_VALUE_BOOL, 1.0 | 0.0, String(""))               (`_kb`)
comptime _VALUE_TEXT = 3       # SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text)                           (`_kt`)
comptime _VALUE_NONE = 4       # SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))                     (`_kn`)
comptime _VALUE_NUMBERS = 5    # SchemaValue(numbers)
comptime _VALUE_ARRAY = 6      # SchemaValue(SCHEMA_VALUE_ARRAY, numbers, cols, List[String]())
comptime _VALUE_INTEGERS = 7   # `_integers_value(exact)`
comptime _VALUE_TEXTS = 8      # `_texts_value(items)`
comptime _VALUE_DICT = 9       # `_dict_value(keys, numbers, texts)`
comptime _VALUE_TREE = 10      # `_tree_value(exact, numbers, texts)`
comptime _VALUE_BYTES = 11     # `schema_bytes_value_hex(items)`
comptime _VALUE_ZEROS = 12     # SchemaValue(List[Float64](length=n, fill=0.0))
comptime _VALUE_ZERO_ARRAY = 13  # SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](length=n, fill=0.0), 0, List[String]())


def _count(mut r: PackedReader, what: StaticString) raises -> Int:
    """A list's element count (never negative: a table of another generator is refused in words, not indexed)."""
    var n = r.int()
    if n < 0:
        raise Error("RuntimeError: " + _WORDS + "a packed lane holds " + String(n) + " " + String(what)
            + " (run python3 tools/ops/gen_verify_table.py and rebuild)")
    return n


def _floats(mut r: PackedReader) raises -> List[Float64]:
    var n = _count(r, "numbers")
    var values = List[Float64](capacity=max(n, 1))
    for k in range(n):  # small-loop(the elements of one lane value)
        values.append(r.float())
    return values^


def _exact(mut r: PackedReader) raises -> List[Int64]:
    var n = _count(r, "integers")
    var values = List[Int64](capacity=max(n, 1))
    for k in range(n):  # small-loop(the elements of one lane value)
        values.append(Int64(r.int()))
    return values^


def _ints(mut r: PackedReader) raises -> List[Int]:
    var n = _count(r, "words")
    var values = List[Int](capacity=max(n, 1))
    for k in range(n):  # small-loop(the makes one reference names)
        values.append(r.int())
    return values^


def _texts(mut r: PackedReader) raises -> List[String]:
    var n = _count(r, "texts")
    var values = List[String](capacity=max(n, 1))
    for k in range(n):  # small-loop(the items of one lane value)
        values.append(r.text())
    return values^


def _integers_value(var values: List[Int64]) -> SchemaValue:
    """An INTEGERS value as the C library decodes MOJOLEARN_VALUE_INTEGERS (a vector: float64 views, `exact`). (Was
    one copy in each generated table.)"""
    var views = List[Float64](capacity=max(len(values), 1))
    for k in range(len(values)):  # small-loop(the elements of one case value)
        views.append(Float64(values[k]))
    var whole = SchemaValue(views^)
    whole.exact = values^
    return whole^


def _texts_value(var values: List[String]) -> SchemaValue:
    """A TEXTS value as the C library decodes MOJOLEARN_VALUE_TEXTS (kind TEXT, joined by \\x1f, `texts`)."""
    var joined = String("")
    for k in range(len(values)):  # small-loop(the items of one case value)
        if k > 0:
            joined += chr(31)
        joined += values[k]
    var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
    listed.texts = values^
    return listed^


def _dict_value(var keys: List[String], var numbers: List[Float64], var texts: List[String]) -> SchemaValue:
    """A DICT value of text keys: `keys`, their numbers (NaN for a None or a text) and their texts ("" for a number),
    as the C library decodes MOJOLEARN_VALUE_DICT with text values (ABI 13); no keys: numeric keys then values."""
    var d = SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, keys^)
    d.texts = texts^
    return d^


def _tree_value(var exact: List[Int64], var numbers: List[Float64], var texts: List[String]) -> SchemaValue:
    """A TREE value as the C library decodes MOJOLEARN_VALUE_TREE (core/member_param_tree.mojo): its n nodes
    pre-order, `exact` 2n words (kind | children << 8, then an INT's value), `numbers` and `texts` n each."""
    var t = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var n = len(numbers)
    t.kind = 16
    t.exact = exact^
    t.numbers = numbers^
    t.texts = texts^
    t.integer = Int64(n)
    t.number = Float64(n)
    return t^


def _value(mut r: PackedReader) raises -> SchemaValue:
    """One SchemaValue of a lane: its form word (`_VALUE_*`), then the form's words."""
    var form = r.int()
    if form == _VALUE_INT:
        return SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(r.int()), String(""))
    if form == _VALUE_FLOAT:
        return SchemaValue(SCHEMA_VALUE_FLOAT, r.float(), String(""))
    if form == _VALUE_BOOL:
        if r.int() != 0:
            return SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
        return SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String(""))
    if form == _VALUE_TEXT:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, r.text())
    if form == _VALUE_NONE:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if form == _VALUE_NUMBERS:
        return SchemaValue(_floats(r))
    if form == _VALUE_ARRAY:
        var numbers = _floats(r)
        var cols = r.int()
        return SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]())
    if form == _VALUE_INTEGERS:
        return _integers_value(_exact(r))
    if form == _VALUE_TEXTS:
        return _texts_value(_texts(r))
    if form == _VALUE_DICT:
        var keys = _texts(r)
        var numbers = _floats(r)
        var texts = _texts(r)
        return _dict_value(keys^, numbers^, texts^)
    if form == _VALUE_TREE:
        var exact = _exact(r)
        var numbers = _floats(r)
        var texts = _texts(r)
        return _tree_value(exact^, numbers^, texts^)
    if form == _VALUE_BYTES:
        return schema_bytes_value_hex(_texts(r))
    if form == _VALUE_ZEROS:
        return SchemaValue(List[Float64](length=_count(r, "zeros"), fill=0.0))
    if form == _VALUE_ZERO_ARRAY:
        return SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](length=_count(r, "zeros"), fill=0.0), 0, List[String]())
    raise Error("RuntimeError: " + _WORDS + "a packed lane holds a value of form " + String(form)
        + " (run python3 tools/ops/gen_verify_table.py and rebuild)")


def _array(mut r: PackedReader) raises -> VerifyArray:
    """One VerifyArray: its key, its dtype word, its extents (their count first) and its bytes as hex (the text the
    generated statements gave `verify_hex_bytes`)."""
    var key = r.text()
    var dtype = r.int()
    var shape = _exact(r)
    return VerifyArray(key^, dtype, shape^, verify_hex_bytes(r.text()))


def _made_ref(mut r: PackedReader) raises -> VerifyRef:
    """One VerifyRef: its param, whether it is a list, the makes it names and their names."""
    var param = r.text()
    var is_list = r.int() != 0
    var makes = _ints(r)
    var names = _texts(r)
    return VerifyRef(param^, is_list, makes^, names^)


def _no_field(record: StaticString, f: Int) -> Error:
    return Error("RuntimeError: " + _WORDS + "a packed lane names field " + String(f) + " of " + String(record)
        + ", which core/verify_decode.mojo does not decode (the table is of another generator: run python3 "
        + "tools/ops/gen_verify_table.py and rebuild)")


def _grid_field(mut grid: VerifyGrid, f: Int, mut r: PackedReader) raises:
    if f == 0:
        grid.values.append(_value(r))
    else:
        raise _no_field("VerifyGrid", f)


def _grid(mut r: PackedReader) raises -> VerifyGrid:
    """One VerifyGrid: `which`, `key`, then its field ops to its END word."""
    var which = r.int()
    var grid = VerifyGrid(which, r.text())
    var f = r.int()
    while f != VERIFY_PACK_END:  # small-loop(the candidates of one grid key)
        _grid_field(grid, f, r)
        f = r.int()
    return grid^


def _make_field(mut make: VerifyMake, f: Int, mut r: PackedReader) raises:
    if f == 0:
        make.keys.append(r.text())
    elif f == 1:
        make.values.append(_value(r))
    elif f == 2:
        make.refs.append(_made_ref(r))
    elif f == 3:
        make.fit = r.int() != 0
    elif f == 4:
        make.fit_arrays.append(_array(r))
    elif f == 5:
        make.fill_method = r.text()
    elif f == 6:
        make.fill_rule = r.int()
    elif f == 7:
        make.fill_keys.append(r.text())
    elif f == 8:
        make.fill_values.append(r.int())
    elif f == 9:
        make.on_make = r.int()
    elif f == 10:
        make.on_method = r.text()
    elif f == 11:
        make.on_function = r.text()
    else:
        raise _no_field("VerifyMake", f)


def _make(mut r: PackedReader) raises -> VerifyMake:
    """One VerifyMake: its estimator, then its field ops to its END word."""
    var make = VerifyMake(r.text())
    var f = r.int()
    while f != VERIFY_PACK_END:  # small-loop(the statements of one make)
        _make_field(make, f, r)
        f = r.int()
    return make^


def _call_field(mut call: VerifyCall, f: Int, mut r: PackedReader) raises:
    if f == 0:
        call.on = r.int()
    elif f == 1:
        call.keys.append(r.text())
    elif f == 2:
        call.values.append(_value(r))
    elif f == 3:
        call.refs.append(_made_ref(r))
    elif f == 4:
        call.ref_keys.append(r.text())
    elif f == 5:
        call.ref_calls.append(r.int())
    elif f == 6:
        call.arrays.append(_array(r))
    elif f == 7:
        call.digest = r.int() != 0
    elif f == 8:
        call.on_call = r.int()
    elif f == 9:
        call.tamper = r.int() != 0
    elif f == 10:
        call.keep_picks.append(r.text())
    elif f == 11:
        call.array_ref_calls.append(r.int())
    elif f == 12:
        call.array_ref_fields.append(r.text())
    elif f == 13:
        call.keep_result = r.int() != 0
    elif f == 14:
        call.keep_inout = r.int() != 0
    elif f == 15:
        call.function = r.text()
    elif f == 16:
        call.make = r.text()
    elif f == 17:
        call.make_fit = r.text()
    elif f == 18:
        call.json_dict_keys.append(r.text())
    elif f == 19:
        call.json_dict_calls.append(r.int())
    elif f == 20:
        call.json_dict_fields.append(r.text())
    elif f == 21:
        call.json_remap_of.append(r.int())
    elif f == 22:
        call.json_remap_names.append(r.text())
    elif f == 23:
        call.json_remap_calls.append(r.int())
    elif f == 24:
        call.named_arrays = r.int() != 0
    elif f == 25:
        call.saved_values.append(r.int())
    elif f == 26:
        call.saved_of.append(r.int())
    elif f == 27:
        call.load_path = r.text()
    elif f == 28:
        call.load_as = r.text()
    else:
        raise _no_field("VerifyCall", f)


def _call(mut r: PackedReader) raises -> VerifyCall:
    """One VerifyCall: its method, then its field ops to its END word."""
    var call = VerifyCall(r.text())
    var f = r.int()
    while f != VERIFY_PACK_END:  # small-loop(the statements of one call)
        _call_field(call, f, r)
        f = r.int()
    return call^


def _lane_field(mut lane: VerifyLane, f: Int, mut r: PackedReader) raises:
    if f == 0:
        lane.before_fit = r.int() != 0
    elif f == 1:
        lane.keys.append(r.text())
    elif f == 2:
        lane.values.append(_value(r))
    elif f == 3:
        lane.fit_keys.append(r.text())
    elif f == 4:
        lane.fit_values.append(_value(r))
    elif f == 5:
        lane.arrays.append(_array(r))
    elif f == 6:
        lane.estimator = r.text()
    elif f == 7:
        lane.fit_method = r.text()
    elif f == 8:
        lane.makes.append(_make(r))
    elif f == 9:
        lane.refs.append(_made_ref(r))
    elif f == 10:
        lane.grid.append(_grid(r))
    elif f == 11:
        lane.call_method = r.text()
    elif f == 12:
        lane.call_input = r.int()
    elif f == 13:
        lane.call_keys.append(r.text())
    elif f == 14:
        lane.call_values.append(_value(r))
    elif f == 15:
        lane.digest_make = r.int()
    elif f == 16:
        lane.calls.append(_call(r))
    elif f == 17:
        lane.digest_call = r.int()
    elif f == 18:
        lane.calls_first = r.int() != 0
    elif f == 19:
        lane.ref_keys.append(r.text())
    elif f == 20:
        lane.ref_calls.append(r.int())
    elif f == 21:
        lane.fill_method = r.text()
    elif f == 22:
        lane.fill_rule = r.int()
    elif f == 23:
        lane.fill_keys.append(r.text())
    elif f == 24:
        lane.fill_values.append(r.int())
    elif f == 25:
        lane.shards = r.int() != 0
    elif f == 26:
        lane.skip_fields.append(r.text())
    elif f == 27:
        lane.saved_keys.append(r.text())
    elif f == 28:
        lane.saved_makes.append(r.int())
    elif f == 29:
        lane.peer.append(_make(r))
    elif f == 30:
        lane.peer_method = r.text()
    elif f == 31:
        lane.file_names.append(r.text())
    elif f == 32:
        lane.file_texts.append(r.text())
    elif f == 33:
        lane.state_fields.append(r.text())
    elif f == 34:
        lane.after.append(_call(r))
    elif f == 35:
        lane.same_as = r.text()
    elif f == 36:
        lane.expect_values.append(r.float())
    elif f == 37:
        lane.expect_atol = r.float()
    elif f == 38:
        lane.needs_float64 = r.int() != 0
    elif f == 39:
        lane.source_batch = r.int()
    elif f == 40:
        lane.fit_arrays.append(_array(r))
    elif f == 41:
        lane.fit_dst_shape.append(Int64(r.int()))
    elif f == 42:
        lane.fit_dst_dtype = r.int()
    elif f == 43:
        lane.function_path = r.text()
    elif f == 44:
        lane.roundtrip = r.int() != 0
    elif f == 45:
        lane.batch = r.int() != 0
    elif f == 46:
        lane.expect_refusal = r.text()
    elif f == 47:
        lane.fit_weights.append(Float32(r.float()))
    elif f == 48:
        lane.fit_partial = r.int() != 0
    elif f == 49:
        lane.fit_block.append(_array(r))
    elif f == 50:
        lane.partial_fits = r.int()
    elif f == 51:
        lane.tamper_value = r.text()
    elif f == 52:
        lane.file_binary.append(r.int() != 0)
    elif f == 53:
        lane.file_tamper.append(r.int())
    elif f == 54:
        lane.set_keys.append(r.text())
    elif f == 55:
        lane.set_values.append(_value(r))
    elif f == 56:
        lane.set_after_fit = r.int() != 0
    elif f == 57:
        lane.refusal_cpu_only = r.int() != 0
    elif f == 58:
        lane.cpu_column = r.int() != 0
    elif f == 59:
        lane.param_reads.append(r.text())
    elif f == 60:
        lane.resident = r.int() != 0
    else:
        raise _no_field("VerifyLane", f)


def verify_lane_decode(mut r: PackedReader) raises -> VerifyLane:
    """The lane of one packed row (module note, A LANE'S ROW), built fresh (its own lists), without a reference (the
    front's index holds them: core/core_verify.mojo sets `expected`). Once per lane per verify run."""
    var name = r.text()
    var kind = r.int()
    var gpu_only = r.int() != 0
    var fixture = r.int()
    var fit_form = r.int()
    var lane = VerifyLane(name^, kind, String(""), gpu_only, fixture, fit_form)
    var f = r.int()
    while f != VERIFY_PACK_END:  # small-loop(the statements of one lane)
        _lane_field(lane, f, r)
        f = r.int()
    return lane^
