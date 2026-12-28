# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECIPE WRITER IN CORE (lane misc-b, 2026-12-07; Andrew: everything behind the C interface): `mojolearn.recipe`
of the old package (bindings/mojolearn/_verify_recipe.py:393 `recipe`, its estimator form) through the generic C
function call, routed by core/function_rows_misc_b.mojo (table mojolearn.recipe.v1). Python-free.

WHAT IT WRITES (Python's dict, the same keys): {"format": "mojolearn.recipe.v1", "model": {"estimator": <class>,
"params": get_params(deep=False) without device and random_state}, "seed": random_state, "fit": fit_params, "data": the
generator's object as given, or {"file": "<stem>.data.npz", "sha256": <the file's SHA-256>} when the arrays X / y /
X_test are given (written beside `path` as an .npz: core/archive_member_common.mojo `archive_zip_bytes`, numpy's own
format), "outputs": {"digest", "score"[, "parameters"][, "predict": {"method", "on"}]}}, checked as Python's
`check_recipe` checks it, written to `path` when given (Python's json.dump(indent=1, sort_keys=True): `recipe_json_write`),
and returned as the answer (one JSON text, U8 "json"). A parameter value a recipe cannot carry (an estimator, a
callable, a dict of arrays) is refused in Python's words. The Sequential form (a layer table)
is written as Python writes it (lane NN2a2: {"sequential": {"description", "input_shape", "numeric_mode",
"options"}}, sequence/sequential_member.mojo `sequential_recipe_into`; its seed is fit_params' seed).

dict-valued arguments (data, fit_params) and parameters (true, false or a list of names) travel as JSON TEXT: the
adapter encodes its language's value once (WIRING of misc-b-RESULT.md: the param's "json_text" mark).

THE REQUEST (RECIPE_ADDRESSES 9, RECIPE_INTS 23, RECIPE_FLOATS 0; every word borrowed until return):
  addresses 0 the output bytes, 1 X, 2 y, 3 X_test, 4 data (JSON text), 5 fit_params (JSON text), 6 method (text),
            7 parameters (JSON text), 8 path (text); 0: None
  ints      0 the output capacity, 1 the model's state handle, 2-5 X's rows, columns, dtype word, rank, 6-9 y's, 10-13
            X_test's, 14 data's length, 15 fit_params', 16 method's, 17 parameters', 18 path's, 19 predict_on (0 None,
            1 train, 2 test), 20 score, 21 digest, 22 reserved

CARE: a verification tool, once per call: the parameters read once each, the arrays copied once into the file's
members (their bytes are the file), one SHA-256 of the file. No loop of the product. No state.
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr
from core.member_abi import MEMBER_I64, member_dtype_bytes
from core.member_dtypes import member_dtype_npy
from core.member_state_entry import member_state_find, MEMBER_STATE_LIBRARY
from core.member_schema_cache import schema_estimator_ref
from core.member_host_params import member_host_param_value
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.member_schema_text import schema_float_repr, schema_parse_float
from core.native_archive_write import NativeArchiveMember, archive_owned
from core.archive_member_common import archive_zip_bytes
from core.sha256 import sha256_hex
# NnSequential's recipe words through its unit's seam (sub-lane split-stack-nn: once per recipe call; the direct call in
# the single library)
from sequence.seam_nn_sequential import seam_sequential_recipe_into as sequential_recipe_into
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_NUMBER, JSON_TRUE, JSON_FALSE, json_parse, json_add_null,
    json_add_bool, json_add_number, json_add_string, json_add_array, json_add_object, json_push, json_put,
    json_member, json_kind, json_count, json_item, json_truthy, json_write, json_escape_into,
)
from core.json_schema_value import json_integer_token

comptime RECIPE_ABI = "mojolearn.recipe.v1"
comptime RECIPE_OP_RECIPE = 0
comptime RECIPE_OPERATION_COUNT = 1
comptime RECIPE_ADDRESSES = 9
comptime RECIPE_INTS = 23
comptime RECIPE_FLOATS = 0
comptime RECIPE_OPERATIONS_TEXT = "0 recipe -"
#: _verify_recipe.py FORMAT, NOT_PARAMS, SEED_PARAM
comptime RECIPE_FORMAT = "mojolearn.recipe.v1"
comptime RECIPE_SEED_PARAM = "random_state"
#: the C state table's family of Sequential (core/member_families.mojo NN_SEQUENTIAL; WIRE_WAVE1_CONTRACT.md A1)
comptime RECIPE_FAMILY_NN_SEQUENTIAL = 63

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _text_at(address: Int, length: Int) -> String:
    """A lent TEXT's bytes as a String (copied once; the caller's bytes are not NUL-ended)."""
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(one argument's bytes, once per call)
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _parse_text(mut doc: JsonDoc, address: Int, length: Int, what: String) raises -> Int:
    """A JSON-text argument parsed into `doc` (its root node); refused in words when it is not JSON."""
    var raw = List[UInt8](length=length, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(one argument's bytes, once per call)
        raw[i] = src[unsafe_offset=i]
    try:
        return json_parse(doc, raw)
    except:
        raise Error("TypeError: recipe: " + what + " must be plain values (a JSON text from the adapter)")


def recipe_float_token(x: Float64) -> String:
    """Python's json.dumps of a float (lane misc-b2): `float.__repr__` (core/member_schema_text.mojo
    `schema_float_repr`, exact digits), NaN / Infinity / -Infinity for the non-finite values (json's allow_nan
    spelling). Was Mojo's own float text (json_add_float), which is not Python's repr."""
    if x != x:
        return String("NaN")
    if x - x != 0.0:
        return String("Infinity") if x > 0.0 else String("-Infinity")
    return schema_float_repr(x)


def _number_node(mut doc: JsonDoc, v: SchemaValue, i: Int) -> Int:
    """Element i of a NUMBERS / ARRAY / DICT value: its exact int64 when the value carries its integers (an INTEGERS
    value: Python's ints), else the float."""
    if len(v.exact) == len(v.numbers) and i < len(v.exact):
        return json_add_number(doc, String(Int(v.exact[i])))
    return json_add_number(doc, recipe_float_token(v.numbers[i]))


def _value_node(mut doc: JsonDoc, v: SchemaValue, what: String) raises -> Int:
    """Python's `_plain` of one parameter value; Refused naming `what` for a value a recipe cannot carry. (lane
    misc-b2) An INT is its exact int64 (was the float view, which rounds above 2**53), a float Python's repr, a list
    of texts a list of strings, a dict with text keys an object (Python's `_plain` keeps such a dict; numeric keys are
    refused as Python refuses them)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return json_add_null(doc)
    if v.kind == SCHEMA_VALUE_BOOL:
        return json_add_bool(doc, v.number != 0.0 or v.integer != 0)
    if v.kind == SCHEMA_VALUE_INT:
        return json_add_number(doc, String(Int(v.integer)))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return json_add_number(doc, recipe_float_token(v.number))
    if v.kind == SCHEMA_VALUE_TEXT:
        if len(v.texts) > 0:
            var items = json_add_array(doc)
            for i in range(len(v.texts)):  # small-loop(one parameter's texts)
                json_push(doc, items, json_add_string(doc, v.texts[i]))
            return items
        return json_add_string(doc, v.text)
    if v.kind == SCHEMA_VALUE_NUMBERS or (v.kind == SCHEMA_VALUE_ARRAY and v.cols <= 0):
        var node = json_add_array(doc)
        for i in range(len(v.numbers)):  # small-loop(one parameter's numbers)
            json_push(doc, node, _number_node(doc, v, i))
        return node
    if v.kind == SCHEMA_VALUE_ARRAY:
        var node = json_add_array(doc)
        var rows = len(v.numbers) // v.cols
        for r in range(rows):  # small-loop(one parameter's rows)
            var row = json_add_array(doc)
            for c in range(v.cols):  # small-loop(one row's values)
                json_push(doc, row, _number_node(doc, v, r * v.cols + c))
            json_push(doc, node, row)
        return node
    if v.kind == SCHEMA_VALUE_DICT and len(v.keys) > 0 and len(v.keys) == len(v.numbers):
        var node = json_add_object(doc)
        var texts = len(v.texts) == len(v.keys)
        for i in range(len(v.keys)):  # small-loop(one parameter's entries)
            if texts and v.texts[i].byte_length() > 0 and v.numbers[i] != v.numbers[i]:
                json_put(doc, node, v.keys[i], json_add_string(doc, v.texts[i]))
            else:
                json_put(doc, node, v.keys[i], _number_node(doc, v, i))
        return node
    var kind_name = String("dict") if v.kind == SCHEMA_VALUE_DICT else (String("value of kind ") + String(v.kind))
    raise Error("ValueError: Refused: " + what + " holds a " + kind_name
                + ", which a recipe cannot carry (plain values only)")


def _name_before(a: String, b: String) -> Bool:
    """`a` sorts before `b` as Python sorts str keys (code point order = UTF-8 byte order)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(the bytes of two member names)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def recipe_json_write(doc: JsonDoc, node: Int, mut dst: List[UInt8], depth: Int) raises:
    """Python's `json.dump(value, indent=1, sort_keys=True)` (ensure_ascii, its default) of `node` (lane misc-b2;
    _verify_recipe.py:513): one space per level, "," at a line's end, ": " after a name, `{}` / `[]` for an empty
    container, the members of EVERY object in sorted order (was core/native_json_value.mojo `json_write`: two spaces and
    insertion order, sorted at the top two levels only). Number tokens are written as held (Python's own spelling:
    `recipe_float_token`, an int's digits, or a parsed adapter token). Once per recipe; the sort is over one object's
    members."""
    if depth > 128:
        raise Error("ValueError: recipe: the recipe nests deeper than 128 levels")
    var kind = json_kind(doc, node)
    if kind == JSON_NUMBER:
        var token = doc.text[node].copy()
        if not json_integer_token(token):
            # a float token spelled by Mojo (sequence/sequential_member.mojo `sequential_recipe_into` writes its options
            # with json_add_float) is written in Python's repr; an adapter's token (Python's own repr) reads back to
            # the same text. Exact: the shortest round-trip text parsed to its binary64 and printed by
            # `recipe_float_token`
            var parsed = schema_parse_float(token)
            if parsed.ok:
                token = recipe_float_token(parsed.number)
        var bytes = token.as_bytes()
        for i in range(len(bytes)):  # small-loop(the bytes of one number token)
            dst.append(bytes[i])
        return
    if kind != JSON_OBJECT and kind != JSON_ARRAY:
        json_write(doc, node, dst, depth)  # null, true, false, a string: the same text in both writers
        return
    var mapping = kind == JSON_OBJECT
    var count = len(doc.kids[node])
    if count == 0:
        dst.append(UInt8(123) if mapping else UInt8(91))
        dst.append(UInt8(125) if mapping else UInt8(93))
        return
    var order = List[Int](capacity=count)
    for i in range(count):  # small-loop(one container's members)
        order.append(i)
    if mapping:
        for i in range(1, count):  # small-loop(one object's members: insertion sort by name)
            var k = i
            while k > 0 and _name_before(doc.names[node][order[k]], doc.names[node][order[k - 1]]):
                var held = order[k]
                order[k] = order[k - 1]
                order[k - 1] = held
                k -= 1
    dst.append(UInt8(123) if mapping else UInt8(91))
    for i in range(count):  # driver-loop: over the members of one recipe container
        if i:
            dst.append(UInt8(44))
        dst.append(UInt8(10))
        for _ in range(depth + 1):  # small-loop(the indent: one space per level)
            dst.append(UInt8(32))
        if mapping:
            json_escape_into(dst, doc.names[node][order[i]])
            dst.append(UInt8(58))
            dst.append(UInt8(32))
        recipe_json_write(doc, doc.kids[node][order[i]], dst, depth + 1)
    dst.append(UInt8(10))
    for _ in range(depth):  # small-loop(the closing indent)
        dst.append(UInt8(32))
    dst.append(UInt8(125) if mapping else UInt8(93))


def _dtype_word(dtype: Int) raises -> String:
    var code = dtype & 255
    if code > MEMBER_I64:
        raise Error("TypeError: recipe: an array of dtype code " + String(code) + " has no .npz form here")
    return member_dtype_npy(code)


def _member(name: String, address: Int, rows: Int, cols: Int, dtype: Int, rank: Int) raises -> NativeArchiveMember:
    """One array as a member of the data file: its bytes copied once (row-major as lent)."""
    var width = member_dtype_bytes(dtype & 255)
    var shape = List[Int]()
    shape.append(rows)
    var count = rows
    if rank >= 2:
        shape.append(cols)
        count = rows * cols
    var bytes = List[UInt8](length=count * width, fill=0)
    if count > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=_U8P(unsafe_from_address=address), count=count * width)
    return archive_owned(name, _dtype_word(dtype), shape^, width, bytes^)


def _write(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _stem_and_dir(path: String) -> Tuple[String, String]:
    """os.path.splitext(basename(path))[0] and dirname(path) ("" for none)."""
    var slash = path.rfind("/")
    var base = String(path[byte=slash + 1:]) if slash >= 0 else path
    var directory = String(path[byte=:slash]) if slash >= 0 else String("")
    var dot = base.rfind(".")
    var stem = String(base[byte=:dot]) if dot > 0 else base
    return (stem^, directory^)


def _recipe(a: _IntP, q: _IntP) raises -> String:
    var entry = member_state_find(q[unsafe_offset=1])
    if entry[].library != MEMBER_STATE_LIBRARY:
        raise Error("ValueError: recipe: the model was made by another Mojolearn library in this process")
    ref record = entry[].record
    # lane NN2a2: a Sequential (family 63, its named constructors included) is written as Python's
    # {"sequential": {"numeric_mode", "input_shape", "description", "options"}} (_verify_recipe.py `_sequential_spec`);
    # its seed is fit_params' seed (moved out of fit below)
    var sequential = entry[].family == RECIPE_FAMILY_NN_SEQUENTIAL
    if record.index < 0 and not sequential:
        raise Error("ValueError: Refused: the model has no get_params, so its parameters cannot be written down")
    var name = record.name.copy()
    var doc = JsonDoc()
    var root = json_add_object(doc)
    var seed = json_add_null(doc)
    var model = json_add_object(doc)
    if sequential:
        var spec = json_add_object(doc)
        sequential_recipe_into(entry[].state, doc, spec)
        var mode = json_add_null(doc)
        for i in range(len(record.keys)):  # small-loop(the state's named values)
            if record.keys[i] == "numeric_mode" and record.values[i].kind == SCHEMA_VALUE_TEXT:
                mode = json_add_string(doc, record.values[i].text)
        json_put(doc, spec, "numeric_mode", mode)
        # the members in sorted order (description, input_shape, numeric_mode, options)
        var ordered = json_add_object(doc)
        var keys: List[String] = [String("description"), String("input_shape"), String("numeric_mode"),
                                  String("options")]
        for i in range(len(keys)):  # small-loop(4 members)
            json_put(doc, ordered, keys[i], json_member(doc, spec, keys[i]))
        json_put(doc, model, "sequential", ordered)
    else:
        # ---- the model: get_params(deep=False) without NOT_PARAMS; random_state is the recipe's seed
        ref e = schema_estimator_ref(record.index)[]
        var names = List[String]()
        for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per call)
            if e.params[j].name != "device":
                names.append(e.params[j].name.copy())
        for i in range(1, len(names)):  # small-loop(sorted, as json.dump(sort_keys=True) writes them)
            var k = i
            while k > 0 and names[k] < names[k - 1]:
                var held = names[k].copy()
                names[k] = names[k - 1].copy()
                names[k - 1] = held^
                k -= 1
        var params = json_add_object(doc)
        var what = "the parameters of " + name
        for j in range(len(names)):  # small-loop(the parameters, once per call)
            var node = _value_node(doc, member_host_param_value(record, names[j]), what)
            if names[j] == RECIPE_SEED_PARAM:
                seed = node
            else:
                json_put(doc, params, names[j], node)
        json_put(doc, model, "estimator", json_add_string(doc, name))
        json_put(doc, model, "params", params)
    # ---- the data: a generator's object, or the arrays written beside the recipe
    var x_given = a[unsafe_offset=1] != 0
    var data_given = a[unsafe_offset=4] != 0
    var path_given = a[unsafe_offset=8] != 0
    var path = _text_at(a[unsafe_offset=8], q[unsafe_offset=18]) if path_given else String("")
    if data_given and x_given:
        raise Error("ValueError: Refused: give the data once: X and y, or data")
    var data = -1
    var has_test = False
    if not data_given:
        if not x_given:
            raise Error("ValueError: Refused: recipe needs the data: X (and y), or data={'generator': ...}")
        if not path_given:
            raise Error("ValueError: Refused: recipe with arrays needs path: the arrays are written beside the "
                        + "recipe and named by their SHA-256")
        var members = List[NativeArchiveMember]()
        # np.savez's member order is the keyword order of `arrays` (X, y, X_test); the file's names are sorted the
        # same way
        members.append(_member("X", a[unsafe_offset=1], q[unsafe_offset=2], q[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5]))
        if a[unsafe_offset=3] != 0:
            members.append(_member("X_test", a[unsafe_offset=3], q[unsafe_offset=10], q[unsafe_offset=11], q[unsafe_offset=12], q[unsafe_offset=13]))
            has_test = True
        if a[unsafe_offset=2] != 0:
            members.append(_member("y", a[unsafe_offset=2], q[unsafe_offset=6], q[unsafe_offset=7], q[unsafe_offset=8], q[unsafe_offset=9]))
        var bytes = archive_zip_bytes(members)
        var parts = _stem_and_dir(path)
        var data_file = parts[0] + ".data.npz"
        var target = (parts[1] + "/" + data_file) if parts[1].byte_length() > 0 else data_file
        _write(target, bytes)
        data = json_add_object(doc)
        json_put(doc, data, "file", json_add_string(doc, data_file))
        json_put(doc, data, "sha256", json_add_string(doc, sha256_hex(bytes)))
    else:
        data = _parse_text(doc, a[unsafe_offset=4], q[unsafe_offset=14], "data")
        if json_kind(doc, data) != JSON_OBJECT:
            raise Error("ValueError: Refused: the recipe's data names a built-in generator or a file with its sha256")
        var args = json_member(doc, data, "args")
        has_test = json_truthy(doc, json_member(doc, args, "test_rows"))
    var fit = json_add_object(doc)
    if a[unsafe_offset=5] != 0:
        fit = _parse_text(doc, a[unsafe_offset=5], q[unsafe_offset=15], "fit_params")
        if json_kind(doc, fit) != JSON_OBJECT:
            raise Error("TypeError: recipe: fit_params must be a dict of plain values")
        if sequential:
            # Python: `seed = fit.pop("seed")` for a Sequential
            var kept_names = List[String]()
            var kept_kids = List[Int]()
            for i in range(len(doc.names[fit])):  # small-loop(fit_params' members)
                if doc.names[fit][i] == "seed":
                    seed = doc.kids[fit][i]
                else:
                    kept_names.append(doc.names[fit][i].copy())
                    kept_kids.append(doc.kids[fit][i])
            doc.names[fit] = kept_names^
            doc.kids[fit] = kept_kids^
    # ---- the outputs
    var outputs = json_add_object(doc)
    json_put(doc, outputs, "digest", json_add_bool(doc, q[unsafe_offset=21] != 0))
    var parameters_on = False
    if a[unsafe_offset=7] != 0:
        var p = _parse_text(doc, a[unsafe_offset=7], q[unsafe_offset=17], "parameters")
        var kind = json_kind(doc, p)
        if kind == JSON_ARRAY:
            if json_count(doc, p) == 0:
                raise Error("ValueError: Refused: outputs.parameters is true (every fitted parameter) or a list of "
                            + "parameter names")
            for i in range(json_count(doc, p)):  # small-loop(the parameter names)
                if json_kind(doc, json_item(doc, p, i)) != JSON_STRING:
                    raise Error("ValueError: Refused: outputs.parameters is true (every fitted parameter) or a list "
                                + "of parameter names")
            json_put(doc, outputs, "parameters", p)
            parameters_on = True
        elif kind == JSON_TRUE:
            json_put(doc, outputs, "parameters", json_add_bool(doc, True))
            parameters_on = True
        elif kind != JSON_FALSE:
            raise Error("ValueError: Refused: outputs.parameters is true (every fitted parameter) or a list of "
                        + "parameter names")
    var method_on = a[unsafe_offset=6] != 0 and q[unsafe_offset=16] > 0
    if method_on:
        var predict = json_add_object(doc)
        json_put(doc, predict, "method", json_add_string(doc, _text_at(a[unsafe_offset=6], q[unsafe_offset=16])))
        var on = String("train") if q[unsafe_offset=19] == 1 else (String("test") if q[unsafe_offset=19] == 2 else (
            String("test") if has_test else String("train")))
        json_put(doc, predict, "on", json_add_string(doc, on))
        json_put(doc, outputs, "predict", predict)
    json_put(doc, outputs, "score", json_add_bool(doc, q[unsafe_offset=20] != 0))
    # check_recipe: identical mode, and something hashed
    for i in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[i] == "numeric_mode" and record.values[i].text.byte_length() > 0 and (
                record.values[i].text != "identical"):
            raise Error("ValueError: Refused: the recipe is set to numeric_mode='" + record.values[i].text
                        + "', which makes no promise about bits; a recipe is verified in identical mode only")
    if not (q[unsafe_offset=21] != 0 or q[unsafe_offset=20] != 0 or parameters_on or method_on):
        raise Error("ValueError: Refused: the recipe hashes nothing: outputs names digest, parameters, predict or "
                    + "score")
    # ---- the recipe, keys in Python's sorted order
    json_put(doc, root, "data", data)
    json_put(doc, root, "fit", fit)
    json_put(doc, root, "format", json_add_string(doc, String(RECIPE_FORMAT)))
    json_put(doc, root, "model", model)
    json_put(doc, root, "outputs", outputs)
    json_put(doc, root, "seed", seed)
    var text = List[UInt8]()
    recipe_json_write(doc, root, text, 0)  # lane misc-b2: Python's indent=1, every level sorted
    if path_given:
        var file = text.copy()
        file.append(10)
        _write(path, file)
    text.append(0)
    var answer = unsafe_string_from_utf8_cstr(text.unsafe_ptr())
    _ = text
    return answer^


def recipe_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != RECIPE_ADDRESSES or np != RECIPE_INTS or nf != RECIPE_FLOATS or not aa or not pp or not result):
            raise Error("RuntimeError: recipe entry: the request layout differs")
        if operation != RECIPE_OP_RECIPE:
            raise Error("RuntimeError: unknown recipe operation " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var text = _recipe(a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: recipe entry: the answer has " + String(length) + " bytes, the buffer holds "
                + String(q[unsafe_offset=0]))
        unsafe_memcpy(dest=_U8P(unsafe_from_address=a[unsafe_offset=0]), src=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())),
                      count=length)
        _ = bytes
        _ = text
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
