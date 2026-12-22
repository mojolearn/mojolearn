# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECIPE RUNNER IN CORE (lane recipe-core, 2026-12-07; Andrew: "YES GO IN CORE. can we just have everything go in
core?"): `python -m mojolearn verify --recipe R [--against RECORD] [--record-out PATH] [--tamper-test] [--json]` of the
old package (bindings/mojolearn/_verify_recipe.py `cmd_recipe`, `fit_on_devices`, `run_recipe`, `build_model`,
`compare_results`, `check_against`, `self_test`) as ONE core function, `verify_recipe`, through the generic C function
call (core/function_call.mojo), routed by core/function_rows_recipe.mojo (table mojolearn.verify_recipe.v1). Every
adapter calls this one body; the adapter prints `lines` (or the JSON) and exits with `exit`. Python-free.

WHAT IT RUNS, step by step, each through THE SAME core entries the C calls take (never a second implementation):
  the recipe   JSON text, a path to it (its data file relative to its directory), or `example:<name>`
               (core/recipe_examples.mojo); checked as `check_recipe` checks it, in its words.
  the data     core/recipe_data.mojo: a built-in generator over NumPy's own default_rng stream
               (randstreams/numpy_pcg64.mojo, bit for bit), or the .npz file refused unless its SHA-256 is the recipe's.
  the model    an estimator made BY NAME (core/member_state_ops.mojo `member_state_new_named`, mojolearn_estimator_
               new_named's body, after `member_host_named_refusal`), the recipe's seed as its random_state; or a
               Sequential made by name (numeric_mode, input_shape), its layer METHODS called in order with their
               positional arguments in the method's declared order and their keywords (core/member_host_door.mojo
               `member_host_call`, mojolearn_member_call_named's body; a {"sequential": [...]} argument a nested
               Sequential made the same way and handed over by handle), then compile; or its layer table and options
               (the description form `recipe()` writes: sequence/sequential_member.mojo `sequential_recipe_load`).
  the fit      core/member_state_ops.mojo `member_state_fit` (mojolearn_member_fit's body) on X and y with the
               recipe's fit keywords (the seed as a Sequential's fit seed); a keyword that names one of the fit
               method's arrays (a Sequential's target_lengths / lengths) goes in its array block, as
               mojolearn_member_call_named hands it.
  the outputs  in the old order: the fitted parameters (a Sequential's named_parameters through its method; an
               estimator's served fitted attributes ending in "_", by name, as mojolearn_estimator_attribute reads
               them), the fitted digest (core/member_digest.mojo `member_digest_hex`, digest_), the method's answers
               on the stated rows (`member_host_call_result`, mojolearn_member_call_named's RESULT body), the score
               (`member_host_apply` SCORE, mojolearn_member_call's body): each described as `describe_output` (shape,
               dtype, SHA-256, first values), its NaN / infinity count, and its bytes (base64) when at most 1 MiB.
  the verdict  `compare_results` over every column's result (IDENTICAL, DIVERGENT with the first differing value,
               NOT FINITE, NOT RUN), then, with `against`, over this run and another machine's record after
               `check_against` (same recipe, data and version); the tamper test's four controls.
A C library is ONE column. This library answers its own column; on a GPU column the CPU column's library (`library`,
else $MOJOLEARN_LIB_DIR/libmojolearn_core, else the libmojolearn_core beside this library:
core/package_version_read.mojo `cpu_library_path`) is opened by its C ABI and asked the same recipe with
`result_only` (its column's result record alone), so a GPU install compares the CPU and the GPU as the old command
did, each a fresh fit.
The record (Python's: format, recipe, recipe_sha256, data_sha256, version, vendor, machine, system, made, results,
verdict) is written to `record_out`, else `<stem>.record.json` beside the recipe path (`example-<name>.record.json`
for a shipped one; none for a recipe given as JSON text), as json.dump(indent=1, sort_keys=True) writes it
(core/recipe_entry.mojo `recipe_json_write`). `save` (the C form's addition) saves the fitted model there (a
Sequential's checkpoint through its save (optimizer=True), with its verify sidecar; an estimator's model file, the
bytes of mojolearn_model_save), so a later verify_model reads it.

THE REQUEST (VERIFY_RECIPE_ADDRESSES 6, VERIFY_RECIPE_INTS 9, VERIFY_RECIPE_FLOATS 0; every word borrowed until return):
  addresses 0 the output bytes, 1 recipe (TEXT), 2 against (TEXT; 0 None), 3 record_out (TEXT; 0 None), 4 save (TEXT;
            0 None), 5 library (TEXT; 0 None)
  ints      0 the output capacity, 1-5 the five texts' lengths, 6 tamper_test, 7 result_only, 8 reserved

CARE (AGENTS.md "Care", the brief's): a recipe step pays what the same call through C pays and nothing more: each step
is ONE call of the core entry the C function would make (the state looked up once per step by its handle, as the C
entry looks it up), with the values decoded once from the recipe. No loop of the product is entered by this file; its
own loops are over the recipe's steps, outputs and bytes, once per verify. No state is kept between calls.
"""
from std.ffi import OwnedDLHandle, external_call, c_int
from std.os import getenv, remove
from std.os.path import exists
from std.sys.info import CompilationTarget
from std.memory import unsafe_memcpy, bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr, library_last_error
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_OP_SCORE,
    MEMBER_OP_FIT, MEMBER_FAMILY_QUERY, member_dtype_bytes,
)
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find, schema_attribute_read, schema_attribute_copy
from core.member_schema_types import (
    SchemaValue, SchemaNested, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_ATTR_NONE,
)
from core.member_schema_text import schema_float_repr, schema_parse_float
from core.member_host_door import member_host_named_refusal, member_host_call, member_host_call_result, member_host_apply
from core.member_state_ops import member_state_new_named, member_state_fit, member_state_free, member_state_nested_of
from core.member_state_entry import MemberStatePtr, member_state_find
from core.member_digest import member_digest_hex
from core.member_meta_archive import meta_model_save_into
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used, member_used_vendor_name, member_used_mode_name
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.package_version_read import cpu_library_path  # the CPU column's library: library=, the variable, or beside
from core.result_store import ResultArray
from core.runtime_fn_entry import runtime_gpu_arch
from core.sha256 import Sha256, sha256_hex_addr
from recipe.recipe_entry import recipe_json_write, recipe_float_token
from core.recipe_examples import recipe_example_text, RECIPE_EXAMPLE_NAMES
from recipe.recipe_data import (
    RecipeData, RecipeArray, recipe_generate, recipe_load_file, recipe_data_sha256, recipe_dtype_name,
    recipe_read_file, RECIPE_DTYPE_BOOL,
)
from core.archive_member_common import archive_zip_bytes
from core.native_archive_write import NativeArchiveMember, archive_owned
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse,
    json_add_null, json_add_bool, json_add_int, json_add_number, json_add_string, json_add_array, json_add_object,
    json_push, json_put, json_member, json_kind, json_count, json_item, json_string, json_truthy, json_number_int,
    json_escape_into, json_write,
)
# NnSequential's recipe load through its unit's seam (sub-lane split-stack-nn: once per verify_recipe call; the direct
# call in the single library)
from sequence.seam_nn_sequential import seam_sequential_recipe_load as sequential_recipe_load

comptime VERIFY_RECIPE_ABI = "mojolearn.verify_recipe.v1"
comptime VERIFY_RECIPE_OP = 0
comptime VERIFY_RECIPE_OPERATION_COUNT = 1
comptime VERIFY_RECIPE_ADDRESSES = 6
comptime VERIFY_RECIPE_INTS = 9
comptime VERIFY_RECIPE_FLOATS = 0
comptime VERIFY_RECIPE_OPERATIONS_TEXT = "0 verification.recipe -"
#: _verify_recipe.py FORMAT, RECORD_FORMAT, the exit codes, RECORD_VALUES_MAX, PARAM_PREFIX
comptime RECIPE_FORMAT = "mojolearn.recipe.v1"
comptime RECIPE_RECORD_FORMAT = "mojolearn.recipe-record.v1"
comptime EXIT_IDENTICAL = 0
comptime EXIT_DIVERGENT = 1
comptime EXIT_USAGE = 2
comptime EXIT_REFUSED = 3
comptime EXIT_CANNOT_RUN = 4
comptime EXIT_NOT_FINITE = 5
comptime RECORD_VALUES_MAX = 1048576
comptime PARAM_PREFIX = "param:"
comptime _HEAD_VALUES = 4
#: the Sequential member family (core/member_families.mojo NN_SEQUENTIAL; WIRE_WAVE1_CONTRACT.md A1)
comptime _FAMILY_NN_SEQUENTIAL = 63
#: the other library's answer buffer (the schema's bound of the output: once per verify)
comptime _OTHER_CAPACITY = 16777216
#: C ABI words of the other library (capi/mojolearn_core.h)
comptime _DEVICE_CPU = 1
comptime _VALUE_BOOL = 2
comptime _VALUE_TEXT = 3
comptime _DTYPE_U8 = 4
#: the first word of a refusal: Refused (exit 3) or a side that could not run (NOT RUN)
comptime _REFUSED = "Refused: "
comptime _CANNOT = "CannotRun: "

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


# ---------------------------------------------------------------- small words


def _text_at(address: Int, length: Int) -> String:
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(one argument's bytes, once per call)
        bytes[i] = src[i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _refused(text: String) -> Error:
    return Error(String(_REFUSED) + text)


def _cannot(text: String) -> Error:
    return Error(String(_CANNOT) + text)


def _clip(text: String, n: Int) -> String:
    """Python's text[:n] (by bytes here; the words are ASCII)."""
    if text.byte_length() <= n:
        return text
    return String(text[byte=:n])


def _repr(text: String) -> String:
    """Python's repr of a str of plain words: '...'."""
    return "'" + text + "'"


def _strip_class(text: String) -> String:
    """An error's words without a leading "Refused: " / "CannotRun: " mark."""
    if text.startswith(_REFUSED):
        return String(text[byte=String(_REFUSED).byte_length():])
    if text.startswith(_CANNOT):
        return String(text[byte=String(_CANNOT).byte_length():])
    return text


def _pad(text: String, width: Int) -> String:
    """Python's f"{text:<width}"."""
    var out = text
    while out.byte_length() < width:  # small-loop(at most width spaces)
        out += " "
    return out^


def _c_text(text: String) -> List[UInt8]:
    var bytes = List[UInt8](capacity=text.byte_length() + 1)
    var span = text.as_bytes()
    for i in range(len(span)):  # small-loop(one text's bytes)
        bytes.append(span[i])
    bytes.append(UInt8(0))
    return bytes^


def _write_file(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _side() -> String:
    return String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")


# ---------------------------------------------------------------- base64 (the record's values)

comptime _B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def _b64_encode(address: Int, n: Int) -> String:
    """base64.b64encode(bytes).decode('ascii')."""
    var table = String(_B64).as_bytes()
    var src = _U8P(unsafe_from_address=address)
    var out = List[UInt8](capacity=(n + 2) // 3 * 4 + 1)
    var i = 0
    while i + 2 < n:  # one pass over the output's bytes, once per verify
        var w = (Int(src[i]) << 16) | (Int(src[i + 1]) << 8) | Int(src[i + 2])
        out.append(table[(w >> 18) & 63])
        out.append(table[(w >> 12) & 63])
        out.append(table[(w >> 6) & 63])
        out.append(table[w & 63])
        i += 3
    if n - i == 1:
        var w = Int(src[i]) << 16
        out.append(table[(w >> 18) & 63])
        out.append(table[(w >> 12) & 63])
        out.append(UInt8(61))
        out.append(UInt8(61))
    elif n - i == 2:
        var w = (Int(src[i]) << 16) | (Int(src[i + 1]) << 8)
        out.append(table[(w >> 18) & 63])
        out.append(table[(w >> 12) & 63])
        out.append(table[(w >> 6) & 63])
        out.append(UInt8(61))
    out.append(UInt8(0))
    var text = unsafe_string_from_utf8_cstr(out.unsafe_ptr())
    _ = out
    return text^


def _b64_value(c: Int) -> Int:
    if c >= 65 and c <= 90:
        return c - 65
    if c >= 97 and c <= 122:
        return c - 71
    if c >= 48 and c <= 57:
        return c + 4
    if c == 43:
        return 62
    if c == 47:
        return 63
    return -1


def _b64_decode(text: String) raises -> List[UInt8]:
    var src = text.as_bytes()
    var out = List[UInt8](capacity=len(src) // 4 * 3)
    var acc = 0
    var bits = 0
    for i in range(len(src)):  # one pass over a record's values, once per compare
        var v = _b64_value(Int(src[i]))
        if v < 0:
            if Int(src[i]) == 61:
                break
            raise Error("ValueError: a record's values are not base64")
        acc = (acc << 6) | v
        bits += 6
        if bits >= 8:
            bits -= 8
            out.append(UInt8((acc >> bits) & 255))
    return out^


# ---------------------------------------------------------------- one output, one result


struct RecipeOutput(Copyable, Movable):
    """One answer of a result: a digest (kind 0: `value`) or an array (kind 1: Python's describe_output, its NaN /
    infinity count, its bytes when they are known: this run's, or decoded from a record's values)."""
    var name: String
    var kind: Int
    var value: String
    var dtype_name: String
    var dtype: Int
    var shape: List[Int]
    var sha256: String
    var head: List[String]
    var nonfinite: Int
    var values: String
    var has_values: Bool
    var bytes: List[UInt8]
    var has_bytes: Bool

    def __init__(out self, var name: String, var digest: String):
        self.name = name^
        self.kind = 0
        self.value = digest^
        self.dtype_name = String("")
        self.dtype = -1
        self.shape = List[Int]()
        self.sha256 = String("")
        self.head = List[String]()
        self.nonfinite = 0
        self.values = String("")
        self.has_values = False
        self.bytes = List[UInt8]()
        self.has_bytes = False

    def __init__(out self, var name: String, dtype: Int, var shape: List[Int], var bytes: List[UInt8]):
        """An array answer of this run: described once here."""
        self.name = name^
        self.kind = 1
        self.value = String("")
        self.dtype_name = recipe_dtype_name(dtype)
        self.dtype = dtype
        self.shape = shape^
        self.sha256 = sha256_hex_addr(Int(bytes.unsafe_ptr()), len(bytes))
        self.head = List[String]()
        var n = _count(self.shape)
        for i in range(min(n, _HEAD_VALUES)):  # small-loop(the first values)
            self.head.append(_item_repr(bytes, dtype, i))
        self.nonfinite = _nonfinite(bytes, dtype, n)
        self.has_values = len(bytes) <= RECORD_VALUES_MAX
        self.values = _b64_encode(Int(bytes.unsafe_ptr()), len(bytes)) if self.has_values else String("")
        self.bytes = bytes^
        self.has_bytes = True


struct RecipeResult(Copyable, Movable):
    """One column's run (Python's run_device result): ran, refused and the reason, or the device, the data's hash, the
    environment, the outputs, the version and the vendor."""
    var ran: Bool
    var refused: Bool
    var reason: String
    var device: String
    var data_sha256: String
    var env_keys: List[String]
    var env_values: List[String]
    var version: String
    var vendor: String
    var outputs: List[RecipeOutput]
    var saved: String

    def __init__(out self):
        self.ran = False
        self.refused = False
        self.reason = String("")
        self.device = String("")
        self.data_sha256 = String("")
        self.env_keys = List[String]()
        self.env_values = List[String]()
        self.version = String("")
        self.vendor = String("")
        self.outputs = List[RecipeOutput]()
        self.saved = String("")

    def env(self, key: String) -> String:
        for i in range(len(self.env_keys)):  # small-loop(a handful of words)
            if self.env_keys[i] == key:
                return self.env_values[i].copy()
        return String("None")


def _not_run(why: Error) -> RecipeResult:
    """A side that did not run: refused (the recipe is refused) or not run, in its words."""
    var r = RecipeResult()
    var text = String(why)
    r.refused = text.startswith(_REFUSED)
    r.reason = _strip_class(text)
    return r^


def _count(shape: List[Int]) -> Int:
    var n = 1
    for k in range(len(shape)):  # small-loop(the axes)
        n *= shape[k]
    return n


def _width(dtype: Int) -> Int:
    return 1 if dtype == RECIPE_DTYPE_BOOL else member_dtype_bytes(dtype)


def _item_repr(bytes: List[UInt8], dtype: Int, i: Int) -> String:
    """Python's repr of element i (`.tolist()`: a float of a float32, an int, a bool)."""
    var at = Int(bytes.unsafe_ptr())
    if dtype == MEMBER_F32:
        return schema_float_repr(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[i]))
    if dtype == MEMBER_F64:
        return schema_float_repr(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[i])
    if dtype == MEMBER_I32:
        return String(Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[i]))
    if dtype == MEMBER_I64:
        return String(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[i]))
    if dtype == RECIPE_DTYPE_BOOL:
        return String("True") if Int(bytes[i]) != 0 else String("False")
    return String(Int(bytes[i]))


def _nonfinite(bytes: List[UInt8], dtype: Int, n: Int) -> Int:
    """How many values of a float array are NaN or infinite (0 for any other dtype)."""
    var count = 0
    var at = Int(bytes.unsafe_ptr())
    if dtype == MEMBER_F32:
        var p = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(n):  # one pass over the output, once per verify
            if (p[i] & 0x7F800000) == 0x7F800000:
                count += 1
    elif dtype == MEMBER_F64:
        var p = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(n):  # one pass over the output, once per verify
            if (p[i] & 0x7FF0000000000000) == 0x7FF0000000000000:
                count += 1
    return count


def _dtype_of(name: String) -> Int:
    if name == "float32":
        return MEMBER_F32
    if name == "float64":
        return MEMBER_F64
    if name == "int32":
        return MEMBER_I32
    if name == "int64":
        return MEMBER_I64
    if name == "uint8":
        return MEMBER_U8
    if name == "bool":
        return RECIPE_DTYPE_BOOL
    return -1


# ---------------------------------------------------------------- results to and from JSON


def _strings_node(mut doc: JsonDoc, items: List[String]) -> Int:
    var node = json_add_array(doc)
    for i in range(len(items)):  # small-loop(a few texts)
        json_push(doc, node, json_add_string(doc, items[i]))
    return node


def _ints_node(mut doc: JsonDoc, items: List[Int]) -> Int:
    var node = json_add_array(doc)
    for i in range(len(items)):  # small-loop(the axes)
        json_push(doc, node, json_add_int(doc, items[i]))
    return node


def _result_node(mut doc: JsonDoc, r: RecipeResult) -> Int:
    """Python's result dict (json.dump sorts its keys)."""
    var node = json_add_object(doc)
    json_put(doc, node, "ran", json_add_bool(doc, r.ran))
    if not r.ran:
        if r.refused:
            json_put(doc, node, "refused", json_add_bool(doc, True))
        json_put(doc, node, "reason", json_add_string(doc, r.reason))
        return node
    json_put(doc, node, "device", json_add_string(doc, r.device))
    json_put(doc, node, "data_sha256", json_add_string(doc, r.data_sha256))
    var env = json_add_object(doc)
    for i in range(len(r.env_keys)):  # small-loop(a handful of words)
        json_put(doc, env, r.env_keys[i], json_add_string(doc, r.env_values[i]))
    json_put(doc, node, "env", env)
    var outs = json_add_array(doc)
    for k in range(len(r.outputs)):  # small-loop(the recipe's outputs)
        ref o = r.outputs[k]
        var item = json_add_object(doc)
        json_put(doc, item, "name", json_add_string(doc, o.name))
        if o.kind == 0:
            json_put(doc, item, "kind", json_add_string(doc, String("digest")))
            json_put(doc, item, "value", json_add_string(doc, o.value))
        else:
            json_put(doc, item, "kind", json_add_string(doc, String("array")))
            json_put(doc, item, "shape", _ints_node(doc, o.shape))
            json_put(doc, item, "dtype", json_add_string(doc, o.dtype_name))
            json_put(doc, item, "sha256", json_add_string(doc, o.sha256))
            json_put(doc, item, "head", _strings_node(doc, o.head))
            json_put(doc, item, "nonfinite", json_add_int(doc, o.nonfinite))
            json_put(doc, item, "values", json_add_string(doc, o.values) if o.has_values else json_add_null(doc))
        json_push(doc, outs, item)
    json_put(doc, node, "outputs", outs)
    json_put(doc, node, "version", json_add_string(doc, r.version))
    json_put(doc, node, "vendor", json_add_string(doc, r.vendor))
    if r.saved.byte_length() > 0:
        json_put(doc, node, "saved", json_add_string(doc, r.saved))
    return node


def _scalar_text(doc: JsonDoc, node: Int) -> String:
    """A JSON value as the text Python's f-string prints (a str as is, a number its token, None)."""
    var kind = json_kind(doc, node)
    if kind == JSON_STRING:
        return doc.text[node].copy()
    if kind == JSON_NUMBER:
        return doc.text[node].copy()
    if kind == JSON_TRUE:
        return String("True")
    if kind == JSON_FALSE:
        return String("False")
    return String("None")


def _result_of(doc: JsonDoc, node: Int) raises -> RecipeResult:
    """A result dict read back (another library's answer, another machine's record): its bytes decoded from values."""
    var r = RecipeResult()
    r.ran = json_kind(doc, json_member(doc, node, "ran")) == JSON_TRUE
    r.refused = json_kind(doc, json_member(doc, node, "refused")) == JSON_TRUE
    r.reason = _scalar_text(doc, json_member(doc, node, "reason"))
    if not r.ran:
        return r^
    r.device = json_string(doc, json_member(doc, node, "device"))
    r.data_sha256 = json_string(doc, json_member(doc, node, "data_sha256"))
    var env = json_member(doc, node, "env")
    if json_kind(doc, env) == JSON_OBJECT:
        for i in range(len(doc.names[env])):  # small-loop(a handful of words)
            r.env_keys.append(doc.names[env][i].copy())
            r.env_values.append(_scalar_text(doc, doc.kids[env][i]))
    r.version = _scalar_text(doc, json_member(doc, node, "version"))
    r.vendor = _scalar_text(doc, json_member(doc, node, "vendor"))
    var outs = json_member(doc, node, "outputs")
    for k in range(json_count(doc, outs)):  # small-loop(the recipe's outputs)
        var item = json_item(doc, outs, k)
        var name = json_string(doc, json_member(doc, item, "name"))
        if json_string(doc, json_member(doc, item, "kind")) == "digest":
            r.outputs.append(RecipeOutput(name^, json_string(doc, json_member(doc, item, "value"))))
            continue
        var o = RecipeOutput(name^, String(""))
        o.kind = 1
        o.dtype_name = json_string(doc, json_member(doc, item, "dtype"))
        o.dtype = _dtype_of(o.dtype_name)
        var shape = json_member(doc, item, "shape")
        for a in range(json_count(doc, shape)):  # small-loop(the axes)
            o.shape.append(json_number_int(doc, json_item(doc, shape, a)))
        o.sha256 = json_string(doc, json_member(doc, item, "sha256"))
        var head = json_member(doc, item, "head")
        for h in range(json_count(doc, head)):  # small-loop(the first values)
            o.head.append(json_string(doc, json_item(doc, head, h)))
        var nf = json_member(doc, item, "nonfinite")
        o.nonfinite = json_number_int(doc, nf) if json_kind(doc, nf) == JSON_NUMBER else -1
        var values = json_member(doc, item, "values")
        if json_kind(doc, values) == JSON_STRING:
            o.values = doc.text[values].copy()
            o.has_values = True
            o.bytes = _b64_decode(o.values)
            o.has_bytes = o.dtype >= 0
        if o.nonfinite < 0:
            # a record made before the count existed: counted from its values (Python's `_nonfinite_of`)
            o.nonfinite = _nonfinite(o.bytes, o.dtype, _count(o.shape)) if o.has_bytes else 0
        r.outputs.append(o^)
    var saved = json_member(doc, node, "saved")
    if json_kind(doc, saved) == JSON_STRING:
        r.saved = doc.text[saved].copy()
    return r^


# ---------------------------------------------------------------- the recipe: read, check, canonical hash


def _sorted_members(doc: JsonDoc, node: Int) -> List[Int]:
    """An object's member indices in Python's sorted(key) order (code points = UTF-8 bytes)."""
    var order = List[Int]()
    for i in range(len(doc.names[node])):  # small-loop(one object's members)
        order.append(i)
    for i in range(1, len(order)):  # small-loop(insertion sort of one object's members)
        var k = i
        while k > 0 and _before(doc.names[node][order[k]], doc.names[node][order[k - 1]]):
            var held = order[k]
            order[k] = order[k - 1]
            order[k - 1] = held
            k -= 1
    return order^


def _before(a: String, b: String) -> Bool:
    var x = a.as_bytes()
    var y = b.as_bytes()
    for i in range(min(len(x), len(y))):  # small-loop(two names' bytes)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _number_token(token: String) -> String:
    """A number as Python's json.dumps writes the value json.loads read: an int token as is, a float's repr."""
    var b = token.as_bytes()
    var is_float = False
    for i in range(len(b)):  # small-loop(one token's bytes)
        var c = Int(b[i])
        is_float = is_float or c == 46 or c == 101 or c == 69 or c == 78 or c == 73
    if not is_float:
        return token
    var parsed = schema_parse_float(token)
    return recipe_float_token(parsed.number) if parsed.ok else token


def _compact_into(doc: JsonDoc, node: Int, mut dst: List[UInt8], depth: Int) raises:
    """json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) of `node`."""
    if depth > 128:
        raise _refused("the recipe nests deeper than 128 levels")
    var kind = json_kind(doc, node)
    if kind == JSON_NUMBER:
        var token = _number_token(doc.text[node])
        var bytes = token.as_bytes()
        for i in range(len(bytes)):  # small-loop(one token's bytes)
            dst.append(bytes[i])
        return
    if kind == JSON_OBJECT:
        dst.append(UInt8(123))
        var order = _sorted_members(doc, node)
        for i in range(len(order)):  # small-loop(one object's members)
            if i > 0:
                dst.append(UInt8(44))
            json_escape_into(dst, doc.names[node][order[i]])
            dst.append(UInt8(58))
            _compact_into(doc, doc.kids[node][order[i]], dst, depth + 1)
        dst.append(UInt8(125))
        return
    if kind == JSON_ARRAY:
        dst.append(UInt8(91))
        for i in range(len(doc.kids[node])):  # small-loop(one array's items)
            if i > 0:
                dst.append(UInt8(44))
            _compact_into(doc, doc.kids[node][i], dst, depth + 1)
        dst.append(UInt8(93))
        return
    json_write(doc, node, dst, depth)  # null, true, false, a string: the same text


def recipe_sha256_of(doc: JsonDoc, root: Int) raises -> String:
    """_verify_recipe.py `recipe_sha256`: the SHA-256 of the canonical recipe (a data file named by its SHA-256
    alone), compact, keys sorted, ASCII."""
    var dst = List[UInt8]()
    var data = json_member(doc, root, "data")
    var order = _sorted_members(doc, root)
    dst.append(UInt8(123))
    for i in range(len(order)):  # small-loop(the recipe's members)
        if i > 0:
            dst.append(UInt8(44))
        var name = doc.names[root][order[i]].copy()
        json_escape_into(dst, name)
        dst.append(UInt8(58))
        if name == "data" and json_member(doc, data, "file") >= 0:
            # canonical(): {"sha256": str(data.get("sha256") or "").lower()}
            var sha = json_member(doc, data, "sha256")
            var text = _scalar_text(doc, sha) if json_truthy(doc, sha) else String("")
            dst.append(UInt8(123))
            json_escape_into(dst, String("sha256"))
            dst.append(UInt8(58))
            json_escape_into(dst, text.lower())
            dst.append(UInt8(125))
        else:
            _compact_into(doc, doc.kids[root][order[i]], dst, 1)
    dst.append(UInt8(125))
    var digest = sha256_hex_addr(Int(dst.unsafe_ptr()), len(dst))
    # lane native-fix (2026-12-08): `dst` named after the hash reads it by address; its last named use was the call's
    # `len(dst)`, so the canonical bytes were freed before they were hashed (recipe_data_numpy test_recipe_sha256)
    _ = len(dst)
    return digest


def _modes(doc: JsonDoc, root: Int) -> List[String]:
    """Every numeric_mode the recipe names ("" for None)."""
    var model = json_member(doc, root, "model")
    var found = List[String]()
    if json_member(doc, model, "estimator") >= 0:
        found.append(_mode_text(doc, json_member(doc, json_member(doc, model, "params"), "numeric_mode")))
    var seq = json_member(doc, model, "sequential")
    if json_kind(doc, seq) == JSON_OBJECT:
        found.append(_mode_text(doc, json_member(doc, seq, "numeric_mode")))
    return found^


def _mode_text(doc: JsonDoc, node: Int) -> String:
    if node < 0 or json_kind(doc, node) == JSON_NULL:
        return String("")
    if json_kind(doc, node) == JSON_STRING:
        return doc.text[node].copy()
    return String("<") + _scalar_text(doc, node) + ">"


def recipe_check(doc: JsonDoc, root: Int, fast_mode: Bool) raises:
    """_verify_recipe.py `check_recipe`, in its words; `fast_mode` the tamper test's fast copy (its mode 'fast')."""
    if json_kind(doc, root) != JSON_OBJECT or not (json_string(doc, json_member(doc, root, "format")) == RECIPE_FORMAT):
        raise _refused("not a recipe: the format must be '" + String(RECIPE_FORMAT) + "'")
    var model = json_member(doc, root, "model")
    var has_est = json_member(doc, model, "estimator") >= 0
    var has_seq = json_member(doc, model, "sequential") >= 0
    if json_kind(doc, model) != JSON_OBJECT or has_est == has_seq:
        raise _refused("the recipe's model names exactly one of 'estimator' (a class and its params) or 'sequential' "
            + "(a model of the public layers)")
    if has_est:
        var params = json_member(doc, model, "params")
        if json_member(doc, params, "device") >= 0:
            raise _refused("the recipe sets device=; a recipe runs on every device this installation has, so it "
                + "leaves device out")
        if json_member(doc, params, "random_state") >= 0:
            raise _refused("the recipe sets random_state in params; the seed is the recipe's own 'seed' field")
    else:
        var seq = json_member(doc, model, "sequential")
        if json_kind(doc, seq) != JSON_OBJECT or (json_member(doc, seq, "layers") >= 0) == (
                json_member(doc, seq, "description") >= 0):
            raise _refused("a sequential model gives exactly one of 'layers' (the method calls) or 'description' "
                + "(the model's layer table)")
    var modes = _modes(doc, root)
    if fast_mode:
        modes = [String("fast")]
    for k in range(len(modes)):  # small-loop(one or two modes)
        if modes[k].byte_length() > 0 and modes[k] != "identical":
            raise _refused("the recipe is set to numeric_mode=" + _repr(modes[k]) + ", which makes no promise about "
                + "bits; a recipe is verified in identical mode only")
    var data = json_member(doc, root, "data")
    if json_kind(doc, data) != JSON_OBJECT or not (json_member(doc, data, "generator") >= 0 or json_member(
            doc, data, "file") >= 0):
        raise _refused("the recipe's data names a built-in generator or a file with its sha256")
    var outputs = json_member(doc, root, "outputs")
    var params = json_member(doc, outputs, "parameters")
    var pk = json_kind(doc, params)
    if params >= 0 and pk != JSON_NULL and pk != JSON_TRUE and pk != JSON_FALSE:
        var good = pk == JSON_ARRAY and json_count(doc, params) > 0
        for i in range(json_count(doc, params) if good else 0):  # small-loop(the parameter names)
            var item = json_item(doc, params, i)
            good = good and json_kind(doc, item) == JSON_STRING and doc.text[item].byte_length() > 0
        if not good:
            raise _refused("outputs.parameters is true (every fitted parameter) or a list of parameter names")
    var kinds: List[String] = [String("digest"), String("parameters"), String("predict"), String("score")]
    var any = False
    for k in range(len(kinds)):  # small-loop(four kinds)
        any = any or json_truthy(doc, json_member(doc, outputs, kinds[k]))
    if not any:
        raise _refused("the recipe hashes nothing: outputs names digest, parameters, predict or score")
    if json_kind(doc, outputs) == JSON_OBJECT:
        var unknown = List[String]()
        var order = _sorted_members(doc, outputs)
        for i in range(len(order)):  # small-loop(the outputs' names)
            var name = doc.names[outputs][order[i]].copy()
            if not (name == "digest" or name == "parameters" or name == "predict" or name == "score"):
                unknown.append(name^)
        if len(unknown) > 0:
            var listed = String("[")
            for i in range(len(unknown)):  # small-loop(the unknown names)
                listed += (", " if i > 0 else "") + _repr(unknown[i])
            raise _refused("outputs names " + listed + "]; a recipe compares digest, parameters, predict, score")
    var predict = json_member(doc, outputs, "predict")
    if json_truthy(doc, predict) and json_kind(doc, predict) == JSON_OBJECT:
        var on = json_member(doc, predict, "on")
        if on >= 0 and not (json_string(doc, on) == "train" or json_string(doc, on) == "test"):
            raise _refused("outputs.predict.on is 'train' or 'test', not " + _repr(_scalar_text(doc, on)))
    var fit = json_member(doc, root, "fit")
    if fit >= 0 and json_kind(doc, fit) != JSON_NULL and json_kind(doc, fit) != JSON_OBJECT:
        raise _refused("the recipe's fit is an object of keyword arguments")
    var seed = json_member(doc, root, "seed")
    if json_member(doc, fit, "seed") >= 0 and seed >= 0 and json_kind(doc, seed) != JSON_NULL:
        raise _refused("the recipe gives the seed twice (seed and fit.seed); give it once, as seed")


# ---------------------------------------------------------------- recipe values as the C library's values


def _value_of(doc: JsonDoc, node: Int, what: String) raises -> SchemaValue:
    """A recipe's plain value as the SchemaValue the C library decodes from the same value (`_c_named`'s kinds): None,
    a bool, an int (exact), a float, a str, a list of numbers (INTEGERS when every item is an int), a list of str
    (TEXTS), a list of equal-length lists of numbers (an ARRAY), a dict of str keys and numbers (a DICT)."""
    var kind = json_kind(doc, node)
    if kind == JSON_NULL:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if kind == JSON_TRUE:
        return SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
    if kind == JSON_FALSE:
        return SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String(""))
    if kind == JSON_STRING:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, doc.text[node].copy())
    if kind == JSON_NUMBER:
        var token = doc.text[node].copy()
        if not _is_float_token(token):
            var whole = json_number_int(doc, node)
            return SchemaValue(SCHEMA_VALUE_INT, Float64(whole), Int64(whole), String(""))
        var parsed = schema_parse_float(token)
        return SchemaValue(SCHEMA_VALUE_FLOAT, parsed.number, String(""))
    if kind == JSON_ARRAY:
        var n = json_count(doc, node)
        var texts = n > 0
        var numbers = True
        var rows = n > 0
        var cols = -1
        for i in range(n):  # small-loop(one value's items)
            var k = json_kind(doc, json_item(doc, node, i))
            texts = texts and k == JSON_STRING
            numbers = numbers and (k == JSON_NUMBER or k == JSON_TRUE or k == JSON_FALSE)
            if k == JSON_ARRAY:
                var c = json_count(doc, json_item(doc, node, i))
                rows = rows and (cols < 0 or cols == c)
                cols = c
            else:
                rows = False
        if texts:
            var items = List[String]()
            var joined = String("")
            for i in range(n):  # small-loop(one value's texts)
                items.append(json_string(doc, json_item(doc, node, i)))
                joined += ("\x1f" if i > 0 else "") + items[i]
            var v = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
            v.texts = items^
            return v^
        if numbers:
            return _numbers_value(doc, node, n, 0)
        if rows and cols >= 0:
            var flat = List[Int]()
            for i in range(n):  # small-loop(one value's rows)
                var row = json_item(doc, node, i)
                for j in range(cols):  # small-loop(one row's items)
                    flat.append(json_item(doc, row, j))
            return _numbers_list(doc, flat, cols)
        raise _refused(what + " holds a list the C library cannot carry (numbers, texts or rows of numbers)")
    if kind == JSON_OBJECT:
        var keys = List[String]()
        var nodes = List[Int]()
        for i in range(len(doc.names[node])):  # small-loop(one dict's entries)
            keys.append(doc.names[node][i].copy())
            nodes.append(doc.kids[node][i])
        var v = _numbers_list(doc, nodes, 0)
        v.kind = SCHEMA_VALUE_DICT
        v.keys = keys^
        return v^
    raise _refused(what + " holds a value the C library cannot carry")


def _is_float_token(token: String) -> Bool:
    var b = token.as_bytes()
    for i in range(len(b)):  # small-loop(one token's bytes)
        var c = Int(b[i])
        if c == 46 or c == 101 or c == 69 or c == 78 or c == 73:
            return True
    return False


def _numbers_value(doc: JsonDoc, node: Int, n: Int, cols: Int) raises -> SchemaValue:
    var items = List[Int]()
    for i in range(n):  # small-loop(one value's items)
        items.append(json_item(doc, node, i))
    return _numbers_list(doc, items, cols)


def _numbers_list(doc: JsonDoc, items: List[Int], cols: Int) raises -> SchemaValue:
    """NUMBERS (cols 0) or ARRAY (cols > 0) of these number nodes; their exact ints too when every one is an int."""
    var views = List[Float64](capacity=len(items))
    var exact = List[Int64](capacity=len(items))
    var all_ints = True
    for i in range(len(items)):  # small-loop(one value's numbers)
        var k = json_kind(doc, items[i])
        if k == JSON_TRUE or k == JSON_FALSE:
            views.append(1.0 if k == JSON_TRUE else 0.0)
            exact.append(Int64(1 if k == JSON_TRUE else 0))
            continue
        if k != JSON_NUMBER:
            raise _refused("a recipe value holds a " + _scalar_text(doc, items[i]) + " where a number belongs")
        var token = doc.text[items[i]].copy()
        if _is_float_token(token):
            all_ints = False
            var parsed = schema_parse_float(token)
            views.append(parsed.number)
            exact.append(Int64(0))
        else:
            var whole = json_number_int(doc, items[i])
            views.append(Float64(whole))
            exact.append(Int64(whole))
    var v = SchemaValue(SCHEMA_VALUE_ARRAY if cols > 0 else SCHEMA_VALUE_NUMBERS, views^, cols, List[String]())
    if all_ints:
        v.exact = exact^
    return v^


# ---------------------------------------------------------------- one column: build, fit, answer


struct _Made(Movable):
    """The states this run made (the model and its nested Sequentials), freed at the end."""
    var handles: List[Int]

    def __init__(out self):
        self.handles = List[Int]()

    def free(mut self):
        for i in range(len(self.handles) - 1, -1, -1):  # small-loop(the states this run made)
            try:
                member_state_free(member_state_find(self.handles[i])[].family, self.handles[i])
            except:
                pass
        self.handles = List[Int]()


def _make(name: String, keys: List[String], values: List[SchemaValue], mut made: _Made) raises -> Int:
    """Schema estimator `name` made by name (mojolearn_estimator_new_named's steps: its first refusal, then
    `member_state_new_named`); its handle, kept to be freed."""
    var index = schema_find(name)
    if index < 0:
        raise _refused("mojolearn has no estimator class " + _repr(name))
    ref e = schema_estimator_ref(index)[]
    var first = member_host_named_refusal(e)
    if first.byte_length() > 0:
        raise Error(first)
    var handle = member_state_new_named(index, keys, values)
    made.handles.append(handle)
    return handle


def _configure_object(doc: JsonDoc, node: Int, what: String, optimizer: SchemaValue,
                      mut made: _Made) raises -> SchemaValue:
    """A recipe's configure object [class, {arguments}] (lane w650: `nn.MSELoss()`, `optim.SGD(lr=0.01)`, a schedule,
    a GradScaler): made by name and handed over by handle as the C library decodes MOJOLEARN_VALUE_ESTIMATOR (the
    handle resolved once by `member_state_nested_of`, as a nested Sequential of the layer calls). Once per recipe.
    Audit w673: a schedule takes its optimizer first, as torch's (lane w662; Sequential.configure refuses a schedule
    made over another optimizer), so the scheduler is made over the recipe's own optimizer object (`optimizer`, an
    ESTIMATOR value; NONE for every other object), never one named in its arguments."""
    if (json_kind(doc, node) != JSON_ARRAY or json_count(doc, node) < 1 or json_count(doc, node) > 2
            or json_kind(doc, json_item(doc, node, 0)) != JSON_STRING):
        raise _refused("a recipe's configure " + what + " is [class, {arguments}], such as [\"MSELoss\"] or "
            + "[\"SGD\", {\"lr\": 0.01}]")
    var cls = doc.text[json_item(doc, node, 0)].copy()
    var keys = List[String]()
    var values = List[SchemaValue]()
    if optimizer.kind != SCHEMA_VALUE_NONE:
        keys.append(String("optimizer"))
        values.append(optimizer.copy())
    if json_count(doc, node) == 2:
        var kwargs = json_item(doc, node, 1)
        if json_kind(doc, kwargs) != JSON_OBJECT:
            raise _refused("a recipe's configure " + what + "'s arguments are an object of keywords")
        for k in range(len(doc.names[kwargs])):  # small-loop(the object's keywords)
            if optimizer.kind != SCHEMA_VALUE_NONE and doc.names[kwargs][k] == "optimizer":
                raise _refused("a recipe's configure scheduler is made over the recipe's configure optimizer; give "
                    + "it no \"optimizer\" argument")
            keys.append(doc.names[kwargs][k].copy())
            values.append(_value_of(doc, doc.kids[kwargs][k], cls + "'s argument"))
    var made_handle = 0
    try:
        made_handle = _make(cls, keys, values, made)
    except problem:
        raise _refused(_clip(cls + "(**arguments) refused: " + _strip_class(String(problem)), 400))
    var handles: List[Int64] = [Int64(made_handle)]
    var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    var resolved = List[SchemaNested]()
    resolved.append(member_state_nested_of(Int64(made_handle)))
    value.nested = resolved^
    return value^


def _call_method(handle: Int, method: String, keys: List[String], values: List[SchemaValue]) raises:
    """One method call of a state by name with its keywords, as mojolearn_member_call_named runs a call with no dsts
    and no arrays (`member_host_call`); its outputs (the state itself, for a layer method) dropped."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var m = schema_method_find(e, method)
    if m < 0:
        raise _refused(e.name + " has no layer method " + _repr(method))
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.flags = 0
    if e.methods[m].query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = e.methods[m].query
    var kept = List[ResultArray]()
    member_host_call(entry[].plan, entry[].record, e.methods[m].op, call, keys, values, MemberMatrix(), kept)


def _layer_calls(doc: JsonDoc, calls: Int, handle: Int, mut made: _Made) raises:
    """_verify_recipe.py `_apply_calls`: each [name, *args, {kwargs}] a layer method of the Sequential `handle`, its
    positional arguments given to the method's parameters in their declared order; an argument {"sequential": [...]}
    a nested Sequential of the same calls, handed over by handle."""
    if json_kind(doc, calls) != JSON_ARRAY:
        raise _refused("a sequential model's layers is a list of layer calls")
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var refused_names: List[String] = [String("fit"), String("configure"), String("predict"), String("predict_proba"),
                                       String("save"), String("load_state_dict")]  # (lane w685: save_checkpoint
    # and export are one save, a removed name is no method of the schema and is refused below as any unknown name)
    for c in range(json_count(doc, calls)):  # driver-loop: over the recipe's layer calls (model structure)
        var call = json_item(doc, calls, c)
        var parts = List[Int]()
        if json_kind(doc, call) == JSON_STRING:
            parts.append(call)
        elif json_kind(doc, call) == JSON_ARRAY and json_count(doc, call) > 0 and json_kind(
                doc, json_item(doc, call, 0)) == JSON_STRING:
            for k in range(json_count(doc, call)):  # small-loop(one call's parts)
                parts.append(json_item(doc, call, k))
        else:
            var shown = List[UInt8]()
            _compact_into(doc, call, shown, 0)
            shown.append(0)
            var text = unsafe_string_from_utf8_cstr(shown.unsafe_ptr())
            _ = shown
            raise _refused("a layer call is [name, args..., {kwargs}], not " + text)
        var name = doc.text[parts[0]].copy()
        var bad = name.startswith("_")
        for k in range(len(refused_names)):  # small-loop(six names)
            bad = bad or name == refused_names[k]
        var m = schema_method_find(e, name)
        if bad or m < 0:
            raise _refused("Sequential has no layer method " + _repr(name))
        var keys = List[String]()
        var values = List[SchemaValue]()
        var last = len(parts) - 1
        var kwargs = -1
        if last >= 1 and json_kind(doc, parts[last]) == JSON_OBJECT and json_member(doc, parts[last], "sequential") < 0:
            kwargs = parts[last]
            last -= 1
        ref params = e.methods[m].params
        if last > len(params):
            raise Error("TypeError: Sequential." + name + "() takes " + String(len(params) + 1)
                + " positional arguments but " + String(last + 1) + " were given")
        var nodes = List[Int]()
        for k in range(1, last + 1):  # small-loop(the call's positional arguments)
            keys.append(params[k - 1].name.copy())
            nodes.append(parts[k])
        if kwargs >= 0:
            for k in range(len(doc.names[kwargs])):  # small-loop(the call's keywords)
                keys.append(doc.names[kwargs][k].copy())
                nodes.append(doc.kids[kwargs][k])
        for k in range(len(nodes)):  # small-loop(the call's arguments)
            var node = nodes[k]
            if json_kind(doc, node) == JSON_OBJECT and json_member(doc, node, "sequential") >= 0:
                # a nested Sequential of the same calls (residual_block, gated, parallel), made and handed over by
                # handle as the C library decodes MOJOLEARN_VALUE_ESTIMATOR (the handle resolved once by
                # `member_state_nested_of`); this function's own recursion (no helper between: AGENTS.md part 6)
                var nested = _make(String("Sequential"), List[String](), List[SchemaValue](), made)
                _layer_calls(doc, json_member(doc, node, "sequential"), nested, made)
                var handles: List[Int64] = [Int64(nested)]
                var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
                var resolved = List[SchemaNested]()
                resolved.append(member_state_nested_of(Int64(nested)))
                value.nested = resolved^
                values.append(value^)
            else:
                values.append(_value_of(doc, node, "Sequential." + name + "'s argument"))
        _call_method(handle, name, keys, values)


def _takes(e_index: Int, name: String) -> Bool:
    try:
        ref e = schema_estimator_ref(e_index)[]
        for j in range(len(e.params)):  # small-loop(the estimator's parameters)
            if e.params[j].name == name:
                return True
    except:
        pass  # an index outside the table takes nothing; the build that follows refuses it in the table's words
    return False


def _build(doc: JsonDoc, root: Int, mut made: _Made, mut fit_keys: List[String], mut fit_values: List[SchemaValue],
           mut fit_arrays: List[String], mut fit_array_nodes: List[Int]) raises -> Int:
    """_verify_recipe.py `build_model` on this library's column: the model's handle and the fit's keywords (the
    keywords naming one of the fit method's arrays apart)."""
    var spec = json_member(doc, root, "model")
    var fit = json_member(doc, root, "fit")
    var seed = json_member(doc, root, "seed")
    var has_seed = seed >= 0 and json_kind(doc, seed) != JSON_NULL
    var handle = 0
    if json_member(doc, spec, "estimator") >= 0:
        var name = json_string(doc, json_member(doc, spec, "estimator"))
        var index = schema_find(name) if not name.startswith("_") else -1
        if index < 0:
            raise _refused("mojolearn has no estimator class " + _repr(name))
        var keys = List[String]()
        var values = List[SchemaValue]()
        var params = json_member(doc, spec, "params")
        if json_kind(doc, params) == JSON_OBJECT:
            for i in range(len(doc.names[params])):  # small-loop(the estimator's parameters)
                keys.append(doc.names[params][i].copy())
                values.append(_value_of(doc, doc.kids[params][i], "the parameters of " + name))
        if has_seed:
            if not _takes(index, String("random_state")):
                raise _refused(name + " takes no random_state, so the recipe's seed has nowhere to go; set seed null")
            keys.append(String("random_state"))
            values.append(_value_of(doc, seed, "the seed"))
        try:
            handle = _make(name, keys, values, made)
        except problem:
            raise _refused(_clip(name + "(**params) refused: " + _strip_class(String(problem)), 400))
    else:
        var seq = json_member(doc, spec, "sequential")
        var keys = List[String]()
        var values = List[SchemaValue]()
        keys.append(String("numeric_mode"))
        values.append(_value_of(doc, json_member(doc, seq, "numeric_mode"), "numeric_mode"))
        var shape = json_member(doc, seq, "input_shape")
        if shape >= 0:
            keys.append(String("input_shape"))
            values.append(_value_of(doc, shape, "input_shape"))
        try:
            handle = _make(String("Sequential"), keys, values, made)
        except problem:
            raise _cannot(_clip("Sequential(device=" + _repr(_side()) + ") refused: " + _strip_class(String(problem)),
                                400))
        if json_member(doc, seq, "layers") >= 0:
            _layer_calls(doc, json_member(doc, seq, "layers"), handle, made)
            var ck = List[String]()
            var cv = List[SchemaValue]()
            # lane w650 (S6): the recipe's "configure" object holds Sequential.configure's arguments: its loss,
            # optimizer, scheduler and grad_scaler as [class, {arguments}] (the layer calls' form), made here by name
            # and handed over by handle (`_configure_object`); its other keywords as values. The old "compile"
            # options (loss names, flattened settings) were removed with configure's string form: refused in words
            if json_member(doc, seq, "compile") >= 0:
                raise _refused("a recipe's \"compile\" options were removed: give \"configure\": {\"loss\": "
                    + "[\"MSELoss\"], \"optimizer\": [\"SGD\", {\"lr\": 0.01}]}, the objects Sequential.configure "
                    + "takes")
            var cfg = json_member(doc, seq, "configure")
            if json_kind(doc, cfg) == JSON_OBJECT:
                # audit w673: the scheduler is made after the loop, over the optimizer object made in it
                var no_object = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
                var scheduler_node = -1
                var optimizer_at = -1
                for i in range(len(doc.names[cfg])):  # small-loop(configure's arguments)
                    var key = doc.names[cfg][i].copy()
                    var node = doc.kids[cfg][i]
                    if key == "scheduler":
                        scheduler_node = node
                        continue
                    if key == "loss" or key == "optimizer" or key == "grad_scaler":
                        if key == "optimizer":
                            optimizer_at = len(cv)
                        cv.append(_configure_object(doc, node, key, no_object, made))
                    else:
                        cv.append(_value_of(doc, node, "Sequential.configure's " + key))
                    ck.append(key^)
                if scheduler_node >= 0 and json_kind(doc, scheduler_node) != JSON_NULL:
                    if optimizer_at < 0:
                        raise _refused("a recipe's configure scheduler needs the recipe's configure optimizer")
                    var held = cv[optimizer_at].copy()
                    cv.append(_configure_object(doc, scheduler_node, String("scheduler"), held, made))
                    ck.append(String("scheduler"))
            _call_method(handle, String("configure"), ck, cv)
        else:
            # the model's own layer table and compile options (Sequential._mojolearn_device_twin's form)
            sequential_recipe_load(member_state_find(handle)[].state, doc, seq)
    # the fit keywords (plain values), the seed as a Sequential's fit seed; a keyword naming a fit array apart
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var fm = schema_method_find(e, String("fit"))
    if json_kind(doc, fit) == JSON_OBJECT:
        for i in range(len(doc.names[fit])):  # small-loop(the fit's keywords)
            var key = doc.names[fit][i].copy()
            var is_array = False
            if fm >= 0:
                for j in range(len(e.methods[fm].arrays)):  # small-loop(the fit method's arrays)
                    is_array = is_array or e.methods[fm].arrays[j].name == key
            if is_array:
                fit_arrays.append(key^)
                fit_array_nodes.append(doc.kids[fit][i])
            else:
                fit_keys.append(key^)
                fit_values.append(_value_of(doc, doc.kids[fit][i], "the fit's " + doc.names[fit][i]))
    if has_seed and entry[].family == _FAMILY_NN_SEQUENTIAL:
        fit_keys.append(String("seed"))
        fit_values.append(_value_of(doc, seed, "the seed"))
    return handle


def _array_bytes(doc: JsonDoc, node: Int, what: String) raises -> RecipeArray:
    """A fit keyword's plain list as an int64 vector (every item an int) or a float64 one."""
    var v = _value_of(doc, node, what)
    var n = len(v.numbers)
    if v.kind != SCHEMA_VALUE_NUMBERS:
        raise _refused(what + " is a list of numbers")
    if len(v.exact) == n:
        var bytes = List[UInt8](length=n * 8, fill=0)
        var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
        for i in range(n):  # small-loop(one keyword's values)
            p[i] = v.exact[i]
        var shape: List[Int] = [n]
        return RecipeArray(what, MEMBER_I64, shape^, bytes^)
    var bytes = List[UInt8](length=n * 8, fill=0)
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(n):  # small-loop(one keyword's values)
        p[i] = v.numbers[i]
    var shape: List[Int] = [n]
    return RecipeArray(what, MEMBER_F64, shape^, bytes^)


def _fit(handle: Int, data: RecipeData, fit_keys: List[String], fit_values: List[SchemaValue],
         fit_arrays: List[String], fit_array_nodes: List[Int], doc: JsonDoc) raises:
    """model.fit(X[, y], **fit) through mojolearn_member_fit's core steps (`member_state_fit`); the fit's keyword
    arrays in its array block in the method's declared order (an absent one address 0), as
    mojolearn_member_call_named hands a fit's arrays."""
    var entry = member_state_find(handle)
    ref x = data.arrays[data.find(String("X"))]
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(x.address(), x.rows(), x.cols(), x.dtype)
    var yi = data.find(String("y"))
    if yi >= 0:
        ref y = data.arrays[yi]
        call.y = MemberMatrix(y.address(), y.rows(), y.cols(), y.dtype)
        if entry[].record.y_labels:
            call.classes = MEMBER_CLASSES_LABELS  # a classifier's y: its labels, encoded by the core
    call.flags = 0
    call.fit_output = 0
    var held = List[RecipeArray]()
    var ptrs = List[Int]()
    var ranks = List[Int64]()
    var shapes = List[Int]()
    var dtypes = List[Int64]()
    var extents = List[List[Int64]]()
    if len(fit_arrays) > 0:
        ref e = schema_estimator_ref(entry[].record.index)[]
        var fm = schema_method_find(e, String("fit"))
        for k in range(len(fit_arrays)):  # small-loop(the fit's keyword arrays)
            held.append(_array_bytes(doc, fit_array_nodes[k], fit_arrays[k]))
        for j in range(len(e.methods[fm].arrays)):  # small-loop(the fit method's declared arrays)
            ref sa = e.methods[fm].arrays[j]
            if sa.variadic:
                continue
            var at = -1
            for k in range(len(fit_arrays)):  # small-loop(the fit's keyword arrays)
                if fit_arrays[k] == sa.name:
                    at = k
            if at < 0:
                extents.append(List[Int64]())
                ranks.append(Int64(0))
                dtypes.append(Int64(MEMBER_F32))
            else:
                var ext = List[Int64]()
                ext.append(Int64(held[at].rows()))
                extents.append(ext^)
                ranks.append(Int64(1))
                dtypes.append(Int64(held[at].dtype))
        var slot = 0
        for j in range(len(e.methods[fm].arrays)):  # small-loop(the fit method's declared arrays)
            ref sa = e.methods[fm].arrays[j]
            if sa.variadic:
                continue
            var at = -1
            for k in range(len(fit_arrays)):  # small-loop(the fit's keyword arrays)
                if fit_arrays[k] == sa.name:
                    at = k
            ptrs.append(held[at].address() if at >= 0 else 0)
            shapes.append(Int(extents[slot].unsafe_ptr()) if at >= 0 else 0)
            slot += 1
        call.arrays = Int(ptrs.unsafe_ptr())
        call.array_count = len(ptrs)
        call.array_ranks = Int(ranks.unsafe_ptr())
        call.array_shapes = Int(shapes.unsafe_ptr())
        call.array_dtypes = Int(dtypes.unsafe_ptr())
    member_state_fit(entry, call, 0, x.rows(), x.cols(), fit_keys, fit_values)
    _ = len(held)  # the fit read these through its words: alive past it (AGENTS.md part 6)
    _ = len(extents)
    _ = len(ptrs)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def _parameters(handle: Int, doc: JsonDoc, selected: Int) raises -> List[RecipeOutput]:
    """_verify_recipe.py `fitted_parameters`: a Sequential's named_parameters (state_dict names, layer order), an
    estimator's served fitted numeric attributes ending in "_" (not starting with one), by name; `selected` true for all
    or a list of names (refused when the model has no such parameter)."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var found = List[RecipeOutput]()
    if entry[].family == _FAMILY_NN_SEQUENTIAL:
        var m = schema_method_find(e, String("named_parameters"))
        if m < 0:
            raise _cannot("the fitted " + e.name + " exposes no fitted parameter arrays; compare its digest_ instead")
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.flags = MEMBER_FAMILY_QUERY
        call.block = e.methods[m].query
        var kept = List[ResultArray]()
        member_host_call(entry[].plan, entry[].record, e.methods[m].op, call, List[String](), List[SchemaValue](),
                         MemberMatrix(), kept)
        for k in range(len(kept)):  # small-loop(the model's tensors)
            var shape = kept[k].shape.copy()
            if len(shape) == 0:
                if kept[k].rank == 1:
                    shape = [kept[k].rows]
                elif kept[k].rank >= 2:
                    shape = [kept[k].rows, kept[k].cols]
            found.append(RecipeOutput(kept[k].name.copy(), kept[k].dtype, shape^, kept[k].data.copy()))
    else:
        var names = List[String]()
        for i in range(len(e.attributes)):  # small-loop(the estimator's attributes)
            ref a = e.attributes[i]
            if a.name.endswith("_") and not a.name.startswith("_") and a.source != SCHEMA_ATTR_NONE:
                names.append(a.name.copy())
        for i in range(1, len(names)):  # small-loop(sorted by name, as sorted(fields))
            var k = i
            while k > 0 and _before(names[k], names[k - 1]):
                var held = names[k].copy()
                names[k] = names[k - 1].copy()
                names[k - 1] = held^
                k -= 1
        for i in range(len(names)):  # small-loop(the estimator's fitted attributes)
            var which = -1
            for j in range(len(e.attributes)):  # small-loop(the estimator's attributes)
                if e.attributes[j].name == names[i]:
                    which = j
            try:
                var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
                if attr.none or attr.text or attr.rows * attr.cols == 0:
                    continue
                var dtype = attr.dtype
                if not (dtype == MEMBER_F32 or dtype == MEMBER_F64 or dtype == MEMBER_I32 or dtype == MEMBER_I64
                        or dtype == MEMBER_U8):
                    continue
                var bytes = List[UInt8](length=attr.bytes(), fill=0)
                schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), len(bytes), -1)
                var rank = e.attributes[which].rank
                var shape = List[Int]()
                if rank == 1:
                    shape.append(attr.rows * attr.cols)
                elif rank != 0:
                    shape.append(attr.rows)
                    shape.append(attr.cols)
                found.append(RecipeOutput(names[i].copy(), dtype, shape^, bytes^))
            except:
                continue  # not a fitted array of this state (Python: np.asarray failed, skipped)
    if json_kind(doc, selected) == JSON_ARRAY:
        var missing = List[String]()
        var chosen = List[RecipeOutput]()
        for i in range(json_count(doc, selected)):  # small-loop(the selected names)
            var want = json_string(doc, json_item(doc, selected, i))
            var at = -1
            for k in range(len(found)):  # small-loop(the fitted parameters)
                if found[k].name == want:
                    at = k
            if at < 0:
                missing.append(want^)
            else:
                chosen.append(found[at].copy())
        if len(missing) > 0:
            var listed = String("[")
            for i in range(len(missing)):  # small-loop(the missing names)
                listed += (", " if i > 0 else "") + _repr(missing[i])
            var have = String("")
            for k in range(len(found)):  # small-loop(the fitted parameters)
                have += (", " if k > 0 else "") + found[k].name
            raise _refused("the fitted " + e.name + " has no parameter(s) " + listed + "]; it has "
                + (have if have.byte_length() > 0 else String("none")))
        found = chosen^
    if len(found) == 0:
        raise _cannot("the fitted " + e.name + " exposes no fitted parameter arrays; compare its digest_ instead")
    for k in range(len(found)):  # small-loop(the parameters)
        found[k].name = String(PARAM_PREFIX) + found[k].name
    return found^


def _answers(handle: Int, doc: JsonDoc, root: Int, data: RecipeData) raises -> List[RecipeOutput]:
    """_verify_recipe.py `run_recipe`'s outputs, in its order: parameters, digest, predict, score."""
    var outputs = json_member(doc, root, "outputs")
    var answers = List[RecipeOutput]()
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var params = json_member(doc, outputs, "parameters")
    if json_truthy(doc, params):
        var got = _parameters(handle, doc, params)
        for k in range(len(got)):  # small-loop(the parameters)
            answers.append(got[k].copy())
    if json_truthy(doc, json_member(doc, outputs, "digest")):
        try:
            entry = member_state_find(handle)
            answers.append(RecipeOutput(String("digest"), member_digest_hex(entry[].plan, entry[].record,
                                                                             entry[].state)))
        except problem:
            raise _cannot(_clip("the fitted " + e.name + " has no digest_: " + String(problem), 600))
    var predict = json_member(doc, outputs, "predict")
    if json_truthy(doc, predict):
        var method = String("predict")
        var on = String("train")
        if json_kind(doc, predict) == JSON_OBJECT:
            if json_member(doc, predict, "method") >= 0:
                method = json_string(doc, json_member(doc, predict, "method"))
            if json_member(doc, predict, "on") >= 0:
                on = json_string(doc, json_member(doc, predict, "on"))
        var m = schema_method_find(e, method)
        if m < 0:
            raise _refused(e.name + " has no method " + _repr(method))
        var rows_at = data.find(String("X_test") if on == "test" else String("X"))
        if rows_at < 0:
            raise _refused("outputs ask for the test rows, but the data have no X_test (a generator's test_rows)")
        ref rows = data.arrays[rows_at]
        var kept = List[ResultArray]()
        try:
            entry = member_state_find(handle)
            var call = MemberCall(entry[].plan.route, entry[].state)
            call.x = MemberMatrix(rows.address(), rows.rows(), rows.cols(), rows.dtype)
            call.flags = 0
            if e.methods[m].query >= 0:
                call.flags = MEMBER_FAMILY_QUERY
                call.block = e.methods[m].query
            member_host_call_result(entry[].plan, entry[].record, e.methods[m].op, call, List[String](),
                                    List[SchemaValue](), kept)
        except problem:
            raise _cannot(_clip(method + " raised " + String(problem), 600))
        for k in range(len(kept)):  # small-loop(the method's outputs)
            var shape = kept[k].shape.copy()
            if len(shape) == 0:
                if kept[k].rank == 1:
                    shape = [kept[k].rows]
                elif kept[k].rank >= 2:
                    shape = [kept[k].rows, kept[k].cols]
            var label = method if len(kept) == 1 else (method + "[" + String(k) + "]")
            answers.append(RecipeOutput(label^, kept[k].dtype, shape^, kept[k].data.copy()))
    if json_truthy(doc, json_member(doc, outputs, "score")):
        if schema_method_find(e, String("score")) < 0:
            raise _cannot("score raised AttributeError: '" + e.name + "' object has no attribute 'score'")
        var value = Float64(0.0)
        try:
            entry = member_state_find(handle)
            ref x = data.arrays[data.find(String("X"))]
            var call = MemberCall(entry[].plan.route, entry[].state)
            call.x = MemberMatrix(x.address(), x.rows(), x.cols(), x.dtype)
            var yi = data.find(String("y"))
            if yi >= 0:
                ref y = data.arrays[yi]
                call.y = MemberMatrix(y.address(), y.rows(), y.cols(), y.dtype)
            call.flags = 0
            member_host_apply(entry[].plan, entry[].record, MEMBER_OP_SCORE, call)
            value = call.value
        except problem:
            raise _cannot(_clip("score raised " + String(problem), 600))
        var bytes = List[UInt8](length=8, fill=0)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
        var shape: List[Int] = [1]
        answers.append(RecipeOutput(String("score"), MEMBER_F64, shape^, bytes^))
    return answers^


def _save(handle: Int, path: String) raises:
    """The fitted model saved at `path` (the C form's `save`): a Sequential through its save (the core's one
    checkpoint writer and its verify sidecar; optimizer=True, its default, as save_checkpoint wrote it), an
    estimator's model file (mojolearn_model_save's bytes)."""
    var entry = member_state_find(handle)
    if entry[].family == _FAMILY_NN_SEQUENTIAL:
        var keys: List[String] = [String("path")]
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
        _call_method(handle, String("save"), keys, values)  # (lane w685: was save_checkpoint, the same query 119)
        return
    var n = meta_model_save_into(entry[].plan, entry[].record, entry[].state, 0, 0)
    var bytes = List[UInt8](length=max(n, 1), fill=0)
    _ = meta_model_save_into(entry[].plan, entry[].record, entry[].state, Int(bytes.unsafe_ptr()), n)
    bytes.resize(n, UInt8(0))
    _write_file(path, bytes)


def run_column(doc: JsonDoc, root: Int, data: RecipeData, save: String) -> RecipeResult:
    """_verify_recipe.py `run_device` on this library's column: build, fit from scratch, answer; the fitted model must
    say it ran on this column. Never raises: a side that cannot run says why (refused when the recipe itself is)."""
    var made = _Made()
    try:
        var fit_keys = List[String]()
        var fit_values = List[SchemaValue]()
        var fit_arrays = List[String]()
        var fit_nodes = List[Int]()
        var handle = _build(doc, root, made, fit_keys, fit_values, fit_arrays, fit_nodes)
        try:
            _fit(handle, data, fit_keys, fit_values, fit_arrays, fit_nodes, doc)
        except problem:
            raise _cannot(_clip("fit raised " + _strip_class(String(problem)), 600))
        var answers = _answers(handle, doc, root, data)
        var entry = member_state_find(handle)
        var used = member_used_vendor_name(member_used(entry[].plan.route).vendor)
        var device = _side()
        if (used == "cpu") != (device == "cpu"):
            raise _cannot("the " + device + " side answered from the " + _repr(used) + " binaries, so device="
                + _repr(device) + " did not select it; this would compare a thing to itself")
        var r = RecipeResult()
        r.ran = True
        r.device = device
        r.data_sha256 = recipe_data_sha256(data)
        r.env_keys = [String("version"), String("mode"), String("device"), String("column")]
        var label = runtime_gpu_arch() if not MEMBER_ROUTE_COLUMN_HOST else String("host processor")
        r.env_values = [package_version(), member_used_mode_name(MEMBER_ROUTE_MODE),
                        label if label.byte_length() > 0 else device,
                        member_used_vendor_name(MEMBER_ROUTE_VENDOR) + " " + member_used_mode_name(MEMBER_ROUTE_MODE)]
        r.version = package_version()
        r.vendor = used
        r.outputs = answers^
        if save.byte_length() > 0:
            _save(handle, save)
            r.saved = save
        made.free()
        return r^
    except problem:
        made.free()
        return _not_run(problem)


# ---------------------------------------------------------------- compare


struct RecipeVerdict(Copyable, Movable):
    """compare_results' answer: IDENTICAL / DIVERGENT / NOT FINITE / NOT RUN, its counts and its first difference."""
    var verdict: String
    var identical: Bool
    var compared: Int
    var outputs: Int
    var reason: String
    var a: String
    var b: String
    var output: String
    var has_output: Bool
    var detail: String
    var nonfinite: Int
    var size: Int

    def __init__(out self, var verdict: String, compared: Int):
        var same = verdict == "IDENTICAL"
        self.verdict = verdict^
        self.identical = same
        self.compared = compared
        self.outputs = 0
        self.reason = String("")
        self.a = String("")
        self.b = String("")
        self.output = String("")
        self.has_output = False
        self.detail = String("")
        self.nonfinite = 0
        self.size = 0


def _same(a: RecipeOutput, b: RecipeOutput) -> Bool:
    if a.name != b.name or a.kind != b.kind:
        return False
    if a.kind == 0:
        return a.value == b.value
    if a.sha256 != b.sha256 or a.dtype_name != b.dtype_name or len(a.shape) != len(b.shape):
        return False
    for k in range(len(a.shape)):  # small-loop(the axes)
        if a.shape[k] != b.shape[k]:
            return False
    return True


def _difference(a: RecipeOutput, b: RecipeOutput) -> String:
    """What differs between two outputs of the same name, as words (Python's `_difference`)."""
    if a.kind == 0:
        return "digest_ " + a.value + " against " + b.value
    if not a.has_bytes or not b.has_bytes:
        return ("sha256 " + _clip(a.sha256, 16) + "... against " + _clip(b.sha256, 16) + "... (the values are not in "
            + "the record: an output over " + String(RECORD_VALUES_MAX) + " bytes keeps its hash only)")
    if a.dtype != b.dtype:
        return "a different dtype: " + a.dtype_name + " against " + b.dtype_name
    var same_shape = len(a.shape) == len(b.shape)
    for k in range(len(a.shape) if same_shape else 0):  # small-loop(the axes)
        same_shape = same_shape and a.shape[k] == b.shape[k]
    if not same_shape:
        return "a different shape: " + _list_repr(a.shape) + " against " + _list_repr(b.shape)
    var width = _width(a.dtype)
    var n = min(_count(a.shape), min(len(a.bytes), len(b.bytes)) // max(width, 1))
    for i in range(n):  # the elements to the first byte difference (a verification tool)
        var differs = False
        for w in range(width):  # small-loop(one element's bytes)
            differs = differs or a.bytes[i * width + w] != b.bytes[i * width + w]
        if differs:
            var index = String("")
            var rest = i
            var strides = List[Int](length=len(a.shape), fill=1)
            for k in range(len(a.shape) - 2, -1, -1):  # small-loop(the axes: unravel's strides)
                strides[k] = strides[k + 1] * a.shape[k + 1]
            for k in range(len(a.shape)):  # small-loop(the axes)
                index += (", " if k > 0 else "") + String(rest // strides[k])
                rest = rest % strides[k]
            return ("first differing element at [" + index + "] (flat " + String(i) + "): "
                + _item_repr(a.bytes, a.dtype, i) + " against " + _item_repr(b.bytes, b.dtype, i))
    return String("the same bytes under different hashes (a record was edited)")


def _list_repr(items: List[Int]) -> String:
    var text = String("[")
    for k in range(len(items)):  # small-loop(the axes)
        text += (", " if k > 0 else "") + String(items[k])
    return text + "]"


def recipe_compare(labels: List[String], results: List[RecipeResult]) -> RecipeVerdict:
    """_verify_recipe.py `compare_results`: IDENTICAL when every result answers every output with the same bytes as the
    first; else DIVERGENT with the first differing output and value; NOT FINITE when they agree on answers holding NaN
    or infinity; NOT RUN when a result did not run."""
    var ran = 0
    var missing = String("")
    for i in range(len(results)):  # small-loop(the results compared)
        if results[i].ran:
            ran += 1
        else:
            missing += ("; " if missing.byte_length() > 0 else "") + labels[i] + ": " + results[i].reason
    if ran != len(results):
        var v = RecipeVerdict(String("NOT RUN"), ran)
        v.reason = missing^
        return v^
    ref first = results[0]
    for i in range(1, len(results)):  # small-loop(the results compared)
        ref other = results[i]
        var same_names = len(first.outputs) == len(other.outputs)
        for k in range(len(first.outputs) if same_names else 0):  # small-loop(the outputs)
            same_names = same_names and first.outputs[k].name == other.outputs[k].name
        if not same_names:
            var v = RecipeVerdict(String("DIVERGENT"), ran)
            v.a = labels[0].copy()
            v.b = labels[i].copy()
            v.detail = "different outputs: " + _names_repr(first) + " against " + _names_repr(other)
            return v^
        for k in range(len(first.outputs)):  # small-loop(the outputs)
            if not _same(first.outputs[k], other.outputs[k]):
                var v = RecipeVerdict(String("DIVERGENT"), ran)
                v.a = labels[0].copy()
                v.b = labels[i].copy()
                v.output = first.outputs[k].name.copy()
                v.has_output = True
                v.detail = _difference(first.outputs[k], other.outputs[k])
                return v^
    for i in range(len(results)):  # small-loop(the results)
        for k in range(len(results[i].outputs)):  # small-loop(the outputs)
            ref o = results[i].outputs[k]
            if o.kind == 1 and o.nonfinite > 0:
                var v = RecipeVerdict(String("NOT FINITE"), ran)
                v.outputs = len(first.outputs)
                v.a = labels[i].copy()
                v.output = o.name.copy()
                v.has_output = True
                v.nonfinite = o.nonfinite
                v.size = _count(o.shape)
                return v^
    var v = RecipeVerdict(String("IDENTICAL"), ran)
    v.outputs = len(first.outputs)
    return v^


def _names_repr(r: RecipeResult) -> String:
    var text = String("[")
    for k in range(len(r.outputs)):  # small-loop(the outputs)
        text += (", " if k > 0 else "") + _repr(r.outputs[k].name)
    return text + "]"


def recipe_verdict_line(v: RecipeVerdict) -> String:
    """_verify_recipe.py `verdict_line`."""
    if v.verdict == "IDENTICAL":
        return ("IDENTICAL: " + String(v.compared) + " fit(s) from scratch, " + String(v.outputs) + " output(s) each, "
            + "the same bits")
    if v.verdict == "NOT RUN":
        return "NOT RUN: " + v.reason
    if v.verdict == "NOT FINITE":
        return ("NOT FINITE: " + v.a + " answers " + String(v.nonfinite) + " of " + String(v.size) + " values of output "
            + v.output + " as NaN or infinity (the same bits on every device, but not an answer)")
    var what = ("output " + v.output) if v.has_output else String("the outputs")
    return "DIVERGENT: " + v.a + " and " + v.b + " differ in " + what + ": " + v.detail


def _verdict_node(mut doc: JsonDoc, v: RecipeVerdict) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, "verdict", json_add_string(doc, v.verdict))
    json_put(doc, node, "identical", json_add_bool(doc, v.identical))
    json_put(doc, node, "compared", json_add_int(doc, v.compared))
    if v.verdict == "NOT RUN":
        json_put(doc, node, "reason", json_add_string(doc, v.reason))
        return node
    if v.verdict == "IDENTICAL" or v.verdict == "NOT FINITE":
        json_put(doc, node, "outputs", json_add_int(doc, v.outputs))
    if v.verdict == "IDENTICAL":
        return node
    var first = json_add_object(doc)
    json_put(doc, first, "a", json_add_string(doc, v.a))
    if v.verdict == "NOT FINITE":
        json_put(doc, first, "output", json_add_string(doc, v.output))
        json_put(doc, first, "nonfinite", json_add_int(doc, v.nonfinite))
        json_put(doc, first, "size", json_add_int(doc, v.size))
    else:
        json_put(doc, first, "b", json_add_string(doc, v.b))
        json_put(doc, first, "output", json_add_string(doc, v.output) if v.has_output else json_add_null(doc))
        json_put(doc, first, "detail", json_add_string(doc, v.detail))
    json_put(doc, node, "first", first)
    return node


def _exit_of(v: RecipeVerdict) -> Int:
    if v.identical:
        return EXIT_IDENTICAL
    if v.verdict == "NOT RUN":
        return EXIT_CANNOT_RUN
    if v.verdict == "NOT FINITE":
        return EXIT_NOT_FINITE
    return EXIT_DIVERGENT


# ---------------------------------------------------------------- the record and --against


def _utc_now() -> String:
    """datetime.now(timezone.utc).isoformat(timespec="seconds"): "YYYY-MM-DDTHH:MM:SS+00:00"."""
    var stamp = List[Int64](length=2, fill=Int64(0))
    _ = external_call["clock_gettime", c_int](c_int(0), stamp.unsafe_ptr())  # CLOCK_REALTIME (0 on Linux and Darwin)
    var secs = Int(stamp[0])
    _ = stamp
    var days = secs // 86400
    var rem = secs % 86400
    # civil_from_days (H. Hinnant): the proleptic Gregorian date of a day count from 1970-01-01
    var z = days + 719468
    var era = z // 146097
    var doe = z - era * 146097
    var yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    var y = yoe + era * 400
    var doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    var mp = (5 * doy + 2) // 153
    var d = doy - (153 * mp + 2) // 5 + 1
    var m = mp + 3 if mp < 10 else mp - 9
    if m <= 2:
        y += 1
    return (String(y) + "-" + _two(m) + "-" + _two(d) + "T" + _two(rem // 3600) + ":" + _two((rem % 3600) // 60) + ":"
        + _two(rem % 60) + "+00:00")


def _two(n: Int) -> String:
    return ("0" if n < 10 else "") + String(n)


def _machine() -> String:
    """platform.machine(): 'arm64' on macOS arm, 'x86_64', 'aarch64' on Linux arm."""
    comptime if CompilationTarget.is_macos():
        comptime if CompilationTarget.is_x86():
            return String("x86_64")
        else:
            return String("arm64")
    else:
        comptime if CompilationTarget.is_x86():
            return String("x86_64")
        else:
            return String("aarch64")


def _system() -> String:
    comptime if CompilationTarget.is_macos():
        return String("Darwin")
    else:
        return String("Linux")


def _record_node(mut doc: JsonDoc, recipe_node: Int, recipe_sha: String, labels: List[String],
                 results: List[RecipeResult], v: RecipeVerdict, vendor: String) -> Int:
    """_verify_recipe.py `make_record`."""
    var node = json_add_object(doc)
    json_put(doc, node, "format", json_add_string(doc, String(RECIPE_RECORD_FORMAT)))
    json_put(doc, node, "recipe", recipe_node)
    json_put(doc, node, "recipe_sha256", json_add_string(doc, recipe_sha))
    var data_sha = json_add_null(doc)
    for i in range(len(results)):  # small-loop(the results)
        if results[i].ran:
            data_sha = json_add_string(doc, results[i].data_sha256)
            break
    json_put(doc, node, "data_sha256", data_sha)
    json_put(doc, node, "version", json_add_string(doc, package_version()))
    json_put(doc, node, "vendor", json_add_string(doc, vendor))
    json_put(doc, node, "machine", json_add_string(doc, _machine()))
    json_put(doc, node, "system", json_add_string(doc, _system()))
    json_put(doc, node, "made", json_add_string(doc, _utc_now()))
    json_put(doc, node, "results", _results_node(doc, labels, results))
    json_put(doc, node, "verdict", _verdict_node(doc, v))
    return node


def _results_node(mut doc: JsonDoc, labels: List[String], results: List[RecipeResult]) -> Int:
    var node = json_add_object(doc)
    for i in range(len(results)):  # small-loop(the results)
        json_put(doc, node, labels[i], _result_node(doc, results[i]))
    return node


def recipe_check_against(mine_version: String, mine_recipe: String, mine_data: String, doc: JsonDoc,
                         other: Int) raises:
    """_verify_recipe.py `check_against`: refused unless `other` is a record of the same recipe, data and version."""
    if json_kind(doc, other) != JSON_OBJECT or not (json_string(doc, json_member(doc, other, "format"))
            == RECIPE_RECORD_FORMAT):
        raise _refused("the other file is not a recipe record (format '" + String(RECIPE_RECORD_FORMAT) + "')")
    var version = _scalar_text(doc, json_member(doc, other, "version"))
    if version != mine_version:
        raise _refused("the other record was made with mojolearn " + version + ", this one with " + mine_version
            + ": bits are promised within one version, so two versions are not compared")
    if json_string(doc, json_member(doc, other, "recipe_sha256")) != mine_recipe:
        raise _refused("the other record is of another recipe (its recipe hash differs), so nothing is compared")
    var data = _scalar_text(doc, json_member(doc, other, "data_sha256"))
    if data != mine_data:
        raise _refused("the other record fitted other data (data hash " + data + " against " + mine_data
            + "), so nothing is compared")


# ---------------------------------------------------------------- the other column's library


# _library_path: the CPU column's library is found by core/package_version_read.mojo `cpu_library_path` (one body for
# the recipe run, the check and the cross-check; it also looks beside the loaded library when no variable is set).


# _other_error: deleted by lane dedup-core (2026-12-10); the one body is core/native_string.mojo `library_last_error`.


def _cpu_column_result(path: String, recipe_arg: String) -> RecipeResult:
    """The CPU column's result of the same recipe: that library's own verify_recipe with result_only (its column's
    result record alone, a fresh fit there), called through its C ABI (mojolearn_function_find / _call), read back.
    Never raises: a library that cannot answer is a side that did not run, in words."""
    try:
        var library = OwnedDLHandle(path, flags=2)
        var symbols: List[String] = ["mojolearn_function_find", "mojolearn_function_call", "mojolearn_core_column",
                                     "mojolearn_core_last_error"]
        for symbol in symbols:  # small-loop(four symbols, once per verify)
            if not library.check_symbol(symbol):
                raise _cannot(path + " is not a Mojolearn core library (no " + String(symbol) + ")")
        var words = List[Int](length=3, fill=0)
        _ = library.get_function[Int]("mojolearn_core_column")(Int(words.unsafe_ptr()), 0, Int(words.unsafe_ptr()) + 16)
        var cpu = words[0] == _DEVICE_CPU
        var mode = words[2]
        _ = words
        if not cpu:
            raise _cannot(path + " is not the CPU column's library; name the CPU column's libmojolearn_core")
        if mode != 1:
            raise _refused(path + " is a fast library, which makes no promise about bits; a recipe is verified in "
                + "identical mode only")
        var name = _c_text(String("verification.recipe"))
        var fid = List[Int](length=1, fill=0)
        if library.get_function[Int]("mojolearn_function_find")(Int(name.unsafe_ptr()), Int(fid.unsafe_ptr())) != 0:
            raise _cannot(path + " has no verification.recipe: " + library_last_error(library))
        var k_recipe = _c_text(String("recipe"))
        var k_only = _c_text(String("result_only"))
        var t_recipe = _c_text(recipe_arg)
        var keys: List[Int] = [Int(k_recipe.unsafe_ptr()), Int(k_only.unsafe_ptr())]
        var kinds: List[Int64] = [Int64(_VALUE_TEXT), Int64(_VALUE_BOOL)]
        var numbers: List[Float64] = [0.0, 1.0]
        var integers: List[Int64] = [Int64(0), Int64(1)]
        var texts: List[Int] = [Int(t_recipe.unsafe_ptr()), 0]
        var out = List[UInt8](length=_OTHER_CAPACITY, fill=0)
        var dsts: List[Int] = [Int(out.unsafe_ptr())]
        var dranks: List[Int64] = [Int64(1)]
        var dshape: List[Int64] = [Int64(_OTHER_CAPACITY - 1)]
        var dshapes: List[Int] = [Int(dshape.unsafe_ptr())]
        var ddtypes: List[Int64] = [Int64(_DTYPE_U8)]
        var length = List[Int64](length=1, fill=Int64(0))
        var rc = library.get_function[Int]("mojolearn_function_call")(
            fid[0], 2, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()), Int(numbers.unsafe_ptr()),
            Int(integers.unsafe_ptr()), Int(texts.unsafe_ptr()), 0, 0, 0, 0, 0, 0, 0, 0, 1, Int(dsts.unsafe_ptr()),
            Int(dranks.unsafe_ptr()), Int(dshapes.unsafe_ptr()), Int(ddtypes.unsafe_ptr()), 0, 0,
            Int(length.unsafe_ptr()))
        _ = keys
        _ = kinds
        _ = numbers
        _ = integers
        _ = texts
        _ = k_recipe
        _ = k_only
        _ = t_recipe
        _ = dsts
        _ = dranks
        _ = dshape
        _ = dshapes
        _ = ddtypes
        _ = name
        if rc != 0:
            raise _cannot("the CPU column's library refused the recipe: " + library_last_error(library))
        var n = Int(length[0])
        _ = length
        var raw = List[UInt8](length=max(n, 0), fill=0)
        for i in range(n):  # one pass over the answer's bytes
            raw[i] = out[i]
        _ = out
        _ = library^
        var doc = JsonDoc()
        var node = json_parse(doc, raw)
        return _result_of(doc, node)
    except problem:
        return _not_run(problem)


# ---------------------------------------------------------------- the tamper test


def _nudged(results: List[RecipeResult], device: Int, label: String) -> Tuple[List[RecipeResult], String]:
    """_verify_recipe.py `_nudged`: a copy with one value moved on result `device`: the lowest bit of element 0 of its
    first float array output (one ulp; another payload for a NaN), else one hex digit of its digest."""
    var moved = results.copy()
    var what = String("")
    var n = len(moved[device].outputs)
    for k in range(n):  # small-loop(the outputs)
        var dtype = moved[device].outputs[k].dtype
        if moved[device].outputs[k].kind == 1 and moved[device].outputs[k].has_bytes and (
                dtype == MEMBER_F32 or dtype == MEMBER_F64) and len(moved[device].outputs[k].bytes) > 0:
            var bytes = moved[device].outputs[k].bytes.copy()
            bytes[0] = bytes[0] ^ UInt8(1)  # the lowest bit of element 0's little-endian word
            var name = moved[device].outputs[k].name.copy()
            var shape = moved[device].outputs[k].shape.copy()
            moved[device].outputs[k] = RecipeOutput(name.copy(), dtype, shape^, bytes^)
            what = label + " " + name + " element 0 moved by one ulp"
            break
    if what.byte_length() == 0:
        for k in range(n):  # small-loop(the outputs)
            if moved[device].outputs[k].kind == 0:
                var v = moved[device].outputs[k].value.copy()
                var last = String(v[byte=v.byte_length() - 1:]) if v.byte_length() > 0 else String("")
                moved[device].outputs[k].value = String(v[byte=:max(v.byte_length() - 1, 0)]) + (
                    "1" if last != "1" else "0")
                what = label + " digest_ last hex digit changed"
                break
    return (moved^, what^)


def _tamper(doc: JsonDoc, root: Int, labels: List[String], results: List[RecipeResult], data: RecipeData,
            recipe_sha: String, mut controls: List[String], mut passed: List[Bool], mut words: List[String]) raises:
    """_verify_recipe.py `self_test`: four controls, each must come out as stated."""
    # 1. a one-ulp change on EACH side in turn is DIVERGENT
    var caught = len(results) > 0
    var told = String("")
    for d in range(len(results)):  # small-loop(the results)
        var moved = _nudged(results, d, labels[d])
        var cl = List[String]()
        var cr = List[RecipeResult]()
        if len(results) == 1:
            cl.append(labels[0].copy())
            cr.append(results[0].copy())
            cl.append(labels[0] + " (moved copy)")
            cr.append(moved[0][0].copy())
        else:
            for i in range(len(results)):  # small-loop(the results)
                cl.append(labels[i].copy())
                cr.append(moved[0][i].copy())
        var v = recipe_compare(cl, cr)
        caught = caught and moved[1].byte_length() > 0 and v.verdict == "DIVERGENT"
        told += ("; " if told.byte_length() > 0 else "") + (moved[1] if moved[1].byte_length() > 0 else String(
            "None")) + ": " + recipe_verdict_line(v)
    controls.append(String("one-ulp change is DIVERGENT"))
    passed.append(caught)
    words.append(told^)
    # 2. a fast recipe is refused
    controls.append(String("fast recipe is refused"))
    try:
        recipe_check(doc, root, True)
        passed.append(False)
        words.append(String("a fast recipe was accepted"))
    except problem:
        passed.append(True)
        words.append(_strip_class(String(problem)))
    # 3. a data file of another hash is refused
    controls.append(String("wrong data hash is refused"))
    var members = List[NativeArchiveMember]()
    for i in range(len(data.arrays)):  # small-loop(three arrays)
        ref a = data.arrays[i]
        var descr = String("<f4") if a.dtype == MEMBER_F32 else (String("<f8") if a.dtype == MEMBER_F64 else (
            String("<i4") if a.dtype == MEMBER_I32 else (String("<i8") if a.dtype == MEMBER_I64 else (
            String("|b1") if a.dtype == RECIPE_DTYPE_BOOL else String("|u1")))))
        members.append(archive_owned(a.name.copy(), descr, a.shape.copy(), _width(a.dtype), a.bytes.copy()))
    var tmp = String(getenv("TMPDIR", "/tmp"))
    var path = tmp + ("" if tmp.endswith("/") else "/") + "mojolearn_recipe_selftest_" + String(
        external_call["getpid", c_int]()) + ".npz"
    _write_file(path, archive_zip_bytes(members))
    try:
        _ = recipe_load_file(path, String("0000000000000000000000000000000000000000000000000000000000000000"))
        passed.append(False)
        words.append(String("a data file with another hash was accepted"))
    except problem:
        passed.append(True)
        words.append(_strip_class(String(problem)))
    try:
        remove(path)
    except:
        pass
    # 4. a record of another version is refused
    controls.append(String("another version is refused"))
    var data_sha = String("None")
    for i in range(len(results)):  # small-loop(the results)
        if results[i].ran:
            data_sha = results[i].data_sha256.copy()
            break
    var other = JsonDoc()
    var record = json_add_object(other)
    json_put(other, record, "format", json_add_string(other, String(RECIPE_RECORD_FORMAT)))
    json_put(other, record, "version", json_add_string(other, package_version() + "+another"))
    json_put(other, record, "recipe_sha256", json_add_string(other, recipe_sha))
    json_put(other, record, "data_sha256", json_add_string(other, data_sha))
    try:
        recipe_check_against(package_version(), recipe_sha, data_sha, other, record)
        passed.append(False)
        words.append(String("a record of another version was accepted"))
    except problem:
        passed.append(String(problem).startswith(_REFUSED))
        words.append(_strip_class(String(problem)))


# ---------------------------------------------------------------- the command


struct _Loaded(Movable):
    """The recipe read: its document and root, the directory its data file is relative to, its record's stem."""
    var doc: JsonDoc
    var root: Int
    var base: String
    var stem: String

    def __init__(out self, var doc: JsonDoc, root: Int, var base: String, var stem: String):
        self.doc = doc^
        self.root = root
        self.base = base^
        self.stem = stem^


def _is_json_text(text: String) -> Bool:
    var b = text.as_bytes()
    for i in range(len(b)):  # small-loop(leading white space)
        var c = Int(b[i])
        if c == 32 or c == 9 or c == 10 or c == 13:
            continue
        return c == 123
    return False


def _load_recipe(arg: String) raises -> _Loaded:
    """_verify_recipe.py `load_recipe`: `example:<name>`, a JSON file (its directory the data's base), or (the C form's
    addition) the recipe's JSON text itself. An unreadable file raises "USAGE: ..." (Python's exit 2)."""
    var doc = JsonDoc()
    if arg.startswith("example:"):
        var key = String(arg[byte=8:])
        var text = recipe_example_text(key)
        if text.byte_length() == 0:
            raise _refused("no shipped recipe " + _repr(key) + "; they are " + String(RECIPE_EXAMPLE_NAMES))
        var raw = _c_text(text)
        _ = raw.pop()
        var root = json_parse(doc, raw)
        return _Loaded(doc^, root, String(""), "example-" + key)
    if _is_json_text(arg):
        var given = _c_text(arg)
        _ = given.pop()
        var at = -1
        try:
            at = json_parse(doc, given)
        except problem:
            raise _refused("the recipe is not JSON: " + String(problem))
        return _Loaded(doc^, at, String(""), String(""))
    var raw = List[UInt8]()
    try:
        raw = recipe_read_file(arg)
    except:
        raise Error("USAGE: [Errno 2] No such file or directory: " + _repr(arg))
    var root = -1
    try:
        root = json_parse(doc, raw)
    except problem:
        raise _refused(arg + " is not JSON: " + String(problem))
    var stem = String(arg[byte=:arg.byte_length() - 5]) if arg.endswith(".json") else arg
    var slash = arg.rfind("/")
    var base = String(arg[byte=:slash]) if slash >= 0 else String(".")
    return _Loaded(doc^, root, base^, stem^)


def _load_data(doc: JsonDoc, root: Int, base: String) raises -> RecipeData:
    """_verify_recipe.py `load_data`: the generator's arrays, or the file (relative to the recipe's directory)."""
    var spec = json_member(doc, root, "data")
    if json_member(doc, spec, "generator") >= 0:
        return recipe_generate(doc, spec)
    if json_member(doc, spec, "file") < 0:
        raise _refused("the recipe's data names neither a generator nor a file")
    var path = json_string(doc, json_member(doc, spec, "file"))
    if not path.startswith("/"):
        path = (base if base.byte_length() > 0 else String(".")) + "/" + path
    var sha = json_member(doc, spec, "sha256")
    return recipe_load_file(path, _scalar_text(doc, sha) if json_kind(doc, sha) == JSON_STRING else String(""))


def _result_lines(labels: List[String], results: List[RecipeResult], mut lines: List[String]):
    """_verify_recipe.py `_result_lines`."""
    for i in range(len(results)):  # small-loop(the results)
        ref r = results[i]
        if not r.ran:
            lines.append("device    " + labels[i] + ": " + (String("REFUSED") if r.refused else String("NOT RUN")) + ": "
                + r.reason)
            continue
        lines.append("device    " + labels[i] + ": " + r.env("device") + " (binaries " + r.vendor + ", mojolearn "
            + r.version + ", " + r.env("mode") + " mode)")
        for k in range(len(r.outputs)):  # small-loop(the outputs)
            ref o = r.outputs[k]
            if o.kind == 0:
                lines.append("  " + _pad(o.name, 10) + " " + o.value)
            else:
                var shape = String("")
                for a in range(len(o.shape)):  # small-loop(the axes)
                    shape += ("x" if a > 0 else "") + String(o.shape[a])
                var head = String("")
                for h in range(len(o.head)):  # small-loop(the first values)
                    head += (", " if h > 0 else "") + o.head[h]
                lines.append("  " + _pad(o.name, 10) + " " + (shape if shape.byte_length() > 0 else String("scalar"))
                    + " " + o.dtype_name + " sha256 " + o.sha256 + "  first " + head)


struct _Report(Movable):
    """The answer being built: the document, its root, the printed lines."""
    var doc: JsonDoc
    var root: Int
    var lines: List[String]

    def __init__(out self, recipe_arg: String):
        var doc = JsonDoc()
        var root = json_add_object(doc)
        json_put(doc, root, "format", json_add_string(doc, String(RECIPE_RECORD_FORMAT) + "-report"))
        json_put(doc, root, "recipe", json_add_string(doc, recipe_arg))
        var lines = List[String]()
        lines.append("# mojolearn verify --recipe " + recipe_arg)
        lines.append(String(""))
        self.doc = doc^
        self.root = root
        self.lines = lines^

    def finish(mut self, code: Int) raises -> String:
        json_put(self.doc, self.root, "exit", json_add_int(self.doc, code))
        var printed = json_add_array(self.doc)
        for i in range(len(self.lines)):  # small-loop(the report's lines)
            json_push(self.doc, printed, json_add_string(self.doc, self.lines[i]))
        json_put(self.doc, self.root, "lines", printed)
        var dst = List[UInt8]()
        recipe_json_write(self.doc, self.root, dst, 0)
        dst.append(0)
        var text = unsafe_string_from_utf8_cstr(dst.unsafe_ptr())
        _ = dst
        return text^


def verify_recipe_text(recipe_arg: String, against_arg: String, record_out: String, save: String, library: String,
                       tamper_test: Bool, result_only: Bool) raises -> String:
    """THE ONE BODY of `verify --recipe` (module note): the report as JSON text (Python's report dict plus `lines`, the
    text the command prints), or with `result_only` this column's result record alone."""
    var report = _Report(recipe_arg)
    var loaded = _Loaded(JsonDoc(), -1, String(""), String(""))
    try:
        loaded = _load_recipe(recipe_arg)
        recipe_check(loaded.doc, loaded.root, False)
    except problem:
        var text = String(problem)
        if result_only:
            return _only_text(_not_run(problem))
        if text.startswith("USAGE: "):
            json_put(report.doc, report.root, "reason", json_add_string(report.doc, String(text[byte=7:])))
            report.lines.append(text)
            return report.finish(EXIT_USAGE)
        report.lines.append("REFUSED: " + _strip_class(text))
        json_put(report.doc, report.root, "reason", json_add_string(report.doc, _strip_class(text)))
        return report.finish(EXIT_REFUSED)
    ref doc = loaded.doc
    var root = loaded.root
    var recipe_sha = recipe_sha256_of(doc, root)
    # --against: read and matched to this recipe before anything runs
    var other_doc = JsonDoc()
    var other = -1
    if against_arg.byte_length() > 0:
        try:
            var raw = List[UInt8]()
            if _is_json_text(against_arg):
                raw = _c_text(against_arg)
                _ = raw.pop()
            else:
                try:
                    raw = recipe_read_file(against_arg)
                except:
                    raise Error("USAGE: [Errno 2] No such file or directory: " + _repr(against_arg))
            other = json_parse(other_doc, raw)
            if json_kind(other_doc, other) != JSON_OBJECT or not (json_string(other_doc, json_member(
                    other_doc, other, "format")) == RECIPE_RECORD_FORMAT):
                raise _refused(against_arg + " is not a recipe record (format '" + String(RECIPE_RECORD_FORMAT) + "')")
            if json_string(other_doc, json_member(other_doc, other, "recipe_sha256")) != recipe_sha:
                raise _refused(against_arg + " is a record of another recipe (its recipe hash differs), so nothing is "
                    + "compared")
        except problem:
            var text = String(problem)
            if text.startswith("USAGE: "):
                json_put(report.doc, report.root, "reason", json_add_string(report.doc, String(text[byte=7:])))
                report.lines.append(text)
                return report.finish(EXIT_USAGE)
            report.lines.append("REFUSED: " + _strip_class(text))
            json_put(report.doc, report.root, "reason", json_add_string(report.doc, _strip_class(text)))
            return report.finish(EXIT_REFUSED)
    # refuse_fast: this library's mode
    if MEMBER_ROUTE_MODE != 1:
        var why = String("this process loaded the 'fast' binaries, which make no promise about bits; the check runs in "
            + "identical mode only")
        if result_only:
            return _only_text(_not_run(_refused(why)))
        report.lines.append("REFUSED: " + why)
        json_put(report.doc, report.root, "reason", json_add_string(report.doc, why))
        return report.finish(EXIT_REFUSED)
    # the devices: the CPU column's library first on a GPU column (Python's devices_of order), then this column
    var labels = List[String]()
    var results = List[RecipeResult]()
    var lib = String("")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if not result_only:
            lib = cpu_library_path(library)
            # the directory's CPU library may be absent (a GPU-only directory): then this column alone, as an install
            # with one device; a library named by `library` is asked whatever (its absence is that side's NOT RUN)
            if library.byte_length() == 0 and lib.byte_length() > 0 and not exists(lib):
                lib = String("")
    if lib.byte_length() > 0:
        labels.append(String("cpu"))
    labels.append(_side())
    var data = RecipeData()
    try:
        data = _load_data(doc, root, loaded.base)
    except problem:
        var failed = _not_run(problem)
        if not failed.refused:
            failed.reason = _clip("the data could not be loaded: " + failed.reason, 600)
        for _ in range(len(labels)):  # small-loop(the devices)
            results.append(failed.copy())
    if len(results) == 0:
        if lib.byte_length() > 0:
            results.append(_cpu_column_result(lib, recipe_arg))
        results.append(run_column(doc, root, data, save))
    if result_only:
        return _only_text(results[len(results) - 1])
    var devices = String("")
    for i in range(len(labels)):  # small-loop(the devices)
        devices += (", " if i > 0 else "") + labels[i]
    report.lines.append("recipe    sha256 " + recipe_sha)
    report.lines.append("devices   " + devices + " (each fitted from scratch, each column by its own library)")
    _result_lines(labels, results, report.lines)
    for i in range(len(results)):  # small-loop(the results)
        if results[i].refused:
            report.lines.append(String(""))
            report.lines.append("REFUSED: " + results[i].reason)
            json_put(report.doc, report.root, "reason", json_add_string(report.doc, results[i].reason))
            json_put(report.doc, report.root, "results", _results_node(report.doc, labels, results))
            return report.finish(EXIT_REFUSED)
    var verdict = recipe_compare(labels, results)
    var vendor = member_used_vendor_name(MEMBER_ROUTE_VENDOR)
    # the record, written as json.dump(indent=1, sort_keys=True) writes it
    var out_path = record_out if record_out.byte_length() > 0 else (
        (loaded.stem + ".record.json") if loaded.stem.byte_length() > 0 else String(""))
    var rec = JsonDoc()
    var recipe_copy = _copy_into(rec, doc, root)
    var record = _record_node(rec, recipe_copy, recipe_sha, labels, results, verdict, vendor)
    if out_path.byte_length() > 0:
        var file = List[UInt8]()
        recipe_json_write(rec, record, file, 0)
        file.append(10)
        _write_file(out_path, file)
    if len(labels) == 1 and verdict.identical:
        report.lines.append(String(""))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            report.lines.append(String("this installation has one device (the CPU), so there is no second device to "
                + "compare here; the record holds its result for a record of another machine or vendor (--against)"))
        else:
            report.lines.append(String("the CPU column's library was not found (library=, MOJOLEARN_LIB_DIR, or "
                + "libmojolearn_core beside this library), so "
                + "there is no second device to compare here; the record holds this GPU's result for a record of "
                + "another machine or vendor (--against)"))
    else:
        report.lines.append(String(""))
        report.lines.append("this installation: " + recipe_verdict_line(verdict))
    report.lines.append("record    " + (out_path if out_path.byte_length() > 0 else String("(not written: the recipe "
        + "was given as JSON text; pass record_out)")))
    json_put(report.doc, report.root, "record", json_add_string(report.doc, out_path) if out_path.byte_length() > 0
             else json_add_null(report.doc))
    json_put(report.doc, report.root, "verdict", _verdict_node(report.doc, verdict))
    json_put(report.doc, report.root, "results", _results_node(report.doc, labels, results))
    var code = _exit_of(verdict)
    if code == EXIT_CANNOT_RUN:
        return report.finish(code)
    if other >= 0:
        var data_sha = String("None")
        for i in range(len(results)):  # small-loop(the results)
            if results[i].ran:
                data_sha = results[i].data_sha256.copy()
                break
        try:
            recipe_check_against(package_version(), recipe_sha, data_sha, other_doc, other)
        except problem:
            var why = _strip_class(String(problem))
            report.lines.append("REFUSED --against " + against_arg + ": " + why)
            json_put(report.doc, report.root, "reason", json_add_string(report.doc, why))
            return report.finish(EXIT_REFUSED)
        var cl = List[String]()
        var cr = List[RecipeResult]()
        for i in range(len(results)):  # small-loop(this machine's results)
            cl.append("this machine " + labels[i])
            cr.append(results[i].copy())
        var where = _scalar_text(other_doc, json_member(other_doc, other, "vendor"))
        var theirs = json_member(other_doc, other, "results")
        var their_count = len(other_doc.names[theirs]) if json_kind(other_doc, theirs) == JSON_OBJECT else 0
        for i in range(their_count):  # small-loop(the other record's results)
            cl.append(against_arg + " (" + (where if where != "None" else String("?")) + ") "
                + other_doc.names[theirs][i])
            cr.append(_result_of(other_doc, other_doc.kids[theirs][i]))
        var cross = recipe_compare(cl, cr)
        report.lines.append("against   " + against_arg + ": " + recipe_verdict_line(cross))
        json_put(report.doc, report.root, "against", _verdict_node(report.doc, cross))
        if not cross.identical and code == EXIT_IDENTICAL:
            code = EXIT_NOT_FINITE if cross.verdict == "NOT FINITE" else EXIT_DIVERGENT
    if tamper_test:
        var controls = List[String]()
        var passed = List[Bool]()
        var words = List[String]()
        _tamper(doc, root, labels, results, data, recipe_sha, controls, passed, words)
        report.lines.append(String(""))
        report.lines.append(String("tamper test (each control must come out as stated):"))
        var ok = 0
        var node = json_add_array(report.doc)
        for i in range(len(controls)):  # small-loop(four controls)
            report.lines.append("  " + (String("PASS") if passed[i] else String("FAIL")) + "  " + controls[i] + ": "
                + words[i])
            ok += 1 if passed[i] else 0
            var item = json_add_object(report.doc)
            json_put(report.doc, item, "control", json_add_string(report.doc, controls[i]))
            json_put(report.doc, item, "passed", json_add_bool(report.doc, passed[i]))
            json_put(report.doc, item, "words", json_add_string(report.doc, words[i]))
            json_push(report.doc, node, item)
        report.lines.append("TAMPER-TEST " + (String("PASS") if ok == len(controls) else String("FAIL")) + ": "
            + String(ok) + " of " + String(len(controls)) + " controls")
        json_put(report.doc, report.root, "tamper_test", node)
        if ok != len(controls):
            code = EXIT_DIVERGENT
    _ = data^
    return report.finish(code)


def _only_text(r: RecipeResult) raises -> String:
    """`result_only`'s answer: this column's result record alone (what a GPU column's library reads back)."""
    var only = JsonDoc()
    var node = _result_node(only, r)
    var dst = List[UInt8]()
    recipe_json_write(only, node, dst, 0)
    dst.append(0)
    var text = unsafe_string_from_utf8_cstr(dst.unsafe_ptr())
    _ = dst
    return text^


def _copy_into(mut dst: JsonDoc, src: JsonDoc, node: Int) -> Int:
    """Node `node` of `src` copied into `dst` (the record holds the recipe as read)."""
    var kind = json_kind(src, node)
    if kind == JSON_OBJECT:
        var out = json_add_object(dst)
        for i in range(len(src.names[node])):  # small-loop(one object's members)
            json_put(dst, out, src.names[node][i], _copy_into(dst, src, src.kids[node][i]))
        return out
    if kind == JSON_ARRAY:
        var out = json_add_array(dst)
        for i in range(len(src.kids[node])):  # small-loop(one array's items)
            json_push(dst, out, _copy_into(dst, src, src.kids[node][i]))
        return out
    if kind == JSON_NUMBER:
        return json_add_number(dst, _number_token(src.text[node]))
    if kind == JSON_STRING:
        return json_add_string(dst, src.text[node])
    if kind == JSON_TRUE or kind == JSON_FALSE:
        return json_add_bool(dst, kind == JSON_TRUE)
    return json_add_null(dst)


def verify_recipe_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != VERIFY_RECIPE_ADDRESSES or np != VERIFY_RECIPE_INTS or nf != VERIFY_RECIPE_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: verification.recipe entry: the request layout differs")
        if operation != VERIFY_RECIPE_OP:
            raise Error("RuntimeError: unknown verification.recipe operation " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        if not a[1]:
            raise Error("TypeError: verification.recipe: recipe is a recipe's path, its JSON text or example:<name>")
        var text = verify_recipe_text(
            _text_at(a[1], q[1]), _text_at(a[2], q[2]) if a[2] != 0 else String(""),
            _text_at(a[3], q[3]) if a[3] != 0 else String(""), _text_at(a[4], q[4]) if a[4] != 0 else String(""),
            _text_at(a[5], q[5]) if a[5] != 0 else String(""), q[6] != 0, q[7] != 0)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[0] or q[0] < length:
            raise Error("RuntimeError: verification.recipe entry: the answer has " + String(length) + " bytes, the buffer "
                + "holds " + String(q[0]))
        unsafe_memcpy(dest=_U8P(unsafe_from_address=a[0]), src=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())),
                      count=length)
        _ = bytes
        _ = text
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
