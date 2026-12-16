# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Host-only checks of the byte LM's state codec in core (lane LM2, 2026-12-07; training/byte_lm_checkpoint_codec.mojo):
the data schedule's canonical text, the JSON checkpoint's round trip (envelope, SHA-256, hex, every state field read
back bit for bit) and the model_shape refusals; (lane lm2b) duplicate keys refused, the parameter_registry function's
JSON, load_parameters' tensor copy. The fault arms of the LM_BYTE family register this driver
(tools/identity_lanes/native_faults.checks: training/sabotage/byte_lm_config_text_lr.patch, lm2b_registry_offset.patch,
lm2b_named_column_stride.patch).

Independent fixtures run on the host parallel pool (one task each). No GPU or Python imports.
"""
from core.host_parallel import host_parallelize
from core.native_json_value import JsonDoc, json_parse, json_parse_unique, json_count
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED
from checks.numerics import GLOBAL_NUMERIC_MODE
from training.byte_lm_trainer_core import ByteCoreData
from training.byte_lm_checkpoint_codec import (
    ByteShape, byte_schedule_admit, byte_json_checkpoint_bytes, byte_json_checkpoint_read, byte_shape_of_doc,
)
from training.byte_lm_member import byte_lm_tensor_into
from training.byte_lm_fn_entry import byte_lm_registry_json

# lane lm2b: 3 duplicate keys, 4 the registry function's JSON, 5 load_parameters' tensor copy
comptime CODEC_FIXTURES = 6


def require(ok: Bool, message: String) raises:
    if not ok:
        raise Error(message)


def _bytes(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):
        out.append(view[i])
    return out^


def _light() -> ByteShape:
    var d: List[Int] = [1, 4, 4, 2, 1, 2, 4, 1, 8]
    return ByteShape(d^, False)


def check_schedule() raises:
    """Python's json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True) of the parsed object."""
    var given = String("{\"b\": 1.50, \"a\": [true, null, \"x\\u00e9\"], \"c\": 10, \"d\": -0, \"e\": 1e-05}")
    var canonical = byte_schedule_admit(given, 8)
    require(canonical == "{\"a\":[true,null,\"x\\u00e9\"],\"b\":1.5,\"c\":10,\"d\":0,\"e\":1e-05}",
            "schedule canonical text: " + canonical)
    var refused = False
    try:
        _ = byte_schedule_admit(String("{\"vocabulary\": {\"n_vocab\": 9, \"sha256\": \"x\"}}"), 8)
    except error:
        refused = String(error) == "ValueError: Byte-LM data_schedule vocabulary does not match the configured vocabulary"
    require(refused, "a schedule's vocabulary of another size was not refused in the door's words")


def check_checkpoint() raises:
    """The JSON checkpoint of a light state reads back field for field, bit for bit."""
    var shape = _light()
    var n = shape.n_total()
    var t = shape.n_tensors()
    require(n == 168 and t == 11, "light shape registry")
    var data = ByteCoreData(shape.words(), n, t, True, shape.profile(), GLOBAL_NUMERIC_MODE, True)
    var cycle: List[Float32] = [0.125, -0.0625, 0.03125, -0.25, 0.1875, -0.125, 0.0625, -0.03125]
    for i in range(n):
        data.parameters[i] = cycle[i % 8]
        data.m[i] = Float32(i - 80) * Float32(0.0009765625)
        data.v[i] = Float32(i % 5) * Float32(0.00390625)
    data.flags[3] = 1
    data.completed = 7
    data.scalars[0] = Float64(Float32(0.001))
    data.scalars[1] = Float64(Float32(0.9))
    data.scalars[2] = Float64(Float32(0.999))
    data.scalars[3] = Float64(Float32(1e-8))
    data.scalars[4] = Float64(Float32(0.01))
    data.schedule = byte_schedule_admit(String("{\"corpus\": \"x\"}"), 8)
    var encoded = byte_json_checkpoint_bytes(data, shape, Int(data.parameters.unsafe_ptr()), Int(data.m.unsafe_ptr()),
                                             Int(data.v.unsafe_ptr()), Int(data.flags.unsafe_ptr()))
    var text = String(StringSlice(unsafe_from_utf8=Span(encoded)))
    # 0.125f is 0x3E000000: its little-endian bytes as hex lead the parameters' descriptor
    require(text.find("\"parameters\":{\"dtype\":\"<f4\",\"hex\":\"0000003e") >= 0, "parameters hex")
    require(text.find("\"config\":{\"beta1\":0.8999999761581421,") >= 0, "config text (beta1)")
    var back = byte_json_checkpoint_read(Int(encoded.unsafe_ptr()), len(encoded), GLOBAL_NUMERIC_MODE)
    require(back.completed == 7 and back.n_total == n and back.n_tensors == t, "read back counters")
    require(back.schedule == data.schedule and back.profile == data.profile, "read back schedule / profile")
    for i in range(8):
        require(back.scalars[i] == data.scalars[i], "read back scalar " + String(i))
    for i in range(n):
        require(back.parameters[i] == data.parameters[i] and back.m[i] == data.m[i] and back.v[i] == data.v[i],
                "read back array element " + String(i))
    for i in range(t):
        require(back.flags[i] == data.flags[i], "read back flag " + String(i))
    _ = len(encoded)


def check_model_shape() raises:
    """`_shape_of`'s refusals of a state's model_shape."""
    var doc = JsonDoc()
    var root = json_parse(doc, _bytes(String("{\"model_shape\": {\"batch\": 1, \"bogus\": 2}}")))
    var refused = False
    try:
        _ = byte_shape_of_doc(doc, root)
    except error:
        refused = String(error) == "ValueError: Byte-LM model_shape has missing or unknown dimensions"
    require(refused, "an unknown model_shape key was not refused in the door's words")
    var doc2 = JsonDoc()
    var root2 = json_parse(doc2, _bytes(String("{\"model_shape\": {\"batch\": 1.0, \"length\": 4, \"d_model\": 4, "
                                                + "\"n_heads\": 2, \"n_kv\": 1, \"head_dim\": 2, \"intermediate\": 4}}")))
    refused = False
    try:
        _ = byte_shape_of_doc(doc2, root2)
    except error:
        refused = String(error) == "ValueError: Byte-LM shape requires integer dimensions"
    require(refused, "a float dimension was not refused in the door's words")


def check_duplicate_keys() raises:
    """(lane lm2b) A key named twice is refused as the door refuses it: the JSON checkpoint at any depth (the door's
    `native_json_parse_unique`), the data_schedule text (no Python dict holds it); `json_parse` keeps the last."""
    var dup = _bytes(String("{\"payload\": {\"a\": 1, \"a\": 2}, \"payload_sha256\": \"x\", \"schema\": \"y\"}"))
    var refused = False
    try:
        _ = byte_json_checkpoint_read(Int(dup.unsafe_ptr()), len(dup), GLOBAL_NUMERIC_MODE)
    except error:
        refused = String(error) == "ValueError: Byte-LM checkpoint is not valid bounded JSON"
    _ = len(dup)
    require(refused, "a checkpoint naming a key twice was not refused in the door's words")
    refused = False
    try:
        _ = byte_schedule_admit(String("{\"corpus\": \"x\", \"corpus\": \"y\"}"), 8)
    except error:
        refused = String(error) == "ValueError: Byte-LM data_schedule must be a nonempty JSON object"
    require(refused, "a schedule naming a key twice was not refused")
    var doc = JsonDoc()
    var root = json_parse(doc, _bytes(String("{\"a\": 1, \"a\": 2}")))
    require(json_count(doc, root) == 1, "json_parse keeps one member per name")
    var doc2 = JsonDoc()
    refused = False
    try:
        _ = json_parse_unique(doc2, _bytes(String("[{\"b\": {\"c\": 1, \"c\": 1}}]")))
    except error:
        refused = String(error).startswith("JSON: duplicate object key at ")
    require(refused, "json_parse_unique accepted a nested duplicate")


def check_registry() raises:
    """(lane lm2b) SmallByteLanguageModelTrainer.parameter_registry(shape) as the function's JSON: the door's
    `_registry` records (name, shape, offset, size) of the light shape, json.dumps' default separators."""
    var text = byte_lm_registry_json(_light())
    var got = String(StringSlice(unsafe_from_utf8=Span(text)))
    var want = String("[{\"name\": \"embed\", \"shape\": [8, 4], \"offset\": 0, \"size\": 32}, "
                      + "{\"name\": \"block0.norm1_w\", \"shape\": [4], \"offset\": 32, \"size\": 4}, "
                      + "{\"name\": \"block0.w_q\", \"shape\": [4, 4], \"offset\": 36, \"size\": 16}, ")
    require(got.startswith(want), "registry JSON: " + got)
    require(got.endswith("{\"name\": \"lm_head\", \"shape\": [8, 4], \"offset\": 136, \"size\": 32}]"),
            "registry JSON tail")
    _ = len(text)


def check_named_tensor() raises:
    """(lane lm2b) load_parameters' tensor copy (training/byte_lm_member.mojo `byte_lm_tensor_into`): a row-major and a
    column-major 2 x 3 float32 tensor land in C order, an int32 one is cast exactly, a NaN is reported."""
    var row: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var column: List[Float32] = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]  # the same matrix stored column by column
    var ints: List[Int32] = [1, 2, 3, 4, 5, 6]
    var dims: List[Int] = [2, 3]
    var out = List[Float32](length=6, fill=0.0)
    var dst = Int(out.unsafe_ptr())
    require(byte_lm_tensor_into(Int(row.unsafe_ptr()), dims, 0, 4, CAST_KIND_FLOAT, dst), "row-major finite")
    for i in range(6):
        require(out[i] == row[i], "row-major element " + String(i))
    require(byte_lm_tensor_into(Int(column.unsafe_ptr()), dims, 256, 4, CAST_KIND_FLOAT, dst), "column-major finite")
    for i in range(6):
        require(out[i] == row[i], "column-major element " + String(i) + " = " + String(out[i]))
    require(byte_lm_tensor_into(Int(ints.unsafe_ptr()), dims, 2, 4, CAST_KIND_SIGNED, dst), "int32 finite")
    for i in range(6):
        require(out[i] == row[i], "int32 element " + String(i))
    row[4] = Float32(3.0e38) * Float32(10.0)  # +inf
    require(not byte_lm_tensor_into(Int(row.unsafe_ptr()), dims, 0, 4, CAST_KIND_FLOAT, dst), "an infinity reported")
    _ = len(row)
    _ = len(column)
    _ = len(ints)
    _ = len(out)


def check_fixture(fixture_id: Int) raises:
    if fixture_id == 0:
        check_schedule()
    elif fixture_id == 1:
        check_checkpoint()
    elif fixture_id == 2:
        check_model_shape()
    elif fixture_id == 3:
        check_duplicate_keys()
    elif fixture_id == 4:
        check_registry()
    else:
        check_named_tensor()


def main() raises:
    var failures = List[Int](length=CODEC_FIXTURES, fill=0)
    var fp = failures.unsafe_ptr()
    def task(fixture_id: Int) {imm fp}:
        try:
            check_fixture(fixture_id)
        except error:
            print("FAIL byte_lm_codec fixture", fixture_id, String(error))
            fp.unsafe_store(fixture_id, 1)
    host_parallelize(task, CODEC_FIXTURES)
    var failed = 0
    for value in failures:
        failed += value
    require(failed == 0, "byte_lm_codec failed " + String(failed) + " of " + String(CODEC_FIXTURES))
    print("PASS byte LM state codec:", CODEC_FIXTURES, "native fixtures, parallel")
