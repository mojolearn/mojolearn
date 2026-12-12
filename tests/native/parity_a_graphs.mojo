# SPDX-License-Identifier: Apache-2.0
"""Session programs and ONNX model files of the parity_a_* suites (lane checks-a run 4, 2026-12-09; helper module, no
`main`).

SESSION CALLS. An ops.Session method is a typed core admission of the Session state (core/schema/nn_session.json:
op PREDICT, its query word, keywords by name, an array block, outputs of one int64 word (a tensor handle) or RESULT
fields). The typed wrapper (mojo_api/estimators_generated.mojo `Session`) lays out ranks 1 and 2 and leaves out some
keywords (reshape's shape, while_loop's condition, fit's source); these helpers call the same admission with
parity_a_public.mojo `admit_flags` / `admit_core` (any rank, any keyword), so the words are the core's.

ONNX FILES. A port of the old tests' protobuf writer (tools/oracle/onnx_fixture.py on
origin/archive/python-tests-disaster-20261209, field numbers of onnx/onnx.proto3), extended from lane checks-c's
checks/native_tests/parity_c_common2.mojo forms (copied, not imported): tensors of float32 / int64 / float16 / float64
/ bfloat16 / bool, raw or typed (int64_data), external data; attributes of an int, a float, a string, ints, floats or a
tensor; the ModelProto with its opset. A check writes its model files into its scratch directory; nothing is
committed as a binary.
"""
from std.memory import bitcast
from native.parity_a_public import NdArg, nd_f32, nd_i64, admit_flags, admit_core, one_key, one_value
from native.parity_a_files import write_bytes, put_le, text_bytes
from mojo_api.member import Member, NamedOutputs, named_int, named_float, named_bool, named_text, named_tensors, named_integers
from mojo_api.estimators_generated import Session, Program
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I64, MEMBER_OP_PREDICT


# ---- session calls


def s_call(mut s: Member, query: Int, keys: List[String], values: List[SchemaValue], args: List[NdArg]) raises -> Int:
    """A Session method whose one output is a tensor handle (tensor, ids, matmul, add, ...): the handle."""
    var words = List[Int64]()
    var flags: List[Bool] = [True]
    _ = admit_flags(s, MEMBER_OP_PREDICT, query, keys, values, args, flags, words)
    return Int(words[0])


def s_tensor(mut s: Member, values: List[Float32], shape: List[Int]) raises -> Int:
    var args = List[NdArg]()
    args.append(nd_f32(values, shape))
    var h = s_call(s, 21, List[String](), List[SchemaValue](), args)
    _ = len(values)
    return h


def s_ids(mut s: Member, values: List[Int64], shape: List[Int]) raises -> Int:
    var args = List[NdArg]()
    args.append(nd_i64(values, shape))
    var h = s_call(s, 22, List[String](), List[SchemaValue](), args)
    _ = len(values)
    return h


def s_state(mut s: Member, values: List[Int64], shape: List[Int], ids: Bool) raises -> Int:
    var args = List[NdArg]()
    args.append(nd_i64(values, shape))
    var h = s_call(s, 133, one_key(String("ids")), one_value(named_bool(ids)), args)
    _ = len(values)
    return h


def s_op(mut s: Member, query: Int, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """A Session operation of tensor handles and settings (no arrays): the result's handle."""
    return s_call(s, query, keys, values, List[NdArg]())


def s_two(mut s: Member, query: Int, a: Int, b: Int) raises -> Int:
    """add (48), matmul (47), sub (49), mul (50) of two handles."""
    var keys: List[String] = ["a", "b"]
    var values = List[SchemaValue]()
    values.append(named_int(a))
    values.append(named_int(b))
    return s_op(s, query, keys, values)


def s_one(mut s: Member, query: Int, x: Int) raises -> Int:
    """relu (52), sum (87) and the other one-handle operations with their defaults."""
    return s_op(s, query, one_key(String("x")), one_value(named_int(x)))


def s_reshape(mut s: Member, x: Int, shape: List[Int]) raises -> Int:
    var words = List[Int64](capacity=len(shape))
    for i in range(len(shape)):  # small-loop(a rank)
        words.append(Int64(shape[i]))
    var keys: List[String] = ["x", "shape"]
    var values = List[SchemaValue]()
    values.append(named_int(x))
    values.append(named_integers(words, 0))
    return s_op(s, 83, keys, values)


def s_numpy(mut s: Member, h: Int) raises -> NamedOutputs:
    """Session.numpy(h): the tensor's values (field "array")."""
    var words = List[Int64]()
    var flags: List[Bool] = [False]
    return admit_flags(s, MEMBER_OP_PREDICT, 24, one_key(String("h")), one_value(named_int(h)), List[NdArg](), flags,
                       words)


def s_capture(mut s: Session, inputs: List[Int], outputs: List[Int]) raises -> Program:
    var ins = List[Int64](capacity=len(inputs))
    for i in range(len(inputs)):  # small-loop(a program's inputs)
        ins.append(Int64(inputs[i]))
    var outs = List[Int64](capacity=len(outputs))
    for i in range(len(outputs)):  # small-loop(a program's outputs)
        outs.append(Int64(outputs[i]))
    return Program(wrapped=s.capture(inputs=Optional[List[Int64]](ins^), outputs=Optional[List[Int64]](outs^)))


def s_optimizer(mut s: Member, kind: String, lr: Float64, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """Session.optimizer(kind, lr, **settings): the optimizer's id."""
    var k: List[String] = ["kind", "lr"]
    var v = List[SchemaValue]()
    v.append(named_text(kind))
    v.append(named_float(lr))
    for i in range(len(keys)):  # small-loop(the optimizer's settings)
        k.append(keys[i])
        v.append(values[i].copy())
    return s_op(s, 39, k, v)


def p_call(mut p: Member, query: Int, keys: List[String], values: List[SchemaValue], args: List[NdArg],
           flags: List[Bool], mut words: List[Int64]) raises -> NamedOutputs:
    """A Program method (run 2000, run_dynamic 2004, while_loop 2007, decode 2008, fit 2009, save_training 2012)."""
    return admit_flags(p, MEMBER_OP_PREDICT, query, keys, values, args, flags, words)


def p_refusal(mut p: Member, query: Int, keys: List[String], values: List[SchemaValue], args: List[NdArg],
              word_count: Int) -> String:
    try:
        var words = List[Int64]()
        var flags = List[Bool](length=word_count, fill=False)
        var r = p_call(p, query, keys, values, args, flags, words)
        _ = r.result
    except problem:
        return String(problem)
    return String("")


def first_field(r: NamedOutputs, prefix: String) raises -> Int:
    """The first public field whose name starts with `prefix` ("outputs" or "outputs.0"), -1 when none (its name:
    `r.name_at(k)`)."""
    var names = r.names()
    for k in range(len(names)):  # small-loop(the result's fields)
        if names[k].startswith(prefix):
            return k
    return -1


def json_int(text: String, key: String) -> Int:
    """The integer after `"key": ` in a JSON text (the state dicts the core writes), -1 when absent."""
    var at = text.find("\"" + key + "\":")
    if at < 0:
        return -1
    var raw = text.as_bytes()
    var i = at + key.byte_length() + 3
    while i < len(raw) and raw[i] == UInt8(ord(" ")):  # small-loop(spaces)
        i += 1
    var value = 0
    var digits = 0
    while i < len(raw) and raw[i] >= UInt8(ord("0")) and raw[i] <= UInt8(ord("9")):  # small-loop(digits)
        value = value * 10 + Int(raw[i] - UInt8(ord("0")))
        digits += 1
        i += 1
    return value if digits > 0 else -1


# ---- ONNX files

comptime ONNX_F32 = 1
comptime ONNX_BOOL = 9
comptime ONNX_I64 = 7
comptime ONNX_F16 = 10
comptime ONNX_F64 = 11
comptime ONNX_BF16 = 16


# (cxa-parity: the buffer parameter is `dst`, never `out`: AGENTS.md part 6; the little-endian words are
# parity_a_files.mojo `put_le`, one body for the zip, npy, gzip, NIfTI and protobuf writers)


def pb_varint_put(mut dst: List[UInt8], v: Int):
    var u = UInt64(v)
    while u >= UInt64(0x80):  # small-loop(a varint's bytes: at most ten)
        dst.append(UInt8(Int(u & UInt64(0x7F))) | UInt8(0x80))
        u = u >> 7
    dst.append(UInt8(Int(u)))


def pb_key(mut dst: List[UInt8], num: Int, wire: Int):
    pb_varint_put(dst, num * 8 + wire)


def pb_int(mut dst: List[UInt8], num: Int, v: Int):
    pb_key(dst, num, 0)
    pb_varint_put(dst, v)


def pb_bytes(mut dst: List[UInt8], num: Int, b: List[UInt8]):
    pb_key(dst, num, 2)
    pb_varint_put(dst, len(b))
    dst.extend(b.copy())


def pb_str(mut dst: List[UInt8], num: Int, s: String):
    pb_bytes(dst, num, text_bytes(s))


def pb_float(mut dst: List[UInt8], num: Int, x: Float32):
    pb_key(dst, num, 5)
    put_le(dst, UInt64(bitcast[DType.uint32](x)), 4)


def pb_packed(mut dst: List[UInt8], num: Int, values: List[Int]):
    var inner = List[UInt8]()
    for i in range(len(values)):  # small-loop(a few ints)
        pb_varint_put(inner, values[i])
    pb_bytes(dst, num, inner)


def pb_packed_floats(mut dst: List[UInt8], num: Int, values: List[Float32]):
    var inner = List[UInt8](capacity=4 * len(values))
    for i in range(len(values)):  # small-loop(a few floats)
        put_le(inner, UInt64(bitcast[DType.uint32](values[i])), 4)
    pb_bytes(dst, num, inner)


def le_bytes(word: UInt64, width: Int) -> List[UInt8]:
    var bytes = List[UInt8](capacity=width)
    put_le(bytes, word, width)
    return bytes^


struct OnnxTensor(Copyable, Movable):
    """An initializer (or a Constant's value): its name, ONNX dtype code, shape and raw little-endian bytes; `typed`
    stores an int64 tensor in int64_data; `external` names the file it goes into (set when written)."""

    var name: String
    var dtype: Int
    var shape: List[Int]
    var data: List[UInt8]
    var typed: Bool
    var external: String
    var offset: Int

    def __init__(out self, name: String, dtype: Int, shape: List[Int], var data: List[UInt8]):
        self.name = name.copy()
        self.dtype = dtype
        self.shape = shape.copy()
        self.data = data^
        self.typed = False
        self.external = String("")
        self.offset = 0


def t_f32(name: String, shape: List[Int], values: List[Float32]) -> OnnxTensor:
    var raw = List[UInt8](capacity=4 * len(values))
    for i in range(len(values)):  # small-loop(a tensor's values)
        var b = le_bytes(bitcast[DType.uint32](values[i]).cast[DType.uint64](), 4)
        for j in range(4):  # small-loop(4 bytes)
            raw.append(b[j])
    return OnnxTensor(name, ONNX_F32, shape, raw^)


def t_i64(name: String, shape: List[Int], values: List[Int]) -> OnnxTensor:
    var raw = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # small-loop(a tensor's values)
        var b = le_bytes(bitcast[DType.uint64](Int64(values[i])), 8)
        for j in range(8):  # small-loop(8 bytes)
            raw.append(b[j])
    return OnnxTensor(name, ONNX_I64, shape, raw^)


def t_f16(name: String, shape: List[Int], values: List[Float32]) -> OnnxTensor:
    var raw = List[UInt8](capacity=2 * len(values))
    for i in range(len(values)):  # small-loop(a tensor's values)
        var b = le_bytes(bitcast[DType.uint16](values[i].cast[DType.float16]()).cast[DType.uint64](), 2)
        raw.append(b[0])
        raw.append(b[1])
    return OnnxTensor(name, ONNX_F16, shape, raw^)


def t_f64(name: String, shape: List[Int], values: List[Float64]) -> OnnxTensor:
    var raw = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # small-loop(a tensor's values)
        var b = le_bytes(bitcast[DType.uint64](values[i]), 8)
        for j in range(8):  # small-loop(8 bytes)
            raw.append(b[j])
    return OnnxTensor(name, ONNX_F64, shape, raw^)


def t_bf16(name: String, shape: List[Int], values: List[Float32]) -> OnnxTensor:
    """bfloat16 words: the float32's top 16 bits (the old `_bf16_words`, a truncation)."""
    var raw = List[UInt8](capacity=2 * len(values))
    for i in range(len(values)):  # small-loop(a tensor's values)
        var w = bitcast[DType.uint32](values[i]) >> UInt32(16)
        raw.append(UInt8(Int(w & UInt32(0xFF))))
        raw.append(UInt8(Int((w >> UInt32(8)) & UInt32(0xFF))))
    return OnnxTensor(name, ONNX_BF16, shape, raw^)


def fx_values(n: Int, seed: Int, scale: Float64) -> List[Float32]:
    """The old writer's `values(n, seed, scale)`: n float32 values in [-scale, scale) of a 64-bit LCG (integer
    arithmetic, so every column writes the same weights)."""
    var out = List[Float32](capacity=n)
    var s = UInt64(seed) * UInt64(0x9E3779B97F4A7C15) + UInt64(1)
    for _ in range(n):  # small-loop(a weight's values)
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var top = Float64(Int(s >> UInt64(40)))
        out.append(Float32((top / 16777216.0 * 2.0 - 1.0) * scale))
    return out^


def fx_weight(name: String, shape: List[Int], seed: Int, scale: Float64) -> OnnxTensor:
    var n = 1
    for i in range(len(shape)):  # small-loop(a rank)
        n *= shape[i]
    return t_f32(name, shape, fx_values(n, seed, scale))


def tensor_proto(t: OnnxTensor) -> List[UInt8]:
    """TensorProto: dims (1), data_type (2), name (8), then external_data (13) + data_location (14), int64_data (7)
    or raw_data (9)."""
    var out = List[UInt8]()
    if len(t.shape) > 0:
        pb_packed(out, 1, t.shape)
    pb_int(out, 2, t.dtype)
    pb_str(out, 8, t.name)
    if t.external.byte_length() > 0:
        var loc = List[UInt8]()
        pb_str(loc, 1, String("location"))
        pb_str(loc, 2, t.external)
        pb_bytes(out, 13, loc)
        var off = List[UInt8]()
        pb_str(off, 1, String("offset"))
        pb_str(off, 2, String(t.offset))
        pb_bytes(out, 13, off)
        var length = List[UInt8]()
        pb_str(length, 1, String("length"))
        pb_str(length, 2, String(len(t.data)))
        pb_bytes(out, 13, length)
        pb_int(out, 14, 1)
    elif t.typed and t.dtype == ONNX_I64:
        var words = List[Int]()
        for i in range(len(t.data) // 8):  # small-loop(a few ints)
            var w = UInt64(0)
            for b in range(8):  # small-loop(8 bytes)
                w |= UInt64(t.data[i * 8 + b]) << UInt64(8 * b)
            words.append(Int(Int64(w)))
        pb_packed(out, 7, words)
    else:
        pb_bytes(out, 9, t.data)
    return out^


def value_info(name: String, dtype: Int, shape: List[Int]) -> List[UInt8]:
    """ValueInfoProto; a dim of -1 is the symbolic dim 'batch' (dim_param), -2 an unknown dim ("" name)."""
    var dims = List[UInt8]()
    for k in range(len(shape)):  # small-loop(a rank)
        var dim = List[UInt8]()
        if shape[k] == -1:
            pb_str(dim, 2, String("batch"))
        else:
            pb_int(dim, 1, shape[k])
        pb_bytes(dims, 1, dim)
    var tt = List[UInt8]()
    pb_int(tt, 1, dtype)
    if len(shape) > 0 or dtype > 0:
        pb_bytes(tt, 2, dims)
    var ty = List[UInt8]()
    pb_bytes(ty, 1, tt)
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_bytes(out, 2, ty)
    return out^


def value_info_open(name: String, dtype: Int) -> List[UInt8]:
    """An output of no stated sizes (the old writer's `()`): onnx.helper.make_tensor_value_info(name, dtype, ())
    EMITS an empty TensorShapeProto (helper.py extends the dims by [] so that the empty shape is serialized), so the
    rank is stated and the sizes are the graph's. (Was the type without any shape field, which the importer refuses
    "output has no shape (its rank must be known)": box run 0090, parity_a import rows 1-2.)"""
    var tt = List[UInt8]()
    pb_int(tt, 1, dtype)
    pb_bytes(tt, 2, List[UInt8]())
    var ty = List[UInt8]()
    pb_bytes(ty, 1, tt)
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_bytes(out, 2, ty)
    return out^


def a_int(name: String, v: Int) -> List[UInt8]:
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 2)
    pb_int(out, 3, v)
    return out^


def a_float(name: String, v: Float32) -> List[UInt8]:
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 1)
    pb_float(out, 2, v)
    return out^


def a_str(name: String, v: String) -> List[UInt8]:
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 3)
    pb_str(out, 4, v)
    return out^


def a_ints(name: String, values: List[Int]) -> List[UInt8]:
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 7)
    pb_packed(out, 8, values)
    return out^


def a_floats(name: String, values: List[Float32]) -> List[UInt8]:
    """FLOATS (type 6): one `floats` (7) entry per value, as core/onnx_proto_writer.mojo writes them."""
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 6)
    for i in range(len(values)):  # small-loop(an attribute's values)
        pb_float(out, 7, values[i])
    return out^


def a_strs(name: String, values: List[String]) -> List[UInt8]:
    """STRINGS (type 8): one `strings` (9) entry per value."""
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 8)
    for i in range(len(values)):  # small-loop(an attribute's values)
        pb_str(out, 9, values[i])
    return out^


def a_tensor(name: String, t: OnnxTensor) -> List[UInt8]:
    var out = List[UInt8]()
    pb_str(out, 1, name)
    pb_int(out, 20, 4)
    pb_bytes(out, 5, tensor_proto(t))
    return out^


def node(op: String, inputs: List[String], outputs: List[String], name: String,
         attrs: List[List[UInt8]]) -> List[UInt8]:
    """NodeProto: input (1), output (2), name (3), op_type (4), attribute (5)."""
    var out = List[UInt8]()
    for i in range(len(inputs)):  # small-loop(a node's inputs)
        pb_str(out, 1, inputs[i])
    for i in range(len(outputs)):  # small-loop(a node's outputs)
        pb_str(out, 2, outputs[i])
    if name.byte_length() > 0:
        pb_str(out, 3, name)
    pb_str(out, 4, op)
    for i in range(len(attrs)):  # small-loop(a node's attributes)
        pb_bytes(out, 5, attrs[i])
    return out^


def ml_node(op: String, inputs: List[String], outputs: List[String], name: String,
            attrs: List[List[UInt8]]) -> List[UInt8]:
    """`node` of the ONNX-ML operator set: its domain (7) "ai.onnx.ml"."""
    var out = node(op, inputs, outputs, name, attrs)
    pb_str(out, 7, String("ai.onnx.ml"))
    return out^


def model_proto(nodes: List[List[UInt8]], inits: List[OnnxTensor], inputs: List[List[UInt8]],
                outputs: List[List[UInt8]], domains: List[String], versions: List[Int]) -> List[UInt8]:
    """The ModelProto bytes (ir_version 8): graph (7) = node (1), name (2), initializer (5), input (11), output (12);
    one opset_import (8) {domain (1), version (2)} per domain ("" the default)."""
    var g = List[UInt8]()
    for i in range(len(nodes)):  # small-loop(a model's nodes)
        pb_bytes(g, 1, nodes[i])
    pb_str(g, 2, String("fixture"))
    for i in range(len(inits)):  # small-loop(a model's initializers)
        pb_bytes(g, 5, tensor_proto(inits[i]))
    for i in range(len(inputs)):  # small-loop(the graph's inputs)
        pb_bytes(g, 11, inputs[i])
    for i in range(len(outputs)):  # small-loop(the graph's outputs)
        pb_bytes(g, 12, outputs[i])
    var m = List[UInt8]()
    pb_int(m, 1, 8)
    pb_str(m, 2, String("mojolearn-test"))
    for k in range(len(domains)):  # small-loop(the opsets: one or two)
        var opsets = List[UInt8]()
        pb_str(opsets, 1, domains[k])
        pb_int(opsets, 2, versions[k])
        pb_bytes(m, 8, opsets)
    pb_bytes(m, 7, g)
    return m^


def ml_model(nodes: List[List[UInt8]], inputs: List[List[UInt8]], outputs: List[List[UInt8]]) -> List[UInt8]:
    """An ONNX-ML model's bytes: no initializers, opsets 13 (default domain) and 3 (ai.onnx.ml)."""
    var domains: List[String] = ["", "ai.onnx.ml"]
    var versions: List[Int] = [13, 3]
    return model_proto(nodes, List[OnnxTensor](), inputs, outputs, domains, versions)


def no_attrs() -> List[List[UInt8]]:
    return List[List[UInt8]]()


def attrs1(var a: List[UInt8]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    out.append(a^)
    return out^


def attrs2(var a: List[UInt8], var b: List[UInt8]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    out.append(a^)
    out.append(b^)
    return out^


def attrs3(var a: List[UInt8], var b: List[UInt8], var c: List[UInt8]) -> List[List[UInt8]]:
    var out = List[List[UInt8]]()
    out.append(a^)
    out.append(b^)
    out.append(c^)
    return out^


def names1(a: String) -> List[String]:
    var out: List[String] = [a]
    return out^


def names2(a: String, b: String) -> List[String]:
    var out: List[String] = [a, b]
    return out^


def names3(a: String, b: String, c: String) -> List[String]:
    var out: List[String] = [a, b, c]
    return out^


def write_model(directory: String, file: String, nodes: List[List[UInt8]], var inits: List[OnnxTensor],
                inputs: List[List[UInt8]], outputs: List[List[UInt8]], opset: Int) raises -> String:
    """Write the ModelProto (ir_version 8) at directory/file: graph (7) = node (1), name (2), initializer (5), input
    (11), output (12); opset_import (8) the default domain at `opset`. Initializers with `external` set go into that
    file beside the model, appended in order (the old writer's external-data form). Returns the path."""
    var ext_names = List[String]()
    var ext_bufs = List[List[UInt8]]()
    for i in range(len(inits)):  # small-loop(a model's initializers)
        if inits[i].external.byte_length() > 0:
            var at = -1
            for j in range(len(ext_names)):  # small-loop(the external files: one or two)
                if ext_names[j] == inits[i].external:
                    at = j
            if at < 0:
                ext_names.append(inits[i].external.copy())
                ext_bufs.append(List[UInt8]())
                at = len(ext_names) - 1
            inits[i].offset = len(ext_bufs[at])
            for b in range(len(inits[i].data)):  # small-loop(a weight's bytes)
                ext_bufs[at].append(inits[i].data[b])
    for j in range(len(ext_names)):  # small-loop(the external files)
        write_bytes(directory + "/" + ext_names[j], ext_bufs[j])
    var domains: List[String] = [""]
    var versions: List[Int] = [opset]
    var path = directory + "/" + file
    write_bytes(path, model_proto(nodes, inits, inputs, outputs, domains, versions))
    return path^
