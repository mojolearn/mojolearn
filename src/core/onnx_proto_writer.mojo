# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ONNX WRITER: the protobuf wire format and the ONNX messages (ModelProto, OperatorSetIdProto, GraphProto,
NodeProto, AttributeProto, ValueInfoProto, TensorProto, StringStringEntryProto) as bytes, beside THE ONE READER
(core/onnx_proto.mojo, core/onnx_model_proto.mojo) and with the same field numbers (onnx/onnx.proto, which is proto2:
repeated scalars are written UNPACKED, one key per element, as the onnx package writes them; every reader, ours
included, takes both forms). Lane onnx-port (2026-12-10). No protobuf library; Python-free.

A message is built bottom-up as a List[UInt8] and embedded into its parent as a length-delimited field. The classical
exporter (core/onnx_ml_export.mojo) is its caller; the neural exporter is owed (onnx-port-RESULT.md).

  OnnxAttr  one AttributeProto: an INT, FLOAT, STRING, INTS, FLOATS, STRINGS or TENSOR value
  onnx_tensor_f32 / _f64 / _i64   a TensorProto with its raw_data (little-endian words)
  onnx_node(op, domain, name, inputs, outputs, attrs)       NodeProto
  onnx_value_info(name, elem_type, dims)                    ValueInfoProto (a dim < 0 is the symbolic 'N')
  onnx_model(ir_version, opsets, producer, graph, meta)     ModelProto

THE LIMIT: one message of 2 GB or more cannot be written (protobuf's own limit, which every ONNX reader enforces): the
model is refused in words (`onnx_check_size`) instead of writing a file no runtime reads. External data (weights beside
the file) is not written; no classical model this writer serves comes near the limit.

Cost: once per export, linear in the model's node and weight count; nothing per row or per call of any other operation.
"""
from std.memory import bitcast

comptime PBW_VARINT = 0
comptime PBW_FIXED64 = 1
comptime PBW_LEN = 2
comptime PBW_FIXED32 = 5

#: AttributeProto.AttributeType
comptime ONNX_ATTR_FLOAT = 1
comptime ONNX_ATTR_INT = 2
comptime ONNX_ATTR_STRING = 3
comptime ONNX_ATTR_TENSOR = 4
comptime ONNX_ATTR_FLOATS = 6
comptime ONNX_ATTR_INTS = 7
comptime ONNX_ATTR_STRINGS = 8

#: TensorProto.DataType
comptime ONNX_DT_FLOAT = 1
comptime ONNX_DT_INT64 = 7
comptime ONNX_DT_STRING = 8
comptime ONNX_DT_DOUBLE = 11

#: protobuf's message limit (2 GiB - 1): a larger message is refused (module note)
comptime ONNX_MESSAGE_LIMIT = 2147483647


def pbw_varint(mut dst: List[UInt8], value: UInt64):
    """An unsigned varint."""
    var v = value
    while v >= UInt64(0x80):  # cpu-route: model file writing (at most 10 bytes of one varint)
        dst.append(UInt8(Int(v & UInt64(0x7F)) | 0x80))
        v >>= UInt64(7)
    dst.append(UInt8(Int(v)))


def pbw_key(mut dst: List[UInt8], num: Int, wire: Int):
    pbw_varint(dst, UInt64((num << 3) | wire))


def pbw_int(mut dst: List[UInt8], num: Int, value: Int):
    """An int64 field (a negative value as its 10-byte two's complement varint, as protobuf writes it)."""
    pbw_key(dst, num, PBW_VARINT)
    pbw_varint(dst, bitcast[DType.uint64](Int64(value)))


def pbw_bytes(mut dst: List[UInt8], num: Int, data: List[UInt8]):
    """A length-delimited field holding `data` (an embedded message or raw bytes)."""
    pbw_key(dst, num, PBW_LEN)
    pbw_varint(dst, UInt64(len(data)))
    for i in range(len(data)):  # cpu-route: model file writing (one embedded message's bytes, once per export)
        dst.append(data[i])


def pbw_text(mut dst: List[UInt8], num: Int, text: String):
    """A string field: the text's UTF-8 bytes."""
    var b = text.as_bytes()
    pbw_key(dst, num, PBW_LEN)
    pbw_varint(dst, UInt64(len(b)))
    for i in range(len(b)):  # cpu-route: model file writing (one name's bytes)
        dst.append(b[i])


def pbw_le(mut dst: List[UInt8], word: UInt64, width: Int):
    """`width` little-endian bytes of `word`."""
    for i in range(width):  # small-loop(4 or 8 bytes)
        dst.append(UInt8(Int((word >> UInt64(8 * i)) & UInt64(0xFF))))


def pbw_f32(mut dst: List[UInt8], num: Int, value: Float32):
    """A float field (fixed32), bit for bit."""
    pbw_key(dst, num, PBW_FIXED32)
    pbw_le(dst, UInt64(bitcast[DType.uint32](value)), 4)


# ---- messages


struct OnnxAttr(Copyable, Movable):
    """One AttributeProto as it will be written: its name, type and the one value list the type reads."""
    var name: String
    var kind: Int
    var i: Int
    var f: Float32
    var s: String
    var ints: List[Int]
    var floats: List[Float32]
    var strings: List[String]
    var tensor: List[UInt8]  # a TensorProto's bytes (kind TENSOR)

    def __init__(out self, var name: String, kind: Int):
        self.name = name^
        self.kind = kind
        self.i = 0
        self.f = Float32(0)
        self.s = String("")
        self.ints = List[Int]()
        self.floats = List[Float32]()
        self.strings = List[String]()
        self.tensor = List[UInt8]()

    @staticmethod
    def of_int(name: String, value: Int) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_INT)
        a.i = value
        return a^

    @staticmethod
    def of_float(name: String, value: Float32) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_FLOAT)
        a.f = value
        return a^

    @staticmethod
    def of_text(name: String, value: String) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_STRING)
        a.s = value.copy()
        return a^

    @staticmethod
    def of_ints(name: String, var values: List[Int]) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_INTS)
        a.ints = values^
        return a^

    @staticmethod
    def of_floats(name: String, var values: List[Float32]) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_FLOATS)
        a.floats = values^
        return a^

    @staticmethod
    def of_texts(name: String, var values: List[String]) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_STRINGS)
        a.strings = values^
        return a^

    @staticmethod
    def of_tensor(name: String, var tensor: List[UInt8]) -> OnnxAttr:
        var a = OnnxAttr(name.copy(), ONNX_ATTR_TENSOR)
        a.tensor = tensor^
        return a^

    def bytes(self) -> List[UInt8]:
        """The AttributeProto's bytes: name (1), the value field of its type, type (20)."""
        var dst = List[UInt8]()
        pbw_text(dst, 1, self.name)
        if self.kind == ONNX_ATTR_FLOAT:
            pbw_f32(dst, 2, self.f)
        elif self.kind == ONNX_ATTR_INT:
            pbw_int(dst, 3, self.i)
        elif self.kind == ONNX_ATTR_STRING:
            pbw_text(dst, 4, self.s)
        elif self.kind == ONNX_ATTR_TENSOR:
            pbw_bytes(dst, 5, self.tensor)
        elif self.kind == ONNX_ATTR_FLOATS:
            for k in range(len(self.floats)):  # cpu-route: model file writing (an attribute's values, once per export)
                pbw_f32(dst, 7, self.floats[k])
        elif self.kind == ONNX_ATTR_INTS:
            for k in range(len(self.ints)):  # cpu-route: model file writing (an attribute's values, once per export)
                pbw_int(dst, 8, self.ints[k])
        elif self.kind == ONNX_ATTR_STRINGS:
            for k in range(len(self.strings)):  # cpu-route: model file writing (an attribute's values, once per export)
                pbw_text(dst, 9, self.strings[k])
        pbw_int(dst, 20, self.kind)
        return dst^


def _tensor_head(name: String, data_type: Int, dims: List[Int]) -> List[UInt8]:
    """A TensorProto's dims (1), data_type (2) and name (8)."""
    var dst = List[UInt8]()
    for d in range(len(dims)):  # small-loop(a tensor's axes)
        pbw_int(dst, 1, dims[d])
    pbw_int(dst, 2, data_type)
    pbw_text(dst, 8, name)
    return dst^


def onnx_tensor_f32(name: String, dims: List[Int], values: List[Float32]) -> List[UInt8]:
    """A float32 TensorProto (raw_data, little-endian words, bit for bit)."""
    var dst = _tensor_head(name, ONNX_DT_FLOAT, dims)
    var raw = List[UInt8](capacity=4 * len(values))
    for k in range(len(values)):  # cpu-route: model file writing (a tensor's values, once per export)
        pbw_le(raw, UInt64(bitcast[DType.uint32](values[k])), 4)
    pbw_bytes(dst, 9, raw)
    return dst^


def onnx_tensor_f64(name: String, dims: List[Int], values: List[Float64]) -> List[UInt8]:
    """A float64 TensorProto (raw_data, little-endian words, bit for bit)."""
    var dst = _tensor_head(name, ONNX_DT_DOUBLE, dims)
    var raw = List[UInt8](capacity=8 * len(values))
    for k in range(len(values)):  # cpu-route: model file writing (a tensor's values, once per export)
        pbw_le(raw, bitcast[DType.uint64](values[k]), 8)
    pbw_bytes(dst, 9, raw)
    return dst^


def onnx_tensor_i64(name: String, dims: List[Int], values: List[Int]) -> List[UInt8]:
    """An int64 TensorProto (raw_data, little-endian words)."""
    var dst = _tensor_head(name, ONNX_DT_INT64, dims)
    var raw = List[UInt8](capacity=8 * len(values))
    for k in range(len(values)):  # cpu-route: model file writing (a tensor's values, once per export)
        pbw_le(raw, bitcast[DType.uint64](Int64(values[k])), 8)
    pbw_bytes(dst, 9, raw)
    return dst^


def onnx_node(op: String, domain: String, name: String, inputs: List[String], outputs: List[String],
              attrs: List[OnnxAttr]) -> List[UInt8]:
    """A NodeProto: inputs (1), outputs (2), name (3), op_type (4), attributes (5), domain (7; "" the default)."""
    var dst = List[UInt8]()
    for k in range(len(inputs)):  # small-loop(a node's inputs)
        pbw_text(dst, 1, inputs[k])
    for k in range(len(outputs)):  # small-loop(a node's outputs)
        pbw_text(dst, 2, outputs[k])
    pbw_text(dst, 3, name)
    pbw_text(dst, 4, op)
    for k in range(len(attrs)):  # small-loop(a node's attributes)
        pbw_bytes(dst, 5, attrs[k].bytes())
    if domain.byte_length() > 0:
        pbw_text(dst, 7, domain)
    return dst^


def onnx_value_info(name: String, elem_type: Int, dims: List[Int]) -> List[UInt8]:
    """A ValueInfoProto of a tensor: name (1), type (2) = TypeProto.tensor_type (1) {elem_type (1), shape (2)}; a dim
    below 0 is written as the symbolic dim_param 'N' (the batch axis), else its dim_value."""
    var shape = List[UInt8]()
    for d in range(len(dims)):  # small-loop(a value's axes)
        var dim = List[UInt8]()
        if dims[d] < 0:
            pbw_text(dim, 2, String("N"))
        else:
            pbw_int(dim, 1, dims[d])
        pbw_bytes(shape, 1, dim)
    var tensor = List[UInt8]()
    pbw_int(tensor, 1, elem_type)
    pbw_bytes(tensor, 2, shape)
    var type_proto = List[UInt8]()
    pbw_bytes(type_proto, 1, tensor)
    var dst = List[UInt8]()
    pbw_text(dst, 1, name)
    pbw_bytes(dst, 2, type_proto)
    return dst^


def onnx_graph(name: String, nodes: List[List[UInt8]], inits: List[List[UInt8]], inputs: List[List[UInt8]],
               outputs: List[List[UInt8]]) -> List[UInt8]:
    """A GraphProto: nodes (1), name (2), initializers (5), inputs (11), outputs (12)."""
    var dst = List[UInt8]()
    for k in range(len(nodes)):  # small-loop(the graph's nodes: a few)
        pbw_bytes(dst, 1, nodes[k])
    pbw_text(dst, 2, name)
    for k in range(len(inits)):  # small-loop(the graph's initializers: a few)
        pbw_bytes(dst, 5, inits[k])
    for k in range(len(inputs)):  # small-loop(the graph's inputs)
        pbw_bytes(dst, 11, inputs[k])
    for k in range(len(outputs)):  # small-loop(the graph's outputs)
        pbw_bytes(dst, 12, outputs[k])
    return dst^


def onnx_model(ir_version: Int, opset_domains: List[String], opset_versions: List[Int], producer: String,
               producer_version: String, graph: List[UInt8], meta_keys: List[String],
               meta_values: List[String]) raises -> List[UInt8]:
    """A ModelProto: ir_version (1), producer_name (2), producer_version (3), graph (7), opset_import (8) {domain (1),
    version (2)}, metadata_props (14) {key (1), value (2)}. Refused in words at protobuf's 2 GB limit."""
    onnx_check_size(len(graph), String("the model graph"))
    var dst = List[UInt8]()
    pbw_int(dst, 1, ir_version)
    pbw_text(dst, 2, producer)
    pbw_text(dst, 3, producer_version)
    pbw_bytes(dst, 7, graph)
    for k in range(len(opset_domains)):  # small-loop(the opsets: one or two)
        var opset = List[UInt8]()
        if opset_domains[k].byte_length() > 0:
            pbw_text(opset, 1, opset_domains[k])
        pbw_int(opset, 2, opset_versions[k])
        pbw_bytes(dst, 8, opset)
    for k in range(len(meta_keys)):  # small-loop(the metadata entries: a few)
        var entry = List[UInt8]()
        pbw_text(entry, 1, meta_keys[k])
        pbw_text(entry, 2, meta_values[k])
        pbw_bytes(dst, 14, entry)
    onnx_check_size(len(dst), String("the model"))
    return dst^


def onnx_check_size(n: Int, what: String) raises:
    """Protobuf's limit (module note): a message of 2 GB or more is refused in words."""
    if n > ONNX_MESSAGE_LIMIT:
        raise Error("ValueError: mojolearn: " + what + " needs " + String(n) + " bytes; an ONNX file holds at most "
            + String(ONNX_MESSAGE_LIMIT) + " bytes in one message (protobuf's 2 GB limit), and Mojolearn does not "
            + "write ONNX external data")
